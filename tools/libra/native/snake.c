/* Snake activation as an ONNX Runtime custom op (domain "libra", op "Snake").

     y = x + ib[c] * sin(a[c] * x)^2          x: float32 [..., C]  (channels last), a, ib: float32 [C]

   The Libra codec decoder's vocoder has 29 of these (x*a -> Sin -> Pow 2 -> *ib -> +x); ORT's
   Sin kernel is single-threaded and made up ~20% of a decoder call. This op is AVX2/FMA
   vectorised and runs on the session's intra-op thread pool (KernelContext_ParallelFor).

   Build (tools/libra/build_model.py does it):
     gcc -O3 -march=x86-64-v3 -mtune=znver3 -shared -static-libgcc -I<ort include> -o snake.dll snake.c

   sin(t)^2 is even, so the range reduction only needs t - k*pi (k = round(t/pi)); the sign of
   sin is irrelevant. A degree-13 Taylor polynomial on [-pi/2, pi/2] is good to ~1e-9. */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "onnxruntime_c_api.h"

#ifndef ORT_API_CALL
#define ORT_API_CALL
#endif

static const OrtApi *g_api;

#define TILE_ELEMS 16384

typedef struct {
    const float *x, *a, *ib;
    float *y;
    size_t rows, C, ctile, rtile, ctiles;
} job_t;

static inline __m256 snake8(__m256 x, __m256 a, __m256 ib)
{
    const __m256 inv_pi = _mm256_set1_ps(0.31830988618379067f);
    const __m256 pi_a = _mm256_set1_ps(3.140625f);                  /* pi = A + B + C, A/B exact in float */
    const __m256 pi_b = _mm256_set1_ps(9.67502593994140625e-4f);
    const __m256 pi_c = _mm256_set1_ps(1.509957990978376432e-7f);
    __m256 t = _mm256_mul_ps(x, a);
    __m256 k = _mm256_round_ps(_mm256_mul_ps(t, inv_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, pi_a, t);
    r = _mm256_fnmadd_ps(k, pi_b, r);
    r = _mm256_fnmadd_ps(k, pi_c, r);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 p = _mm256_set1_ps(1.0f / 6227020800.0f);
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-1.0f / 39916800.0f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.0f / 362880.0f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-1.0f / 5040.0f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(-1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.0f));
    __m256 s = _mm256_mul_ps(p, r);
    return _mm256_fmadd_ps(_mm256_mul_ps(ib, s), s, x);
}

static void tile_fn(void *ud, size_t i)
{
    const job_t *j = (const job_t *)ud;
    size_t cb = i % j->ctiles, rb = i / j->ctiles;
    size_t c0 = cb * j->ctile, c1 = c0 + j->ctile < j->C ? c0 + j->ctile : j->C;
    size_t r0 = rb * j->rtile, r1 = r0 + j->rtile < j->rows ? r0 + j->rtile : j->rows;
    for (size_t r = r0; r < r1; r++) {
        const float *x = j->x + r * j->C;
        float *y = j->y + r * j->C;
        size_t c = c0;
        for (; c + 8 <= c1; c += 8)
            _mm256_storeu_ps(y + c, snake8(_mm256_loadu_ps(x + c), _mm256_loadu_ps(j->a + c),
                                           _mm256_loadu_ps(j->ib + c)));
        if (c < c1) {                                   /* tail: pad to 8 lanes */
            float xb[8] = {0}, ab[8] = {0}, ib[8] = {0}, yb[8];
            size_t n = c1 - c;
            memcpy(xb, x + c, n * 4); memcpy(ab, j->a + c, n * 4); memcpy(ib, j->ib + c, n * 4);
            _mm256_storeu_ps(yb, snake8(_mm256_loadu_ps(xb), _mm256_loadu_ps(ab), _mm256_loadu_ps(ib)));
            memcpy(y + c, yb, n * 4);
        }
    }
}

static void serial_run(job_t *j, size_t tiles)
{
    for (size_t i = 0; i < tiles; i++) tile_fn(j, i);
}

static void ORT_API_CALL compute(void *kernel, OrtKernelContext *ctx)
{
    (void)kernel;
    const OrtApi *api = g_api;
    const OrtValue *vx = NULL, *va = NULL, *vb = NULL;
    api->KernelContext_GetInput(ctx, 0, &vx);
    api->KernelContext_GetInput(ctx, 1, &va);
    api->KernelContext_GetInput(ctx, 2, &vb);
    OrtTensorTypeAndShapeInfo *info = NULL;
    api->GetTensorTypeAndShape(vx, &info);
    size_t nd = 0;
    api->GetDimensionsCount(info, &nd);
    int64_t dims[16];
    if (nd > 16) nd = 16;
    api->GetDimensions(info, dims, nd);
    size_t total = 0;
    api->GetTensorShapeElementCount(info, &total);
    api->ReleaseTensorTypeAndShapeInfo(info);
    OrtValue *vy = NULL;
    api->KernelContext_GetOutput(ctx, 0, dims, nd, &vy);
    const float *x, *a, *ib;
    float *y;
    api->GetTensorData(vx, (const void **)&x);
    api->GetTensorData(va, (const void **)&a);
    api->GetTensorData(vb, (const void **)&ib);
    api->GetTensorMutableData(vy, (void **)&y);
    size_t C = nd ? (size_t)dims[nd - 1] : 1;
    if (total == 0 || C == 0) return;
    job_t j = {x, a, ib, y, total / C, C, 0, 0, 0};
    size_t ct = C < 256 ? C : 256;                      /* channel tile, multiple of 8 unless C is smaller */
    ct = (ct + 7) & ~(size_t)7;
    if (ct > C) ct = C;
    j.ctile = ct;
    j.ctiles = (C + ct - 1) / ct;
    j.rtile = TILE_ELEMS / ct ? TILE_ELEMS / ct : 1;
    size_t rtiles = (j.rows + j.rtile - 1) / j.rtile;
    size_t tiles = rtiles * j.ctiles;
    if (tiles > 1 && api->KernelContext_ParallelFor) {
        OrtStatus *st = api->KernelContext_ParallelFor(ctx, tile_fn, tiles, tiles, &j);
        if (st) { api->ReleaseStatus(st); serial_run(&j, tiles); }
    } else {
        serial_run(&j, tiles);
    }
}

static void *ORT_API_CALL create_kernel(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info)
{
    (void)op; (void)api; (void)info;
    return (void *)1;
}
static void ORT_API_CALL destroy_kernel(void *k) { (void)k; }
static const char *ORT_API_CALL get_name(const OrtCustomOp *op) { (void)op; return "Snake"; }
static const char *ORT_API_CALL get_ep(const OrtCustomOp *op) { (void)op; return "CPUExecutionProvider"; }
static ONNXTensorElementDataType ORT_API_CALL get_type(const OrtCustomOp *op, size_t i)
{
    (void)op; (void)i;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
static size_t ORT_API_CALL count3(const OrtCustomOp *op) { (void)op; return 3; }
static size_t ORT_API_CALL count1(const OrtCustomOp *op) { (void)op; return 1; }

static OrtCustomOpInputOutputCharacteristic ORT_API_CALL get_char(const OrtCustomOp *op, size_t i)
{
    (void)op; (void)i;
    return INPUT_OUTPUT_REQUIRED;
}
static OrtMemType ORT_API_CALL get_mem(const OrtCustomOp *op, size_t i)
{
    (void)op; (void)i;
    return OrtMemTypeDefault;
}
static int ORT_API_CALL get_zero(const OrtCustomOp *op) { (void)op; return 0; }
static int ORT_API_CALL get_one(const OrtCustomOp *op) { (void)op; return 1; }

static OrtCustomOp g_op;
static OrtCustomOpDomain *g_domain;

__declspec(dllexport) OrtStatus *ORT_API_CALL RegisterCustomOps(OrtSessionOptions *options, const OrtApiBase *base)
{
    g_api = base->GetApi(ORT_API_VERSION);
    if (!g_api) return NULL;
    memset(&g_op, 0, sizeof g_op);
    g_op.version = ORT_API_VERSION;
    g_op.CreateKernel = create_kernel;
    g_op.GetName = get_name;
    g_op.GetExecutionProviderType = get_ep;
    g_op.GetInputType = get_type;
    g_op.GetInputTypeCount = count3;
    g_op.GetOutputType = get_type;
    g_op.GetOutputTypeCount = count1;
    g_op.KernelCompute = compute;
    g_op.KernelDestroy = destroy_kernel;
    g_op.GetInputCharacteristic = get_char;
    g_op.GetOutputCharacteristic = get_char;
    g_op.GetInputMemoryType = get_mem;
    g_op.GetVariadicInputMinArity = get_one;
    g_op.GetVariadicInputHomogeneity = get_zero;
    g_op.GetVariadicOutputMinArity = get_one;
    g_op.GetVariadicOutputHomogeneity = get_zero;
    OrtStatus *st = g_api->CreateCustomOpDomain("libra", &g_domain);
    if (st) return st;
    st = g_api->CustomOpDomain_Add(g_domain, &g_op);
    if (st) return st;
    return g_api->AddCustomOpDomain(options, g_domain);
}
