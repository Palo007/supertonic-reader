
#define _WIN32_WINNT 0x0602
#include <windows.h>
#include <synchapi.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#define EXPORT __declspec(dllexport)
#define MAXB 8
#define MAXT 16
#define CAP 32
#define NL 5
#define AI static inline __attribute__((always_inline))

typedef struct { const uint8_t* qs; const uint16_t* d; const float* s; int K,N,nb; } Mat;
typedef struct { Mat qkv1,q2,k2,v2,o1,o2,gu1,g2,u2,d1,d2; const float *qn,*kn,*ln2,*nxt; } Layer;
static struct { Mat proj; const float *projb,*ln1_0; Layer L[NL]; const float *cosc,*sinc,*codec,*eA,*eB,*hV,*hU; } M;

typedef struct { char name[64]; const void* p; } Ent;
static Ent ents[600]; static int nent; static uint8_t* fileBuf;
static const void* get(const char* n){ for(int i=0;i<nent;i++) if(!strcmp(ents[i].name,n)) return ents[i].p; fprintf(stderr,"npred: missing %s\n",n); return NULL; }
static void getmat(Mat* m,const char* pre){ char b[80];
  sprintf(b,"%s.qs",pre); m->qs=get(b); sprintf(b,"%s.d",pre); m->d=get(b); sprintf(b,"%s.s",pre); m->s=get(b);
  sprintf(b,"%s.dim",pre); const int* dm=get(b); m->K=dm[0]; m->N=dm[1]; m->nb=m->K/32; }

typedef struct { const float* rows[MAXB]; int K; int8_t* y; float* ys; float* cf; } Act;
typedef struct { Act a[3]; float *xn,*res; } TS;

/* One context = the scratch, KV cache and thread pool of one predictor stream.
   The weights (M) are shared; every concurrent stream needs its own context. */
typedef struct Ctx {
  float *Rb,*Qb,*Kb,*Vb,*Ao,*O1,*Yb,*GU,*GG,*UU,*MID,*D1,*DN,*X0,*XP,*TT,*KC,*VC;
  TS TSA[MAXT];
  int T,spin_us;
  _Alignas(64) atomic_int bcnt; _Alignas(64) atomic_int bgen; _Alignas(64) atomic_ullong gen;
  _Alignas(64) atomic_int nsleep; _Alignas(64) atomic_int quit; _Alignas(64) atomic_int alive;
  /* the job: steps S0..S1 on B rows; with sample, steps 1..15 also pick the next code */
  int B,S0,S1,sample,top_k; float temp;
  const float* h; const int64_t* code; float* logits;
  int64_t cur[MAXB]; const int64_t *seeds,*frames; int64_t* out;
} Ctx;
#define BUFS float *Rb=c->Rb,*Qb=c->Qb,*Kb=c->Kb,*Vb=c->Vb,*Ao=c->Ao,*O1=c->O1,*Yb=c->Yb,*GU=c->GU,*GG=c->GG,*UU=c->UU,*MID=c->MID,*D1=c->D1,*DN=c->DN,*X0=c->X0,*XP=c->XP,*TT=c->TT;
static int g_mode=0; /* 0 int8 acts, 1 fp32 */

static void* amalloc(size_t n){ void* p=_aligned_malloc(n,64); memset(p,0,n); return p; }

AI float hsum8(__m256 v){ __m128 a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1)); a=_mm_add_ps(a,_mm_movehl_ps(a,a)); a=_mm_add_ss(a,_mm_shuffle_ps(a,a,1)); return _mm_cvtss_f32(a); }
AI int hsumi8(__m256i v){ __m128i a=_mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1)); a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0x4E)); a=_mm_add_epi32(a,_mm_shuffle_epi32(a,0xB1)); return _mm_cvtsi128_si32(a); }

AI __m256 exp256(__m256 x){
  x=_mm256_min_ps(x,_mm256_set1_ps(88.3762626647949f)); x=_mm256_max_ps(x,_mm256_set1_ps(-88.3762626647949f));
  __m256 fx=_mm256_floor_ps(_mm256_fmadd_ps(x,_mm256_set1_ps(1.44269504088896341f),_mm256_set1_ps(0.5f)));
  __m256 r=_mm256_fnmadd_ps(fx,_mm256_set1_ps(0.693359375f),x); r=_mm256_fnmadd_ps(fx,_mm256_set1_ps(-2.12194440e-4f),r);
  __m256 z=_mm256_mul_ps(r,r);
  __m256 y=_mm256_set1_ps(1.9875691500E-4f);
  y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(1.3981999507E-3f)); y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(8.3334519073E-3f));
  y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(4.1665795894E-2f)); y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(1.6666665459E-1f));
  y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(5.0000001201E-1f));
  y=_mm256_fmadd_ps(y,z,_mm256_add_ps(r,_mm256_set1_ps(1.f)));
  __m256i n=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx),_mm256_set1_epi32(127)),23);
  return _mm256_mul_ps(y,_mm256_castsi256_ps(n));
}

AI float dotf(const float* a,const float* b,int n){
  __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
  for(int i=0;i<n;i+=32){
    s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),s0);
    s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8),s1);
    s2=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+16),_mm256_loadu_ps(b+i+16),s2);
    s3=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+24),_mm256_loadu_ps(b+i+24),s3);
  }
  return hsum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
}
/* y = x * rsqrt(mean(x^2)+eps) * w */
AI void rms(const float* x,const float* w,float* y,int n){
  __m256 s=_mm256_setzero_ps();
  for(int i=0;i<n;i+=8){ __m256 v=_mm256_loadu_ps(x+i); s=_mm256_fmadd_ps(v,v,s); }
  float sc=1.0f/sqrtf(hsum8(s)/(float)n+1e-6f); __m256 vs=_mm256_set1_ps(sc);
  for(int i=0;i<n;i+=8) _mm256_storeu_ps(y+i,_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x+i),vs),_mm256_loadu_ps(w+i)));
}
/* res = x + res ; y = rms(res)*w */
AI void skiprms(const float* x,float* res,const float* w,float* y,int n){
  for(int i=0;i<n;i+=8) _mm256_storeu_ps(res+i,_mm256_add_ps(_mm256_loadu_ps(x+i),_mm256_loadu_ps(res+i)));
  rms(res,w,y,n);
}

/* ---------- activation quantization: block 32, scale amax/127 ---------- */
static void quant(Act* A,int K,int B){
  const int nb=K/32; A->K=K;
  const __m256 sg=_mm256_set1_ps(-0.0f);
  const __m256i idx=_mm256_setr_epi32(0,4,1,5,2,6,3,7);
  for(int b=0;b<B;b++){
    const float* x=A->rows[b]; int8_t* y=A->y+(size_t)b*K;
    for(int k=0;k<nb;k++){
      __m256 v0=_mm256_loadu_ps(x+k*32),v1=_mm256_loadu_ps(x+k*32+8),v2=_mm256_loadu_ps(x+k*32+16),v3=_mm256_loadu_ps(x+k*32+24);
      __m256 m=_mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sg,v0),_mm256_andnot_ps(sg,v1)),_mm256_max_ps(_mm256_andnot_ps(sg,v2),_mm256_andnot_ps(sg,v3)));
      __m128 m4=_mm_max_ps(_mm256_castps256_ps128(m),_mm256_extractf128_ps(m,1)); m4=_mm_max_ps(m4,_mm_movehl_ps(m4,m4)); m4=_mm_max_ss(m4,_mm_shuffle_ps(m4,m4,1));
      float amax=_mm_cvtss_f32(m4); float inv=amax>0.f?127.f/amax:0.f, sc=amax/127.f;
      __m256 iv=_mm256_set1_ps(inv);
      __m256i i0=_mm256_cvtps_epi32(_mm256_mul_ps(v0,iv)),i1=_mm256_cvtps_epi32(_mm256_mul_ps(v1,iv)),i2=_mm256_cvtps_epi32(_mm256_mul_ps(v2,iv)),i3=_mm256_cvtps_epi32(_mm256_mul_ps(v3,iv));
      int sum=hsumi8(_mm256_add_epi32(_mm256_add_epi32(i0,i1),_mm256_add_epi32(i2,i3)));
      __m256i p=_mm256_packs_epi16(_mm256_packs_epi32(i0,i1),_mm256_packs_epi32(i2,i3));
      p=_mm256_permutevar8x32_epi32(p,idx);
      _mm256_storeu_si256((__m256i*)(y+k*32),p);
      A->ys[b*nb+k]=sc; A->cf[b*nb+k]=-8.0f*sc*(float)sum;
    }
  }
}

/* ---------- int4 x int8 kernel: R output rows x B batch rows, weights read once ---------- */
AI void kern(const Mat* m,const Act* A,float* out,int ldo,int n,const int R,const int B){
  const int nb=m->nb, nb2=nb/2, K=m->K;
  const uint8_t* q[4]; const float* sc[4];
  _Pragma("GCC unroll 8") for(int r=0;r<R;r++){ q[r]=m->qs+(size_t)(n+r)*nb2*32; sc[r]=m->s+(size_t)(n+r)*nb; }
  __m256 acc[4][8]; float cr[4][8];
  _Pragma("GCC unroll 8") for(int r=0;r<R;r++) for(int b=0;b<B;b++){ acc[r][b]=_mm256_setzero_ps(); cr[r][b]=0.f; }
  const __m256i m0f=_mm256_set1_epi8(15), ones=_mm256_set1_epi16(1);
  for(int p=0;p<nb2;p++){
    _Pragma("GCC unroll 4") for(int r=0;r<R;r++){
      __m256i v=_mm256_loadu_si256((const __m256i*)(q[r]+p*32));
      __m256i ql=_mm256_and_si256(v,m0f), qh=_mm256_and_si256(_mm256_srli_epi16(v,4),m0f);
      const float dls=sc[r][2*p], dhs=sc[r][2*p+1];
      _Pragma("GCC unroll 8") for(int b=0;b<B;b++){
        __m256i y0=_mm256_loadu_si256((const __m256i*)(A->y+(size_t)b*K+p*64));
        __m256i y1=_mm256_loadu_si256((const __m256i*)(A->y+(size_t)b*K+p*64+32));
        __m256 f0=_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ql,y0),ones));
        __m256 f1=_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qh,y1),ones));
        acc[r][b]=_mm256_fmadd_ps(f0,_mm256_set1_ps(dls*A->ys[b*nb+2*p]),acc[r][b]);
        acc[r][b]=_mm256_fmadd_ps(f1,_mm256_set1_ps(dhs*A->ys[b*nb+2*p+1]),acc[r][b]);
        cr[r][b]+=dls*A->cf[b*nb+2*p]+dhs*A->cf[b*nb+2*p+1];
      }
    }
  }
  _Pragma("GCC unroll 8") for(int r=0;r<R;r++) for(int b=0;b<B;b++) out[(size_t)b*ldo+n+r]=hsum8(acc[r][b])+cr[r][b];
}
static void mm_i8(const Mat* m,const Act* A,float* out,int ldo,int n0,int n1,int B){
  switch(B){
    case 1: for(int n=n0;n<n1;n+=4) kern(m,A,out,ldo,n,4,1); break;
    case 2: for(int n=n0;n<n1;n+=4) kern(m,A,out,ldo,n,4,2); break;
    case 3: for(int n=n0;n<n1;n+=2) kern(m,A,out,ldo,n,2,3); break;
    case 4: for(int n=n0;n<n1;n+=2) kern(m,A,out,ldo,n,2,4); break;
    case 5: for(int n=n0;n<n1;n++) kern(m,A,out,ldo,n,1,5); break;
    case 6: for(int n=n0;n<n1;n++) kern(m,A,out,ldo,n,1,6); break;
    case 7: for(int n=n0;n<n1;n++) kern(m,A,out,ldo,n,1,7); break;
    default: for(int n=n0;n<n1;n++) kern(m,A,out,ldo,n,1,8); break;
  }
}
/* exact mode: dequantised int4 (fp32 scales), fp32 activations, double accumulation */
static void mm_f32(const Mat* m,const Act* A,float* out,int ldo,int n0,int n1,int B){
  const int nb=m->nb, nb2=nb/2; float w[3072];
  for(int n=n0;n<n1;n++){
    const uint8_t* q=m->qs+(size_t)n*nb2*32; const float* s=m->s+(size_t)n*nb;
    for(int p=0;p<nb2;p++) for(int j=0;j<32;j++){ uint8_t v=q[p*32+j]; w[2*p*32+j]=(float)((int)(v&15)-8)*s[2*p]; w[(2*p+1)*32+j]=(float)((int)(v>>4)-8)*s[2*p+1]; }
    for(int b=0;b<B;b++){ double a=0; const float* x=A->rows[b]; for(int k=0;k<m->K;k++) a+=(double)w[k]*(double)x[k]; out[(size_t)b*ldo+n]=(float)a; }
  }
}
AI void prep(Act* A,int K,int B){ A->K=K; if(g_mode==0) quant(A,K,B); }
AI void mm(const Mat* m,const Act* A,float* out,int ldo,int n0,int n1,int B){ if(g_mode==0) mm_i8(m,A,out,ldo,n0,n1,B); else mm_f32(m,A,out,ldo,n0,n1,B); }
AI void setrows(Act* A,const float* base,int ld,int B){ for(int b=0;b<B;b++) A->rows[b]=base+(size_t)b*ld; }
AI void rng(int N,int tid,int T,int gran,int* n0,int* n1){ int nc=N/gran; *n0=gran*(int)((long long)nc*tid/T); *n1=gran*(int)((long long)nc*(tid+1)/T); }

/* ---------- barrier ---------- */
static void barrier(Ctx* c,int T){
  if(T==1) return;
  int g=atomic_load(&c->bgen);
  if(atomic_fetch_add(&c->bcnt,1)==T-1){ atomic_store(&c->bcnt,0); atomic_store(&c->bgen,g+1); }
  else { unsigned n=0; while(atomic_load(&c->bgen)==g){ _mm_pause(); if(++n>4096){ SwitchToThread(); n=0; } } } /* yield if a peer thread is descheduled */
}

/* ---------- attention for one (row, kv head) ---------- */
static void rope(const float* src,float* dst,int pos){
  const float* c=M.cosc+pos*64; const float* s=M.sinc+pos*64;
  for(int i=0;i<64;i+=8){
    __m256 x1=_mm256_loadu_ps(src+i),x2=_mm256_loadu_ps(src+i+64),cc=_mm256_loadu_ps(c+i),ss=_mm256_loadu_ps(s+i);
    _mm256_storeu_ps(dst+i,_mm256_fmsub_ps(x1,cc,_mm256_mul_ps(x2,ss)));
    _mm256_storeu_ps(dst+i+64,_mm256_fmadd_ps(x2,cc,_mm256_mul_ps(x1,ss)));
  }
}
static void attn_task(Ctx* c,int l,int b,int kvh,int S){
  BUFS const Layer* L=&M.L[l];
  float* kc=c->KC+(((size_t)(l*MAXB+b)*8+kvh)*CAP)*128; float* vc=c->VC+(((size_t)(l*MAXB+b)*8+kvh)*CAP)*128;
  float tmp[128];
  rms(Kb+b*1024+kvh*128,L->kn,tmp,128); rope(tmp,kc+S*128,S);
  memcpy(vc+S*128,Vb+b*1024+kvh*128,512);
  for(int hh=0;hh<2;hh++){
    int h=2*kvh+hh; float qn[128],qr[128];
    rms(Qb+b*2048+h*128,L->qn,qn,128); rope(qn,qr,S);
    float sc[32]; const float scale=1.0f/sqrtf(128.f);
    for(int j=0;j<=S;j++) sc[j]=dotf(qr,kc+j*128,128)*scale;
    float mx=sc[0]; for(int j=1;j<=S;j++) if(sc[j]>mx) mx=sc[j];
    for(int j=S+1;j<32;j++) sc[j]=-1e30f;
    float sum=0;
    for(int j=0;j<32;j+=8){ __m256 e=exp256(_mm256_sub_ps(_mm256_loadu_ps(sc+j),_mm256_set1_ps(mx))); _mm256_storeu_ps(sc+j,e); }
    for(int j=0;j<=S;j++) sum+=sc[j];
    float inv=1.0f/sum;
    __m256 o[16]; for(int i=0;i<16;i++) o[i]=_mm256_setzero_ps();
    for(int j=0;j<=S;j++){ __m256 pj=_mm256_set1_ps(sc[j]*inv); const float* v=vc+j*128; for(int i=0;i<16;i++) o[i]=_mm256_fmadd_ps(pj,_mm256_loadu_ps(v+i*8),o[i]); }
    for(int i=0;i<16;i++) _mm256_storeu_ps(Ao+b*2048+h*128+i*8,o[i]);
  }
}

/* ---------- the step ---------- */
static void run_step(Ctx* c,int tid,int T,int S){
  BUFS const int B=c->B; TS* ts=&c->TSA[tid]; Act* A0=&ts->a[0]; Act* A1=&ts->a[1]; Act* A2=&ts->a[2];
  int n0,n1;
  /* embedding */
  if(S==0){ setrows(A0,c->h,2048,B); }
  else if(S==1){ for(int b=0;b<B;b++) A0->rows[b]=M.codec+(size_t)c->code[b]*2048; }
  else {
    int g=S-2>14?14:S-2; const float* eB=M.eB+(size_t)g*128*2048; const float* ea[MAXB];
    for(int b=0;b<B;b++) ea[b]=M.eA+((size_t)g*2048+c->code[b])*128;
    rng(2048,tid,T,8,&n0,&n1);
    for(int n=n0;n<n1;n+=8){
      __m256 acc[MAXB]; for(int b=0;b<B;b++) acc[b]=_mm256_setzero_ps();
      for(int k=0;k<128;k++){ __m256 bv=_mm256_loadu_ps(eB+(size_t)k*2048+n); for(int b=0;b<B;b++) acc[b]=_mm256_fmadd_ps(_mm256_set1_ps(ea[b][k]),bv,acc[b]); }
      for(int b=0;b<B;b++) _mm256_storeu_ps(X0+b*2048+n,acc[b]);
    }
    barrier(c,T); setrows(A0,X0,2048,B);
  }
  prep(A0,2048,B);
  rng(1024,tid,T,4,&n0,&n1);
  mm(&M.proj,A0,XP,1024,n0,n1,B);
  for(int b=0;b<B;b++) for(int n=n0;n<n1;n++) XP[b*1024+n]+=M.projb[n];
  barrier(c,T);
  for(int b=0;b<B;b++){ memcpy(ts->res+b*1024,XP+b*1024,4096); rms(XP+b*1024,M.ln1_0,ts->xn+b*1024,1024); }
  for(int l=0;l<NL;l++){
    const Layer* L=&M.L[l];
    /* qkv first stage */
    setrows(A0,ts->xn,1024,B); prep(A0,1024,B);
    rng(576,tid,T,4,&n0,&n1); mm(&L->qkv1,A0,Rb,576,n0,n1,B); barrier(c,T);
    /* q/k/v second stage */
    setrows(A0,Rb,576,B); setrows(A1,Rb+192,576,B); setrows(A2,Rb+384,576,B);
    prep(A0,192,B); prep(A1,192,B); prep(A2,192,B);
    { int g0,g1; rng(4096,tid,T,4,&g0,&g1);
      struct { const Mat* m; Act* a; float* o; int ld,N,off; } sg[3]={{&L->q2,A0,Qb,2048,2048,0},{&L->k2,A1,Kb,1024,1024,2048},{&L->v2,A2,Vb,1024,1024,3072}};
      for(int i=0;i<3;i++){ int lo=g0>sg[i].off?g0:sg[i].off, hi=g1<sg[i].off+sg[i].N?g1:sg[i].off+sg[i].N; if(lo<hi) mm(sg[i].m,sg[i].a,sg[i].o,sg[i].ld,lo-sg[i].off,hi-sg[i].off,B); } }
    barrier(c,T);
    for(int t=tid;t<B*8;t+=T) attn_task(c,l,t/8,t%8,S);
    barrier(c,T);
    /* o projection */
    setrows(A0,Ao,2048,B); prep(A0,2048,B);
    rng(192,tid,T,4,&n0,&n1); mm(&L->o1,A0,O1,192,n0,n1,B); barrier(c,T);
    setrows(A0,O1,192,B); prep(A0,192,B);
    rng(1024,tid,T,4,&n0,&n1); mm(&L->o2,A0,Yb,1024,n0,n1,B); barrier(c,T);
    for(int b=0;b<B;b++) skiprms(Yb+b*1024,ts->res+b*1024,L->ln2,ts->xn+b*1024,1024);
    /* gate/up */
    setrows(A0,ts->xn,1024,B); prep(A0,1024,B);
    rng(384,tid,T,4,&n0,&n1); mm(&L->gu1,A0,GU,384,n0,n1,B); barrier(c,T);
    setrows(A0,GU,384,B); setrows(A1,GU+192,384,B); prep(A0,192,B); prep(A1,192,B);
    rng(3072,tid,T,8,&n0,&n1);
    mm(&L->g2,A0,GG,3072,n0,n1,B); mm(&L->u2,A1,UU,3072,n0,n1,B);
    for(int b=0;b<B;b++) for(int n=n0;n<n1;n+=8){
      __m256 g=_mm256_loadu_ps(GG+b*3072+n),u=_mm256_loadu_ps(UU+b*3072+n);
      __m256 sg=_mm256_div_ps(g,_mm256_add_ps(_mm256_set1_ps(1.f),exp256(_mm256_sub_ps(_mm256_setzero_ps(),g))));
      _mm256_storeu_ps(MID+b*3072+n,_mm256_mul_ps(sg,u)); }
    barrier(c,T);
    setrows(A0,MID,3072,B); prep(A0,3072,B);
    rng(192,tid,T,4,&n0,&n1); mm(&L->d1,A0,D1,192,n0,n1,B); barrier(c,T);
    setrows(A0,D1,192,B); prep(A0,192,B);
    rng(1024,tid,T,4,&n0,&n1); mm(&L->d2,A0,DN,1024,n0,n1,B); barrier(c,T);
    for(int b=0;b<B;b++) skiprms(DN+b*1024,ts->res+b*1024,L->nxt,ts->xn+b*1024,1024);
  }
  /* head: logits = (xn @ hV[g]^T) @ hU[g]^T */
  { int g=S-1<0?0:(S-1>14?14:S-1); const float* hv=M.hV+(size_t)g*128*1024; const float* hu=M.hU+(size_t)g*2048*128;
    rng(128,tid,T,8,&n0,&n1);
    for(int n=n0;n<n1;n++) for(int b=0;b<B;b++) TT[b*128+n]=dotf(ts->xn+b*1024,hv+(size_t)n*1024,1024);
    barrier(c,T);
    rng(2048,tid,T,8,&n0,&n1);
    for(int n=n0;n<n1;n++) for(int b=0;b<B;b++) c->logits[(size_t)b*2048+n]=dotf(TT+b*128,hu+(size_t)n*128,128);
    barrier(c,T); }
}

/* ---------- sampling: top-k + Gumbel, bit-for-bit the recipe of engines/libra_runtime.py ---------- */
static uint32_t fmix(uint32_t h){ h^=h>>16; h*=0x85EBCA6Bu; h^=h>>13; h*=0xC2B2AE35u; return h^(h>>16); }
static float kth_largest(float* a,int n,int k){ /* quickselect on a scratch copy */
  int lo=0,hi=n-1,kk=n-k;
  while(lo<hi){ float p=a[(lo+hi)>>1]; int i=lo,j=hi;
    while(i<=j){ while(a[i]<p) i++; while(a[j]>p) j--; if(i<=j){ float t=a[i]; a[i]=a[j]; a[j]=t; i++; j--; } }
    if(kk<=j) hi=j; else if(kk>=i) lo=i; else break; }
  return a[kk];
}
static void sample_rows(Ctx* c,int tid,int T,int g){
  for(int b=tid;b<c->B;b+=T){
    float x[2048],t[2048]; const float* lg=c->logits+(size_t)b*2048;
    for(int n=0;n<2048;n++) x[n]=lg[n]/c->temp;
    float kth=-INFINITY;
    if(c->top_k>0&&c->top_k<2048){ memcpy(t,x,sizeof x); kth=kth_largest(t,2048,c->top_k); }
    uint32_t base=fmix((uint32_t)((uint64_t)c->seeds[b]*2654435761ull+(uint64_t)c->frames[b]*2246822519ull+(uint64_t)g*3266489917ull));
    float best=-INFINITY; int bc=-1;
    for(int n=0;n<2048;n++) if(x[n]>=kth){
      uint32_t h=fmix(fmix(base^((uint32_t)n*668265263u))+0x6A09E667u);
      float u=((float)(h>>8)+0.5f)/16777216.0f, y=x[n]-logf(-logf(u));
      if(y!=y) y=-INFINITY;
      if(bc<0||y>best){ best=y; bc=n; } }   /* strict >: the lowest column wins ties */
    c->cur[b]=bc; c->out[b*16+g]=bc;
  }
}

static void run_job(Ctx* c,int tid,int T){
  for(int S=c->S0;S<=c->S1;S++){
    run_step(c,tid,T,S);
    if(c->sample&&S>=1){ sample_rows(c,tid,T,S); barrier(c,T); }
  }
}

/* ---------- pool: the caller is thread 0, T-1 workers spin briefly, then sleep on the job counter ---------- */
typedef struct { Ctx* c; int tid; } WArg;
static DWORD WINAPI worker(LPVOID p){
  Ctx* c=((WArg*)p)->c; int tid=((WArg*)p)->tid; free(p);
  LARGE_INTEGER fq,t0,t1; QueryPerformanceFrequency(&fq);
  unsigned long long my=0;
  for(;;){
    unsigned long long g; int sleeping=0; unsigned it=0;
    QueryPerformanceCounter(&t0);
    while((g=atomic_load(&c->gen))==my){
      _mm_pause();
      if(((++it)&255)==0){ QueryPerformanceCounter(&t1); if((t1.QuadPart-t0.QuadPart)*1000000/fq.QuadPart>c->spin_us) sleeping=1; }
      if(sleeping){
        atomic_fetch_add(&c->nsleep,1);
        while(atomic_load(&c->gen)==my) WaitOnAddress(&c->gen,&my,8,INFINITE);
        atomic_fetch_sub(&c->nsleep,1);
        g=atomic_load(&c->gen); break;
      }
    }
    my=g;
    if(atomic_load(&c->quit)) break;
    run_job(c,tid,c->T);
  }
  atomic_fetch_sub(&c->alive,1);
  return 0;
}
static void kick(Ctx* c){
  atomic_store(&c->bcnt,0);
  if(c->T>1){ atomic_fetch_add(&c->gen,1); if(atomic_load(&c->nsleep)>0) WakeByAddressAll((PVOID)&c->gen); }
}

EXPORT int npred_load(const char* path){ /* once per process; later calls are no-ops */
  if(fileBuf) return 0;
  FILE* f=fopen(path,"rb"); if(!f){ fprintf(stderr,"npred: cannot open %s\n",path); return -1; }
  fseek(f,0,SEEK_END); size_t sz=(size_t)_ftelli64(f); fseek(f,0,SEEK_SET);
  fileBuf=_aligned_malloc(sz,64); if(fread(fileBuf,1,sz,f)!=sz){ fclose(f); return -2; } fclose(f);
  if(memcmp(fileBuf,"NPRD0001",8)) return -3;
  int cnt=*(int*)(fileBuf+8); size_t pos=12; nent=0;
  for(int i=0;i<cnt;i++){
    int len=*(int*)(fileBuf+pos); pos+=4; memcpy(ents[nent].name,fileBuf+pos,len); ents[nent].name[len]=0; pos+=len;
    pos+=8; int nbytes=*(int*)(fileBuf+pos-4); pos+=(64-(pos&63))&63; ents[nent].p=fileBuf+pos; pos+=nbytes; nent++;
  }
  getmat(&M.proj,"proj"); M.projb=get("proj.b"); M.ln1_0=get("ln1_0");
  const char* nm[11]={"qkv1","q2","k2","v2","o1","o2","gu1","g2","u2","d1","d2"};
  for(int l=0;l<NL;l++){ char b[80]; Mat* mp[11]={&M.L[l].qkv1,&M.L[l].q2,&M.L[l].k2,&M.L[l].v2,&M.L[l].o1,&M.L[l].o2,&M.L[l].gu1,&M.L[l].g2,&M.L[l].u2,&M.L[l].d1,&M.L[l].d2};
    for(int j=0;j<11;j++){ sprintf(b,"L%d.%s",l,nm[j]); getmat(mp[j],b); }
    sprintf(b,"L%d.qn",l); M.L[l].qn=get(b); sprintf(b,"L%d.kn",l); M.L[l].kn=get(b); sprintf(b,"L%d.ln2",l); M.L[l].ln2=get(b); sprintf(b,"L%d.nxt",l); M.L[l].nxt=get(b); }
  M.cosc=get("cos_cache_9"); M.sinc=get("sin_cache_10"); M.codec=get("codec_emb.W"); M.eA=get("eA"); M.eB=get("eB"); M.hV=get("hV"); M.hU=get("hU");
  return 0;
}EXPORT void npred_set_mode(int m){ g_mode=m; }

EXPORT Ctx* npred_ctx_new(int threads,int spin_us){
  if(!fileBuf) return NULL;
  if(threads<1) threads=1; if(threads>MAXT) threads=MAXT;
  Ctx* c=_aligned_malloc(sizeof(Ctx),64); memset(c,0,sizeof(Ctx));
  c->T=threads; c->spin_us=spin_us;
  #define AL(p,n) c->p=amalloc((size_t)(n)*4)
  AL(Rb,8*576);AL(Qb,8*2048);AL(Kb,8*1024);AL(Vb,8*1024);AL(Ao,8*2048);AL(O1,8*192);AL(Yb,8*1024);AL(GU,8*384);AL(GG,8*3072);AL(UU,8*3072);AL(MID,8*3072);AL(D1,8*192);AL(DN,8*1024);AL(X0,8*2048);AL(XP,8*1024);AL(TT,8*128);
  AL(KC,(size_t)NL*MAXB*8*CAP*128); AL(VC,(size_t)NL*MAXB*8*CAP*128);
  for(int t=0;t<threads;t++){ for(int i=0;i<3;i++){ c->TSA[t].a[i].y=amalloc(8*3072); c->TSA[t].a[i].ys=amalloc(8*96*4); c->TSA[t].a[i].cf=amalloc(8*96*4); }
    c->TSA[t].xn=amalloc(8*1024*4); c->TSA[t].res=amalloc(8*1024*4); }
  for(int t=1;t<threads;t++){ WArg* a=malloc(sizeof *a); a->c=c; a->tid=t; atomic_fetch_add(&c->alive,1); CloseHandle(CreateThread(NULL,0,worker,a,0,NULL)); }
  return c;
}
EXPORT void npred_ctx_set_spin_us(Ctx* c,int u){ c->spin_us=u; }
EXPORT void npred_ctx_free(Ctx* c){
  if(!c) return;
  atomic_store(&c->quit,1); atomic_fetch_add(&c->gen,1); WakeByAddressAll((PVOID)&c->gen);
  while(atomic_load(&c->alive)>0) Sleep(1);
  for(int t=0;t<c->T;t++){ for(int i=0;i<3;i++){ _aligned_free(c->TSA[t].a[i].y); _aligned_free(c->TSA[t].a[i].ys); _aligned_free(c->TSA[t].a[i].cf); } _aligned_free(c->TSA[t].xn); _aligned_free(c->TSA[t].res); }
  float* bufs[]={c->Rb,c->Qb,c->Kb,c->Vb,c->Ao,c->O1,c->Yb,c->GU,c->GG,c->UU,c->MID,c->D1,c->DN,c->X0,c->XP,c->TT,c->KC,c->VC};
  for(int i=0;i<18;i++) _aligned_free(bufs[i]);
  _aligned_free(c);
}

/* one predictor step (testing): logits [B,2048] for position S */
EXPORT int npred_step(Ctx* c,int B,int S,const float* h,const int64_t* code,float* logits){
  if(B<1||B>MAXB||S<0||S>=CAP) return -1;
  c->B=B; c->S0=c->S1=S; c->sample=0; c->h=h; c->code=code; c->logits=logits; kick(c);
  run_job(c,0,c->T);
  return 0;
}
/* one whole frame: positions 0..15, codes 1..15 sampled; out[B,16] int64 (column 0 = code0) */
EXPORT int npred_frame(Ctx* c,int B,const float* h,const int64_t* code0,const int64_t* seeds,const int64_t* frames,
                       float temp,int top_k,int64_t* out){
  if(B<1||B>MAXB) return -1;
  float lg[MAXB*2048];
  c->B=B; c->S0=0; c->S1=15; c->sample=1; c->temp=temp; c->top_k=top_k; c->h=h;
  for(int b=0;b<B;b++){ c->cur[b]=code0[b]; out[b*16]=code0[b]; }
  c->code=c->cur; c->seeds=seeds; c->frames=frames; c->out=out; c->logits=lg; kick(c);
  run_job(c,0,c->T);
  return 0;
}
EXPORT void npred_kv(Ctx* c,int B,int len,float* k,float* v){ /* -> [5,B,8,len,128] */
  for(int l=0;l<NL;l++) for(int b=0;b<B;b++) for(int h=0;h<8;h++){ size_t o=(((size_t)(l*B+b)*8+h)*len)*128, q=(((size_t)(l*MAXB+b)*8+h)*CAP)*128;
    memcpy(k+o,c->KC+q,(size_t)len*512); memcpy(v+o,c->VC+q,(size_t)len*512); }
}
