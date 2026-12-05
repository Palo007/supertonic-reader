# -*- coding: utf-8 -*-
"""Build the fast CPU Libra-TTS model folder the "libra" engine reads.

    python tools/libra/build_model.py <out_dir> [--src <fp32_dir>] [--force]

Downloads the PINNED Hugging Face revision (config, tokenizer, frontend data and
the three fp32 ONNX graphs), then writes into <out_dir>:

    config.json  tokenizer.json  frontend/        copied from the pinned revision
    onnx/talker.onnx          prefill graph: 4-bit MatMulNBits, pos/bias inputs, batch dim
    onnx/talker_step.onnx     step graph: per-layer caches, returns only the new k/v row
    onnx/predictor.onnx       4-bit residual predictor with a batch dimension
    onnx/decoder.onnx         codec decoder, the original fp32 graph (weights live in decoder.data)
    onnx/decoder.data         the decoder weights, shared by both decoder graphs
    onnx/decoder_snake.onnx   same graph, 29 Snake subgraphs -> one libra::Snake custom op each
    native/npred.dll, pred.bin  optional C predictor (needs gcc; tools/libra/native/)
    native/snake.dll          optional Snake op, AVX2 + intra-op threads (needs gcc + the ORT C header)
    manifest.json             revisions, recipe, sha256 of every output

Needs: onnx, onnxruntime, huggingface_hub (build-time only; pip install onnx).
Model files are never committed. The fp32 download is ~1.7 GB and is deleted
afterwards unless --keep-src; pass --src to reuse an existing download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

HF_REPO = "Ekam/Libra-TTS"
HF_REVISION = "a29b9e64155bffd08966f180502ca412cb358c92"
CODE_REPO = "https://github.com/ekambrar100/Libra-TTS"
CODE_COMMIT = "2642632179db91866041ba1a90d0988705217a09"
#: bump when the recipe below changes; the adapter's cache-key version follows it
RECIPE = "w4a4-d32-4"
#: ORT version whose C header snake.c is compiled against (the op registers with that API level)
ORT_HEADER_VERSION = "1.24.4"

COPY = ["config.json", "tokenizer.json"]
STEPS = [
    "talker/predictor: MatMulNBits bits=4 block=32 accuracy_level=4 symmetric",
    "decoder: original fp32 (8-bit d8a4 was ~16% slower once the predictor went native; 2026-12-04)",
    "predictor: batchify (Reshape dim0 -> 0, dim B on h/code/past/logits/present)",
    "talker: talkerize (pos + bias inputs, dim B) -> talker.onnx (prefill)",
    "talker: stepgraph (14 per-layer past_k/past_v, new k/v only) -> talker_step.onnx",
    "talker_step: text_emb.A cut to 1 row (step feeds zero text tokens; output identical, -148 MB)",
    "predictor: fuse_predictor (packed q/k/v + gate/up MatMulNBits, SkipSimplifiedLayerNorm, GroupQueryAttention; 941 -> 169 nodes)",
    "native/npred.dll + pred.bin: whole predictor frame in C (int4 x int8 AVX2, 16 steps + top-k Gumbel); optional, the engine falls back to onnx/predictor.onnx",
    "decoder: weights in onnx/decoder.data; decoder_snake.onnx = Snake subgraphs (Mul/Sin/Pow/Mul/Add) as one libra::Snake op; native/snake.dll runs it AVX2 on the intra-op pool (SNR vs the original graph > 120 dB); optional, the engine falls back to decoder.onnx",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_native(out: Path) -> list[str]:
    """Compile native/npred.dll with gcc and export native/pred.bin; [] (and a message) without gcc."""
    import subprocess
    gcc = shutil.which("gcc") or next(
        (str(p) for p in [Path.home() / ".tools/w64devkit/bin/gcc.exe"] if p.exists()), None)
    if gcc is None or sys.platform != "win32":
        print("native predictor skipped: no gcc (the engine uses onnxruntime instead)")
        return []
    nat = out / "native"
    nat.mkdir(exist_ok=True)
    src = HERE / "native" / "npred.c"
    r = subprocess.run([gcc, "-O3", "-march=x86-64-v3", "-mtune=znver3", "-shared", "-o", str(nat / "npred.dll"), str(src),
                        "-lsynchronization"], capture_output=True, text=True)
    if r.returncode:
        print("native predictor skipped: gcc failed\n" + r.stderr[-800:])
        return []
    subprocess.run([sys.executable, str(HERE / "native" / "export_npred.py"),
                    str(out / "onnx" / "predictor.onnx"), str(nat / "pred.bin")], check=True)
    return ["native/npred.dll", "native/pred.bin"]


def _ort_header_dir(work: Path) -> Path | None:
    """Folder with onnxruntime_c_api.h for the pinned ORT: ORT_C_API_INCLUDE, else the header read
    out of the Microsoft.ML.OnnxRuntime NuGet package (125 MB download, kept only in `work`)."""
    import os
    import urllib.request
    import zipfile
    env = os.environ.get("ORT_C_API_INCLUDE")
    if env and (Path(env) / "onnxruntime_c_api.h").exists():
        return Path(env)
    try:
        pkg = work / "ort.nupkg"
        url = (f"https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/{ORT_HEADER_VERSION}/"
               f"microsoft.ml.onnxruntime.{ORT_HEADER_VERSION}.nupkg")
        urllib.request.urlretrieve(url, pkg)
        inc = work / "ort_include"
        inc.mkdir(exist_ok=True)
        with zipfile.ZipFile(pkg) as z:
            (inc / "onnxruntime_c_api.h").write_bytes(z.read("build/native/include/onnxruntime_c_api.h"))
        pkg.unlink()
        return inc
    except Exception as e:                      # offline, renamed package ...
        print("snake op skipped: no ORT C header:", e)
        return None


def build_snake(out: Path, work: Path) -> list[str]:
    """Compile native/snake.dll; [] (and a message) without gcc or the header."""
    import subprocess
    gcc = shutil.which("gcc") or next(
        (str(p) for p in [Path.home() / ".tools/w64devkit/bin/gcc.exe"] if p.exists()), None)
    if gcc is None or sys.platform != "win32":
        print("snake op skipped: no gcc (the engine uses the stock decoder graph)")
        return []
    inc = _ort_header_dir(work)
    if inc is None:
        return []
    nat = out / "native"
    nat.mkdir(exist_ok=True)
    r = subprocess.run([gcc, "-O3", "-march=x86-64-v3", "-mtune=znver3", "-shared", "-static-libgcc",
                        "-I", str(inc), "-o", str(nat / "snake.dll"), str(HERE / "native" / "snake.c")],
                       capture_output=True, text=True)
    if r.returncode:
        print("snake op skipped: gcc failed\n" + r.stderr[-800:])
        return []
    return ["native/snake.dll"]


def fetch(dest: Path) -> None:
    from huggingface_hub import snapshot_download
    print(f"downloading {HF_REPO}@{HF_REVISION[:7]} -> {dest}", flush=True)
    snapshot_download(HF_REPO, revision=HF_REVISION, local_dir=str(dest),
                      allow_patterns=["config.json", "tokenizer.json", "frontend/*", "onnx/*"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("out_dir")
    ap.add_argument("--src", help="folder that already holds the fp32 revision (skips the download)")
    ap.add_argument("--keep-src", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild even if manifest.json matches")
    a = ap.parse_args()
    out = Path(a.out_dir).resolve()
    man_p = out / "manifest.json"
    if man_p.exists() and not a.force:
        try:
            if json.loads(man_p.read_text("utf-8")).get("recipe") == RECIPE:
                print("already built (use --force to rebuild):", out)
                return 0
        except ValueError:
            pass
    import logging
    logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)
    import graphs

    t0 = time.time()
    src_owned = a.src is None
    src = Path(a.src).resolve() if a.src else out / "_fp32"
    if src_owned or not (src / "onnx" / "talker.onnx").exists():
        fetch(src)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    tmp.mkdir(exist_ok=True)
    o = out / "onnx"

    for name in COPY:
        shutil.copy2(src / name, out / name)
    if (out / "frontend").exists():
        shutil.rmtree(out / "frontend")
    shutil.copytree(src / "frontend", out / "frontend")

    def step(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    step("quantize talker 4-bit")
    graphs.quantize(str(src / "onnx/talker.onnx"), str(tmp / "talker_q.onnx"), bits=4)
    step("quantize predictor 4-bit")
    graphs.quantize(str(src / "onnx/predictor.onnx"), str(tmp / "predictor_q.onnx"), bits=4)
    step("decoder: external weights + Snake graph")
    n_snake = graphs.snakeify(str(src / "onnx/decoder.onnx"), str(o / "decoder.onnx"),
                              str(o / "decoder_snake.onnx"))
    print(f"  {n_snake} Snake subgraphs replaced")
    step("batchify predictor")
    graphs.batchify(str(tmp / "predictor_q.onnx"), str(tmp / "predictor_b.onnx"))
    step("fuse predictor")
    graphs.fuse_predictor(str(tmp / "predictor_b.onnx"), str(o / "predictor.onnx"))
    step("talkerize prefill")
    graphs.talkerize(str(tmp / "talker_q.onnx"), str(o / "talker.onnx"))
    step("step graph")
    graphs.stepgraph(str(o / "talker.onnx"), str(o / "talker_step.onnx"))
    step("slim step graph")
    graphs.slim(str(o / "talker_step.onnx"), str(o / "talker_step.onnx"), one_row=("text_emb.A",),
                min_bytes=1 << 40)   # only the unused text table; fp16 tables changed takes (2026-12-04)

    step("native predictor")
    native = build_native(out)
    step("snake op")
    snake = build_snake(out, tmp)

    shutil.rmtree(tmp, ignore_errors=True)
    if src_owned and not a.keep_src:
        shutil.rmtree(src, ignore_errors=True)
    files = ["config.json", "tokenizer.json", "onnx/talker.onnx", "onnx/talker_step.onnx",
             "onnx/predictor.onnx", "onnx/decoder.onnx", "onnx/decoder.data",
             "onnx/decoder_snake.onnx"] + native + snake
    import onnx
    import onnxruntime
    manifest = {
        "recipe": RECIPE,
        "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
        "code_repo": CODE_REPO, "code_commit": CODE_COMMIT,
        "steps": STEPS,
        "built_with": {"onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__,
                       "python": sys.version.split()[0]},
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": {f: {"bytes": (out / f).stat().st_size, "sha256": sha256(out / f)} for f in files},
    }
    man_p.write_text(json.dumps(manifest, indent=2), "utf-8")
    step("done -> " + str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
