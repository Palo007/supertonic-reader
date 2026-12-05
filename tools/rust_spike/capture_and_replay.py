"""Rust spike, Python side: record the exact ONNX calls of real sentences, then replay them.

    python tools/rust_spike/capture_and_replay.py capture   # writes tools/rust_spike/calls/
    python tools/rust_spike/capture_and_replay.py replay cpu|gpu [reps]

The replay loads the four Supertonic sessions with the options Supertonic
uses (ENABLE_ALL, sequential; mem pattern off on DirectML) and times ONLY the
recorded session.run calls. The Rust replay (src/bin/replay.rs) does the same
calls on the same DLL, so the two numbers compare the language, nothing else.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CALLS = HERE / "calls"
MODEL_DIR = Path.home() / ".cache" / "supertonic3" / "onnx"
SENTENCES = [
    ("sk", "Dobrý deň, toto je krátka skúška rýchlosti syntézy reči v slovenčine."),
    ("en", "The quick brown fox jumps over the lazy dog, and then it reads the whole article out loud."),
]


def capture() -> None:
    import onnxruntime as ort
    sys.path.insert(0, str(HERE.parents[1]))
    os.environ["SUPERTONIC_CPU"] = "1"
    rec: list[dict] = []
    real = ort.InferenceSession.run

    def run(self, output_names, feed, *a, **k):
        name = Path(self._model_path).stem
        i = len(rec)
        entry = {"i": i, "model": name, "outputs": output_names, "inputs": {}}
        for key, val in feed.items():
            arr = np.ascontiguousarray(val)
            fn = f"{i:03d}_{key}.npy"
            np.save(CALLS / fn, arr)
            entry["inputs"][key] = {"file": fn, "dtype": str(arr.dtype), "shape": list(arr.shape)}
        rec.append(entry)
        return real(self, output_names, feed, *a, **k)

    CALLS.mkdir(exist_ok=True)
    for f in CALLS.glob("*.npy"):
        f.unlink()
    from engines import supertonic as st
    eng = st.SupertonicEngine(["CPUExecutionProvider"])
    eng.session()
    ort.InferenceSession.run = run
    for lang, text in SENTENCES:
        eng.synthesize(text, "F1", lang)
    ort.InferenceSession.run = real
    (CALLS / "manifest.json").write_text(json.dumps(rec, indent=1))
    print(f"captured {len(rec)} calls into {CALLS}")


def replay(mode: str, reps: int) -> None:
    import onnxruntime as ort
    rec = json.loads((CALLS / "manifest.json").read_text())
    providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if mode == "gpu" else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if mode == "gpu":
        opts.enable_mem_pattern = False
    t0 = time.perf_counter()
    sess = {m: ort.InferenceSession(str(MODEL_DIR / f"{m}.onnx"), sess_options=opts, providers=providers)
            for m in sorted({r["model"] for r in rec})}
    load_s = time.perf_counter() - t0
    feeds = [(sess[r["model"]], r["outputs"], {k: np.load(CALLS / v["file"]) for k, v in r["inputs"].items()})
             for r in rec]
    for s, o, f in feeds:                    # warm-up pass, not timed
        s.run(o, f)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        for s, o, f in feeds:
            s.run(o, f)
        times.append(time.perf_counter() - t)
    import ctypes, ctypes.wintypes as wt

    class P(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("f", wt.DWORD)] + [(n, ctypes.c_size_t) for n in "abcdefghi"]
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = wt.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(P), wt.DWORD]
    pm = P(); pm.cb = ctypes.sizeof(pm); k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pm), pm.cb)
    print(json.dumps({"lang": "python", "ws_mb": round(pm.b / 2**20, 1), "priv_mb": round(pm.i / 2**20, 1), "mode": mode, "calls": len(rec), "load_s": round(load_s, 3),
                      "reps": reps, "median_s": round(float(np.median(times)), 4),
                      "min_s": round(min(times), 4), "max_s": round(max(times), 4)}))


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture()
    else:
        replay(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
