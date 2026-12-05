"""Build the judge's model: wav2vec2 phoneme CTC -> int8 ONNX, once.

`judge.py` runs torch-free on onnxruntime. This script is the one step that
needs torch, so it runs in a throwaway venv, never in the app's `.venv`:

    python -m venv %TEMP%\\judge-venv
    %TEMP%\\judge-venv\\Scripts\\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    %TEMP%\\judge-venv\\Scripts\\python -m pip install transformers huggingface_hub onnx onnxruntime numpy
    %TEMP%\\judge-venv\\Scripts\\python tools\\sk_loop\\export_judge.py

It writes `model_quantized.onnx` (~318 MB) plus the three small json files
into `~/.cache/supertonic3/sk_judge`. The source model (~1.26 GB, stored
twice by the Hub as .bin and .safetensors) lands in
`~/.cache/huggingface/hub` and is not read again afterwards; delete it once
the export is proved. Full rebuild steps: docs/sk-judge-rebuild.html.

First run, 2026-09-24: argmax agreement fp32 vs int8 = 1.0 on the probe,
logits (1, 49, 392) for 1 s of audio. Re-run `calibrate.py` after any export:
the thresholds belong to the exact model bytes.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

MODEL_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
#: The snapshot the first export was made from. Pinned so a re-export gives
#: the model the thresholds were measured on.
REVISION = "2c733782da5604684829819a5eb744c193fe9398"
OUT_DIR = Path.home() / ".cache" / "supertonic3" / "sk_judge"
MODEL_FILE = "model_quantized.onnx"   # the name judge.py loads
SIDE_FILES = ("vocab.json", "preprocessor_config.json", "config.json")
RATE = 16000


def export(out: Path) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import Wav2Vec2ForCTC

    out.mkdir(parents=True, exist_ok=True)
    for f in SIDE_FILES:
        shutil.copy(hf_hub_download(MODEL_ID, f, revision=REVISION), out / f)

    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, revision=REVISION).eval()
    probe = torch.randn(1, RATE)
    fp32 = out / "model_fp32.onnx"
    # dynamo=False: the legacy exporter is the one the first export used and
    # proved with the dynamic audio length.
    torch.onnx.export(model, (probe,), str(fp32),
                      input_names=["input_values"], output_names=["logits"],
                      dynamic_axes={"input_values": {1: "n"}, "logits": {1: "t"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(out / MODEL_FILE), weight_type=QuantType.QUInt8)

    sess = ort.InferenceSession(str(out / MODEL_FILE), providers=["CPUExecutionProvider"])
    q = sess.run(None, {"input_values": probe.numpy()})[0]
    with torch.no_grad():
        r = model(probe).logits.numpy()
    agree = float((q.argmax(-1) == r.argmax(-1)).mean())

    os.remove(fp32)
    for p in out.glob("*.data"):
        os.remove(p)
    size = (out / MODEL_FILE).stat().st_size / 1e6
    print(f"argmax agree {agree:.3f}  shape {q.shape}  size {size:.1f} MB")
    if agree < 0.95:
        raise SystemExit("int8 model disagrees with fp32 - do not use it")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing model (the thresholds then need re-calibrating)")
    a = ap.parse_args()
    if (a.out / MODEL_FILE).exists() and not a.force:
        print(f"{a.out / MODEL_FILE} exists; pass --force to rebuild it")
        return 1
    export(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
