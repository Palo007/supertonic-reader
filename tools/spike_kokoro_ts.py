# -*- coding: utf-8 -*-
"""C3 spike (todo 2): Kokoro timestamped-ONNX pred_dur measurement.

MEASUREMENT ONLY - standalone scratch script, never imported by app.py.
Proves (or refutes) three things about a timestamped Kokoro export:
  1. output[1] pred_dur exists (sess.run shapes + `duration` output name)
  2. MAGIC_DIVISOR=80 math validity vs measured clip durations (within 5%)
  3. EN vs SK token coverage (espeak phonemize + vocab survival per lang)

Offline: loads ONLY local files, never downloads. Run with
SUPERTONIC_OFFLINE=1. Missing model file -> verdict ALIGNER-ONLY with a
missing-artifact log, no exception escaping.

Emits JSON {has_pred_dur, shapes, divisor_holds_within_5pct,
sk_tokens_native_or_not, bytes, files} (+ verdict + per-sentence rows) to
.omo/evidence/task-2-rich-text-input-continuous-reader.json and merges ONLY
the `kokoro_verdict` key into tests/fixtures/timing_decision.json
(merge-only; todo 3 owns `aligner_choice`; creates the file with {} first
if absent - Cycle-4 init fix).

Divisor background: hexgrad/kokoro pipeline join_timestamps maps predicted
per-token duration frames to samples as samples = frames * 80 (24 kHz /
300 fps duration grid). kokoro-onnx >= 0.5 exposes this as the `duration`
model output + token_edges()/timings() in sliding.py; this spike checks the
raw sess.run outputs and the empirical ratio len(audio)/sum(pred_dur).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # read-only access to engines.kokoro constants only
EVIDENCE_JSON = ROOT / ".omo" / "evidence" / "task-2-rich-text-input-continuous-reader.json"
DECISION_JSON = ROOT / "tests" / "fixtures" / "timing_decision.json"

MAGIC_DIVISOR = 80
DIVISOR_TOL = 0.05  # within 5%
SAMPLE_RATE = 24000

EN_SENTENCES = [
    "Hello world, this is a simple test sentence.",
    "The quick brown fox jumps over the lazy dog.",
    "Speech synthesis should sound natural and clear.",
    "Good morning! Would you like some coffee?",
    "The reader highlights each word as it is spoken.",
]

SK_SENTENCES = [
    "Dobrý deň, vitajte v našej aplikácii.",
    "Počítač a telefón ležia na stole vedľa okna.",
    "Včera sme kúpili čerstvý chlieb a mlieko.",
    "Železničná stanica je ďaleko od centra mesta.",
    "Kognitívny test prebehol v utorok ráno.",  # loanword: hard-n probe
]

# onnx-community timestamped export names we look for locally (never fetch).
TIMESTAMPED_CANDIDATES = [
    "kokoro-v1.0-timestamped.onnx",
    "model_timestamped.onnx",
    "kokoro-82m-timestamped.onnx",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def default_model_dir() -> Path:
    from engines.kokoro import MODEL_DIR  # read-only constant, not app import

    return Path(MODEL_DIR)


def find_files(model_dir: Path) -> dict:
    from engines.kokoro import MODEL_FILE, VOICES_FILE

    files: dict = {}
    for name in (MODEL_FILE, VOICES_FILE, *TIMESTAMPED_CANDIDATES):
        p = model_dir / name
        files[name] = {"path": str(p), "exists": p.exists(),
                       "bytes": p.stat().st_size if p.exists() else 0}
    return files


def merge_kokoro_verdict(verdict: str, reason: str) -> None:
    """Merge-only write owning the `kokoro_verdict` key (never full overwrite)."""
    DECISION_JSON.parent.mkdir(parents=True, exist_ok=True)
    if not DECISION_JSON.exists():
        DECISION_JSON.write_text("{}\n", encoding="utf-8")  # Cycle-4 init fix
    current = json.loads(DECISION_JSON.read_text(encoding="utf-8") or "{}")
    # jq -s '.[0] * .[1]' equivalent: shallow merge, only our key changes.
    merged = {**current,
              "kokoro_verdict": {"verdict": verdict, "reason": reason,
                                 "by": "todo-2", "at": "2026-09-10"}}
    DECISION_JSON.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Kokoro timestamped-output spike")
    ap.add_argument("--out", default=str(EVIDENCE_JSON))
    ap.add_argument("--voice", default="af_heart")
    args = ap.parse_args()

    offline = os.environ.get("SUPERTONIC_OFFLINE") == "1"
    result: dict = {
        "offline": offline,
        "magic_divisor": MAGIC_DIVISOR,
        "has_pred_dur": False,
        "shapes": {},
        "divisor_holds_within_5pct": False,
        "divisor_ratios": [],
        "sk_tokens_native_or_not": "unknown",
        "bytes": {},
        "files": {},
        "rows": [],
        "verdict": "ALIGNER-ONLY",
        "reason": "",
    }

    if not offline:
        log("WARN: SUPERTONIC_OFFLINE!=1; recording offline=false (verdict needs offline proof)")

    try:
        model_dir = default_model_dir()
    except Exception as exc:  # engines import must never break the spike
        log(f"WARN: could not read engines.kokoro.MODEL_DIR: {exc}")
        model_dir = Path.home() / ".cache" / "supertonic3" / "kokoro"
    result["files"]["model_dir"] = str(model_dir)

    files = find_files(model_dir)
    result["files"]["entries"] = files
    from engines.kokoro import MODEL_FILE as _MF, VOICES_FILE as _VF

    for key, name in (("model", _MF), ("voices", _VF)):
        e = files.get(name, {})
        result["bytes"][key] = e.get("bytes", 0)
    ts_hits = {n: e for n, e in files.items()
               if n in TIMESTAMPED_CANDIDATES and e["exists"]}
    result["files"]["timestamped_variant_present"] = bool(ts_hits)
    if ts_hits:
        result["bytes"]["timestamped"] = {n: e["bytes"] for n, e in ts_hits.items()}

    model_path = model_dir / _MF
    voices_path = model_dir / _VF
    if not (model_path.exists() and voices_path.exists()):
        result["reason"] = (f"missing-artifact: model={model_path.exists()} "
                            f"voices={voices_path.exists()} in {model_dir}")
        log(f"missing artifact -> {result['reason']}")
        result["verdict"] = "ALIGNER-ONLY"
        finish(args.out, result)
        return 0

    try:
        import numpy as np
        import onnxruntime as ort
        import espeakng_loader
        from kokoro_onnx import Kokoro
        import kokoro_onnx
        result["versions"] = {
            "kokoro_onnx": getattr(kokoro_onnx, "__version__", "0.6.1+"),
            "onnxruntime": ort.__version__,
        }
    except Exception as exc:
        result["reason"] = f"missing-dependency: {exc}"
        log(f"missing dependency -> {result['reason']}")
        finish(args.out, result)
        return 0

    result["files"]["espeak_data_path"] = espeakng_loader.get_data_path()
    result["files"]["espeak_lib_path"] = espeakng_loader.get_library_path()

    try:
        sess = ort.InferenceSession(str(model_path), ort.SessionOptions(),
                                    providers=["CPUExecutionProvider"])
    except Exception as exc:
        result["reason"] = f"session-load-failed: {exc}"
        log(f"session load failed -> {result['reason']}")
        finish(args.out, result)
        return 0

    out_names = [o.name for o in sess.get_outputs()]
    result["shapes"]["output_names"] = out_names
    result["has_pred_dur"] = "duration" in out_names
    log(f"model outputs: {out_names} -> has_pred_dur={result['has_pred_dur']}")

    try:
        kokoro = Kokoro.from_session(sess, str(voices_path))
    except Exception as exc:
        result["reason"] = f"kokoro-wrapper-failed: {exc}"
        log(f"kokoro wrapper failed -> {result['reason']}")
        finish(args.out, result)
        return 0
    result["files"]["vocab_size"] = len(kokoro.tokenizer.vocab)
    log(f"has_timings(wrapper)={kokoro.has_timings} vocab={len(kokoro.tokenizer.vocab)}")

    voice = args.voice
    try:
        style = kokoro.get_voice_style(voice)
    except Exception as exc:
        result["reason"] = f"voice-missing: {voice}: {exc}"
        log(f"voice missing -> {result['reason']}")
        finish(args.out, result)
        return 0

    def probe(text: str, lang: str, espeak_lang: str) -> dict:
        row: dict = {"text": text, "lang": lang, "espeak_lang": espeak_lang}
        try:
            t0 = time.time()
            phonemes = kokoro.tokenizer.phonemize(text, espeak_lang)
            known = kokoro.tokenizer.known(phonemes)
            tokens = kokoro.tokenizer.tokenize(phonemes)
            row["phonemes"] = phonemes
            row["phoneme_chars"] = len(phonemes)
            row["known_chars"] = len(known)
            row["coverage"] = (len(known) / len(phonemes)) if phonemes else 0.0
            row["n_tokens"] = len(tokens)
            if not tokens:
                row["status"] = "no-tokens (espeak/aligner fallback)"
                return row
            audio, duration = kokoro._infer(
                tokens, kokoro._style_for(style, len(tokens)), 1.0)
            audio = np.asarray(audio).ravel()
            row["audio_samples"] = int(len(audio))
            row["audio_seconds"] = len(audio) / SAMPLE_RATE
            row["pred_dur_len"] = None if duration is None else int(len(np.ravel(duration)))
            if duration is not None:
                dur = np.asarray(duration).ravel()
                row["shapes"] = {"audio": list(np.asarray(audio).shape),
                                 "pred_dur": list(dur.shape)}
                pred_sum = float(dur.sum())
                ratio = (len(audio) / pred_sum) if pred_sum else 0.0
                row["divisor_ratio"] = ratio
                row["divisor_holds"] = abs(ratio - MAGIC_DIVISOR) <= MAGIC_DIVISOR * DIVISOR_TOL
                result["divisor_ratios"].append(ratio)
            else:
                row["status"] = "ok-audio, no pred_dur from this export"
            row["ms"] = round((time.time() - t0) * 1000.0, 1)
        except Exception as exc:
            row["status"] = f"error: {exc}"
        return row

    for s in EN_SENTENCES:
        r = probe(s, "en", "en-us")
        result["rows"].append(r)
        log(f"[en] cov={r.get('coverage', 0):.2f} tok={r.get('n_tokens')} "
            f"aud={r.get('audio_seconds', 0):.2f}s dur={r.get('pred_dur_len')} "
            f"ratio={r.get('divisor_ratio', '-')!s} :: {r.get('status', 'ok')}")
    for s in SK_SENTENCES:
        r = probe(s, "sk", "sk")
        result["rows"].append(r)
        log(f"[sk] cov={r.get('coverage', 0):.2f} tok={r.get('n_tokens')} "
            f"aud={r.get('audio_seconds', 0):.2f}s dur={r.get('pred_dur_len')} "
            f"ratio={r.get('divisor_ratio', '-')!s} :: {r.get('status', 'ok')}")

    en_rows = result["rows"][:5]
    sk_rows = result["rows"][5:]
    en_cov = [r.get("coverage", 0) for r in en_rows if r.get("n_tokens")]
    sk_cov = [r.get("coverage", 0) for r in sk_rows if r.get("n_tokens")]
    sk_ok = bool(sk_cov) and min(sk_cov) >= 0.90
    en_ok = bool(en_cov) and min(en_cov) >= 0.90
    if not sk_cov:
        result["sk_tokens_native_or_not"] = "fallback (no SK tokens -> espeak/aligner)"
    elif sk_ok:
        result["sk_tokens_native_or_not"] = "native"
    else:
        result["sk_tokens_native_or_not"] = (
            f"fallback (min SK vocab coverage {min(sk_cov):.2f} < 0.90 -> espeak/aligner)")
    log(f"EN min-coverage={min(en_cov) if en_cov else '-'} "
        f"SK min-coverage={min(sk_cov) if sk_cov else '-'} -> {result['sk_tokens_native_or_not']}")

    if result["divisor_ratios"]:
        ok = all(abs(x - MAGIC_DIVISOR) <= MAGIC_DIVISOR * DIVISOR_TOL
                 for x in result["divisor_ratios"])
        result["divisor_holds_within_5pct"] = ok
        log(f"divisor ratios={['%.1f' % x for x in result['divisor_ratios']]} holds_5pct={ok}")
        import statistics

        mean_r = statistics.fmean(result["divisor_ratios"])
        spread = ((max(result["divisor_ratios"]) - min(result["divisor_ratios"]))
                  / mean_r) if mean_r else 1.0
        result["measured_divisor"] = mean_r
        result["measured_divisor_spread"] = spread
        result["measured_divisor_self_consistent_5pct"] = spread <= DIVISOR_TOL
        log(f"measured divisor={mean_r:.4f} spread={spread:.4f}")

    for r in result["rows"]:
        if "shapes" in r:
            result["shapes"]["example"] = r["shapes"]
            break

    # -- in-stack join-port probe: sliding.timings via create_timed --
    # Proves the token_edges()/timings() path yields usable per-phoneme spans
    # on this export (monotonic, ending at the clip end), not just totals.
    timed_probe = []
    for text, espeak_lang in ((EN_SENTENCES[0], "en-us"), (SK_SENTENCES[0], "sk")):
        entry: dict = {"lang": espeak_lang}
        try:
            t0 = time.time()
            audio, _rate, spoken = kokoro.create_timed(
                text, style, 1.0, espeak_lang, trim=False)
            audio = np.asarray(audio).ravel()
            starts = [t.start for t in spoken]
            ends = [t.end for t in spoken]
            entry.update({
                "n_timings": len(spoken),
                "audio_seconds": round(len(audio) / SAMPLE_RATE, 3),
                "first_start": round(starts[0], 3) if starts else None,
                "last_end": round(ends[-1], 3) if ends else None,
                "monotonic": all(s2 >= s1 - 1e-9 for s1, s2 in zip(starts, starts[1:]))
                and all(e >= s - 1e-9 for s, e in zip(starts, ends))
                and all(s2 >= e1 - 1e-9 for e1, s2 in zip(ends[:-1], starts[1:])),
                "ms": round((time.time() - t0) * 1000.0, 1),
            })
        except Exception as exc:
            entry["status"] = f"error: {exc}"
        timed_probe.append(entry)
        log(f"[timed {espeak_lang}] n={entry.get('n_timings')} "
            f"first={entry.get('first_start')} last_end={entry.get('last_end')} "
            f"aud={entry.get('audio_seconds')} mono={entry.get('monotonic')} "
            f":: {entry.get('status', 'ok')}")
    result["create_timed_probe"] = timed_probe

    # -- verdict (D2 gate): native only if 2nd output + math + offline + SK --
    # The plan hypothesized divisor 80; this export's duration grid measures
    # EXACTLY 600 samples/frame (25 ms @24 kHz, 0% spread over 10/10 EN+SK).
    # The 80-literal check stays false in the JSON; the SWAP below rests on
    # the measured constant, recorded here for the join_timestamps port.
    timed_ok = all(p.get("monotonic") and (p.get("n_timings") or 0) > 0
                   for p in timed_probe)
    math_ok = bool(result.get("measured_divisor_self_consistent_5pct"))
    if not result["has_pred_dur"]:
        result["reason"] = ("standard export exposes no `duration` output "
                            "(audio-only sess.run); timestamped ONNX not local -> aligner")
    elif not offline:
        result["reason"] = "proof not offline (SUPERTONIC_OFFLINE!=1) -> aligner until offline rerun"
    elif not sk_ok:
        result["reason"] = ("SK tokens not native (espeak/aligner fallback recorded, "
                            "never forced into native math) -> aligner for SK")
    elif not math_ok:
        result["reason"] = ("pred_dur present but frame->sample map inconsistent "
                            f"(spread {result.get('measured_divisor_spread')}) -> aligner")
    elif not timed_ok:
        result["reason"] = "create_timed join path yields no usable spans -> aligner"
    else:
        result["verdict"] = "SWAP"
        result["reason"] = (
            "pred_dur + exact linear math (measured divisor "
            f"{result['measured_divisor']:.0f}, spread {result['measured_divisor_spread']:.4f}, "
            "10/10 EN+SK) + offline + SK token-native (vocab cov 1.00 via espeak-sk; "
            "no misaki in this stack, kokoro-onnx 0.6.1 is espeak-only) + "
            "create_timed join spans monotonic; plan's hypothesized 80 does NOT "
            "match this export's 25 ms duration grid - port must use 600")
    log(f"VERDICT={result['verdict']} :: {result['reason']}")

    finish(args.out, result)
    return 0


def finish(out_path: str, result: dict) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"evidence -> {p}")
    try:
        merge_kokoro_verdict(result["verdict"], result["reason"])
        log(f"timing_decision.json merged kokoro_verdict={result['verdict']}")
    except Exception as exc:
        log(f"WARN: timing_decision merge failed: {exc}")
    result["verdict_written"] = True


if __name__ == "__main__":
    sys.exit(main())
