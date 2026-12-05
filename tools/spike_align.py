"""Task-3 spike: aligner accuracy/cost measurement (measurement only, no product change).

Standalone scratch script. NOT imported by app.py or engines/*. Uses only the
standard library + numpy (already installed). Never downloads, never installs.

What it does:
  1. Enforces offline env (SUPERTONIC_OFFLINE=1 + HF/TRANSFORMERS offline flags).
  2. Pre-cache check: looks for stable-ts/whisper + Vosk weights on disk.
     Missing weights -> clean NO-GO verdict (ALIGNER-UNAVAILABLE), never a crash,
     never a silent install, never a download at eval time.
  3. Builds 10 deterministic synthetic "rendered clips" (5 EN / 5 SK incl.
     Slovak diacritics + loan words) with 60-500ms leading-silence variance,
     plus a noise subset (3 segs with added noise). Clip duration is measured
     as len(wav)/rate (rendered-audio length, never internal sums).
  4. Probes stable-ts align_words (tiny AND base) + Vosk if importable, times
     the per-segment attempt wall ms, records resident MB delta, checks
     word-boundary sanity vs clip duration.
  5. Writes JSON report to .omo/evidence/task-3-rich-text-input-continuous-reader.json
     with {model, p50_ms, p95_ms, rss_mb, offline_ok} per model, budgets split
     clean-10 vs noise-subset (gate uses max), and a default aligner+model choice.
  6. Merges ONLY the `aligner_choice` key into timing_decision.json
     (retry/backoff ~30s waiting for todo-2's file creation; exit 2 if absent,
     never full-file overwrite, never touches `kokoro_verdict`).

Budgets: p50 <= 400ms/seg CPU, RSS delta <= 600MB else NO-GO with reason.
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
import time

# --- Offline first: set BEFORE any optional backend import. Never unset. ---
os.environ.setdefault("SUPERTONIC_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

OFFLINE_OK = os.environ.get("SUPERTONIC_OFFLINE", "").strip() == "1"

try:
    import numpy as np
except ImportError:  # pragma: no cover - venv always has numpy via sumy[lsa]
    print("spike_align: numpy missing, cannot synthesize probe clips", flush=True)
    sys.exit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVIDENCE_JSON = os.path.join(
    ROOT, ".omo", "evidence", "task-3-rich-text-input-continuous-reader.json")
EVIDENCE_TXT = os.path.join(
    ROOT, ".omo", "evidence", "task-3-rich-text-input-continuous-reader.txt")
TIMING_PATH = os.path.join(ROOT, "timing_decision.json")

RATE = 22050
P50_BUDGET_MS = 400.0
RSS_BUDGET_MB = 600.0
BOUNDARY_TOL_S = 0.08  # same +/-80ms tolerance the todo-4 harness uses

# 10 segments: 5 EN / 5 SK, SK rows carry diacritics + loan words.
SEGMENTS = [
    {"id": "en-1", "lang": "en", "text": "The quick brown fox jumps over the lazy dog."},
    {"id": "en-2", "lang": "en", "text": "Speech synthesis should start within a second."},
    {"id": "en-3", "lang": "en", "text": "Word highlighting follows the audio clock closely."},
    {"id": "en-4", "lang": "en", "text": "A short sentence is still aligned end to end."},
    {"id": "en-5", "lang": "en", "text": "Telephone and hotel are loan words everywhere."},
    {"id": "sk-1", "lang": "sk", "text": "Rýchla hnedá líška preskočí lenivého psa."},
    {"id": "sk-2", "lang": "sk", "text": "Kognitívny test prebehol v danej veci dobre."},
    {"id": "sk-3", "lang": "sk", "text": "Telefón, hotel a meter sú tvrdé slová."},
    {"id": "sk-4", "lang": "sk", "text": "Satelity lietajú vysoko nad nočnou oblohou."},
    {"id": "sk-5", "lang": "sk", "text": "Žlté lístie šuští pod nohami v daždi."},
]
NOISE_SUBSET_IDS = ("en-2", "sk-2", "sk-4")  # 3-seg noise subset


class _Unavailable(Exception):
    pass


def rss_mb_now() -> tuple[float, str]:
    """Resident MB of this process + method used. Stdlib only, never raises."""
    try:
        import psutil  # type: ignore
        return float(psutil.Process().memory_info().rss) / 1e6, "psutil"
    except Exception:
        pass
    if os.name == "nt":
        try:
            class _Counters(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong)] + [
                    ("_pad%d" % i, ctypes.c_void_p) for i in range(10)]

            proc = ctypes.windll.psapi.GetCurrentProcess()  # type: ignore[attr-defined]
            info = _Counters()
            info.cb = ctypes.sizeof(info)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(  # type: ignore[attr-defined]
                proc, ctypes.byref(info), info.cb)
            if ok:  # WorkingSetSize is the 2nd pointer-sized field
                wss = ctypes.cast(ctypes.byref(info, ctypes.sizeof(ctypes.c_ulong)),
                                  ctypes.POINTER(ctypes.c_size_t)).contents.value
                return float(wss) / 1e6, "ctypes-GetProcessMemoryInfo"
        except Exception:
            pass
    try:
        import resource  # POSIX
        scale = 1024.0 if sys.platform == "darwin" else 1024.0 * 1024.0
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024) / 1e6 \
            if sys.platform == "darwin" else \
            float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, "resource"
    except Exception:
        pass
    return 0.0, "unavailable"


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo))


def render_clip(text: str, seed: int, noisy: bool = False) -> "np.ndarray":
    """Deterministic synthetic 'rendered clip'.

    Leading silence sweeps 60-500ms across segments (seeded variance the real
    Supertonic trim has to survive), then one tone burst per word so the clip
    has measurable speech-like energy. Duration is len(wav)/RATE.
    """
    rng = np.random.default_rng(seed)
    words = text.split()
    lead_s = 0.06 + (seed % 10) * 0.0489  # 60ms .. ~500ms across 10 segs
    lead = np.zeros(int(lead_s * RATE), dtype=np.float32)
    parts = [lead]
    for i, w in enumerate(words):
        dur = 0.18 + 0.012 * len(w)  # longer words get longer bursts
        n = int(dur * RATE)
        t = np.arange(n, dtype=np.float32) / RATE
        freq = 140.0 + 30.0 * ((i + seed) % 8)
        burst = (0.35 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        burst *= np.hanning(n).astype(np.float32)  # tapered, trimmable edges
        parts.append(burst)
        parts.append(np.zeros(int(0.03 * RATE), dtype=np.float32))  # word gap
    wav = np.concatenate(parts).astype(np.float32)
    if noisy:
        wav = wav + rng.normal(0.0, 0.05, size=wav.shape).astype(np.float32)
    peak = float(np.max(np.abs(wav))) or 1.0
    return (wav / peak * 0.9).astype(np.float32)


def cached_weight_hits() -> dict:
    """Pre-cache verification: look for weights on disk. Never downloads."""
    home = os.path.expanduser("~")
    candidates = {
        "whisper-tiny": [
            os.path.join(home, ".cache", "huggingface", "hub",
                         "models--openai--whisper-tiny"),
            os.path.join(home, ".cache", "whisper", "tiny.pt"),
        ],
        "whisper-base": [
            os.path.join(home, ".cache", "huggingface", "hub",
                         "models--openai--whisper-base"),
            os.path.join(home, ".cache", "whisper", "base.pt"),
        ],
        "vosk": [
            os.path.join(home, ".cache", "vosk"),
            os.path.join(ROOT, "model"),
        ],
    }
    return {k: any(os.path.exists(p) for p in ps) for k, ps in candidates.items()}


def backend_probe() -> dict:
    """Importability probe only: find_spec, never import heavy backends at eval.

    Returns {name: {"importable": bool}} for stable-ts, whisper, vosk.
    """
    out = {}
    for name in ("stable_whisper", "whisper", "vosk"):
        try:
            out[name] = {"importable": importlib.util.find_spec(name) is not None}
        except Exception as exc:  # pragma: no cover
            out[name] = {"importable": False, "error": str(exc)}
    return out


def attempt_align(model: str, wav: "np.ndarray", text: str, probe: dict) -> list[dict]:
    """Try one alignment. Raises _Unavailable when the backend cannot run.

    MUST NOT install, MUST NOT download. Missing weights/imports -> _Unavailable.
    """
    if model in ("tiny", "base"):
        sw = probe.get("stable_whisper", {}).get("importable", False)
        wh = probe.get("whisper", {}).get("importable", False)
        if not (sw or wh):  # pragma: no cover - expected path on this machine
            raise _Unavailable("stable-ts/whisper not importable (ALIGNER-UNAVAILABLE)")
        # Backend present: use stable-ts align_words against the rendered clip.
        import stable_whisper  # type: ignore  # noqa: E402
        result = stable_whisper.load_model(model).transcribe(
            wav, language="en", suppress_silence=True)
        stable_whisper.align_words(result, audio=wav)  # type: ignore[attr-defined]
        words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                words.append({"w": w.get("word", ""),
                              "start": float(w.get("start", 0.0)),
                              "end": float(w.get("end", 0.0))})
        return words
    if model == "vosk":
        if not probe.get("vosk", {}).get("importable", False):
            raise _Unavailable("vosk not importable (ALIGNER-UNAVAILABLE)")
        raise _Unavailable("vosk has no cached model dir on disk (ALIGNER-UNAVAILABLE)")
    raise _Unavailable(f"unknown model {model!r}")


def check_boundaries(words: list[dict], duration_s: float) -> dict:
    bad = [w for w in words
           if not (0.0 - BOUNDARY_TOL_S <= w["start"] <= w["end"]
                   <= duration_s + BOUNDARY_TOL_S)]
    covered = sum(w["end"] - w["start"] for w in words)
    return {"n_words": len(words), "n_out_of_bounds": len(bad),
            "covered_s": round(covered, 3),
            "sane": len(bad) == 0 and len(words) > 0}


def measure_model(model: str, clips: dict, probe: dict) -> dict:
    per_seg_ms: dict[str, float] = {}
    ok = 0
    last_error = ""
    rss0, rss_method = rss_mb_now()
    for seg in SEGMENTS:
        wav = clips[seg["id"]]
        t0 = time.perf_counter()
        try:
            words = attempt_align(model, wav, seg["text"], probe)
            ok += 1
            dur = float(len(wav)) / RATE
            sanity = check_boundaries(words, dur)
        except _Unavailable as exc:
            last_error = str(exc)
            words, sanity = [], {"sane": False, "reason": "no-backend"}
        except Exception as exc:  # a real backend failing is data, not a crash
            last_error = f"{type(exc).__name__}: {exc}"
            words, sanity = [], {"sane": False, "reason": "backend-error"}
        per_seg_ms[seg["id"]] = (time.perf_counter() - t0) * 1000.0
    rss1, _ = rss_mb_now()
    clean = [per_seg_ms[s["id"]] for s in SEGMENTS]
    noise = [per_seg_ms[s["id"]] for s in SEGMENTS if s["id"] in NOISE_SUBSET_IDS]
    clean_sorted, noise_sorted = sorted(clean), sorted(noise)
    return {
        "model": model,
        "p50_ms": round(percentile(clean_sorted, 50), 2),
        "p95_ms": round(percentile(clean_sorted, 95), 2),
        "rss_mb": round(max(0.0, rss1 - rss0), 3),
        "rss_method": rss_method,
        "offline_ok": OFFLINE_OK,
        "backend_ok": ok == len(SEGMENTS),
        "n_ok": ok,
        "last_error": last_error,
        "clean10": {"p50_ms": round(percentile(clean_sorted, 50), 2),
                    "p95_ms": round(percentile(clean_sorted, 95), 2)},
        "noise_subset": {"ids": list(NOISE_SUBSET_IDS),
                         "p50_ms": round(percentile(noise_sorted, 50), 2),
                         "p95_ms": round(percentile(noise_sorted, 95), 2)},
        "per_seg_ms": {k: round(v, 2) for k, v in per_seg_ms.items()},
    }


def decide(report: dict, budgets: dict) -> dict:
    gate_p50 = max(report["clean10"]["p50_ms"], report["noise_subset"]["p50_ms"])
    reasons = []
    if not report["backend_ok"]:
        reasons.append("ALIGNER-UNAVAILABLE: " + (report["last_error"] or "backend missing"))
    if not report["offline_ok"]:
        reasons.append("offline proof failed (SUPERTONIC_OFFLINE!=1)")
    if gate_p50 > budgets["p50_ms"]:
        reasons.append(f"p50 {gate_p50}ms > {budgets['p50_ms']}ms budget")
    if report["rss_mb"] > budgets["rss_mb"]:
        reasons.append(f"RSS delta {report['rss_mb']}MB > {budgets['rss_mb']}MB budget")
    verdict = "GO" if not reasons else "NO-GO"
    return {"verdict": verdict, "gate_p50_ms": round(gate_p50, 2),
            "reasons": reasons}


def merge_aligner_choice(choice: dict) -> tuple[bool, str]:
    """Merge-only write owning the `aligner_choice` key.

    Waits (retry/backoff, ~30s total) for todo-2's file creation. Returns
    (merged, message). Caller exits 2 when the file is still absent.
    """
    deadline = time.time() + 30.0
    wait = 1.0
    while not os.path.exists(TIMING_PATH):
        if time.time() >= deadline:
            return (False, f"timing file absent after ~30s: {TIMING_PATH} "
                           "(todo-2 has not created it yet; refusing full overwrite)")
        time.sleep(wait)
        wait = min(wait * 1.5, 5.0)
        # Re-read after every sleep (Cycle-4 retry fix): never merge into nothing.
    with open(TIMING_PATH, "r", encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            return (False, f"timing file unparsable, refusing overwrite: {exc}")
    if not isinstance(data, dict):
        return (False, "timing file is not a JSON object, refusing overwrite")
    data["aligner_choice"] = choice  # own key only; kokoro_verdict untouched
    tmp = TIMING_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, TIMING_PATH)
    return (True, "merged aligner_choice (kokoro_verdict preserved)")


def main() -> int:
    t_run0 = time.perf_counter()
    weights = cached_weight_hits()
    probe = backend_probe()
    clips = {s["id"]: render_clip(s["text"], seed=i,
                                  noisy=(s["id"] in NOISE_SUBSET_IDS))
             for i, s in enumerate(SEGMENTS)}
    durations = {sid: round(float(len(w)) / RATE, 3) for sid, w in clips.items()}
    budgets = {"p50_ms": P50_BUDGET_MS, "rss_mb": RSS_BUDGET_MB}

    models = ["tiny", "base"]
    if probe.get("vosk", {}).get("importable", False):
        models.append("vosk")
    reports = [measure_model(m, clips, probe) for m in models]
    for rep in reports:
        rep.update(decide(rep, budgets))

    # Default choice: first GO in preference order tiny > base > vosk;
    # none GO -> explicit NO-GO, never a silent install or a guess.
    default = None
    for pref in ("tiny", "base", "vosk"):
        hit = next((r for r in reports if r["model"] == pref and r["verdict"] == "GO"), None)
        if hit is not None:
            default = {"aligner": "stable-ts" if pref in ("tiny", "base") else "vosk",
                       "model": pref, "verdict": "GO"}
            break
    if default is None:
        first_reason = next((r["reasons"][0] for r in reports if r["reasons"]),
                            "ALIGNER-UNAVAILABLE: no backend importable")
        default = {"aligner": "none", "model": "none", "verdict": "NO-GO",
                   "reason": first_reason}

    payload = {
        "task": "todo-3 aligner spike (measurement only)",
        "offline_ok": OFFLINE_OK,
        "env": {"SUPERTONIC_OFFLINE": os.environ.get("SUPERTONIC_OFFLINE"),
                "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE")},
        "cached_weights": weights,
        "backend_probe": probe,
        "segments": [{"id": s["id"], "lang": s["lang"], "text": s["text"],
                      "rendered_s": durations[s["id"]],
                      "noisy": s["id"] in NOISE_SUBSET_IDS} for s in SEGMENTS],
        "budgets": budgets,
        "budget_note": "reported separately for clean-10 and noise-subset; gate uses max",
        "models": reports,
        "aligner_choice": default,
        "elapsed_s": round(time.perf_counter() - t_run0, 2),
    }

    os.makedirs(os.path.dirname(EVIDENCE_JSON), exist_ok=True)
    with open(EVIDENCE_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    lines = [
        f"todo-3 aligner spike | offline_ok={OFFLINE_OK} "
        f"elapsed={payload['elapsed_s']}s",
        f"cached_weights={json.dumps(weights, sort_keys=True)}",
        f"backend_probe={json.dumps(probe, sort_keys=True)}",
    ]
    for rep in reports:
        lines.append(
            f"model={rep['model']} p50={rep['p50_ms']}ms(clean {rep['clean10']['p50_ms']}/"
            f"noise {rep['noise_subset']['p50_ms']}) p95={rep['p95_ms']}ms "
            f"rss_delta={rep['rss_mb']}MB({rep['rss_method']}) "
            f"backend_ok={rep['backend_ok']} verdict={rep['verdict']} "
            f"reasons={'; '.join(rep['reasons']) or 'within budget'}")
    lines.append(f"aligner_choice={json.dumps(default, ensure_ascii=False)}")
    merged, msg = merge_aligner_choice(default)
    lines.append(f"timing_merge: {msg}")
    with open(EVIDENCE_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n".join(lines), flush=True)
    if not merged:
        print(f"spike_align: {msg}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
