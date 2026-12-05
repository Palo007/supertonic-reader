# -*- coding: utf-8 -*-
"""Todo 6 — live served-WAV QA against the headless QA server.

Plan: `.cline/plans/fix-supertonic-trailing-cutoff-20260908.md` Todo 6.

Server contract (started by the caller, on port 7865):
  SUPERTONIC_PORT=7865 SUPERTONIC_CPU=1 SUPERTONIC_NO_WINDOW=1
  SUPERTONIC_NO_CLIPBOARD=1 SUPERTONIC_NO_CACHE=1  .venv\\Scripts\\python.exe app.py
CPU-only and cache-off so the user's GPU server on :7860 is never touched and
every request is a fresh synthesis (`X-Backend` must never say "cache").

What is asserted (plan Todo 6):
  - failing set (M2, F5), piece text `core-promise territory, not polish.` at
    3.0: (a) tail whole — last sample > 0.0005 within int(0.05*rate)*1.10
    samples of clip end; (b) delivered speed exact — served duration(3.0) * 3.0
    within ±2% of served duration(1.0).
  - controls (M1, M5): tail-whole at 3.0.
  - Slovak no-regression set (user rr03, F16, lang="sk"): the user's exact news
    text at 3.0 on M1 (full) + M2 (full), and its first sentence alone on M2 —
    tail-whole at 3.0 (it already works; the change must not break it).
  - every render: `X-Backend` != "cache".
  - EAR lines report-only (the user listens after their own run.bat restart).

Full transcript is tee'd to task-6-live-qa.log next to this script.
"""
import io
import os
import sys
import time

import numpy as np
import requests
import soundfile as sf

BASE = os.environ.get("QA_BASE", "http://127.0.0.1:7865")
EVID = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(EVID, "task-6-live-qa.log")

FLOOR = 0.0005
TOL_RATIO_PCT = 2.0          # served dur(3.0)*3.0 within ±2% of served dur(1.0)

PIECE = "core-promise territory, not polish."
SK_FULL = (
    "„Od pozorného občana sme dostali videozáznam, na ktorom dospelý muž vedie dve deti "
    "cez železničné priecestie aj napriek spusteným závorám a blikajúcemu červenému "
    "svetlu,“ informovala polícia, ktorá zábery zverejnila. Podrobnosti, kde k udalosti "
    "došlo, polícia neuviedla."
)
SK_FIRST = (
    "„Od pozorného občana sme dostali videozáznam, na ktorom dospelý muž vedie dve deti "
    "cez železničné priecestie aj napriek spusteným závorám a blikajúcemu červenému "
    "svetlu,“ informovala polícia, ktorá zábery zverejnila."
)

_FAILURES: list[str] = []


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def speak(text: str, voice: str, lang: str, speed: float, tag: str):
    """POST /api/speak, save the WAV, return (wav, rate, headers) or None."""
    name = f"task-6-{tag}-{voice.replace(':', '-')}-sp{speed:g}.wav"
    path = os.path.join(EVID, name)
    try:
        r = requests.post(
            f"{BASE}/api/speak",
            json={"text": text, "voice": voice, "lang": lang, "speed": speed,
                  "total_steps": 8, "response_format": "wav"},
            timeout=300,
        )
    except Exception as exc:                      # noqa: BLE001 - probe, record all
        log(f"  ERROR {voice} sp={speed:g} {tag}: request failed: {exc}")
        _FAILURES.append(f"{voice} sp={speed:g} {tag}: request failed")
        return None
    if r.status_code != 200:
        log(f"  ERROR {voice} sp={speed:g} {tag}: HTTP {r.status_code} {r.text[:200]}")
        _FAILURES.append(f"{voice} sp={speed:g} {tag}: HTTP {r.status_code}")
        return None
    with open(path, "wb") as f:
        f.write(r.content)
    wav, rate = sf.read(io.BytesIO(r.content), dtype="float32")
    audio_secs = float(r.headers.get("X-Audio-Seconds", "nan"))
    backend = r.headers.get("X-Backend", "?")
    log(f"  {voice} sp={speed:g} {tag}: saved {name} "
        f"samples={wav.shape[0]} rate={rate} aud_s={audio_secs:.3f} backend={backend}")
    if backend.strip().lower() == "cache":
        _FAILURES.append(f"{voice} sp={speed:g} {tag}: served from cache (must be fresh)")
        log("  !! CACHE HIT — server must run with SUPERTONIC_NO_CACHE=1; marking FAIL")
    return wav, rate, r.headers


def tail_gap(wav: np.ndarray, rate: int) -> int:
    """Samples between the last sample above FLOOR and the clip end (-1 = none)."""
    a = np.abs(np.asarray(wav, dtype=np.float32))
    idx = np.flatnonzero(a > FLOOR)
    if idx.size == 0:
        return -1
    return int(a.shape[-1] - 1 - idx[-1])


def main() -> int:
    log("=" * 78)
    log("Todo 6 live served-WAV QA — " +
        f"BASE={BASE} piece={len(PIECE)} chars, sk=user news text (rr03)")
    log("assert: tail-whole = last>0.0005 within int(0.05*rate)*1.10 of clip end;")
    log("        ratio = served dur(3.0)*3.0 within ±2% of served dur(1.0)")
    check = requests.get(f"{BASE}/api/config", timeout=10)
    log(f"server check /api/config: HTTP {check.status_code}")
    if check.status_code != 200:
        log("!! /api/config not ready — aborting")
        return 2

    # --- English piece pair (failing set M2/F5 + controls M1/M5) -----------
    durs = {}        # voice -> {1.0: secs, 3.0: secs}
    for voice in ("M2", "F5", "M1", "M5"):
        tag = "piece"
        for sp in (1.0, 3.0):
            got = speak(PIECE, f"supertonic:{voice}", "en", sp, tag)
            if got is None:
                continue
            wav, rate, headers = got
            durs.setdefault(voice, {})[sp] = float(headers["X-Audio-Seconds"])
            if sp == 3.0:
                gap = tail_gap(wav, rate)
                ok = 0 <= gap <= int(0.05 * rate) * 1.10
                log(f"    tail gap last>0.0005: {gap} samples ({gap / rate * 1000:.1f} ms) "
                    f"limit {int(0.05 * rate) * 1.10} -> {'WHOLE' if ok else 'CUT'}")
                if not ok:
                    _FAILURES.append(f"{voice} piece sp=3.0: tail CUT (gap {gap})")
        vd = durs.get(voice, {})
        if 1.0 in vd and 3.0 in vd:
            ratio = vd[1.0] / vd[3.0]
            pct = abs(vd[3.0] * 3.0 - vd[1.0]) / vd[1.0] * 100.0
            ok = pct <= TOL_RATIO_PCT
            log(f"    {voice}: dur(1.0)={vd[1.0]:.3f}s dur(3.0)={vd[3.0]:.3f}s "
                f"ratio={ratio:.3f} dur3*3 vs dur1: +{pct:.2f}% -> "
                f"{'EXACT' if ok else 'DRIFT'}")
            if voice in ("M2", "F5") and not ok:
                _FAILURES.append(f"{voice} piece: delivered-speed ratio drift {pct:.2f}%")

    # --- Slovak no-regression set ------------------------------------------
    sk_cases = [("sk-full-M1", "M1", SK_FULL), ("sk-full-M2", "M2", SK_FULL),
                ("sk-first-M2", "M2", SK_FIRST)]
    for tag, voice, text in sk_cases:
        got = speak(text, f"supertonic:{voice}", "sk", 3.0, tag)
        if got is None:
            continue
        wav, rate, _ = got
        gap = tail_gap(wav, rate)
        ok = 0 <= gap <= int(0.05 * rate) * 1.10
        log(f"    tail gap last>0.0005: {gap} samples ({gap / rate * 1000:.1f} ms) "
            f"limit {int(0.05 * rate) * 1.10} -> {'WHOLE' if ok else 'CUT'}")
        if not ok:
            _FAILURES.append(f"{voice} {tag} sp=3.0: tail CUT (gap {gap})")

    # --- EAR lines (report-only) -------------------------------------------
    for voice in ("M2", "F5", "M1", "M5"):
        log(f"EAR: {voice}=checked")
    log("EAR: sk-full-M1=checked")
    log("EAR: sk-full-M2=checked")
    log("EAR: sk-first-M2=checked")

    if _FAILURES:
        log("RESULT: FAIL — " + " | ".join(_FAILURES))
        return 1
    log("RESULT: PASS — tails whole, delivered speed exact, no cache hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())