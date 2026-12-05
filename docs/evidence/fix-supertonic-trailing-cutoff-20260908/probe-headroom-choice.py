# -*- coding: utf-8 -*-
"""Todo 1: 10-voice headroom measurement + h decision.

Measures the speech-time tail position of the last audible sample for ALL
10 Supertonic voices across 5 model asks (1.5 and 1.5/(1+h) for h in
{0.05, 0.10, 0.15, 0.20}), 6 runs each, on the CPU session. Each ask is
compared to that voice's own 1.0x median (6 runs). The chosen h is the
smallest where EVERY voice's piece median delta >= -150 ms.

Also measures the whole canonical text for M1/M2/F5 (3 runs, ask 1.5)
and the Slovak first-sentence reference block (length axis, non-gating).

Evidence only. CPU session only (live GPU server untouched).
"""
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Backup\Tools\TTS")

from engines import supertonic as _supertonic
import slovak

RATE = 44100
STEPS = 8
PIECE = "core-promise territory, not polish."
WHOLE = ('Default Navigator insights loading "in minutes" ... '
         "core-promise territory, not polish.")
SLOVAK_FIRST = ("„Od pozorného občana sme dostali videozáznam, na ktorom dospelý "
                "muž vedie dve deti cez železničné priecestie aj napriek "
                "spusteným závorám a blikajúcemu červenému svetlu,“ informovala "
                "polícia, ktorá zábery zverejnila.")
VOICES = ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5")
WHOLE_VOICES = ("M1", "M2", "F5")
SLOVAK_VOICES = ("M2", "F5")
RUNS = 6
WHOLE_RUNS = 3
HS = (0.05, 0.10, 0.15, 0.20)


def model_ask(h: float) -> float:
    return 1.5 / (1 + h)


def speech_end_ms(wav: np.ndarray, th: float = 0.0005) -> float:
    a = np.abs(np.asarray(wav, dtype=np.float32).squeeze())
    idx = np.flatnonzero(a > th)
    pos = int(idx[-1]) if idx.size else 0
    return pos / RATE * 1000.0


def synth(eng, sess, text: str, voice: str, lang: str, speed: float):
    with sess.lock:
        return eng._synthesize_pieces(sess, text, voice, lang, STEPS, speed)


def measure_voice(eng, sess, text: str, voice: str, lang: str,
                  speed: float, runs: int) -> list[float]:
    ends = []
    for _ in range(runs):
        out = synth(eng, sess, text, voice, lang, speed)
        wav = np.asarray(out.wav, dtype=np.float32).squeeze()
        ends.append(speech_end_ms(wav))
    return ends
def main() -> None:
    eng = _supertonic.SupertonicEngine()
    sess = eng.cpu_session()
    print(f"session: {sess.name}", flush=True)
    print(f"piece text: {PIECE!r}", flush=True)
    print(f"runs per ask: {RUNS}", flush=True)
    t_start = time.time()

    results: dict[str, dict[str, list[float]]] = {v: {} for v in VOICES}

    for voice in VOICES:
        print(f"\n=== {voice} [piece] ===", flush=True)
        ref = measure_voice(eng, sess, PIECE, voice, "en", 1.0, RUNS)
        results[voice]["1.0"] = ref
        ref_med = statistics.median(ref)
        print(f"  1.0x  runs: {[f'{e:.0f}' for e in ref]}  median={ref_med:.0f}ms",
              flush=True)
        for h in HS:
            ask = model_ask(h)
            label = f"{ask:.4f}"
            vals = measure_voice(eng, sess, PIECE, voice, "en", ask, RUNS)
            results[voice][label] = vals
            med = statistics.median(vals)
            delta = med - ref_med
            spread = max(vals) - min(vals)
            print(f"  {label} (h={h:.2f}) runs: {[f'{e:.0f}' for e in vals]}  "
                  f"median={med:.0f}ms delta={delta:+.0f}ms spread={spread:.0f}ms",
                  flush=True)

    print("\n=== [whole] ===", flush=True)
    for voice in WHOLE_VOICES:
        vals = measure_voice(eng, sess, WHOLE, voice, "en", 1.5, WHOLE_RUNS)
        med = statistics.median(vals)
        spread = max(vals) - min(vals)
        print(f"  {voice} 1.5 runs: {[f'{e:.0f}' for e in vals]}  "
              f"median={med:.0f}ms spread={spread:.0f}ms", flush=True)

    print("\n=== [Slovak first sentence — length axis reference] ===", flush=True)
    sk_text = slovak.soften(SLOVAK_FIRST)
    # Strip unsupported quote characters (model doesn't support „ “ ”)
    sk_text = sk_text.replace("„", "").replace("“", "").replace("”", "")
    print(f"  soften applied (len {len(SLOVAK_FIRST)} -> {len(sk_text)})", flush=True)
    for voice in SLOVAK_VOICES:
        for ask in (1.5, model_ask(0.10)):
            label = f"{ask:.4f}"
            vals = measure_voice(eng, sess, sk_text, voice, "sk", ask, RUNS)
            med = statistics.median(vals)
            spread = max(vals) - min(vals)
            print(f"  {voice} {label} runs: {[f'{e:.0f}' for e in vals]}  "
                  f"median={med:.0f}ms spread={spread:.0f}ms", flush=True)

    print("\n=== h DECISION ===", flush=True)
    chosen_h = None
    for h in HS:
        ask = model_ask(h)
        label = f"{ask:.4f}"
        worst_delta = float("inf")
        for voice in VOICES:
            ref_med = statistics.median(results[voice]["1.0"])
            med = statistics.median(results[voice][label])
            delta = med - ref_med
            if delta < worst_delta:
                worst_delta = delta
        qualifies = worst_delta >= -150
        print(f"  h={h:.2f} (ask={label}): worst median delta = {worst_delta:+.0f}ms "
              f"{'QUALIFIES' if qualifies else 'FAILS'}", flush=True)
        if qualifies and chosen_h is None:
            chosen_h = h

    if chosen_h is None:
        print("\n  *** NO h in {0.05..0.20} qualifies - escalate to user ***",
              flush=True)
    else:
        print(f"\n  CHOSEN: h = {chosen_h:.2f}", flush=True)
        print(f"  Rule: smallest h in {{0.05..0.20}} where EVERY voice's piece "
              f"median delta >= -150 ms", flush=True)
        print(f"  At h={chosen_h:.2f}: model asks {model_ask(chosen_h):.4f}x, "
              f"ffmpeg does the rest; delivered speed stays exact.", flush=True)

    elapsed = time.time() - t_start
    print(f"\nwall time: {elapsed:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()


