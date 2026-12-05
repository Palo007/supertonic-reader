# -*- coding: utf-8 -*-
"""Todo 1 supplement: Slovak first-sentence reference block + length baselines.

The main sweep (probe-headroom-choice.py) crashed on cp1252 printing before
the Slovak block rendered, and that block lacked its own 1.0x baseline. This
probe completes it, plus two direct baselines that close the length-axis
question by measurement instead of extrapolation:

  * Slovak first sentence (125 chars, user's news text, softened + quote-
    stripped like the app path) x M2/F5 at asks {1.0, 1.5, 1.3636}, 6 runs.
  * English whole canonical text (89 chars) x M1/M2/F5 at ask 1.0, 3 runs,
    to pair with the sweep's existing 1.5 numbers.
  * Optional diagnostic: Slovak short fragment `Polícia to neuviedla.`
    (softened) x M2/F5 at ask 1.5, 6 runs - length- vs language-driven.

Natural content = render ms x ask (core.py:507 divides the duration
predictor's allocation by speed, so a 1.5x render of the same words is
~2/3 the length). Evidence only; CPU session only.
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
WHOLE = ('Default Navigator insights loading "in minutes" ... '
         "core-promise territory, not polish.")
SLOVAK_FIRST = ("„Od pozorného občana sme dostali videozáznam, na ktorom dospelý "
                "muž vedie dve deti cez železničné priecestie aj napriek "
                "spusteným závorám a blikajúcemu červenému svetlu,“ informovala "
                "polícia, ktorá zábery zverejnila.")
DIAG = "Polícia to neuviedla."
SLOVAK_VOICES = ("M2", "F5")
WHOLE_VOICES = ("M1", "M2", "F5")
RUNS = 6
WHOLE_RUNS = 3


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


def measure(eng, sess, text: str, voice: str, lang: str,
            speed: float, runs: int) -> list[float]:
    ends = []
    for _ in range(runs):
        out = synth(eng, sess, text, voice, lang, speed)
        wav = np.asarray(out.wav, dtype=np.float32).squeeze()
        ends.append(speech_end_ms(wav))
    return ends


def report(eng, sess, label: str, text: str, lang: str, voices,
           asks, runs: int) -> None:
    print(f"\n=== [{label}] ===", flush=True)
    for voice in voices:
        ref = None
        for ask in asks:
            vals = measure(eng, sess, text, voice, lang, ask, runs)
            med = statistics.median(vals)
            if ask == 1.0:
                ref = med
                print(f"  {voice} 1.0    runs: {[f'{e:.0f}' for e in vals]}  "
                      f"median={med:.0f}ms spread={max(vals)-min(vals):.0f}ms",
                      flush=True)
            else:
                nat = med * ask
                delta = nat - ref if ref is not None else float("nan")
                print(f"  {voice} {ask:.4f} runs: {[f'{e:.0f}' for e in vals]}  "
                      f"median={med:.0f}ms natural={nat:.0f}ms "
                      f"delta(vs own 1.0)={delta:+.0f}ms "
                      f"spread={max(vals)-min(vals):.0f}ms", flush=True)


def main() -> None:
    eng = _supertonic.SupertonicEngine()
    sess = eng.cpu_session()
    print(f"session: {sess.name}", flush=True)
    t_start = time.time()

    sk_text = slovak.soften(SLOVAK_FIRST)
    sk_text = sk_text.replace("„", "").replace("“", "").replace("”", "")
    diag_text = slovak.soften(DIAG)
    print(f"slovak first sentence: {len(SLOVAK_FIRST)} -> {len(sk_text)} chars "
          f"after soften+quote-strip", flush=True)
    print(f"diagnostic fragment (softened): {diag_text!r}", flush=True)

    # 1. English whole text at 1.0 baseline (pairs with the sweep's 1.5 block)
    report(eng, sess, "whole 1.0 baseline (89 chars)", WHOLE, "en",
           WHOLE_VOICES, (1.0,), WHOLE_RUNS)

    # 2. Slovak first sentence - the length axis, now with its own baseline
    report(eng, sess, "Slovak first sentence (125 chars)",
           sk_text, "sk", SLOVAK_VOICES, (1.0, 1.5, model_ask(0.10)), RUNS)

    # 3. Optional diagnostic: Slovak short fragment at 1.5
    report(eng, sess, "diagnostic: Polícia to neuviedla. (22 chars, ask 1.5)",
           diag_text, "sk", SLOVAK_VOICES, (1.5,), RUNS)

    elapsed = time.time() - t_start
    print(f"\nwall time: {elapsed:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
