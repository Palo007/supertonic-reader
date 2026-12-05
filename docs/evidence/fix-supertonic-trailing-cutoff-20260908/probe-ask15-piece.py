# -*- coding: utf-8 -*-
"""Todo 1 completion: the missing ask-1.5 piece column (the "before" state).

The plan's Todo-1 acceptance requires 10 voices x 5 asks x 6 runs on the piece;
task-1-run.log holds the 1.0x refs plus asks {1.4286, 1.3636, 1.3043, 1.25} but
not ask = 1.5 -- the exact ask today's router issues at speed 1.5 and the
tightest duration allocation the model gets. This probe fills that column with
the same method as probe-h025-once.py: natural content = render ms x ask
(core.py:507 divides the duration allocation by speed), compared against the
1.0x medians parsed from task-1-run.log (same evidence run; refs NOT
re-rendered, so the comparison stays inside one dataset).

Expected: the largest negative deltas of the whole sweep -- the reason the
headroom exists. Report-only; the h decision was already made at h = 0.25.

Evidence only. CPU session only.
"""
import re
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Backup\Tools\TTS")

from engines import supertonic as _supertonic

RATE = 44100
STEPS = 8
PIECE = "core-promise territory, not polish."
VOICES = ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5")
RUNS = 6
ASK = 1.5
LOG = r"C:\Backup\Tools\TTS\.cline\evidence\fix-supertonic-trailing-cutoff-20260908\task-1-run.log"


def parse_refs() -> dict[str, float]:
    text = open(LOG, encoding="utf-8", errors="replace").read()
    refs: dict[str, float] = {}
    voice = None
    for line in text.splitlines():
        m = re.match(r"=== (\w+) \[piece\] ===", line.strip())
        if m:
            voice = m.group(1)
            continue
        if voice is None:
            continue
        m = re.match(r"1\.0x\s+runs:.*median=(\d+)ms", line.strip())
        if m:
            refs[voice] = float(m.group(1))
    return refs


def speech_end_ms(wav: np.ndarray, th: float = 0.0005) -> float:
    a = np.abs(np.asarray(wav, dtype=np.float32).squeeze())
    idx = np.flatnonzero(a > th)
    pos = int(idx[-1]) if idx.size else 0
    return pos / RATE * 1000.0


def main() -> None:
    eng = _supertonic.SupertonicEngine()
    sess = eng.cpu_session()
    refs = parse_refs()
    missing = [v for v in VOICES if v not in refs]
    if missing:
        raise SystemExit(f"refs missing from log for: {missing}")
    print(f"session: {sess.name}", flush=True)
    print(f"ask = {ASK:.4f} (h = 0.00, today's before-column); refs from "
          f"task-1-run.log (natural content = render x ask)", flush=True)
    t_start = time.time()

    deltas: dict[str, float] = {}
    for voice in VOICES:
        ends = []
        for _ in range(RUNS):
            with sess.lock:
                out = eng._synthesize_pieces(sess, PIECE, voice, "en",
                                             STEPS, ASK)
            wav = np.asarray(out.wav, dtype=np.float32).squeeze()
            ends.append(speech_end_ms(wav))
        med = statistics.median(ends)
        nat = med * ASK
        d = nat - refs[voice]
        deltas[voice] = d
        print(f"  {voice} {ASK:.4f} runs: {[f'{e:.0f}' for e in ends]}  "
              f"median={med:.0f}ms natural={nat:.0f}ms "
              f"ref1.0={refs[voice]:.0f}ms delta={d:+.0f}ms "
              f"spread={max(ends)-min(ends):.0f}ms", flush=True)

    worst_v = min(deltas, key=deltas.get)
    worst = deltas[worst_v]
    print(f"\n  ask=1.5 (h=0.00): worst median delta = {worst:+.0f}ms "
          f"({worst_v})", flush=True)
    print(f"  Rule: every voice's natural-content median delta >= -150 ms",
          flush=True)
    ok = worst >= -150
    print(f"  h=0.00 {'QUALIFIES' if ok else 'FAILS'} "
          f"(expected FAILS -- this column motivates the headroom)", flush=True)

    print(f"\nwall time: {time.time() - t_start:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
