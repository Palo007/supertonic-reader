# -*- coding: utf-8 -*-
"""Todo 1 escalation step: h = 0.25 once, per the plan's rule.

The corrected re-derivation of task-1-run.log (natural content = render ms x
ask, since core.py:507 divides the duration allocation by speed) shows no h in
{0.05..0.20} passes the >= -150 ms rule: worst deltas -226 (h=0.05, M5), -168
(h=0.10, F3), -179 (h=0.15, F3), -155 (h=0.20, F3). The plan says: run
h = 0.25 once and escalate with the table.

This probe renders ask = 1.5/1.25 = 1.2 x 6 runs x 10 voices and compares
against the 1.0x medians parsed from task-1-run.log (the same evidence run --
refs are NOT re-rendered, so the comparison stays inside one dataset).
The log's own `=== h DECISION ===` lines compared render-ms across asks
(a unit bug) and are superseded by this corrected derivation.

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
H = 0.25
ASK = 1.5 / (1 + H)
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
    print(f"h = {H} once; ask = {ASK:.4f}; refs from task-1-run.log "
          f"(natural content = render x ask)", flush=True)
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
    ok = worst >= -150
    print(f"\n  h={H:.2f} (ask={ASK:.4f}): worst median delta = {worst:+.0f}ms "
          f"({worst_v}) -> {'QUALIFIES' if ok else 'FAILS'}", flush=True)
    print(f"  Rule: every voice's natural-content median delta >= -150 ms",
          flush=True)
    print(f"  CHOSEN: h = {H:.2f}" if ok else
          f"  NO h in {{0.05..0.25}} qualifies - escalate with the table",
          flush=True)

    print(f"\nwall time: {time.time() - t_start:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
