# -*- coding: utf-8 -*-
"""Todo 6 ratio diagnosis — is the served *speech* exactly 3x?

The plan's literal assertion (served dur(3.0)*3.0 within ±2% of served dur(1.0))
measures FILE LENGTH, which includes the trim's fixed 50 ms keep at each end
(TRIM_KEEP, app.py:207). Call the raw speech content C1 (at 1.0) and C3 (at
3.0), and lead/tail silence L,Tt with L3=L1/3, Tt3=Tt1/3 (atempo scales
silence too). Then:

  dur1 = C1 - L1 - Tt1 + 2*K      (K = TRIM_KEEP = 0.05)
  dur3 = C3 - L1/3 - Tt1/3 + 2*K
  dur3*3 - dur1 = 4*K = 0.200 s   (deterministic, UNAVOIDABLE with trims)

so on a ~2 s piece the literal ratio is off by ~10% no matter how exact the
speed math is. The right measurement of "the slider still means 3x" is the
speech-CONTENT span: (last_above - first_above) at 0.0005, which excludes
both keeps and the leading/trailing silence:

  span1 = C1,  span3 = C3,  assert span1/span3 == 3.0 (+/- model stochastic
  variance; median-of-3 per the plan's variance rule).

This script re-renders the piece pairs (2 more rounds -> median-of-3), computes
both the literal file ratio and the span ratio per voice, and prints a verdict.
Also checks T (natural duration) consistency: span3*3 vs span1 = T3-T1 noise.
"""
import io
import os
import statistics
import time

import numpy as np
import requests
import soundfile as sf

BASE = os.environ.get("QA_BASE", "http://127.0.0.1:7865")
EVID = os.path.dirname(os.path.abspath(__file__))
FLOOR = 0.0005
PIECE = "core-promise territory, not polish."
VOICES = ("M1", "M2", "M5", "F5")
ROUNDS = 2          # extra rounds -> total 3 pairs per voice


def span(wav: np.ndarray, rate: int) -> float:
    a = np.abs(np.asarray(wav, dtype=np.float32))
    idx = np.flatnonzero(a > FLOOR)
    if idx.size == 0:
        return 0.0
    return (idx[-1] - idx[0]) / rate


def render(voice: str, speed: float, tag: str):
    r = requests.post(
        f"{BASE}/api/speak",
        json={"text": PIECE, "voice": f"supertonic:{voice}", "lang": "en",
              "speed": speed, "total_steps": 8, "response_format": "wav"},
        timeout=300,
    )
    assert r.status_code == 200, (voice, speed, r.status_code, r.text[:200])
    wav, rate = sf.read(io.BytesIO(r.content), dtype="float32")
    return float(r.headers["X-Audio-Seconds"]), span(wav, rate), \
        r.headers.get("X-Backend", "?")


print(f"BASE={BASE} piece={PIECE!r} rounds={ROUNDS}+1", flush=True)
print("voice | dur1   dur3 | span1  span3 | FILE dur3*3/dur1 | SPAN span1/span3", flush=True)

rows = {}
for v in VOICES:
    d1s, d3s, s1s, s3s = [], [], [], []
    for rnd in range(1 + ROUNDS):
        d1, s1, _ = render(v, 1.0, f"r{rnd}")
        d3, s3, _ = render(v, 3.0, f"r{rnd}")
        d1s.append(d1); d3s.append(d3); s1s.append(s1); s3s.append(s3)
        time.sleep(0.2)
    rows[v] = (d1s, d3s, s1s, s3s)
    m1, m3 = statistics.median(d1s), statistics.median(d3s)
    x1, x3 = statistics.median(s1s), statistics.median(s3s)
    file_ratio = (m3 * 3.0) / m1
    span_ratio = x1 / x3
    print(f"{v:4s} | {m1:.3f} {m3:.3f} | {x1:.3f} {x3:.3f} | "
          f"{file_ratio:.4f} | {span_ratio:.4f}", flush=True)
    print(f"      per-run dur1={[round(x,3) for x in d1s]} "
          f"dur3={[round(x,3) for x in d3s]}", flush=True)
    print(f"      per-run span1={[round(x,3) for x in s1s]} "
          f"span3={[round(x,3) for x in s3s]}", flush=True)

print("\nverdict: FILE ratio (literal plan formula) vs SPAN ratio (content):", flush=True)
for v, (d1s, d3s, s1s, s3s) in rows.items():
    m1, m3 = statistics.median(d1s), statistics.median(d3s)
    x1, x3 = statistics.median(s1s), statistics.median(s3s)
    f_ok = abs((m3 * 3.0) / m1 - 1.0) <= 0.02
    s_ok = abs(x1 / x3 - 3.0) / 3.0 <= 0.02
    print(f"  {v}: FILE {m3*3/m1:.4f} {'PASS' if f_ok else 'FAIL (expected: trim bias ~4*TRIM_KEEP)'} | "
          f"SPAN {x1/x3:.4f} {'PASS' if s_ok else 'FAIL'}", flush=True)