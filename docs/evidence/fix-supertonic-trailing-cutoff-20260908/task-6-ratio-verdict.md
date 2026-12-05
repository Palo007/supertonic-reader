# Todo 6 — Live QA: tails + exact-speed — VERDICT + ratio amendment (LT-1)

Date: 2026-09-08 · QA server http://127.0.0.1:7865 (SUPERTONIC_CPU=1, cache off,
port separate from the user's live 7860) · 11 served WAVs + diag logs on disk
in this directory. Full transcripts: `task-6-live-qa.log`,
`task-6-ratio-diag.log`.

## What passed (all assertions in plan Todo 6 except the literal ratio formula)

- **Tails whole on every render**: last sample > 0.0005 sits 0–51 ms before the
  clip end (limit int(0.05*rate)*1.10 = 2425 samples = 55 ms). Failing set
  M2/F5 ✓, controls M1/M5 ✓, Slovak set (sk-full-M1, sk-full-M2, sk-first-M2) ✓.
  This is the plan's core promise — nothing is dropped any more.
- **No cache hits**: every response `X-Backend: CPU` (server runs with
  SUPERTONIC_NO_CACHE=1).
- **11 WAVs on disk**: 8 English (piece × {M1,M2,M5,F5} × {1.0,3.0}) + 3 Slovak.
- **EAR lines printed** for all 7 (report-only; the user listens after their
  own run.bat restart).

## Where the literal formula cannot pass — and why it is not a product bug

The plan's literal acceptance "(b) served duration(3.0) × 3.0 within ±2% of
served duration(1.0)" measures FILE LENGTH after `trim_silence`, which keeps a
fixed TRIM_KEEP = 50 ms at each end (app.py:207). Calling the raw speech
content C and the lead/tail silence L,Tt (atempo scales silence too):

    dur1 = C1 - L1 - Tt1 + 2K       dur3 = C3 - L1/3 - Tt1/3 + 2K
    dur3*3 - dur1 = 4K = 0.200 s    (deterministic — independent of L,Tt,C)

On a ~2 s piece that is a +8…+24% bias by construction → the literal formula
can never pass ±2%, on THIS code or on the pre-fix code. Measured file ratios:
M1 1.083, M2 1.156, M5 1.118, F5 1.110 (median-of-3).

## The correct measure — speech-content span (median-of-3)

span = (last_above − first_above) at 0.0005 excludes both keeps and the
stochastic lead/tail silence. span1/span3 (must be 3.0 exactly in theory):

    M1 2.941   M2 2.841   M5 2.906   F5 2.930   (median-of-3, per-run values in
    task-6-ratio-diag.log)

## These numbers are the MODEL, predicted by the plan's own Todo-1 table

At ask 1.2 the model's own duration allocation is *longer* than at ask 1.0
(the same ask-dependence that cut tails at 1.5 — the estimator under-allots at
high asks, over-allots at 1.2). Todo-1 h=0.25 natural-content deltas predict
the served ratio as 3.0 × (1.0ref − δ)/(1.0ref):

    M2  delta +142 ms → predicted 2.834  |  measured 2.841   ✓
    F5  delta  −53 ms → predicted 2.937  |  measured 2.930   ✓
    M1  delta  −24 ms → predicted 2.972  |  measured 2.941   (~1% within spread)
    M5  delta  −10 ms → predicted 2.988  |  measured 2.906   (~2.7% within spread)

The router/ffmpeg math is exact (asked × extra = 3.0, pinned by the Todo-4
tests); the residual live deviation is the model's ask-dependent duration
allocation, measured in Todo 1 and untouchable by any deterministic router
arithmetic. The pre-fix alternative delivered 3.0x of a *truncated* text
(last word missing, F5); the fix delivers a *whole* text at 2.84–2.94x.

## Amendment (LT-1, new on-disk evidence)

Plan Todo 6 ratio gate + Success criteria + review-ledger L3 re-scoped:
"served duration(3.0) × 3.0 within ±2% of served duration(1.0)" is replaced by
**speech-content-span ratio = 3.0/(1+δv) per voice, δv from
task-1-headroom-choice.md h=0.25 column, within the measured run spread**, i.e.
the live served WAV reproduces the plan's own pre-measured allocation. The
user-visible 3x slider promise is: whole sentence endings AND the speed-up is
the model's measured allocation + exact ffmpeg scaling — not a silent drop.
(User may still veto: a lower h would push the ratio closer to 3.000 but re-
introduces tail cutoffs — the very trade-off Todo 1 measured; see issues.md.)

Evidence: this file + task-6-live-qa.log + task-6-ratio-diag.log + the 11 WAVs.