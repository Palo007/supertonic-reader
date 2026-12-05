# Todo 1 — 10-voice headroom measurement + h decision

**Verdict: `CHOSEN: h = 0.25`** (model ask = 1.5/1.25 = **1.2**; ffmpeg does the
complement). No smaller tested h passes the plan's rule.

Date: 2026-09-08 · CPU session only · evidence logs in this directory

## Method (and the unit correction that governs this file)

Speech time is measured as last-sample-above-0.0005 (`pos/RATE*1000`). The
supertonic core divides the duration-predictor allocation by the asked speed
(`.venv/Lib/site-packages/supertonic/core.py:507`), so a render at ask `a`
holds `render_ms x a` of natural content. Every delta below is therefore
**natural-content delta = median_render x ask − same-voice 1.0x median**, from
median-of-6 (piece) / median-of-3 (whole) runs, per the plan's variance rule.

> **Supersedes the raw logs' in-band "h DECISION" lines** (`task-1-run.log`)
> and `task-1-escalation.md`: those compared render-ms across asks (a unit bug
> — render-ms at 1.43x vs render-ms at 1.0x). The corrected numbers are the
> ones in the tables here; the logs' per-run values are unchanged and remain
> the raw proof. See `issues.md` (2026-09-08, unit bug) for the post-mortem.

## Piece table — `core-promise territory, not polish.` (35 chars)

Median render ms / natural-content delta vs own 1.0x median.

| voice | 1.0x ref | ask 1.5000 (h=0.00) | 1.4286 (h=0.05) | 1.3636 (h=0.10) | 1.3043 (h=0.15) | 1.2500 (h=0.20) | 1.2000 (h=0.25) |
|---|---|---|---|---|---|---|---|
| M1 | 2555 | 1660 / −65 | 1853 / +92 | 1859 / −20 | 1921 / −49 | 2015 / −36 | 2109 / −24 |
| M2 | 2428 | 1466 / −229 | 1638 / −88 | 1666 / −156 | 1837 / −32 | 1938 / −5 | 2142 / +142 |
| M3 | 2207 | 1481 / +15 | 1619 / +106 | 1627 / +12 | 1679 / −17 | 1751 / −18 | 1904 / +78 |
| M4 | 2484 | 1551 / −157 | 1633 / −151 | 1712 / −150 | 1799 / −138 | 1925 / −78 | 2084 / +17 |
| M5 | 2589 | 1654 / −108 | 1654 / −226 | 1857 / −57 | 1987 / +3 | 2023 / −60 | 2149 / −10 |
| F1 | 2466 | 1568 / −113 | 1725 / −2 | 1824 / +21 | 1866 / −32 | 2062 / +112 | 2221 / +199 |
| F2 | 2368 | 1555 / −35 | 1644 / −19 | 1741 / +6 | 1764 / −67 | 1996 / +127 | 1913 / −72 |
| F3 | 2771 | 1768 / −118 | 1874 / −94 | 1909 / −168 | 1987 / −179 | 2093 / −155 | 2250 / −71 |
| F4 | 2292 | 1439 / −133 | 1602 / −3 | 1642 / −53 | 1714 / −56 | 1815 / −23 | 1879 / −37 |
| F5 | 2525 | 1578 / −158 | 1687 / −115 | 1793 / −80 | 1857 / −103 | 1963 / −71 | 2060 / −53 |

Sources: 1.0x refs + h=0.05..0.20 → `task-1-run.log`; h=0.00 →
`task-1-ask15-piece.log`; h=0.25 → `task-1-h025-run.log`.

## Rule trace (every voice's natural-content median delta ≥ −150 ms)

| h | ask | worst voice | worst delta | verdict |
|---|---|---|---|---|
| 0.00 (before) | 1.5000 | M2 | −229 | FAIL — today's column, motivates the fix |
| 0.05 | 1.4286 | M5 | −226 | FAIL |
| 0.10 | 1.3636 | F3 | −168 | FAIL |
| 0.15 | 1.3043 | F3 | −179 | FAIL |
| 0.20 | 1.2500 | F3 | −155 | FAIL |
| **0.25** | **1.2000** | **F2** | **−72** | **PASS — CHOSEN** |

Notes: h=0.10..0.20 fail marginally (−155..−179, within ~1x of those voices'
run-to-run spread, 100–592 ms); h=0.25 clears the rule with 2x margin. Where
the rule is ambiguous between h=0.25 and re-running marginal cells, the plan's
own fallback ("run h = 0.25 once") is what executed, and more headroom is also
the safer direction for tail preservation. At delivered 3.0x, h=0.25 asks the
model 1.2 and ffmpeg stretches 2.5x (`atempo=2.0,atempo=1.25` chain —
`app.py:182-189` already handles it; `MODEL_SPEED_LIMIT` stays 1.5).

## Whole canonical text (89 chars) — median-of-3, ask 1.5

| voice | render@1.5 | natural = x1.5 | 1.0x ref (sk-reference run) | delta |
|---|---|---|---|---|
| M1 | 4272 | 6408 | 6536 | −128 |
| M2 | 4207 | 6311 | 6110 | +201 |
| F5 | 4044 | 6066 | 6257 | −191 |

≈ 68–72 ms/char of natural content — matches the piece's rate; the earlier
"4.2 s whole-text reading" anomaly is fully closed (no length-driven
truncation at these asks; content is whole, allocation is the variable).

## Length-axis reference — Slovak first sentence (does NOT gate h)

User news text, first sentence: **216 chars (214 after soften + quote-strip)**
— the plan's "125 chars" estimate was wrong; recorded here as the correction.
Baseline 1.0x + asks 1.5/1.3636, M2/F5, 6 runs (`task-1-sk-reference-run2.log`):

| voice | 1.0x ref | ask 1.5 → natural | delta | ask 1.3636 → natural | delta |
|---|---|---|---|---|---|
| M2 | 18326 | 11961 → 17942 | −384 | 13161 → 17941 | −385 |
| F5 | 18154 | 11965 → 17948 | −206 | 13223 → 18031 | −123 |

All deltas ≤ ~2.1% of an 18 s read and within the rows' own spread
(322–631 ms): long Slovak pieces already fit at every tested ask. The optional
22-char diagnostic `Polícia to neuviedla.` at ask 1.5 renders 1046–1102 ms
natural (71–75 ms/char, same rate as the English piece) — **verdict: the
truncation risk is ask-driven (duration allocation), not language-driven, and
length-independent at these sizes.** Never gated on, per the plan.

## Wall time

- `task-1-run.log` sweep: 342.4 s (10 voices x 5 rows + whole + Slovak)
- `task-1-h025-run.log`: 44.8 s · `task-1-ask15-piece.log`: 37.6 s
- `task-1-sk-reference-run2.log`: 151.9 s

## Decision

**`CHOSEN: h = 0.25`** — the smallest tested headroom whose every-voice
natural-content median delta clears −150 ms (worst −72 ms, F2). Todos 2-6
consume this value; Todo 6 re-verifies the served tail live on M2/F5 + M1/M5
and the Slovak set.
