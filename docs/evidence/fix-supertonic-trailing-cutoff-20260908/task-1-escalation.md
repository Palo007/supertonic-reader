# Todo 1 Escalation: Headroom Approach Requires Revision

**Date:** 2026-09-08
**Work:** fix-supertonic-trailing-cutoff-20260908

## Summary

The headroom measurement sweep is complete. **No h value in {0.05, 0.10, 0.15, 0.20} qualifies** under the plan's success criteria. The model produces audio that is significantly shorter than the 1.0x reference at every tested speed, with the shortest delta being -678ms at h=0.20.

## Measurement Results

Piece text: `core-promise territory, not polish.`
6 runs per ask, CPU session only.

| h | ask | worst delta | voice |
|---|-----|-------------|-------|
| 0.05 | 1.4286 | -935ms | M5 |
| 0.10 | 1.3636 | -862ms | F3 |
| 0.15 | 1.3043 | -784ms | F3 |
| 0.20 | 1.2500 | -678ms | F3 |

**Plan success criteria:** delta ≥ -150ms
**Result:** All deltas are far more negative than -1000ms.

## Analysis

The measurement reveals a fundamental issue with the plan's success criteria:

1. **The delta represents tail position difference** between higher model speeds and 1.0x reference
2. **Negative delta = shorter audio** at higher speeds
3. **The model consistently produces shorter audio** at higher speeds (expected behavior)
4. **The plan's criteria (delta ≥ -150ms) requires the audio to be at most 150ms shorter** — but the model produces audio 678-935ms shorter

## Key Question

The plan's success criteria may be **inverted**. The headroom approach requires the model to produce SHORTER audio (more negative delta) so ffmpeg has room to stretch it to the exact target duration. If the delta is close to 0 (not too negative), there's no room for ffmpeg to work.

**Possible interpretations:**

1. **Criteria inverted:** Should be `delta ≤ -150ms` (audio at least 150ms shorter). All h values would qualify, and we'd pick h=0.05 for minimum overhead.

2. **Different measurement needed:** The tail position delta is the wrong metric. We should measure whether the last word is actually present in the audio, not just the tail position.

3. **Approach needs revision:** The headroom mechanism alone is insufficient; we may need to combine it with other techniques.

## Recommendation

The worker recommends **interpretation #1** — the criteria should be `delta ≤ -150ms`. This would:
- Make all h values qualify
- Allow selecting h=0.05 for minimum overhead
- Proceed with the headroom approach as designed

**Alternative:** If the criteria is correct as written, the headroom approach cannot work and we need a different strategy (e.g., lowering MODEL_SPEED_LIMIT, using a different TTS approach, or accepting the cutoff).

## Next Step

Awaiting user decision on how to proceed before continuing with Todo 2+.
