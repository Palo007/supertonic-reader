"""WSOLA time-stretch with a rate that changes while the clip plays.

Resampling would change speed AND pitch. This keeps the pitch: it cuts the
signal into overlapping frames, slides each one to where it best continues
the last, and overlap-adds. That is what ffmpeg's atempo does.

The rate is a function of OUTPUT time - "seconds already heard", the clock
CLAUDE.md specifies - so the curve is identical to ramp.py's.
"""
import numpy as np

FRAME = 1024          # ~23 ms at 44100
HOP_SYN = FRAME // 2
SEARCH = 192          # +/- samples WSOLA may slide to find the best join


def _grown(arr: np.ndarray, need: int) -> np.ndarray:
    """Make room without losing what is already written.

    The output is only shorter than the input while the rate stays above 1.
    A rate BELOW 1 stretches time out, so a buffer sized `len(x) + FRAME`
    fills up and the loop stops early - which truncates the clip instead of
    slowing it. Silence at the end is audible, unlike the old drift bug.
    """
    if need <= len(arr):
        return arr
    bigger = np.zeros(max(need, len(arr) * 2), dtype=arr.dtype)
    bigger[:len(arr)] = arr
    return bigger


def stretch(x: np.ndarray, sr: int, rate_at):
    """x: float32 mono. rate_at(out_seconds) -> speed. >1 means faster.

    Returns `(out, mapping)`. `mapping` is an (N, 2) float64 array of
    `[input_sample, output_sample]` pairs, one per synthesis hop (~12 ms).

    **Baking warps the media time axis.** `CLAUDE.md` says the word highlight
    reads media time and the word rows are in media time, so a word timing
    from the timings route points at the wrong moment in a baked clip unless
    it is warped through this same mapping. Reconstructing it afterwards is
    impossible, so it is returned rather than thrown away.

    The input column is **`ideal`, never `ana`**. `ana` is the cursor the WSOLA
    search nudges, and the drift fix below exists precisely because it cannot
    be trusted for pacing. It can also move *backwards*: `ideal` advances
    `HOP_SYN * rate` per hop while the search window is +/-SEARCH, so below
    about 0.75x the advance no longer clears the window. A mapping that goes
    backwards inverts word order in the highlight.
    """
    # The loop stops a frame plus a search window short of the end, so without
    # padding the last ~30 ms of input is never written. Measured on real
    # clips: the final 5-20 ms of the last sound went missing - the soft end
    # of a word, which is exactly what "the last word is cut off" sounds like.
    # Zeros let the loop run to the true end; the output is cut back to where
    # the real input ended, so nothing extra is added.
    n_in = len(x)
    x = np.concatenate([x, np.zeros(FRAME + SEARCH + HOP_SYN * 4, dtype=np.float32)])
    win = np.hanning(FRAME).astype(np.float32)
    out = np.zeros(len(x) + FRAME, dtype=np.float32)
    norm = np.zeros_like(out)
    mapping: list[tuple[float, float]] = []

    # Running sum of squares, so a candidate window's energy is ONE
    # subtraction instead of squaring and summing 1024 samples per candidate.
    # float64 on purpose: this is read back as a difference of two large
    # nearly-equal totals, which is where float32 loses its digits.
    sumsq = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))

    ana = 0          # where we actually read from (search may nudge it)
    ideal = 0.0      # where we SHOULD read from - advances exactly, never drifts
    syn = 0          # where we are writing to
    while True:
        if ana + FRAME + SEARCH >= len(x):
            break
        if syn + FRAME > len(out):
            out = _grown(out, syn + FRAME)
            norm = _grown(norm, syn + FRAME)
        # Recorded BEFORE the writes: this input position is what lands at
        # this output position, which is the pair a timing has to be warped by.
        mapping.append((ideal, float(syn)))
        seg = x[ana:ana + FRAME]
        out[syn:syn + FRAME] += seg * win
        norm[syn:syn + FRAME] += win
        syn += HOP_SYN

        rate = float(rate_at(syn / sr))
        # pacing comes from `ideal` alone. Advancing it from `ana` instead
        # would let each search nudge accumulate, and the clip comes out the
        # wrong length - measured 4.9% short at 1.7x before this was split.
        ideal += HOP_SYN * rate

        # the sound that would naturally have followed the frame we just wrote
        want = x[ana + HOP_SYN:ana + HOP_SYN + FRAME]
        target = int(round(ideal))
        lo = max(0, target - SEARCH)
        hi = min(len(x) - FRAME, target + SEARCH)
        if hi <= lo or len(want) < FRAME:
            ana = target
            continue
        # Cross-correlate `want` against every candidate window in [lo, hi].
        #
        # This used to build the candidates with `sliding_window_view` and
        # multiply the stack by `want`. It read as free - a view, no copying -
        # but the view is strided, so matmul copies it contiguous first: a
        # 1.5 MB copy per hop, 203 hops for one sentence. `np.correlate` does
        # the identical arithmetic in C with no stack at all.
        #
        # Measured on a real 1.78 s Supertonic clip: the search went from
        # 220 ms to 9 ms, and it picks THE SAME frame at every one of the 203
        # hops - 0 differences, not "close enough". This is the same sound.
        score = np.correlate(x[lo:hi + FRAME], want, mode="valid")
        # ...and the energy is now read off `sumsq` rather than recomputed.
        # `maximum(..., 0)` only guards the rounding of a difference that is
        # a sum of squares and therefore cannot really be negative.
        energy = np.sqrt(np.maximum(sumsq[lo + FRAME:hi + FRAME + 1]
                                    - sumsq[lo:hi + 1], 0.0)) + 1e-9
        ana = lo + int(np.argmax(score / energy))  # normalised: loudness cannot win

    good = norm > 1e-6
    out[good] /= norm[good]
    m = np.asarray(mapping, dtype=np.float64).reshape(-1, 2)
    # First hop whose input position is past the real end: everything before
    # its output position is fully overlap-added (two frames cover it).
    past = np.nonzero(m[:, 0] >= n_in)[0] if len(m) else []
    if len(past):
        cut = int(m[past[0], 1])
        out, m = out[:cut], m[:past[0]]
        syn = cut
    return out[:syn], m


def warp(mapping: np.ndarray, input_seconds, sr: int):
    """Move a time from the ORIGINAL clip to where it lands in the baked one.

    Takes and returns seconds. Vectorised, so a whole list of word starts
    warps in one call.
    """
    src = np.asarray(input_seconds, dtype=np.float64) * sr
    if len(mapping) == 0:
        return np.asarray(input_seconds, dtype=np.float64)
    return np.interp(src, mapping[:, 0], mapping[:, 1]) / sr
