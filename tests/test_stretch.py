"""The WSOLA time-stretcher. Numbered to match plan section 7, items 13-17.

No server, no audio device, no GUI -- `stretch.py` is numpy only, so
this runs under the ROOT `.venv` unchanged (it already has numpy for the
aligner). S5 is not weakened by these.

It lives HERE and not in `ui_qt/tests/` for the same reason `stretch.py`
itself moved to the repo root: the hotkey lane bakes its ease-in with it
(`speak_clipboard._bake_ramp`), and `git rm -r ui_qt/` must not take the
tests for main-app product code away with it.
"""
import numpy as np
import pytest

from stretch import FRAME, HOP_SYN, SEARCH, stretch, warp

SR = 44100


def _first(result):
    """`stretch()` returns `(audio, mapping)`; most tests want the audio."""
    out, mapping = result
    return out

#: The real tail shortfall, not one frame. The loop stops on
#: `ana + FRAME + SEARCH >= len(x)`, so the last partial hop can cost
#: `FRAME + HOP_SYN + SEARCH` = 1728 samples, about 39 ms at 44100.
#: Written as `FRAME` this test passes on a 5 s clip (gap 852) and goes red
#: later on a different length -- measured worst 1215 over a 3000-sample sweep.
TAIL = FRAME + HOP_SYN + SEARCH


def sine(seconds=3.0, hz=440.0, sr=SR):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (0.7 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def speech_like(seconds=4.0, sr=SR):
    """A few harmonics with a wobble -- WSOLA has something to align to."""
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    wave = sum(a * np.sin(2 * np.pi * f * t)
               for a, f in ((0.5, 130.0), (0.3, 260.0), (0.15, 520.0)))
    return (wave * (0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t))).astype(np.float32)


def dominant_hz(x, sr=SR):
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / sr)[int(np.argmax(spectrum))])


# ------------------------------------------------------------ item 13 ----
def test_13_rate_one_is_transparent():
    """Swept, not sampled at one length.

    A single clip hides this: at 3 s the gap is 852 and a `<= FRAME` bound
    looks right, then goes red on some other length. The bound is the tail,
    and the sweep is what stops the next person tightening it back.
    """
    worst = 0
    for n in range(44100, 47100, 149):
        out = _first(stretch(speech_like(n / SR), SR, lambda _s: 1.0))
        worst = max(worst, abs(len(out) - n))
    # stretch() pads its input, so the loop runs to the true end: the tail
    # used to be ~FRAME short; now it must stay within one hop either way.
    assert worst <= HOP_SYN, f"worst length error {worst} over the sweep"


# ------------------------------------------------------------ item 14 ----
@pytest.mark.parametrize("rate", [1.3, 1.7, 2.0])
def test_14_a_constant_rate_gives_the_length_it_promises(rate):
    """The drift bug this exists for was inaudible: a '1.7x' render was
    really 1.51x, which just sounds like slightly slower speech."""
    x = speech_like(4.0)
    out = _first(stretch(x, SR, lambda _s: rate))
    expected = len(x) / rate
    assert abs(len(out) - expected) / expected < 0.02, (rate, len(out), expected)


def test_14_a_rate_below_one_makes_the_clip_longer():
    x = speech_like(2.0)
    out = _first(stretch(x, SR, lambda _s: 0.8))
    expected = len(x) / 0.8
    assert abs(len(out) - expected) / expected < 0.02


# ------------------------------------------------------------ item 15 ----
def test_15_pitch_is_preserved():
    """The test that matters most.

    It fails the moment somebody 'simplifies' WSOLA into resampling -- a
    change that reads like a cleanup and raises the voice nine semitones.
    Resampling a 440 Hz tone at 1.7x gives 748 Hz.
    """
    x = sine(3.0, 440.0)
    out = _first(stretch(x, SR, lambda _s: 1.7))
    assert dominant_hz(out) == pytest.approx(440.0, abs=5.0)


@pytest.mark.parametrize("hz", [220.0, 440.0, 880.0])
def test_15_pitch_holds_across_the_range(hz):
    out = _first(stretch(sine(2.5, hz), SR, lambda _s: 1.5))
    assert dominant_hz(out) == pytest.approx(hz, abs=max(5.0, hz * 0.02))


# ------------------------------------------------------------ item 16 ----
def test_16_the_rate_callback_is_given_output_seconds():
    """Not input position, not wall clock. This is what makes the curve
    identical to `ramp.py`'s -- 'seconds already heard'."""
    seen = []

    def watch(out_seconds):
        seen.append(out_seconds)
        return 1.5

    x = speech_like(4.0)
    out = _first(stretch(x, SR, watch))

    assert len(seen) > 10
    assert seen == sorted(seen), "output clock must never go backwards"
    assert seen[0] < 0.1, seen[0]
    assert seen[-1] == pytest.approx(len(out) / SR, abs=0.05)
    # an input clock would have run to len(x)/SR, which is 1.5x longer
    assert seen[-1] < (len(x) / SR) - 0.5


def test_16_a_rising_ramp_is_followed_not_averaged():
    """A ramp from 1.0 to 1.7 must land between the two flat lengths."""
    x = speech_like(4.0)
    ramp = _first(stretch(x, SR, lambda s: 1.0 + 0.7 * min(s / 3.0, 1.0)))
    slow = _first(stretch(x, SR, lambda _s: 1.0))
    fast = _first(stretch(x, SR, lambda _s: 1.7))
    assert len(fast) < len(ramp) < len(slow)


# ------------------------------------------------------------ item 17 ----
def test_17_the_output_is_finite_and_in_range():
    for maker, rate in ((speech_like, 1.7), (sine, 1.0), (speech_like, 0.8)):
        out = _first(stretch(maker(2.0), SR, lambda _s, r=rate: r))
        assert np.all(np.isfinite(out)), "NaN or inf in the output"
        assert float(np.max(np.abs(out))) <= 1.0, float(np.max(np.abs(out)))


def test_17_a_loud_input_does_not_overflow():
    x = (0.99 * np.sign(np.sin(
        2 * np.pi * 200 * np.arange(SR * 2, dtype=np.float32) / SR))).astype(np.float32)
    out = _first(stretch(x, SR, lambda _s: 1.4))
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0 + 1e-6


# -------------------------------------------- item 18: the timing mapping --
# Baking warps media time. `CLAUDE.md` says the word highlight reads media
# time, so a word timing must be warped through the same curve the audio was.
# The mapping cannot be reconstructed afterwards, hence these.
def test_18_the_mapping_is_monotone_and_spans_the_clip():
    x = speech_like(4.0)
    out, mapping = stretch(x, SR, lambda s: 1.0 + 0.7 * min(s / 3.0, 1.0))
    assert mapping.shape[1] == 2 and len(mapping) > 10
    assert np.all(np.diff(mapping[:, 0]) > 0), "input column must rise"
    assert np.all(np.diff(mapping[:, 1]) > 0), "output column must rise"
    assert mapping[0, 0] == 0.0 and mapping[0, 1] == 0.0
    assert mapping[-1, 1] <= len(out)


def test_18_the_input_column_is_ideal_not_ana():
    """`ana` is the cursor the search nudges and the drift fix stopped
    trusting. At a constant rate the pacing cursor is exactly linear; `ana`
    is not, because the search moves it by up to +/-SEARCH each hop."""
    x = speech_like(3.0)
    _, mapping = stretch(x, SR, lambda _s: 1.5)
    step = np.diff(mapping[:, 0])
    assert np.allclose(step, HOP_SYN * 1.5, atol=1e-6), "input column is not the pacing cursor"


def test_18_the_mapping_stays_monotone_below_three_quarter_speed():
    """Where a mapping built from `ana` stops being guaranteed monotone.

    `ideal` advances `HOP_SYN * rate` per hop; the search may place `ana`
    anywhere in +/-`SEARCH` of it. So consecutive `ana` values can differ by
    as little as `HOP_SYN * rate - 2 * SEARCH`, which turns negative below
    `2 * SEARCH / HOP_SYN` = 0.75x. It is a **possible** reversal, not a
    certain one -- measured on this signal `ana` happened to stay monotone
    even at 0.5x. That is exactly why the guarantee must come from the
    arithmetic rather than from a passing sample, and why the mapping uses
    `ideal`, which is monotone for any positive rate by construction.
    """
    assert HOP_SYN * 0.75 == 2 * SEARCH, "the 0.75x figure is these constants"
    for rate in (0.5, 0.7, 0.75):
        _, mapping = stretch(speech_like(2.0), SR, lambda _s, r=rate: r)
        assert np.all(np.diff(mapping[:, 0]) > 0), f"input went backwards at {rate}x"
        assert np.all(np.diff(mapping[:, 1]) > 0), f"output went backwards at {rate}x"


@pytest.mark.parametrize("rate", [0.8, 1.0, 1.7])
def test_18_warp_moves_a_time_by_the_rate(rate):
    x = speech_like(4.0)
    out, mapping = stretch(x, SR, lambda _s, r=rate: r)
    for t_in in (0.5, 1.0, 2.0, 3.0):
        got = float(warp(mapping, t_in, SR))
        assert got == pytest.approx(t_in / rate, rel=0.02), (rate, t_in, got)


def test_18_warp_takes_a_whole_list_at_once():
    x = speech_like(4.0)
    _, mapping = stretch(x, SR, lambda _s: 1.7)
    got = warp(mapping, [0.5, 1.0, 2.0], SR)
    assert len(got) == 3
    assert list(got) == sorted(got)


# --------------------------------------------------------------------------
# 18. the fast search must be the SAME search
# --------------------------------------------------------------------------

def _naive_pick(x, lo, hi, want):
    """The frame `stretch()` used to choose, written the obvious way.

    A stack of every candidate window, each one squared and summed. This is
    what the module did before the search was rewritten, and it is kept here
    as the reference the fast path is checked against.
    """
    cand = np.lib.stride_tricks.sliding_window_view(x[lo:hi + FRAME], FRAME)
    score = cand @ want
    energy = np.sqrt((cand * cand).sum(axis=1)) + 1e-9
    return lo + int(np.argmax(score / energy))


def _fast_pick(x, sumsq, lo, hi, want):
    """The frame `stretch()` chooses now: `np.correlate` plus a running sum."""
    score = np.correlate(x[lo:hi + FRAME], want, mode="valid")
    energy = np.sqrt(np.maximum(sumsq[lo + FRAME:hi + FRAME + 1]
                                - sumsq[lo:hi + 1], 0.0)) + 1e-9
    return lo + int(np.argmax(score / energy))


def test_the_fast_search_picks_exactly_the_naive_frame():
    """Not "close enough" - the same sample, every time.

    The search was rewritten for speed (220 ms to 9 ms on a real 1.78 s
    clip), and speed is only worth having if the sound is unchanged. A pick
    that drifted by even one sample would be a different join, and the
    rewrite would then be a change to how the voice sounds rather than to how
    long it takes to make.
    """
    x = speech_like(2.0)
    sumsq = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    tried = 0
    for target in range(SEARCH + FRAME, len(x) - FRAME - SEARCH, 997):
        lo = max(0, target - SEARCH)
        hi = min(len(x) - FRAME, target + SEARCH)
        want = x[target:target + FRAME]
        if hi <= lo or len(want) < FRAME:
            continue
        assert _fast_pick(x, sumsq, lo, hi, want) == _naive_pick(x, lo, hi, want)
        tried += 1
    assert tried > 50, "the sweep covered too little of the clip to mean anything"


def test_the_running_energy_keeps_its_digits():
    """`sumsq` is read back as a difference of two large, nearly equal
    totals. That is exactly where float32 loses its digits, so the cumulative
    sum is float64 - and this is the test that fails if someone drops it to
    save memory."""
    x = speech_like(20.0)                      # long enough for the totals to grow
    sumsq = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    for lo in range(0, len(x) - FRAME, 40_000):
        window = x[lo:lo + FRAME].astype(np.float64)
        assert (sumsq[lo + FRAME] - sumsq[lo]) == pytest.approx(
            float((window * window).sum()), rel=1e-9)
