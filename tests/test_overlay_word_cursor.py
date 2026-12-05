"""The reading card's word cursor, and the lag it used to have.

The card guesses which word is being said from one number: how far MCI is
into the clip. It buys no server timing rows in any mode, so the guess is
all it has - and the first guess was the browser's fast-mode split, one
equal slice of the clip per word.

That split is **late**, not merely imprecise. Measured against the MMS
forced aligner on 13 real clips this app made - the user's own mixed voice
at their own 1.8x - it sat a mean 0.71 words away from the truth with a bias
of **-0.60**: behind the voice, almost never ahead. That is the reported
fault, in a number.

Two facts explain it and both are in `overlay.word_share()` / `HEAD_TRIM`:

- a long word takes longer to say than a short one;
- a clip is padded with silence at both ends, and the split was spending
  real word-time on the padding.

Characters plus a constant, over the un-padded part of the clip, brings it
to a mean 0.19 words and a bias of -0.02. `tests/fixtures/
overlay_word_times.json` holds the alignment, so the claim is checked here
rather than believed.
"""

from __future__ import annotations

import json
import pathlib

import overlay

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "overlay_word_times.json"


def _cases():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


def _true_index(t: float, ends: list[float]) -> int:
    for i, e in enumerate(ends):
        if t < e:
            return i
    return len(ends) - 1


def _score(pick) -> tuple[float, float, int]:
    """Mean |error|, mean signed error, and the worst lag behind, in words.

    `pick(words, frac)` answers a word index. The clip is sampled 400 times,
    evenly, exactly as a reader watching the card samples it with their eyes.
    """
    errs: list[int] = []
    for case in _cases():
        words = case["text"].split()
        ends = case["word_end"]
        dur = case["clip_seconds"]
        for j in range(400):
            t = dur * j / 400
            errs.append(pick(words, t / dur) - _true_index(t, ends))
    n = len(errs)
    return (sum(abs(e) for e in errs) / n, sum(errs) / n, min(errs))


def _uniform(words, frac):
    return overlay.word_at(len(words), frac)


def _weighted(words, frac):
    return overlay.word_at_weighted([overlay.word_share(w) for w in words], frac)


# ------------------------------------------------- the measured claim


def test_the_old_uniform_split_really_was_behind_the_voice():
    # The fault, kept as a number so the fix cannot be judged against a
    # guess. A negative bias means the cursor is BEHIND what is being said.
    mean_err, bias, worst = _score(_uniform)
    assert mean_err > 0.6
    assert bias < -0.4
    assert worst <= -3


def test_the_weighted_cursor_is_three_times_closer_and_has_no_lag_bias():
    mean_err, bias, worst = _score(_weighted)
    assert mean_err <= 0.25          # measured 0.19
    assert abs(bias) <= 0.10         # measured -0.02: neither behind nor ahead
    assert worst >= -2               # measured -2, against the old -3


def test_the_weighted_cursor_beats_the_uniform_one_on_both_languages():
    # Slovak is in the fixture too. A model tuned on English alone would be
    # a model that helps half of this app's readers.
    for lang in ("en", "sk"):
        cases = [c for c in _cases() if c["lang"] == lang]
        assert cases, lang

        def score(pick, cases=cases):
            errs = []
            for case in cases:
                words = case["text"].split()
                ends, dur = case["word_end"], case["clip_seconds"]
                for j in range(400):
                    t = dur * j / 400
                    errs.append(abs(pick(words, t / dur) - _true_index(t, ends)))
            return sum(errs) / len(errs)

        assert score(_weighted) < score(_uniform), lang


# ------------------------------------------------- the maths itself


def test_a_longer_word_holds_the_cursor_longer():
    assert overlay.word_share("extraordinarily") > overlay.word_share("a")


def test_the_share_is_never_zero_for_a_one_letter_word():
    # A zero-weight word would be skipped over in no time at all, and "a"
    # and "I" are two of the commonest words there are.
    assert overlay.word_share("a") >= 1.0


def test_the_padding_at_both_ends_belongs_to_no_word():
    weights = [overlay.word_share(w) for w in "one two three four".split()]
    # Still inside the leading silence: the first word, not a fraction of it.
    assert overlay.word_at_weighted(weights, 0.0) == 0
    assert overlay.word_at_weighted(weights, overlay.HEAD_TRIM / 2) == 0
    # Inside the trailing silence: the last word is already finished.
    assert overlay.word_at_weighted(weights, 1.0 - overlay.TAIL_TRIM / 2) == 3
    assert overlay.word_at_weighted(weights, 1.0) == 3


def test_out_of_range_positions_are_clamped_not_raised():
    # MCI reports a position past the end for a few ms after a clip ends.
    weights = [1.0, 2.0, 3.0]
    assert overlay.word_at_weighted(weights, 2.5) == 2
    assert overlay.word_at_weighted(weights, -4.0) == 0
    assert overlay.word_at_weighted(weights, None) == 0
    assert overlay.word_at_weighted(weights, "x") == 0
    assert overlay.word_at_weighted([], 0.5) == -1


def test_all_zero_weights_fall_back_to_the_plain_uniform_split():
    # Nothing is known about these words, so an equal slice each is the
    # honest answer - and it must never be a divide by zero.
    n = 4
    for i in range(n):
        frac = overlay.HEAD_TRIM + (1 - overlay.HEAD_TRIM - overlay.TAIL_TRIM) \
            * (i + 0.5) / n
        assert overlay.word_at_weighted([0.0] * n, frac) == i


def test_the_cursor_only_ever_moves_forward_through_a_clip():
    # The card extends its grey "done" run forward and only rebuilds it on a
    # jump backwards. A cursor that went backwards inside one sentence would
    # make it repaint the whole widget, which is the 185 ms this card
    # already paid once.
    weights = [overlay.word_share(w) for w in
               "It is, in my considered opinion, an unnecessarily "
               "complicated arrangement.".split()]
    last = -1
    for j in range(500):
        i = overlay.word_at_weighted(weights, j / 500)
        assert i >= last
        last = i


def test_every_word_of_a_sentence_gets_a_turn():
    words = "The quick brown fox jumps over the lazy dog".split()
    weights = [overlay.word_share(w) for w in words]
    seen = {overlay.word_at_weighted(weights, j / 2000) for j in range(2001)}
    assert seen == set(range(len(words)))
