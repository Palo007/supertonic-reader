"""espeak fuses clitics, and that used to cost the WHOLE sentence.

`Kokoro.word_timings` partitions the model's measured phoneme spans across
the sentence's words by splitting the phoneme stream on spaces. espeak-ng
writes clitics as ONE phoneme word — "for the" comes back as a single
space-free run — so the space count falls short of the word count and the
old code returned `([], "seg-only")` for the entire sentence. Measured on
the live model before the fix: 3 of 7 ordinary EN sentences lost every word
timing that way ("for the", "of the"), which is what made the page's word
highlight vanish mid-paragraph.

Where inside a fused run each word ends is not recoverable, and D3 forbids
guessing it, so `_phoneme_word_groups` locates the fusion exactly instead:
it phonemizes growing prefixes and watches for the append that adds no
phoneme word. The fused words then SHARE the one measured span and carry the
additive `g` key; the page lights them together
(tests/test_word_map_js.py::test_fused_group_lights_both_words_from_either_row).

These cases drive the walk with a stub phonemizer — no model files, no
synthesis — because what is under test is the reconciliation, not espeak.
"""

from __future__ import annotations

import pytest

import engines.kokoro as K


class _Tokenizer:
    """espeak stand-in: every word maps to a token, `fuse` pairs join up."""

    def __init__(self, table: dict[str, str], fuse: set[tuple[str, str]]):
        self.table = table
        self.fuse = fuse

    def phonemize(self, text: str, lang: str) -> str:
        words = text.split()
        out: list[str] = []
        for i, w in enumerate(words):
            tok = self.table.get(w, w)
            if out and i and (words[i - 1], w) in self.fuse:
                out[-1] += tok          # no space: espeak's clitic run
            else:
                out.append(tok)
        return " ".join(out)


class _Kokoro:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def _adapter():
    return K.KokoroEngine.__new__(K.KokoroEngine)   # no __init__: nothing here loads a model


def _groups(words, fuse=(), table=None):
    tok = _Tokenizer(table or {}, set(fuse))
    kok = _Kokoro(tok)
    joined = " ".join(tok.phonemize(" ".join(words), "en-us").split())
    n_ph = len(joined.split(" "))
    return _adapter()._phoneme_word_groups(kok, words, "en-us", n_ph), n_ph


def test_no_fusion_is_one_group_per_word():
    groups, n_ph = _groups(["the", "quick", "brown", "fox"])
    assert n_ph == 4
    assert groups == [[0], [1], [2], [3]]


def test_the_repro_case_for_the_fuses_into_one_group():
    words = ["words", "for", "the", "reader."]
    groups, n_ph = _groups(words, fuse=[("for", "the")])
    assert n_ph == 3           # espeak wrote three phoneme words, not four
    assert groups == [[0], [1, 2], [3]]


def test_two_separate_fusions_in_one_sentence():
    words = ["this", "is", "of", "the", "kind", "for", "the", "reader"]
    groups, n_ph = _groups(words, fuse=[("of", "the"), ("for", "the")])
    assert n_ph == 6
    assert groups == [[0], [1], [2, 3], [4], [5, 6], [7]]


def test_fusion_at_the_very_start():
    words = ["of", "the", "day"]
    groups, _ = _groups(words, fuse=[("of", "the")])
    assert groups == [[0, 1], [2]]


def test_a_run_of_three_words_fuses_into_one_group():
    words = ["out", "of", "the", "box"]
    groups, n_ph = _groups(words, fuse=[("out", "of"), ("of", "the")])
    assert n_ph == 2
    assert groups == [[0, 1, 2], [3]]


def test_walk_that_does_not_reconcile_returns_none_never_a_guess():
    # A phoneme-word count the walk cannot reach: the caller must degrade to
    # seg-only rather than slide words onto spans that are not theirs.
    tok = _Tokenizer({}, set())
    assert _adapter()._phoneme_word_groups(
        _Kokoro(tok), ["a", "b", "c"], "en-us", 2) is None


def test_a_phonemize_failure_abandons_the_walk_quietly():
    class _Boom:
        def phonemize(self, text, lang):
            raise RuntimeError("espeak said no")

    assert _adapter()._phoneme_word_groups(
        _Kokoro(_Boom()), ["a", "b"], "en-us", 2) is None


@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_every_word_lands_in_exactly_one_group(n):
    words = [f"w{i}" for i in range(n)]
    groups, _ = _groups(words)
    assert sorted(i for g in groups for i in g) == list(range(n))
