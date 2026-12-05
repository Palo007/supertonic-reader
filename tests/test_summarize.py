"""Tests for summarize.py — pure-function style (no fixtures)."""

from __future__ import annotations

from summarize import AVAILABLE_ALGORITHMS, _MAX_CHARS, _truncate, summarize_text


def _ten_sentences_en() -> str:
    parts = [
        "Sentence number one is quite long and detailed for testing purposes.",
        "Sentence number two is also long and detailed for testing purposes here.",
        "Sentence number three continues with similar length and detail here.",
        "Sentence number four adds more content with sufficient length here too.",
        "Sentence number five provides additional content of similar length.",
        "Sentence number six keeps the pattern with enough words to count.",
        "Sentence number seven is another lengthy sentence for testing.",
        "Sentence number eight has enough content to be considered valid.",
        "Sentence number nine adds further text with adequate length here.",
        "Sentence number ten is the final sentence with good length here.",
    ]
    return " ".join(parts)


def _ten_sentences_sk() -> str:
    return " ".join(
        ["Toto je veta cislo jedna s dostatocnym poctom slov na testovanie."] * 10
    )


# ── (a) empty / whitespace ──────────────────────────────────────────


def test_empty_returns_empty():
    assert summarize_text("", lang="en") == ""


def test_whitespace_returns_empty():
    assert summarize_text("   \n\t  ", lang="en") == ""


def test_none_like_returns_empty():
    assert summarize_text(None, lang="en") == ""  # type: ignore[arg-type]


# ── (b) short passthrough ───────────────────────────────────────────


def test_short_text_under_300_chars_passthrough():
    text = "Hello world. This is short."
    assert summarize_text(text, lang="en") == text


def test_few_sentences_passthrough_even_if_longish():
    # 2 sentences, each ~105 chars => total 211 <300 so passthrough,
    # but also need 2 sentences with >300 chars -> make 2 very long.
    s = "This is a very long sentence with many words to exceed the character threshold for testing purposes here."
    text = f"{s} {s}"
    # n=2 <3 so passthrough even though len >300 is false here (211), both conditions trigger
    # make truly >300 with 2 sentences: pad
    text2 = f"{s} {s} Extra padding to push over three hundred characters total length for sure here now."
    # text2 len >300 but n<3 => still passthrough
    assert summarize_text(text2, lang="en") == text2.strip()


def test_single_sentence_passthrough():
    text = " ".join(["word"] * 80) + "."
    assert len(text) >= 300
    assert summarize_text(text, lang="en") == text


# ── (c) english LSA reduces ─────────────────────────────────────────


def test_english_lsa_reduces_ten_to_about_three():
    text = _ten_sentences_en()
    assert len(text) >= 300
    out = summarize_text(text, lang="en", algorithm="lsa", ratio=0.2, sentences=3)
    # count = max(3, int(10*0.2)=2) =3
    assert out.count(".") == 3
    assert len(out) < len(text)
    assert len(out) > 0


# ── (d) slovak / czech path ─────────────────────────────────────────


def test_slovak_path_no_crash():
    text = _ten_sentences_sk()
    out = summarize_text(text, lang="sk", algorithm="lsa", ratio=0.2, sentences=3)
    assert len(out) > 0
    assert out.count(".") == 3


def test_czech_path_no_crash():
    text = _ten_sentences_sk()
    out = summarize_text(text, lang="cs", algorithm="lsa", ratio=0.2, sentences=3)
    assert len(out) > 0


def test_lang_auto_falls_back_to_english():
    text = _ten_sentences_en()
    out = summarize_text(text, lang="auto", algorithm="lsa", ratio=0.2, sentences=3)
    assert len(out) > 0


# ── (e) algorithm smoke ─────────────────────────────────────────────


def test_algorithm_lsa_smoke():
    out = summarize_text(_ten_sentences_en(), lang="en", algorithm="lsa")
    assert len(out) > 0


def test_algorithm_lex_rank_smoke():
    out = summarize_text(_ten_sentences_en(), lang="en", algorithm="lex-rank")
    assert len(out) > 0


def test_algorithm_luhn_smoke():
    out = summarize_text(_ten_sentences_en(), lang="en", algorithm="luhn")
    assert len(out) > 0


def test_algorithm_edmundson_smoke():
    out = summarize_text(_ten_sentences_en(), lang="en", algorithm="edmundson")
    assert len(out) > 0


def test_edmundson_bonus_and_stigma_words_are_not_the_same_set(monkeypatch):
    """The cue method's (bonus - stigma) rating must not be a guaranteed 0.

    The old code set both `bonus_words` and `stigma_words` to
    `parser.document.words` — the identical collection — so every sentence's
    bonus count equalled its stigma count and the cue signal always netted
    to zero. This pins the two as genuinely different, non-empty sets, which
    fails against that old code (there they are equal).
    """
    import sumy.summarizers.edmundson as edmundson_mod

    captured = {}

    class _RecordingEdmundson:
        def __init__(self, stemmer=None):
            self._bonus = ()
            self._stigma = ()
            self._null = ()

        @property
        def bonus_words(self):
            return self._bonus

        @bonus_words.setter
        def bonus_words(self, value):
            self._bonus = list(value)
            captured["bonus"] = self._bonus

        @property
        def stigma_words(self):
            return self._stigma

        @stigma_words.setter
        def stigma_words(self, value):
            self._stigma = list(value)
            captured["stigma"] = self._stigma

        @property
        def null_words(self):
            return self._null

        @null_words.setter
        def null_words(self, value):
            self._null = list(value)

        stop_words = ()

        def __call__(self, document, sentences_count):
            return list(document.sentences)[:sentences_count]

    monkeypatch.setattr(edmundson_mod, "EdmundsonSummarizer", _RecordingEdmundson)

    out = summarize_text(_ten_sentences_en(), lang="en", algorithm="edmundson")
    assert len(out) > 0

    assert captured["bonus"], "bonus_words must not be empty"
    assert captured["stigma"], "stigma_words must not be empty"
    assert set(captured["bonus"]) != set(captured["stigma"])


def test_available_algorithms_contains_expected():
    assert "lsa" in AVAILABLE_ALGORITHMS
    assert "luhn" in AVAILABLE_ALGORITHMS
    assert "lex-rank" in AVAILABLE_ALGORITHMS


# ── (f) ratio / sentences clamping ──────────────────────────────────


def test_ratio_clamped_high():
    text = _ten_sentences_en()
    # ratio 99 -> clamped 0.5 -> count max(3,5)=5
    out = summarize_text(text, lang="en", ratio=99, sentences=3)
    assert out.count(".") == 5


def test_ratio_clamped_low():
    text = _ten_sentences_en()
    # ratio -5 -> clamped 0.05 -> count max(3,1)=3
    out = summarize_text(text, lang="en", ratio=-5, sentences=3)
    assert out.count(".") == 3


def test_sentences_clamped_min_one():
    text = _ten_sentences_en()
    # sentences 0 -> clamped 1, ratio 0.2 -> count max(1,2)=2
    out = summarize_text(text, lang="en", ratio=0.2, sentences=0)
    assert out.count(".") == 2


def test_sentences_large_capped_to_n():
    text = _ten_sentences_en()
    out = summarize_text(text, lang="en", ratio=0.2, sentences=99)
    # count capped to n=10
    assert out.count(".") == 10


# ── (g) truncation ──────────────────────────────────────────────────


def test_truncate_sentence_boundary():
    raw = "Hello. World. " + "x" * 6000
    out = _truncate(raw, 5000)
    assert out == "Hello. World."
    assert len(out) <= 5000


def test_truncate_word_boundary_fallback():
    raw = "a" * 2600 + " " + "b" * 3000
    out = _truncate(raw, 5000)
    assert len(out) == 2600
    assert " " not in out or out.count(" ") == 0  # no trailing space
    assert len(out) <= 5000


def test_truncate_hard_cap_no_boundary():
    raw = "x" * 6000
    out = _truncate(raw, 5000)
    assert len(out) == 5000
    assert len(out) <= _MAX_CHARS


def test_truncate_under_limit_passthrough():
    raw = "Hello world."
    assert _truncate(raw, 5000) == raw


def test_summarize_truncation_hard_cap():
    # build input that would summarize to >5000: many distinct sentences
    # use high ratio + high sentences to force large output
    sentence = "This sentence has enough unique words to be valid for summarization testing purposes here. "
    text = sentence * 300  # ~ 27000 chars, many sentences
    out = summarize_text(text, lang="en", algorithm="lsa", ratio=0.5, sentences=10)
    assert len(out) <= 5000
    assert len(out) > 0
