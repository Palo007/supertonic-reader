"""Tests for detect_lang — Slovak vs English auto-detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from detect_lang import (
    detect_lang,
    detect_lang_detailed,
    detect_lang_runs,
    dominant_lang,
    split_spans,
)


# ── Diacritics → SK ────────────────────────────────────────────────────────

class TestDiacritics:
    def test_slovak_diacritics(self):
        assert detect_lang("Dobrý deň, ako sa máš?") == "sk"

    def test_single_cau(self):
        """Čau (one word, diacritic) → SK."""
        assert detect_lang("Čau") == "sk"

    def test_long_slovak_diacritics(self):
        assert detect_lang("Ďakujem pekne, to je veľmi milé z vašej strany.") == "sk"

    def test_mixed_case_diacritics(self):
        assert detect_lang("DÔBROVOĽNÍK") == "sk"


# ── Plain Slovak (no diacritics) → SK via stopwords ────────────────────────

class TestPlainSlovak:
    def test_ahoj_svet(self):
        """ahoj svet — no diacritics, but 'ahoj' is SK stopword."""
        assert detect_lang("ahoj svet") == "sk"

    def test_plain_slovak_sentence(self):
        """ja som student a mam rad slovensko — no diacritics."""
        assert detect_lang("ja som student a mam rad slovensko") == "sk"


# ── English → EN ───────────────────────────────────────────────────────────

class TestEnglish:
    def test_hello_how_are_you(self):
        assert detect_lang("Hello, how are you?") == "en"

    def test_quick_brown_fox(self):
        assert detect_lang("the quick brown fox jumps over the lazy dog") == "en"

    def test_single_hi(self):
        assert detect_lang("Hi") == "en"

    def test_programming_text(self):
        assert detect_lang("def function(self): return self.value") == "en"


# ── Empty / short / edge cases ─────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_string(self):
        assert detect_lang("") == "en"

    def test_whitespace_only(self):
        assert detect_lang("   ") == "en"

    def test_numbers_only(self):
        assert detect_lang("12345") == "en"

    def test_punctuation_only(self):
        assert detect_lang("...???") == "en"


# ── Mixed text ─────────────────────────────────────────────────────────────

class TestMixed:
    def test_more_english_words(self):
        """Mostly English despite one SK word → EN."""
        assert detect_lang("the cat is on the mat a very good cat") == "en"

    def test_mostly_slovak_words(self):
        """Mostly SK stopwords → SK."""
        assert detect_lang("ja som bol na tom mieste a videl som to") == "sk"


# ── Abbreviations / short forms ────────────────────────────────────────────

class TestAbbreviations:
    def test_atd_napr_c(self):
        """atd. napr. č. — common SK abbreviations, 'č.' has diacritic."""
        assert detect_lang("atd. napr. č.") == "sk"

    def test_tzv_tj(self):
        assert detect_lang("tzv. a tj. sú bežné") == "sk"


# ── Case insensitivity ─────────────────────────────────────────────────────

class TestCaseInsensitive:
    def test_uppercase_english(self):
        assert detect_lang("THE QUICK BROWN FOX") == "en"

    def test_uppercase_slovak(self):
        assert detect_lang("AHOJ AKO SA MAS") == "sk"


# ── Punctuation handling ───────────────────────────────────────────────────

class TestPunctuation:
    def test_slovak_with_punctuation(self):
        assert detect_lang("Ahoj! Ako sa máš? Som v poriadku.") == "sk"

    def test_english_with_punctuation(self):
        assert detect_lang("Hello! How are you? I'm fine.") == "en"


# ── Detailed function ──────────────────────────────────────────────────────

class TestDetailed:
    def test_returns_tuple(self):
        result = detect_lang_detailed("Dobrý deň")
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_returns_debug_dict(self):
        _lang, _score, debug = detect_lang_detailed("Hello world")
        assert isinstance(debug, dict)
        assert "diacritics" in debug
        assert "sk_stopwords" in debug
        assert "en_stopwords" in debug

    def test_sk_has_positive_score(self):
        _lang, score, _debug = detect_lang_detailed("Dobrý deň, ako sa máš?")
        assert score > 0  # positive = SK bias

    def test_en_has_negative_score(self):
        _lang, score, _debug = detect_lang_detailed("Hello, how are you?")
        assert score <= 0  # zero or negative = EN bias


# ── Plain-SK without diacritics (regressions for stopword list bugs) ───────

class TestPlainSkRegressions:
    def test_dnes_idem_do_skoly(self):
        assert detect_lang("Dnes idem do skoly") == "sk"

    def test_mama_ma_rada(self):
        assert detect_lang("Mama ma rada") == "sk"

    def test_velmi_pekne_dakujem(self):
        assert detect_lang("Velmi pekne dakujem") == "sk"

    def test_toto_je_velmi_dobry_napad(self):
        assert detect_lang("Toto je velmi dobry napad") == "sk"

    def test_pracujem_v_skole(self):
        assert detect_lang("pracujem v skole") == "sk"


# ── Diacritic dominance guard ──────────────────────────────────────────────

class TestDiacriticGuard:
    def test_single_loanword_stays_english(self):
        """One 'é' in English text must not flip the verdict to SK."""
        assert detect_lang("The café in Zurich is very good") == "en"


# ── Stopword source hygiene ────────────────────────────────────────────────

class TestStopwordHygiene:
    def test_no_duplicate_stopword_literals(self):
        """Parse module source: SK+EN stopword literals must be unique."""
        import ast
        import detect_lang as mod

        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        literals = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in ("_SK_STOPWORDS", "_EN_STOPWORDS")
                for t in node.targets
            ):
                call = node.value
                assert isinstance(call, ast.Call)
                for elt in call.args[0].elts:
                    assert isinstance(elt, ast.Constant)
                    literals.append(elt.value)
        dupes = {w for w in literals if literals.count(w) > 1}
        assert not dupes, f"duplicate stopword literals: {sorted(dupes)}"

    def test_no_leading_or_trailing_whitespace(self):
        from detect_lang import _EN_STOPWORDS, _SK_STOPWORDS

        for word in _SK_STOPWORDS | _EN_STOPWORDS:
            assert word == word.strip(), f"whitespace-padded entry: {word!r}"

    def test_stopwords_are_plain_ascii(self):
        from detect_lang import _EN_STOPWORDS, _SK_STOPWORDS

        for word in _SK_STOPWORDS | _EN_STOPWORDS:
            assert word.isascii(), f"non-ASCII stopword entry: {word!r}"


# ── A1 regression: a few Slovak words quoted in English prose ─────────────

class TestQuotedSlovakInEnglish:
    def test_english_paragraph_with_three_slovak_words(self):
        """The bug report: English prose quoting a handful of accented Slovak
        words used to outscore every English stopword and read as Slovak."""
        text = (
            "The meeting is tomorrow and we discussed the roadmap with the "
            "team. Peter said prosím and ďakujem before he left the office "
            "for the day, which everyone found charming and polite."
        )
        assert detect_lang(text) == "en"

    def test_genuinely_slovak_paragraph_still_slovak(self):
        """Guards the 24.0 constant: real Slovak prose must still win big."""
        text = (
            "Dnes ráno som sa zobudil skoro a pripravil raňajky pre celú "
            "rodinu. Moja žena povedala, že chce ísť na prechádzku do parku, "
            "kým deti ešte spia. Počasie bolo krásne, slnko svietilo a vtáky "
            "spievali svoje ranné piesne."
        )
        assert detect_lang(text) == "sk"


# ── detect_lang_runs / dominant_lang (item A2) ─────────────────────────────

class TestDetectLangRuns:
    def test_mixed_segments_split_by_language(self):
        segments = [
            "This is English text about things.",
            "Toto je slovenská veta o veciach.",
        ]
        assert detect_lang_runs(segments) == ["en", "sk"]

    def test_short_unclear_segment_inherits_running_language(self):
        segments = [
            "This is clearly English text about the weather today.",
            "Ok.",
            "Another clearly English sentence about the same topic.",
        ]
        assert detect_lang_runs(segments) == ["en", "en", "en"]

    def test_empty_list_in_empty_list_out(self):
        assert detect_lang_runs([]) == []


class TestDominantLang:
    def test_picks_language_covering_most_characters(self):
        segments = ["hi", "a much longer stretch of text than the other one"]
        langs = ["en", "sk"]
        assert dominant_lang(segments, langs) == "sk"

    def test_tie_goes_to_english(self):
        segments = ["aaaa", "bbbb"]
        langs = ["sk", "en"]
        assert dominant_lang(segments, langs) == "en"


# ── split_spans (per-language respelling) ──────────────────────────────────

class TestSplitSpans:
    """The only contract is the round trip: a wrong cut is harmless to the
    caller, a dropped or reordered character is not."""

    @pytest.mark.parametrize("text", [
        "",
        "Hello world",
        "No punctuation here at all",
        "A. B! C? D\nE",
        "Trailing whitespace   ",
        "Ends on a sentence.\n",
        "\n\n\n",
        "   ",
        "Atď. takto to je. Druhá veta tu.",
        "Line one\nLine two\n\nParagraph two",
        "...!!!???",
        "No trailing dot at all here",
    ])
    def test_round_trip(self, text):
        assert "".join(split_spans(text)) == text

    def test_empty_string_gives_empty_list(self):
        assert split_spans("") == []

    def test_splits_at_sentence_and_line_boundaries(self):
        spans = split_spans("First sentence. Second sentence.\nThird line.")
        assert len(spans) == 3
        assert spans[0] == "First sentence. "
        assert spans[1] == "Second sentence.\n"
        assert spans[2] == "Third line."
