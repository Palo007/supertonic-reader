"""What the respelling engine must get right before it touches the model."""

from __future__ import annotations

import json
import unicodedata

import pytest

from conftest import book, entry
from respelling import (
    apply_respelling,
    apply_respelling_detailed,
    compile_pattern,
    load_dictionary,
    save_dictionary,
)


def say(text, entries, lang="sk", enabled=True):
    """Run one text through a throwaway word list."""
    return apply_respelling(text, lang, book(entries, enabled))


# --------------------------------------------------------------------------
# word boundaries
# --------------------------------------------------------------------------

def test_whole_word_only():
    rows = [entry("cat", "kat")]
    assert say("cat", rows) == "kat"
    assert say("category", rows) == "category"
    assert say("bobcat", rows) == "bobcat"


def test_word_with_trailing_dot_matches_at_end_of_sentence():
    rows = [entry("atd.", "a tak ďalej")]
    assert say("koniec atd.", rows) == "koniec a tak ďalej"
    assert say("reč.", rows) == "reč."


def test_dotted_word_does_not_match_inside_another_word():
    rows = [entry("č.", "číslo")]
    assert say("č. 5", rows) == "číslo 5"
    assert say("reč. 5", rows) == "reč. 5"


# --------------------------------------------------------------------------
# case
# --------------------------------------------------------------------------

def test_case_insensitive_by_default():
    rows = [entry("atd.", "a tak ďalej")]
    assert say("AtD.", rows) == "a tak ďalej"
    assert say("ATD.", rows) == "a tak ďalej"


def test_case_sensitive_opt_in():
    rows = [entry("Č", "veľké če", case_sensitive=True)]
    assert say("Č", rows) == "veľké če"
    assert say("č", rows) == "č"


# --------------------------------------------------------------------------
# ordering and single pass
# --------------------------------------------------------------------------

def test_longest_match_wins():
    rows = [entry("Dr.", "Doctor"), entry("Dr. Smith", "Doctor Smith")]
    assert say("Dr. Smith", rows) == "Doctor Smith"
    assert say("Dr. Jones", rows) == "Doctor Jones"


def test_dotted_form_wins_over_bare_form():
    rows = [entry("atd", "a tak ďalej"), entry("atd.", "a tak ďalej bodka")]
    assert say("atd.", rows) == "a tak ďalej bodka"
    assert say("atd tam", rows) == "a tak ďalej tam"


def test_replacement_is_not_scanned_again():
    rows = [entry("x", "x y"), entry("y", "z")]
    assert say("x", rows) == "x y"           # not "x z"


def test_applying_twice_is_stable_for_plain_rows():
    rows = [entry("atd.", "a tak ďalej")]
    once = say("atd.", rows)
    assert say(once, rows) == once


# --------------------------------------------------------------------------
# unicode
# --------------------------------------------------------------------------

def test_decomposed_input_matches_composed_entry():
    rows = [entry("é", "e s dĺžňom")]
    decomposed = "é"
    assert unicodedata.normalize("NFD", "é") == decomposed
    assert say(decomposed, rows) == say("é", rows) == "e s dĺžňom"


def test_slovak_diacritics_survive():
    rows = [entry("macka", "mačka")]
    out = say("moja macka spí", rows)
    assert out == "moja mačka spí"
    assert unicodedata.normalize("NFC", out) == out


def test_diacritic_letters_count_as_word_characters():
    rows = [entry("dost", "dosť")]
    assert say("dosť", rows) == "dosť"       # already spelled out, no match
    assert say("dostal", rows) == "dostal"   # not a whole word


# --------------------------------------------------------------------------
# filters and edge cases
# --------------------------------------------------------------------------

def test_language_filter():
    rows = [entry("atd.", "a tak ďalej", lang="sk")]
    assert say("atd.", rows, lang="sk") == "a tak ďalej"
    assert say("atd.", rows, lang="en") == "atd."


def test_there_is_no_wildcard_language():
    """A row belongs to one language. `*` is not a language, so it never fires."""
    rows = [entry("etc.", "et cetera", lang="*")]
    assert say("etc.", rows, lang="en") == "etc."
    assert say("etc.", rows, lang="sk") == "etc."


def test_same_word_can_mean_different_things_per_language():
    rows = [entry("no", "nie", lang="sk"), entry("no", "nope", lang="en")]
    assert say("no", rows, lang="sk") == "nie"
    assert say("no", rows, lang="en") == "nope"
    assert say("no", rows, lang="de") == "no"


def test_other_languages_are_invisible_to_the_pattern():
    rows = [entry("atd.", "a tak ďalej", lang="sk"),
            entry("etc.", "et cetera", lang="en")]
    assert say("atd. etc.", rows, lang="sk") == "a tak ďalej etc."
    assert say("atd. etc.", rows, lang="en") == "atd. et cetera"


def test_disabled_entry_is_skipped():
    rows = [entry("macka", "mačka", enabled=False)]
    assert say("macka", rows) == "macka"


def test_global_switch_off_returns_text_untouched():
    rows = [entry("atd.", "a tak ďalej")]
    assert say("atd.", rows, enabled=False) == "atd."


@pytest.mark.parametrize("value", [None, "", "   "])
def test_empty_input_never_raises(value):
    rows = [entry("atd.", "a tak ďalej")]
    out = say(value, rows)
    assert out == (value or "")


def test_empty_dictionary_returns_input():
    assert say("atd. napr.", []) == "atd. napr."


def test_detailed_reports_replacement_count():
    rows = [entry("atd.", "a tak ďalej"), entry("napr.", "napríklad")]
    text, hits = apply_respelling_detailed("atd. a napr. a atd.", "sk",
                                           book(rows))
    assert hits == 3
    assert "napríklad" in text


def test_compile_pattern_is_empty_when_nothing_applies():
    pattern, exact, fold = compile_pattern([entry("atd.", "x", lang="en")], "sk")
    assert pattern is None
    assert not exact and not fold


# --------------------------------------------------------------------------
# the file on disk
# --------------------------------------------------------------------------

def test_seeded_file_has_the_slovak_abbreviations(isolated_dict):
    isolated_dict(book([entry("atd.", "a tak ďalej"),
                        entry("napr.", "napríklad")]))
    data = load_dictionary()
    words = {e["word"] for e in data["entries"]}
    assert {"atd.", "napr."} <= words
    assert data["enabled"] is True


def test_save_then_load_round_trips(isolated_dict):
    saved = save_dictionary(book([entry("tzv.", "takzvaný")]))
    assert saved["entries"][0]["word"] == "tzv."
    assert load_dictionary()["entries"][0]["replacement"] == "takzvaný"


def test_save_normalizes_to_nfc(isolated_dict):
    save_dictionary(book([entry("é", "écko")]))
    row = load_dictionary()["entries"][0]
    assert row["word"] == "é"
    assert row["replacement"] == "écko"


def test_broken_file_falls_back_instead_of_crashing(isolated_dict):
    from conftest import DICT_PATH
    DICT_PATH.write_text("{ this is not json", encoding="utf-8")
    import respelling
    respelling._cache.clear()
    data = load_dictionary()
    assert data["entries"] == []
    assert apply_respelling("atd.", "sk") == "atd."


def test_file_backed_apply_uses_the_saved_rows(isolated_dict):
    isolated_dict(book([entry("macka", "mačka")]))
    assert apply_respelling("macka", "sk") == "mačka"


def test_large_dictionary_compiles_quickly():
    import time
    rows = [entry(f"word{i}", f"slovo{i}") for i in range(2000)]
    t0 = time.perf_counter()
    pattern, _, _ = compile_pattern(rows, "sk")
    elapsed = time.perf_counter() - t0
    assert pattern is not None
    assert elapsed < 2.0
    assert apply_respelling("word1999 here", "sk", book(rows)) == "slovo1999 here"


def test_regex_metacharacters_in_a_word_are_literal():
    rows = [entry("a+b", "a plus b")]
    assert say("a+b", rows) == "a plus b"
    assert say("aaab", rows) == "aaab"


def test_json_file_stays_valid_after_save(isolated_dict):
    from conftest import DICT_PATH
    save_dictionary(book([entry("tj.", "to je")]))
    json.loads(DICT_PATH.read_text(encoding="utf-8"))


def test_czech_dictionary_rows_apply_to_czech_only():
    rows = [entry("ahoj", "ahój", lang="cs"), entry("ahoj", "SK", lang="sk")]
    assert say("ahoj světe", rows, lang="cs") == "ahój světe"
    assert say("ahoj svet", rows, lang="sk") == "SK svet"


def test_slovak_rows_never_touch_czech_text():
    rows = [entry("macka", "mačka", lang="sk")]
    assert say("macka", rows, lang="cs") == "macka"
