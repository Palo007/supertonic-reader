"""Slovak softening — `slovak.soften()` and the engine flag that gates it."""

import pytest

import slovak


@pytest.fixture(autouse=True)
def _clear_cache():
    slovak._cache.clear()
    yield
    slovak._cache.clear()


def _has_espeak() -> bool:
    return slovak._get_backend() is not None


# --------------------------------------------------------------------------
# the rule, on words whose Slovak pronunciation is not in doubt
# --------------------------------------------------------------------------

@pytest.mark.parametrize("word, want", [
    # softens: native words, and loan words espeak-ng knows are assimilated
    ("deti", "ďeťi"),
    ("nikto", "ňikto"),
    ("teta", "ťeta"),
    ("otec", "oťec"),
    ("deň", "ďeň"),
    # stays hard: loan words with a hard consonant before a front vowel
    ("hotel", "hotel"),
    ("telefón", "telefón"),
    ("technika", "technika"),
    # `tím` ("team") is the loan word this whole exercise started from. It
    # read as `ťím` here for as long as this file has existed, because
    # espeak-ng softens it and no lexicon on disk has the word at all - not
    # WikiPron, not Wiktionary's respellings, not the kaikki dump. The ear
    # is the only evidence there can be, and it is recorded in
    # `data/sk_ear_verdicts.json`. It ships as a whole word rather than a
    # stem: three letters is far under `MIN_STEM`, and as a prefix it would
    # reach `Timotej`.
    ("tim", "tym"),
    ("tím", "tým"),
    # ...and its forms, which stayed `ťímu` until the builder generated the attested paradigm of a short ear-hard
    # word that no table lists (2026-11-19, user report: tímu, tíme, tímom read soft).
    ("tímu", "týmu"),
    ("tíme", "týme"),
    ("tímom", "týmom"),
    ("tímy", "týmy"),
    ("tímov", "týmov"),
    ("tímami", "týmami"),
    ("tímoch", "týmoch"),
    ("tímový", "týmový"),
    ("tímovej", "týmovej"),
    # kondícia and medit: the user's own Dictionary rulings (kondície -> kondýcie, medit -> medyt), recorded as ear
    # verdicts on 2026-11-19 so every form is fixed, not only the one the Dictionary row names.
    ("kondícia", "kondýcia"),
    ("kondíciou", "kondýciou"),
    ("kondíciami", "kondýciami"),
    ("meditácia", "medytácia"),
    ("meditovať", "medytovať"),
    # nothing to soften at all
    ("list", "list"),
    ("ulica", "ulica"),
])
def test_words(word, want):
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    assert slovak.soften(word) == want


def test_capital_stays_capital():
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    assert slovak.soften("Tím") == "Tým"


def test_punctuation_and_digits_survive():
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    out = slovak.soften("Deti, 4. 9. 2026 — tím!")
    assert "4. 9. 2026" in out
    assert out.startswith("Ďeťi,")
    assert out.endswith("tým!")


def test_empty_text():
    assert slovak.soften("") == ""


# --------------------------------------------------------------------------
# the Dictionary wins
# --------------------------------------------------------------------------

def test_a_hand_spelled_word_is_left_alone():
    """A user entry that already wrote the soft letters must not be re-softened.

    `matemaťika` is the case: espeak-ng reads plain `matematika` with two hard
    consonants, so counting the hand-written `ť` makes the sums disagree and
    the word is returned untouched. Without that, the `te` would soften too.
    """
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    assert slovak.soften("matemaťika") == "matemaťika"


# --------------------------------------------------------------------------
# the built-in "keep this hard" exceptions - the third source of truth
# --------------------------------------------------------------------------

def test_danej_and_kognitivnych_stay_hard():
    """espeak-ng wrongly softens both; the seed file must override it.

    The two take different paths. `kognitivnych` is a `hard_stems` match:
    the whole word is hard by definition, so espeak-ng is never asked - and
    since Supertonic softens plain `ti`/`ni` by itself regardless of what
    espeak-ng says, the stem match also rewrites those letters to `y` (see
    `test_hard_stems_also_rewrites_i_to_y` below). `danej` is a
    `hard_suffixes` match instead - only the ending is known to be hard, so
    espeak-ng is still asked about the rest of the word (there just isn't
    any of it here), and a suffix match never gets the `y` rewrite; see
    `test_suffix_exceptions_are_positional` for where that earlier part
    actually matters.
    """
    assert slovak.soften("danej") == "danej"
    assert slovak.soften("kognitívnych") == "kognytývnych"


def test_a_stem_covers_a_form_not_literally_seeded():
    """The `kognitiv` stem must cover every inflection, not just the two seeded.

    `kognitívnemu` (dative) is not itself in `data/sk_hard_words.json` - only
    its stem is - so this proves prefix matching, not a lucky literal hit.
    """
    assert slovak.soften("kognitívnemu") == "kognytývnemu"


def test_hard_stems_also_rewrites_i_to_y():
    """A `hard_stems` match rewrites its own soft-looking `i` pairs to `y`.

    Supertonic softens plain `ti ni di li` on its own, with no espeak-ng
    involved, so keeping the consonant hard is not enough - the word also
    needs to stop *looking* soft. `y` sounds identical to `i`, but Slovak
    reads `ty ny dy ly` hard, so this is the whole fix. None of these calls
    touch espeak-ng (`_hard_match` short-circuits before `_phonemize`), so
    this runs with or without espeak-ng installed.
    """
    assert slovak.soften("kognitívny") == "kognytývny"
    assert slovak.soften("demokratický") == "demokratycký"
    assert slovak.soften("nikotín") == "nykotýn"
    assert slovak.soften("kandidát") == "kandydát"
    assert slovak.soften("satelitoch") == "satelytoch"
    # ie/ia/iu is a diphthong, not a softening marker - must not be touched
    assert slovak.soften("inžinier") == "inžinier"
    # no n/t/d/l immediately before i/í at all - nothing to swap
    assert slovak.soften("tendencia") == "tendencia"
    # in the seed list but with no i/í pair to rewrite - unchanged
    assert slovak.soften("meteor") == "meteor"
    assert slovak.soften("delta") == "delta"
    assert slovak.soften("jedenásť") == "jedenásť"


def test_a_word_espeak_already_gets_right_is_untouched_by_the_y_rewrite():
    """Words not in `hard_stems` never reach `_harden_word` at all.

    `pozitívny` has the same `-itívny` shape as `kognitívny`, but espeak-ng
    already reads it correctly, so it was never seeded into `hard_stems` -
    and must not be swapped to `pozytývny`.
    """
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    assert slovak.soften("pozitívny") == "pozitívny"


def test_suffix_exceptions_are_positional():
    """A `hard_suffixes` match protects only the ending, not the whole word.

    This is the regression: `-nej` describes what the *ending* sounds like,
    not the word. A word with a genuinely soft consonant earlier on must
    keep it - only the characters inside the matched `nej` are forced hard,
    even where espeak-ng also (wrongly) marks that ending soft.
    """
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    assert slovak.soften("dennej") == "ďennej"
    assert slovak.soften("nedeľnej") == "ňeďeľnej"
    assert slovak.soften("studenej") == "stuďenej"
    assert slovak.soften("jedinej") == "jeďinej"
    # and the rule's original point still holds when there is nothing
    # earlier to protect - the whole word was hard either way.
    assert slovak.soften("danej") == "danej"
    assert slovak.soften("onej") == "onej"


def test_control_words_still_soften():
    """The seed list must not catch words it was never meant to.

    These are unrelated to every seeded stem, word and suffix, so they must
    still go through espeak-ng and come back exactly as before this feature.

    `tím` used to be one of them and is not any more - it is a whole-word
    entry in `hard_words`, and the table at the top of this file is where it
    is pinned now.
    """
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    assert slovak.soften("deti") == "ďeťi"
    assert slovak.soften("ticho") == "ťicho"
    assert slovak.soften("nikto") == "ňikto"
    assert slovak.soften("letieť") == "letieť"
    assert slovak.soften("dedina") == "ďeďina"


def test_dictionary_still_wins_over_a_hard_exception():
    """A hand-spelled soft letter beats the built-in exceptions too.

    `danej` is a seeded hard exception, but a word that already spells the
    soft `ň` by hand has nothing left that could soften (`_candidate` is
    False), so it never even reaches the exceptions check - exactly like the
    Dictionary case above.
    """
    assert slovak.soften("daňej") == "daňej"


def test_missing_exceptions_file_degrades_quietly(monkeypatch, tmp_path):
    monkeypatch.setattr(slovak, "_HARD_WORDS_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(slovak, "_hard_loaded", False)
    monkeypatch.setattr(slovak, "_hard_stems", ())
    monkeypatch.setattr(slovak, "_hard_suffixes", ())
    assert slovak._load_hard_words() == ((), ())
    assert slovak._is_hard_exception("danej") is False


def test_malformed_exceptions_file_degrades_quietly(monkeypatch, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json at all {{{", encoding="utf-8")
    monkeypatch.setattr(slovak, "_HARD_WORDS_PATH", bad)
    monkeypatch.setattr(slovak, "_hard_loaded", False)
    monkeypatch.setattr(slovak, "_hard_stems", ())
    monkeypatch.setattr(slovak, "_hard_suffixes", ())
    assert slovak._load_hard_words() == ((), ())


def test_a_bad_soft_words_entry_costs_only_soft_words(monkeypatch, tmp_path):
    """hard_stems/hard_suffixes already parsed fine when a non-string
    soft_words entry blows up on `.lower()` - that fault must not blank the
    two unrelated tables it happens to share a try block with."""
    import json

    seed = tmp_path / "seed.json"
    seed.write_text(
        json.dumps({
            "hard_stems": ["hotel"],
            "hard_suffixes": ["ista"],
            "soft_words": [123],   # not a string: .lower() raises
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(slovak, "_HARD_WORDS_PATH", seed)
    monkeypatch.setattr(slovak, "_hard_loaded", False)
    monkeypatch.setattr(slovak, "_hard_stems", ())
    monkeypatch.setattr(slovak, "_hard_suffixes", ())
    monkeypatch.setattr(slovak, "_soft_words", frozenset())
    assert slovak._load_hard_words() == (("hotel",), ("ista",))


# --------------------------------------------------------------------------
# no espeak-ng is not an error
# --------------------------------------------------------------------------

def test_without_espeak_the_text_is_unchanged(monkeypatch):
    monkeypatch.setattr(slovak, "_phonemize", lambda words: None)
    assert slovak.soften("deti a tím") == "deti a tím"


def test_the_cache_answers_the_second_time(monkeypatch):
    if not _has_espeak():
        pytest.skip("espeak-ng not installed")
    assert slovak.soften("deti") == "ďeťi"

    calls = []
    monkeypatch.setattr(slovak, "_phonemize",
                        lambda words: calls.append(words) or None)
    assert slovak.soften("deti") == "ďeťi"
    assert calls == []                    # espeak was never asked again


# --------------------------------------------------------------------------
# only the engines that need it get the rewrite
# --------------------------------------------------------------------------

def test_which_engines_ask_for_softening():
    """Supertonic needs it; the espeak-ng engines must not get it twice."""
    from engines.supertonic import SupertonicEngine
    from engines.piper import PiperEngine
    from engines.kokoro import KokoroEngine

    assert "sk" not in SupertonicEngine.capabilities.native_g2p
    assert "sk" in PiperEngine.capabilities.native_g2p
    assert "sk" in KokoroEngine.capabilities.native_g2p
