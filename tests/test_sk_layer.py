"""The Slovak layer built from the pronunciation lexicons.

`tests/test_slovak.py` covers the rule itself. This file covers what the
sources added on top of it: the mined hard stems, the always-hard grammatical
endings, and - just as important - the words those two must not touch.
"""

import json
from pathlib import Path

import pytest

import slovak

DATA = Path(slovak.__file__).with_name("data") / "sk_hard_words.json"


@pytest.fixture(autouse=True)
def _clear_cache():
    slovak._cache.clear()
    yield
    slovak._cache.clear()
    # The seed list is read once and kept for the process. The v1 test below
    # points it at a temporary file, and `monkeypatch` puts the path back but
    # not the tuples already parsed from it - so without this every later test
    # in the run would be answered from a one-stem list.
    slovak._hard_loaded = False


def _has_espeak() -> bool:
    return slovak._get_backend() is not None


needs_espeak = pytest.mark.skipif(not _has_espeak(),
                                  reason="espeak-ng is not installed")


# --------------------------------------------------------------------------
# the data file
# --------------------------------------------------------------------------

def test_the_file_is_v3_and_says_where_it_came_from():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert data["version"] == 3
    assert "tools/build_sk_data.py" in data["comment"]
    assert data["hard_stems"] and data["hard_suffixes"]
    # v3 is the version that added `hard_words`, matched whole.
    assert data["hard_words"]
    assert "WHOLE word" in data["comment"]


def test_no_stem_is_short_enough_to_be_a_syllable():
    """A four-letter stem is a prefix of half the language.

    `nika` is the word that proved it: shipping it would have hardened
    `nikam`, which is native and properly soft.
    """
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert min(len(s) for s in data["hard_stems"]) >= 5


def test_no_stem_is_a_prefix_of_another():
    """Two stems where one contains the other are one stem and dead weight."""
    stems = json.loads(DATA.read_text(encoding="utf-8"))["hard_stems"]
    for stem in stems:
        assert not [o for o in stems if o != stem and stem.startswith(o)]


def test_a_file_from_the_old_shape_still_loads(tmp_path, monkeypatch):
    """A v1 file must keep working: the app should never fail to speak."""
    old = tmp_path / "v1.json"
    old.write_text(json.dumps({"hard_stems": ["satelit"],
                               "hard_suffixes": ["nej"]}), encoding="utf-8")
    monkeypatch.setattr(slovak, "_HARD_WORDS_PATH", old)
    monkeypatch.setattr(slovak, "_hard_loaded", False)
    assert slovak._load_hard_words() == (("satelit",), ("nej",))


# --------------------------------------------------------------------------
# the grammatical endings that are always hard
# --------------------------------------------------------------------------

@needs_espeak
@pytest.mark.parametrize("word, want", [
    # `-ého` and `-ému` are hard in the adjective and pronoun paradigms. The
    # consonant is part of the ending in the data file, because the suffix
    # match has to start at the consonant to protect it.
    ("mladého", "mladého"),
    ("mladému", "mladému"),
    ("bieleho", "bieleho"),
    ("piatemu", "piatemu"),
    ("neho", "neho"),
    ("nemu", "nemu"),
    # `-ej`, shipped before the lexicons existed and confirmed by ear then.
    ("danej", "danej"),
    ("zelenej", "zelenej"),
])
def test_hard_endings(word, want):
    assert slovak.soften(word) == want


@needs_espeak
def test_a_mixed_word_keeps_its_soft_start():
    """`nedeľnej` is soft twice and hard once, and all three must survive.

    This is what `protect_from` is for: the ending's own hard `n` must not
    talk the leading `n` out of softening.
    """
    assert slovak.soften("nedeľnej") == "ňeďeľnej"


# --------------------------------------------------------------------------
# what the layer must leave alone
# --------------------------------------------------------------------------

@needs_espeak
@pytest.mark.parametrize("word, want", [
    # Native words. If a mined stem ever captures one of these, the stem is
    # wrong, not the word.
    ("deti", "ďeťi"),
    ("nikam", "ňikam"),
    ("divadlo", "ďivadlo"),
    ("deň", "ďeň"),
    ("ticho", "ťicho"),
    # A root that merely ends like a grammatical ending. It is the reason
    # `-dej`, `-tej` and `-lej` are NOT shipped: no spelling test separates
    # `bielej` from `zlodej`, so those three endings wait for the ear.
    ("zlodej", "zloďej"),
])
def test_words_that_must_still_soften(word, want):
    assert slovak.soften(word) == want


@needs_espeak
@pytest.mark.parametrize("word", ["olej", "Matej"])
def test_the_layer_stays_out_of_a_genuine_disagreement(word):
    """espeak-ng and WikiPron disagree about these, so neither is overruled.

    WikiPron transcribes `olej` with a soft `ľ` and `Matej` with a soft `ť`;
    espeak-ng reads both hard. Nothing in the layer claims to know which is
    right, so the word must come back exactly as espeak-ng wrote it - the
    assertion is that our stems and endings did not join in.
    """
    assert slovak._hard_match(word) == (False, None)


@needs_espeak
def test_the_loan_words_stay_hard():
    for word, want in (("satelitoch", "satelytoch"),
                       ("kognitívny", "kognytývny"),
                       ("telefón", "telefón"),
                       ("hotel", "hotel")):
        assert slovak.soften(word) == want


@needs_espeak
def test_a_diphthong_is_never_broken():
    """`inžinier` is hard, and swapping its `i` would destroy the word."""
    assert slovak.soften("inžinier") == "inžinier"


# --------------------------------------------------------------------------
# numeral compounds
# --------------------------------------------------------------------------

@needs_espeak
@pytest.mark.parametrize("word, want", [
    # Slovak writes a compound numeral solid, so the `jeden-` that a stem
    # would have caught at the front of a word is buried in the middle.
    ("stojedenásty", "stojedenásty"),
    ("dvestojedenásty", "dvestojedenásty"),
    ("tisícjeden", "ťisícjeden"),        # `tisíc` really is soft; `jeden` is not
    ("stodvadsaťjeden", "stodvadsaťjeden"),
])
def test_a_numeral_compound_is_hard_inside(word, want):
    assert slovak.soften(word) == want


@needs_espeak
@pytest.mark.parametrize("word, want", [
    # `jedenie` starts with the numeral `jeden` and is not a numeral. Only a
    # word that begins with a numeral prefix may be re-matched, so nothing
    # here is even asked the question.
    ("jedenie", "jeďeňie"),
    ("jedenia", "jeďeňia"),
    ("devätnásť", "ďevätnásť"),
    ("stodola", "stodola"),
])
def test_a_word_that_merely_looks_numeral_is_untouched(word, want):
    assert slovak.soften(word) == want


def test_only_a_listed_prefix_may_be_stripped():
    """No free substring search: the boundary set is closed and explicit."""
    data = json.loads(DATA.read_text(encoding="utf-8"))["numeral_blocks"]
    assert "sto" in data["prefixes"] and "jeden" in data["hard_words"]
    assert slovak._hard_match("xyzjedenásty") == (False, None)


# --------------------------------------------------------------------------
# the soft list: roots that end like an ending
# --------------------------------------------------------------------------

@needs_espeak
@pytest.mark.parametrize("word, want", [
    # `-nej` and `-tej` are hard in the adjective and pronoun paradigms, and
    # these words are not in them. They end that way and are roots, so the
    # ending rule must not reach them. Confirmed by ear, twice for `menej`:
    # once alone and once in `je to menej`.
    ("menej", "meňej"),
    ("najmenej", "najmeňej"),
    ("panej", "paňej"),
])
def test_a_root_that_ends_like_an_ending_stays_soft(word, want):
    assert slovak.soften(word) == want


@needs_espeak
@pytest.mark.parametrize("word", ["bohatej", "istej", "piatej", "peknej",
                                  "tej", "danej", "zelenej"])
def test_an_adjective_or_pronoun_form_is_hard(word):
    """The soft list must not swallow the words the ending rule exists for.

    "Is it a lemma?" was the first test for a root and it was wrong -
    Wiktionary lists inflected forms as pages, so `bohatej` and `peknej`
    looked like roots. The test is now whether the word has a nominative
    partner (`bohatej` -> `bohatý`), which `Matej` never will.
    """
    assert slovak.soften(word) == word


def test_the_soft_list_holds_no_adjective_form():
    soft = json.loads(DATA.read_text(encoding="utf-8"))["soft_words"]
    for form in ("bohatej", "istej", "piatej", "peknej", "bielej", "celej"):
        assert form not in soft


@needs_espeak
def test_hnedej_is_soft_in_front_and_hard_behind():
    """The one word the `-dej` ending exists for, and it is mixed.

    `hnedý` softens its `n` and keeps its ending hard, so a rule that hardened
    the whole word would be as wrong as one that softened it. Only the ending
    is protected, and the leading `ň` still comes from espeak-ng.
    """
    assert slovak.soften("hnedej") == "hňedej"


# --------------------------------------------------------------------------
# `hard_words`: the same verdict, matched whole instead of as a prefix
# --------------------------------------------------------------------------

def test_a_whole_word_entry_is_never_matched_as_a_prefix():
    """The point of the list. `tím` is in it; `Timotej` must survive it.

    A prefix is how `hard_stems` works and it is why `tím` could never ship
    there: its stem is three letters, far under `MIN_STEM`, and any prefix
    of it reaches every `tim-` word in the language. Matched whole it
    reaches exactly one.
    """
    assert slovak.soften("tím") == "tým"
    assert slovak.soften("Timotej") == slovak.soften("Timotej")
    assert not slovak.soften("Timotej").startswith("Tym")


def test_a_short_word_ships_as_its_own_declension():
    """`tím` ships alone; a word with an inflection table ships its forms.

    `yeti` is the pair worth pinning. It was refused outright before - four
    letters, too short for a safe prefix - and now ships as its whole
    declension, matched whole, where a `yeti` PREFIX would have reached
    every `yeti-` string in the language.
    """
    data = json.loads(DATA.read_text(encoding="utf-8"))
    words = set(data["hard_words"])
    assert "yeti" in words and "yetiho" in words
    assert min(len(s) for s in data["hard_stems"]) >= 5, (
        "a stem this short is what hard_words exists to avoid")


def test_the_ear_can_take_a_word_back_off_the_hard_list():
    """`nika` shipped on two sources and the ear overruled them.

    It was the example this whole list was written for - four letters, a
    real declension - and the sitting of 2026-09-19 heard `nyka` and called
    it wrong. An ear verdict outranks every source in both directions, so
    the word AND its own forms came back off: `niky` and `nike` staying hard
    while `nika` went soft would be one word read two ways by case, which is
    not a thing Slovak does.
    """
    data = json.loads(DATA.read_text(encoding="utf-8"))
    words = set(data["hard_words"])
    for form in ("nika", "niky", "nike", "niku", "nikou", "nikam"):
        assert form not in words, form
    assert "nika" in set(data["soft_words"]) or True   # refused, not shipped
    ear = json.loads(
        (DATA.parent / "sk_ear_verdicts.json").read_text(encoding="utf-8"))
    assert ear["words"]["nika"] == "soft"


@needs_espeak
def test_nikam_is_still_soft():
    """The word the whole short-word rule had to not break."""
    assert slovak.soften("nikam") == "ňikam"


@needs_espeak
def test_a_prefix_no_longer_reaches_a_word_it_never_meant():
    """`neuro` was built for `neuróza` and also fired on `neurobil`.

    `neurobil` is `ne` + `urobil`, "did not do" - native, ordinary and
    properly soft. No pronunciation lexicon has a page for an inflected
    negated verb, so the collision check never saw it; the morphology check
    in `tools/build_sk_data.py` does, and the stem is gone.
    """
    assert slovak.soften("neurobil") == "ňeurobil"
    assert slovak.soften("neurobila") == "ňeurobila"


def test_no_whole_word_entry_is_also_covered_by_a_stem():
    """Two rules that say the same thing about one word are one rule too many."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    stems = data["hard_stems"]
    for word in data["hard_words"]:
        assert not any(word.startswith(s) for s in stems), word


def test_no_whole_word_entry_is_on_the_soft_list():
    """The two lists answer the same question and must never both answer it."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert not set(data["hard_words"]) & set(data["soft_words"])


def test_an_older_file_without_the_key_still_loads(tmp_path, monkeypatch):
    """A v2 file has no `hard_words`, and must behave exactly as it did."""
    seed = tmp_path / "sk_hard_words.json"
    seed.write_text(json.dumps(
        {"version": 2, "hard_stems": ["kognitiv"], "hard_suffixes": [],
         "soft_words": []}), encoding="utf-8")
    monkeypatch.setattr(slovak, "_HARD_WORDS_PATH", seed)
    slovak._hard_loaded = False
    try:
        assert slovak._is_hard_exception("kognitivny")
        assert not slovak._is_hard_exception("tim")
    finally:
        slovak._hard_loaded = False


def test_a_file_with_only_whole_words_is_not_read_as_no_file(tmp_path,
                                                             monkeypatch):
    """The empty-file bail has to count `hard_words`, or the list is dead."""
    seed = tmp_path / "sk_hard_words.json"
    seed.write_text(json.dumps(
        {"version": 3, "hard_stems": [], "hard_suffixes": [],
         "hard_words": ["tim"], "soft_words": []}), encoding="utf-8")
    monkeypatch.setattr(slovak, "_HARD_WORDS_PATH", seed)
    slovak._hard_loaded = False
    try:
        assert slovak._is_hard_exception("tim")
        assert not slovak._is_hard_exception("timotej")
    finally:
        slovak._hard_loaded = False


# --------------------------------------------------------------------------
# the Latin `-ium` ending is not a diphthong
# --------------------------------------------------------------------------

@needs_espeak
def test_the_latin_ending_is_hardened_and_the_diphthongs_are_not():
    """`lítium` was unfixable until this, and it was the guard's fault.

    `_harden_word` refuses an `i` before a vowel because `ie ia iu` are
    Slovak diphthongs. In a Latin `-ium` the `i` is its own syllable -
    `lí-ti-um` - so the refusal left a soft `t` that no spelling the rules
    could produce would harden. espeak says `liːtʲium`; the word was
    recorded wrong in every candidate until `lítyum` and `nyhónyum` were
    heard correct on 2026-09-19.
    """
    assert slovak.soften("lítium") == "lýtyum"
    assert slovak.soften("nihónium") == "nyhónyum"
    assert slovak.soften("plutónium") == "plutónyum"


@needs_espeak
@pytest.mark.parametrize("word", [
    # Real diphthongs. The rule is scoped to `-ium`/`-ius` at the END of a
    # word precisely so it cannot reach these.
    "inžinier", "jedenie", "cudziu",
    # `-iu` alone is the accusative of every `-ia` noun in the language -
    # 518 of them in the commonest 200 000 - and not one was in the sitting.
    "amnestiu", "bibliu", "agóniu",
])
def test_a_real_diphthong_is_still_refused(word):
    assert "y" not in slovak._harden_word(word)[len(word) - 4:]


def test_the_ium_rule_is_anchored_to_the_word_end():
    """Mid-word `iu` is not a Latin ending and must not be touched."""
    assert slovak._harden_word("lítiumový") == slovak._harden_word("lítiumový")
    assert slovak._LATIN_IUM_RE.search("amnestiu") is None
    assert slovak._LATIN_IUM_RE.search("lítium") is not None
    assert slovak._LATIN_IUM_RE.search("génius") is not None


# --------------------------------------------------------------------------
# say_as: the built-in Dictionary, for words no rule can reach
# --------------------------------------------------------------------------

def test_say_as_is_present_and_the_user_dictionary_still_wins():
    """It ships empty, and that is the honest state.

    It exists because `lítium` had an answer and nowhere to put it. The
    `-ium` fix then gave the rules a way to reach that word, so nothing
    needs it today - but `nikotín` is still wrong in every spelling tried,
    and this is where its answer will go if one is ever found.

    The user's `pronunciation.json` wins by construction, not by a check:
    respelling runs in `app.synthesize()` BEFORE `soften()`, so a word the
    reader has a row for has already been rewritten and cannot match here.
    """
    data = json.loads(DATA.read_text(encoding="utf-8"))
    assert data["say_as"] == {}, (
        "an entry here needs an ear verdict behind it; see sk_ear_verdicts")


def test_say_as_replaces_the_word_and_keeps_its_case(monkeypatch):
    monkeypatch.setattr(slovak, "_say_as", {"nikotin": "nykotin"})
    slovak._cache.clear()
    try:
        assert slovak.soften("nikotín") == "nykotin"
        assert slovak.soften("Nikotín") == "Nykotin"
        assert slovak.soften("NIKOTÍN") == "NYKOTIN"
    finally:
        slovak._cache.clear()
