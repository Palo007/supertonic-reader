"""Hard adjective plurals - `arogantní`, `zlatí`, `krásni` - and their twins."""

import pytest

import slovak


@pytest.fixture(autouse=True)
def _clear_cache():
    slovak._cache.clear()
    slovak._twin_cache.clear()
    yield
    slovak._cache.clear()
    slovak._twin_cache.clear()


needs_espeak = pytest.mark.skipif(slovak._get_backend() is None,
                                  reason="espeak-ng not installed")


@pytest.mark.parametrize("word", [
    "arogantní", "nezvyčajní", "pekní", "zlatí", "krásni", "pripravení",
    "poslední",
    # not in the list at all - the consonant + `ní` rule reaches it
    "nezvičajní",
])
def test_adjective_plural_is_found(word):
    assert slovak._adj_plural(word)


@pytest.mark.parametrize("word", [
    "dní",          # days - six letters keep it out of the fallback
    "zúčastní",     # a verb shaped like an adjective
    "básní",        # báseň, a noun with a moving e
    "páni",         # a noun plural, no adjective family
    "minuli",       # a past tense: short i after a short syllable
    "deti", "tretí", "ľudí",
])
def test_other_words_are_left_alone(word):
    assert not slovak._adj_plural(word)


@pytest.mark.parametrize("word, prev, nxt, want", [
    ("tvrdí", None, None, False),        # the verb is likelier
    ("tvrdí", "sú", None, True),
    ("tvrdí", "on", None, False),
    ("oddelení", None, None, False),     # the noun is likelier
    ("oddelení", "boli", None, True),
    ("rozhodnutí", None, "sme", True),
    ("rozhodnutí", "veľa", None, False),
    ("rozhodnutí", "rôznych", None, False),
])
def test_twin_follows_the_words_around_it(word, prev, nxt, want):
    assert slovak._adj_plural(word, prev, nxt) is want


@needs_espeak
@pytest.mark.parametrize("text, want", [
    ("arogantní", "arogantný"),
    # the native `ne-` stays soft, only the ending turns hard
    ("nezvyčajní ľudia", "ňezvyčajný ľuďia"),
    ("Zlatí chlapci", "Zlatý chlapci"),
    ("krásni muži", "krásny muži"),
    ("On tvrdí, že sú tvrdí.", "On tvrďí, že sú tvrdý."),
    ("Rozhodnutí sme.", "Rozhodnutý sme."),
    ("veľa rozhodnutí", "veľa rozhodnuťí"),
    ("dní", "dňí"),
])
def test_soften_writes_the_hard_ending(text, want):
    assert slovak.soften(text) == want


@needs_espeak
def test_a_hand_written_soft_letter_is_kept():
    # a Dictionary entry that spells `ň` out is the user's call
    assert slovak.soften("arogantňí") == "arogantňí"


@needs_espeak
def test_ipa_lane_hardens_the_ending():
    block = slovak.to_ipa("Arogantní ľudia.")
    assert block is not None
    assert "ntniː" in block and "ɲiː" not in block
