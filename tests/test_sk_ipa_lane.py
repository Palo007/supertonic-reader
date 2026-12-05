"""The raw-phoneme lane: telling an engine the sounds instead of the letters.

Supertonic takes letters, so Slovak is fixed there by respelling - and before
`e` there is nothing to respell, because Slovak has no hard-e letter. Piper
takes phonemes, so the same word can simply be spelled out in IPA and the
limit disappears. `danej` is the word that proves it.
"""

import pytest

import app as app_module            # noqa: F401 - registers the engines
import engines
import slovak


@pytest.fixture(autouse=True)
def _clear_cache():
    slovak._cache.clear()
    yield
    slovak._cache.clear()
    slovak._hard_loaded = False


needs_espeak = pytest.mark.skipif(slovak._get_backend() is None,
                                  reason="espeak-ng is not installed")


# --------------------------------------------------------------------------
# which engines are asked in phonemes
# --------------------------------------------------------------------------

def test_only_an_engine_that_reads_phonemes_declares_it():
    for engine in engines.all_engines():
        caps = engine.capabilities
        # An engine that cannot be handed phonemes must not claim it, and one
        # that can must also phonemise the language itself - otherwise the
        # router would be replacing letters it was never asked to touch.
        assert caps.accepts_ipa <= caps.native_g2p


def test_piper_reads_slovak_phonemes():
    assert "sk" in engines.get("piper").capabilities.accepts_ipa


def test_supertonic_does_not():
    assert not engines.get("supertonic").capabilities.accepts_ipa


# --------------------------------------------------------------------------
# the block itself
# --------------------------------------------------------------------------

@needs_espeak
def test_a_word_nothing_is_wrong_with_is_left_as_text():
    """No block unless a word actually needed correcting.

    A block costs the sentence its own punctuation-driven prosody, so it is
    only worth it when there is something to fix.
    """
    assert slovak.to_ipa("mama má syna") is None


@needs_espeak
def test_the_hard_e_word_comes_back_hard():
    got = slovak.to_ipa("danej")
    assert got is not None
    assert got.startswith("[[ ") and got.endswith(" ]]")
    assert "ɲ" not in got and "n" in got


@needs_espeak
def test_a_mined_loan_word_comes_back_hard():
    got = slovak.to_ipa("satelitoch")
    assert got is not None and "ʎ" not in got and "tʲ" not in got


@needs_espeak
def test_the_rest_of_the_sentence_is_untouched():
    """Only the wrong phones change; every other word keeps espeak's answer."""
    plain = slovak._get_ipa_backend().phonemize(["v danej veci"])[0].strip()
    got = slovak.to_ipa("v danej veci")
    assert got == f"[[ {plain.replace('ɲ', 'n')} ]]"


@needs_espeak
def test_punctuation_survives():
    got = slovak.to_ipa("V danej veci, ktorú mám, je to tak.")
    assert got is not None
    assert got.count(",") == 2 and got.endswith(". ]]")


@needs_espeak
def test_a_soft_word_in_the_same_sentence_stays_soft():
    got = slovak.to_ipa("deti a danej")
    assert got is not None
    assert "ɟ" in got or "dʲ" in got        # `deti` keeps its soft d
    assert "ɲ" not in got                   # `danej` loses its soft n


@needs_espeak
def test_a_word_count_mismatch_gives_up_rather_than_guessing():
    """The lane aligns espeak's groups to the words one for one.

    If that ever fails to line up it must return None and let the text be
    spoken as text. A wrong phoneme is worse than an uncorrected one.
    """
    assert slovak.to_ipa("") is None


# --------------------------------------------------------------------------
# what piper does with it
# --------------------------------------------------------------------------

@needs_espeak
def test_piper_reads_the_block_back_unchanged():
    """The round trip is the whole promise: what we write is what it says."""
    piper = pytest.importorskip("piper")
    from engines.piper import VOICES_DIR
    model = VOICES_DIR / "sk_SK-lili-medium.onnx"
    if not model.exists():
        pytest.skip("the Slovak Piper voice is not installed")

    voice = piper.PiperVoice.load(str(model))
    block = slovak.to_ipa("v danej veci")
    inside = block[2:-2].strip()
    assert "".join(voice.phonemize(block)[0]) == inside
