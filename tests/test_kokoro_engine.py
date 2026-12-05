# -*- coding: utf-8 -*-
"""Kokoro, the third adapter behind the engine interface - roadmap item 9.

`engines/kokoro.py` disagrees with both existing adapters at once: it is
CPU-only with no GPU fallback at all (`capabilities.gpu` False), its speed
control is trustworthy only up to 1.5x (`model_speed_limit`) where Piper
trusts none of its own and Supertonic trusts up to a different limit, and its
54 voices all live in one `voices-v1.0.bin` archive under one clean licence
where Piper reads a `.MODEL_CARD` per voice and sometimes finds a custom one.
This file tests all three, plus the router code that reacts to them and the
three-sample-rate drift guard now that a third rate (24000 Hz) exists.

No real 325 MB model is required for most of this file. `is_ready()` only
calls `.stat().st_size` on two paths and `_scan()` only reads the voices
archive's member names through `np.load` - never the model payload - so a
fake voices bank (`np.savez` with a few zero-sized arrays) and a sparse,
truncated stand-in for `kokoro-v1.0.onnx` are enough to exercise readiness,
discovery, licensing, language routing, and the router's speed clamp, all
without touching disk for real bytes or importing `kokoro_onnx`'s runtime.

Only the handful of tests under "real synthesis" load an actual Kokoro
session, and each of those is guarded by `needs_real` so the file still
passes on a machine that has never downloaded the model.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import app as app_module
from engines.base import Synth
from engines.kokoro import KokoroEngine, LANG_PREFIXES, LICENCES, MODEL_FILE, VOICES_FILE

REAL_DIR = Path.home() / ".cache" / "supertonic3" / "kokoro"
REAL_PIPER_DIR = Path.home() / ".cache" / "supertonic3" / "piper"
needs_real = pytest.mark.skipif(
    not (REAL_DIR / "kokoro-v1.0.onnx").exists(), reason="kokoro model not installed")
needs_real_piper = pytest.mark.skipif(
    not (REAL_PIPER_DIR / "sk_SK-lili-medium.onnx").exists(),
    reason="piper voice not installed")


# --------------------------------------------------------------------------
# shared fixtures
# --------------------------------------------------------------------------

#: One array this size is ~1.2 MB uncompressed (`np.savez` stores, it does
#: not deflate), so even a single-voice bank clears the > 1_000_000 byte
#: readiness floor the same way the real 28 MB bank does - a bank of
#: `np.zeros((1,1,1))` arrays does not, at ~100 bytes each.
_VOICE_STYLE = np.zeros((300_000,), dtype="float32")


def _fake_voice_array() -> np.ndarray:
    return _VOICE_STYLE


def _write_voices_bank(dir_: Path, **voices: np.ndarray) -> Path:
    """Fake `voices-v1.0.bin`: an `np.savez` archive whose member names are
    the voice ids `_scan` reads via `np.load(...).files`. `np.savez` always
    appends `.npz`, so this writes under a temp name and renames to the
    exact filename the adapter looks for.
    """
    tmp = dir_ / "voices-tmp"
    np.savez(tmp, **voices)
    target = dir_ / VOICES_FILE
    # os.replace, not Path.rename: Windows refuses to rename onto an
    # existing file, and a rescan test rewrites this path in place.
    os.replace(dir_ / "voices-tmp.npz", target)
    return target


def _write_fake_model(dir_: Path, size: int = 100_000_001) -> Path:
    """A sparse file past the 100 MB readiness floor - instant on NTFS,
    never actually written to disk, and never loaded as a real model in
    tests that only check `is_ready()` / `list_voices()`.
    """
    target = dir_ / MODEL_FILE
    with open(target, "wb") as f:
        f.seek(size)
        f.write(b"\0")
    return target


ALL_FAKE_VOICES = dict(
    af_heart=_fake_voice_array(),
    bm_george=_fake_voice_array(),
    zf_xiaoni=_fake_voice_array(),
    jm_kumo=_fake_voice_array(),
    em_alex=_fake_voice_array(),
)


def _ready_engine(tmp_path: Path, **voices: np.ndarray) -> KokoroEngine:
    _write_fake_model(tmp_path)
    _write_voices_bank(tmp_path, **(voices or ALL_FAKE_VOICES))
    return KokoroEngine(model_dir=tmp_path)


# --------------------------------------------------------------------------
# 1. readiness gating
# --------------------------------------------------------------------------

def test_an_empty_model_dir_is_not_ready_and_lists_no_voices(tmp_path):
    eng = KokoroEngine(model_dir=tmp_path)

    assert eng.is_ready() is False
    assert eng.list_voices() == []
    assert eng.is_loaded() is False


def test_load_on_a_not_ready_engine_does_nothing_rather_than_raise(tmp_path):
    """`load()` is called eagerly at startup for every registered engine, so
    it must stay quiet on a machine that has not downloaded Kokoro yet.
    """
    eng = KokoroEngine(model_dir=tmp_path)

    eng.load()  # must not raise

    assert eng.is_loaded() is False


def test_a_model_file_under_the_size_floor_is_not_ready(tmp_path):
    _write_fake_model(tmp_path, size=1000)
    _write_voices_bank(tmp_path, **ALL_FAKE_VOICES)
    eng = KokoroEngine(model_dir=tmp_path)

    assert eng.is_ready() is False
    assert eng.list_voices() == []


def test_a_voices_bank_under_the_size_floor_is_not_ready(tmp_path):
    _write_fake_model(tmp_path)
    (tmp_path / VOICES_FILE).write_bytes(b"\0" * 100)  # far under 1_000_000
    eng = KokoroEngine(model_dir=tmp_path)

    assert eng.is_ready() is False
    assert eng.list_voices() == []


def test_both_files_big_enough_is_ready(tmp_path):
    eng = _ready_engine(tmp_path)

    assert eng.is_ready() is True
    assert len(eng.list_voices()) == len(ALL_FAKE_VOICES)


def test_synthesize_on_a_not_ready_engine_raises_file_not_found(tmp_path):
    eng = KokoroEngine(model_dir=tmp_path)

    with pytest.raises(FileNotFoundError):
        eng.synthesize("hello", "af_heart", "en")


# --------------------------------------------------------------------------
# 2. voice metadata derived from the name
# --------------------------------------------------------------------------

def test_voice_metadata_is_derived_from_each_prefix(tmp_path):
    eng = _ready_engine(tmp_path)
    by_id = {v.id: v for v in eng.list_voices()}

    assert by_id["af_heart"].languages == ("en",)
    assert by_id["af_heart"].gender == "female"
    assert "Heart" in by_id["af_heart"].label
    assert "American" in by_id["af_heart"].label

    assert by_id["bm_george"].languages == ("en",)
    assert by_id["bm_george"].gender == "male"
    assert "George" in by_id["bm_george"].label
    assert "British" in by_id["bm_george"].label

    assert by_id["zf_xiaoni"].languages == ("zh",)
    assert by_id["zf_xiaoni"].gender == "female"
    assert "Xiaoni" in by_id["zf_xiaoni"].label

    assert by_id["jm_kumo"].languages == ("ja",)
    assert by_id["jm_kumo"].gender == "male"
    assert "Kumo" in by_id["jm_kumo"].label

    assert by_id["em_alex"].languages == ("es",)
    assert by_id["em_alex"].gender == "male"
    assert "Alex" in by_id["em_alex"].label

    # Neither a Spanish nor a Japanese/Chinese voice names a region, so the
    # American/British words must not leak onto them.
    assert "American" not in by_id["em_alex"].label
    assert "British" not in by_id["em_alex"].label

    for v in by_id.values():
        assert v.sample_rate == 24000


def test_voices_come_back_sorted_by_id(tmp_path):
    eng = _ready_engine(tmp_path)

    ids = [v.id for v in eng.list_voices()]

    assert ids == sorted(ids)
    assert ids == sorted(ALL_FAKE_VOICES)


def test_languages_is_the_union_of_every_voice(tmp_path):
    eng = _ready_engine(tmp_path)

    assert eng.languages() == {"en", "zh", "ja", "es"}


def test_rescan_sees_a_voice_added_after_the_first_scan_but_list_voices_alone_does_not(tmp_path):
    eng = _ready_engine(tmp_path, af_heart=_fake_voice_array())

    first = eng.list_voices()
    assert len(first) == 1

    # Rewrite the bank on disk with a second voice - list_voices() is cached
    # and must not notice until rescan() is asked to look again.
    _write_voices_bank(tmp_path, af_heart=_fake_voice_array(),
                       bm_george=_fake_voice_array())
    assert eng.list_voices() == first

    rescanned = eng.rescan()
    assert len(rescanned) == 2


# --------------------------------------------------------------------------
# 3. _espeak_lang ignores the caller's language
# --------------------------------------------------------------------------

def test_espeak_lang_is_decided_by_the_voice_never_by_the_caller(tmp_path):
    """A Kokoro voice is trained on one language, so honouring the caller's
    `lang` would just make an English speaker mangle Slovak - the docstring
    on `_espeak_lang` says exactly this, and this test is the regression
    guard for it actually being ignored rather than merely documented.
    """
    eng = KokoroEngine(model_dir=tmp_path)

    assert eng._espeak_lang("bm_george", "sk") == "en-gb"
    assert eng._espeak_lang("af_heart", "de") == "en-us"
    assert eng._espeak_lang("zf_xiaoni", "en") == "cmn"


def test_espeak_lang_falls_back_to_en_us_for_an_unknown_prefix(tmp_path):
    eng = KokoroEngine(model_dir=tmp_path)

    assert eng._espeak_lang("xx_nobody", "sk") == "en-us"


def test_lang_prefixes_table_matches_the_documented_letters():
    assert set(LANG_PREFIXES) == {"a", "b", "e", "f", "h", "i", "j", "p", "z"}
    assert LANG_PREFIXES["a"] == ("en", "en-us")
    assert LANG_PREFIXES["b"] == ("en", "en-gb")
    assert LANG_PREFIXES["z"] == ("zh", "cmn")


# --------------------------------------------------------------------------
# 4. licences - the contrast with Piper is the point of recording them at all
# --------------------------------------------------------------------------

def test_kokoro_licences_are_clean_and_redistributable():
    """Unlike Piper's `en_US-lessac-medium`, whose Blizzard 2013 dataset
    licence reads as a URL and therefore comes out `code="custom"` -
    blocking `redistributable()` - Kokoro ships one voice bank under
    Apache-2.0 with no per-voice terms to read. That difference is the
    whole reason licences are recorded per voice rather than assumed from
    the engine's name.
    """
    assert LICENCES.weights.code == "Apache-2.0"
    assert LICENCES.voice.code == "Apache-2.0"
    assert LICENCES.runtime.code == "MIT"
    assert LICENCES.redistributable() is True


# --------------------------------------------------------------------------
# 5. speed clamping inside the adapter
# --------------------------------------------------------------------------

class _StubKokoroSession:
    """Stands in for `kokoro_onnx.Kokoro` - records what `synthesize` asked
    for without loading any real session."""

    def __init__(self):
        self.calls: list[dict] = []

    def create(self, text, voice=None, speed=None, lang=None):
        self.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        return np.zeros(2400, dtype="float32"), 24000


@pytest.fixture
def stub_session(tmp_path, monkeypatch):
    eng = KokoroEngine(model_dir=tmp_path)
    stub = _StubKokoroSession()
    monkeypatch.setattr(eng, "_load", lambda: stub)
    return eng, stub


def test_a_speed_above_the_hard_ceiling_reaches_the_model_clamped_to_2_0(stub_session):
    eng, stub = stub_session

    eng.synthesize("hi", "af_heart", "en", speed=5.0)

    assert stub.calls[-1]["speed"] == 2.0


def test_a_speed_below_the_hard_floor_reaches_the_model_clamped_to_0_5(stub_session):
    """A `ValueError` from inside `kokoro_onnx.create` would surface to a
    caller as an HTTP 500; clamping here instead of trusting the router's
    own clamp means a direct call to this adapter is just as safe.
    """
    eng, stub = stub_session

    eng.synthesize("hi", "af_heart", "en", speed=0.1)

    assert stub.calls[-1]["speed"] == 0.5


def test_a_speed_inside_the_range_passes_through_unchanged(stub_session):
    eng, stub = stub_session

    eng.synthesize("hi", "af_heart", "en", speed=1.2)

    assert stub.calls[-1]["speed"] == 1.2


def test_total_steps_and_role_are_accepted_and_ignored(stub_session):
    """Kokoro has no step count and one session with no lane to choose, so
    both arguments exist only so this adapter's signature matches every
    other engine's."""
    eng, stub = stub_session

    out = eng.synthesize("hi", "af_heart", "en", total_steps=99,
                         role="preview", speed=1.0)

    assert stub.calls[-1]["speed"] == 1.0
    assert out.sample_rate == 24000
    assert out.backend == "CPU (Kokoro)"
    assert out.duration == pytest.approx(0.1)   # 2400 samples / 24000 Hz
    assert out.elapsed >= 0


# --------------------------------------------------------------------------
# 6. router integration - no real model
# --------------------------------------------------------------------------

class _NoCache:
    """Always misses, never stores - the same stand-in `tests/test_piper_engine.py`
    uses to keep these tests off the real disk cache."""

    def key_for(self, *args, **kwargs):
        return "test-key"

    def get(self, key):
        return None

    def put(self, key, wav, rate):
        return None


@pytest.fixture
def kokoro_recorder(monkeypatch):
    calls = {"kokoro": [], "faster": []}

    def fake_kokoro_synthesize(text, voice, lang, *, total_steps=None,
                               speed=1.0, role=app_module.JOB):
        calls["kokoro"].append({"speed": speed})
        return Synth(np.zeros(24000, dtype="float32"), 1.0, 24000, "CPU (Kokoro)", 0.01)

    def fake_kokoro_synthesize_timed(text, voice, lang, *, total_steps=None,
                                     speed=1.0, role=app_module.JOB):
        # D10 (todo-8): the router's kokoro call is the timed one; rows []
        # here keep these speed-routing tests on the audio path they pin.
        calls["kokoro"].append({"speed": speed})
        return (Synth(np.zeros(24000, dtype="float32"), 1.0, 24000,
                      "CPU (Kokoro)", 0.01), [])

    def fake_faster(wav, factor, rate=44100):
        calls["faster"].append(factor)
        return wav

    monkeypatch.setattr(app_module._kokoro, "synthesize", fake_kokoro_synthesize)
    monkeypatch.setattr(app_module._kokoro, "synthesize_timed",
                        fake_kokoro_synthesize_timed)
    monkeypatch.setattr(app_module, "_faster", fake_faster)
    monkeypatch.setattr(app_module, "audio_cache", _NoCache())
    return calls


def test_a_speed_at_the_model_limit_asks_kokoro_for_it_directly_and_skips_ffmpeg(kokoro_recorder):
    out = app_module.synthesize("hello", "kokoro:af_heart", "en", 8, 1.5,
                                role=app_module.JOB)

    assert kokoro_recorder["kokoro"] == [{"speed": 1.5}]
    assert kokoro_recorder["faster"] == []
    assert out[3] == "CPU (Kokoro)"


def test_a_speed_above_the_model_limit_holds_kokoro_at_1_5_and_lets_ffmpeg_finish(kokoro_recorder):
    app_module.synthesize("hello", "kokoro:af_heart", "en", 8, 2.5,
                          role=app_module.JOB)

    assert kokoro_recorder["kokoro"] == [{"speed": 1.5}]
    assert kokoro_recorder["faster"] == [pytest.approx(2.5 / 1.5)]


def test_rate_for_a_qualified_kokoro_voice_is_24000():
    assert app_module.rate_for("kokoro:af_heart") == 24000


# --------------------------------------------------------------------------
# 6b. onset protection - above ~1.3x the model swallows the first phoneme's
#     attack, so the text goes in with a pause token to absorb the compression
# --------------------------------------------------------------------------

class _FakeKokoro:
    """Stands in for `kokoro_onnx.Kokoro` and records what create() is told.

    Injected straight onto `KokoroEngine._kokoro`, which `_load` returns
    unchanged once set - so no 325 MB model is ever touched here.
    """

    def __init__(self):
        self.calls: list[dict] = []

    def create(self, text, voice=None, speed=1.0, lang=None):
        self.calls.append(
            {"text": text, "voice": voice, "speed": speed, "lang": lang})
        return np.zeros(24000, dtype="float32"), 24000


def _protected_engine():
    eng = KokoroEngine()
    fake = _FakeKokoro()
    eng._kokoro = fake
    return eng, fake


def test_a_high_speed_gives_the_model_a_pause_token_before_the_first_word():
    eng, fake = _protected_engine()

    eng.synthesize("The quick brown fox.", "af_heart", "en", speed=1.4)

    assert fake.calls[0]["text"] == ", The quick brown fox."
    assert fake.calls[0]["voice"] == "af_heart"
    assert fake.calls[0]["lang"] == "en-us"      # espeak-ng name, unchanged


def test_normal_speed_sends_the_text_through_unchanged():
    eng, fake = _protected_engine()

    eng.synthesize("The quick brown fox.", "af_heart", "en", speed=1.0)

    assert fake.calls[0]["text"] == "The quick brown fox."


def test_the_threshold_sits_between_1_3_and_1_4():
    eng, fake = _protected_engine()

    eng.synthesize("The quick brown fox.", "af_heart", "en", speed=1.3)
    eng.synthesize("The quick brown fox.", "af_heart", "en", speed=1.4)

    assert fake.calls[0]["text"] == "The quick brown fox."      # 1.3: untouched
    assert fake.calls[1]["text"] == ", The quick brown fox."    # 1.4: protected


def test_text_already_starting_with_punctuation_gets_no_doubled_pause():
    eng, fake = _protected_engine()

    eng.synthesize(", hello there.", "af_heart", "en", speed=1.5)

    assert fake.calls[0]["text"] == ", hello there."


# --------------------------------------------------------------------------
# 7. three engines, three sample rates - the drift guard that matters now
# --------------------------------------------------------------------------

def test_rate_for_matches_each_engine_its_own_registered_voice():
    assert app_module.rate_for("supertonic:F1") == 44100
    assert app_module.rate_for("kokoro:af_heart") == 24000


@needs_real_piper
def test_rate_for_a_piper_voice_is_still_22050_once_a_third_rate_exists():
    assert app_module.rate_for("piper:sk_SK-lili-medium") == 22050


def test_all_three_engines_are_registered_with_supertonic_default():
    import engines
    assert set(engines.ids()) >= {"supertonic", "piper", "kokoro"}
    assert engines.default_id() == "supertonic"


def test_every_language_any_registered_engine_claims_is_a_known_lang_code():
    import engines
    claimed = {lang for eng in engines.all_engines() for lang in eng.languages()}
    assert claimed <= app_module.LANG_CODES


# --------------------------------------------------------------------------
# 8. real synthesis - only these touch the actual 325 MB model
# --------------------------------------------------------------------------

@needs_real
def test_the_real_voice_bank_holds_54_voices():
    eng = KokoroEngine()

    assert len(eng.list_voices()) == 54


@needs_real
def test_synthesize_a_real_english_sentence():
    eng = KokoroEngine()

    out = eng.synthesize("Good evening.", "af_heart", "en")

    assert out.wav.dtype == np.float32
    assert out.wav.ndim == 1
    assert out.wav.size > 0
    assert out.sample_rate == 24000
    assert out.duration > 0


@needs_real
def test_backend_name_and_is_loaded_after_a_real_synthesis():
    eng = KokoroEngine()
    assert eng.is_loaded() is False

    eng.synthesize("Hi.", "af_heart", "en")

    assert eng.backend_name() == "CPU (Kokoro)"
    assert eng.is_loaded() is True
