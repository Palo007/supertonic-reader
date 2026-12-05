# -*- coding: utf-8 -*-
"""The engine interface - roadmap item 7's boundary between adapter and router.

`engines/base.py` defines the contract (`TTSEngine`, `Voice`, `Capabilities`,
`Synth`, `Licences`), `engines/__init__.py` is the registry that turns a voice
name into an adapter, and `engines/supertonic.py` is the first (and today
only) adapter behind it. `app.py`'s `synthesize()` is the router that sits on
top of all of it.

These tests cover four different failure modes at once:

* the registry resolving names wrong (item 7's whole point - `app.py` used to
  hardcode "supertonic" everywhere)
* `SupertonicEngine` reporting the wrong facts about itself as *data*, with no
  model loaded, since `/api/config` calls `list_voices()` at import time
* a second engine failing to plug in because it does not really implement the
  ABC
* the router silently drifting from the adapter it drives - the speed clamp,
  the cache key, and the three role strings all have to agree

No GPU and no real model anywhere in this file: every adapter call is either
pure data (`list_voices`, `capabilities`, `LICENCES`) or a monkeypatched
stand-in, the same pattern `tests/test_preview_lane.py` and
`tests/test_openai_api.py` use.
"""

from __future__ import annotations

import numpy as np
import pytest

import app as app_module
import audio_cache
import engines
import engines.supertonic as st
from engines import Capabilities, Synth, TTSEngine, Voice


# --------------------------------------------------------------------------
# shared fixtures and stand-ins
# --------------------------------------------------------------------------

class FakeEngine(TTSEngine):
    """A minimal second engine - just enough to prove the registry does not
    secretly assume there is only ever one.
    """

    id = "fake"
    label = "Fake"
    version = "1"
    sample_rate = 16000
    capabilities = Capabilities()

    def __init__(self):
        self.voices = [
            Voice(id="A1", label="A1", languages=("en",), gender="male"),
            Voice(id="A2", label="A2", languages=("en", "sk"), gender="female"),
        ]

    def list_voices(self):
        return self.voices

    def synthesize(self, text, voice, lang, *, total_steps=None, speed=1.0,
                   role="job"):
        return Synth(np.zeros(10, dtype="float32"), 0.1, self.sample_rate, "CPU")


class HeadroomEngine(TTSEngine):
    """A stand-in that declares headroom, so the router's speed split can be
    pinned against a capability that differs from Supertonic's own.

    It copies Supertonic's `model_speed_limit` (1.5) but declares a smaller
    headroom (0.1 vs 0.25): if the router ever hardcodes Supertonic's numbers
    instead of reading `capabilities.model_speed_headroom`, these tests go red.
    """

    id = "fakeh"
    label = "Fake Headroom"
    version = "1"
    sample_rate = 16000
    capabilities = Capabilities(model_speed_limit=1.5, model_speed_headroom=0.1)

    def __init__(self):
        self.voices = [
            Voice(id="A1", label="A1", languages=("en",), gender="male"),
        ]

    def list_voices(self):
        return self.voices

    def synthesize(self, text, voice, lang, *, total_steps=None, speed=1.0,
                   role="job"):
        return Synth(np.zeros(10, dtype="float32"), 0.1, self.sample_rate, "CPU")


@pytest.fixture
def clean_registry():
    """Snapshot the registry's module globals and restore them afterward.

    `engines._factories`, `_built`, `_order` and `_default` are plain module
    globals, not per-instance state, so a `FakeEngine` registered by one test
    would otherwise leak into every test file that imports `engines` after
    this one runs in the same process.
    """
    factories = dict(engines._factories)
    built = dict(engines._built)
    order = list(engines._order)
    default = engines._default
    try:
        yield
    finally:
        engines._factories.clear()
        engines._factories.update(factories)
        engines._built.clear()
        engines._built.update(built)
        engines._order.clear()
        engines._order.extend(order)
        engines._default = default


class NoCache:
    """A cache that always misses and never stores, so a router test reaches
    the adapter every time without writing to the real disk cache."""

    def key_for(self, *args, **kwargs):
        return "test-key"

    def get(self, key):
        return None

    def put(self, key, wav, rate):
        return None


@pytest.fixture
def calls():
    return []


@pytest.fixture
def router(monkeypatch, calls):
    """Wire a recorder into the real router's one seam: the Supertonic
    adapter's own `synthesize`. `engines.resolve`, the speed clamp and the
    cache-key logic in `app.synthesize` all run for real; only the model call
    and the disk cache are replaced.
    """
    def fake_synthesize(text, voice, lang, *, total_steps=None, speed=1.0,
                        role=app_module.JOB):
        calls.append({"text": text, "voice": voice, "lang": lang,
                      "total_steps": total_steps, "speed": speed, "role": role})
        return Synth(np.zeros(10, dtype="float32"), 0.1, 44100, "CPU")

    monkeypatch.setattr(app_module._supertonic, "synthesize", fake_synthesize)
    monkeypatch.setattr(app_module, "audio_cache", NoCache())


@pytest.fixture
def headroom_router(monkeypatch, clean_registry):
    """The real router running against the h=0.1 stand-in: registry resolve,
    the speed clamp and the headroom split all run for real; the model call,
    ffmpeg and the disk cache are recorders. `clean_registry` keeps "fakeh"
    out of every other test file's registry.
    """
    engines.register("fakeh", HeadroomEngine)
    eng = engines.get("fakeh")
    seen = {"engine": [], "faster": []}

    def record(text, voice, lang, *, total_steps=None, speed=1.0, role="job"):
        seen["engine"].append(speed)
        return Synth(np.zeros(10, dtype="float32"), 0.1, eng.sample_rate, "CPU")

    def fake_faster(wav, factor, rate):
        seen["faster"].append(factor)
        return wav

    monkeypatch.setattr(eng, "synthesize", record)
    monkeypatch.setattr(app_module, "audio_cache", NoCache())
    monkeypatch.setattr(app_module, "_faster", fake_faster)
    return seen


# --------------------------------------------------------------------------
# 1. the registry - turning a voice name into an engine and a Voice
# --------------------------------------------------------------------------

def test_a_qualified_name_returns_that_engines_voice(clean_registry):
    engines.register("fake", FakeEngine)
    eng, voice = engines.resolve("fake:A1")
    assert eng.id == "fake"
    assert voice.id == "A1"


def test_a_bare_voice_name_is_searched_default_engine_first(clean_registry):
    """Two engines can ship a voice with the same id. The bare form - what the
    clipboard hotkey and every pre-item-7 caller send - must keep resolving to
    whichever engine is default, not to whichever registered first.
    """
    engines.register("fake", FakeEngine)
    fake = engines.get("fake")
    fake.voices.append(Voice(id="F1", label="fake's own F1", languages=("en",)))
    engines.set_default("fake")
    eng, voice = engines.resolve("F1")
    assert eng.id == "fake"
    assert voice.label == "fake's own F1"


def test_the_engine_prefix_is_lowercased_before_lookup(clean_registry):
    engines.register("fake", FakeEngine)
    eng, voice = engines.resolve("FAKE:A1")
    assert eng.id == "fake"
    assert voice.id == "A1"


def test_unknown_engine_error_names_the_engines_that_do_exist(clean_registry):
    engines.register("fake", FakeEngine)
    with pytest.raises(engines.UnknownEngine) as exc:
        engines.resolve("bogus:whatever")
    for known in engines.ids():
        assert known in str(exc.value)


def test_unknown_voice_error_names_the_voice_that_was_asked(clean_registry):
    engines.register("fake", FakeEngine)
    with pytest.raises(engines.UnknownVoice) as exc:
        engines.resolve("fake:not-a-real-voice")
    assert "not-a-real-voice" in str(exc.value)


def test_a_name_no_engine_claims_is_an_unknown_voice_not_an_unknown_engine():
    """A bare name searches every engine before giving up, so the honest
    answer is "no voice", never "no engine" - there is no prefix to blame.
    """
    with pytest.raises(engines.UnknownVoice) as exc:
        engines.resolve("totally-not-a-voice")
    assert "totally-not-a-voice" in str(exc.value)


@pytest.mark.parametrize("blank", ["", "   "])
def test_an_empty_or_blank_name_is_an_unknown_voice_not_a_crash(blank):
    with pytest.raises(engines.UnknownVoice):
        engines.resolve(blank)


def test_qualify_joins_engine_and_voice_with_a_colon():
    assert engines.qualify("supertonic", "F1") == "supertonic:F1"


def test_all_engines_yields_the_default_engine_first(clean_registry):
    engines.register("fake", FakeEngine)
    engines.set_default("fake")
    first = next(engines.all_engines())
    assert first.id == "fake"
    assert first is engines.get("fake")


def test_all_voices_pairs_each_voice_with_its_owning_engine(clean_registry):
    engines.register("fake", FakeEngine)
    pairs = engines.all_voices()
    fake_pairs = [(eng, v) for eng, v in pairs if eng.id == "fake"]
    assert {v.id for _eng, v in fake_pairs} == {"A1", "A2"}
    assert all(eng.id == "fake" for eng, _v in fake_pairs)


def test_get_builds_the_engine_once_and_hands_back_the_same_object(clean_registry):
    """`register` takes a factory, not an instance, so nothing stops it being
    called twice - `get` is what has to remember the first result.
    """
    engines.register("fake", FakeEngine)
    first = engines.get("fake")
    second = engines.get("fake")
    assert first is second


def test_set_default_rejects_an_unknown_engine_id(clean_registry):
    with pytest.raises(engines.UnknownEngine):
        engines.set_default("does-not-exist")


# --------------------------------------------------------------------------
# 2. the Supertonic adapter as data - none of this may load a model
# --------------------------------------------------------------------------

@pytest.fixture
def fresh_supertonic():
    """A brand-new adapter, never touched by another test's sessions - so
    `_gpu`/`_cpu` being None afterward actually proves something.
    """
    return st.SupertonicEngine()


def test_list_voices_returns_all_ten_ids_without_loading_a_model(fresh_supertonic):
    voices = fresh_supertonic.list_voices()
    assert [v.id for v in voices] == list(st.VOICE_IDS)
    assert fresh_supertonic._gpu is None
    assert fresh_supertonic._cpu is None


def test_every_voice_speaks_slovak_and_english_but_not_klingon(fresh_supertonic):
    for v in fresh_supertonic.list_voices():
        assert v.speaks("sk")
        assert v.speaks("en")
        assert not v.speaks("klingon")


def test_voice_gender_follows_the_id_prefix(fresh_supertonic):
    for v in fresh_supertonic.list_voices():
        expected = "male" if v.id.startswith("M") else "female"
        assert v.gender == expected


def test_languages_is_the_union_of_all_31_codes(fresh_supertonic):
    langs = fresh_supertonic.languages()
    assert langs == set(st.LANGS)
    assert len(langs) == 31


def test_sample_rate_is_44100(fresh_supertonic):
    assert fresh_supertonic.sample_rate == 44100


def test_capabilities_match_the_spec(fresh_supertonic):
    caps = fresh_supertonic.capabilities
    assert caps.speed_min == 0.7
    assert caps.speed_max == 3.0
    assert caps.model_speed_limit == 1.5
    # Duration headroom: the router asks the model for `speed / (1 + h)` so
    # the tail word of a fast short sentence fits, ffmpeg does the rest.
    # h = 0.25 is the only measured ask keeping all ten voices' tails whole -
    # .cline/evidence/fix-supertonic-trailing-cutoff-20260908/task-1-headroom-choice.md
    assert caps.model_speed_headroom == 0.25
    assert st.MODEL_SPEED_LIMIT == 1.5   # the limit itself never moved
    assert caps.steps == (1, 16)
    assert caps.default_steps == 8
    assert caps.gpu is True
    assert caps.phonemes is False
    assert caps.validates_text is True


def test_weights_licence_is_unknown_so_redistributable_is_false():
    """Deliberate, not an oversight: item 12 must not offer a download of
    weights nobody has actually checked the licence on.
    """
    assert st.LICENCES.weights.code == "unknown"
    assert st.LICENCES.redistributable() is False


# --------------------------------------------------------------------------
# 3. interface conformance - the ABC actually rejects a half-built engine
# --------------------------------------------------------------------------

def test_supertonic_engine_is_a_tts_engine():
    assert issubclass(st.SupertonicEngine, TTSEngine)


def test_a_subclass_missing_list_voices_cannot_be_instantiated():
    class NoListVoices(TTSEngine):
        def synthesize(self, text, voice, lang, *, total_steps=None,
                       speed=1.0, role="job"):
            return Synth(np.zeros(1, dtype="float32"), 0.0, 16000, "CPU")

    with pytest.raises(TypeError):
        NoListVoices()


def test_a_subclass_missing_synthesize_cannot_be_instantiated():
    class NoSynthesize(TTSEngine):
        def list_voices(self):
            return []

    with pytest.raises(TypeError):
        NoSynthesize()


def test_a_minimal_engine_gets_the_default_validate_text_and_phonemise():
    eng = FakeEngine()
    assert eng.validate_text("anything") == (True, [])
    assert eng.phonemise("anything", "sk") is None


# --------------------------------------------------------------------------
# 4. the router - app.synthesize(), with the model call replaced
# --------------------------------------------------------------------------

def test_the_adapter_receives_the_bare_voice_id_even_when_the_caller_qualified_it(
        router, calls):
    app_module.synthesize("ahoj", "supertonic:F1", "sk", 8, 1.0, role=app_module.JOB)
    assert calls[-1]["voice"] == "F1"


def test_speed_above_the_model_limit_is_clamped_and_ffmpeg_makes_up_the_rest(
        router, calls, monkeypatch):
    faster_calls = []

    def fake_faster(wav, factor, rate):
        faster_calls.append((factor, rate))
        return wav

    monkeypatch.setattr(app_module, "_faster", fake_faster)
    # The clamp now leaves room for the declared duration headroom: the model
    # is asked `model_speed / (1 + h)` and ffmpeg stretches the remainder, so
    # the delivered speed still equals the slider's value. Expectations come
    # from the capability, never a hardcoded h.
    caps = st.SupertonicEngine.capabilities
    asked = min(2.0, caps.model_speed_limit) / (1.0 + caps.model_speed_headroom)
    app_module.synthesize("ahoj", "F1", "sk", 8, 2.0, role=app_module.JOB)
    assert calls[-1]["speed"] == pytest.approx(asked)
    assert faster_calls, "_faster was never called for a speed past the model limit"
    assert faster_calls[-1][0] == pytest.approx(2.0 / asked)


def test_speed_at_the_model_limit_never_calls_ffmpeg(router, calls, monkeypatch):
    ran = []
    monkeypatch.setattr(app_module, "_faster", lambda *a, **k: ran.append(1))
    app_module.synthesize("ahoj", "F1", "sk", 8, 1.0, role=app_module.JOB)
    assert calls[-1]["speed"] == pytest.approx(1.0)
    assert not ran, "_faster ran even though speed never exceeded the model limit"


# --------------------------------------------------------------------------
# 4b. the headroom split - the router reads h from the capability
# --------------------------------------------------------------------------

def test_a_headroom_engine_is_asked_model_speed_over_one_plus_h(headroom_router):
    """The plan's Todo-4 arithmetic, pinned literally: the stand-in declares
    `model_speed_limit = 1.5` and `model_speed_headroom = 0.1`, so a 3.0x call
    asks the model for 1.5/1.1 and hands ffmpeg 3.0/(1.5/1.1). The numbers are
    hardcoded on purpose - deriving them from the capability the way the router
    does would re-run the code under test and never catch a formula regression.
    """
    app_module.synthesize("ahoj", "fakeh:A1", "en", 8, 3.0, role=app_module.JOB)

    asked = 1.5 / 1.1
    assert headroom_router["engine"] == [pytest.approx(asked)]
    assert headroom_router["faster"] == [pytest.approx(3.0 / asked)]


def test_headroom_never_applies_at_one_times(headroom_router):
    app_module.synthesize("ahoj", "fakeh:A1", "en", 8, 1.0, role=app_module.JOB)

    assert headroom_router["engine"] == [1.0]
    assert headroom_router["faster"] == []


def test_headroom_never_applies_below_one_times(headroom_router):
    """0.7x is slower than the model already speaks: there is no squeezed tail
    to save, and dividing the ask would speed the model back up.
    """
    app_module.synthesize("ahoj", "fakeh:A1", "en", 8, 0.7, role=app_module.JOB)

    assert headroom_router["engine"] == [0.7]
    assert headroom_router["faster"] == []


def test_an_h_of_zero_leaves_the_router_byte_identical(monkeypatch, clean_registry):
    """Kokoro/Piper regression guard: a default `Capabilities()` carries
    `model_speed_headroom = 0.0`, and dividing by (1 + 0.0) must be exactly
    dividing by 1.0 - the engine is asked the speed itself and ffmpeg is never
    woken. No `pytest.approx` here: byte-identity is the point.
    """
    engines.register("fake", FakeEngine)
    eng = engines.get("fake")
    asked_speeds, faster_factors = [], []

    def record(text, voice, lang, *, total_steps=None, speed=1.0, role="job"):
        asked_speeds.append(speed)
        return Synth(np.zeros(10, dtype="float32"), 0.1, eng.sample_rate, "CPU")

    def fake_faster(wav, factor, rate):
        faster_factors.append(factor)
        return wav

    monkeypatch.setattr(eng, "synthesize", record)
    monkeypatch.setattr(app_module, "audio_cache", NoCache())
    monkeypatch.setattr(app_module, "_faster", fake_faster)

    app_module.synthesize("ahoj", "fake:A1", "en", 8, 3.0, role=app_module.JOB)

    assert asked_speeds == [3.0]
    assert faster_factors == []


def test_the_cache_key_changes_when_only_the_engine_id_differs():
    a = audio_cache.key_for("ahoj", "F1", "sk", 8, 1.0, engine="supertonic", version="3")
    b = audio_cache.key_for("ahoj", "F1", "sk", 8, 1.0, engine="other", version="3")
    assert a != b


def test_the_cache_key_changes_when_only_the_version_differs():
    a = audio_cache.key_for("ahoj", "F1", "sk", 8, 1.0, engine="supertonic", version="3")
    b = audio_cache.key_for("ahoj", "F1", "sk", 8, 1.0, engine="supertonic", version="4")
    assert a != b


class _CacheHit:
    """A cache that already holds the answer - `put` must not be reached."""

    def __init__(self, wav):
        self._wav = wav

    def key_for(self, *args, **kwargs):
        return "hit-key"

    def get(self, key):
        return self._wav

    def put(self, key, wav, rate):
        raise AssertionError("a cache hit must not be written back")


def test_a_cache_hit_returns_backend_cache_and_the_duration_from_the_wav(monkeypatch):
    wav = np.zeros(44100 * 2, dtype="float32")   # 2 seconds at 44100 Hz
    monkeypatch.setattr(app_module, "audio_cache", _CacheHit(wav))
    reached_adapter = []
    monkeypatch.setattr(app_module._supertonic, "synthesize",
                        lambda *a, **k: reached_adapter.append(1))

    result_wav, dur, _elapsed, backend = app_module.synthesize(
        "ahoj", "F1", "sk", 8, 1.0, role=app_module.JOB)

    assert backend == "cache"
    assert dur == pytest.approx(2.0)
    assert result_wav is wav
    assert not reached_adapter, "a cache hit must not call the adapter"


@pytest.mark.parametrize("role", [app_module.PREVIEW, app_module.JOB, app_module.JOB_CPU])
def test_role_reaches_the_adapter_unchanged(router, calls, role):
    app_module.synthesize("ahoj", "F1", "sk", 8, 1.0, role=role)
    assert calls[-1]["role"] == role


# --------------------------------------------------------------------------
# 5. clean_text asks the engine it is handed, not a global
# --------------------------------------------------------------------------

class _RejectsX:
    def validate_text(self, text):
        return False, ["x"]


def test_clean_text_asks_the_engine_it_is_handed():
    cleaned, bad = app_module.clean_text("taxi", _RejectsX())
    assert "x" not in cleaned
    assert bad == ["x"]


def test_clean_text_with_no_engine_uses_the_default_engine(monkeypatch):
    seen = []

    class _Recorder:
        def validate_text(self, text):
            seen.append(text)
            return True, []

    monkeypatch.setattr(app_module, "default_engine", lambda: _Recorder())
    app_module.clean_text("hello")
    assert seen == ["hello"]


# --------------------------------------------------------------------------
# 6. drift guards - the router and the adapter must keep agreeing
# --------------------------------------------------------------------------

def test_app_voices_is_derived_from_the_supertonic_adapters_own_list():
    assert app_module.VOICES == [v.id for v in app_module._supertonic.list_voices()]


def test_app_lang_codes_covers_every_engines_languages():
    """The list must be a superset, not an equal.

    It stopped being Supertonic's list at item 9: Kokoro speaks Mandarin and
    Supertonic does not, so equality would have failed on a correct app. What
    must hold is that no engine can name a language the UI has no word for -
    otherwise `/api/speak` would reject a language its own voice claims.

    The other direction is deliberately allowed: `LANGUAGES` may list a
    language nothing installed speaks yet, because downloading a voice pack
    makes one speakable and the display list must not have to change with it.
    """
    spoken = {lang for eng in engines.all_engines() for lang in eng.languages()}
    assert spoken <= set(app_module.LANG_CODES)
    assert set(st.LANGS) <= set(app_module.LANG_CODES)


def test_role_strings_agree_between_app_and_the_supertonic_adapter():
    assert app_module.PREVIEW == st.PREVIEW
    assert app_module.JOB == st.JOB
    assert app_module.JOB_CPU == st.JOB_CPU


def test_registering_an_engine_under_a_name_it_does_not_answer_to_is_refused(
        clean_registry):
    """A mismatched alias is legal Python and a quiet disaster.

    `resolve("zeta:A1")` would hand back an engine whose `.id` is "fake", and
    the router puts `eng.id` in the cache key - so two names for one engine
    would share clips, while `qualify()` produced a name that does not
    round-trip. It is refused the first time the engine is built.
    """
    engines.register("zeta", FakeEngine)

    with pytest.raises(engines.UnknownEngine) as exc:
        engines.get("zeta")

    assert "zeta" in str(exc.value) and "fake" in str(exc.value)


# --------------------------------------------------------------------------
# 7. the routes that read engine state
#
# `/api/config` reported `_engine is not None` and `_gpu_failures` - two
# module globals that item 7 deleted. No test touched the route, so the suite
# stayed green while the page broke. It asks the adapter now, and this is the
# test that would have caught it.
# --------------------------------------------------------------------------

def test_config_reports_engine_state_without_loading_a_model():
    from fastapi.testclient import TestClient

    body = TestClient(app_module.app).get("/api/config").json()

    assert body["voices"] == app_module.VOICES
    assert body["loaded"] is app_module._supertonic.is_loaded()
    assert body["backend"] == app_module._supertonic.backend_name()
    assert body["gpu_failures"] == app_module._supertonic.gpu_failures
    assert len(body["languages"]) == len(app_module.LANGUAGES)


def test_is_loaded_is_false_until_a_session_exists():
    """`is_ready()` says the files are here; `is_loaded()` says it is warm."""
    eng = st.SupertonicEngine()

    assert eng.is_ready() is True
    assert eng.is_loaded() is False


def test_is_loaded_reports_a_warm_cpu_session_too():
    """On a CPU-only PC `synthesize()` never touches `_gpu` (`using_gpu()` is
    False), so `is_loaded()` must also answer True once `_cpu` is warm - not
    only when the GPU session exists. No real Session is built here; the
    field is just set to a stand-in, matching the pure-data style above."""
    eng = st.SupertonicEngine()

    eng._cpu = object()

    assert eng.is_loaded() is True
