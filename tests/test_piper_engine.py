# -*- coding: utf-8 -*-
"""Piper, the second adapter behind the engine interface - roadmap item 8.

`engines/piper.py` disagrees with Supertonic on nearly everything the
interface has to paper over: sample rate is per-voice, there is no step
count, speed control cannot be trusted (`handles_speed=False`), and licences
are read per voice from a MODEL_CARD instead of being one fact about the
engine. This file tests all four, plus the router and job-manager code that
reacts to them.

No real 63 MB model is required for most of this file. `list_voices()` and
`_licence_from_model_card()` only ever read a `.onnx.json` and a
`.MODEL_CARD` - never the `.onnx` payload - so a fake voices directory built
in `tmp_path` with a zero-byte `.onnx` stand-in is enough to exercise
discovery, licensing, and capabilities.

Only the handful of tests under "real synthesis" load an actual Piper voice,
and each of those is guarded by `needs_real` so the file still passes on a
machine that has never downloaded one.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import app as app_module
import jobs
from engines.base import Licence, Licences, Synth
from engines.piper import (
    RUNTIME_LICENCE, WEIGHTS_LICENCE, PiperEngine, _licence_from_model_card,
)

REAL_DIR = Path.home() / ".cache" / "supertonic3" / "piper"
REAL_SK = REAL_DIR / "sk_SK-lili-medium.onnx"
needs_real = pytest.mark.skipif(not REAL_SK.exists(), reason="piper voice not installed")


# --------------------------------------------------------------------------
# shared fixtures
# --------------------------------------------------------------------------

CONFIG_SK = {
    "audio": {"sample_rate": 22050, "quality": "medium"},
    "espeak": {"voice": "sk"},
    "num_speakers": 1,
    "language": {"code": "sk_SK", "family": "sk", "name_english": "Slovak"},
    "dataset": "lili",
}


def _write_voice(voices_dir: Path, voice_id: str, config: dict | None = None,
                  model_card: str | None = None) -> None:
    """Drop a fake voice into `voices_dir`: a zero-byte `.onnx`, its
    `.onnx.json`, and (optionally) a `.MODEL_CARD` - exactly what `_scan`
    reads, and nothing that needs a real model.
    """
    (voices_dir / f"{voice_id}.onnx").write_bytes(b"")
    if config is not None:
        (voices_dir / f"{voice_id}.onnx.json").write_text(
            json.dumps(config), encoding="utf-8")
    if model_card is not None:
        (voices_dir / f"{voice_id}.MODEL_CARD").write_text(
            model_card, encoding="utf-8")


# --------------------------------------------------------------------------
# 1. voice discovery from a fake directory - no real models
# --------------------------------------------------------------------------

def test_one_voice_is_found_with_its_facts_from_the_config(tmp_path):
    _write_voice(tmp_path, "sk_SK-lili-medium", CONFIG_SK,
                 "* License: CC0\n")
    eng = PiperEngine(voices_dir=tmp_path)

    voices = eng.list_voices()

    assert len(voices) == 1
    v = voices[0]
    assert v.id == "sk_SK-lili-medium"
    assert v.label == "lili (Slovak, medium)"
    assert v.languages == ("sk",)
    assert v.sample_rate == 22050
    assert v.notes == "1 speaker(s), espeak-ng voice sk"


def test_an_onnx_with_no_sibling_json_is_skipped(tmp_path):
    (tmp_path / "orphan.onnx").write_bytes(b"")

    eng = PiperEngine(voices_dir=tmp_path)

    assert eng.list_voices() == []


def test_a_json_that_is_not_valid_json_is_skipped_not_raised(tmp_path):
    (tmp_path / "broken.onnx").write_bytes(b"")
    (tmp_path / "broken.onnx.json").write_text("{not json", encoding="utf-8")

    eng = PiperEngine(voices_dir=tmp_path)

    assert eng.list_voices() == []


def test_a_missing_voices_directory_is_an_empty_list_not_an_exception(tmp_path):
    eng = PiperEngine(voices_dir=tmp_path / "does-not-exist")

    assert eng.list_voices() == []
    assert eng.is_ready() is False


def test_list_voices_is_cached_until_rescan(tmp_path):
    _write_voice(tmp_path, "sk_SK-lili-medium", CONFIG_SK)
    eng = PiperEngine(voices_dir=tmp_path)

    first = eng.list_voices()
    assert len(first) == 1

    # Add a second voice on disk after the first scan; the cached answer
    # must not notice until rescan() is called.
    _write_voice(tmp_path, "en_US-lessac-medium",
                 {**CONFIG_SK, "language": {"family": "en", "name_english": "English"},
                  "dataset": "lessac"})
    assert eng.list_voices() == first

    rescanned = eng.rescan()
    assert len(rescanned) == 2


# --------------------------------------------------------------------------
# 2. licence parsing - item 8's actual point
# --------------------------------------------------------------------------

def test_a_named_licence_like_cc0_is_redistributable(tmp_path):
    card = tmp_path / "v.MODEL_CARD"
    card.write_text("* License: CC0\n", encoding="utf-8")

    licence = _licence_from_model_card(card)

    assert licence.code == "CC0"
    # All four parts must be a clear licence for redistributable() to be
    # True - only `voice` is under test here, so the other three are given
    # the same named licences the real adapter records.
    licences = Licences(runtime=RUNTIME_LICENCE, weights=WEIGHTS_LICENCE, voice=licence)
    assert licences.redistributable() is True


def test_a_url_licence_is_code_custom_and_blocks_redistribution(tmp_path):
    """A URL after "License:" means "read the terms", not "open".

    `en_US-lessac-medium` is Blizzard 2013, which has real conditions on
    reuse. Calling that redistributable just because it is not literally
    "unknown" would be the exact mistake `Licences.NOT_CLEARLY_FREE` exists
    to prevent, so "custom" has to fail `redistributable()` exactly like
    "unknown" does.
    """
    card = tmp_path / "v.MODEL_CARD"
    card.write_text("* License: https://example.org/terms.html\n", encoding="utf-8")

    licence = _licence_from_model_card(card)

    assert licence.code == "custom"
    assert licence.url == "https://example.org/terms.html"
    licences = Licences(voice=licence)
    assert licences.redistributable() is False


def test_no_model_card_file_reports_unknown_and_blocks_redistribution(tmp_path):
    licence = _licence_from_model_card(tmp_path / "missing.MODEL_CARD")

    assert licence.code == "unknown"
    assert Licences(voice=licence).redistributable() is False


def test_a_model_card_with_no_license_line_reports_unknown(tmp_path):
    card = tmp_path / "v.MODEL_CARD"
    card.write_text("Some notes about the dataset.\nNo licence line here.\n",
                    encoding="utf-8")

    licence = _licence_from_model_card(card)

    assert licence.code == "unknown"


def test_license_parsing_is_case_insensitive(tmp_path):
    card = tmp_path / "v.MODEL_CARD"
    card.write_text("* license: CC0\n", encoding="utf-8")

    assert _licence_from_model_card(card).code == "CC0"


def test_not_clearly_free_names_unknown_and_custom():
    assert "unknown" in Licences.NOT_CLEARLY_FREE
    assert "custom" in Licences.NOT_CLEARLY_FREE


# --------------------------------------------------------------------------
# 3. capabilities the router reads
# --------------------------------------------------------------------------

def test_piper_has_no_step_count_at_all():
    caps = PiperEngine.capabilities
    assert caps.steps is None
    assert caps.default_steps is None


def test_piper_capabilities_match_the_spec():
    caps = PiperEngine.capabilities
    assert caps.gpu is False
    assert caps.phonemes is True
    assert caps.validates_text is False
    assert caps.handles_speed is False


def test_validate_text_default_says_it_can_speak_anything(tmp_path):
    """Piper has no `validate_text` override: espeak-ng drops what it cannot
    say instead of raising, so the base class's (True, []) is the honest
    answer and `clean_text` becomes a no-op for this engine.
    """
    eng = PiperEngine(voices_dir=tmp_path)

    ok, bad = eng.validate_text("emoji anything \U0001F600")

    assert ok is True
    assert bad == []


# --------------------------------------------------------------------------
# 4. the router honours handles_speed=False
# --------------------------------------------------------------------------

class _NoCache:
    """Always misses, never stores - keeps these tests off the real disk
    cache the same way tests/test_engine_interface.py's NoCache does."""

    def key_for(self, *args, **kwargs):
        return "test-key"

    def get(self, key):
        return None

    def put(self, key, wav, rate):
        return None


@pytest.fixture
def recorder(monkeypatch):
    """Record every call the router makes to an adapter's `synthesize` and
    to `app._faster`, without loading any real model.
    """
    calls = {"piper": [], "supertonic": [], "faster": []}

    def fake_piper_synthesize(text, voice, lang, *, total_steps=None,
                               speed=1.0, role=app_module.JOB):
        calls["piper"].append({"speed": speed})
        return Synth(np.zeros(22050, dtype="float32"), 1.0, 22050, "CPU (Piper)")

    def fake_supertonic_synthesize(text, voice, lang, *, total_steps=None,
                                    speed=1.0, role=app_module.JOB):
        calls["supertonic"].append({"speed": speed})
        return Synth(np.zeros(44100, dtype="float32"), 1.0, 44100, "CPU")

    def fake_faster(wav, factor, rate=44100):
        calls["faster"].append(factor)
        return wav

    monkeypatch.setattr(app_module._piper, "synthesize", fake_piper_synthesize)
    monkeypatch.setattr(app_module._supertonic, "synthesize", fake_supertonic_synthesize)
    monkeypatch.setattr(app_module, "_faster", fake_faster)
    monkeypatch.setattr(app_module, "audio_cache", _NoCache())
    return calls


def test_speeding_up_a_piper_voice_asks_the_model_for_1x_and_ffmpeg_for_2x(recorder):
    app_module.synthesize("ahoj", "piper:sk_SK-lili-medium", "sk", 8, 2.0,
                          role=app_module.JOB)

    assert recorder["piper"] == [{"speed": 1.0}]
    assert recorder["faster"] == [2.0]


def test_slowing_down_a_piper_voice_also_goes_through_ffmpeg(recorder):
    """This is the case that used to be skipped entirely: the old code only
    ran ffmpeg's atempo pass above the model's speed limit, so asking for
    0.5x used to reach the model directly - and Piper's length_scale at 0.5x
    is measurably wrong (see engines/piper.py). `handles_speed=False` routes
    every non-1.0 speed through ffmpeg, faster or slower alike.
    """
    app_module.synthesize("ahoj", "piper:sk_SK-lili-medium", "sk", 8, 0.5,
                          role=app_module.JOB)

    assert recorder["piper"] == [{"speed": 1.0}]
    assert recorder["faster"] == [0.5]


def test_piper_at_speed_one_never_calls_ffmpeg(recorder):
    app_module.synthesize("ahoj", "piper:sk_SK-lili-medium", "sk", 8, 1.0,
                          role=app_module.JOB)

    assert recorder["piper"] == [{"speed": 1.0}]
    assert recorder["faster"] == []


def test_supertonic_still_handles_its_own_speed_unlike_piper(recorder):
    """Contrast case: Supertonic's `handles_speed` is True, so the router
    still drives the model's own speed control - but it holds back the
    engine's declared duration headroom (`model_speed_headroom`) so the
    tail word fits, and ffmpeg finishes the speed-up. Piper gets no such
    trust: `handles_speed=False` sends the model 1.0 and ffmpeg does the
    whole job. Expectations are computed from the declared capability, so
    this pin follows whatever headroom ships.
    """
    h = app_module._supertonic.capabilities.model_speed_headroom
    speed = 1.2
    asked = speed / (1.0 + h)
    app_module.synthesize("ahoj", "supertonic:F1", "sk", 8, speed,
                          role=app_module.JOB)

    assert recorder["supertonic"] == [{"speed": pytest.approx(asked)}]
    assert recorder["faster"] == [pytest.approx(speed / asked)]


# --------------------------------------------------------------------------
# 5. app.rate_for
# --------------------------------------------------------------------------

@needs_real
def test_rate_for_a_piper_voice_is_22050():
    # Resolving "piper:..." goes through the real registry, which scans the
    # real voices directory - so this one needs the voice actually installed.
    assert app_module.rate_for("piper:sk_SK-lili-medium") == 22050


def test_rate_for_a_qualified_supertonic_voice_is_44100():
    assert app_module.rate_for("supertonic:F1") == 44100


def test_rate_for_a_bare_voice_name_is_44100():
    assert app_module.rate_for("F1") == 44100


# --------------------------------------------------------------------------
# 6. jobs.JobManager._sample_rate
# --------------------------------------------------------------------------
#
# JobManager.__init__ starts a worker thread, so these tests call
# `_sample_rate` unbound against a bare SimpleNamespace instead of
# constructing a real manager - the method only ever reads `self._rate_for`.

def test_sample_rate_uses_the_rate_for_hook_when_given():
    fake_self = SimpleNamespace(_rate_for=lambda voice: 22050)
    fake_job = SimpleNamespace(voice="piper:sk_SK-lili-medium")

    assert jobs.JobManager._sample_rate(fake_self, fake_job) == 22050


def test_sample_rate_falls_back_to_44100_when_no_hook_is_given():
    fake_self = SimpleNamespace(_rate_for=None)
    fake_job = SimpleNamespace(voice="piper:sk_SK-lili-medium")

    assert jobs.JobManager._sample_rate(fake_self, fake_job) == jobs.SAMPLE_RATE == 44100


def test_sample_rate_falls_back_to_44100_when_the_hook_raises():
    def boom(voice):
        raise LookupError("bad voice")

    fake_self = SimpleNamespace(_rate_for=boom)
    fake_job = SimpleNamespace(voice="nonsense")

    assert jobs.JobManager._sample_rate(fake_self, fake_job) == 44100


def test_sample_rate_falls_back_to_44100_when_the_hook_returns_zero():
    fake_self = SimpleNamespace(_rate_for=lambda voice: 0)
    fake_job = SimpleNamespace(voice="piper:sk_SK-lili-medium")

    assert jobs.JobManager._sample_rate(fake_self, fake_job) == 44100


# --------------------------------------------------------------------------
# 7. real synthesis - only these touch an actual Piper voice
# --------------------------------------------------------------------------

@needs_real
def test_synthesize_a_real_slovak_sentence():
    eng = PiperEngine()

    out = eng.synthesize("Dobrý deň.", "sk_SK-lili-medium", "sk", speed=1.0)

    assert out.sample_rate == 22050
    assert out.wav.dtype == np.float32
    assert out.wav.ndim == 1
    assert out.wav.size > 0
    assert out.duration > 0
    assert out.backend == "CPU (Piper)"
    assert out.elapsed > 0


@needs_real
def test_total_steps_is_ignored_rather_than_raising():
    eng = PiperEngine()

    out = eng.synthesize("Dobrý deň.", "sk_SK-lili-medium", "sk",
                         total_steps=99, speed=1.0)

    assert out.wav.size > 0


@needs_real
def test_phonemise_returns_ipa_containing_d_for_dobry_den():
    eng = PiperEngine()

    ipa = eng.phonemise("Dobrý deň", "sk")

    assert ipa
    assert "d" in ipa


@needs_real
def test_phonemise_with_no_voice_for_that_language_returns_none():
    eng = PiperEngine()

    assert eng.phonemise("hello", "klingon") is None


@needs_real
def test_synthesize_an_uninstalled_voice_raises_file_not_found():
    eng = PiperEngine()

    with pytest.raises(FileNotFoundError):
        eng.synthesize("hi", "not-a-real-voice", "en")
