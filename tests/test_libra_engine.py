# -*- coding: utf-8 -*-
"""Libra TTS, the fifth adapter behind the engine interface - plan step P1.

Most of this runs without the model: voices, languages, capabilities, licences,
the cache-key version and the "not installed" state are all facts of the
adapter. The real-synthesis tests are skipped when the model folder
(tools/libra/build_model.py) has not been built.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import engines
from engines.base import Synth
from engines.libra import (CODE_COMMIT, DECODER_FLOOR, HF_REVISION, LANGUAGES, MODEL_DIR, REQUIRED, VOICES,
                           LibraEngine, normalize_lang)

needs_real = pytest.mark.skipif(
    not LibraEngine(MODEL_DIR).is_ready(), reason="libra model not built")


def _fake_model(tmp_path: Path) -> Path:
    """Sparse stand-ins sized just over each readiness floor."""
    for name, floor in {**REQUIRED, "onnx/decoder.onnx": DECODER_FLOOR}.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.truncate(floor)
    return tmp_path


@pytest.fixture
def ready(tmp_path):
    return LibraEngine(_fake_model(tmp_path))


def test_not_installed_lists_no_voices(tmp_path):
    eng = LibraEngine(tmp_path / "nothing")
    assert eng.list_voices() == []
    assert not eng.is_ready() and not eng.is_loaded()
    with pytest.raises(FileNotFoundError):
        eng.load() or eng._load()


def test_truncated_model_is_not_ready(tmp_path):
    root = _fake_model(tmp_path)
    (root / "onnx" / "decoder.onnx").write_bytes(b"x")
    assert LibraEngine(root).list_voices() == []


def test_eight_voices_sixteen_languages(ready):
    voices = ready.list_voices()
    assert [v.id for v in voices] == [n for n, _ in VOICES]
    assert len(voices) == 8
    assert {v.gender for v in voices} == {"female", "male"}
    assert sum(v.gender == "female" for v in voices) == 4
    for v in voices:
        assert len(v.languages) == 16 and set(v.languages) == set(LANGUAGES)
        assert v.speaks("de") and not v.speaks("sk")
    assert ready.languages() == set(LANGUAGES)
    assert ready.voice("nina").id == "nina" and ready.voice("zzz") is None


def test_capabilities_and_identity():
    c = LibraEngine.capabilities
    assert (c.handles_speed, c.model_speed_limit, c.steps, c.gpu, c.can_mix, c.phonemes) == \
        (False, 1.0, None, False, False, False)
    assert LibraEngine.id == "libra" and LibraEngine.label == "Libra TTS"
    assert LibraEngine.sample_rate == 24000


def test_version_is_the_cache_key_recipe():
    v = LibraEngine.version
    assert v == f"{HF_REVISION[:7]}-{CODE_COMMIT[:7]}-w4a4-d32-4"
    assert re.fullmatch(r"[0-9a-f]{7}-[0-9a-f]{7}-w4a4-d32-4", v)


def test_pins_agree_with_build_script():
    src = (Path(__file__).parent.parent / "tools" / "libra" / "build_model.py").read_text("utf-8")
    assert f'HF_REVISION = "{HF_REVISION}"' in src
    assert f'CODE_COMMIT = "{CODE_COMMIT}"' in src


def test_licences_are_apache_and_redistributable(ready):
    for v in ready.list_voices():
        L = v.licences
        assert {L.runtime.code, L.weights.code, L.voice.code} == {"Apache-2.0"}
        assert L.redistributable()


def test_lang_normalisation():
    assert normalize_lang("pt-BR") == "pt" and normalize_lang("ZH_cn") == "zh"
    assert normalize_lang("cmn") == "zh" and normalize_lang("") == ""


def test_registers_like_the_others():
    engines.register("libra", lambda: LibraEngine())
    try:
        eng = engines.get("libra")
        assert eng.id == "libra" and engines.qualify("libra", "nina") == "libra:nina"
    finally:
        engines.register("libra", lambda: LibraEngine())


def test_bad_voice_and_language_rejected_before_loading(ready):
    with pytest.raises(ValueError):
        ready.synthesize("hello", "nope", "en")
    # a ready-looking fake folder: the language check must not need real sessions
    ready._runtime = object()
    with pytest.raises(ValueError, match="does not speak"):
        ready.synthesize("ahoj", "nina", "sk")


# --------------------------------------------------------------------------
# real synthesis
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    eng = LibraEngine(MODEL_DIR)
    eng.load()
    return eng


@needs_real
def test_real_voices_match_model_config(real):
    from libra_tts.config import Config
    cfg = Config(str(MODEL_DIR))
    assert [v.id for v in real.list_voices()] == list(cfg.voices)
    assert set(LANGUAGES) == set(cfg.languages)
    assert cfg.sample_rate == real.sample_rate


@needs_real
def test_real_synth_english_and_german(real):
    for text, lang in (("The weather is fine today, and we are going for a walk.", "en"),
                       ("Der Zug nach Berlin faehrt in zehn Minuten ab.", "de")):
        s = real.synthesize(text, "nina", lang)
        assert isinstance(s, Synth) and s.sample_rate == 24000
        assert s.wav.dtype == np.float32 and s.wav.ndim == 1
        assert 1.5 < s.duration < 12 and np.isfinite(s.wav).all()
        assert np.abs(s.wav).max() > 0.05


@needs_real
def test_real_synth_is_deterministic(real):
    a = real.synthesize("Good morning.", "jon", "en").wav
    b = real.synthesize("Good morning.", "jon", "en").wav
    assert len(a) == len(b) and np.allclose(a, b, atol=1e-4)
