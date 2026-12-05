# -*- coding: utf-8 -*-
"""Todo-11 branch-B proof (plan `rich-text-input-continuous-reader`, Cycle-3).

Verdict SWAP (tests/fixtures/timing_decision.json) -> branch B ONLY:
KokoroEngine.version bumped 1.1 -> 1.2, which flows into
audio_cache.key_for(..., version=...) at app.py:374-375 automatically.
These tests prove the old keys miss (stale pre-swap clips NEVER served),
the measured divisor is 600 (NOT the plan-hypothesized 80), EN goes native
with source=native per row, SK NEVER goes native, and a missing model
degrades to seg-only with a warning instead of raising.

Real-model tests need the LOCAL files only (never downloads) and skip when
absent. Interpreter pin: run under .venv/Scripts/python.exe.
"""

import numpy as np
import pytest

import audio_cache
from engines.kokoro import (
    NATIVE_DIVISOR,
    TIMESTAMPED_CANDIDATES,
    KokoroEngine,
)

OLD_VERSION = "1.1"  # pre-swap; must miss every post-swap key

BASE_KW = {"text": "Hello world, this is a test.",
           "voice": "af_heart", "lang": "en", "total_steps": 8, "speed": 1.0}


def _needs_model():
    eng = KokoroEngine()
    return pytest.mark.skipif(
        not eng.is_ready(), reason="kokoro model files absent (local-only)")


def test_version_is_bumped():
    assert KokoroEngine.version == "1.2"


def test_key_changes_with_version_bump():
    """Cycle-3: key_for(version=new) != key_for(version=old)."""
    old = audio_cache.key_for(**BASE_KW, engine="kokoro", version=OLD_VERSION)
    new = audio_cache.key_for(**BASE_KW, engine="kokoro",
                              version=KokoroEngine.version)
    assert old != new


def test_stale_preswap_clip_never_served(tmp_path, monkeypatch):
    """A clip stored under the old version key is unreachable post-swap."""
    monkeypatch.setenv("SUPERTONIC_CACHE_DIR", str(tmp_path))
    old = audio_cache.key_for(**BASE_KW, engine="kokoro", version=OLD_VERSION)
    new = audio_cache.key_for(**BASE_KW, engine="kokoro",
                              version=KokoroEngine.version)
    tone = (np.sin(2 * np.pi * 440 *
                   np.arange(2400, dtype="float32") / 24000)
            .astype("float32") * 0.5)
    assert audio_cache.put(old, tone, 24000) is True
    assert audio_cache.get(old) is not None   # the stale clip IS on disk ...
    assert audio_cache.get(new) is None       # ... but the new key misses it


def test_native_divisor_is_600_not_80():
    assert NATIVE_DIVISOR == 600
    assert NATIVE_DIVISOR != 80


def test_native_pin_records_hash_size_cache():
    from engines.kokoro import FILES, MODEL_FILE

    pin = KokoroEngine().native_pin()
    sha, size = FILES[MODEL_FILE]
    assert pin["model_file"] == MODEL_FILE
    assert pin["sha256"] == sha and pin["size"] == size
    assert pin["cache_dir"] == str(KokoroEngine().model_dir)
    assert pin["needs_duration_output"] is True
    assert pin["divisor"] == 600
    assert set(TIMESTAMPED_CANDIDATES) >= {
        "kokoro-v1.0-timestamped.onnx"}


@_needs_model()
def test_measured_divisor_holds_on_real_model():
    """Direct pred_dur output[1] read: len(audio)/sum == 600 (todo-2)."""
    eng = KokoroEngine()
    kokoro = eng._load()
    assert kokoro.has_timings
    style = kokoro.get_voice_style("af_heart")
    phonemes = kokoro.tokenizer.phonemize("Hello world, this is a test.",
                                          "en-us")
    tokens = kokoro.tokenizer.tokenize(phonemes)
    audio, duration = kokoro._infer(tokens,
                                    kokoro._style_for(style, len(tokens)), 1.0)
    audio = np.asarray(audio).ravel()
    pred_sum = float(np.asarray(duration).ravel().sum())
    assert len(audio) / pred_sum == pytest.approx(600.0, rel=0.01)


@_needs_model()
def test_word_timings_en_native_per_row(capsys):
    eng = KokoroEngine()
    text = "Hello world, this is a simple test."
    rows, source = eng.word_timings(text, "af_heart", "en", speed=1.0)
    assert source == "native"
    assert [r["w"] for r in rows] == text.split()
    starts = [r["start"] for r in rows]
    ends = [r["end"] for r in rows]
    assert all(s >= 0 for s in starts)
    assert all(e > s for s, e in zip(starts, ends))
    assert all(s2 >= e1 - 1e-9 for e1, s2 in zip(ends[:-1], starts[1:]))
    out, _ = capsys.readouterr()
    assert "fallback" not in out  # no silent substitution, no warning either
    for r in rows:
        print(f"row w={r['w']!r} start={r['start']:.3f} "
              f"end={r['end']:.3f} source={source}", flush=True)


@_needs_model()
def test_word_timings_comma_guard_trims_at_speed():
    """1.5x adds PAUSE_PREFIX; the ',' row drops, words stay unshifted."""
    eng = KokoroEngine()
    text = "Hello world, this is a simple test."
    rows, source = eng.word_timings(text, "af_heart", "en", speed=1.5)
    assert source == "native"
    assert [r["w"] for r in rows] == text.split()  # no "," row
    assert rows[0]["start"] >= 0.0
    assert rows[0]["start"] < 0.6  # trimmed pause, not a full pause offset
    ends = [r["end"] for r in rows]
    assert all(s2 >= e1 - 1e-9
               for e1, s2 in zip(ends[:-1], [r["start"] for r in rows][1:]))


def test_word_timings_sk_never_native_no_model_load(tmp_path, capsys):
    """SK falls back BEFORE any model load: EN math never forced on SK."""
    eng = KokoroEngine(model_dir=tmp_path)  # empty dir, nothing to load
    rows, source = eng.word_timings("V danej veci lezi test.", "af_heart",
                                    "sk")
    assert rows == [] and source == "seg-only"
    assert not eng.is_loaded()
    out, _ = capsys.readouterr()
    assert "sk" in out.lower() or "non-EN" in out or "fallback" in out


def test_word_timings_absent_model_falls_back_no_raise(tmp_path, capsys):
    eng = KokoroEngine(model_dir=tmp_path)
    rows, source = eng.word_timings("Hello world.", "af_heart", "en")
    assert rows == [] and source == "seg-only"
    out, _ = capsys.readouterr()
    assert "fallback" in out
