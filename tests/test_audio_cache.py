"""Checks for the finished-audio disk cache.

The contract that matters: a hit returns the same audio, a miss is silent, and
nothing in here may ever raise — a broken cache must cost you time, never your
audio. No model and no server needed.
"""

from __future__ import annotations

import numpy as np
import pytest

import audio_cache


SR = 44100


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Point the cache at a throwaway directory and reset its sweep counter."""
    monkeypatch.setenv("SUPERTONIC_CACHE_DIR", str(tmp_path / "audio"))
    monkeypatch.delenv("SUPERTONIC_NO_CACHE", raising=False)
    monkeypatch.setenv("SUPERTONIC_CACHE_MB", "512")
    monkeypatch.setattr(audio_cache, "_bytes_since_sweep", 0)
    assert "pytest" in str(audio_cache.cache_dir()).lower()
    return audio_cache.cache_dir()


def tone(seconds: float = 0.25, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ---- keys ---------------------------------------------------------------

def test_same_request_same_key():
    a = audio_cache.key_for("Dobrý deň", "F1", "sk", 8, 1.0)
    b = audio_cache.key_for("Dobrý deň", "F1", "sk", 8, 1.0)
    assert a == b


@pytest.mark.parametrize("changed", [
    {"text": "Dobrý večer"},
    {"voice": "M2"},
    {"lang": "cs"},
    {"total_steps": 12},
    {"speed": 1.5},
])
def test_every_input_changes_the_key(changed):
    base = dict(text="Dobrý deň", voice="F1", lang="sk", total_steps=8, speed=1.0)
    assert audio_cache.key_for(**base) != audio_cache.key_for(**{**base, **changed})


def test_float_noise_in_speed_still_hits():
    """A slider can emit 1.0500000000000002; it must reach the same clip."""
    assert (audio_cache.key_for("x", "F1", "sk", 8, 1.05)
            == audio_cache.key_for("x", "F1", "sk", 8, 1.0500000000000002))


def test_key_version_invalidates_everything(monkeypatch):
    before = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    monkeypatch.setattr(audio_cache, "KEY_VERSION", audio_cache.KEY_VERSION + 1)
    assert audio_cache.key_for("x", "F1", "sk", 8, 1.0) != before


# ---- round trip ---------------------------------------------------------

def test_put_then_get_returns_the_same_audio(cache):
    wav = tone()
    key = audio_cache.key_for("Dobrý deň", "F1", "sk", 8, 1.0)

    assert audio_cache.get(key) is None, "cold cache must miss"
    assert audio_cache.put(key, wav, SR) is True

    back = audio_cache.get(key)
    assert back is not None
    assert back.dtype == np.float32
    assert len(back) == len(wav)
    # stored as 16-bit PCM, so allow one quantisation step
    assert np.max(np.abs(back - wav)) < 2 / 32768


def test_duration_survives_the_round_trip(cache):
    wav = tone(seconds=0.5)
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    audio_cache.put(key, wav, SR)
    assert len(audio_cache.get(key)) / SR == pytest.approx(0.5, abs=1e-4)


def test_the_models_2d_shape_is_stored_not_refused(cache):
    """Regression: the model returns (1, N).

    `sf.write` reads that second axis as N channels and fails the whole file
    with "Format not recognised", so a cache that does not squeeze silently
    stores nothing and every clip stays a miss forever.
    """
    flat = tone()
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)

    assert audio_cache.put(key, flat.reshape(1, -1), SR) is True
    back = audio_cache.get(key)
    assert back is not None
    assert back.ndim == 1, "a hit must be mono 1-D, like _faster returns"
    assert len(back) == len(flat)
    assert np.max(np.abs(back - flat)) < 2 / 32768


def test_real_multichannel_audio_is_refused_not_mangled(cache):
    """Two real channels cannot be squeezed away, so do not guess - skip it."""
    stereo = np.stack([tone(), tone(freq=440.0)], axis=1)   # (N, 2)
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    assert audio_cache.put(key, stereo, SR) is False
    assert audio_cache.get(key) is None


def test_empty_audio_is_not_stored(cache):
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    assert audio_cache.put(key, np.zeros(0, dtype=np.float32), SR) is False
    assert audio_cache.get(key) is None


def test_a_half_written_file_is_a_miss_not_a_crash(cache):
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{key}.wav").write_bytes(b"RIFF truncated garbage")
    assert audio_cache.get(key) is None


# ---- switches -----------------------------------------------------------

def test_no_cache_env_turns_it_off(cache, monkeypatch):
    wav = tone()
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    audio_cache.put(key, wav, SR)
    assert audio_cache.get(key) is not None

    monkeypatch.setenv("SUPERTONIC_NO_CACHE", "1")
    assert audio_cache.enabled() is False
    assert audio_cache.get(key) is None, "reads must stop"
    assert audio_cache.put(key, wav, SR) is False, "writes must stop"


def test_zero_cap_stores_nothing(cache, monkeypatch):
    monkeypatch.setenv("SUPERTONIC_CACHE_MB", "0")
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    assert audio_cache.put(key, tone(), SR) is False


def test_a_broken_cap_value_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("SUPERTONIC_CACHE_MB", "not a number")
    assert audio_cache.cap_bytes() == audio_cache._DEFAULT_CAP_MB * 1024 * 1024


# ---- eviction -----------------------------------------------------------

def test_sweep_drops_the_least_recently_used_first(cache):
    """Oldest mtime goes first, and the sweep trims below the cap, not to it."""
    import os

    cache.mkdir(parents=True, exist_ok=True)
    keys = [audio_cache.key_for(f"clip {i}", "F1", "sk", 8, 1.0) for i in range(5)]
    for i, key in enumerate(keys):
        audio_cache.put(key, tone(seconds=0.25), SR)
        os.utime(cache / f"{key}.wav", (1000 + i, 1000 + i))   # oldest = clip 0

    one = (cache / f"{keys[0]}.wav").stat().st_size
    dropped = audio_cache._sweep(cap=int(one * 3.2))           # room for ~2 after trim
    assert dropped >= 2

    survivors = {f.stem for f in cache.glob("*.wav")}
    assert keys[0] not in survivors, "least recently used must go first"
    assert keys[4] in survivors, "most recently used must stay"


def test_get_marks_a_clip_as_recently_used(cache):
    import os

    key_old = audio_cache.key_for("old", "F1", "sk", 8, 1.0)
    key_new = audio_cache.key_for("new", "F1", "sk", 8, 1.0)
    audio_cache.put(key_old, tone(), SR)
    audio_cache.put(key_new, tone(), SR)
    os.utime(cache / f"{key_old}.wav", (1000, 1000))
    os.utime(cache / f"{key_new}.wav", (2000, 2000))

    audio_cache.get(key_old)          # touching it must move it to the front

    one = (cache / f"{key_new}.wav").stat().st_size
    audio_cache._sweep(cap=int(one * 1.5))
    survivors = {f.stem for f in cache.glob("*.wav")}
    assert key_old in survivors and key_new not in survivors


def test_sweep_leaves_a_cache_under_the_cap_alone(cache):
    key = audio_cache.key_for("x", "F1", "sk", 8, 1.0)
    audio_cache.put(key, tone(), SR)
    assert audio_cache._sweep(cap=100 * 1024 * 1024) == 0
    assert audio_cache.get(key) is not None


# ---- stats and clear ----------------------------------------------------

def test_stats_counts_what_is_there(cache):
    assert audio_cache.stats()["files"] == 0
    for i in range(3):
        audio_cache.put(audio_cache.key_for(f"c{i}", "F1", "sk", 8, 1.0), tone(), SR)

    s = audio_cache.stats()
    assert s["files"] == 3
    assert s["size_mb"] > 0
    assert s["enabled"] is True
    assert s["cap_mb"] == pytest.approx(536.9, abs=0.5)


def test_stats_on_a_directory_that_does_not_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERTONIC_CACHE_DIR", str(tmp_path / "never-made"))
    s = audio_cache.stats()
    assert s["files"] == 0 and s["size_mb"] == 0


def test_clear_empties_the_cache(cache):
    for i in range(4):
        audio_cache.put(audio_cache.key_for(f"c{i}", "F1", "sk", 8, 1.0), tone(), SR)
    assert audio_cache.clear() == 4
    assert audio_cache.stats()["files"] == 0
    assert audio_cache.clear() == 0, "clearing twice is not an error"
