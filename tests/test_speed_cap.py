# -*- coding: utf-8 -*-
"""The speed ceiling a PC without a working ffmpeg really has.

Everything above an engine's own `model_speed_limit` is an ffmpeg atempo
pass. `_faster` already caught a failed pass and handed the clip back at the
engine's pace - so the read was simply slower than asked, with nothing said
anywhere. These pin the four halves of the repair:

- the probe RUNS ffmpeg, because an `ffmpeg.exe` with no avcodec beside it
  exists and still cannot start;
- `speed_range_for` collapses to 1.0 for an engine that hands the WHOLE speed
  change to ffmpeg, and only lowers the top for one that does its own;
- the cap is applied where the speed is DECIDED, so `X-Speed-Applied` and the
  audio-cache key are not left claiming a speed nobody heard;
- the ceiling can be lifted without a restart, which is the only thing that
  makes the repair hint worth printing.
"""

from __future__ import annotations

import subprocess
import types

import pytest
from fastapi.testclient import TestClient

import app as app_module


class _Caps:
    """Just the four fields `speed_range_for` reads."""

    def __init__(self, speed_min, speed_max, model_speed_limit, handles_speed):
        self.speed_min = speed_min
        self.speed_max = speed_max
        self.model_speed_limit = model_speed_limit
        self.handles_speed = handles_speed


SUPERTONIC = _Caps(0.7, 3.0, 1.5, True)
PIPER = _Caps(0.5, 3.0, 1.0, False)


@pytest.fixture(autouse=True)
def _forget_the_probe():
    """Never let one test's cached answer decide the next one's."""
    app_module._FFMPEG_PROBE = None
    yield
    app_module._FFMPEG_PROBE = None


# ---------------------------------------------------------------- the range

def test_with_ffmpeg_the_engines_own_range_stands():
    assert app_module.speed_range_for(SUPERTONIC, ffmpeg_ok=True) == (0.7, 3.0)
    assert app_module.speed_range_for(PIPER, ffmpeg_ok=True) == (0.5, 3.0)


def test_without_ffmpeg_only_the_top_moves_for_an_engine_that_does_its_own_speed():
    # Supertonic slows down by itself, so the floor is untouched; above 1.5x
    # it starts dropping the last words of a sentence, so that is the top.
    assert app_module.speed_range_for(SUPERTONIC, ffmpeg_ok=False) == (0.7, 1.5)


def test_without_ffmpeg_an_ffmpeg_only_engine_collapses_to_exactly_one():
    # Piper is asked for 1.0 and ffmpeg does the whole job, so with no ffmpeg
    # there is no speed change in EITHER direction. Reporting 0.5-1.0 here
    # would be the same silent lie the other way round.
    assert app_module.speed_range_for(PIPER, ffmpeg_ok=False) == (1.0, 1.0)


def test_the_range_is_asked_of_the_probe_when_nobody_says(monkeypatch):
    monkeypatch.setattr(app_module, "ffmpeg_status",
                        lambda refresh=False: {"available": False})
    assert app_module.speed_range_for(SUPERTONIC) == (0.7, 1.5)


# ----------------------------------------------------------------- capping

def _fake_engine(caps):
    return types.SimpleNamespace(capabilities=caps)


def test_capped_speed_holds_a_request_inside_the_range(monkeypatch):
    monkeypatch.setattr(app_module, "ffmpeg_status",
                        lambda refresh=False: {"available": False})
    monkeypatch.setattr(app_module.engines, "resolve",
                        lambda name: (_fake_engine(SUPERTONIC), None))
    assert app_module.capped_speed(3.0, "supertonic:F1") == 1.5
    assert app_module.capped_speed(1.2, "supertonic:F1") == 1.2
    assert app_module.capped_speed(0.7, "supertonic:F1") == 0.7


def test_capped_speed_leaves_a_voice_nothing_can_resolve_alone(monkeypatch):
    def boom(name):
        raise LookupError(name)

    monkeypatch.setattr(app_module.engines, "resolve", boom)
    # `synthesize()` raises on this voice a moment later with a far better
    # message than a silently changed speed.
    assert app_module.capped_speed(2.5, "nonsense:zzz") == 2.5


def test_the_cache_key_is_built_from_the_capped_speed(monkeypatch):
    """A 3.0x clip that is really 1.5x must not be stored under 3.0x.

    It would be served back for every later 3.0x request, and the cap would
    then outlive the repair that fixed ffmpeg.
    """
    seen = {}

    def spy(text, voice, lang, total_steps, speed):
        seen["speed"] = speed
        raise RuntimeError("stop here - the key is all this test wants")

    monkeypatch.setattr(app_module, "ffmpeg_status",
                        lambda refresh=False: {"available": False})
    monkeypatch.setattr(app_module.engines, "resolve",
                        lambda name: (_fake_engine(SUPERTONIC), None))
    monkeypatch.setattr(app_module, "_spoken_cache_key", spy)
    with pytest.raises(RuntimeError):
        app_module.synthesize("hi", "supertonic:F1", "en", 16, 3.0)
    assert seen["speed"] == 1.5


# ------------------------------------------------------------------- probe

def test_a_missing_binary_is_reported_as_not_found():
    out = app_module._probe_ffmpeg("C:\\no\\such\\place\\ffmpeg.exe")
    assert out["available"] is False
    assert out["reason"] == "not-found"


def test_an_exe_that_will_not_start_is_the_avcodec_case(monkeypatch):
    """The whole reason the probe RUNS ffmpeg instead of looking for the file.

    An ffmpeg.exe whose avcodec DLL is missing is on disk and still cannot
    start: Windows refuses the process before a byte is printed.
    """
    def boom(*a, **k):
        raise OSError(1114, "A DLL initialization routine failed")

    monkeypatch.setattr(subprocess, "run", boom)
    out = app_module._probe_ffmpeg("ffmpeg.exe")
    assert out["available"] is False
    assert out["reason"] == "will-not-start"
    assert "avcodec" in out["detail"]


def test_a_nonzero_exit_names_avcodec_too(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=3221225781, stdout=b"", stderr=b""))
    out = app_module._probe_ffmpeg("ffmpeg.exe")
    assert out["available"] is False
    assert out["reason"] == "will-not-start"
    assert "avcodec" in out["detail"]


def test_an_ffmpeg_with_no_avcodec_line_is_refused(monkeypatch):
    # It ran. Believe what it printed, never the filename.
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout=b"ffmpeg version 8.0\nlibavutil 59\n", stderr=b""))
    out = app_module._probe_ffmpeg("ffmpeg.exe")
    assert out["available"] is False
    assert out["reason"] == "no-avcodec"


def test_a_working_ffmpeg_is_available_and_carries_no_hint(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout=b"ffmpeg version 8.0.1\nlibavcodec 61. 3.100\n",
        stderr=b""))
    out = app_module.ffmpeg_status(refresh=True)
    assert out["available"] is True
    assert out["hint"] == ""


def test_an_unavailable_ffmpeg_always_carries_a_repair(monkeypatch):
    """A ceiling with no way up is the worse half of the same fault."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=1, stdout=b"", stderr=b""))
    out = app_module.ffmpeg_status(refresh=True)
    assert out["available"] is False
    assert out["hint"].strip()


def test_the_probe_runs_once(monkeypatch):
    calls = []

    def counted(*a, **k):
        calls.append(1)
        return types.SimpleNamespace(returncode=0, stdout=b"libavcodec", stderr=b"")

    monkeypatch.setattr(subprocess, "run", counted)
    app_module.ffmpeg_status(refresh=True)
    app_module.ffmpeg_status()
    app_module.ffmpeg_status()
    assert len(calls) == 1


# ---------------------------------------------------------------- the wire

def test_config_reports_the_ceiling_per_engine():
    client = TestClient(app_module.app)
    cfg = client.get("/api/config").json()
    assert isinstance(cfg["ffmpeg"], dict)
    assert "available" in cfg["ffmpeg"]
    assert cfg["default_engine"]
    for eng in cfg["engines"]:
        assert eng["speed_floor"] <= eng["speed_cap"]
        assert eng["speed_cap"] <= eng["capabilities"]["speed_max"]


def test_recheck_asks_again_and_answers_with_the_new_ceiling(monkeypatch):
    client = TestClient(app_module.app)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=1, stdout=b"", stderr=b""))
    broken = client.post("/api/ffmpeg/recheck").json()
    assert broken["ffmpeg"]["available"] is False
    assert {e["id"]: e["speed_cap"] for e in broken["engines"]}["supertonic"] == 1.5

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout=b"ffmpeg version 8\nlibavcodec 61", stderr=b""))
    fixed = client.post("/api/ffmpeg/recheck").json()
    assert fixed["ffmpeg"]["available"] is True
    assert {e["id"]: e["speed_cap"] for e in fixed["engines"]}["supertonic"] == 3.0
