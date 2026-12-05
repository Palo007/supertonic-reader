# -*- coding: utf-8 -*-
"""The hotkey lane has to know the ceiling too, not only obey it.

The server caps the audio either way. This lane still needs the number,
because `_bake_ramp` divides the ease-in curve by the TARGET speed: a reader
that believed 2.5x while hearing 1.5x would slow the opening of every read by
two fifths too much. It is also the speed written into the listening figures,
and a reading-speed trend built on a speed nobody heard is worse than none.
"""

from __future__ import annotations

import json
import threading

import pytest

import speak_clipboard as sc


CONFIG = {
    "default_engine": "supertonic",
    "engines": [
        {"id": "supertonic", "speed_floor": 0.7, "speed_cap": 1.5},
        {"id": "piper", "speed_floor": 1.0, "speed_cap": 1.0},
        {"id": "kokoro", "speed_floor": 0.5, "speed_cap": 1.5},
    ],
}


@pytest.fixture(autouse=True)
def _forget_the_cache():
    sc._SPEED_CAP.update({"at": 0.0, "caps": {}, "default": ""})
    yield
    sc._SPEED_CAP.update({"at": 0.0, "caps": {}, "default": ""})


def _serving(payload, calls=None):
    def fake(server, path, body=None, timeout=180):
        if calls is not None:
            calls.append(path)
        assert path == "/api/config"
        return json.dumps(payload).encode("utf-8")
    return fake


def test_a_qualified_voice_is_capped_by_its_own_engine(monkeypatch):
    monkeypatch.setattr(sc, "_call", _serving(CONFIG))
    assert sc.capped_speed("http://x", "supertonic:F1", 2.5) == 1.5
    assert sc.capped_speed("http://x", "piper:sk_SK-lili-medium", 2.5) == 1.0


def test_a_speed_under_the_ceiling_is_left_alone(monkeypatch):
    monkeypatch.setattr(sc, "_call", _serving(CONFIG))
    assert sc.capped_speed("http://x", "supertonic:F1", 1.2) == 1.2


def test_auto_is_read_against_the_default_engine(monkeypatch):
    """This lane sends "auto" whenever the reader has not picked a voice.

    It is a guess - `voice_for_lang()` may land elsewhere - so it is the same
    guess the Quick tab draws, and the server caps the audio regardless.
    """
    monkeypatch.setattr(sc, "_call", _serving(CONFIG))
    assert sc.capped_speed("http://x", "auto", 3.0) == 1.5


def test_a_server_that_will_not_answer_caps_nothing(monkeypatch):
    """Exactly the behaviour this lane had before the ceiling existed."""
    def dead(server, path, body=None, timeout=180):
        raise sc.ServerError("no server")
    monkeypatch.setattr(sc, "_call", dead)
    assert sc.capped_speed("http://x", "supertonic:F1", 2.5) == 2.5


def test_a_server_too_old_to_report_a_ceiling_caps_nothing(monkeypatch):
    monkeypatch.setattr(sc, "_call", _serving({"engines": [{"id": "supertonic"}]}))
    assert sc.capped_speed("http://x", "supertonic:F1", 2.5) == 2.5


def test_the_config_is_asked_for_once_per_window(monkeypatch):
    """`refresh()` runs between every sentence; one fetch each would be silly."""
    calls = []
    monkeypatch.setattr(sc, "_call", _serving(CONFIG, calls))
    for _ in range(5):
        sc.capped_speed("http://x", "supertonic:F1", 2.5)
    assert len(calls) == 1


def test_refresh_holds_the_live_speed_to_the_ceiling(monkeypatch):
    """The whole point: `live` is what the bake and the card read."""
    monkeypatch.setattr(sc, "_call", _serving(CONFIG))
    monkeypatch.setattr(sc, "api_settings",
                        lambda server: {"speed": 2.5, "voice": "supertonic:F1"})
    reader = sc.Reader.__new__(sc.Reader)
    reader.cfg = {"server": "http://x"}
    reader.live = {}
    reader.pinned = {}
    reader.lock = threading.Lock()       # refresh() locks its live writes
    reader.refresh()
    assert reader.live["speed"] == 1.5


def test_refresh_leaves_a_speed_the_machine_can_reach(monkeypatch):
    monkeypatch.setattr(sc, "_call", _serving(CONFIG))
    monkeypatch.setattr(sc, "api_settings",
                        lambda server: {"speed": 1.3, "voice": "supertonic:F1"})
    reader = sc.Reader.__new__(sc.Reader)
    reader.cfg = {"server": "http://x"}
    reader.live = {}
    reader.pinned = {}
    reader.lock = threading.Lock()       # refresh() locks its live writes
    reader.refresh()
    assert reader.live["speed"] == 1.3


def test_the_pin_decides_the_voice_and_the_voice_decides_the_ceiling(monkeypatch):
    """The cap is taken LAST, after `pinned` has had its say."""
    monkeypatch.setattr(sc, "_call", _serving(CONFIG))
    monkeypatch.setattr(sc, "api_settings",
                        lambda server: {"speed": 2.5, "voice": "supertonic:F1"})
    reader = sc.Reader.__new__(sc.Reader)
    reader.cfg = {"server": "http://x"}
    reader.live = {}
    reader.pinned = {"voice": "piper:sk_SK-lili-medium"}
    reader.lock = threading.Lock()       # refresh() locks its live writes
    reader.refresh()
    assert reader.live["speed"] == 1.0
