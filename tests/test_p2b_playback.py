# -*- coding: utf-8 -*-
"""Libra playback pacing, hotkey/OpenAI expressive fields, tag-free highlight text."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import engines
import speak_clipboard as sc
from engines.libra import LibraEngine

TEXT = ("The committee met on the second floor of the old town hall after three weeks of delays. "
        "The chairwoman had spent the previous evening rereading the budget tables line by line, "
        "and she opened the session by reminding everyone that the deadline was nine days away. "
        "Several members pointed out that the figures for the northern district were incomplete, "
        "and one of them asked rather sharply why the engineering report had arrived so late.")


# --- (A) segment sizes -------------------------------------------------------

def test_no_hint_means_the_old_split():
    assert app_module.split_with_pauses(TEXT) == app_module.split_with_pauses(
        TEXT, first_chars=None, growth=1.0)


def test_first_piece_is_short_and_pieces_grow():
    parts, pauses = app_module.split_with_pauses(TEXT, first_chars=90, growth=1.5, max_chars=200)
    assert len(parts) == len(pauses) > 3
    assert len(parts[0]) <= 90
    for n, p in enumerate(parts):
        assert len(p) <= min(200, int(90 * 1.5 ** n)), (n, len(p))
    assert " ".join(parts).split() == TEXT.split()      # nothing lost or reordered


def test_libra_declares_a_ramp_and_others_do_not():
    ramp = app_module.play_ramp_for("libra:nina")
    assert ramp["first_chars"] == LibraEngine.play_first_chars > 0
    assert ramp["growth"] > 1 and ramp["max_chars"] == LibraEngine.play_segment_chars
    assert app_module.play_ramp_for("supertonic:F1") == {}
    assert app_module.play_ramp_for("") == {}
    assert app_module.play_ramp_for(None) == {}
    assert app_module.play_ramp_for("nosuch:voice") == {}


# --- (A)+(C) /api/segments ---------------------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch, isolated_dict):
    settings = tmp_path / "clipboard.json"
    settings.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    return TestClient(app_module.app)


def test_segments_for_a_ramping_voice_start_small(client, monkeypatch):
    monkeypatch.setattr(app_module, "play_ramp_for",
                        lambda voice: {"first_chars": 50, "growth": 1.5, "max_chars": 200}
                        if voice == "libra:nina" else {})
    plain = client.post("/api/segments", json={"text": TEXT, "lang": "en", "timings": False}).json()
    libra = client.post("/api/segments", json={"text": TEXT, "lang": "en", "voice": "libra:nina",
                                               "timings": False}).json()
    assert len(plain["segments"][0]) > 50            # unchanged for everyone else
    assert len(libra["segments"][0]) <= 50
    assert len(libra["segments"]) > len(plain["segments"])
    assert len(libra["display"]) == len(libra["segments"]) == len(libra["words"])


def test_highlight_text_never_shows_sound_tags(client, monkeypatch):
    monkeypatch.setattr(engines, "known_tags", lambda: ("<sigh>", "<laugh>"))
    r = client.post("/api/segments", json={"text": "Well <sigh> that was long. <laugh> Fine, then.",
                                           "lang": "en", "timings": False}).json()
    assert any("<sigh>" in s for s in r["segments"])         # the engine still gets the tag
    flat = [w for ws in r["words"] for w in ws]
    assert flat == ["Well", "that", "was", "long.", "Fine,", "then."]
    assert not any("<" in d for d in r["display"])
    assert len(r["words"]) == len(r["segments"])


# --- (B) hotkey lane ----------------------------------------------------------

def _capture(monkeypatch):
    seen = {}
    monkeypatch.setattr(sc, "_call", lambda server, path, payload=None, timeout=60: (
        seen.update(path=path, payload=payload) or
        json.dumps({"segments": ["Hi."], "pauses": [1.0]}).encode()))
    return seen


LIVE = {"lang": "en", "voice": "libra:nina", "total_steps": 8, "speed": 1.0}


def test_hotkey_speak_sends_saved_style_and_pace(monkeypatch):
    seen = _capture(monkeypatch)
    sc.api_speak("http://x", "Hi.", {**LIVE, "expressive_style": "warm", "expressive_pace": "slow"})
    assert seen["payload"]["style"] == "warm" and seen["payload"]["pace"] == "slow"


def test_hotkey_speak_without_style_is_unchanged(monkeypatch):
    seen = _capture(monkeypatch)
    sc.api_speak("http://x", "Hi.", {**LIVE, "expressive_style": "", "expressive_pace": "slow"})
    assert "style" not in seen["payload"] and "pace" not in seen["payload"]


def test_hotkey_segments_carry_the_voice_only_when_known(monkeypatch):
    seen = _capture(monkeypatch)
    sc.api_segments("http://x", "Hi.", "en", voice="libra:nina")
    assert seen["payload"]["voice"] == "libra:nina"
    sc.api_segments("http://x", "Hi.", "en", voice="auto")
    assert "voice" not in seen["payload"]
    sc.api_segments("http://x", "Hi.", "en")
    assert "voice" not in seen["payload"]


# --- (B) /v1/audio/speech ------------------------------------------------------

def test_openai_speech_passes_style_and_pace(client, monkeypatch):
    calls = []

    def fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **kw):
        calls.append(kw)
        return np.full(2000, 0.5, dtype="float32"), 0.05, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", fake)
    monkeypatch.setattr(app_module, "trim_silence", lambda wav, rate=None: wav)
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    monkeypatch.setattr(app_module, "note_preview", lambda: None)
    r = client.post("/v1/audio/speech", json={"input": "Hello.", "voice": "supertonic:F1",
                                              "response_format": "wav",
                                              "style": "warm", "pace": "fast"})
    assert r.status_code == 200, r.text
    assert calls[-1]["style"] == "warm" and calls[-1]["pace"] == "fast"
    client.post("/v1/audio/speech", json={"input": "Hello.", "voice": "supertonic:F1",
                                          "response_format": "wav"})
    assert not calls[-1].get("style") and not calls[-1].get("pace")
