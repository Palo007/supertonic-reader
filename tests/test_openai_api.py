# -*- coding: utf-8 -*-
"""`POST /v1/audio/speech` - the OpenAI-shaped public contract (roadmap item 4).

The route is a thin adapter over `/api/speak`, so these tests are about the
*contract* and not about synthesis: which voice names resolve to what, which
`response_format` values answer and which refuse, and what happens to a
`speed` outside the band the model can deliver.

No GPU and no real model - `app_module.synthesize` is replaced with a
stand-in that records its arguments, the same pattern
`tests/test_speak_stream.py` uses.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import app as app_module


def _settings(tmp_path, monkeypatch):
    settings = tmp_path / "clipboard.json"
    settings.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)


@pytest.fixture
def calls():
    return []


@pytest.fixture
def client(tmp_path, monkeypatch, isolated_dict, calls):
    _settings(tmp_path, monkeypatch)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    monkeypatch.setattr(app_module, "note_preview", lambda: None)

    def fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        calls.append(
            {"text": text, "voice": voice, "lang": lang,
             "total_steps": total_steps, "speed": speed, "role": role}
        )
        n = max(int(app_module.SAMPLE_RATE * 0.05), 1)
        wav = np.full(n, 0.5, dtype="float32")
        return wav, 0.05, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", fake)
    monkeypatch.setattr(app_module, "trim_silence", lambda wav, rate=None: wav)
    return TestClient(app_module.app)


def _mp3_available() -> bool:
    try:
        buf = io.BytesIO()
        sf.write(buf, np.zeros(1000, dtype="float32"), app_module.SAMPLE_RATE,
                 format="MP3", subtype="MPEG_LAYER_III")
    except Exception:
        return False
    return True


# --------------------------------------------------------------------------
# 1. voice names - "engine:voice", OpenAI aliases, and this app's own names
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sent,expected",
    [("alloy", "supertonic:M1"), ("nova", "supertonic:F1"),
     ("shimmer", "supertonic:F4"), ("fable", "supertonic:F5"),
     ("verse", "supertonic:M1"), ("F3", "supertonic:F3"), ("M5", "supertonic:M5"),
     ("supertonic:F2", "supertonic:F2"), ("supertonic:nova", "supertonic:F1"),
     ("SUPERTONIC:M1", "supertonic:M1"), ("Alloy", "supertonic:M1"),
     # Item 8: a second engine, reached by the same name shape.
     ("piper:sk_SK-lili-medium", "piper:sk_SK-lili-medium"),
     ("sk_SK-lili-medium", "piper:sk_SK-lili-medium")],
)
def test_voice_name_resolves(client, calls, sent, expected):
    """The resolved name is always qualified.

    A bare name is searched default-engine-first, so it is only unambiguous
    by luck. Handing the router "supertonic:F1" instead of "F1" makes the
    engine part of the answer rather than of the lookup - and the engine id
    is in the audio cache key, so guessing it twice would be a real bug.
    """
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": sent, "response_format": "wav"})
    assert r.status_code == 200, r.text
    assert calls[-1]["voice"] == expected


def test_every_openai_voice_alias_points_at_a_real_voice():
    for name, target in app_module.OPENAI_VOICE_ALIASES.items():
        assert target in app_module.VOICES, f"{name} -> {target} is not a voice"


def test_unknown_engine_prefix_is_rejected(client):
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": "festival:hal"})
    assert r.status_code == 400
    assert "unknown engine" in r.text
    assert "supertonic" in r.text and "piper" in r.text


def test_a_piper_voice_reaches_the_router_under_its_own_engine(client, calls):
    """Item 8's real proof at the API edge: two engines, one name shape."""
    r = client.post("/v1/audio/speech",
                    json={"input": "Dobry den", "voice": "piper:sk_SK-lili-medium",
                          "language": "sk", "response_format": "wav"})
    assert r.status_code == 200, r.text
    assert calls[-1]["voice"] == "piper:sk_SK-lili-medium"


def test_unknown_voice_is_rejected_with_the_name_sent(client):
    r = client.post("/v1/audio/speech", json={"input": "ahoj", "voice": "gandalf"})
    assert r.status_code == 400
    assert "gandalf" in r.text


def test_model_field_is_accepted_and_ignored(client, calls):
    r = client.post("/v1/audio/speech",
                    json={"model": "tts-1-hd", "input": "ahoj",
                          "voice": "nova", "response_format": "wav"})
    assert r.status_code == 200
    assert calls[-1]["voice"] == "supertonic:F1"


# --------------------------------------------------------------------------
# 2. response_format - what answers today and what says so plainly
# --------------------------------------------------------------------------

def test_wav_is_byte_for_byte_the_same_as_api_speak(client):
    body = {"text": "ahoj svet", "voice": "F1", "lang": "sk", "speed": 1.0}
    old = client.post("/api/speak", json=body)
    new = client.post("/v1/audio/speech",
                      json={"input": "ahoj svet", "voice": "F1",
                            "language": "sk", "response_format": "wav"})
    assert old.status_code == 200 and new.status_code == 200
    assert new.content == old.content
    assert new.headers["content-type"].startswith("audio/wav")


def test_pcm_is_the_wav_without_its_header(client):
    wav = client.post("/v1/audio/speech",
                      json={"input": "ahoj", "voice": "F1", "response_format": "wav"})
    pcm = client.post("/v1/audio/speech",
                      json={"input": "ahoj", "voice": "F1", "response_format": "pcm"})
    assert wav.status_code == 200 and pcm.status_code == 200
    samples, _sr = sf.read(io.BytesIO(wav.content), dtype="float32")
    assert pcm.content == app_module._pcm16_bytes(samples)
    assert pcm.headers["content-type"].startswith("audio/pcm")
    assert pcm.headers["X-Sample-Rate"] == str(app_module.SAMPLE_RATE)


@pytest.mark.skipif(not _mp3_available(), reason="soundfile has no MP3 encoder here")
def test_mp3_is_the_default_format(client):
    r = client.post("/v1/audio/speech", json={"input": "ahoj", "voice": "F1"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("audio/mpeg")
    assert r.headers["content-disposition"].endswith('speech.mp3"')
    assert len(r.content) > 0


@pytest.mark.parametrize("fmt", ["opus", "aac", "flac"])
def test_formats_we_cannot_encode_yet_say_so(client, fmt):
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": "F1", "response_format": fmt})
    assert r.status_code == 400
    assert "not encoded" in r.text
    for supported in app_module.OPENAI_FORMATS:
        assert supported in r.text


def test_nonsense_format_is_rejected(client):
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": "F1", "response_format": "wma"})
    assert r.status_code == 400
    assert "unknown response_format" in r.text


# --------------------------------------------------------------------------
# 3. speed - OpenAI's range in, this server's range out
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sent,applied",
    [(1.0, 1.0), (0.25, 0.7), (0.5, 0.7), (0.7, 0.7),
     (1.5, 1.5), (3.0, 3.0), (4.0, 3.0)],
)
def test_speed_is_clamped_into_the_deliverable_band(client, calls, sent, applied):
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": "F1",
                          "response_format": "wav", "speed": sent})
    assert r.status_code == 200, r.text
    assert calls[-1]["speed"] == pytest.approx(applied)
    assert r.headers["X-Speed-Applied"] == f"{applied:.3f}"


@pytest.mark.parametrize("sent", [0.1, 0.24, 4.01, 10.0, -1.0])
def test_speed_outside_openais_own_range_is_a_400(client, sent):
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": "F1", "speed": sent})
    assert r.status_code == 400
    assert "speed must be between" in r.text


# --------------------------------------------------------------------------
# input, language and streaming
# --------------------------------------------------------------------------

def test_input_longer_than_openais_cap_is_refused(client):
    r = client.post("/v1/audio/speech",
                    json={"input": "a" * (app_module.OPENAI_INPUT_MAX + 1),
                          "voice": "F1"})
    assert r.status_code == 422


def test_empty_input_is_refused(client):
    r = client.post("/v1/audio/speech", json={"input": "", "voice": "F1"})
    assert r.status_code == 422


def test_language_defaults_to_auto_detection(client, calls, monkeypatch):
    monkeypatch.setattr(app_module, "detect_lang", lambda text: "en")
    r = client.post("/v1/audio/speech",
                    json={"input": "hello there", "voice": "nova",
                          "response_format": "wav"})
    assert r.status_code == 200, r.text
    assert calls[-1]["lang"] == "en"


def test_unknown_language_is_rejected(client):
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": "F1", "language": "klingon"})
    assert r.status_code == 400
    assert "unknown language" in r.text


def test_streaming_reuses_the_item_5_path(client, calls):
    """A streamed answer must carry item 5's own header, not a finished file.

    `TestClient` buffers the whole body, so chunk counts prove nothing about
    timing. What it does prove is which code path ran: `_speak_stream` opens
    with a 44-byte RIFF header whose sizes are 0xFFFFFFFF ("unknown length"),
    which `sf.write` would never produce.
    """
    r = client.post(
        "/v1/audio/speech",
        json={"input": "Prva veta. Druha veta.", "voice": "F1",
              "language": "sk", "response_format": "wav", "stream": True},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("audio/wav")
    assert r.content[:44] == app_module._wav_stream_header()
    assert r.headers["X-Speed-Applied"] == "1.000"
    assert calls, "streaming never reached synthesize"
    assert all(c["role"] == app_module.PREVIEW for c in calls)


def test_streaming_mp3_gets_the_mp3_media_type(client):
    r = client.post(
        "/v1/audio/speech",
        json={"input": "Prva veta.", "voice": "F1", "language": "sk",
              "response_format": "mp3", "stream": True},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("audio/mpeg")
    assert r.content[:4] != b"RIFF"


def test_pcm_cannot_stream(client):
    r = client.post("/v1/audio/speech",
                    json={"input": "ahoj", "voice": "F1",
                          "response_format": "pcm", "stream": True})
    assert r.status_code == 400
    assert "cannot stream" in r.text
