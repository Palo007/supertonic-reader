# -*- coding: utf-8 -*-
"""`/api/speak?stream=1` - audio delivered as it is made, not after.

Streaming is opt-in (roadmap item 5): with no `stream` flag the endpoint must
return byte-for-byte what it always has, metric headers included. With the
flag it re-segments the text via `split_for_playback` and yields each piece's
audio as soon as that piece is synthesized, instead of waiting for the whole
text. No GPU, no real model - `app_module.synthesize` is replaced with a
stand-in, the same pattern `tests/test_preview_lane.py` uses.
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
def client(tmp_path, monkeypatch, isolated_dict):
    _settings(tmp_path, monkeypatch)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    return TestClient(app_module.app)


def _fake_synthesize(calls, seconds=0.05):
    """A stand-in `synthesize` that records every call's `role` and args."""

    def fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        calls.append({"text": text, "role": role})
        n = max(int(app_module.SAMPLE_RATE * seconds), 1)
        wav = np.full(n, 0.5, dtype="float32")
        return wav, seconds, 0.01, "CPU"

    return fake


LONG_TEXT = (
    "Prvá veta má dosť znakov na to aby bola samostatný kus. "
    "Druhá veta je tu tiež a má svoj vlastný obsah navyše. "
    "Tretia veta dopĺňa text tak aby vzniklo viac kusov na prehrávanie. "
    "Štvrtá veta je posledná a text sa tu naozaj konči už teraz."
)


def test_stream_yields_early_before_all_pieces_are_synthesized(monkeypatch):
    """The point of the feature: bytes arrive before synthesis is done.

    This drives `_speak_stream` directly rather than through TestClient. Both
    starlette's `TestClient` (via its `portal.call`) and httpx's own
    `ASGITransport` run the whole ASGI response to completion internally
    before handing back anything the test can read - neither actually
    streams to the test process, so timing a `client.stream(...)` consumer
    against them cannot prove early arrival (it was tried; the fake
    synthesize's call count was already maxed out before the first read).
    Pulling `_speak_stream` with bare `next()` calls is a stronger, sleep-free
    proof of the same property: it shows synthesis interleaved with
    yields, one piece per `next()`, not all pieces done up front.
    """
    pieces = app_module.split_for_playback(LONG_TEXT)
    assert len(pieces) > 1, "test text must split into several playback pieces"

    calls: list = []
    monkeypatch.setattr(app_module, "synthesize", _fake_synthesize(calls))

    req = app_module.SpeakRequest(text=LONG_TEXT, voice="M4", lang="sk")
    gen = app_module._speak_stream(LONG_TEXT, req, "sk", "wav", req.voice, req.speed)

    header = next(gen)
    assert header.startswith(b"RIFF")
    assert len(calls) == 0, "the header must not require any synthesis"

    saw_partial_progress = False
    for _ in range(len(pieces)):
        chunk = next(gen)
        assert len(chunk) > 0
        if len(calls) < len(pieces):
            saw_partial_progress = True

    assert saw_partial_progress, (
        f"synthesis never lagged behind consumption: calls={len(calls)} pieces={len(pieces)}"
    )
    assert len(calls) == len(pieces)
    with pytest.raises(StopIteration):
        next(gen)


def test_no_stream_flag_keeps_the_old_contract(client, monkeypatch):
    calls: list = []
    monkeypatch.setattr(app_module, "synthesize", _fake_synthesize(calls))

    resp = client.post("/api/speak", json={"text": "ahoj", "voice": "M4", "lang": "sk"})

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("audio/wav")
    assert "X-Audio-Seconds" in resp.headers
    assert "X-Synth-Seconds" in resp.headers
    assert "X-RTF" in resp.headers
    assert "X-Respelling-Applied" in resp.headers
    assert "Content-Length" in resp.headers  # buffered, not chunked


def test_stream_flag_returns_chunked_wav(client, monkeypatch):
    calls: list = []
    monkeypatch.setattr(app_module, "synthesize", _fake_synthesize(calls))

    with client.stream(
        "POST", "/api/speak",
        json={"text": "ahoj", "voice": "M4", "lang": "sk", "stream": True},
    ) as resp:
        assert resp.status_code == 200
        assert "content-length" not in {k.lower() for k in resp.headers.keys()}
        body = resp.read()

    assert body.startswith(b"RIFF")
    for header in ("X-Audio-Seconds", "X-Synth-Seconds", "X-Respelling-Applied"):
        assert header not in resp.headers


def test_every_streamed_piece_uses_the_preview_role(client, monkeypatch):
    calls: list = []
    monkeypatch.setattr(app_module, "synthesize", _fake_synthesize(calls))

    with client.stream(
        "POST", "/api/speak",
        json={"text": LONG_TEXT, "voice": "M4", "lang": "sk", "stream": True},
    ) as resp:
        assert resp.status_code == 200
        resp.read()

    assert len(calls) > 1
    assert all(c["role"] == app_module.PREVIEW for c in calls)


def test_mp3_format_is_not_wav(client, monkeypatch):
    calls: list = []
    monkeypatch.setattr(app_module, "synthesize", _fake_synthesize(calls))

    with client.stream(
        "POST", "/api/speak",
        json={"text": "ahoj", "voice": "M4", "lang": "sk", "stream": True, "format": "mp3"},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/mpeg")
        body = resp.read()

    assert not body.startswith(b"RIFF")
    assert len(body) > 0


def test_dropped_client_stops_synthesis(monkeypatch):
    """A dropped client must stop the loop, not synthesize into the void.

    Same reasoning as the early-arrival test above: driving `_speak_stream`
    directly lets us call `.close()` on it exactly like Starlette does when a
    client disconnects (it throws `GeneratorExit` in at the suspended
    `yield`), with no reliance on TestClient/ASGITransport actually
    delivering a real mid-stream disconnect - which, being fully-buffered,
    they cannot.
    """
    pieces = app_module.split_for_playback(LONG_TEXT)
    assert len(pieces) > 2, "need room for some pieces to never run"

    calls: list = []
    monkeypatch.setattr(app_module, "synthesize", _fake_synthesize(calls))

    req = app_module.SpeakRequest(text=LONG_TEXT, voice="M4", lang="sk")
    gen = app_module._speak_stream(LONG_TEXT, req, "sk", "wav", req.voice, req.speed)

    next(gen)  # header - no synthesis yet
    next(gen)  # first piece
    assert len(calls) == 1

    gen.close()  # the client gave up - simulate what Starlette does

    assert len(calls) == 1, "closing the stream must not synthesize more pieces"
    with pytest.raises(StopIteration):
        next(gen)


def test_streamed_and_nonstreamed_audio_agree_for_one_piece(client, monkeypatch):
    text = "kratky text"  # short enough to stay a single playback piece
    pieces = app_module.split_for_playback(text)
    assert len(pieces) == 1

    calls: list = []
    monkeypatch.setattr(app_module, "synthesize", _fake_synthesize(calls))
    plain = client.post("/api/speak", json={"text": text, "voice": "M4", "lang": "sk"})
    assert plain.status_code == 200
    plain_samples, _sr = sf.read(io.BytesIO(plain.content), dtype="int16")

    calls.clear()
    with client.stream(
        "POST", "/api/speak",
        json={"text": text, "voice": "M4", "lang": "sk", "stream": True},
    ) as resp:
        assert resp.status_code == 200
        streamed = resp.read()

    assert streamed.startswith(b"RIFF")
    streamed_pcm = streamed[44:]
    streamed_samples = np.frombuffer(streamed_pcm, dtype="<i2")

    assert np.array_equal(plain_samples, streamed_samples)
