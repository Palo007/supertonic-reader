"""The now-playing channel: the hotkey lane reports where it is in a read,
in-memory only, so an in-page highlight extension can light the sentence
and word it is watching. See .kilo/plans/in-page-highlight-extension.md.

TestClient buffers streaming responses, so SSE timing is never asserted
over HTTP here. The store/fan-out is driven directly, and the generator
is driven with asyncio, the way this repo already does for `_tab_event_stream`.
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import app as app_mod

client = TestClient(app_mod.app)


@pytest.fixture(autouse=True)
def _clean_state():
    with app_mod._now_lock:
        app_mod._now_playing.clear()
        app_mod._now_subscribers.clear()
    yield
    with app_mod._now_lock:
        app_mod._now_playing.clear()
        app_mod._now_subscribers.clear()


def test_unknown_event_is_422():
    r = client.post("/api/now-playing", json={"event": "bogus", "session": "s1"})
    assert r.status_code == 422


def test_segment_from_wrong_session_is_dropped():
    r = client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    assert r.json() == {"ok": True}

    r = client.post("/api/now-playing", json={
        "event": "segment", "session": "s2", "index": 0, "duration": 1.0,
        "words": ["Hi."], "at": 1.0,
    })
    assert r.json() == {"ok": True}

    with app_mod._now_lock:
        assert "segment" not in app_mod._now_playing
        assert app_mod._now_playing["session"] == "s1"


def test_stop_clears_the_store():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    client.post("/api/now-playing", json={
        "event": "segment", "session": "s1", "index": 0, "duration": 1.0,
        "words": ["Hi."], "at": 1.0,
    })
    with app_mod._now_lock:
        assert "start" in app_mod._now_playing
        assert "segment" in app_mod._now_playing

    client.post("/api/now-playing", json={"event": "stop", "session": "s1"})

    with app_mod._now_lock:
        assert app_mod._now_playing == {}


def test_fresh_subscriber_is_replayed_start_and_segment():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi.", "Bye."], "display": [],
    })
    client.post("/api/now-playing", json={
        "event": "segment", "session": "s1", "index": 0, "duration": 1.0,
        "words": ["Hi."], "at": 1.0,
    })

    async def _drive():
        gen = app_mod._now_playing_stream()
        first = await gen.__anext__()
        second = await gen.__anext__()
        await gen.aclose()
        return first, second

    first, second = asyncio.run(_drive())

    assert first.startswith("event: now-playing\ndata: ")
    first_payload = json.loads(first.split("data: ", 1)[1])
    assert first_payload["event"] == "start"
    assert first_payload["session"] == "s1"

    second_payload = json.loads(second.split("data: ", 1)[1])
    assert second_payload["event"] == "segment"
    assert second_payload["index"] == 0


def test_match_from_wrong_session_is_dropped():
    r = client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    assert r.json() == {"ok": True}

    r = client.post("/api/now-playing", json={
        "event": "match", "session": "s2", "matched": 1, "segments_total": 1,
    })
    assert r.json() == {"ok": True}

    with app_mod._now_lock:
        assert "match" not in app_mod._now_playing
        assert app_mod._now_playing["session"] == "s1"


def test_match_from_right_session_is_stored_and_shows_in_state():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    r = client.post("/api/now-playing", json={
        "event": "match", "session": "s1", "matched": 3, "segments_total": 3,
    })
    assert r.json() == {"ok": True}

    state = client.get("/api/now-playing/state").json()
    assert state["session"] == "s1"
    assert state["matched"] == 3
    assert state["segments_total"] == 3
    assert state["match_at"] is not None


def test_state_reports_listener_count():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })

    async def _subscribe():
        gen = app_mod._now_playing_stream()
        first = await gen.__anext__()  # replay of "start" - returns without blocking
        with app_mod._now_lock:
            listeners = len(app_mod._now_subscribers)
        await gen.aclose()
        return listeners, first

    listeners, first = asyncio.run(_subscribe())
    assert listeners == 1
    assert first.startswith("event: now-playing\n")

    state = client.get("/api/now-playing/state").json()
    assert state["listeners"] == 0  # subscriber above already closed


def test_state_absent_safe_before_any_match():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    state = client.get("/api/now-playing/state").json()
    assert state["session"] is None
    assert state["matched"] is None
    assert state["segments_total"] is None
    assert state["match_at"] is None


def test_start_clears_a_previous_match():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    client.post("/api/now-playing", json={
        "event": "match", "session": "s1", "matched": 1, "segments_total": 1,
    })
    with app_mod._now_lock:
        assert "match" in app_mod._now_playing

    client.post("/api/now-playing", json={
        "event": "start", "session": "s2", "segments": ["Bye."], "display": [],
    })
    with app_mod._now_lock:
        assert "match" not in app_mod._now_playing
        assert app_mod._now_playing["session"] == "s2"


def test_stop_clears_a_match_too():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    client.post("/api/now-playing", json={
        "event": "match", "session": "s1", "matched": 1, "segments_total": 1,
    })
    client.post("/api/now-playing", json={"event": "stop", "session": "s1"})

    with app_mod._now_lock:
        assert app_mod._now_playing == {}

    state = client.get("/api/now-playing/state").json()
    assert state["matched"] is None
    assert state["match_at"] is None


def test_overlay_skip_when_page_highlights_defaults_false():
    assert app_mod.Settings().overlay_skip_when_page_highlights is False


def test_pause_from_wrong_session_is_dropped():
    r = client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    assert r.json() == {"ok": True}

    r = client.post("/api/now-playing", json={"event": "pause", "session": "s2"})
    assert r.json() == {"ok": True}

    with app_mod._now_lock:
        assert "pause" not in app_mod._now_playing
        assert app_mod._now_playing["session"] == "s1"


def test_pause_then_resume_leaves_state_unpaused():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    r = client.post("/api/now-playing", json={"event": "pause", "session": "s1"})
    assert r.json() == {"ok": True}

    state = client.get("/api/now-playing/state").json()
    assert state["paused"] is True

    r = client.post("/api/now-playing", json={"event": "resume", "session": "s1"})
    assert r.json() == {"ok": True}

    state = client.get("/api/now-playing/state").json()
    assert state["paused"] is False


def test_start_clears_a_stored_pause():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    client.post("/api/now-playing", json={"event": "pause", "session": "s1"})
    with app_mod._now_lock:
        assert "pause" in app_mod._now_playing

    client.post("/api/now-playing", json={
        "event": "start", "session": "s2", "segments": ["Bye."], "display": [],
    })
    with app_mod._now_lock:
        assert "pause" not in app_mod._now_playing
        assert app_mod._now_playing["session"] == "s2"

    state = client.get("/api/now-playing/state").json()
    assert state["paused"] is False


def test_stop_clears_a_stored_pause():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi."], "display": [],
    })
    client.post("/api/now-playing", json={"event": "pause", "session": "s1"})
    client.post("/api/now-playing", json={"event": "stop", "session": "s1"})

    with app_mod._now_lock:
        assert app_mod._now_playing == {}

    state = client.get("/api/now-playing/state").json()
    assert state["paused"] is False


def test_fresh_subscriber_is_replayed_start_segment_and_pause():
    client.post("/api/now-playing", json={
        "event": "start", "session": "s1", "segments": ["Hi.", "Bye."], "display": [],
    })
    client.post("/api/now-playing", json={
        "event": "segment", "session": "s1", "index": 0, "duration": 1.0,
        "words": ["Hi."], "at": 1.0,
    })
    client.post("/api/now-playing", json={"event": "pause", "session": "s1"})

    async def _drive():
        gen = app_mod._now_playing_stream()
        first = await gen.__anext__()
        second = await gen.__anext__()
        third = await gen.__anext__()
        await gen.aclose()
        return first, second, third

    first, second, third = asyncio.run(_drive())

    first_payload = json.loads(first.split("data: ", 1)[1])
    assert first_payload["event"] == "start"

    second_payload = json.loads(second.split("data: ", 1)[1])
    assert second_payload["event"] == "segment"

    third_payload = json.loads(third.split("data: ", 1)[1])
    assert third_payload["event"] == "pause"
