"""The browser extension's "read this article" reaches the hotkey lane.

The extension POSTs the article to /api/read-text; the lane long-polls
/api/read-inbox and reads it through the same handle_speak as Ctrl+Alt+S.
Pinned here: the server refuses when no lane listens, holds only the newest
item, hands it out once, drops a stale one, and the lane turns an item into
a Reader.start with the article's HTML as its display-only shape.
"""

import threading
import time

import pytest
from fastapi.testclient import TestClient

import app as app_mod
import speak_clipboard as sc


def _clear():
    with app_mod._hotkeys_lock:
        app_mod._hotkeys_beat.clear()
    with app_mod._read_inbox_cond:
        app_mod._read_inbox.clear()


@pytest.fixture
def client():
    _clear()
    yield TestClient(app_mod.app)
    _clear()


def _lane_alive(client):
    r = client.post("/api/hotkeys/alive", json={
        "pid": 1, "interval": 10.0, "hotkeys": {"speak": "Ctrl+Alt+S"}, "missing": []})
    assert r.status_code == 200


def test_no_lane_means_503_with_a_reason(client):
    r = client.post("/api/read-text", json={"text": "Hello there."})
    assert r.status_code == 503
    assert "hotkey reader" in r.json()["detail"]


def test_empty_text_is_refused(client):
    _lane_alive(client)
    assert client.post("/api/read-text", json={"text": "   "}).status_code == 400
    assert client.post("/api/read-text", json={"text": ""}).status_code == 422


def test_item_is_handed_out_once(client):
    _lane_alive(client)
    r = client.post("/api/read-text", json={"text": "  One article.  ", "html": "<p>One article.</p>",
                                            "title": "T", "url": "https://x.test/a"})
    assert r.status_code == 200 and r.json()["chars"] == len("One article.")
    got = client.get("/api/read-inbox?wait=0")
    assert got.status_code == 200
    body = got.json()
    assert body["text"] == "One article."
    assert body["html"] == "<p>One article.</p>"
    assert body["title"] == "T"
    assert got.headers["cache-control"] == "no-store"
    assert client.get("/api/read-inbox?wait=0").status_code == 204


def test_newer_item_replaces_older(client):
    _lane_alive(client)
    client.post("/api/read-text", json={"text": "First."})
    client.post("/api/read-text", json={"text": "Second."})
    assert client.get("/api/read-inbox?wait=0").json()["text"] == "Second."
    assert client.get("/api/read-inbox?wait=0").status_code == 204


def test_stale_item_is_dropped(client, monkeypatch):
    _lane_alive(client)
    client.post("/api/read-text", json={"text": "Old news."})
    with app_mod._read_inbox_cond:
        app_mod._read_inbox["at"] -= app_mod.READ_INBOX_TTL + 1
    assert client.get("/api/read-inbox?wait=0").status_code == 204


def test_long_poll_wakes_when_an_item_arrives(client):
    _lane_alive(client)
    out = {}

    def waiter():
        t0 = time.monotonic()
        out["resp"] = app_mod.read_inbox(wait=5.0)
        out["took"] = time.monotonic() - t0

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.2)
    client.post("/api/read-text", json={"text": "Wake up."})
    t.join(timeout=5)
    assert b"Wake up." in out["resp"].body
    assert out["took"] < 2.0


def test_lane_turns_an_item_into_a_read(monkeypatch):
    items = [{"text": "Article words.", "html": "<h1>Article</h1><p>words.</p>", "title": "A"}]
    started = threading.Event()
    calls = []

    class FakeReader:
        cfg = {"server": ""}         # handle_speak skips the history post
        live = {}

        def start(self, text, html=""):
            calls.append((text, html))
            started.set()

    def fake_inbox(server, wait=sc.INBOX_WAIT_SECONDS):
        if items:
            return items.pop()
        time.sleep(0.05)
        return None

    monkeypatch.setattr(sc, "api_read_inbox", fake_inbox)
    sc._beat_stop.clear()
    try:
        thread = sc.start_inbox(FakeReader(), {"server": "http://127.0.0.1:1"})
        assert started.wait(3)
    finally:
        sc._beat_stop.set()
        thread.join(timeout=3)
        sc._beat_stop.clear()
    assert calls == [("Article words.", "<h1>Article</h1><p>words.</p>")]


def test_lane_survives_a_down_server(monkeypatch):
    seen = []

    def boom(server, wait=sc.INBOX_WAIT_SECONDS):
        seen.append(1)
        raise sc.ServerError("down")

    monkeypatch.setattr(sc, "api_read_inbox", boom)
    sc._beat_stop.clear()
    thread = sc.start_inbox(object(), {"server": "http://127.0.0.1:1"})
    time.sleep(0.3)
    assert thread.is_alive()
    sc._beat_stop.set()
    thread.join(timeout=3)
    sc._beat_stop.clear()
    assert seen
