# -*- coding: utf-8 -*-
"""Hotkey end-to-end (server-up) evidence: key-origin entries via real HTTP (T8).

Proves the hotkey -> server path over a REAL socket: speak_clipboard's
handle_speak / handle_summarize post through api_history_post -> _call ->
urllib over TCP loopback to a live uvicorn server (uvicorn 0.52.4, already
in .venv — no new deps, no TestClient, no subprocess flakiness), and
GET /api/history?origin=key shows the entry.

Isolation: app.HISTORY_PATH is monkeypatched to a tmp file BEFORE the
server thread starts (same process, so the server writes there). The
developer's history.jsonl is never touched and no residue is committed.

Slot/model truth (per T3 server contract, app._history_slot_and_model):
- lsa summarize -> non-AI lane -> prompt_slot "—", model None.
- nim summarize -> AI lane, empty prompt -> prompt_slot "Built-in", model
  stamped from settings default. No API key is needed: the hotkey's api_fn
  seam is stubbed, so the server-side NIM path never runs — only the
  history POST reaches the server, and that lane needs no key.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request

import pytest

import app as app_module
import speak_clipboard as sc


# ── live socket server (real HTTP over TCP loopback) ─────────────────────

def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    """Serve app.app on 127.0.0.1:<ephemeral> with history in a tmp file."""
    import uvicorn

    monkeypatch.setattr(app_module, "HISTORY_PATH",
                        tmp_path / "history.jsonl")
    # Keep auto-expiry quiet: a fresh tmp file has nothing to prune.
    monkeypatch.setattr(app_module, "_history_last_prune", time.time(),
                        raising=False)
    port = _free_port()
    config = uvicorn.Config(app_module.app, host="127.0.0.1", port=port,
                            log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    while True:
        try:
            status, _ = _get(base, "/api/history")
            assert status == 200
            break
        except Exception:
            if time.monotonic() > deadline:
                server.should_exit = True
                thread.join(timeout=10)
                raise TimeoutError("live server did not become ready in 30s")
            time.sleep(0.1)
    yield base
    server.should_exit = True
    thread.join(timeout=10)
    assert not thread.is_alive(), "live server thread did not stop"


# ── stub reader (tests/test_hotkey_summarize.py idiom) ────────────────────

class StubReader:
    def __init__(self, base: str, **live_extra):
        self.live = {"lang": "en", "summarize_algorithm": "lsa",
                     "summarize_ratio": 0.2, "summarize_sentences": 3}
        self.live.update(live_extra)
        self.cfg = {"lang": "en", "server": base,
                    "summarize_algorithm": self.live["summarize_algorithm"],
                    "summarize_ratio": 0.2, "summarize_sentences": 3}
        self.started: list[str] = []

    def start(self, text: str, html: str = "") -> None:
        self.started.append(text)


@pytest.fixture(autouse=True)
def hermetic_clipboard(monkeypatch):
    """Keep every test off the real Windows clipboard.

    handle_summarize consults the clipboard before capturing a selection
    (and may restore it), so a loaded real clipboard would decide the run's
    outcome. Tests here inject text via text_fn. Same pattern as
    tests/test_hotkey_summarize.py::hermetic_clipboard.
    """
    monkeypatch.setattr(sc, "clipboard_text", lambda: "")


# ── (a) live-server speak path ─────────────────────────────────────────────

def test_hotkey_speak_posts_origin_key_over_real_http(live_server):
    text = "Hotkey integration speak text."
    reader = StubReader(live_server)
    sc.handle_speak(reader, text_fn=lambda: text)

    assert reader.started == [text]  # speech path ran first
    status, body = _get(live_server, "/api/history?origin=key")
    assert status == 200
    assert len(body["items"]) == 1  # exactly the one our hotkey posted
    entry = body["items"][0]
    assert entry["origin"] == "key"
    assert entry["action"] == "speak"
    assert entry["text"] == text

    # Full-text GET by id round-trips the same entry.
    _, full = _get(live_server, f"/api/history/{entry['id']}")
    assert full["text"] == text
    assert full["origin"] == "key"


# ── (b) summarize path: lsa lane ───────────────────────────────────────────

def test_hotkey_summarize_lsa_single_entry_dash_slot_model_null(live_server):
    original = ("First sentence here. Second sentence here. "
                "Third sentence here. Fourth sentence here.")
    reader = StubReader(live_server)
    sc.handle_summarize(
        reader,
        text_fn=lambda: original,
        summarize_fn=lambda t, **kw: "LSA INTEGRATION SUMMARY",
    )

    assert reader.started == ["LSA INTEGRATION SUMMARY"]
    status, body = _get(live_server, "/api/history?origin=key&action=summarize")
    assert status == 200
    assert len(body["items"]) == 1  # exactly ONE entry, no inner speak post
    entry = body["items"][0]
    assert entry["origin"] == "key"
    assert entry["action"] == "summarize"
    assert entry["algorithm"] == "lsa"
    assert entry["text"] == original
    # lsa is a non-AI lane: em-dash slot, model null (T3 contract).
    assert entry["prompt_slot"] == "—"
    assert entry["model"] is None
    _, full = _get(live_server, f"/api/history/{entry['id']}")
    assert full["result_text"] == "LSA INTEGRATION SUMMARY"


# ── (b) summarize path: nim lane, Built-in slot, no key needed ─────────────

def test_hotkey_summarize_nim_builtin_slot_model_stamped(live_server):
    original = ("Alpha sentence one. Alpha sentence two. "
                "Alpha sentence three. Alpha sentence four.")
    reader = StubReader(live_server, summarize_algorithm="nim")
    reader.cfg["summarize_algorithm"] = "nim"

    def fake_api(server, text, lang):
        assert server == live_server
        return "NIM INTEGRATION SUMMARY"

    sc.handle_summarize(
        reader,
        text_fn=lambda: original,
        summarize_fn=lambda t, **kw: (_ for _ in ()).throw(
            AssertionError("local lane must not run for nim")),
        api_fn=fake_api,
    )

    assert reader.started == ["NIM INTEGRATION SUMMARY"]
    status, body = _get(live_server, "/api/history?origin=key&action=summarize")
    assert status == 200
    assert len(body["items"]) == 1
    entry = body["items"][0]
    # Empty prompt template -> Built-in; model stamped from settings default.
    assert entry["prompt_slot"] == "Built-in"
    assert entry["model"]  # default nim model, no key involved on this path


# ── (c) server down: speech unaffected ─────────────────────────────────────

def test_hotkey_speak_server_down_still_speaks():
    reader = StubReader("http://127.0.0.1:9")  # discard port: refused fast
    sc.handle_speak(reader, text_fn=lambda: "down-server speak text")
    assert reader.started == ["down-server speak text"]  # no raise, spoke on


def test_hotkey_summarize_server_down_still_speaks():
    reader = StubReader("http://127.0.0.1:9")
    sc.handle_summarize(
        reader,
        text_fn=lambda: "Down one. Down two. Down three. Down four.",
        summarize_fn=lambda t, **kw: "DOWN-SERVER SUMMARY",
    )
    assert reader.started == ["DOWN-SERVER SUMMARY"]  # no raise, spoke on
