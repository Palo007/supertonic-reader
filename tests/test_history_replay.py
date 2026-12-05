# -*- coding: utf-8 -*-
"""A replay is a pointer, not a second copy of the text.

Listening to a stored entry again is a real listening event: it must count
towards the reading-speed figures. It must NOT copy the text, or the list
would fill with the same paragraph over and over and the store would hold the
bytes twice.

So the replay row carries `replay_of` and owns no sidecar. The preview and
the true length are copied off the row it points at, which is already in the
index and costs no disk read, and `_read_history_body()` follows the pointer
when something asks for the whole text.

Isolation: every test redirects BOTH `HISTORY_PATH` and `HISTORY_DIR` into
tmp_path, as tests/test_history_split_store.py requires.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    monkeypatch.setattr(app_module, "HISTORY_DIR", tmp_path / "history")
    return tmp_path


@pytest.fixture
def client(store):
    return TestClient(app_module.app)


LONG = "Sentence one is here. " * 60          # well over the 500-char preview


def _make_original(client, text=LONG, summary=None):
    body = {"origin": "web", "action": "speak", "algorithm": "lsa", "text": text}
    if summary is not None:
        body.update(action="summarize", result_text=summary)
    res = client.post("/api/history", json=body)
    assert res.status_code == 201
    return res.json()


def _replay(client, original_id, field="text"):
    res = client.post("/api/history", json={
        "origin": "web", "action": "replay", "algorithm": "", "text": "",
        "replay_of": original_id, "replay_field": field})
    assert res.status_code == 201, res.text
    return res.json()


# --------------------------------------------------------------- the store


def test_a_replay_writes_no_body_of_its_own(client, store):
    """The whole point: the bytes are stored once."""
    orig = _make_original(client)
    rep = _replay(client, orig["id"])
    assert (store / "history" / (orig["id"] + ".txt")).exists()
    assert not (store / "history" / (rep["id"] + ".txt")).exists()


def test_a_replay_reads_back_the_full_original_text(client):
    """Following the pointer must give the WHOLE text, not the preview."""
    orig = _make_original(client)
    rep = _replay(client, orig["id"])
    assert rep["text"] == LONG
    got = client.get("/api/history/" + rep["id"])
    assert got.status_code == 200
    assert got.json()["text"] == LONG


def test_a_replay_of_the_result_reads_the_result(client):
    orig = _make_original(client, text=LONG, summary="The short version.")
    rep = _replay(client, orig["id"], field="result")
    assert rep["text"] == "The short version."
    assert rep["result_text"] == "The short version."


def test_the_index_line_keeps_only_a_preview_and_the_true_length(client, store):
    orig = _make_original(client)
    _replay(client, orig["id"])
    lines = (store / "history.jsonl").read_text(encoding="utf-8").splitlines()
    rep = json.loads([l for l in lines if l.strip()][-1])
    assert rep["replay_of"] == orig["id"]
    assert len(rep["text"]) <= app_module._HISTORY_PREVIEW
    assert rep["text_len"] == len(LONG)          # the length of the real text
    assert rep["result_len"] == len(LONG)


def test_the_replay_row_remembers_when_the_original_was_written(client):
    """The card says "the text belongs to the entry from ...", so the stamp
    has to survive on the row - the original may be filtered out of view."""
    orig = _make_original(client)
    rep = _replay(client, orig["id"])
    assert rep["replay_ts"] == orig["ts"]


def test_a_replay_is_one_hop_deep_even_if_asked_to_chain(client):
    """A pointer at a pointer still resolves, so a mistaken chain cannot
    silently lose the text."""
    orig = _make_original(client)
    rep1 = _replay(client, orig["id"])
    rep2 = _replay(client, rep1["id"])
    assert rep2["text"] == LONG


def test_a_dangling_pointer_falls_back_to_the_preview(client):
    """Deleting the original must not make the replay explode; it degrades to
    what the row itself carries."""
    orig = _make_original(client)
    rep = _replay(client, orig["id"])
    assert client.delete("/api/history/" + orig["id"]).status_code == 200
    got = client.get("/api/history/" + rep["id"])
    assert got.status_code == 200
    assert got.json()["text"].startswith("Sentence one is here.")


def test_deleting_a_replay_leaves_the_original_alone(client):
    orig = _make_original(client)
    rep = _replay(client, orig["id"])
    assert client.delete("/api/history/" + rep["id"]).status_code == 200
    assert client.get("/api/history/" + orig["id"]).json()["text"] == LONG


def test_a_replay_survives_the_orphan_sweep(client, store):
    """The sweep removes sidecars no index line claims. A replay claims none,
    so it must not take the original's files with it."""
    orig = _make_original(client)
    _replay(client, orig["id"])
    app_module.sweep_history_orphans()
    assert (store / "history" / (orig["id"] + ".txt")).exists()


def test_search_finds_a_replay_by_the_text_it_points_at(client):
    orig = _make_original(client, text="A very particular giraffe walked by.")
    _replay(client, orig["id"])
    items = client.get("/api/history?q=giraffe").json()["items"]
    assert len(items) == 2
    assert set(i["action"] for i in items) == {"speak", "replay"}


def test_replay_is_a_real_action_and_nonsense_is_still_refused(client):
    assert client.post("/api/history", json={
        "origin": "web", "action": "listen", "algorithm": "", "text": ""
    }).status_code == 422


# ------------------------------------------------------- it counts as a read


def test_a_replay_counts_towards_the_listening_figures(client):
    """The rule asked for: listening again counts, but does not duplicate."""
    orig = _make_original(client)
    rep = _replay(client, orig["id"])
    res = client.patch("/api/history/" + rep["id"], json={"playback": {
        "speed": 2.0, "heard_seconds": 60.0, "words_heard": 300,
        "segments_played": 5, "segments_total": 5, "finished": True}})
    assert res.status_code == 200
    stats = client.get("/api/history/stats?days=90").json()
    assert stats["totals"]["reads"] == 1
    assert stats["totals"]["words"] == 300


# --------------------------------------------------------------- the page


def test_the_page_logs_a_replay_instead_of_a_second_copy():
    start = HTML.index("function postReplayHistory(it, field) {")
    block = HTML[start:start + 700]
    assert 'action: "replay"' in block
    assert "replay_of: it.replay_of || it.id" in block   # never a chain


def test_the_replay_lane_still_refuses_to_write_the_text_again():
    start = HTML.index("async function histPlay(it, field, what) {")
    block = HTML[start:start + 1200]
    assert "postReplayHistory(it, field);" in block
    assert "history: false" in block
    assert block.index("postReplayHistory") < block.index("speakText(")


def test_the_card_names_a_replay_and_says_what_it_points_at():
    assert 'replay: "Replay"' in HTML
    assert "the text belongs to the entry from" in HTML
    assert 'note.className = "hist-note"' in HTML


def test_the_now_reading_strip_uses_the_one_clock():
    """The complaint that started this: a raw ISO stamp in the Quick tab
    beside friendly stamps on every card."""
    start = HTML.index("function setPlaySource(info) {")
    block = HTML[start:start + 1200]
    assert "histWhen(info.ts)" in block
    assert "replaceChildren" in block and "innerHTML" not in block
    assert 'label: "Playing from History' not in HTML     # the old raw stamp


def test_the_prune_control_is_a_menu_of_real_choices():
    assert "Delete entries older than" in HTML
    assert '<select id="histDays">' in HTML
    assert '<input type="number" id="histDays"' not in HTML
