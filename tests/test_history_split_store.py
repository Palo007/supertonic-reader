"""The history bodies live beside the index, not inside it.

Every test here redirects BOTH `HISTORY_PATH` and `HISTORY_DIR` into tmp_path,
so nothing touches the real list. `conftest.preserve_tree` is the whole-run
net behind that, not a substitute for it.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    monkeypatch.setattr(app_module, "HISTORY_DIR", tmp_path / "history")
    return tmp_path


@pytest.fixture
def client(store):
    return TestClient(app_module.app)


LONG = "Long sentence. " * 400        # comfortably over the 500-char preview


def _index_rows(store):
    path = store / "history.jsonl"
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


# -- the index stays small ---------------------------------------------

def test_index_line_holds_a_preview_not_the_text(store):
    rec = app_module.append_history(origin="web", action="speak",
                                    algorithm="lsa", text=LONG)
    row, = _index_rows(store)
    assert len(row["text"]) == app_module._HISTORY_PREVIEW
    assert row["text_len"] == len(LONG)
    # ...while the caller still gets the whole thing back
    assert rec["text"] == LONG


def test_the_body_file_holds_the_whole_text(store):
    rec = app_module.append_history(origin="web", action="speak",
                                    algorithm="lsa", text=LONG)
    body = store / "history" / (rec["id"] + ".txt")
    assert body.read_text(encoding="utf-8") == LONG


def test_a_mirrored_result_writes_no_second_file(store):
    """speak entries mirror text into result_text; a copy would be waste."""
    rec = app_module.append_history(origin="web", action="speak",
                                    algorithm="lsa", text=LONG)
    assert not (store / "history" / (rec["id"] + ".result.txt")).exists()
    text, result = app_module._read_history_body(_index_rows(store)[0])
    assert text == result == LONG


def test_a_real_result_gets_its_own_file(store):
    rec = app_module.append_history(origin="web", action="summarize",
                                    algorithm="nim", text=LONG,
                                    result_text="A short summary.")
    assert (store / "history" / (rec["id"] + ".result.txt")).exists()
    text, result = app_module._read_history_body(_index_rows(store)[0])
    assert text == LONG
    assert result == "A short summary."


# -- the API contract --------------------------------------------------

def test_list_is_cut_but_says_how_long(client):
    client.post("/api/history", json={"origin": "web", "action": "speak",
                                      "algorithm": "lsa", "text": LONG})
    item, = client.get("/api/history").json()["items"]
    assert len(item["text"]) == app_module._HISTORY_TRUNCATE
    assert item["text_len"] == len(LONG)


def test_get_by_id_returns_the_whole_text(client):
    created = client.post("/api/history", json={
        "origin": "web", "action": "summarize", "algorithm": "nim",
        "text": LONG, "result_text": "A short summary."}).json()
    got = client.get("/api/history/" + created["id"]).json()
    assert got["text"] == LONG
    assert got["result_text"] == "A short summary."
    assert got["text_len"] == len(LONG)


def test_post_still_answers_with_the_full_text(client):
    created = client.post("/api/history", json={
        "origin": "web", "action": "speak",
        "algorithm": "lsa", "text": LONG}).json()
    assert created["text"] == LONG


# -- search reaches past the preview -----------------------------------

def test_search_finds_a_word_only_the_body_has(client):
    needle = "zzmarker"
    client.post("/api/history", json={
        "origin": "web", "action": "speak", "algorithm": "lsa",
        "text": LONG + needle})
    item, = client.get("/api/history").json()["items"]
    assert needle not in item["text"], "the needle must be past the preview"
    assert len(client.get("/api/history?q=" + needle).json()["items"]) == 1


def test_search_is_case_insensitive_and_can_miss(client):
    client.post("/api/history", json={"origin": "web", "action": "speak",
                                      "algorithm": "lsa", "text": "Hello World"})
    assert len(client.get("/api/history?q=WORLD").json()["items"]) == 1
    assert len(client.get("/api/history?q=absent").json()["items"]) == 0


def test_no_query_returns_everything(client):
    for i in range(3):
        client.post("/api/history", json={"origin": "web", "action": "speak",
                                          "algorithm": "lsa",
                                          "text": "row " + str(i)})
    assert len(client.get("/api/history").json()["items"]) == 3


# -- deleting takes the bodies with it ---------------------------------

def test_delete_removes_both_body_files(client, store):
    created = client.post("/api/history", json={
        "origin": "web", "action": "summarize", "algorithm": "nim",
        "text": LONG, "result_text": "A short summary."}).json()
    assert client.delete("/api/history/" + created["id"]).status_code == 200
    assert list((store / "history").iterdir()) == []


def test_prune_removes_the_bodies_too(client, store):
    client.post("/api/history", json={"origin": "web", "action": "speak",
                                      "algorithm": "lsa", "text": LONG})
    assert client.post("/api/history/prune", json={"days": 0}).json()["deleted"] == 1
    assert list((store / "history").iterdir()) == []


# -- a crash mid-append leaves an orphan, never a broken card ----------

def test_sweep_drops_a_body_no_index_line_claims(store):
    rec = app_module.append_history(origin="web", action="speak",
                                    algorithm="lsa", text=LONG)
    orphan = store / "history" / "deadbeefcafe.txt"
    orphan.write_text("nobody points at me", encoding="utf-8")
    assert app_module.sweep_history_orphans() == 1
    assert not orphan.exists()
    assert (store / "history" / (rec["id"] + ".txt")).exists()


def test_sweep_is_safe_with_no_directory(store):
    assert app_module.sweep_history_orphans() == 0


# -- pre-split rows still read back whole ------------------------------

def test_a_legacy_row_with_no_sidecar_reads_from_the_index(store):
    """No migration needed for an old file: the inline text is the fallback."""
    legacy = {"id": "oldrow000001", "ts": "2026-01-01T00:00:00+00:00",
              "origin": "web", "action": "summarize", "algorithm": "lsa",
              "text": LONG, "result_text": "old summary",
              "prompt": None, "prompt_slot": "-", "model": None}
    (store / "history.jsonl").write_text(
        json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
    text, result = app_module._read_history_body(legacy)
    assert text == LONG
    assert result == "old summary"
    full = app_module._history_full(legacy)
    assert full["text_len"] == len(LONG)


def test_a_legacy_row_is_cut_for_the_list(client, store):
    legacy = {"id": "oldrow000002", "ts": "2026-01-01T00:00:00+00:00",
              "origin": "web", "action": "speak", "algorithm": "lsa",
              "text": LONG, "result_text": None,
              "prompt": None, "prompt_slot": "-", "model": None}
    (store / "history.jsonl").write_text(
        json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
    item, = client.get("/api/history").json()["items"]
    assert len(item["text"]) == app_module._HISTORY_TRUNCATE
    assert item["text_len"] == len(LONG)   # derived, not stored


# -- the id can never escape the directory ----------------------------

def test_a_hand_edited_id_cannot_walk_out_of_the_folder(store):
    text_path, result_path = app_module._history_body_paths("../../evil")
    assert text_path.parent == app_module.HISTORY_DIR
    assert result_path.parent == app_module.HISTORY_DIR
