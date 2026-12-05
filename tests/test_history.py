# -*- coding: utf-8 -*-
"""Failing-first (TDD red) suite for the history view (T1).

Covers: JSONL store roundtrip, corrupt-line skip, POST/GET/GET{id}/DELETE/prune
endpoints incl. 422 cases, prompt-slot matrix, model-stamp rule, list-view
500-char truncation vs full GET{id}, auto-expiry best-effort + throttle,
tz-aware prune boundary, prune-older-than incl. 0-day, hotkey-post seam,
XSS inertness, and HTML wiring strings.

RED EXPECTED: `app.append_history/read_history/delete_history/prune_history`
and the `/api/history*` endpoints do not exist yet, so collection fails on
import (missing symbols). Do NOT implement them to make this green — T2/T3 own
that. String-assert precedent: tests/test_nim_ui_wiring.py:1-51.
Endpoint precedent: tests/test_summarize.py + tests/test_summarize_logging.py.
Seam precedent: tests/test_hotkey_summarize.py.
Log-text contract precedent: app.py:1749-1775 (never log secrets/text).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# ── FUTURE symbols: must NOT exist yet (red proven on this import) ──
from app import (  # noqa: F401
    append_history,
    app,
    delete_history,
    prune_history,
    read_history,
)

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@pytest.fixture
def client():
    return TestClient(app)


def _post(client, **kw):
    body = {
        "origin": "web",
        "action": "speak",
        "algorithm": "lsa",
        "text": "Hello world.",
    }
    body.update(kw)
    return client.post("/api/history", json=body)


# ── (a) store roundtrip ──────────────────────────────────────────────

def test_store_roundtrip_tmp_path(tmp_path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    rec = append_history(origin="web", action="speak", algorithm="lsa",
                         text="Hello world.", prompt_slot=None, model=None)
    assert rec["id"]
    assert rec["ts"]
    rows = read_history()
    assert len(rows) == 1
    assert rows[0]["id"] == rec["id"]
    assert rows[0]["text"] == "Hello world."


def test_store_newest_first_ordering(tmp_path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    first = append_history(origin="web", action="speak", algorithm="lsa", text="one")
    second = append_history(origin="web", action="speak", algorithm="lsa", text="two")
    rows = read_history()
    assert [r["id"] for r in rows] == [second["id"], first["id"]]


# ── (b) corrupt-line skip ────────────────────────────────────────────

def test_store_corrupt_line_skipped(tmp_path, monkeypatch):
    import app as app_module

    p = tmp_path / "history.jsonl"
    monkeypatch.setattr(app_module, "HISTORY_PATH", p)
    append_history(origin="web", action="speak", algorithm="lsa", text="good")
    with open(p, "a", encoding="utf-8") as f:
        f.write("{not valid json!!!\n")
    rows = read_history()
    assert len(rows) == 1
    assert rows[0]["text"] == "good"


# ── (c) endpoint CRUD ────────────────────────────────────────────────

def test_post_201_shape(client):
    r = _post(client, text="Hello world.")
    assert r.status_code == 201
    body = r.json()
    assert body["id"]
    assert body["ts"]
    assert body["origin"] == "web"


def test_get_list_newest_first(client):
    _post(client, text="first entry here")
    _post(client, text="second entry here")
    r = client.get("/api/history")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) >= 2
    assert items[0]["ts"] >= items[1]["ts"]


def test_get_id_returns_full_text_vs_list_truncation(client):
    long_text = "x" * 2000
    created = _post(client, text=long_text).json()
    listed = client.get("/api/history").json()["items"][0]
    assert len(listed["text"]) <= 500
    full = client.get(f"/api/history/{created['id']}").json()
    assert full["text"] == long_text


def test_delete_removes_entry(client):
    created = _post(client, text="to be deleted").json()
    r = client.delete(f"/api/history/{created['id']}")
    assert r.status_code in (200, 204)
    assert client.get(f"/api/history/{created['id']}").status_code == 404


def test_delete_404_unknown_id(client):
    assert client.delete("/api/history/deadbeefcafe").status_code == 404


def test_get_id_404_unknown(client):
    assert client.get("/api/history/deadbeefcafe").status_code == 404


# ── (d) 422 validation ───────────────────────────────────────────────

def test_422_bad_origin(client):
    assert _post(client, origin="mars").status_code == 422


def test_422_bad_action(client):
    assert _post(client, action="dance").status_code == 422


def test_422_missing_algorithm(client):
    r = client.post("/api/history", json={"origin": "web", "action": "speak"})
    assert r.status_code == 422


def test_422_negative_prune_days(client):
    assert client.post("/api/history/prune", json={"days": -1}).status_code == 422


def test_422_over_limit_payload(client):
    assert _post(client, text="y" * 100001).status_code in (413, 422)


# ── (e) prompt-slot matrix ───────────────────────────────────────────

@pytest.mark.parametrize(
    "prompt,templates,expected",
    [
        ("", ["a", "b", "c"], "Built-in"),
        ("a", ["a", "b", "c"], "Slot 1"),
        ("b", ["a", "b", "c"], "Slot 2"),
        ("c", ["a", "b", "c"], "Slot 3"),
        ("custom-xyz", ["a", "b", "c"], "Custom"),
    ],
)
def test_prompt_slot_matrix(client, prompt, templates, expected):
    r = _post(client, action="summarize", algorithm="nim",
              text="Some text here.", prompt=prompt, templates=templates)
    assert r.status_code == 201
    assert r.json()["prompt_slot"] == expected


def test_prompt_slot_dash_for_non_ai(client):
    r = _post(client, action="speak", algorithm="lsa", text="Hi.")
    assert r.json()["prompt_slot"] == "—"


# ── (f) model-stamp rule ─────────────────────────────────────────────

def test_model_stamped_only_for_nim_google_summarize(client):
    r = _post(client, action="summarize", algorithm="nim",
              text="Some text.", model="m1")
    assert r.json()["model"] == "m1"
    r2 = _post(client, action="summarize", algorithm="google",
               text="Some text.", model="g1")
    assert r2.json()["model"] == "g1"


def test_model_null_for_non_ai_or_non_summarize(client):
    r = _post(client, action="speak", algorithm="lsa", text="Hi.", model="m1")
    assert r.json()["model"] is None
    r2 = _post(client, action="speak", algorithm="nim", text="Hi.", model="m1")
    assert r2.json()["model"] is None


# ── (g) auto-expiry best-effort + throttle ───────────────────────────

def test_auto_expiry_best_effort_forced_prune_failure_still_201(
    client, monkeypatch,
):
    import app as app_module

    def boom(*a, **k):
        raise RuntimeError("prune exploded")

    monkeypatch.setattr(app_module, "prune_history", boom)
    monkeypatch.setattr(app_module, "_history_last_prune", 0.0, raising=False)
    r = _post(client, text="expiry best effort")
    assert r.status_code == 201


def test_auto_expiry_throttled_once_per_10min(client, monkeypatch):
    import app as app_module
    import time

    calls: list = []
    real = app_module.prune_history

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(app_module, "prune_history", counting)
    monkeypatch.setattr(app_module, "_history_last_prune", time.time(),
                        raising=False)
    _post(client, text="throttle check one")
    _post(client, text="throttle check two")
    assert len(calls) == 0


# ── (h) tz-aware prune boundary + prune-older-than ───────────────────

def test_prune_tz_aware_boundary(tmp_path, monkeypatch):
    import app as app_module
    import datetime

    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    old = append_history(origin="web", action="speak", algorithm="lsa",
                         text="old entry")
    # backdate the stored ts by 40 days (tz-aware UTC iso, like app.py:1761)
    import json

    lines = (tmp_path / "history.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["ts"] = (datetime.datetime.now(datetime.timezone.utc)
                 - datetime.timedelta(days=40)).isoformat()
    (tmp_path / "history.jsonl").write_text(json.dumps(rec) + "\n",
                                            encoding="utf-8")
    removed = prune_history(days=30)
    assert removed >= 1
    assert all(r["id"] != old["id"] for r in read_history())


def test_prune_older_than_zero_day_wipes_all(client):
    _post(client, text="wipe me one")
    r = client.post("/api/history/prune", json={"days": 0})
    assert r.status_code == 200
    assert client.get("/api/history").json()["items"] == []


# ── (i) hotkey-post seam ─────────────────────────────────────────────

def test_hotkey_post_seam_ordering_timeout_swallow(monkeypatch):
    import inspect

    import speak_clipboard as sc

    assert hasattr(sc, "api_history_post")
    src = inspect.getsource(sc.api_history_post)
    assert "timeout" in src
    assert "2" in src  # timeout<=2
    # caller posts AFTER reader.start and swallows exceptions
    hsrc = inspect.getsource(sc.handle_summarize)
    assert "reader.start" in hsrc
    assert "api_history_post" in hsrc
    assert hsrc.index("reader.start") < hsrc.index("api_history_post")
    assert "except" in hsrc


def test_hotkey_summarize_posts_exactly_one_entry_no_inner_speak(monkeypatch):
    import inspect

    import speak_clipboard as sc

    hsrc = inspect.getsource(sc.handle_summarize)
    assert hsrc.count("api_history_post") == 1
    assert "handle_speak" not in hsrc


# ── (j) XSS inert ────────────────────────────────────────────────────

def test_xss_payload_inert_in_render_path(client):
    payload = "<script>alert(1)</script><img src=x onerror=alert(2)>hi"
    created = _post(client, text=payload).json()
    listed = client.get("/api/history").json()["items"][0]
    blob = listed.get("text", "")
    # raw API keeps text; inertness enforced at render (escape helper path)
    assert payload in created.get("text", "") or "&lt;script&gt;" in blob
    assert "escapeHTML" in HTML or "escapeHtml" in HTML or "textContent" in HTML


# ── (k) HTML wiring strings ──────────────────────────────────────────

def test_history_fifth_tab_wiring_present():
    assert "tabHistory" in HTML
    assert "paneHistory" in HTML


def test_history_row_and_flag_wiring_present():
    assert ".hist-key" in HTML or "hist-key" in HTML
    assert ".hist-web" in HTML or "hist-web" in HTML
    assert "skipHistory" in HTML
