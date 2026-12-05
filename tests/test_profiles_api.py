# -*- coding: utf-8 -*-
"""Settings profiles: named snapshots, saved and reapplied.

`profiles.json` is untracked user state (see CLAUDE.md), so every test here
points `app.PROFILES_PATH` at a tmp file - the real `profiles.json` is never
touched. There is deliberately no `.bak` for it (same reasoning as
`mixes.json`), so nothing here tests one.

What matters most:

- `settings` is validated through the same `Settings` model `/api/settings`
  uses, so a profile can never hold a value that endpoint would refuse;
- applying a profile goes through `set_settings()` itself - proven here by
  the hotkeys merge, which only exists inside that function;
- a 21st profile is refused, and deleting one never touches the live
  `clipboard.json`.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app as app_module


@pytest.fixture
def isolated_profiles(tmp_path, monkeypatch):
    p = tmp_path / "profiles.json"
    monkeypatch.setattr(app_module, "PROFILES_PATH", p)
    return p


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client(isolated_profiles, isolated_settings):
    return TestClient(app_module.app)


# ------------------------------------------------------------------ list ---

def test_list_profiles_is_empty_when_no_file(client):
    assert client.get("/api/profiles").json() == {"items": []}


# ------------------------------------------------------------------ save ---

def test_save_profile_then_list_shows_it(client):
    r = client.post("/api/profiles", json={"name": "Fast SK", "settings": {"speed": 1.8}})
    assert r.status_code == 200
    items = client.get("/api/profiles").json()["items"]
    assert len(items) == 1
    assert items[0]["name"] == "Fast SK"
    assert items[0]["settings"] == {"speed": 1.8}
    assert isinstance(items[0]["created"], int)


def test_save_profile_rejects_empty_name(client):
    r = client.post("/api/profiles", json={"name": "   ", "settings": {}})
    assert r.status_code == 400


def test_save_profile_rejects_a_value_settings_would_refuse(client):
    # speed's real bound is 0.7-3.0 (see class Settings); 9.0 is outside it
    r = client.post("/api/profiles", json={"name": "bad", "settings": {"speed": 9.0}})
    assert r.status_code == 400
    assert client.get("/api/profiles").json()["items"] == []


def test_save_profile_overwrites_by_name(client):
    client.post("/api/profiles", json={"name": "p1", "settings": {"speed": 1.0}})
    client.post("/api/profiles", json={"name": "p1", "settings": {"speed": 2.0}})
    items = client.get("/api/profiles").json()["items"]
    assert len(items) == 1
    assert items[0]["settings"]["speed"] == 2.0


def test_a_21st_profile_is_refused(client):
    for i in range(20):
        r = client.post("/api/profiles", json={"name": f"p{i}", "settings": {"speed": 1.0}})
        assert r.status_code == 200
    r = client.post("/api/profiles", json={"name": "p20", "settings": {"speed": 1.0}})
    assert r.status_code == 400
    assert len(client.get("/api/profiles").json()["items"]) == 20


def test_overwriting_an_existing_profile_is_not_blocked_by_the_cap(client):
    for i in range(20):
        client.post("/api/profiles", json={"name": f"p{i}", "settings": {"speed": 1.0}})
    r = client.post("/api/profiles", json={"name": "p0", "settings": {"speed": 2.5}})
    assert r.status_code == 200
    items = client.get("/api/profiles").json()["items"]
    assert len(items) == 20
    assert next(p for p in items if p["name"] == "p0")["settings"]["speed"] == 2.5


# ---------------------------------------------------------------- delete ---

def test_delete_profile_removes_one_leaves_others(client):
    client.post("/api/profiles", json={"name": "a", "settings": {"speed": 1.0}})
    client.post("/api/profiles", json={"name": "b", "settings": {"speed": 1.2}})
    r = client.delete("/api/profiles/a")
    assert r.status_code == 200
    names = {p["name"] for p in client.get("/api/profiles").json()["items"]}
    assert names == {"b"}


def test_delete_missing_profile_404(client):
    assert client.delete("/api/profiles/nope").status_code == 404


def test_delete_profile_leaves_live_settings_untouched(client, isolated_settings):
    before = client.get("/api/settings").json()
    client.post("/api/profiles", json={"name": "a", "settings": {"speed": 1.0}})
    client.delete("/api/profiles/a")
    assert client.get("/api/settings").json() == before


# ----------------------------------------------------------------- apply ---

def test_apply_missing_profile_404(client):
    assert client.post("/api/profiles/nope/apply").status_code == 404


def test_apply_profile_writes_through_settings(client):
    client.post("/api/profiles", json={"name": "fast", "settings": {"speed": 2.4}})
    r = client.post("/api/profiles/fast/apply")
    assert r.status_code == 200
    assert r.json()["speed"] == 2.4
    assert client.get("/api/settings").json()["speed"] == 2.4


def test_apply_profile_merges_hotkeys_like_settings_does(client):
    """Proves reuse: the merge-not-replace rule lives only in set_settings()."""
    client.post("/api/settings", json={"hotkeys": {
        "speak": "ctrl+shift+s", "pause": "ctrl+shift+p",
        "stop": "ctrl+shift+x", "summarize": "ctrl+shift+a",
    }})
    client.post("/api/profiles", json={
        "name": "one-key", "settings": {"hotkeys": {"speak": "ctrl+alt+q"}}})
    r = client.post("/api/profiles/one-key/apply")
    assert r.status_code == 200
    hk = r.json()["hotkeys"]
    assert hk["speak"] == "ctrl+alt+q"
    assert hk["pause"] == "ctrl+shift+p"
    assert hk["stop"] == "ctrl+shift+x"
    assert hk["summarize"] == "ctrl+shift+a"


def test_apply_profile_only_touches_the_fields_it_saved(client):
    client.post("/api/settings", json={"gap": 0.9})
    client.post("/api/profiles", json={"name": "speed-only", "settings": {"speed": 1.6}})
    r = client.post("/api/profiles/speed-only/apply")
    assert r.status_code == 200
    assert r.json()["speed"] == 1.6
    assert r.json()["gap"] == 0.9
