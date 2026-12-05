# -*- coding: utf-8 -*-
"""`POST /api/settings` accepts `hotkeys` as a patch, not a replacement.

Fixture style copied from tests/test_prompt_templates.py: `app.SETTINGS_PATH`
is monkeypatched to a tmp file so the real `clipboard.json` is never touched.

What these pin:

- only the four known actions are legal keys, and a bad value (empty, too
  long, not a string) 400s;
- sending no `hotkeys` at all leaves whatever is stored untouched;
- sending a partial dict merges into what is stored rather than replacing it,
  so changing one binding cannot silently reset the other three;
- `read_settings()` always returns all four keys, falling back to
  `clipboard.default.json`'s defaults for anything missing or corrupt;
- `GET /api/settings` includes `hotkeys` (it is in `SHARED_KEYS`).
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def test_get_settings_includes_hotkeys(client, isolated_settings):
    body = client.get("/api/settings").json()
    assert "hotkeys" in body
    assert body["hotkeys"] == app_module.DEFAULT_HOTKEYS


def test_read_settings_fills_in_all_four_keys_when_file_is_missing(isolated_settings):
    data = app_module.read_settings()
    assert set(data["hotkeys"].keys()) == {"speak", "pause", "stop", "summarize"}
    assert data["hotkeys"] == app_module.DEFAULT_HOTKEYS


def test_read_settings_fills_in_missing_keys_from_a_partial_file(isolated_settings):
    isolated_settings.write_text(json.dumps({"hotkeys": {"speak": "ctrl+shift+s"}}),
                                  encoding="utf-8")
    data = app_module.read_settings()
    assert data["hotkeys"]["speak"] == "ctrl+shift+s"
    assert data["hotkeys"]["pause"] == app_module.DEFAULT_HOTKEYS["pause"]
    assert data["hotkeys"]["stop"] == app_module.DEFAULT_HOTKEYS["stop"]
    assert data["hotkeys"]["summarize"] == app_module.DEFAULT_HOTKEYS["summarize"]


def test_post_settings_with_no_hotkeys_leaves_stored_value_alone(client, isolated_settings):
    client.post("/api/settings", json={"hotkeys": {"speak": "ctrl+shift+s"}})
    r = client.post("/api/settings", json={"speed": 1.5})
    assert r.status_code == 200
    assert r.json()["hotkeys"]["speak"] == "ctrl+shift+s"


def test_post_settings_hotkeys_merges_rather_than_replaces(client, isolated_settings):
    client.post("/api/settings", json={"hotkeys": {
        "speak": "ctrl+shift+s", "pause": "ctrl+shift+p",
        "stop": "ctrl+shift+x", "summarize": "ctrl+shift+a",
    }})
    r = client.post("/api/settings", json={"hotkeys": {"speak": "ctrl+alt+q"}})
    assert r.status_code == 200
    hk = r.json()["hotkeys"]
    assert hk["speak"] == "ctrl+alt+q"
    assert hk["pause"] == "ctrl+shift+p"
    assert hk["stop"] == "ctrl+shift+x"
    assert hk["summarize"] == "ctrl+shift+a"


def test_post_settings_rejects_an_unknown_hotkey_action(client, isolated_settings):
    r = client.post("/api/settings", json={"hotkeys": {"quit": "ctrl+alt+q"}})
    assert r.status_code == 400


@pytest.mark.parametrize("bad", ["", "x" * 41, None, 123])
def test_post_settings_rejects_a_bad_hotkey_value(client, isolated_settings, bad):
    r = client.post("/api/settings", json={"hotkeys": {"speak": bad}})
    assert r.status_code == 400


def test_post_settings_accepts_a_full_valid_hotkey_map(client, isolated_settings):
    r = client.post("/api/settings", json={"hotkeys": {
        "speak": "ctrl+alt+s", "pause": "ctrl+alt+p",
        "stop": "ctrl+alt+x", "summarize": "ctrl+alt+a",
    }})
    assert r.status_code == 200
    assert r.json()["hotkeys"] == {
        "speak": "ctrl+alt+s", "pause": "ctrl+alt+p",
        "stop": "ctrl+alt+x", "summarize": "ctrl+alt+a",
    }
