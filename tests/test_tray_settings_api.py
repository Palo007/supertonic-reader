# -*- coding: utf-8 -*-
"""Tray window options - the three boolean keys and their profile isolation.

Fixture style copied from `tests/test_hotkey_settings_api.py` and
`tests/test_profiles_api.py`: `app.SETTINGS_PATH` and `app.PROFILES_PATH` are
monkeypatched to tmp files, so the real `clipboard.json` and `profiles.json`
are never touched.

What these pin (plan todo 1, acceptance a-e):

- `GET /api/settings` serves all three keys, defaulting False;
- sending one key flips exactly that key and leaves other stored values alone;
- a non-bool value 422s. The plan's `"yes"` was measured to be ACCEPTED by the
  installed pydantic 2.13.5 (lax bool: "yes"/"no"/"on"/"off" coerce - plan
  amendment A2), so this pins `"maybe"` and friends instead; probe:
  `.cline/evidence/probe-tray-bool-coercion.py`;
- a saved profile carrying tray keys stores none of them: they are window
  state, not a reading preset;
- applying a profile leaves the live tray values untouched even when other
  keys change.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module

TRAY_KEYS = ("minimize_to_tray", "close_to_tray", "start_to_tray")


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def isolated_profiles(tmp_path, monkeypatch):
    p = tmp_path / "profiles.json"
    monkeypatch.setattr(app_module, "PROFILES_PATH", p)
    return p


@pytest.fixture
def client(isolated_settings, isolated_profiles):
    return TestClient(app_module.app)


def test_get_settings_serves_the_three_keys_off_by_default(client):
    """(a) A fresh settings file means: every tray switch is off."""
    body = client.get("/api/settings").json()
    for key in TRAY_KEYS:
        assert key in body, key
        assert body[key] is False, key


def test_the_three_backend_sites_agree(client):
    """The plan's three insertion sites must match, or a save drops a key."""
    for key in TRAY_KEYS:
        assert key in app_module.SHARED_KEYS, key
        assert app_module.SETTINGS_DEFAULTS[key] is False, key
        assert app_module.Settings().model_dump()[key] is False, key


def test_post_one_tray_key_flips_only_that_key(client):
    """(b) PATCH semantics: one key moves, everything stored stays."""
    client.post("/api/settings", json={"speed": 1.7, "minimize_to_tray": True})
    r = client.post("/api/settings", json={"close_to_tray": True})
    assert r.status_code == 200
    body = r.json()
    assert body["close_to_tray"] is True
    assert body["minimize_to_tray"] is True     # stored earlier, untouched
    assert body["start_to_tray"] is False       # never sent, still the default
    assert body["speed"] == 1.7                 # an unrelated stored value


@pytest.mark.parametrize("bad", ["maybe", 2, []])
def test_post_rejects_a_non_bool_tray_value(client, bad):
    """(c) 422, not a silently coerced value. See the module docstring for
    why "yes" is not in this list (it is a LEGAL pydantic bool string)."""
    r = client.post("/api/settings", json={"minimize_to_tray": bad})
    assert r.status_code == 422


def test_profile_snapshot_stores_no_tray_keys(client, isolated_profiles):
    """(d) A profile is a reading preset; it may not remember window state."""
    r = client.post("/api/profiles", json={
        "name": "Evening",
        "settings": {"speed": 1.4, "minimize_to_tray": True,
                     "close_to_tray": True, "start_to_tray": True},
    })
    assert r.status_code == 200
    saved = r.json()["items"][0]["settings"]
    assert saved["speed"] == 1.4                # the rest of the body is kept
    for key in TRAY_KEYS:
        assert key not in saved, key
    # and the same holds on disk, not just in the response
    on_disk = json.loads(isolated_profiles.read_text(encoding="utf-8"))
    for key in TRAY_KEYS:
        assert key not in on_disk["items"][0]["settings"], key


def test_apply_profile_leaves_live_tray_values_alone(client):
    """(e) Applying a preset changes reading settings only."""
    client.post("/api/settings", json={"minimize_to_tray": True,
                                       "close_to_tray": True})
    client.post("/api/profiles", json={"name": "quiet",
                                       "settings": {"speed": 2.0}})
    r = client.post("/api/profiles/quiet/apply")
    assert r.status_code == 200
    body = r.json()
    assert body["speed"] == 2.0
    assert body["minimize_to_tray"] is True
    assert body["close_to_tray"] is True
    assert body["start_to_tray"] is False
    again = client.get("/api/settings").json()
    assert again["minimize_to_tray"] is True
    assert again["close_to_tray"] is True
