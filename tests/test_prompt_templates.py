# -*- coding: utf-8 -*-
"""The named prompt list: migration, the mirror, and the history stamp.

Fixture style copied from tests/test_nim_api.py — `app.SETTINGS_PATH` is
monkeypatched to a tmp file so the real clipboard.json is never touched.

What these pin, and why each one exists:

- **migration**: a clipboard.json written before the list existed still reads
  back with every prompt the user had, named after the slot it came from;
- **the mirror**: `nim_prompt` always equals the active template's text, which
  is what lets the three summarize lanes in app.py read it unchanged;
- **the fallback**: an active id that names nothing resolves to the built-in,
  so deleting a template can never leave the app sending a stale prompt;
- **the stamp**: a history row carries the template NAME, decided when the row
  was written, so renaming or deleting that template cannot relabel it later.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _names(data):
    return [t["name"] for t in data["prompt_templates"]]


def _active(data):
    return next((t for t in data["prompt_templates"]
                 if t["id"] == data["prompt_active"]), None)


# ── migration from the three-slot world ──────────────────────────────────

def test_three_slot_file_migrates_to_named_templates(isolated_settings):
    isolated_settings.write_text(json.dumps({
        "nim_prompt_templates": ["alpha", "", "gamma"],
        "nim_prompt": "gamma",
    }), encoding="utf-8")
    data = app_module.read_settings()
    # The blank slot is dropped; the other two keep the number they had.
    assert _names(data) == ["Slot 1", "Slot 3"]
    assert _active(data)["text"] == "gamma"


def test_a_prompt_matching_no_slot_migrates_as_its_own_template(isolated_settings):
    isolated_settings.write_text(json.dumps({
        "nim_prompt_templates": ["alpha", "", ""],
        "nim_prompt": "something the user typed but never saved",
    }), encoding="utf-8")
    data = app_module.read_settings()
    assert _names(data) == ["Slot 1", "My prompt"]
    assert _active(data)["name"] == "My prompt"


def test_an_empty_file_migrates_to_the_built_in(isolated_settings):
    isolated_settings.write_text("{}", encoding="utf-8")
    data = app_module.read_settings()
    assert data["prompt_templates"] == []
    assert data["prompt_active"] == ""
    assert data["nim_prompt"] == ""


def test_migration_runs_once_and_is_idempotent(isolated_settings, client):
    isolated_settings.write_text(json.dumps({
        "nim_prompt_templates": ["alpha", "beta", ""],
        "nim_prompt": "beta",
    }), encoding="utf-8")
    first = app_module.read_settings()
    # read_settings() does not write back, so the migrated ids must be
    # DERIVED, not random: the page holds an id from one request and sends it
    # back on the next, and a re-minted id would stop matching.
    assert [t["id"] for t in first["prompt_templates"]] == ["t_slot1", "t_slot2"]
    again = app_module.read_settings()
    assert [t["id"] for t in again["prompt_templates"]] == ["t_slot1", "t_slot2"]
    assert again["prompt_active"] == first["prompt_active"] == "t_slot2"


# ── the mirror: old readers keep working ─────────────────────────────────

def test_nim_prompt_mirrors_the_active_template(isolated_settings, client):
    r = client.post("/api/settings", json={
        "prompt_templates": [
            {"id": "t_aaa", "name": "Brief", "text": "say it short"},
            {"id": "t_bbb", "name": "Formal", "text": "say it formally"},
        ],
        "prompt_active": "t_bbb",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["nim_prompt"] == "say it formally"
    assert body["nim_prompt_templates"][:2] == ["say it short", "say it formally"]


def test_the_built_in_mirrors_as_an_empty_prompt(isolated_settings, client):
    client.post("/api/settings", json={
        "prompt_templates": [{"id": "t_aaa", "name": "Brief", "text": "say it short"}],
        "prompt_active": "",
    })
    # "" is how every lane already spells "use DEFAULT_PROMPT".
    assert client.get("/api/settings").json()["nim_prompt"] == ""


def test_an_active_id_naming_nothing_falls_back_to_the_built_in(isolated_settings, client):
    r = client.post("/api/settings", json={
        "prompt_templates": [{"id": "t_aaa", "name": "Brief", "text": "say it short"}],
        "prompt_active": "t_deleted",
    })
    body = r.json()
    assert body["prompt_active"] == ""
    assert body["nim_prompt"] == ""


def test_the_list_is_capped(isolated_settings, client):
    many = [{"id": f"t_{i:03d}", "name": f"P{i}", "text": f"t{i}"} for i in range(40)]
    r = client.post("/api/settings", json={"prompt_templates": many, "prompt_active": ""})
    assert len(r.json()["prompt_templates"]) == app_module.PROMPT_TEMPLATE_MAX


def test_duplicate_ids_are_re_minted_not_merged(isolated_settings, client):
    r = client.post("/api/settings", json={"prompt_templates": [
        {"id": "same", "name": "One", "text": "a"},
        {"id": "same", "name": "Two", "text": "b"},
    ], "prompt_active": ""})
    ids = [t["id"] for t in r.json()["prompt_templates"]]
    assert len(set(ids)) == 2


# ── the upgrade path for a caller that knows only nim_prompt ─────────────

def test_a_legacy_caller_setting_nim_prompt_still_steers_the_active_one(
        isolated_settings, client):
    client.post("/api/settings", json={
        "prompt_templates": [
            {"id": "t_aaa", "name": "Brief", "text": "say it short"},
            {"id": "t_bbb", "name": "Formal", "text": "say it formally"},
        ],
        "prompt_active": "t_aaa",
    })
    # An old client knows nothing about the list; without the shim the mirror
    # would overwrite this write and the prompt would silently vanish.
    body = client.post("/api/settings", json={"nim_prompt": "say it formally"}).json()
    assert body["prompt_active"] == "t_bbb"
    assert body["nim_prompt"] == "say it formally"


def test_a_legacy_prompt_matching_nothing_is_filed_as_a_template(
        isolated_settings, client):
    client.post("/api/settings", json={
        "prompt_templates": [{"id": "t_aaa", "name": "Brief", "text": "say it short"}],
        "prompt_active": "t_aaa",
    })
    body = client.post("/api/settings", json={"nim_prompt": "brand new text"}).json()
    assert _active(body)["name"] == "My prompt"
    assert body["nim_prompt"] == "brand new text"


def test_a_legacy_empty_nim_prompt_means_the_built_in(isolated_settings, client):
    client.post("/api/settings", json={
        "prompt_templates": [{"id": "t_aaa", "name": "Brief", "text": "say it short"}],
        "prompt_active": "t_aaa",
    })
    assert client.post("/api/settings", json={"nim_prompt": ""}).json()["prompt_active"] == ""


# ── the built-in text reaches the page ───────────────────────────────────

def test_config_exposes_the_built_in_prompt(client):
    # The page shows this read-only instead of an empty box plus a placeholder.
    assert client.get("/api/config").json()["default_prompt"] == app_module.DEFAULT_PROMPT


# ── history stamps a name, it does not guess one ─────────────────────────

class _Req:
    """The few HistoryIn fields _history_slot_and_model() reads."""

    def __init__(self, **kw):
        self.action = kw.get("action", "summarize")
        self.algorithm = kw.get("algorithm", "nim")
        self.prompt = kw.get("prompt")
        self.model = kw.get("model")
        self.prompt_id = kw.get("prompt_id")
        self.templates = kw.get("templates")
        self.prompt_templates = kw.get("prompt_templates")


SETTINGS = {
    "nim_model": "m", "google_model": "g",
    "nim_prompt_templates": ["slot one text", "", ""],
    "prompt_templates": [{"id": "t_aaa", "name": "Bullet brief", "text": "x"}],
}


def test_a_row_with_a_prompt_id_is_stamped_with_the_name():
    slot, model = app_module._history_slot_and_model(
        _Req(prompt_id="t_aaa", prompt="x"), SETTINGS)
    assert slot == "Bullet brief"
    assert model == "m"


def test_an_empty_prompt_id_means_the_built_in():
    slot, _ = app_module._history_slot_and_model(
        _Req(prompt_id="", prompt=""), SETTINGS)
    assert slot == "Built-in"


def test_a_prompt_id_naming_a_deleted_template_reads_custom():
    slot, _ = app_module._history_slot_and_model(
        _Req(prompt_id="t_gone", prompt="x"), SETTINGS)
    assert slot == "Custom"


def test_renaming_a_template_cannot_relabel_a_row_already_written():
    """The row stores the name; only rows written LATER see the new one."""
    before, _ = app_module._history_slot_and_model(
        _Req(prompt_id="t_aaa", prompt="x"), SETTINGS)
    renamed = dict(SETTINGS, prompt_templates=[
        {"id": "t_aaa", "name": "Renamed", "text": "x"}])
    after, _ = app_module._history_slot_and_model(
        _Req(prompt_id="t_aaa", prompt="x"), renamed)
    assert (before, after) == ("Bullet brief", "Renamed")


def test_a_caller_sending_no_prompt_id_still_string_matches():
    """Every row written before the named list existed took this path."""
    slot, _ = app_module._history_slot_and_model(
        _Req(prompt="slot one text"), SETTINGS)
    assert slot == "Slot 1"


def test_a_non_ai_row_is_still_unlabelled():
    slot, model = app_module._history_slot_and_model(
        _Req(algorithm="lsa", prompt_id="t_aaa"), SETTINGS)
    assert (slot, model) == ("—", None)
