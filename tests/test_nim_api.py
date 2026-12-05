# -*- coding: utf-8 -*-
"""NIM wiring tests: settings plumbing for the AI (NVIDIA NIM) option.

Fixture style copied from tests/test_normalize_wiring.py: `app.SETTINGS_PATH`
monkeypatched to a tmp file, so the real clipboard.json is never touched.
A partial POST /api/settings body is proven fine by that file's round-trip
test — pydantic defaults fill the rest in the test env.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
import summarize_nim
from summarize_nim import DEFAULT_MODEL, FALLBACK_MODELS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


# ── settings plumbing ────────────────────────────────────────────────────

def test_partial_settings_post_keeps_nim_algorithm(isolated_settings, client):
    r = client.post("/api/settings", json={
        "summarize_algorithm": "nim",
        "nim_api_key": "nvapi-test",
        "nim_model": "meta/llama-3.1-8b-instruct",
    })
    assert r.status_code == 200
    assert r.json()["summarize_algorithm"] == "nim"

    body = client.get("/api/settings").json()
    assert body["summarize_algorithm"] == "nim"      # read-clamp keeps it
    for key in ("nim_api_key", "nim_model", "nim_prompt", "nim_prompt_templates"):
        assert key in body
    assert body["nim_api_key"] == "nvapi-test"
    assert body["nim_model"] == "meta/llama-3.1-8b-instruct"


def test_legacy_settings_file_gets_nim_defaults(isolated_settings, client):
    isolated_settings.write_text(json.dumps({
        "summarize_algorithm": "lsa",
        "summarize_ratio": 0.2,
    }), encoding="utf-8")
    body = client.get("/api/settings").json()
    assert body["summarize_algorithm"] == "lsa"      # untouched
    assert body["nim_api_key"] == ""
    assert body["nim_model"] == DEFAULT_MODEL
    assert body["nim_prompt"] == ""
    assert body["nim_prompt_templates"] == ["", "", ""]


def test_clamp_summarize_nim_units():
    data = app_module._clamp_summarize({
        "summarize_algorithm": "nim",
        "nim_model": "  ",
        "nim_prompt_templates": ["a", 2, "c", "d", "e"],
    })
    assert data["summarize_algorithm"] == "nim"
    assert data["nim_model"] == DEFAULT_MODEL
    assert data["nim_prompt_templates"] == ["a", "2", "c"]


def test_settings_model_validator_accepts_nim():
    assert app_module.Settings(summarize_algorithm="nim").summarize_algorithm == "nim"
    assert app_module.Settings(summarize_algorithm="bogus").summarize_algorithm == "lsa"


def test_seed_keeps_key_empty():
    seed = json.loads((ROOT / "clipboard.default.json").read_text(encoding="utf-8"))
    assert seed["nim_api_key"] == ""
    assert seed["nim_prompt_templates"] == ["", "", ""]
    assert seed["nim_model"] == DEFAULT_MODEL


# ── /api/summarize NIM lane ──────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _clear_nim_cache():
    app_module._nim_models_cache.clear()
    yield
    app_module._nim_models_cache.clear()


def test_summarize_nim_happy(isolated_settings, client, monkeypatch):
    monkeypatch.setattr(summarize_nim, "summarize_nim_text",
                        lambda text, key, **kw: "AI SUMMARY")
    r = client.post("/api/summarize",
                    json={"text": "Some long text.", "algorithm": "nim"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "nim"
    assert body["model"] == DEFAULT_MODEL
    assert body["summary"] == "AI SUMMARY"
    assert "warning" not in body


def test_summarize_nim_failure_falls_back_to_local(isolated_settings, client, monkeypatch):
    def boom(text, key, **kw):
        raise summarize_nim.NimError("NIM HTTP 401: bad key")

    monkeypatch.setattr(summarize_nim, "summarize_nim_text", boom)
    monkeypatch.setattr("summarize.summarize_text",
                        lambda text, **kw: "LOCAL LSA MARKER")
    r = client.post("/api/summarize",
                    json={"text": "Some long text.", "algorithm": "nim"})
    assert r.status_code == 200
    body = r.json()
    assert "NIM failed, local fallback" in body["warning"]
    assert "401" in body["warning"]
    assert body["summary"] == "LOCAL LSA MARKER"


def test_summarize_nim_no_key_returns_warning_not_500(isolated_settings, client):
    # the real summarize_nim_text runs; its blank-key guard fires before any
    # network call, and the endpoint must turn that into a warning, not a 500
    r = client.post("/api/summarize",
                    json={"text": "Some long text.", "algorithm": "nim"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "nim"
    assert "no NVIDIA API key set" in body["warning"]


# ── GET /api/nim/models ──────────────────────────────────────────────────

def test_nim_models_no_key_fallback_no_network(isolated_settings, client, monkeypatch):
    def explode(req, timeout=None):
        raise AssertionError("network must not be touched without a key")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    body = client.get("/api/nim/models").json()
    assert body["source"] == "fallback"
    assert body["offline"] is False
    assert body["models"] == FALLBACK_MODELS
    assert len(body["models"]) == 5


def test_nim_models_live_then_cache(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"nim_api_key": "nvapi-test"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_nim, "list_models", lambda key: ["m1", "m2"])
    b1 = client.get("/api/nim/models").json()
    assert b1["source"] == "live"
    assert b1["models"] == ["m1", "m2"]
    b2 = client.get("/api/nim/models").json()
    assert b2["source"] == "cache"
    assert b2["models"] == ["m1", "m2"]


def test_nim_models_error_falls_back_with_warning(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"nim_api_key": "nvapi-test"}),
                                 encoding="utf-8")

    def boom(key):
        raise summarize_nim.NimError("NIM HTTP 401: nope")

    monkeypatch.setattr(summarize_nim, "list_models", boom)
    body = client.get("/api/nim/models").json()
    assert body["source"] == "fallback"
    assert "401" in body["warning"]


def test_nim_models_offline(isolated_settings, client, monkeypatch):
    monkeypatch.setenv("SUPERTONIC_OFFLINE", "1")

    def explode(req, timeout=None):
        raise AssertionError("offline mode must not touch the network")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    body = client.get("/api/nim/models").json()
    assert body["source"] == "fallback"
    assert body["offline"] is True
    assert body["models"] == FALLBACK_MODELS
