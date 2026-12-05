# -*- coding: utf-8 -*-
"""OpenRouter settings wiring tests: openrouter_api_key + openrouter_model plumbing.

Fixture style copied from tests/test_google_api.py: `app.SETTINGS_PATH`
monkeypatched to a tmp file, so the real clipboard.json is never touched.
The openrouter lane shares the nim prompt pool - no openrouter-side prompt keys
exist anywhere, and none are asserted here.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
import summarize_openrouter
from summarize_openrouter import DEFAULT_MODEL as OR_DEFAULT_MODEL
from summarize_openrouter import FALLBACK_MODELS as OR_FALLBACK_MODELS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


@pytest.fixture(autouse=True)
def _clear_openrouter_cache():
    app_module._openrouter_models_cache.clear()
    yield
    app_module._openrouter_models_cache.clear()


# -- settings plumbing -------------------------------------------------------

def test_settings_post_persists_key_and_model(isolated_settings, client):
    r = client.post("/api/settings", json={
        "openrouter_api_key": "test-key",
        "openrouter_model": "openai/gpt-oss-120b",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["openrouter_api_key"] == "test-key"
    assert body["openrouter_model"] == "openai/gpt-oss-120b"

    persisted = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert persisted["openrouter_api_key"] == "test-key"
    assert persisted["openrouter_model"] == "openai/gpt-oss-120b"

    reread = client.get("/api/settings").json()
    assert reread["openrouter_api_key"] == "test-key"
    assert reread["openrouter_model"] == "openai/gpt-oss-120b"


def test_partial_settings_post_preserves_unmentioned_keys(isolated_settings, client):
    isolated_settings.write_text(json.dumps({
        "openrouter_api_key": "k1",
        "google_api_key": "k2",
        "openrouter_model": "openai/gpt-oss-120b",
    }), encoding="utf-8")
    r = client.post("/api/settings", json={"openrouter_model": "anthropic/claude-haiku-4.5"})
    assert r.status_code == 200
    body = r.json()
    assert body["openrouter_api_key"] == "k1"
    assert body["google_api_key"] == "k2"
    assert body["openrouter_model"] == "anthropic/claude-haiku-4.5"

    persisted = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert persisted["openrouter_api_key"] == "k1"
    assert persisted["google_api_key"] == "k2"
    assert persisted["openrouter_model"] == "anthropic/claude-haiku-4.5"


def test_legacy_settings_file_gets_openrouter_defaults(isolated_settings, client):
    isolated_settings.write_text(json.dumps({
        "summarize_algorithm": "lsa",
        "summarize_ratio": 0.2,
    }), encoding="utf-8")
    body = client.get("/api/settings").json()
    assert body["openrouter_api_key"] == ""
    assert body["openrouter_model"] == OR_DEFAULT_MODEL


def test_settings_clamp():
    data = app_module._clamp_summarize({
        "openrouter_api_key": "k" * 500,
        "openrouter_model": "  ",
    })
    assert data["openrouter_api_key"] == "k" * 400
    assert data["openrouter_model"] == OR_DEFAULT_MODEL


def test_settings_model_openrouter_defaults():
    s = app_module.Settings()
    assert s.openrouter_api_key == ""
    assert s.openrouter_model == OR_DEFAULT_MODEL


def test_settings_model_validator_accepts_openrouter():
    s = app_module.Settings(summarize_algorithm="openrouter")
    assert s.summarize_algorithm == "openrouter"
    # unknown values clamp to lsa (before-validator returns "lsa", no raise)
    assert app_module.Settings(summarize_algorithm="bad").summarize_algorithm == "lsa"
    assert app_module._clamp_summarize(
        {"summarize_algorithm": "openrouter"})["summarize_algorithm"] == "openrouter"
    assert app_module._clamp_summarize(
        {"summarize_algorithm": "OPENROUTER"})["summarize_algorithm"] == "openrouter"


def test_openrouter_algorithm_round_trip_persists(isolated_settings, client):
    r = client.post("/api/settings", json={
        "summarize_algorithm": "openrouter",
        "summarize_ratio": 0.2,
        "summarize_sentences": 3,
    })
    assert r.status_code == 200
    assert r.json()["summarize_algorithm"] == "openrouter"
    persisted = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert persisted["summarize_algorithm"] == "openrouter"
    assert client.get("/api/settings").json()["summarize_algorithm"] == "openrouter"


def test_seed_keeps_openrouter_key_empty():
    seed = json.loads((ROOT / "clipboard.default.json").read_text(encoding="utf-8"))
    assert seed["openrouter_api_key"] == ""
    assert seed["openrouter_model"] == OR_DEFAULT_MODEL


# -- GET /api/openrouter/models (per-key 300s cache, never-500) ----------------

def test_openrouter_models_live_then_cache(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")
    calls = []
    monkeypatch.setattr(summarize_openrouter, "list_openrouter_models",
                        lambda key="": calls.append(key) or ["a/x", "b/y"])
    r1 = client.get("/api/openrouter/models")
    assert r1.status_code == 200
    assert r1.headers.get("Cache-Control") == "no-store"
    b1 = r1.json()
    assert b1["source"] == "live"
    assert b1["models"] == ["a/x", "b/y"]
    assert b1["offline"] is False
    b2 = client.get("/api/openrouter/models").json()
    assert b2["source"] == "cache"
    assert b2["models"] == ["a/x", "b/y"]
    assert calls == ["test-key"]


def test_openrouter_models_work_without_a_key(isolated_settings, client, monkeypatch):
    # the model list is public: no key still goes live, unlike the Google lane
    calls = []
    monkeypatch.setattr(summarize_openrouter, "list_openrouter_models",
                        lambda key="": calls.append(key) or ["a/x"])
    body = client.get("/api/openrouter/models").json()
    assert body["source"] == "live"
    assert body["models"] == ["a/x"]
    assert calls == [""]


def test_openrouter_models_two_keys_isolated(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "k1"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_openrouter, "list_openrouter_models",
                        lambda key="": [f"m/{key}"])
    b1 = client.get("/api/openrouter/models").json()
    assert b1["source"] == "live" and b1["models"] == ["m/k1"]
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "k2"}),
                                 encoding="utf-8")
    b2 = client.get("/api/openrouter/models").json()
    assert b2["source"] == "live" and b2["models"] == ["m/k2"]
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "k1"}),
                                 encoding="utf-8")
    b3 = client.get("/api/openrouter/models").json()
    assert b3["source"] == "cache" and b3["models"] == ["m/k1"]


def test_openrouter_models_ttl_expires(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")
    calls = []
    monkeypatch.setattr(summarize_openrouter, "list_openrouter_models",
                        lambda key="": calls.append(key) or ["a/x"])
    base = time.time()
    monkeypatch.setattr(time, "time", lambda: base)
    assert client.get("/api/openrouter/models").json()["source"] == "live"
    assert client.get("/api/openrouter/models").json()["source"] == "cache"
    monkeypatch.setattr(time, "time", lambda: base + 301.0)
    assert client.get("/api/openrouter/models").json()["source"] == "live"
    assert calls == ["test-key", "test-key"]


def test_openrouter_models_error_falls_back_with_warning(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(key=""):
        raise summarize_openrouter.OpenRouterError("OpenRouter HTTP 401: nope")

    monkeypatch.setattr(summarize_openrouter, "list_openrouter_models", boom)
    r = client.get("/api/openrouter/models")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback"
    assert body["models"] == OR_FALLBACK_MODELS
    assert body["offline"] is False
    assert "401" in body["warning"]
    assert "test-key" not in app_module._openrouter_models_cache


def test_openrouter_models_offline(isolated_settings, client, monkeypatch):
    monkeypatch.setenv("SUPERTONIC_OFFLINE", "1")

    def explode(req, timeout=None):
        raise AssertionError("offline mode must not touch the network")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    r = client.get("/api/openrouter/models")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback"
    assert body["offline"] is True
    assert body["models"] == OR_FALLBACK_MODELS


# -- POST /api/summarize algorithm=openrouter (NIM/Google fallback parity) -----

_LONG_TEXT = (
    "The city council approved a new public transport plan on Monday. "
    "The plan adds three tram lines and extends bus service to the suburbs. "
    "Commuters welcomed the news after years of traffic congestion. "
    "Funding comes from the state budget and European grants. "
    "Construction is expected to start next spring and finish within two years."
)


def test_summarize_openrouter_happy(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_openrouter, "summarize_openrouter_text",
                        lambda *a, **k: "OPENROUTER SUMMARY")
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "openrouter"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "openrouter"
    assert body["summary"] == "OPENROUTER SUMMARY"
    assert body["model"] == OR_DEFAULT_MODEL
    assert body["attempts"] == 1
    assert "warning" not in body


def test_summarize_openrouter_passes_saved_model_and_key(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({
        "openrouter_api_key": "test-key",
        "openrouter_model": "openai/gpt-oss-120b",
    }), encoding="utf-8")
    seen = []

    def fake(text, key, **kw):
        seen.append((key, kw.get("model")))
        return "S"

    monkeypatch.setattr(summarize_openrouter, "summarize_openrouter_text", fake)
    body = client.post("/api/summarize",
                       json={"text": _LONG_TEXT, "algorithm": "openrouter"}).json()
    assert seen == [("test-key", "openai/gpt-oss-120b")]
    assert body["model"] == "openai/gpt-oss-120b"


def test_summarize_openrouter_reports_recovered_attempts(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")

    def fake(*a, stats=None, **k):
        stats["attempts"] = 2
        return "RECOVERED"

    monkeypatch.setattr(summarize_openrouter, "summarize_openrouter_text", fake)
    body = client.post("/api/summarize",
                       json={"text": _LONG_TEXT, "algorithm": "openrouter"}).json()
    assert body["summary"] == "RECOVERED"
    assert body["attempts"] == 2
    assert "warning" not in body


def test_summarize_openrouter_handler_blank_no_call(isolated_settings, client, monkeypatch):
    calls = []
    monkeypatch.setattr(summarize_openrouter, "summarize_openrouter_text",
                        lambda *a, **k: calls.append((a, k)) or "SHOULD NOT HAPPEN")
    r = client.post("/api/summarize", json={"text": "   ", "algorithm": "openrouter"})
    assert r.status_code == 200
    assert calls == []


def test_summarize_openrouter_failure_falls_back_to_local(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(*a, **k):
        raise summarize_openrouter.OpenRouterError("OpenRouter HTTP 401: bad key")

    monkeypatch.setattr(summarize_openrouter, "summarize_openrouter_text", boom)
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "openrouter"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "openrouter"
    assert body["summary"]
    assert body["warning"].startswith("OpenRouter failed, local fallback: after 1 attempt (0 retries)")
    assert "OpenRouter HTTP 401" in body["warning"]
    assert body["attempts"] == 1


def test_summarize_openrouter_warning_counts_attempts_and_retries(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(*a, stats=None, **k):
        stats["attempts"] = 3
        raise summarize_openrouter.OpenRouterError("OpenRouter HTTP 503: down")

    monkeypatch.setattr(summarize_openrouter, "summarize_openrouter_text", boom)
    body = client.post("/api/summarize",
                       json={"text": _LONG_TEXT, "algorithm": "openrouter"}).json()
    assert "after 3 attempts (2 retries)" in body["warning"]
    assert body["attempts"] == 3
    assert body["summary"]


def test_summarize_openrouter_lsa_also_fails_returns_raw(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"openrouter_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(*a, **k):
        raise summarize_openrouter.OpenRouterError("OpenRouter HTTP 500: down")

    import summarize as summarize_module
    monkeypatch.setattr(summarize_openrouter, "summarize_openrouter_text", boom)

    def lsa_boom(*a, **k):
        raise RuntimeError("lsa broken")

    monkeypatch.setattr(summarize_module, "summarize_text", lsa_boom)
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "openrouter"})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"] == _LONG_TEXT
    assert "warning" in body


def test_summarize_openrouter_no_key_returns_warning_not_500(isolated_settings, client, monkeypatch):
    def explode(req, timeout=None):
        raise AssertionError("network must not be touched without a key")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    isolated_settings.write_text(json.dumps({"openrouter_api_key": ""}),
                                 encoding="utf-8")
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "openrouter"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "openrouter"
    assert "no OpenRouter API key set" in body["warning"]
