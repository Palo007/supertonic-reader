# -*- coding: utf-8 -*-
"""Google settings wiring tests: google_api_key + google_model plumbing.

Fixture style copied from tests/test_nim_api.py: `app.SETTINGS_PATH`
monkeypatched to a tmp file, so the real clipboard.json is never touched.
Per D3 the google lane shares the nim prompt pool — no google-side prompt keys
exist anywhere, and none are asserted here.

NOTE (Todo 6 gate): `summarize_algorithm: "google"` is not yet in the
_clamp_summarize / Settings validator sets, so these tests do NOT assert
the algorithm round-trips. They gate on the real Todo-2 contract:
google_api_key / google_model persist, clamp, and survive partial POSTs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from summarize_google import DEFAULT_MODEL as GOOGLE_DEFAULT_MODEL
from summarize_google import FALLBACK_MODELS as GOOGLE_FALLBACK_MODELS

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

def test_partial_settings_post_keeps_google_algorithm(isolated_settings, client):
    r = client.post("/api/settings", json={
        "google_api_key": "test-key",
        "google_model": "gemini-3.5-flash",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["google_api_key"] == "test-key"
    assert body["google_model"] == "gemini-3.5-flash"

    persisted = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert persisted["google_api_key"] == "test-key"
    assert persisted["google_model"] == "gemini-3.5-flash"

    reread = client.get("/api/settings").json()
    assert reread["google_api_key"] == "test-key"
    assert reread["google_model"] == "gemini-3.5-flash"


def test_partial_settings_post_preserves_unmentioned_keys(isolated_settings, client):
    isolated_settings.write_text(json.dumps({
        "google_api_key": "k1",
        "nim_api_key": "k2",
        "google_model": "gemini-3.5-flash",
    }), encoding="utf-8")
    r = client.post("/api/settings", json={"google_model": "gemini-3.6-flash"})
    assert r.status_code == 200
    body = r.json()
    assert body["google_api_key"] == "k1"
    assert body["nim_api_key"] == "k2"
    assert body["google_model"] == "gemini-3.6-flash"

    persisted = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert persisted["google_api_key"] == "k1"
    assert persisted["nim_api_key"] == "k2"
    assert persisted["google_model"] == "gemini-3.6-flash"


def test_legacy_settings_file_gets_google_defaults(isolated_settings, client):
    isolated_settings.write_text(json.dumps({
        "summarize_algorithm": "lsa",
        "summarize_ratio": 0.2,
    }), encoding="utf-8")
    body = client.get("/api/settings").json()
    assert body["google_api_key"] == ""
    assert body["google_model"] == GOOGLE_DEFAULT_MODEL


def test_settings_clamp():
    data = app_module._clamp_summarize({
        "google_api_key": "k" * 500,
        "google_model": "  ",
    })
    assert data["google_api_key"] == "k" * 400
    assert data["google_model"] == GOOGLE_DEFAULT_MODEL


def test_settings_model_google_defaults():
    s = app_module.Settings()
    assert s.google_api_key == ""
    assert s.google_model == GOOGLE_DEFAULT_MODEL


def test_settings_model_validator_accepts_google():
    s = app_module.Settings(summarize_algorithm="google")
    assert s.summarize_algorithm == "google"
    # unknown values clamp to lsa (before-validator returns "lsa", no raise)
    assert app_module.Settings(summarize_algorithm="bad").summarize_algorithm == "lsa"
    # _clamp_summarize keeps google (no longer clamps to lsa)
    assert app_module._clamp_summarize({"summarize_algorithm": "google"})["summarize_algorithm"] == "google"
    assert app_module._clamp_summarize({"summarize_algorithm": "GOOGLE"})["summarize_algorithm"] == "google"
    # legacy-file defaults check
    d = app_module.Settings()
    assert d.google_api_key == ""
    assert d.google_model == GOOGLE_DEFAULT_MODEL


def test_google_algorithm_round_trip_persists(isolated_settings, client):
    r = client.post("/api/settings", json={
        "summarize_algorithm": "google",
        "summarize_ratio": 0.2,
        "summarize_sentences": 3,
    })
    assert r.status_code == 200
    assert r.json()["summarize_algorithm"] == "google"
    persisted = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert persisted["summarize_algorithm"] == "google"
    assert client.get("/api/settings").json()["summarize_algorithm"] == "google"


def test_seed_keeps_google_key_empty():
    seed = json.loads((ROOT / "clipboard.default.json").read_text(encoding="utf-8"))
    assert seed["google_api_key"] == ""
    assert seed["google_model"] == GOOGLE_DEFAULT_MODEL


# ── GET /api/google/models (NIM parity: per-key 300s cache, never-500) ──────

import time
import urllib.request

import summarize_google


@pytest.fixture(autouse=True)
def _clear_google_cache():
    app_module._google_models_cache.clear()
    yield
    app_module._google_models_cache.clear()


def test_google_models_live_then_cache(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")
    calls = []
    monkeypatch.setattr(summarize_google, "list_google_models",
                        lambda key: calls.append(key) or ["a", "b"])
    r1 = client.get("/api/google/models")
    assert r1.status_code == 200
    assert r1.headers.get("Cache-Control") == "no-store"
    b1 = r1.json()
    assert b1["source"] == "live"
    assert b1["models"] == ["a", "b"]
    assert b1["offline"] is False
    b2 = client.get("/api/google/models").json()
    assert b2["source"] == "cache"
    assert b2["models"] == ["a", "b"]
    assert calls == ["test-key"]


def test_google_models_two_keys_isolated(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "k1"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_google, "list_google_models",
                        lambda key: [f"m-{key}"])
    b1 = client.get("/api/google/models").json()
    assert b1["source"] == "live" and b1["models"] == ["m-k1"]
    isolated_settings.write_text(json.dumps({"google_api_key": "k2"}),
                                 encoding="utf-8")
    b2 = client.get("/api/google/models").json()
    assert b2["source"] == "live" and b2["models"] == ["m-k2"]
    isolated_settings.write_text(json.dumps({"google_api_key": "k1"}),
                                 encoding="utf-8")
    b3 = client.get("/api/google/models").json()
    assert b3["source"] == "cache" and b3["models"] == ["m-k1"]


def test_google_models_ttl_expires(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")
    calls = []
    monkeypatch.setattr(summarize_google, "list_google_models",
                        lambda key: calls.append(key) or ["a", "b"])
    base = time.time()
    monkeypatch.setattr(time, "time", lambda: base)
    assert client.get("/api/google/models").json()["source"] == "live"
    assert client.get("/api/google/models").json()["source"] == "cache"
    monkeypatch.setattr(time, "time", lambda: base + 301.0)
    assert client.get("/api/google/models").json()["source"] == "live"
    assert calls == ["test-key", "test-key"]


def test_google_models_error_falls_back_with_warning(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(key):
        raise summarize_google.GoogleError("Google HTTP 401: nope")

    monkeypatch.setattr(summarize_google, "list_google_models", boom)
    r = client.get("/api/google/models")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback"
    assert body["models"] == GOOGLE_FALLBACK_MODELS
    assert body["offline"] is False
    assert "401" in body["warning"]
    assert "test-key" not in app_module._google_models_cache


def test_google_models_offline(isolated_settings, client, monkeypatch):
    monkeypatch.setenv("SUPERTONIC_OFFLINE", "1")

    def explode(req, timeout=None):
        raise AssertionError("offline mode must not touch the network")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    r = client.get("/api/google/models")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback"
    assert body["offline"] is True
    assert body["models"] == GOOGLE_FALLBACK_MODELS


# ── POST /api/summarize algorithm=google (NIM fallback parity) ─────────────
# NOTE (Todo 6 gate): `summarize_algorithm: "google"` via saved settings still
# clamps to lsa, so every test below passes `"algorithm": "google"` explicitly
# in the request body to hit the branch.

_LONG_TEXT = (
    "The city council approved a new public transport plan on Monday. "
    "The plan adds three tram lines and extends bus service to the suburbs. "
    "Commuters welcomed the news after years of traffic congestion. "
    "Funding comes from the state budget and European grants. "
    "Construction is expected to start next spring and finish within two years."
)


def test_summarize_google_happy(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_google, "summarize_google_text",
                        lambda *a, **k: "GOOGLE SUMMARY")
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "google"
    assert body["summary"] == "GOOGLE SUMMARY"
    assert body["model"]
    assert "warning" not in body


def test_summarize_google_handler_blank_no_call(isolated_settings, client, monkeypatch):
    calls = []
    monkeypatch.setattr(summarize_google, "summarize_google_text",
                        lambda *a, **k: calls.append((a, k)) or "SHOULD NOT HAPPEN")
    r = client.post("/api/summarize", json={"text": "   ", "algorithm": "google"})
    assert r.status_code == 200
    assert calls == []


def test_summarize_google_failure_falls_back_to_local(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(*a, **k):
        raise summarize_google.GoogleError("Google HTTP 401: bad key")

    monkeypatch.setattr(summarize_google, "summarize_google_text", boom)
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "google"
    assert body["summary"]
    assert "Google HTTP 401" in body["warning"]


def test_summarize_google_lsa_also_fails_returns_raw(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(*a, **k):
        raise summarize_google.GoogleError("Google HTTP 500: down")

    import summarize as summarize_module
    monkeypatch.setattr(summarize_google, "summarize_google_text", boom)

    def lsa_boom(*a, **k):
        raise RuntimeError("lsa broken")

    monkeypatch.setattr(summarize_module, "summarize_text", lsa_boom)
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"] == _LONG_TEXT
    assert "warning" in body


def test_summarize_google_no_key_returns_warning_not_500(isolated_settings, client):
    isolated_settings.write_text(json.dumps({"google_api_key": ""}),
                                 encoding="utf-8")
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["algorithm"] == "google"
    assert "warning" in body


def test_google_models_no_key_fallback_no_network(isolated_settings, client, monkeypatch):
    def explode(req, timeout=None):
        raise AssertionError("network must not be touched without a key")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    r = client.get("/api/google/models")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback"
    assert body["offline"] is False
    assert body["models"] == GOOGLE_FALLBACK_MODELS
    assert r.headers.get("Cache-Control") == "no-store"


def test_google_models_bad_key_returns_200_warning(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "bad-key"}),
                                 encoding="utf-8")

    def boom(key):
        raise summarize_google.GoogleError("Google HTTP 401: bad key")

    monkeypatch.setattr(summarize_google, "list_google_models", boom)
    r = client.get("/api/google/models")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback"
    assert body["models"] == GOOGLE_FALLBACK_MODELS
    assert "401" in body["warning"]
