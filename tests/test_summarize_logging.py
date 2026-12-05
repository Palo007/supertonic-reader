# -*- coding: utf-8 -*-
"""Server-side summarization decision log tests (summarize.log).

Isolation copied from tests/test_google_api.py: `app.SETTINGS_PATH`
monkeypatched to a tmp file so the real clipboard.json is never touched,
plus `app.SUMMARIZE_LOG` monkeypatched to a tmp file so the real
summarize.log is never touched. No live network calls — AI branches mocked.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
import summarize_google

_LONG_TEXT = (
    "The city council approved a new public transport plan on Monday. "
    "The plan adds three tram lines and extends bus service to the suburbs. "
    "Commuters welcomed the news after years of traffic congestion. "
    "Funding comes from the state budget and European grants. "
    "Construction is expected to start next spring and finish within two years."
)


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    p = tmp_path / "summarize.log"
    monkeypatch.setattr(app_module, "SUMMARIZE_LOG", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _records(log_path):
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def test_happy_google_logs_ok(isolated_settings, log_path, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_google, "summarize_google_text",
                        lambda *a, **k: "GOOGLE SUMMARY")
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    recs = _records(log_path)
    assert len(recs) == 1
    rec = recs[0]
    assert rec["algo"] == "google"
    assert rec["model"]
    assert rec["outcome"] == "ok"
    assert rec["original_len"] == len(_LONG_TEXT)
    assert rec["lang"] == "sk"
    assert "warning" not in rec
    assert "ts" in rec


def test_google_failure_logs_fallback_lsa(isolated_settings, log_path, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(*a, **k):
        raise summarize_google.GoogleError("Google HTTP 401: bad key")

    monkeypatch.setattr(summarize_google, "summarize_google_text", boom)
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    assert "warning" in r.json()
    rec = _records(log_path)[-1]
    assert rec["algo"] == "google"
    assert rec["outcome"] == "fallback-lsa"
    assert "Google HTTP 401" in rec["warning"]


def test_blank_logs_blank(isolated_settings, log_path, client, monkeypatch):
    calls = []
    monkeypatch.setattr(summarize_google, "summarize_google_text",
                        lambda *a, **k: calls.append((a, k)) or "SHOULD NOT HAPPEN")
    r = client.post("/api/summarize", json={"text": "   ", "algorithm": "google"})
    assert r.status_code == 200
    assert calls == []
    rec = _records(log_path)[-1]
    assert rec["outcome"] == "blank"
    assert "model" not in rec


def test_double_failure_logs_raw(isolated_settings, log_path, client, monkeypatch):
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
    assert r.json()["summary"] == _LONG_TEXT
    rec = _records(log_path)[-1]
    assert rec["outcome"] == "raw"
    assert "warning" in rec


def test_log_never_holds_secrets_or_text(isolated_settings, log_path, client, monkeypatch):
    secret = "SECRET-KEY-VALUE-xyz-987"
    isolated_settings.write_text(json.dumps({"google_api_key": secret}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_google, "summarize_google_text",
                        lambda *a, **k: "GOOGLE SUMMARY")
    text = "QuirkyUniquePhraseForLeakCheck alpha beta gamma delta epsilon. " * 8
    r = client.post("/api/summarize", json={"text": text, "algorithm": "google"})
    assert r.status_code == 200
    blob = log_path.read_text(encoding="utf-8")
    assert secret not in blob
    assert "QuirkyUniquePhraseForLeakCheck" not in blob
    assert "GOOGLE SUMMARY" not in blob
    assert "api_key" not in blob


def test_broken_log_path_still_returns_200(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_google, "summarize_google_text",
                        lambda *a, **k: "GOOGLE SUMMARY")
    monkeypatch.setattr(app_module, "SUMMARIZE_LOG", "/nonexistent-dir-xyz/summarize.log")
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    assert r.json()["summary"] == "GOOGLE SUMMARY"


# ── the attempts field on the log row ────────────────────────────────────

def _fill(attempts):
    """A lane stub that reports `attempts` the way the real one does."""
    def lane(*a, **k):
        if k.get("stats") is not None:
            k["stats"]["attempts"] = attempts
        return "GOOGLE SUMMARY"
    return lane


def test_log_row_carries_attempts_on_success(isolated_settings, log_path, client, monkeypatch):
    """A recovered run is invisible in `warning` by design, so the log is the
    only place that a retry happened and nobody looks at the response."""
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")
    monkeypatch.setattr(summarize_google, "summarize_google_text", _fill(2))
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    assert "warning" not in r.json()
    rec = _records(log_path)[-1]
    assert rec["outcome"] == "ok"
    assert rec["attempts"] == 2
    assert "warning" not in rec


def test_log_row_carries_attempts_on_failure(isolated_settings, log_path, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")

    def boom(*a, **k):
        if k.get("stats") is not None:
            k["stats"]["attempts"] = 3
        raise summarize_google.GoogleError("Google HTTP 503: overloaded")

    monkeypatch.setattr(summarize_google, "summarize_google_text", boom)
    r = client.post("/api/summarize", json={"text": _LONG_TEXT, "algorithm": "google"})
    assert r.status_code == 200
    rec = _records(log_path)[-1]
    assert rec["outcome"] == "fallback-lsa"
    assert rec["attempts"] == 3
    assert rec["warning"].startswith("Google failed")
    assert "after 3 attempts" in rec["warning"]


def test_blank_row_omits_attempts(isolated_settings, log_path, client, monkeypatch):
    """A blank request never reaches a provider, so it has no count to
    report. `attempts=None` is omitted rather than written as 0 — a 0 would
    read as "a provider call that failed before it started"."""
    r = client.post("/api/summarize", json={"text": "   ", "algorithm": "google"})
    assert r.status_code == 200
    rec = _records(log_path)[-1]
    assert rec["outcome"] == "blank"
    assert "attempts" not in rec


def test_log_summarize_never_raises_on_odd_attempts(isolated_settings, client,
                                                    log_path, monkeypatch):
    """The never-raise contract covers the new field too: a non-numeric count
    must not turn a 200 into a 500."""
    isolated_settings.write_text(json.dumps({"google_api_key": "test-key"}),
                                 encoding="utf-8")
    monkeypatch.setattr(app_module, "SUMMARIZE_LOG", "/nonexistent-dir-xyz/summarize.log")
    app_module._log_summarize(algo="google", model="m", lang="sk", sentences=3,
                              original_len=10, outcome="ok", warning=None,
                              attempts="not a number")
    assert not log_path.exists()
