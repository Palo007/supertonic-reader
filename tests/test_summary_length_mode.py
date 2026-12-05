# -*- coding: utf-8 -*-
"""Percent-of-text summary length (summarize_length_mode).

"fixed" asks every summarizer for summarize_sentences. "percent" asks for
summarize_ratio of the source's sentences. The settings file is a tmp file,
so the real clipboard.json is never touched.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
import summarize_google
from summarize import PERCENT_MAX_SENTENCES, count_sentences, target_sentences


def _text(n: int) -> str:
    return " ".join(f"Sentence number {i} says something new about the topic." for i in range(n))


def test_count_sentences():
    assert count_sentences("") == 0
    assert count_sentences(_text(10)) == 10
    assert count_sentences("A heading\n\nOne. Two? Three!") == 4


def test_fixed_mode_ignores_ratio():
    assert target_sentences(_text(100), "fixed", 0.5, 3) == 3


def test_percent_mode_scales_with_text():
    assert target_sentences(_text(10), "percent", 0.2, 7) == 2
    assert target_sentences(_text(50), "percent", 0.2, 7) == 10
    assert target_sentences(_text(2), "percent", 0.05, 7) == 1      # never 0
    assert target_sentences(_text(500), "percent", 0.5, 7) == PERCENT_MAX_SENTENCES


def test_unknown_mode_is_fixed():
    assert target_sentences(_text(50), "bogus", 0.2, 4) == 4


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _asked_for(monkeypatch, client, body):
    seen = {}

    def fake(text, key, **kw):
        seen["sentences"] = kw["sentences"]
        return "SUMMARY"

    monkeypatch.setattr(summarize_google, "summarize_google_text", fake)
    r = client.post("/api/summarize", json={"algorithm": "google", "lang": "en", **body})
    assert r.status_code == 200
    return seen["sentences"]


def test_ai_lane_gets_percent_count(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "k"}), encoding="utf-8")
    n = _asked_for(monkeypatch, client, {"text": _text(40), "ratio": 0.2,
                                         "sentences": 3, "length_mode": "percent"})
    assert n == 8


def test_ai_lane_reads_saved_mode(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({
        "google_api_key": "k", "summarize_length_mode": "percent",
        "summarize_ratio": 0.25, "summarize_sentences": 3}), encoding="utf-8")
    assert _asked_for(monkeypatch, client, {"text": _text(40)}) == 10


def test_fixed_mode_unchanged(isolated_settings, client, monkeypatch):
    isolated_settings.write_text(json.dumps({"google_api_key": "k"}), encoding="utf-8")
    assert _asked_for(monkeypatch, client, {"text": _text(40), "ratio": 0.2,
                                            "sentences": 3}) == 3


def test_setting_round_trips_and_clamps(isolated_settings, client):
    r = client.post("/api/settings", json={"summarize_length_mode": "percent"})
    assert r.status_code == 200
    assert client.get("/api/settings").json()["summarize_length_mode"] == "percent"
    assert client.post("/api/settings", json={"summarize_length_mode": "half"}).status_code == 422
    isolated_settings.write_text(json.dumps({"summarize_length_mode": "half"}), encoding="utf-8")
    assert client.get("/api/settings").json()["summarize_length_mode"] == "fixed"
