# -*- coding: utf-8 -*-
"""Wiring tests: the normaliser inside the app.py pipeline + its setting.

Three entry points each run the text pipeline by hand, so each one has to be
proved separately. A rule wired into two of three is the failure mode this
repo has already had once.

Uses FastAPI TestClient with `app.SETTINGS_PATH` monkeypatched to a tmp file,
so the real clipboard.json is never touched.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module

# `4.` and `9.` keep their digits here on purpose: an ordinal needs a case
# ending, so it is left for the Dictionary tab. These tests therefore take
# conftest's `isolated_dict`, or the real word list would decide the answer.
RAW = "Cena je 12,5 € dna 2026-09-04, atď. takto."
SPOKEN = "dvanásť celých päť eura"
YEAR = "dvetisícdvadsaťšesť"
# A Slovak date is said in the genitive: `4. 9.` is "štvrtého septembra".
DATE = f"štvrtého septembra {YEAR}"


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


@pytest.fixture
def captured_synth(monkeypatch):
    """Replace synthesize() and hand back the dict it records into."""
    captured: dict = {}

    def _fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        captured["text"] = text
        return np.zeros(4410, dtype="float32"), 0.1, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", _fake)
    return captured


def _write_settings(path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def call_order(monkeypatch):
    """Record which pipeline stage ran when, keeping each stage's behaviour."""
    order: list[str] = []

    def wrap(name, fn):
        def inner(*a, **kw):
            order.append(name)
            return fn(*a, **kw)
        return inner

    for name in ("preprocess_text", "normalize_text", "normalize_caps", "respell"):
        monkeypatch.setattr(
            app_module, name, wrap(name, getattr(app_module, name))
        )
    return order


# --- entry point 1: /api/segments ----------------------------------------

def test_segments_normalizes(isolated_dict, isolated_settings, client):
    r = client.post("/api/segments", json={"text": RAW, "lang": "sk"})
    assert r.status_code == 200, r.text
    joined = " ".join(r.json()["segments"])
    assert SPOKEN in joined
    assert DATE in joined
    assert "a tak ďalej" in joined


def test_segments_stage_order(isolated_settings, client, call_order):
    r = client.post("/api/segments", json={"text": RAW, "lang": "sk"})
    assert r.status_code == 200, r.text
    assert call_order == [
        "preprocess_text", "normalize_text", "normalize_caps", "respell",
    ]


def test_segments_does_not_split_on_an_abbreviation(isolated_settings, client):
    r = client.post(
        "/api/segments",
        json={"text": "Atď. takto to je. Druha veta tu.", "lang": "sk"},
    )
    assert r.status_code == 200, r.text
    assert not any(s.strip() == "A tak ďalej" for s in r.json()["segments"])


# --- entry point 2: /api/speak -------------------------------------------

def test_speak_normalizes(isolated_dict, isolated_settings, client, captured_synth):
    r = client.post("/api/speak", json={"text": RAW, "lang": "sk"})
    assert r.status_code == 200, r.text
    assert SPOKEN in captured_synth["text"]
    assert DATE in captured_synth["text"]


def test_speak_stage_order(isolated_settings, client, captured_synth, call_order):
    r = client.post("/api/speak", json={"text": RAW, "lang": "sk"})
    assert r.status_code == 200, r.text
    assert call_order == [
        "preprocess_text", "normalize_text", "normalize_caps", "respell",
    ]


def test_speak_bypass_still_normalizes(isolated_settings, client, captured_synth):
    """bypass_respelling skips caps/respell but must NOT skip normalisation."""
    r = client.post(
        "/api/speak",
        json={"text": RAW, "lang": "sk", "bypass_respelling": True},
    )
    assert r.status_code == 200, r.text
    assert SPOKEN in captured_synth["text"]


# --- entry point 3: the jobs path ----------------------------------------

def test_jobs_path_normalizes(isolated_dict, isolated_settings):
    text, _caps, _applied = app_module._caps_then_respell(RAW, "sk", False)
    assert SPOKEN in text
    assert DATE in text


def test_jobs_path_normalizes_above_the_bypass_return(isolated_settings):
    """_caps_then_respell returns early on bypass; the call sits above it."""
    text, caps_n, applied = app_module._caps_then_respell(RAW, "sk", True)
    assert SPOKEN in text
    assert (caps_n, applied) == (0, False)


def test_jobs_path_stage_order(isolated_settings, call_order):
    app_module._caps_then_respell(RAW, "sk", False)
    assert call_order == [
        "preprocess_text", "normalize_text", "normalize_caps", "respell",
    ]


def test_jobs_path_uses_english_rules_for_english(isolated_settings):
    text, _caps, _applied = app_module._caps_then_respell(
        "Cost 12.5 EUR e.g. here.", "en", False
    )
    assert "twelve point five euros" in text
    assert "for example" in text


# --- the setting ----------------------------------------------------------

def test_disabled_segments_keep_the_digits(isolated_settings, client):
    _write_settings(isolated_settings, {"normalize_enabled": False})
    r = client.post("/api/segments", json={"text": RAW, "lang": "sk"})
    assert r.status_code == 200, r.text
    joined = " ".join(r.json()["segments"])
    assert "12,5" in joined
    assert "2026-09-04" in joined


def test_disabled_speak_keeps_the_digits(isolated_settings, client, captured_synth):
    _write_settings(isolated_settings, {"normalize_enabled": False})
    r = client.post("/api/speak", json={"text": RAW, "lang": "sk"})
    assert r.status_code == 200, r.text
    assert "12,5" in captured_synth["text"]


def test_disabled_jobs_path_keeps_the_digits(isolated_settings):
    _write_settings(isolated_settings, {"normalize_enabled": False})
    text, _caps, _applied = app_module._caps_then_respell(RAW, "sk", False)
    assert "12,5" in text


def test_settings_round_trip(isolated_settings, client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    assert r.json()["normalize_enabled"] is True

    r = client.post("/api/settings", json={"normalize_enabled": False})
    assert r.status_code == 200
    assert r.json()["normalize_enabled"] is False

    r = client.get("/api/settings")
    assert r.json()["normalize_enabled"] is False
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))[
        "normalize_enabled"
    ] is False


@pytest.mark.parametrize(
    "raw, want",
    [
        (True, True), (False, False), (1, True), (0, False),
        ("true", True), ("false", False), ("True", True), ("FALSE", False),
        ("1", True), ("0", False), (None, True), ([], True),
    ],
)
def test_read_settings_coerces_bool(isolated_settings, raw, want):
    _write_settings(isolated_settings, {"normalize_enabled": raw})
    assert app_module.read_settings()["normalize_enabled"] is want


def test_toggle_is_in_the_shared_keys():
    """SHARED_KEYS drives what the clipboard hotkey sees; miss it and the
    checkbox silently does nothing on that path."""
    assert "normalize_enabled" in app_module.SHARED_KEYS
    assert "normalize_enabled" in app_module.SETTINGS_DEFAULTS
