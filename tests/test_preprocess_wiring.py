"""Wiring tests: preprocess filter inside the app.py pipeline + settings.

Uses FastAPI TestClient with `app.SETTINGS_PATH` monkeypatched to a tmp file,
so the real clipboard.json is never touched.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module

NOISY = "- **Done.** See `app.py:298` at C:\\src\\app.py"


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """Point app.SETTINGS_PATH at a tmp file; yields the tmp path."""
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _write_settings(path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_segments_filters_markdown_by_default(isolated_settings, client):
    r = client.post("/api/segments", json={"text": NOISY, "lang": "en"})
    assert r.status_code == 200, r.text
    joined = " ".join(r.json()["segments"])
    assert "Done" in joined
    assert "app.py" in joined
    assert "*" not in joined
    assert "`" not in joined


def test_segments_returns_one_lang_per_segment(isolated_settings, client):
    text = "This is English. Toto je po slovensky. This is English again."
    r = client.post("/api/segments", json={"text": text, "lang": "auto"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["langs"]) == len(body["segments"])


def test_speak_bypass_still_filters(isolated_settings, client, monkeypatch):
    """bypass_respelling skips caps/respell but must NOT skip preprocess."""
    captured: dict = {}

    def _fake_synth(text, voice, lang, total_steps, speed, role="job", **_kw):
        captured["text"] = text
        return np.zeros(4410, dtype="float32"), 0.1, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", _fake_synth)
    r = client.post(
        "/api/speak",
        json={"text": NOISY, "lang": "en", "bypass_respelling": True},
    )
    assert r.status_code == 200, r.text
    assert "Done" in captured["text"]
    assert "app.py" in captured["text"]
    assert "*" not in captured["text"]
    assert "`" not in captured["text"]


def test_disabled_segments_pass_markers_through(isolated_settings, client):
    _write_settings(isolated_settings, {"preprocess_enabled": False})
    r = client.post("/api/segments", json={"text": NOISY, "lang": "en"})
    assert r.status_code == 200, r.text
    joined = " ".join(r.json()["segments"])
    assert "**" in joined
    assert "`" in joined


def test_disabled_speak_passes_markers_through(
    isolated_settings, client, monkeypatch
):
    _write_settings(isolated_settings, {"preprocess_enabled": False})
    captured: dict = {}

    def _fake_synth(text, voice, lang, total_steps, speed, role="job", **_kw):
        captured["text"] = text
        return np.zeros(4410, dtype="float32"), 0.1, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", _fake_synth)
    r = client.post(
        "/api/speak",
        json={"text": NOISY, "lang": "en", "bypass_respelling": True},
    )
    assert r.status_code == 200, r.text
    assert "**" in captured["text"]
    assert "`" in captured["text"]


def test_settings_round_trip(isolated_settings, client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    assert r.json()["preprocess_enabled"] is True

    r = client.post("/api/settings", json={"preprocess_enabled": False})
    assert r.status_code == 200
    assert r.json()["preprocess_enabled"] is False

    r = client.get("/api/settings")
    assert r.status_code == 200
    assert r.json()["preprocess_enabled"] is False
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))[
        "preprocess_enabled"
    ] is False


@pytest.mark.parametrize(
    "raw, want",
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("true", True),
        ("false", False),
        ("True", True),
        ("FALSE", False),
        ("1", True),
        ("0", False),
        (None, True),
    ],
)
def test_read_settings_coerces_bool(isolated_settings, raw, want):
    _write_settings(isolated_settings, {"preprocess_enabled": raw})
    assert app_module.read_settings()["preprocess_enabled"] is want
