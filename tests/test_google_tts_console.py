# -*- coding: utf-8 -*-
"""Google voices: the project setting and the Console links in Settings.

`app.SETTINGS_PATH` points at a tmp file, so the real clipboard.json (which
holds the real key) is never touched. webbrowser.open is replaced, so no
browser window opens.
"""

from __future__ import annotations

import webbrowser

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


@pytest.fixture
def opened(monkeypatch):
    urls: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: urls.append(url) or True)
    return urls


@pytest.mark.parametrize("raw, kept", [
    ("tts-free-261023", "tts-free-261023"),
    ("  TTS-Free-261023 ", "tts-free-261023"),
    ("", ""),
    ("1starts-with-digit", ""),
    ("ends-with-dash-", ""),
    ("short", ""),
    ("x" * 31, ""),
    ("evil?x=1&project=y", ""),
    (None, ""),
])
def test_project_id_is_checked(raw, kept):
    assert app_module._gcloud_project_id(raw) == kept


def test_project_round_trips_through_settings(isolated_settings, client):
    r = client.post("/api/settings", json={"gcloud_tts_project": "tts-free-261023"})
    assert r.status_code == 200
    assert client.get("/api/settings").json()["gcloud_tts_project"] == "tts-free-261023"
    assert client.get("/api/google-tts/usage").json().get("project") == "tts-free-261023"


def test_a_bad_project_is_stored_empty(isolated_settings, client):
    client.post("/api/settings", json={"gcloud_tts_project": "not a project!"})
    assert client.get("/api/settings").json()["gcloud_tts_project"] == ""


@pytest.mark.parametrize("page, start", [
    ("billing", "https://console.cloud.google.com/billing/reports"),
    ("traffic", "https://console.cloud.google.com/apis/api/texttospeech.googleapis.com/metrics"),
])
def test_console_link_opens_the_project_page(isolated_settings, client, opened, page, start):
    client.post("/api/settings", json={"gcloud_tts_project": "tts-free-261023"})
    r = client.post(f"/api/google-tts/console/{page}")
    assert r.status_code == 200
    assert opened == [start + "?project=tts-free-261023"]


def test_console_link_without_project_has_no_query(isolated_settings, client, opened):
    client.post("/api/google-tts/console/billing")
    assert opened == ["https://console.cloud.google.com/billing/reports"]


def test_unknown_page_opens_nothing(isolated_settings, client, opened):
    r = client.post("/api/google-tts/console/https:%2F%2Fevil.example")
    assert r.status_code == 404
    assert opened == []


@pytest.mark.parametrize("headers", [
    {"sec-fetch-site": "cross-site"},
    {"origin": "https://evil.example"},
])
def test_console_link_refuses_other_sites(isolated_settings, client, opened, headers):
    """Any web site can POST to 127.0.0.1; it must not open desktop windows."""
    r = client.post("/api/google-tts/console/billing", headers=headers)
    assert r.status_code == 403
    assert opened == []


def test_console_link_accepts_the_app_page(isolated_settings, client, opened):
    r = client.post("/api/google-tts/console/billing", headers={
        "sec-fetch-site": "same-origin", "origin": "http://127.0.0.1:7860"})
    assert r.status_code == 200
    assert len(opened) == 1
