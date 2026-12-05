# -*- coding: utf-8 -*-
"""The guard that stops a live-server test writing another folder's word list.

`tests/test_pronunciation_api.py` is the only file here that drives a real
server instead of a TestClient, so it is the only one `preserve_user_state`
cannot cover: the fixture protects the files of *this* folder, and the server
writes the files of *its* folder. Those are different folders whenever the
suite runs from a git worktree while the app is up, and on 2026-09-11 that
overwrote the user's 23-word list - live file and `.bak` in the same second.

These tests live outside that file on purpose: its own `pytestmark` skips
everything in it, so a test of the guard placed there would never run.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))


def _module(monkeypatch, config_payload):
    """Import test_pronunciation_api with /api/config faked to `config_payload`.

    `None` stands for "nothing answers on 7860".
    """
    import httpx

    class _Resp:
        status_code = 200 if config_payload is not None else 500

        @staticmethod
        def json():
            return config_payload

    def fake_get(url, **kw):
        if config_payload is None:
            raise httpx.ConnectError("nothing there")
        return _Resp()

    monkeypatch.setattr(httpx, "get", fake_get)
    sys.modules.pop("test_pronunciation_api", None)
    return importlib.import_module("test_pronunciation_api")


def test_no_server_skips(monkeypatch):
    mod = _module(monkeypatch, None)
    assert "not running" in mod._SKIP


def test_a_server_serving_this_folder_runs(monkeypatch):
    mod = _module(monkeypatch, {"root": str(ROOT)})
    assert mod._SKIP == "", mod._SKIP


def test_a_server_serving_another_folder_skips(monkeypatch):
    """The worktree case: the app belongs to the main checkout, not to us."""
    mod = _module(monkeypatch, {"root": str(ROOT / "somewhere" / "else")})
    assert mod._SKIP != ""
    assert "pronunciation.json" in mod._SKIP


def test_a_server_too_old_to_report_its_root_skips(monkeypatch):
    """Refuse rather than hope: there is no way to tell whose folder it is."""
    mod = _module(monkeypatch, {"voices": []})
    assert "does not report its root" in mod._SKIP


def test_config_reports_the_root_the_server_writes():
    """The field the guard reads. Removing it re-opens the whole hole."""
    body = TestClient(app_module.app).get("/api/config").json()
    assert Path(body["root"]).resolve() == Path(app_module.HERE).resolve()


def test_the_guard_is_still_wired_into_the_skipif():
    src = (ROOT / "tests" / "test_pronunciation_api.py").read_text(encoding="utf-8")
    assert "_server_owns_this_checkout" in src or "_skip_reason" in src
    assert "pytestmark = pytest.mark.skipif(bool(_SKIP)" in src
