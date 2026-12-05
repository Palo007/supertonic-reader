# -*- coding: utf-8 -*-
"""POST /api/shutdown - tray Quit must kill the Python server too.

Neutralino's `app.exit()` only tears down the window process. Under run.bat
the FastAPI server is a sibling of the shell, so Quit used to leave uvicorn
(and, via run.bat's CLIP_PID cleanup that never ran, the clipboard reader)
alive with no UI. The shell now POSTs this endpoint before exiting.

`_schedule_process_exit` is monkeypatched so the test process never dies.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app as app_module


@pytest.fixture
def client(monkeypatch):
    calls = []
    monkeypatch.setattr(app_module, "_schedule_process_exit",
                        lambda delay=0.25: calls.append(delay))
    c = TestClient(app_module.app)
    c.shutdown_calls = calls
    return c


def test_shutdown_returns_ok_and_schedules_exit(client):
    r = client.post("/api/shutdown")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert client.shutdown_calls, "exit was not scheduled"


def test_shutdown_is_post_only(client):
    assert client.get("/api/shutdown").status_code == 405
