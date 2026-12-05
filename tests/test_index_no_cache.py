"""The page must be re-checked on every load, or an update stays invisible."""

from fastapi.testclient import TestClient

import app as app_module


def test_index_is_revalidated():
    r = TestClient(app_module.app).get("/")
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-cache"
