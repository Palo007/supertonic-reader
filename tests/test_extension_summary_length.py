"""The popup's Summary length control saves to the app, not to the browser.

`setSummaryLength` in `extension/service-worker.js` posts to /api/settings, so
one change holds on every site and in the desktop app. The post must be a patch
(only the length keys), else it would overwrite speed, voice and the rest with
whatever the popup does not know. The function is lifted out of the worker and
run against a stub fetch; the worker's module body opens ports and alarms.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module

HERE = Path(__file__).resolve().parent.parent
WORKER = HERE / "extension" / "service-worker.js"

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

HARNESS = r"""
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const msg = JSON.parse(process.argv[3]);
const start = src.indexOf("async function setSummaryLength(");
const end = src.indexOf("\n}\n", start) + 3;
if (start < 0 || end < 3) { console.log("__RESULT__" + JSON.stringify({ error: "not found" })); process.exit(0); }
const posted = [];
const fn = new Function("fetchImpl",
  "const SETTINGS_URL = 'http://127.0.0.1:7860/api/settings';"
  + "const fetch = fetchImpl;" + src.slice(start, end) + "return setSummaryLength;"
)(async function (url, opts) { posted.push({ url, body: JSON.parse(opts.body) }); return { ok: true, status: 200 }; });
fn(msg).then((r) => console.log("__RESULT__" + JSON.stringify({ result: r, posted })));
"""


def _run(tmp_path, msg):
    h = tmp_path / "h.js"
    h.write_text(HARNESS, encoding="utf-8")
    out = subprocess.run(["node", str(h), str(WORKER), json.dumps(msg)],
                         capture_output=True, text=True, timeout=30).stdout
    return json.loads(out.split("__RESULT__", 1)[1])


@requires_node
def test_percent_posts_only_length_keys(tmp_path):
    r = _run(tmp_path, {"mode": "percent", "ratio": 0.3, "sentences": 7})
    assert r["result"]["ok"] is True
    assert r["posted"] == [{"url": "http://127.0.0.1:7860/api/settings",
                            "body": {"summarize_length_mode": "percent", "summarize_ratio": 0.3}}]


@requires_node
def test_fixed_posts_clamped_sentences(tmp_path):
    r = _run(tmp_path, {"mode": "fixed", "sentences": 40, "ratio": 0.3})
    assert r["posted"][0]["body"] == {"summarize_length_mode": "fixed", "summarize_sentences": 10}


@requires_node
def test_percent_is_clamped(tmp_path):
    r = _run(tmp_path, {"mode": "percent", "ratio": 0.9})
    assert r["posted"][0]["body"]["summarize_ratio"] == 0.5


def test_popup_patch_keeps_other_settings(tmp_path, monkeypatch):
    """What the worker posts must leave speed alone (the settings are global)."""
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    client = TestClient(app_module.app)
    assert client.post("/api/settings", json={"speed": 1.7}).status_code == 200
    assert client.post("/api/settings", json={"summarize_length_mode": "percent",
                                              "summarize_ratio": 0.3}).status_code == 200
    got = client.get("/api/settings").json()
    assert got["speed"] == 1.7
    assert got["summarize_length_mode"] == "percent"
    assert got["summarize_ratio"] == 0.3
