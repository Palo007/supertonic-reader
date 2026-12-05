# -*- coding: utf-8 -*-
"""Todo-9: fast/accurate word-timing mode switch (D6/D7).

Server side is the settings trio ONLY: `word_timing_accurate` in SHARED_KEYS,
SETTINGS_DEFAULTS (False), and the Settings model — so GET/POST /api/settings
round-trips it and a fresh settings file defaults to fast (False). The server
never estimates; accurate-lane behavior is untouched.

Uses FastAPI TestClient with `app.SETTINGS_PATH` monkeypatched to a tmp file,
so the real clipboard.json is never touched (pattern from
tests/test_normalize_wiring.py).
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
PAGE = HERE / "static" / "index.html"

pytestmark_js = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _write_settings(path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_flag_is_in_the_shared_keys():
    """SHARED_KEYS drives GET/POST shape; miss it and the toggle persists nowhere."""
    assert "word_timing_accurate" in app_module.SHARED_KEYS
    assert app_module.SETTINGS_DEFAULTS["word_timing_accurate"] is False


def test_settings_default_is_fast_off(isolated_settings, client):
    """Fresh settings file -> GET reports word_timing_accurate False (fast)."""
    r = client.get("/api/settings")
    assert r.status_code == 200, r.text
    assert r.json()["word_timing_accurate"] is False


def test_settings_round_trip_persist_true(isolated_settings, client):
    r = client.post("/api/settings", json={"word_timing_accurate": True})
    assert r.status_code == 200, r.text
    assert r.json()["word_timing_accurate"] is True

    r = client.get("/api/settings")
    assert r.json()["word_timing_accurate"] is True
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))[
        "word_timing_accurate"
    ] is True

    r = client.post("/api/settings", json={"word_timing_accurate": False})
    assert r.status_code == 200, r.text
    assert r.json()["word_timing_accurate"] is False
    assert client.get("/api/settings").json()["word_timing_accurate"] is False


def test_unknown_field_does_not_break_settings(isolated_settings, client):
    """A POST carrying an unknown field stays 200 and still persists the flag."""
    r = client.post(
        "/api/settings",
        json={"word_timing_accurate": True, "no_such_flag_xyz": 1},
    )
    assert r.status_code == 200, r.text
    assert client.get("/api/settings").json()["word_timing_accurate"] is True


# --- fast estimate, run by node against the REAL page functions -------------
#
# The harness slices `timingMode`/`isAccurateTiming`/`pipeEstimateTimings` +
# `displayWordsOf`, `measuredSegDur`, `pipeSplice` and `pipeFetchTimings` out
# of static/index.html (pattern from tests/test_word_map_js.py) and drives
# them with stubbed $, AUD, GlobalClock and fetch.

def _extract(a: str, b: str) -> str:
    html = PAGE.read_text(encoding="utf-8")
    start = html.index(a)
    return html[start:html.index(b, start)]


def _estimate_block() -> str:
    estimation = _extract("function timingMode(i) {",
                          "/* ROW INDEX IS NOT SPAN INDEX")
    measured = _extract("function measuredSegDur(i) {",
                        "function rebuildGlobalClock")
    splice = _extract("function pipeSplice(winStart, arr) {",
                      "function pipeSegError")
    fetch = _extract("async function pipeFetchTimings(k) {",
                     "function pipeOnSegStart")
    words = _extract("const DISPLAY_WORD_RE",
                     "function segWordMap")
    return "\n".join((estimation, measured, splice, fetch, words))


_HARNESS = r"""
let CHECKED = false;   // live wordTimingAccurate checkbox state (the mode)
global.$ = (id) => {
  if (id === "wordTimingAccurate") return { get checked() { return CHECKED; } };
  if (id === "lang") return { value: "en" };
  if (id === "voice") return { value: "supertonic:F1" };
  if (id === "steps") return { value: "8" };
  if (id === "speed") return { value: "1.0" };
  if (id === "err") return { textContent: "" };
  return { value: "" };
};
const PIPE_N = 10;
const P = { segs: [], displays: [], timings: [], blobs: [], failed: [],
            run: 1, pipeGen: 1, wmap: {}, pipeLog: [] };
global.P = P;
const AUD = [];
const GlobalClock = { spliceSeq: 0 };
const rebuilds = [];
function rebuildClock(reason) { rebuilds.push(String(reason)); }
let FLIP_ON_FETCH = false;
global.fetch = async () => ({ ok: true, json: async () => {
  if (FLIP_ON_FETCH) CHECKED = false;   // flip to fast while the fetch is in flight
  return { timings: [{ w: "hi", start: 0, end: 0.5 }] };
} });

__BLOCK__

const out = {};
const reset = () => {
  P.segs = []; P.displays = []; P.timings = []; P.blobs = []; P.failed = [];
  P.langs = []; P.voices = []; P.pipeLog = []; P.run = 1; P.pipeGen = 1;
  AUD.length = 0; rebuilds.length = 0; CHECKED = false; FLIP_ON_FETCH = false;
};
const aud = (seg, duration) => AUD.push({ dataset: { seg: String(seg) }, duration });

// 1. fast estimate shape: uniform split, monotonic, spans the measured duration
reset();
P.segs = ["Hello brave world"]; P.displays = ["Hello brave world"];
P.timings = []; P.blobs = [{}]; P.failed = [false];
aud(0, 2.0);
out.fast_n = pipeEstimateTimings(0);
out.fast_rows = P.timings[0];
out.fast_mode = timingMode(0);
out.fast_rebuilds = rebuilds.slice();

// 2. unknown duration -> seg-only, no throw
reset();
P.segs = ["Hello brave world"]; P.displays = ["Hello brave world"];
P.timings = [];
out.unknown_n = pipeEstimateTimings(0);
out.unknown_rows = P.timings[0] || [];
out.unknown_mode = timingMode(0);

// 3. zero duration -> seg-only, no throw, no division by zero
reset();
P.segs = ["Hello brave world"]; P.displays = ["Hello brave world"];
P.timings = [];
aud(0, 0);
out.zero_n = pipeEstimateTimings(0);
out.zero_rows = P.timings[0] || [];

// 4. accurate mode: the estimate builder never runs
reset();
CHECKED = true;
P.segs = ["Hello brave world"]; P.displays = ["Hello brave world"];
P.timings = [];
aud(0, 2.0);
out.accurate_n = pipeEstimateTimings(0);
out.accurate_rows = P.timings[0] || [];

// 5. flip mid-play: playing segment untouched, next follows the new mode
reset();
P.segs = ["first segment here", "second segment here"];
P.displays = ["first segment here", "second segment here"];
const serverRows = [{ w: "first", start: 0, end: 0.4 },
                    { w: "segment", start: 0.4, end: 0.8 },
                    { w: "here", start: 0.8, end: 1.2 }];
P.timings = [serverRows];
CHECKED = false;   // flipped to fast while segment 0 plays
aud(0, 1.2); aud(1, 1.5);
out.flip_playing_n = pipeEstimateTimings(0);
out.flip_playing_untouched = JSON.stringify(P.timings[0]) === JSON.stringify(serverRows);
out.flip_next_n = pipeEstimateTimings(1);
out.flip_next_mode = timingMode(1);

// 6. stale fetch dropped after a flip to fast (mode re-checked at splice time)
reset();
CHECKED = true; FLIP_ON_FETCH = true;
P.segs = ["hello world"]; P.displays = ["hello world"];
P.timings = []; P.blobs = [{}]; P.failed = [false];
P.langs = ["en"]; P.voices = ["supertonic:F1"];
await pipeFetchTimings(0);
out.flipdrop_rows = P.timings[0] || [];
out.flipdrop_mode = CHECKED ? "word-stale" : "seg";

// 7. accurate fetch still lands (no flip): the todos 6-8 lane is unchanged
reset();
CHECKED = true; FLIP_ON_FETCH = false;
P.segs = ["hello world"]; P.displays = ["hello world"];
P.timings = []; P.blobs = [{}]; P.failed = [false];
P.langs = ["en"]; P.voices = ["supertonic:F1"];
await pipeFetchTimings(0);
out.accfetch_rows = P.timings[0] || [];

// 8. fast fetch never fires (guarded at entry): no rows, no fetch observable
reset();
CHECKED = false;
P.segs = ["hello world"]; P.displays = ["hello world"];
P.timings = []; P.blobs = [{}]; P.failed = [false];
P.langs = ["en"]; P.voices = ["supertonic:F1"];
await pipeFetchTimings(0);
out.fastfetch_rows = P.timings[0] || [];
out.fastfetch_log = P.pipeLog.slice();

console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def js_result(tmp_path_factory) -> dict:
    shutil.which("node") or pytest.skip("node is not installed")
    harness = tmp_path_factory.mktemp("tmode") / "timing_mode_harness.js"
    src = _HARNESS.replace("__BLOCK__", _estimate_block())
    # top-level await needs a module wrapper for pipeFetchTimings cases
    harness.write_text(
        src.replace("await pipeFetchTimings",
                    "await pipeFetchTimings").replace(
            "const out = {};",
            "const __run = async () => {\nconst out = {};"),
        encoding="utf-8",
    )
    text = harness.read_text(encoding="utf-8")
    text = text.replace("console.log(JSON.stringify(out));",
                        "console.log(JSON.stringify(out));\n};\n__run();")
    harness.write_text(text, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_fast_estimate_shape(js_result):
    assert js_result["fast_n"] == 3
    rows = js_result["fast_rows"]
    assert [r["w"] for r in rows] == ["Hello", "brave", "world"]
    assert rows[0]["start"] == 0
    assert rows[-1]["end"] == 2.0
    for a, b in zip(rows, rows[1:]):
        assert a["end"] == b["start"]  # tiles the duration, no gaps
        assert a["start"] < a["end"]
    assert all(set(r) == {"w", "start", "end"} for r in rows)
    assert js_result["fast_mode"] == "word"  # timingMode stays "word"
    assert js_result["fast_rebuilds"] == ["splice"]


def test_unknown_duration_stays_seg_only(js_result):
    assert js_result["unknown_n"] == 0
    assert js_result["unknown_rows"] == []
    assert js_result["unknown_mode"] == "seg"


def test_zero_duration_no_throw_no_division(js_result):
    assert js_result["zero_n"] == 0
    assert js_result["zero_rows"] == []


def test_accurate_mode_never_estimates(js_result):
    assert js_result["accurate_n"] == 0
    assert js_result["accurate_rows"] == []


def test_flip_mid_play_untouched_then_next_follows(js_result):
    assert js_result["flip_playing_n"] == 0
    assert js_result["flip_playing_untouched"] is True
    assert js_result["flip_next_n"] == 3
    assert js_result["flip_next_mode"] == "word"


def test_stale_fetch_dropped_after_flip_to_fast(js_result):
    assert js_result["flipdrop_rows"] == []
    assert js_result["flipdrop_mode"] == "seg"


def test_accurate_fetch_lane_unchanged(js_result):
    assert js_result["accfetch_rows"] == [
        {"w": "hi", "start": 0, "end": 0.5}]


def test_fast_fetch_never_fires(js_result):
    assert js_result["fastfetch_rows"] == []
    assert js_result["fastfetch_log"] == []
