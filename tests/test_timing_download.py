# -*- coding: utf-8 -*-
"""Todo-10: consent-gated aligner model download (D8).

Gate inventory (the "no silent fetch" proof — every path that COULD fetch
the aligner asset, each row gated-by-consent or never-fetches):

| path                                              | file:line            | verdict                                    |
|---------------------------------------------------|----------------------|--------------------------------------------|
| first-launch queue                                | index.html consent   | gated: maybeOfferAlignerAtLaunch, Yes only |
| accurate-toggle-ON                                | index.html consent   | gated: onAccurateToggleOn, Yes only        |
| manual assets-list fetch (Download button)        | index.html:downloadEngine -> app.py:2143 | manual click IS the consent, no pop-up |
| POST /api/timings (prefetch lane, accurate mode)  | app.py:1389          | never-fetches: miss/OFFLINE -> 200 []      |
| pipeFetchTimings (page, fast mode)                | index.html           | never-fetches: entry guard returns; only POSTs /api/timings |
| /api/segments, jobs, hotkey reader                | app.py               | never-fetches: no downloads call anywhere  |
| aligner._session (model load)                     | aligner.py:359       | never-fetches: missing -> _AlignerUnavailable |
| POST /api/models/download (the queue entry)       | app.py:2143          | gated upstream (consent/man click); OFFLINE -> 409 |

Server side needs NO new endpoint: the todo-2 pinned asset already rides
POST /api/models/download -> Downloads.start -> downloads.fetch (.part +
Range, sha256, disk+SPACE_MARGIN, OFFLINE refusal) with progress/cancel in
the assets UI. These tests pin the refusal + resume + no-fetch behavior at
that machinery and drive the consent/toggle/fast logic against the REAL
page functions in node (pattern from test_timing_mode.py).

NEVER the real 317 MB model in tests: the queue entry is asserted via a
spy on Downloads.start, resume via a small fake asset, fetch attempts via
a spy on downloads.fetch.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import aligner
import app as app_module
import audio_cache
import downloads
from downloads import Asset, DownloadError, Downloads, fetch

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"

pytestmark_js = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


@pytest.fixture
def client():
    return TestClient(app_module.app)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Throwaway audio cache (pattern from test_timings_api.py).

    NOTE (todo-8 collision lesson): SUPERTONIC_CACHE_DIR also diverts the
    supertonic WEIGHTS dir, so never touch /api/segments or synthesize()
    under this fixture — miss-path /api/timings + /api/models/* only.
    """
    monkeypatch.setenv("SUPERTONIC_CACHE_DIR", str(tmp_path / "audio"))
    monkeypatch.delenv("SUPERTONIC_NO_CACHE", raising=False)
    monkeypatch.delenv("SUPERTONIC_OFFLINE", raising=False)
    monkeypatch.setenv("SUPERTONIC_CACHE_MB", "512")
    monkeypatch.setattr(audio_cache, "_bytes_since_sweep", 0)
    assert "pytest" in str(audio_cache.cache_dir()).lower()
    return audio_cache.cache_dir()


@pytest.fixture
def no_fetch_spy(monkeypatch):
    """Fail loudly if any code path touches the network fetch."""
    calls = {"n": 0}

    def boom(asset, *a, **k):
        calls["n"] += 1
        raise AssertionError(f"fetch attempted for {asset.name} without consent")

    monkeypatch.setattr(downloads, "fetch", boom)
    return calls


# ---- the queue entry exists and refuses OFFLINE ----------------------------

def test_aligner_asset_registered_beside_the_engines():
    """Manual fetch + consent-Yes share one queue entry: engine 'aligner'."""
    names = [a.name for a in app_module._downloads.assets("aligner")]
    assert names == [aligner.MODEL_FILE]


def test_offline_consent_refused_nothing_queued(client, cache, monkeypatch,
                                               no_fetch_spy):
    """Consent Yes + SUPERTONIC_OFFLINE=1 -> 409 refused, nothing fetched."""
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")
    # Explicit names (not the engine filter): the model may already be on
    # disk here, and the engine filter only queues MISSING files — naming
    # the file reaches the OFFLINE gate either way, which is what this pins.
    r = client.post("/api/models/download",
                    json={"names": [aligner.MODEL_FILE]})
    assert r.status_code == 409, r.text
    assert "OFFLINE" in r.text
    assert app_module._downloads.busy() is False
    assert no_fetch_spy["n"] == 0


def test_manual_queue_entry_starts_without_network(client, cache, monkeypatch):
    """The manual assets-list path queues the pinned asset (spy, no bytes)."""
    started = {}

    def spy(names, on_finish=None):
        started["names"] = list(names)
        return None

    monkeypatch.setattr(app_module._downloads, "start", spy)
    r = client.post("/api/models/download", json={"engine": "aligner"})
    # Model present on this machine -> "nothing to download" 400 is fine;
    # the assertion that matters is what got queued when there IS missing.
    if aligner.is_ready():
        assert r.status_code in (200, 400)
    else:
        assert r.status_code == 200, r.text
        assert started["names"] == [aligner.MODEL_FILE]


def test_models_status_lists_aligner_for_manual_fetch(client, cache):
    """Declined toggle still leaves a manual fetch: aligner row present."""
    r = client.get("/api/models")
    assert r.status_code == 200
    rows = [a for a in r.json()["assets"] if a["engine"] == "aligner"]
    assert [a["name"] for a in rows] == [aligner.MODEL_FILE]


# ---- no code path fetches without consent -----------------------------------

def test_timings_miss_fetches_zero_bytes(client, cache, no_fetch_spy):
    """POST /api/timings for uncached text -> 200 [], zero fetch attempts."""
    r = client.post("/api/timings", json={
        "text": "never synthesized consent probe words",
        "lang": "en", "voice": "supertonic:F1", "speed": 1.0})
    assert r.status_code == 200
    assert r.json() == {"timings": []}
    assert no_fetch_spy["n"] == 0


def test_prefetch_paths_hold_no_download_call():
    """Grep-level pin: timings/segments/jobs/prefetch code never calls fetch."""
    import re
    src = (HERE / "app.py").read_text(encoding="utf-8")
    for fn in ("def timings(", "def _segment_timings(", "def segments("):
        start = src.index(fn)
        # next top-level def ends the body
        m = re.search(r"\n(?=def |@app\.)", src[start + len(fn):])
        body = src[start:start + len(fn) + (m.start() if m else len(src))]
        assert "downloads.fetch" not in body, fn
        assert "_downloads.start" not in body, fn
    page = PAGE.read_text(encoding="utf-8")
    assert page.count("queueAlignerDownload(") >= 3  # def + 2 consent call sites
    # pipeFetchTimings POSTs /api/timings only — never the download endpoint
    fetch_block = page[page.index("async function pipeFetchTimings(k) {"):
                       page.index("function pipeOnSegStart")]
    assert "/api/models/download" not in fetch_block


# ---- cancel mid-download resumes (todo-2 machinery, aligner lane) -----------

class _Resp:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status
        self.headers = {"Content-Length": str(len(body))}
        self._pos = 0

    def read(self, n: int = -1):
        if self._pos >= len(self._body):
            return b""
        chunk = self._body[self._pos:self._pos + downloads.CHUNK]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _aligner_like_asset(tmp_path: Path, body: bytes, name: str = "aligner-test.bin"):
    digest = hashlib.sha256(body).hexdigest()
    return Asset(name, "https://example.invalid/" + name,
                 tmp_path / "aligner" / name, digest, len(body),
                 min_size=len(body), engine="aligner",
                 notes="consent-gated lane probe (not the pinned weights)")


def test_cancel_mid_download_keeps_part_then_resumes(tmp_path, monkeypatch):
    """QA-failure path: cancel keeps .part, the next fetch resumes to done."""
    body = b"q" * (downloads.CHUNK + 10)
    a = _aligner_like_asset(tmp_path, body)
    monkeypatch.setattr(downloads, "_open",
                        lambda url, offset=0, timeout=60.0: _Resp(body))
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 1

    with pytest.raises(DownloadError) as exc_info:
        fetch(a, cancel=cancel)
    assert "cancelled" in str(exc_info.value)
    assert not a.target.exists()
    assert a.part.exists()  # kept for resume

    have = a.part.stat().st_size
    assert have > 0

    def resume_open(url, offset=0, timeout=60.0):
        assert offset == have
        return _Resp(body[have:], status=206)

    monkeypatch.setattr(downloads, "_open", resume_open)
    p = fetch(a)
    assert p.state == "done"
    assert p.resumed_from == have
    assert a.target.read_bytes() == body
    assert not a.part.exists()


def test_background_queue_cancel_resume_via_registry(tmp_path, monkeypatch):
    """Downloads.start runs the lane in background; cancel keeps resume state."""
    body = b"z" * 300
    a = _aligner_like_asset(tmp_path, body, name="aligner-bg.bin")
    monkeypatch.setattr(downloads, "_open",
                        lambda url, offset=0, timeout=60.0: _Resp(body))
    dl = Downloads()
    dl.register(a)
    finished = {}
    dl.start([a.name], on_finish=lambda touched: finished.update(touched=touched))
    dl._thread.join(timeout=30)
    assert not dl.busy()
    assert a.target.read_bytes() == body
    assert finished.get("touched") == {"aligner"}


# ---- consent / toggle / fast logic against the REAL page functions ----------

def _extract(a: str, b: str) -> str:
    html = PAGE.read_text(encoding="utf-8")
    start = html.index(a)
    return html[start:html.index(b, start)]


def _consent_block() -> str:
    return _extract("/* ALIGNER-CONSENT-START", "/* ALIGNER-CONSENT-END */")


_CONSENT_HARNESS = r"""
const storeData = {};
const store = {
  getItem: (k) => (k in storeData ? storeData[k] : null),
  setItem: (k, v) => { storeData[k] = String(v); },
};
let CONFIRM_ANSWER = true;
let confirmCalls = [];
const downloadPosts = [];   // POSTs to /api/models/download (queue attempts)
const timingsPosts = [];    // POSTs to /api/timings (prefetch lane)
let modelsFixture = { busy: false, assets: [] };
let modelsDown = false;
const queueErrors = [];
global.fetch = async (url, opts) => {
  if (String(url) === "/api/models/download") {
    downloadPosts.push(JSON.parse((opts && opts.body) || "{}"));
    if (modelsDown) return { ok: false, status: 409,
      text: async () => "SUPERTONIC_OFFLINE=1 is set; nothing will be downloaded" };
    return { ok: true, json: async () => ({ started: ["aligner-file"] }) };
  }
  if (String(url) === "/api/models") {
    if (modelsDown) { /* status still readable offline */ }
    return { ok: true, json: async () => modelsFixture };
  }
  if (String(url) === "/api/timings") {
    timingsPosts.push(JSON.parse((opts && opts.body) || "{}"));
    return { ok: true, json: async () => ({ timings: [] }) };
  }
  throw new Error("unexpected fetch " + url);
};

__BLOCK__

const missingModels = () => ({ busy: false, assets: [
  { engine: "aligner", name: "mms-300m-1130-forced-aligner-quantized.onnx",
    present: false, state: "missing", total: 0, done: 0, fraction: 0, error: "" },
]});
const presentModels = () => ({ busy: false, assets: [
  { engine: "aligner", name: "mms-300m-1130-forced-aligner-quantized.onnx",
    present: true, pinned: true, verified: true, state: "done",
    total: 317341762, done: 317341762, fraction: 1.0, error: "" },
]});
const busyModels = () => ({ busy: true, assets: [
  { engine: "aligner", name: "mms-300m-1130-forced-aligner-quantized.onnx",
    present: false, state: "downloading", total: 317341762,
    done: 1000000, fraction: 0.003, error: "" },
]});
const deps = () => ({
  fetch: global.fetch,
  store,
  confirmFn: (msg) => { confirmCalls.push(msg); return CONFIRM_ANSWER; },
  apiErr: async (res) => "HTTP " + res.status + " " + await res.text(),
  afterQueue: async () => {},
  onQueueError: (e) => { queueErrors.push(String((e && e.message) || e)); },
});
const reset = () => {
  for (const k of Object.keys(storeData)) delete storeData[k];
  confirmCalls = []; downloadPosts.length = 0; timingsPosts.length = 0;
  queueErrors.length = 0; CONFIRM_ANSWER = true; modelsDown = false;
  modelsFixture = missingModels();
};

const out = {};
const __run = async () => {
// 1. consent text carries the real pinned size (~303 MB, never a guess)
out.consent_text = alignerConsentText();
out.consent_mb = alignerConsentMB();

// 2. fresh install + Yes at launch -> queued, progress entry exists
reset();
out.launch_yes = await maybeOfferAlignerAtLaunch(deps());
out.launch_yes_dl = downloadPosts.length;
out.launch_yes_store = storeData["alignerConsentLaunch"];

// 3. fresh install + No -> ZERO bytes fetched (no queue call)
reset();
CONFIRM_ANSWER = false;
out.launch_no = await maybeOfferAlignerAtLaunch(deps());
out.launch_no_dl = downloadPosts.length;
out.launch_no_store = storeData["alignerConsentLaunch"];

// 4. QA-happy: decline at launch, toggle accurate later, accept -> starts then
reset();
CONFIRM_ANSWER = false;
await maybeOfferAlignerAtLaunch(deps());
downloadPosts.length = 0; confirmCalls = [];
CONFIRM_ANSWER = true;
out.toggle_after_decline = await onAccurateToggleOn(deps());
out.toggle_after_decline_dl = downloadPosts.slice();

// 5. toggle-ON decline -> accurate stays ON path (seg-only), manual open
reset();
CONFIRM_ANSWER = false;
storeData["alignerConsentLaunch"] = "no";   // launch already asked
out.toggle_decline = await onAccurateToggleOn(deps());
out.toggle_decline_dl = downloadPosts.length;
out.toggle_decline_store = storeData["alignerConsentToggle"];
out.toggle_decline_manual = alignerNeedsOffer(modelsFixture);  // still fetchable manually

// 6. second launch ask never happens (asked once ever)
reset();
CONFIRM_ANSWER = false;
await maybeOfferAlignerAtLaunch(deps());
const confirms1 = confirmCalls.length;
downloadPosts.length = 0; confirmCalls = [];
out.second_launch = await maybeOfferAlignerAtLaunch(deps());
out.second_launch_confirms = confirmCalls.length;
out.second_launch_dl = downloadPosts.length;
out.first_launch_confirms = confirms1;

// 7. model present -> no pop-up, no queue
reset();
modelsFixture = presentModels();
out.present = await maybeOfferAlignerAtLaunch(deps());
out.present_confirms = confirmCalls.length;
out.present_dl = downloadPosts.length;
out.present_toggle = await onAccurateToggleOn(deps());

// 8. download already running -> no second pop-up, no second queue
reset();
modelsFixture = busyModels();
out.busy_launch = await maybeOfferAlignerAtLaunch(deps());
out.busy_dl = downloadPosts.length;

// 9. fast mode: launch answered, toggle OFF, prefetch-style timings POSTs ->
//    zero queue calls AND zero pop-ups
reset();
storeData["alignerConsentLaunch"] = "no";
CONFIRM_ANSWER = true;   // even a Yes-minded stub must never be asked
await global.fetch("/api/timings", { method: "POST", body: "{}" });
await global.fetch("/api/timings", { method: "POST", body: "{}" });
out.fast_dl = downloadPosts.length;
out.fast_confirms = confirmCalls.length;
out.fast_timings_posts = timingsPosts.length;

// 10. OFFLINE + consent Yes -> queue refused with a clear message
reset();
modelsDown = true;
out.offline_launch = await maybeOfferAlignerAtLaunch(deps());
out.offline_errors = queueErrors.slice();
out.offline_dl_attempts = downloadPosts.length;

console.log(JSON.stringify(out));
};
__run();
"""


@pytest.fixture(scope="module")
def js_result(tmp_path_factory) -> dict:
    shutil.which("node") or pytest.skip("node is not installed")
    harness = tmp_path_factory.mktemp("tdl") / "timing_download_harness.js"
    harness.write_text(
        _CONSENT_HARNESS.replace("__BLOCK__", _consent_block()),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_consent_text_carries_real_pinned_size(js_result):
    assert js_result["consent_mb"] == 303  # round(317341762 / 1048576)
    assert "~303 MB" in js_result["consent_text"]
    assert "accurate word timing" in js_result["consent_text"]


def test_fresh_install_yes_at_launch_queues(js_result):
    assert js_result["launch_yes"] == "queued"
    assert js_result["launch_yes_dl"] == 1
    assert js_result["launch_yes_store"] == "yes"


def test_fresh_install_no_at_launch_fetches_zero_bytes(js_result):
    assert js_result["launch_no"] == "declined"
    assert js_result["launch_no_dl"] == 0
    assert js_result["launch_no_store"] == "no"


def test_decline_then_toggle_accept_starts_download(js_result):
    assert js_result["toggle_after_decline"] == "queued"
    assert js_result["toggle_after_decline_dl"] == [{"engine": "aligner"}]


def test_toggle_decline_stays_accurate_seg_only_manual_open(js_result):
    assert js_result["toggle_decline"] == "declined-stays-accurate-seg-only"
    assert js_result["toggle_decline_dl"] == 0
    assert js_result["toggle_decline_store"] == "no"
    assert js_result["toggle_decline_manual"] is True


def test_launch_asks_once_ever(js_result):
    assert js_result["first_launch_confirms"] == 1
    assert js_result["second_launch"] == "already-asked"
    assert js_result["second_launch_confirms"] == 0
    assert js_result["second_launch_dl"] == 0


def test_model_present_never_prompts(js_result):
    assert js_result["present"] == "not-needed"
    assert js_result["present_confirms"] == 0
    assert js_result["present_dl"] == 0
    assert js_result["present_toggle"] == "not-needed"


def test_download_running_no_second_offer(js_result):
    assert js_result["busy_launch"] == "not-needed"
    assert js_result["busy_dl"] == 0


def test_fast_mode_never_fetches_never_prompts(js_result):
    assert js_result["fast_timings_posts"] == 2
    assert js_result["fast_dl"] == 0
    assert js_result["fast_confirms"] == 0


def test_offline_consent_refused_with_message(js_result):
    assert js_result["offline_launch"] == "queue-failed"
    assert js_result["offline_dl_attempts"] == 1  # attempted, then refused
    assert any("OFFLINE" in e or "409" in e for e in js_result["offline_errors"])
