"""After an extension reload, a page must run ONE painter, not two.

Chrome gives an extension's content scripts only to pages loaded after it
starts. `injectIntoOpenTabs` in `extension/service-worker.js` therefore hands
the current scripts to tabs that were already open - and Chrome never unloads
the MAIN-world `paint.js` that was there before. Without a hand-over both
painters answer every event: two match reports, two word timers fighting over
one highlight. `paint.js` announces itself as it loads and an older painter
that hears it stands down. This file loads the painter twice into one fake
window and counts who answers.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
EXT = HERE / "extension"

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const ext = process.argv[2];
const loads = Number(process.argv[3]);

const listeners = [];
const queue = [];
const reports = [];
const win = {
  location: { origin: "https://example.test", href: "https://example.test/a" },
  addEventListener(type, fn) { if (type === "message") listeners.push(fn); },
  removeEventListener(type, fn) {
    const i = listeners.indexOf(fn);
    if (i >= 0) listeners.splice(i, 1);
  },
  postMessage(data) { queue.push(data); },
  getSelection() { return null; },
};
const ctx = {
  window: win, location: win.location, console, Date, Math, setTimeout, clearTimeout, setInterval, clearInterval,
  CSS: { highlights: new Map() },
  Highlight: class { constructor(...r) { this.r = r; } },
  document: { addEventListener() {} },
};
win.window = win;
vm.createContext(ctx);
function drain() {
  while (queue.length) {
    const data = queue.shift();
    if (data && data.__supertonic === "match") reports.push(data);
    for (const fn of listeners.slice()) fn({ source: win, data });
  }
}
for (let n = 0; n < loads; n++) {
  for (const f of ["match.js", "word-estimate.js", "paint.js"]) {
    vm.runInContext(fs.readFileSync(ext + "/" + f, "utf8"), ctx, { filename: f });
  }
  drain();
}
win.postMessage({ __supertonic: "event",
  payload: { event: "start", session: "s1", segments: ["One.", "Two."] } });
drain();
console.log(JSON.stringify({ listeners: listeners.length, reports: reports.length }));
"""


def _run(tmp_path: Path, loads: int) -> dict:
    script = tmp_path / "harness.js"
    script.write_text(HARNESS, encoding="utf-8")
    out = subprocess.run(["node", str(script), str(EXT), str(loads)],
                         capture_output=True, text=True, timeout=30, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


@requires_node
def test_one_painter_answers_one_report(tmp_path):
    assert _run(tmp_path, 1) == {"listeners": 1, "reports": 1}


@requires_node
def test_a_second_painter_retires_the_first(tmp_path):
    # Injected after a reload: still exactly one painter and one report.
    assert _run(tmp_path, 2) == {"listeners": 1, "reports": 1}


@requires_node
def test_three_loads_still_leave_one(tmp_path):
    assert _run(tmp_path, 3) == {"listeners": 1, "reports": 1}
