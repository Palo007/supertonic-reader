"""The page's Ctrl+Tab cycling order, executed for real by node.

The cycling lives in static/index.html, so a plain Python test cannot reach
it. This test extracts the real showTab() plus the whole Ctrl+Tab block,
runs them in node with DOM stubs, and drives the captured key listeners to
pin the MRU contract:

  * hops made while Ctrl is down are previews - tabMRU must not move;
  * the tab you land on is remembered only when Ctrl goes up;
  * a quick Ctrl+Tab then toggles between the landing tab and the tab the
    gesture started from (walk 1st -> 5th, then bounce 5th <-> 1st);
  * a stray Control keyup without a gesture reorders nothing;
  * a plain tab click is remembered immediately.

Skipped when node is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

START = "function showTab(name) {"
END = "} catch (e) { /* no SSE support"

PRELUDE = """\
// Harness: the real showTab() + Ctrl+Tab block extracted from
// static/index.html, driven with DOM stubs. Prints a JSON trace.
const listeners = {};
const document = { addEventListener: (type, fn) => { listeners[type] = fn; } };
const window = { addEventListener: (type, fn) => { listeners["win:" + type] = fn; } };
const $ = () => ({ classList: { toggle() {} }, onclick: null });
function refreshJobs() {}
function loadDict() {}
function loadVoices() {}
function stopModelsPoll() {}
function loadHistory() {}
const TABS = { quick: "Quick", long: "Long", dict: "Dict", voices: "Voices", history: "History" };
"""

DRIVER = """
function pressCtrl() { listeners.keydown({ key: "Control" }); }
function releaseCtrl() { listeners.keyup({ key: "Control" }); }
function tapTab() {
  listeners.keydown({ key: "Tab", ctrlKey: true, shiftKey: false,
                      altKey: false, metaKey: false, preventDefault() {} });
}
const out = [];
const snap = (name) => out.push([name, tabMRU.join(","), currentTab]);
snap("seed");
pressCtrl();
tapTab(); tapTab(); tapTab(); tapTab();  // walk: 1st -> 2nd -> 3rd -> 4th -> 5th (History last)
snap("walked");
releaseCtrl();                         // only now may recency move
snap("released");
tapTab(); releaseCtrl();               // quick toggle back to the 1st
snap("toggle1");
tapTab(); releaseCtrl();               // ... and forward again
snap("toggle2");
releaseCtrl();                         // stray keyup, no gesture
snap("stray");
showTab("dict");                       // plain click is immediate
snap("clicked");
console.log(JSON.stringify(out));
"""

EXPECTED = {
    "seed": ("quick,long,dict,voices,history", "quick"),
    "walked": ("quick,long,dict,voices,history", "history"),   # hops not persisted mid-gesture
    "released": ("history,quick,long,dict,voices", "history"),  # landing tab remembered on Ctrl up
    "toggle1": ("quick,history,long,dict,voices", "quick"),    # bounce back to the 1st
    "toggle2": ("history,quick,long,dict,voices", "history"),   # ... and forward again
    "stray": ("history,quick,long,dict,voices", "history"),     # a keyup alone reorders nothing
    "clicked": ("dict,history,quick,long,voices", "dict"),     # plain click is immediate
}


def _extract_block() -> str:
    html = PAGE.read_text(encoding="utf-8")
    start = html.index(START)
    catch = html.index(END)
    return html[start:html.index("\n", catch) + 1]


def test_ctrl_tab_mru_contract(tmp_path):
    harness = tmp_path / "tab_cycle_harness.js"
    harness.write_text(PRELUDE + _extract_block() + DRIVER, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    trace = json.loads(proc.stdout.strip().splitlines()[-1])
    for name, mru, at in trace:
        want_mru, want_at = EXPECTED[name]
        assert (mru, at) == (want_mru, want_at), (
            f"{name}: got mru={mru!r} at={at!r}, want mru={want_mru!r} at={want_at!r}"
        )
    assert set(EXPECTED) == {row[0] for row in trace}