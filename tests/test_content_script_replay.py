"""The content script must not lose a match report while its port is down.

The painter in the MAIN world reports how many of the read's sentences it
found. That report is the ONLY thing that tells the desktop app the page is
highlighting, and the app reads "no report" as "this page cannot be
highlighted" and opens its own card (`speak_clipboard.py` `_watch_for_match`).

So a report dropped on the floor produces the one outcome the
"hide the card when a browser page is highlighting" setting exists to prevent:
the page highlights AND the card opens. `content.js` used to `return` on a
null port and the report was gone for good - Chrome terminates an idle service
worker, and the only re-kick is `visibilitychange`, which a BACKGROUND TAB
never fires, so the window is real and not short.

`extension/content.js` is loaded verbatim under node against a fake
`chrome`/`window`/`document`, and the fake port is disconnected on demand so
the window can be opened deliberately rather than waited for.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
SCRIPT = HERE / "extension" / "content.js"

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

HARNESS = r"""
const fs = require("fs");
const source = fs.readFileSync(process.argv[2], "utf8");
const scenario = process.argv[3];

const sentToWorker = [];
const toPainter = [];
const ports = [];
let connectThrows = 0;
let timers = [];

// Timers under our control: the reconnect backoff is real time, and a test
// must not sleep through it.
global.setTimeout = (fn) => { timers.push(fn); return timers.length; };
global.clearTimeout = () => {};
function flushTimers() {
  const due = timers;
  timers = [];
  due.forEach((fn) => fn());
}

function makePort() {
  const p = {
    onMessage: { addListener(fn) { p._msg = fn; } },
    onDisconnect: { addListener(fn) { p._disc = fn; } },
    postMessage(msg) { sentToWorker.push(JSON.parse(JSON.stringify(msg))); },
  };
  ports.push(p);
  return p;
}

global.window = {
  location: { origin: "https://example.test", href: "https://example.test/a" },
  addEventListener(type, fn) { if (type === "message") global.__onMessage = fn; },
  postMessage(data) { toPainter.push(data); },
};
global.document = { addEventListener() {}, visibilityState: "visible" };
global.location = global.window.location;
global.chrome = {
  runtime: {
    id: "test-extension",   // a live extension; an orphaned copy has none
    lastError: undefined,
    connect() {
      if (connectThrows > 0) { connectThrows -= 1; throw new Error("no receiving end"); }
      return makePort();
    },
  },
};

if (scenario === "connect-throws") connectThrows = 1;   // before the script runs
new Function(source)();

function fireMatch(matched, segments, session) {
  global.__onMessage({
    source: global.window,
    data: { __supertonic: "match", segments: segments, matched: matched,
            url: "https://example.test/a", session: session },
  });
}
function killPort() { ports[ports.length - 1]._disc(); }
function out(result) { console.log("__RESULT__" + JSON.stringify(result)); }

if (scenario === "up") {
  fireMatch(4, 9);
  out({ sends: sentToWorker.length,
        type: sentToWorker[0] && sentToWorker[0].type,
        matched: sentToWorker[0] && sentToWorker[0].matched });
} else if (scenario === "replay") {
  killPort();
  fireMatch(6, 9);
  const heldWhileDown = sentToWorker.length;
  flushTimers();
  out({ heldWhileDown: heldWhileDown,
        sends: sentToWorker.length,
        type: sentToWorker[0] && sentToWorker[0].type,
        matched: sentToWorker[0] && sentToWorker[0].matched });
} else if (scenario === "last-wins") {
  killPort();
  fireMatch(2, 9);
  fireMatch(7, 9);
  flushTimers();
  out({ sends: sentToWorker.length,
        matched: sentToWorker[0] && sentToWorker[0].matched });
} else if (scenario === "connect-throws") {
  fireMatch(5, 9);
  const heldWhileDown = sentToWorker.length;
  flushTimers();
  out({ heldWhileDown: heldWhileDown,
        sends: sentToWorker.length,
        matched: sentToWorker[0] && sentToWorker[0].matched });
} else if (scenario === "replay-once") {
  killPort();
  fireMatch(3, 9);
  flushTimers();
  const afterFirst = sentToWorker.length;
  killPort();
  fireMatch(8, 9);
  flushTimers();
  out({ afterFirst: afterFirst, sends: sentToWorker.length,
        last: sentToWorker[sentToWorker.length - 1].matched });
} else if (scenario === "stamp") {
  fireMatch(4, 9, "s-42");
  out({ session: sentToWorker[0].session });
} else if (scenario === "stamp-junk") {
  fireMatch(4, 9, 7);
  out({ session: sentToWorker[0].session, kind: typeof sentToWorker[0].session });
} else if (scenario === "replay-stamped") {
  killPort();
  fireMatch(6, 9, "s-42");
  flushTimers();
  out({ sends: sentToWorker.length, session: sentToWorker[0].session });
} else {
  out({ error: "unknown scenario: " + scenario });
}
"""


def _run(scenario: str, tmp_path: Path) -> dict:
    harness = tmp_path / f"content_harness_{scenario}.js"
    harness.write_text(HARNESS, encoding="utf-8")
    done = subprocess.run(
        [shutil.which("node"), str(harness), str(SCRIPT), scenario],
        capture_output=True, text=True, timeout=30,
    )
    assert done.returncode == 0, f"node failed: {done.stderr}"
    line = next(l for l in done.stdout.splitlines() if l.startswith("__RESULT__"))
    return json.loads(line[len("__RESULT__"):])


def test_the_script_still_refuses_anything_it_cannot_see():
    """The trust checks the painter channel depends on must survive the fix.

    A page can post to its own window, so the marker, the shape and the
    source are all checked before a report is believed. Buffering a report
    must not become a way to smuggle one in.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    assert 'data.__supertonic !== "match"' in src
    assert "event.source !== window" in src
    assert 'typeof data.segments !== "number"' in src
    assert 'typeof data.matched !== "number"' in src


def test_only_a_match_report_is_held_for_replay():
    """The held slot is for match reports, not for every message.

    `sendToWorker` is reached from the match listener alone today, so this is
    the guard on the next caller: a different message type must not be able to
    sit in a slot that is replayed to the worker.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    assert 'if (msg && msg.type === "lastMatch") pendingMatch = msg;' in src


def test_the_flush_happens_when_the_port_comes_back():
    """The replay has to be wired into the reconnect, or the slot just fills.

    A `pendingMatch` that is never drained is the same bug wearing a
    different hat: the report is still lost, only later.
    """
    src = SCRIPT.read_text(encoding="utf-8")
    body = src[src.index("function connectPort()"):]
    assert "flushPending();" in body.split("function scheduleReconnect")[0]


@requires_node
def test_a_report_goes_straight_out_when_the_port_is_up(tmp_path):
    """The normal case must not change: no buffering, no delay, no extra copy."""
    got = _run("up", tmp_path)
    assert got == {"sends": 1, "type": "lastMatch", "matched": 4}


@requires_node
def test_a_report_made_while_the_port_is_down_is_not_lost(tmp_path):
    """The regression this file exists for.

    The port dies with the service worker. The painter still reports. That
    report used to be dropped on the floor, the app read "no report", and
    opened the card over a page that was highlighting perfectly well.
    """
    got = _run("replay", tmp_path)
    assert got["heldWhileDown"] == 0, "sent on a port that was down"
    assert got["sends"] == 1, "the report was lost instead of replayed"
    assert got["type"] == "lastMatch"
    assert got["matched"] == 6, "the wrong report came back"


@requires_node
def test_a_port_that_never_opened_still_delivers_the_report(tmp_path):
    """The window opens before the first connection too, not only after one.

    `chrome.runtime.connect` throwing is the ordinary state of a content
    script whose worker has not woken yet, and it leaves the same gap.
    """
    got = _run("connect-throws", tmp_path)
    assert got["heldWhileDown"] == 0
    assert got["sends"] == 1
    assert got["matched"] == 5


@requires_node
def test_the_held_slot_is_one_report_and_the_newest_wins(tmp_path):
    """One slot, latest wins - and that is not a compromise.

    `reportMatch` in the worker only posts when `matched` IMPROVES for the
    session, so a queue of older counts would be discarded there anyway. What
    must not happen is two reports arriving for one read, or a stale count
    arriving after a newer one.
    """
    got = _run("last-wins", tmp_path)
    assert got["sends"] == 1, "the slot queued instead of replacing"
    assert got["matched"] == 7, "a superseded count was replayed"


@requires_node
def test_each_reconnect_replays_only_its_own_window(tmp_path):
    """Drained, not sticky: the second window must not re-send the first.

    This is the ordering bug a naive fix walks into. Clearing the slot after
    the send would let a throwing `postMessage` replay it forever; clearing
    it before is what makes one report mean one delivery.
    """
    got = _run("replay-once", tmp_path)
    assert got["afterFirst"] == 1
    assert got["sends"] == 2, "one window produced more than one delivery"
    assert got["last"] == 8


@requires_node
def test_the_report_carries_the_session_it_was_made_for(tmp_path):
    """The stamp has to survive the hop, or the worker cannot filter anything.

    A report that arrives with the session blanked cannot be told apart from a
    report the page made up, so the staleness check in the worker would have
    nothing to compare and every held report would pass.
    """
    assert _run("stamp", tmp_path) == {"session": "s-42"}


@requires_node
def test_a_session_that_is_not_a_string_arrives_as_null(tmp_path):
    """The page can post anything to itself, so the stamp is not trusted.

    A number or an object claiming to be a session must not travel as one: the
    worker compares by equality, and a non-string would never equal the real id,
    so accepting it would turn a page's claim into a silent drop instead.
    Null is the honest value - it says "unstamped, cannot disprove".
    """
    got = _run("stamp-junk", tmp_path)
    assert got["session"] is None
    assert got["kind"] == "object"      # JSON null, not the string "null"


@requires_node
def test_a_held_report_keeps_its_session_through_the_replay(tmp_path):
    """The whole point: a report held across a session boundary is identifiable.

    This is the case the stamp exists for. The report is made while the port is
    down, so it is held; by the time the port returns a different read may have
    started. Carrying the session is what lets the worker refuse it instead of
    posting it as the new read's own.
    """
    got = _run("replay-stamped", tmp_path)
    assert got["sends"] == 1
    assert got["session"] == "s-42", "the held report lost its session"
