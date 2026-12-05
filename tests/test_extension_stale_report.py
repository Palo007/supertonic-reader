"""A match report stamped for a finished read must not suppress the next one.

`reportMatch` in `extension/service-worker.js` posts "this page found N of the
read's sentences" to the desktop app, and the app reads that as permission to
keep its own reading card closed. It is the only thing standing between a
highlighted page and a second cursor drawn over it.

The worker attributes a report to `lastStart.session` - the read it believes is
running. A report that arrives from a DIFFERENT read would therefore be posted
under the current session's name, and the app would take it as proof that the
current read is being highlighted when it is not. The card would stay closed for
a read that needs it.

The route to that is mundane. `content.js` holds a report when its port is down
(see `test_content_script_replay.py`), and a held report is replayed whenever
the port comes back - which may be after the read it was made for has finished
and the next one has started. The painter now stamps each report with the
session it was watching, and this file checks that the worker honours the stamp
instead of overwriting it with whatever read happens to be current.

The function is lifted out of the file and run against stubs rather than the
whole worker: the worker's module body registers alarms, opens ports and starts
an SSE loop, none of which is what is under test here.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
WORKER = (HERE / "extension" / "service-worker.js").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

HARNESS = r"""
const fs = require("fs");
// Normalised before any slicing: git checks this tree out with CRLF on
// Windows, and a marker written as "\n}\n" then matches nothing and extracts
// an empty string - which fails every case for a reason that has nothing to do
// with the code. A line-ending-blind marker reports a green run that says
// nothing, which is worse than a red one.
const src = fs.readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const scenario = process.argv[3];

const start = src.indexOf("async function reportMatch(");
if (start < 0) { console.log("__RESULT__" + JSON.stringify({ error: "reportMatch not found" })); process.exit(0); }
const end = src.indexOf("\n}\n", start) + 3;
const fn = src.slice(start, end);
if (!/async function reportMatch\(/.test(fn)) {
  console.log("__RESULT__" + JSON.stringify({ error: "extraction was empty" })); process.exit(0);
}

const posted = [];
const api = new Function("fetchImpl",
  "let lastStart = null;"
  + "let matchTracking = { session: null, best: -1, posted: null };"
  + "const NOW_PLAYING_URL = 'http://127.0.0.1:7860/api/now-playing';"
  + "const logError = function () {};"
  + "const fetch = fetchImpl;"
  + fn
  + "return { reportMatch: reportMatch, setStart: function (s) { lastStart = s; } };"
)(async function (url, opts) {
  posted.push(JSON.parse(opts.body));
  return { ok: true, status: 200 };
});

function out(r) { console.log("__RESULT__" + JSON.stringify(r)); }

(async function () {
  if (scenario === "stale") {
    api.setStart({ session: "B" });
    await api.reportMatch(9, 4, "A");
    out({ posts: posted.length });
  } else if (scenario === "current") {
    api.setStart({ session: "B" });
    await api.reportMatch(9, 4, "B");
    out({ posts: posted.length, session: posted[0].session, matched: posted[0].matched });
  } else if (scenario === "unstamped") {
    api.setStart({ session: "B" });
    await api.reportMatch(9, 4, null);
    out({ posts: posted.length, session: posted[0].session });
  } else if (scenario === "no-start") {
    api.setStart(null);
    await api.reportMatch(9, 4, "A");
    out({ posts: posted.length });
  } else if (scenario === "stale-then-current") {
    api.setStart({ session: "B" });
    await api.reportMatch(9, 4, "A");
    await api.reportMatch(9, 6, "B");
    out({ posts: posted.length, matched: posted[0] && posted[0].matched });
  } else {
    out({ error: "unknown scenario: " + scenario });
  }
})();
"""


def _run(scenario: str, tmp_path: Path) -> dict:
    harness = tmp_path / f"stale_report_{scenario}.js"
    harness.write_text(HARNESS, encoding="utf-8")
    done = subprocess.run(
        [shutil.which("node"), str(harness), str(HERE / "extension" / "service-worker.js"),
         scenario],
        capture_output=True, text=True, timeout=30,
    )
    assert done.returncode == 0, f"node failed: {done.stderr}"
    line = next(l for l in done.stdout.splitlines() if l.startswith("__RESULT__"))
    result = json.loads(line[len("__RESULT__"):])
    # An extraction that found nothing must not read as "no report posted",
    # which is the answer one of these cases is looking for.
    assert "error" not in result, f"harness did not test anything: {result['error']}"
    return result


def test_the_worker_actually_passes_the_stamp_through():
    """The filter is only reachable if the session reaches `reportMatch`.

    Cheap and static on purpose: the behavioural cases below drive the function
    directly, so nothing else would notice the call site quietly dropping its
    third argument and leaving the filter permanently inert.
    """
    assert "reportMatch(msg.segments, msg.matched, msg.session);" in WORKER


def test_the_painter_stamps_every_report_it_makes():
    """The stamp has to be produced, not only consumed.

    `reportMatch` in paint.js posts one shape from two call sites, so stamping
    inside that one function covers both - the "found nothing" report at the top
    of handleStart and the real count at the end of it.
    """
    painter = (HERE / "extension" / "paint.js").read_text(encoding="utf-8")
    body = painter[painter.index("function reportMatch("):]
    assert "session: currentSession" in body.split("function handleStart")[0]


@requires_node
def test_a_report_for_a_finished_read_is_not_posted(tmp_path):
    """The fault this closes.

    Read A is over, read B is running, and A's report arrives. Posted, it would
    tell the app that B is highlighted - so the app keeps its card shut and the
    reader gets no cursor at all.
    """
    assert _run("stale", tmp_path) == {"posts": 0}


@requires_node
def test_a_report_for_the_running_read_still_goes_through(tmp_path):
    """The filter must not become a reason to lose every report."""
    got = _run("current", tmp_path)
    assert got["posts"] == 1
    assert got["session"] == "B", "posted under the wrong read"
    assert got["matched"] == 4


@requires_node
def test_an_unstamped_report_still_goes_through(tmp_path):
    """No stamp means no claim, not a failed claim.

    A painter that never saw a start cannot be disproved, and a page posting
    itself a message must not be able to silence the highlight by omitting the
    field. Null passes; only a stamp that CONTRADICTS the running read is
    refused.
    """
    got = _run("unstamped", tmp_path)
    assert got["posts"] == 1
    assert got["session"] == "B"


@requires_node
def test_a_refused_report_leaves_the_running_read_able_to_report(tmp_path):
    """Dropping the stale one must not poison the tracking state.

    The refusal happens before `matchTracking` is touched, so the real report
    that follows is posted on its own merits rather than being swallowed as a
    repeat of a count the worker has already accounted for.
    """
    got = _run("stale-then-current", tmp_path)
    assert got["posts"] == 1
    assert got["matched"] == 6


@requires_node
def test_no_read_means_no_report_at_all(tmp_path):
    """Unchanged behaviour, pinned so the filter is not blamed for it.

    With no `start` seen there is no session to attribute anything to, so
    nothing is posted - the report belongs to no read the app knows about.
    """
    assert _run("no-start", tmp_path) == {"posts": 0}
