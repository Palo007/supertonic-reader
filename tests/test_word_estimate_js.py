# -*- coding: utf-8 -*-
"""The page's half of the word cursor, run for real by node.

`static/index.html` holds the only other copy of the fast-mode word guess.
The block between `==word-estimate-start==` / `==word-estimate-end==` is pure
- words and a duration in, rows out - so node can run that exact source
against cases Python generated from `overlay.word_at_weighted`.

The two lanes must agree because they are the same claim. `overlay.py` is the
hotkey reading card and this block is the page in fast mode; both guess from
one number, how far the clip has played, and both were measurably BEHIND the
voice while they split the clip into equal slices. A fix in one and not the
other would leave the reader with two cursors that disagree and no way to
tell which is right.

Same arrangement as the speed-ramp, prompt-template, voice-per-language and
voice-mix mirrors.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import overlay

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

SENTENCES = [
    "The quick brown fox jumps over the lazy dog every single morning.",
    "It is, in my considered opinion, an unnecessarily complicated arrangement.",
    "Configuration of the internationalization subsystem requires privileges.",
    "A cat sat on a mat and a dog ran by it, so we left.",
    "Medzinárodná spolupráca vyžaduje trpezlivosť a vzájomné porozumenie.",
    "Yes.",
]


def _block() -> str:
    start = PAGE.index("/* ==word-estimate-start== */")
    end = PAGE.index("/* ==word-estimate-end== */")
    return PAGE[start:end]


def _run(body: str, tmp_path: Path):
    harness = tmp_path / "word_estimate_harness.js"
    harness.write_text(_block() + "\n" + body, encoding="utf-8")
    return subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)


def test_the_block_is_marked_for_extraction():
    block = _block()
    for fn in ("wordShare", "wordEstimateRows"):
        assert f"function {fn}(" in block
    for name in ("WORD_HEAD_TRIM", "WORD_TAIL_TRIM", "WORD_BASE"):
        assert name in block


def test_the_page_and_the_card_hold_the_same_three_constants():
    block = _block()
    assert "WORD_HEAD_TRIM = %s;" % overlay.HEAD_TRIM in block
    assert "WORD_TAIL_TRIM = %s;" % overlay.TAIL_TRIM in block
    assert "WORD_BASE = %s;" % overlay.WORD_BASE in block


@requires_node
def test_the_page_lights_exactly_the_word_the_card_lights(tmp_path):
    """Same clip position, same word - on every one of these sentences.

    The rows are in seconds of media time and the card answers a word index,
    so the join is "which row covers this moment". A disagreement of one word
    anywhere is a drift between the two lanes, and it fails here rather than
    in front of a reader.

    One moment is excluded and only one: the page rounds every row edge to a
    millisecond because that is the shape a server row has, and the card does
    not round at all. Measured, the two edges are at most 0.4 ms apart - so a
    sample landing inside that window can honestly fall either side of it.
    The exclusion is `EDGE_MS` wide and nothing else is forgiven.
    """
    dur = 3.0
    steps = 400
    edge_ms = 1.0
    want = []
    for text in SENTENCES:
        weights = [overlay.word_share(w) for w in text.split()]
        want.append([overlay.word_at_weighted(weights, j / steps)
                     for j in range(steps)])

    body = """
const SENTENCES = %s;
const DUR = %s, STEPS = %s, EDGE_MS = %s;
const out = SENTENCES.map((text) => {
  const rows = wordEstimateRows(text.split(" "), DUR);
  const got = [];
  for (let j = 0; j < STEPS; j++) {
    const t = DUR * j / STEPS;
    let k = rows.length - 1;
    for (let r = 0; r < rows.length; r++) { if (t < rows[r].end) { k = r; break; } }
    const near = rows.some(r => Math.abs(t - r.end) * 1000 < EDGE_MS);
    got.push(near ? null : k);
  }
  return got;
});
console.log(JSON.stringify(out));
""" % (json.dumps(SENTENCES, ensure_ascii=False), dur, steps, edge_ms)

    proc = _run(body, tmp_path)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    checked = 0
    for text, a, b in zip(SENTENCES, want, got):
        for j, (x, y) in enumerate(zip(a, b)):
            if y is None:
                continue
            assert x == y, "%s @ %.4fs" % (text, dur * j / steps)
            checked += 1
    # The exclusion must stay a rounding window, not a hole big enough to
    # hide a real disagreement in.
    assert checked > steps * len(SENTENCES) * 0.97


@requires_node
def test_the_rows_keep_the_shape_the_clock_map_needs(tmp_path):
    """Monotonic, gapless, first start 0, last end exactly the duration.

    `segWordMap` and the global clock read these rows as if the server had
    written them. A gap between two rows is a moment with no word, and a last
    `end` short of the clip would stop the highlight before the sentence does.
    """
    body = """
const cases = [["one two three four".split(" "), 2.5],
               [["single"], 0.8],
               [["a","b","c"], 10]];
const out = cases.map(([w, d]) => wordEstimateRows(w, d));
console.log(JSON.stringify(out));
"""
    proc = _run(body, tmp_path)
    assert proc.returncode == 0, proc.stderr
    for rows, dur in zip(json.loads(proc.stdout), (2.5, 0.8, 10)):
        assert rows[0]["start"] == 0
        assert rows[-1]["end"] == dur
        for a, b in zip(rows, rows[1:]):
            assert a["end"] == b["start"]
            assert a["end"] > a["start"]


@requires_node
def test_a_long_word_gets_more_of_the_clip_than_a_short_one(tmp_path):
    # The whole point. Under the old equal split these two were the same.
    body = """
const rows = wordEstimateRows(["a", "extraordinarily"], 4);
console.log(JSON.stringify(rows.map(r => r.end - r.start)));
"""
    proc = _run(body, tmp_path)
    assert proc.returncode == 0, proc.stderr
    short, long_ = json.loads(proc.stdout)
    assert long_ > short * 3


@requires_node
def test_nothing_to_measure_gives_no_rows_and_no_throw(tmp_path):
    # An unknown duration is the normal state before a clip has loaded, and
    # the caller reads [] as "seg-only", exactly as it read a zero step.
    body = """
const bad = [[[], 3], [["a"], 0], [["a"], -1], [["a"], NaN],
             [["a"], "x"], [null, 3], [undefined, 3]];
console.log(JSON.stringify(bad.map(([w, d]) => wordEstimateRows(w, d).length)));
"""
    proc = _run(body, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [0] * 7


@requires_node
def test_a_comma_adds_pause_weight(tmp_path):
    body = """
const plain = wordShare("word"), comma = wordShare("word,");
process.stdout.write(JSON.stringify({plain, comma}));
"""
    ext = (Path(__file__).resolve().parent.parent / "extension" / "word-estimate.js").read_text(encoding="utf-8")
    harness = tmp_path / "ext_harness.js"
    # Only the pinned block: the file wraps it in a scope outside the markers.
    block = ext[ext.index("/* ==word-estimate-start== */"):ext.index("/* ==word-estimate-end== */")]
    harness.write_text(block + "\n" + body, encoding="utf-8")
    done = subprocess.run([shutil.which("node"), str(harness)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    r = json.loads(done.stdout)
    assert r["comma"] - r["plain"] == pytest.approx(4.0)   # 1 char + 3 pause
    # two equal one-char words: the first ends at the midpoint of the un-padded part
