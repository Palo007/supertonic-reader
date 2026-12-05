# -*- coding: utf-8 -*-
"""The page's drawing of the reading card, run for real by node.

`overlay.py` is the card; `static/index.html` holds a preview of it between
the `==overlay-preview-start==` / `==overlay-preview-end==` markers. The
preview exists so a reader can pick a size without pressing a hotkey, and it
is worth nothing at all if it draws a card a different size from the one that
appears. So the block is pure - numbers in, a rectangle out - and node runs
that exact source against cases `overlay.card_height()` generated.

Same arrangement as the speed-ramp, word-estimate, prompt-template,
voice-per-language and voice-mix mirrors: a mirror nobody checks is the thing
to avoid; a mirror a test checks is fine.

The one thing this cannot pin is the font metric. `card_height()` takes the
line height as an ARGUMENT for that reason - Tk measures it from Segoe UI and
the browser measures it from the same Segoe UI, and neither number is written
down anywhere to go stale. What is pinned here is everything around it: the
chrome constants, the arithmetic, the clamps and the placement.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

import overlay

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


def _block() -> str:
    start = PAGE.index("/* ==overlay-preview-start==")
    end = PAGE.index("/* ==overlay-preview-end== */")
    return PAGE[start:end]


def _run(body: str, tmp_path: Path):
    harness = tmp_path / "overlay_preview_harness.js"
    harness.write_text(_block() + "\n" + body, encoding="utf-8")
    return subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)


def _json(body: str, tmp_path: Path):
    r = _run(body, tmp_path)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# --- the block is really extractable ---------------------------------------

def test_the_block_is_marked_for_extraction():
    block = _block()
    for fn in ("ovpCardHeight", "ovpFit"):
        assert "function %s(" % fn in block
    assert "const OVP = {" in block


def test_the_block_is_pure_so_node_can_run_it():
    """No document, no window, no fetch inside the marked block.

    The impure half - measuring the font, building the nodes, calling the
    server - lives BELOW the end marker on purpose. The moment a DOM call
    creeps above it, this harness stops being able to run the real source and
    quietly starts testing nothing.
    """
    block = _block()
    for banned in ("document.", "window.", "fetch(", "$("):
        assert banned not in block, banned


# --- the chrome constants are the card's own -------------------------------

def test_the_page_holds_the_cards_own_chrome_numbers():
    """Every number in the card's height, compared literally.

    Two arithmetics that agree today because they were written on the same
    afternoon is not the same as two that cannot drift.
    """
    block = _block()
    for name, value in (("PAD_X", overlay.PAD_X),
                        ("PAD_TOP", overlay.PAD_TOP),
                        ("PAD_BOTTOM", overlay.PAD_BOTTOM),
                        ("HEAD_SIZE", overlay.HEAD_SIZE),
                        ("HEAD_GAP", overlay.HEAD_GAP),
                        ("GAP", overlay.GAP),
                        ("BAR_H", overlay.BAR_H),
                        ("BAR_GAP", overlay.BAR_GAP),
                        ("RADIUS", overlay.RADIUS),
                        ("FROM_BOTTOM", overlay.FROM_BOTTOM),
                        ("ROWS_MIN", overlay.ROWS_MIN),
                        ("ROWS_MAX", overlay.ROWS_MAX),
                        ("SIZE_MIN", overlay.SIZE_MIN),
                        ("SIZE_MAX", overlay.SIZE_MAX),
                        ("WIDTH_MIN", overlay.WIDTH_MIN),
                        ("WIDTH_MAX", overlay.WIDTH_MAX)):
        assert "%s: %d" % (name, value) in block, name


# --- the height arithmetic -------------------------------------------------

CASES = [(rows, line, head)
         for rows in (1, 2, 3, 5, 12, 20)
         for line in (17, 21, 26, 38)
         for head in (11, 15)]


@requires_node
def test_the_two_card_heights_agree_exactly(tmp_path):
    cases = json.dumps(CASES)
    out = _json(
        "const C = %s;\n"
        "console.log(JSON.stringify("
        "C.map(c => ovpCardHeight(c[0], c[1], c[2]))));" % cases,
        tmp_path)
    want = [overlay.card_height(r, l, h) for r, l, h in CASES]
    assert out == want


@requires_node
def test_both_clamp_the_row_count_the_same_way(tmp_path):
    """A row count outside 1..20 is a typo, and both sides say so alike."""
    asked = [0, -4, 1, 20, 21, 500]
    out = _json(
        "const A = %s;\n"
        "console.log(JSON.stringify(A.map(n => ovpCardHeight(n, 17, 11))));"
        % json.dumps(asked),
        tmp_path)
    want = [overlay.card_height(n, 17, 11) for n in asked]
    assert out == want
    # and the clamp really bit at both ends
    assert out[0] == overlay.card_height(1, 17, 11)
    assert out[-1] == overlay.card_height(20, 17, 11)


# --- where the card lands --------------------------------------------------

@requires_node
def test_the_card_is_centred_and_sits_above_the_bottom_edge(tmp_path):
    out = _json(
        "console.log(JSON.stringify(ovpFit(760, 133, 1920, 1080, 168)));",
        tmp_path)
    scale = 168 / 1920
    assert out["scale"] == pytest.approx(scale)
    # JS rounds a half AWAY from zero and Python rounds it to even, so 94.5
    # is 95 there and 94 here. The difference is this line, not the code.
    assert out["boxH"] == math.floor(1080 * scale + 0.5)
    assert out["w"] == pytest.approx(760 * scale)
    # centred left to right
    assert out["left"] == pytest.approx((168 - 760 * scale) / 2)
    # FROM_BOTTOM up from the bottom edge, exactly as `_place()` puts it
    assert out["top"] == pytest.approx(
        out["boxH"] - overlay.FROM_BOTTOM * scale - out["h"])
    assert out["off"] is False


@requires_node
def test_a_card_too_tall_for_the_screen_is_reported_as_off(tmp_path):
    """The warning is the point of returning `off` at all.

    A card that runs off the display hides the window the hotkey was pressed
    in - the one thing `overlay.py` says this window must never do. A reader
    who could only find that out by pressing a hotkey would be back to the
    blindness this preview exists to remove.
    """
    out = _json(
        "console.log(JSON.stringify([\n"
        "  ovpFit(760, 4000, 1920, 1080, 168).off,\n"
        "  ovpFit(3000, 133, 1920, 1080, 168).off,\n"
        "  ovpFit(760, 133, 1920, 1080, 168).off]));",
        tmp_path)
    assert out == [True, True, False]


@requires_node
def test_the_drawn_rectangle_never_leaves_the_little_screen(tmp_path):
    """`top` tells the truth; `drawTop` keeps the picture inside its box.

    They are two different jobs and two different fields on purpose. One
    number doing both would mean either a warning that cannot fire or a
    drawing that spills over the settings row.
    """
    out = _json(
        "const f = ovpFit(760, 4000, 1920, 1080, 168);\n"
        "console.log(JSON.stringify([f.top < 0, f.drawTop]));",
        tmp_path)
    assert out[0] is True
    assert out[1] == 0
