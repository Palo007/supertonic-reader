# -*- coding: utf-8 -*-
"""The page's reader-focus block, run for real by node.

Same trick as `tests/test_prompt_templates_js.py`: the marked region between
`==reader-focus-start==` and `==reader-focus-end==` is pulled out of
`static/index.html` and executed against a small fake DOM.

The thing being pinned is behaviour a reader can feel:

- the lit sentence sits in the MIDDLE of its box, clamped at both ends, so it
  has one steady place to look instead of drifting from bottom to top;
- pressing Speak brings the reading card to the top of the window and hands it
  the keyboard, because until now focus stayed on the Speak button, where the
  global transport handler deliberately ignores Space;
- the reveal refuses to claim success on a tab where `#out` is inside a
  `display: none` pane and both calls would be silent no-ops;
- `prefers-reduced-motion` turns the smooth scroll off.

The markup half is checked here too, as literals. A grep for a hopeful string
is not a proof, so each assertion names the exact attribute text.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAGE = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

START = "/* ==reader-focus-start== */"
END = "/* ==reader-focus-end== */"

needs_node = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node is not installed")


def _block() -> str:
    return PAGE[PAGE.index(START):PAGE.index(END)]


# A fake DOM: just enough for the block to run. `$` is the page's own helper,
# which the block takes as an argument rather than reaching for a global — that
# is what makes `focusReadingCard` drivable from here at all.
HARNESS_PREFIX = """
function mkEl(id) {
  return {
    id, _cls: [], scrolled: null, focused: null,
    classList: { contains(c) { return this._owner._cls.includes(c); } },
    scrollIntoView(o) { this.scrolled = o; },
    focus(o) { this.focused = o || {}; },
  };
}
function el(id, ...cls) { const e = mkEl(id); e._cls = cls; e.classList._owner = e; return e; }
globalThis.ELS = {};
globalThis.$ = id => ELS[id] || null;
globalThis.window = { matchMedia: () => ({ matches: !!globalThis.REDUCED }) };
function fresh(paneOn) {
  ELS.out = el("out");
  ELS.segs = el("segs");
  ELS.paneQuick = el("paneQuick", ...(paneOn === false ? [] : ["on"]));
}
function fail(msg) { console.error("FAIL: " + msg); process.exit(1); }
function eq(got, want, msg) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) fail(msg + " -- got " + a + " want " + b);
}
"""


def _run(body: str, tmp_path: Path) -> str:
    node = shutil.which("node")
    harness = tmp_path / "reader_focus_harness.js"
    harness.write_text(HARNESS_PREFIX + _block() + "\n" + body, encoding="utf-8")
    proc = subprocess.run([node, str(harness)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return proc.stdout


def test_the_block_is_marked_for_extraction():
    block = _block()
    for fn in ("function centreScrollTop(", "function focusReadingCard(",
               "function readerMotion(", "let lastCentred"):
        assert fn in block, fn


def test_the_block_sits_inside_the_rich_reader_slice():
    """`tests/test_rich_text_view_js.py` extracts renderSegs by a TEXT SLICE,
    from `function renderSegs() {` to `\\n$("segs").onclick`. renderSegs calls
    `centreScrollTop`, so the helper has to live inside that same range or that
    harness dies with a ReferenceError the first time a `.seg-bg.on` exists."""
    slice_start = PAGE.index("function renderSegs() {")
    slice_end = PAGE.index('\n$("segs").onclick')
    assert slice_start < PAGE.index(START) < PAGE.index(END) < slice_end


# ------------------------------------------------------------------ centring

@needs_node
def test_the_lit_band_lands_in_the_middle_of_the_box(tmp_path):
    _run("""
// a 20px band starting at 500, in a 400px box holding 2000px of text
eq(centreScrollTop(500, 20, 400, 2000), 500 - 190, "band centred");
console.log("ok");
""", tmp_path)


@needs_node
def test_the_first_band_stays_at_the_top_and_the_last_at_the_bottom(tmp_path):
    """Clamping, not overshoot: centring band zero wants a negative scrollTop
    and centring the last wants one past the end. Both are rubber-band jumps
    a reader would see as the list bouncing."""
    _run("""
eq(centreScrollTop(0, 20, 400, 2000), 0, "first band clamps to the top");
eq(centreScrollTop(1980, 20, 400, 2000), 1600, "last band clamps to the bottom");
console.log("ok");
""", tmp_path)


@needs_node
def test_a_list_that_does_not_overflow_never_scrolls(tmp_path):
    _run("""
eq(centreScrollTop(50, 20, 400, 300), 0, "nothing to scroll");
eq(centreScrollTop(50, 20, 400, 400), 0, "exactly full is still nothing");
console.log("ok");
""", tmp_path)


# -------------------------------------------------------------------- reveal

@needs_node
def test_speak_brings_the_card_up_and_hands_over_the_keyboard(tmp_path):
    """The whole complaint: the reader was left looking at the text box."""
    _run("""
fresh();
eq(focusReadingCard($, {}), true, "it reports the move");
eq(ELS.out.scrolled, {block: "start", behavior: "smooth"}, "card came to the top");
eq(ELS.segs.focused, {preventScroll: true}, "the list took the keyboard");
console.log("ok");
""", tmp_path)


@needs_node
def test_focus_false_scrolls_but_takes_no_keyboard(tmp_path):
    """The fence-error path: there is nothing in the list to steer."""
    _run("""
fresh();
eq(focusReadingCard($, {focus: false}), true, "still reports the move");
eq(ELS.out.scrolled === null, false, "it scrolled");
eq(ELS.segs.focused, null, "but took no focus");
console.log("ok");
""", tmp_path)


@needs_node
def test_preventscroll_is_what_keeps_the_smooth_scroll(tmp_path):
    """Focusing an element scrolls it into view by default, which would cancel
    the smooth scroll started one line earlier and land the page elsewhere."""
    _run("""
fresh();
focusReadingCard($, {});
eq(ELS.segs.focused.preventScroll, true, "focus must not scroll on its own");
console.log("ok");
""", tmp_path)


@needs_node
def test_reduced_motion_turns_the_animation_off(tmp_path):
    _run("""
fresh();
focusReadingCard($, {motion: "reduce"});
eq(ELS.out.scrolled.behavior, "auto", "no animation was asked for");
globalThis.REDUCED = true;
eq(readerMotion(), "reduce", "the page reads the media query");
globalThis.REDUCED = false;
eq(readerMotion(), "", "and reports nothing when it is off");
console.log("ok");
""", tmp_path)


@needs_node
def test_an_inactive_quick_pane_is_refused_not_faked(tmp_path):
    """`#out` lives inside `#paneQuick`, and `.pane { display: none }` makes
    both scrollIntoView and focus() silent no-ops. Returning true there would
    report success for having done nothing."""
    _run("""
fresh(false);
eq(focusReadingCard($, {}), false, "refused");
eq(ELS.out.scrolled, null, "and it really did not scroll");
eq(ELS.segs.focused, null, "and took no focus");
console.log("ok");
""", tmp_path)


@needs_node
def test_a_missing_element_returns_false_and_throws_nothing(tmp_path):
    _run("""
fresh();
delete ELS.segs;
eq(focusReadingCard($, {}), false, "no list, no move");
fresh();
delete ELS.out;
eq(focusReadingCard($, {}), false, "no card, no move");
fresh();
delete ELS.paneQuick;
eq(focusReadingCard($, {}), false, "no pane, no move");
eq(focusReadingCard($), false, "and opts is optional");
console.log("ok");
""", tmp_path)


# -------------------------------------------------------------------- markup

def test_the_list_is_focusable_and_named():
    assert 'id="segs" tabindex="0" role="region"' in PAGE
    assert 'aria-labelledby="outTitle"' in PAGE
    assert '<label id="outTitle">Now reading</label>' in PAGE


def test_the_play_button_has_no_static_aria_label():
    """A static one OVERRIDES the button's own text, so a screen reader would
    hear "Play or pause" for ever while updateUI() writes Play / Pause /
    Waiting into it."""
    assert '<button id="pp" class="main" title="Play or pause">Pause</button>' in PAGE
    assert 'id="pp" class="main" aria-label=' not in PAGE


def test_the_lit_sentence_says_it_is_the_current_one():
    assert 'aria-current="true"' in PAGE


def test_the_status_line_is_hidden_visually_but_not_from_the_reader():
    assert '<span id="readStatus" class="vh" role="status"></span>' in PAGE
    assert ".vh { position: absolute;" in PAGE
    # display:none would take it out of the accessibility tree, which is the
    # one thing it exists for.
    assert "clip-path: inset(50%)" in PAGE


def test_the_focus_ring_is_plain_focus_not_focus_visible():
    """Chrome refuses to match :focus-visible on a programmatic .focus() of a
    non-text div, and speakText() focuses this box for you — so the ring would
    never once be drawn and the keyboard would move somewhere invisible."""
    assert "#segs:focus { outline:" in PAGE
    assert "#segs:focus-visible" not in PAGE


def test_the_keyboard_hint_is_shown():
    assert "Space pauses · ← → skip sentence · PgUp/PgDn scroll" in PAGE


def test_both_reveal_paths_call_it_and_only_one_takes_focus():
    assert 'focusReadingCard($, { motion: readerMotion() });' in PAGE
    assert 'focusReadingCard($, { motion: readerMotion(), focus: false });' in PAGE
