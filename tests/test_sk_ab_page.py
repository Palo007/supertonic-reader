"""A-B page regression lock (todo 11): keyboard + dark theme + verdict shape.

Pins `tools/ab_render.py::PAGE` (todo 10's page) so a future edit cannot
silently drop a key binding, the focus style, the dark tokens, the progress
element, or the 0.8x listening-speed default -- and pins that the slowdown
never leaks into rendered audio (`render()` still calls `app.synthesize`
with `1.0`).

No browser automation in this repo by design (plan todo 11): keyboard
end-to-end is proven by these markers + `node --check` (todo 10) + the
verdict round-trip below. No audio assertions here; the ONNX model is never
loaded -- the render-speed assert source-inspects the call site.
"""

import inspect
import json
import re

import pytest

from tools import ab_render, apply_ab_verdicts

#: Pinned key bindings, as written in PAGE's keydown handler. One
#: (name, marker) per binding so stripping any single binding from the page
#: fails exactly the node that names it (see the QA-failure proof).
KEY_BINDINGS = [
    # Redesigned 2026-09-19. The old map put the verdict on `1`/`2`/`3` and
    # the playback on `a`/`b`, so judging one clip meant crossing the
    # keyboard twice; and it could only say "A" or "B", which cannot express
    # "both right" - the answer six rows of the hardy sitting actually had.
    # Every key below now sits under one hand beside the arrows.
    ("Space-plays-again", 'k === " "'),
    ("Spacebar-alias", 'k === "Spacebar"'),
    ("Enter-marks-correct", 'k === "Enter"'),
    ("Backspace-marks-wrong", 'k === "Backspace"'),
    ("Delete-marks-wrong", 'k === "Delete"'),
    ("ArrowDown-moves-next", 'k === "ArrowDown"'),
    ("ArrowRight-moves-next", 'k === "ArrowRight"'),
    ("ArrowUp-moves-prev", 'k === "ArrowUp"'),
    ("ArrowLeft-moves-prev", 'k === "ArrowLeft"'),
    ("Tab-moves", 'k === "Tab"'),
    ("shift-Tab-moves-back", "e.shiftKey"),
    ("P-toggles-autoplay", 'k === "p"'),
    ("shift-P-toggles-autoplay", 'k === "P"'),
    ("minus-steps-slower", 'k === "-"'),
    ("equals-steps-faster", 'k === "="'),
    ("0-resets-to-0.8x", 'k === "0"'),
]


@pytest.mark.parametrize("name,marker", KEY_BINDINGS)
def test_key_binding_present(name, marker):
    assert marker in ab_render.PAGE, f"PAGE lost key binding {name}: {marker!r}"


def test_focus_style_pinned():
    assert "2px solid #7cc4ff" in ab_render.PAGE


@pytest.mark.parametrize("token", ["#121212", "#1e1e1e", "#e8e6e3"])
def test_dark_token_present(token):
    assert token in ab_render.PAGE, f"PAGE lost dark token {token}"


def test_progress_element_present():
    assert 'id="progress"' in ab_render.PAGE


def test_listening_speed_default_and_keys():
    page = ab_render.PAGE
    assert "playbackRate" in page
    assert "preservesPitch" in page
    assert "RATE_DEFAULT = 0.8" in page
    assert 'k === "-"' in page
    assert 'k === "="' in page
    assert 'k === "0"' in page


def test_synthetic_verdict_passes_read_and_check_controls(tmp_path):
    """Both polarities present and correct, so the gate can catch a flip."""
    payload = [
        {"id": "control-000", "word": "deti", "kind": "control",
         "a": "deti", "b": "dety", "voice": "supertonic:F1",
         "verdict": "a"},          # must-soften polarity
        {"id": "control-001", "word": "hotel", "kind": "control",
         "a": "hotel", "b": "hotel", "voice": "supertonic:F1",
         "verdict": "b"},          # must-harden polarity
        {"id": "held-002", "word": "nikam", "kind": "held",
         "a": "nikam", "b": "nykam", "voice": "supertonic:F1",
         "verdict": None},         # unanswered rows are dropped by read()
    ]
    path = tmp_path / "ab_verdicts.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    rows = apply_ab_verdicts.read(path)
    assert [r["id"] for r in rows] == ["control-000", "control-001"]
    assert apply_ab_verdicts.check_controls(rows) == []
    have = {apply_ab_verdicts.CONTROLS[r["word"]] for r in rows}
    assert have == {"a", "b"}, "synthetic verdict must hold both polarities"


def test_render_synthesizes_at_1_0():
    """The 0.8x page slowdown must never leak into rendered audio."""
    src = inspect.getsource(ab_render.render)
    assert "app.synthesize" in src
    assert re.search(r"app\.synthesize\(.*1\.0\)", src, re.DOTALL), (
        "render() must call app.synthesize with 1.0")
    assert "0.8" not in src, "listening-speed 0.8 must stay in PAGE, not render()"


# --------------------------------------------------------------------------
# the wrong-clip bug: a name that is a position can serve the wrong audio
# --------------------------------------------------------------------------

def test_a_clip_is_named_after_its_contents_not_its_position():
    """Two trials with different text must never want the same file.

    `held-001` is a POSITION - whichever word sorted second - and `render()`
    skips a file that already exists. A sitting whose word list had changed
    therefore served the previous sitting's audio under the same names: on
    2026-09-19 the row labelled `lítium` played the word `nikel`, rendered
    two weeks earlier when that position held a different word. The page
    looked perfect; only a listener who knew the words could catch it.
    """
    old = {"id": "held-001", "voice": "supertonic:F1",
           "a": "nikel", "b": "nykel"}
    new = {"id": "held-001", "voice": "supertonic:F1",
           "a": "lítium", "b": "lýtium"}
    assert ab_render.clip_name(old, "a") != ab_render.clip_name(new, "a")
    assert ab_render.clip_name(old, "b") != ab_render.clip_name(new, "b")
    # ...and identical content still reuses one file, or every rebuild of an
    # unchanged sitting would re-synthesise the lot.
    same = dict(new)
    assert ab_render.clip_name(new, "a") == ab_render.clip_name(same, "a")


def test_the_voice_is_part_of_the_name():
    """The same words on two engines are two different clips."""
    a = {"id": "x", "voice": "supertonic:F1", "a": "deti"}
    b = {"id": "x", "voice": "piper:sk_SK-lili-medium", "a": "deti"}
    assert ab_render.clip_name(a, "a") != ab_render.clip_name(b, "a")


def test_the_page_plays_the_named_file_never_the_id():
    """The page must not rebuild the filename out of the trial id."""
    page = ab_render.PAGE
    assert "new Audio(c.file)" in page
    assert 'c.key + ".wav"' not in page
    assert 't.id + "-a"' not in page and 't.id + "-b"' not in page


def test_a_sitting_sweeps_clips_it_does_not_refer_to(tmp_path):
    """A folder holding three sittings' audio is how this stayed invisible."""
    rows = [{"id": "held-000", "voice": "supertonic:F1",
             "a": "deti", "b": "dety"}]
    ab_render.name_clips(rows)
    for side in ("a", "b"):
        (tmp_path / rows[0][f"{side}_file"]).write_bytes(b"")
    stale = tmp_path / "held-000-a.wav"
    stale.write_bytes(b"")
    assert ab_render.sweep(tmp_path, rows) == 1
    assert not stale.exists()
    assert (tmp_path / rows[0]["a_file"]).exists()


def test_a_save_never_shrinks_a_sitting(tmp_path):
    """An empty page must not wipe a finished one.

    Every page posts its WHOLE payload from its own browser storage, so a
    second tab open on the same sitting overwrites the first - and a tab
    that has answered nothing posts an empty payload the moment it loads.
    On 2026-09-19 a forgotten tab did exactly that to a finished sitting.
    """
    full = [{"id": "held-000", "a_verdict": "ok", "b_verdict": "bad"},
            {"id": "held-001", "a_verdict": "ok", "b_verdict": "ok"}]
    empty = [{"id": "held-000", "a_verdict": None, "b_verdict": None},
             {"id": "held-001", "a_verdict": None, "b_verdict": None}]
    assert ab_render._answered(full) == 4
    assert ab_render._answered(empty) == 0
    (tmp_path / "verdicts.json").write_text(json.dumps(full), encoding="utf-8")
    assert ab_render._answered(ab_render._current(tmp_path)) == 4
    # the guard the handler applies
    assert ab_render._answered(empty) < ab_render._answered(
        ab_render._current(tmp_path))


def test_the_page_says_when_a_save_was_refused():
    """A refused save that looked like a success would be the worst of both."""
    page = ab_render.PAGE
    assert "409" in page
    assert "another page has more answers" in page


def test_the_page_seeds_itself_from_the_saved_file():
    """Browser storage is a cache of the file, never the only copy.

    A browser keeps page storage PER ORIGIN and an origin includes the port.
    Moving a live sitting from 7864 to 7865 on 2026-09-19 put a finished set
    of answers in a box the new page could not open: it loaded empty, saved
    empty over a full file, and 21 words of listening survived only as
    screenshots. The page must therefore ASK the server what is answered
    before it saves anything.
    """
    page = ab_render.PAGE
    assert 'fetch("verdicts.json"' in page
    assert "function adopt(" in page
    # the fetch has to resolve before the first save, or an empty page still
    # overwrites the file it was about to be rescued by
    assert page.index('fetch("verdicts.json"') < page.index("setSaved(\"ok\")")
    assert "{...fetched, ...marks}" in page, "local marks must win over stale"


def test_the_serve_port_is_a_constant():
    """A port that moves is a sitting that can be lost; see SERVE_PORT."""
    assert ab_render.SERVE_PORT == 7862
    assert ab_render.SERVE_PORT != 7860, "never the app's port"
    src = inspect.getsource(ab_render.main)
    assert "const=SERVE_PORT" in src, "--serve must default to the constant"


def test_a_mark_is_written_and_read_under_the_same_key():
    """The bug that silently saved a file of nulls.

    `mark()` writes `marks[CLIPS[i].key]`; `payload()` and `rowVerdict()`
    read `marks[t.a_file]`. The key was built as the filename with `.wav`
    stripped, so every answer went into one key and came back out of
    another. Nothing looked wrong - the buttons lit, the progress counter
    advanced - and the saved file held 24 rows of `null`. It cost a full
    sitting, and it was blamed on a port number first.
    """
    page = ab_render.PAGE
    assert "{key: t.a_file, file: t.a_file" in page
    assert "{key: t.b_file, file: t.b_file" in page
    assert ".replace(/" not in page.split("const CLIPS")[1].split("});")[0], (
        "the clip key must be the file name verbatim, never a tidied one")


def test_a_row_may_have_a_single_clip():
    """Not every question is a comparison."""
    page = ab_render.PAGE
    assert "if (t.b_file) {" in page


def test_serve_refuses_a_port_that_is_already_in_use():
    """A silent bind failure showed a listener the wrong sitting for a round.

    `--serve` was started for a new sitting while the previous one still
    held the port. The bind failed, the process died, and the old server
    went on answering at the same address - so the page looked live and
    asked the questions of the sitting before it, with nothing on screen
    saying so.
    """
    src = inspect.getsource(ab_render.serve)
    assert "already in use" in src
    assert "bind_and_activate=False" in src, (
        "the port has to be probed BEFORE anything is printed")


def test_the_page_is_never_served_from_cache():
    """A sitting is re-rendered under one URL, so a cached page is stale."""
    src = inspect.getsource(ab_render.serve)
    assert "no-store" in src
    assert "def end_headers" in src
