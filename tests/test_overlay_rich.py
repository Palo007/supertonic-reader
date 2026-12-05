"""Rich text on the reading card, and a card height the reader picks.

Two settings, and both of them are only worth having if the OFF answer is
free. So half of this file is about off: rich off must hand the card the
spoken text byte for byte, the row clamp must never let a card fill the
screen, and neither switch may buy a single server timing row - the rule in
*Nobody pays for rows they cannot show* is untouched in every mode.

The renderer is a pure function on purpose. `md_runs()` needs no window, no
display and no Tk, which is the only reason a markdown pass on user text can
be pinned at all on a headless runner.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import overlay                                   # noqa: E402
import speak_clipboard as sc                     # noqa: E402


# --------------------------------------------------------- the pure renderer


def test_a_plain_sentence_comes_back_untouched():
    assert overlay.md_runs("Just some words.") == ("Just some words.", "", [])


@pytest.mark.parametrize("line,level", [
    ("# One", "h1"), ("## Two", "h2"), ("### Three", "h3"),
    ("#### Four", "h4"), ("##### Five", "h5"), ("###### Six", "h6"),
])
def test_every_heading_level_is_its_own_block(line, level):
    plain, block, spans = overlay.md_runs(line)
    assert block == level
    assert "#" not in plain and spans == []


@pytest.mark.parametrize("marker", ["-", "*", "+"])
def test_all_three_bullet_markers_are_one_list_shape(marker):
    plain, block, _ = overlay.md_runs("%s an item" % marker)
    assert (plain, block) == ("an item", "li")


@pytest.mark.parametrize("line", ["1. an item", "12. an item", "3) an item"])
def test_a_numbered_marker_is_the_same_list_shape_too(line):
    """`clipboard_rich` keeps the digits so `same_words()` passes - the card
    still has to draw the line as a list item, the same bullet dot as `-`."""
    plain, block, _ = overlay.md_runs(line)
    assert (plain, block) == ("an item", "li")


def test_a_quote_keeps_its_words_and_loses_its_arrow():
    assert overlay.md_runs("> said so")[:2] == ("said so", "quote")


def test_bold_italic_and_code_land_on_the_right_characters():
    plain, block, spans = overlay.md_runs("a **bold** and `code` and *slant*")
    assert (plain, block) == ("a bold and code and slant", "")
    assert [(plain[a:b], st) for a, b, st in spans] == [
        ("bold", "b"), ("code", "code"), ("slant", "i")]


def test_underscores_are_bold_too_like_the_page():
    plain, _, spans = overlay.md_runs("__loud__ words")
    assert plain == "loud words"
    assert [(plain[a:b], st) for a, b, st in spans] == [("loud", "b")]


def test_a_link_reads_as_its_text_and_the_url_is_gone():
    plain, _, spans = overlay.md_runs("see [the docs](https://example.com/x) now")
    assert plain == "see the docs now" and spans == []


def test_a_heading_can_also_be_bold_inside():
    """The block test runs LAST, on the stripped line - exactly as mdLite does.

    `# **Title**` is therefore a heading whose words are also bold, and the
    span has to survive the `# ` being cut off the front.
    """
    plain, block, spans = overlay.md_runs("# **Title** here")
    assert (plain, block) == ("Title here", "h1")
    assert [(plain[a:b], st) for a, b, st in spans] == [("Title", "b")]


def test_a_bullet_with_two_bold_runs_keeps_both_offsets():
    plain, block, spans = overlay.md_runs("- **one** middle **two**")
    assert (plain, block) == ("one middle two", "li")
    assert [(plain[a:b], st) for a, b, st in spans] == [("one", "b"), ("two", "b")]


def test_every_span_lands_inside_the_plain_text():
    """The offsets are inserted into a Tk widget with `+ Nc` arithmetic.

    A span that ran past the end would silently tag the sentence after it, so
    the invariant is worth stating on its own rather than only implying it.
    """
    for line in ["# **A** *b* `c`", "- __x__ y **z**", "> *q* and **w**",
                 "plain", "**only**", "*a* *b* *c*"]:
        plain, _, spans = overlay.md_runs(line)
        for a, b, _st in spans:
            assert 0 <= a < b <= len(plain), (line, a, b, plain)


def test_whitespace_is_collapsed_before_the_offsets_are_measured():
    """The card re-joins words on single spaces, so `plain` must be joined too.

    Without this the offsets are measured on one string and applied to a
    different one, and every tag lands a few characters to the right.
    """
    plain, _, spans = overlay.md_runs("a   **b**\tc")
    assert plain == "a b c"
    assert [(plain[a:b], st) for a, b, st in spans] == [("b", "b")]
    assert " ".join(plain.split()) == plain


def test_a_bare_hash_with_no_text_is_still_a_heading_not_a_crash():
    assert overlay.md_runs("#")[1] == "h1"


def test_an_empty_line_is_nothing_at_all():
    assert overlay.md_runs("") == ("", "", [])


# ---------------------------------------------------------------- the clamp


@pytest.mark.parametrize("given,want", [
    (1, 1), (3, 3), (20, 20),
    (0, 1), (-9, 1), (21, 20), (500, 20),
    ("7", 7), ("nonsense", 3), (None, 3), (4.9, 4),
])
def test_the_row_count_is_held_between_one_and_twenty(given, want):
    assert overlay.clamp_rows(given) == want


def test_the_bounds_say_what_the_ask_said():
    assert (overlay.ROWS_MIN, overlay.ROWS_MAX, overlay.ROWS) == (1, 20, 3)


# ------------------------------------------------------- the settings, twice


def test_load_config_clamps_a_hand_edited_row_count(tmp_path, monkeypatch):
    path = tmp_path / "clipboard.json"
    path.write_text(json.dumps({"overlay_rows": 900, "overlay_rich": 1}),
                    encoding="utf-8")
    monkeypatch.setattr(sc, "CONFIG_PATH", path)
    cfg = sc.load_config()
    assert cfg["overlay_rows"] == 20
    assert cfg["overlay_rich"] is True


def test_load_config_defaults_are_off_and_three(tmp_path, monkeypatch):
    path = tmp_path / "clipboard.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sc, "CONFIG_PATH", path)
    cfg = sc.load_config()
    assert cfg["overlay_rich"] is False and cfg["overlay_rows"] == 3


def test_the_server_refuses_a_row_count_outside_the_bounds():
    from fastapi.testclient import TestClient
    import app

    with TestClient(app.app) as client:
        before = client.get("/api/settings").json()
        for bad in (0, 21, -1):
            body = dict(before)
            body["overlay_rows"] = bad
            assert client.post("/api/settings", json=body).status_code == 422


def test_the_server_keeps_a_row_count_inside_the_bounds():
    from fastapi.testclient import TestClient
    import app

    with TestClient(app.app) as client:
        before = client.get("/api/settings").json()
        try:
            body = dict(before)
            body["overlay_rows"] = 12
            body["overlay_rich"] = True
            assert client.post("/api/settings", json=body).status_code == 200
            after = client.get("/api/settings").json()
            assert after["overlay_rows"] == 12 and after["overlay_rich"] is True
        finally:
            client.post("/api/settings", json=before)


def test_both_keys_are_shared_with_the_hotkey_lane():
    """`SHARED_KEYS` is how a page setting reaches `clipboard.json` at all.

    Leave one out and the switch works in the browser and does nothing to the
    card, which is the only place it means anything.
    """
    import app
    assert "overlay_rich" in app.SHARED_KEYS
    assert "overlay_rows" in app.SHARED_KEYS


# -------------------------------------------------------- what the card gets


def _reader(**live):
    cfg = dict(sc.DEFAULTS)
    cfg["server"] = "http://127.0.0.1:7860"
    r = sc.Reader(cfg)
    r.live.update(live)
    return r


def test_rich_off_hands_the_card_the_spoken_text(monkeypatch):
    seen = {}
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda segs, **k: seen.update(segs=segs, **k))
    r = _reader(overlay_rich=False)
    r._open_card(["# Title"], ["# Title with markers"])
    assert seen["segs"] == ["# Title"]
    assert seen["rich"] is False


def test_rich_on_hands_the_card_the_display_text(monkeypatch):
    seen = {}
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda segs, **k: seen.update(segs=segs, **k))
    r = _reader(overlay_rich=True)
    r._open_card(["Title"], ["# Title"])
    assert seen["segs"] == ["# Title"]
    assert seen["rich"] is True


def test_a_misaligned_display_list_is_refused(monkeypatch):
    """Unformatted is a small loss; drawing the wrong sentence is a big one.

    The card puts the word cursor on whatever it was handed, so a display
    list one item short would light words in the sentence after the one being
    spoken for the rest of the read.
    """
    seen = {}
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda segs, **k: seen.update(segs=segs, **k))
    r = _reader(overlay_rich=True)
    r._open_card(["one", "two"], ["# one"])
    assert seen["segs"] == ["one", "two"]


def test_the_row_count_reaches_the_card(monkeypatch):
    seen = {}
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda segs, **k: seen.update(segs=segs, **k))
    r = _reader(overlay_rows=99)
    r._open_card(["one"])
    assert seen["rows"] == 20            # clamped on the way out, as well as in


def test_the_card_still_shows_nothing_when_it_is_switched_off(monkeypatch):
    shown = []
    monkeypatch.setattr(overlay.CARD, "show", lambda *a, **k: shown.append(a))
    r = _reader(overlay_enabled=False, overlay_rich=True, overlay_rows=20)
    assert r._open_card(["one"], ["# one"]) is None
    assert shown == []


# ------------------------------------------------- the server still gets none


def test_neither_switch_buys_a_single_timing_row():
    """Counted, not grepped for a hopeful string.

    `timings: False` on BOTH calls is the rule this feature must not bend:
    the word cursor is estimated from the clip MCI is already playing, so
    rich text and a taller card change nothing the server has to build.
    """
    src = (ROOT / "speak_clipboard.py").read_text(encoding="utf-8")
    assert len(re.findall(r'"timings":\s*False', src)) == 2


def test_api_segments_asks_for_no_rows_and_reads_the_display(monkeypatch):
    seen = {}

    def _fake_call(server, path, payload, timeout):
        seen["payload"] = payload
        return json.dumps({"segments": ["Hello."], "pauses": [1.0],
                           "langs": ["en"], "display": ["# Hello."]})

    monkeypatch.setattr(sc, "_call", _fake_call)
    segs, pauses, langs, display = sc.api_segments("http://x", "# Hello.", "en")
    assert seen["payload"]["timings"] is False
    assert segs == ["Hello."] and display == ["# Hello."]


def test_a_display_list_of_the_wrong_length_is_dropped_at_the_door(monkeypatch):
    monkeypatch.setattr(sc, "_call", lambda *a, **k: json.dumps(
        {"segments": ["a", "b"], "display": ["# a"]}))
    _segs, _p, _l, display = sc.api_segments("http://x", "a b", "en")
    assert display == ["a", "b"]


# ------------------------------------------- the layout the markers need


def test_tidy_lines_keeps_the_blocks_a_heading_is_made_of():
    """`" ".join(text.split())` used to run here and flattened every layout.

    `structure.annotate()` is the only step that still sees the markdown, and
    it reads the LAYOUT - so with the newlines gone there was no heading to
    mark, no paragraph to pause for, and nothing for `display` to carry.
    """
    out = sc.tidy_lines("# Title\r\n\r\n- one\r\n- two\r\n\r\n\r\nlast")
    assert out == "# Title\n\n- one\n- two\n\nlast"


def test_tidy_lines_still_tidies_inside_a_line():
    assert sc.tidy_lines("  a   b\t\tc  ") == "a b c"


def test_tidy_lines_caps_a_stack_of_blank_lines_at_one():
    assert sc.tidy_lines("a\n\n\n\n\nb") == "a\n\nb"


def test_tidy_lines_on_empty_text_is_empty():
    assert sc.tidy_lines("   \n\n  \n") == ""


def test_the_flattening_join_is_gone_for_good():
    """The docstring still quotes it; no line of code may still run it."""
    src = (ROOT / "speak_clipboard.py").read_text(encoding="utf-8")
    code = [ln for ln in src.splitlines()
            if '" ".join(text.split())' in ln and not ln.lstrip().startswith("#")
            and "used to be" not in ln]
    assert code == []


# ------------------------------------------------------------- the page half


def test_the_page_sends_both_keys_at_both_save_sites():
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert page.count('overlay_rich: $("overlayRich").checked,') == 2
    assert page.count("overlay_rows: overlayRowsValue(),") == 2
    assert 'id="overlayRich"' in page
    assert 'id="overlayRows"' in page
    # Both controls must be in the list that saves on change, or the reader
    # ticks a box and nothing is written anywhere.
    assert '"overlayRich", "overlayRows"' in page


def test_the_page_clamps_the_row_box_on_the_way_out():
    """A cleared number input hands back "" and a typed one hands back 999.

    Either would be a 422 from the server, and the save that carried it also
    carried every other setting - so one bad keystroke would drop them all.
    """
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    fn = page.split("function overlayRowsValue()")[1].split("\n}")[0]
    assert "Math.max(1, Math.min(20" in fn
    assert "return 3;" in fn
