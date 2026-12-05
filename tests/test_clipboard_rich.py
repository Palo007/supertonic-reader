"""Finding the formatting again, and never changing a word while doing it.

The reading card could draw headings and bullets from the day it shipped, and
drew none, because almost nothing anybody copies carries markdown markers.
The formatting was on the clipboard the whole time - in the HTML flavour,
which nothing read.

So the risk this file is really about is not "does the converter work". It is
that a **display** feature reached into the text that gets **spoken**. Every
test below that says "same words" is guarding that one line.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clipboard_rich as cr                    # noqa: E402
import overlay                                 # noqa: E402
import preprocess                              # noqa: E402
import speak_clipboard as sc                   # noqa: E402


def _cf(fragment: str) -> str:
    """A `CF_HTML` payload the way Windows really hands one over."""
    return ("Version:0.9\r\nStartHTML:00000097\r\nEndHTML:00000200\r\n"
            "StartFragment:00000131\r\nEndFragment:00000160\r\n"
            "SourceURL:https://example.com/page\r\n"
            "<html><body>\r\n<!--StartFragment-->" + fragment +
            "<!--EndFragment-->\r\n</body></html>")


# ------------------------------------------------------ the CF_HTML envelope


def test_only_the_selected_fragment_is_read():
    """The payload carries the whole page; only the selection was copied.

    Taking the lot would read a site's navigation menu out loud.
    """
    raw = _cf("<h2>chosen</h2>")
    raw = raw.replace("<html><body>", "<html><body><h1>menu links</h1>")
    out = cr.html_to_markdown(raw)
    assert "chosen" in out and "menu" not in out


def test_html_with_no_fragment_markers_still_parses():
    assert cr.html_to_markdown("<h2>Title</h2><p>body</p>") == "## Title\n\nbody"


def test_rubbish_in_gives_nothing_out_rather_than_an_exception():
    for bad in ("", "   ", "not html at all", "<<<>>>", None):
        assert cr.html_to_markdown(bad) == ""


def test_html_with_no_shape_in_it_says_so():
    """Paragraphs alone are not formatting.

    Answering with the reflowed words would claim a shape was found and shut
    the layout rule out of its turn, for no gain at all.
    """
    assert cr.html_to_markdown("<p>one</p><p>two</p>") == ""
    assert cr.html_to_markdown("<div><span>plain</span></div>") == ""


# ------------------------------------------------------------ the conversion


@pytest.mark.parametrize("html,want", [
    ("<h1>A</h1>", "# A"),
    ("<h2>A</h2>", "## A"),
    ("<h3>A</h3>", "### A"),
    ("<h6>A</h6>", "###### A"),
    ("<p>a <b>bold</b> b</p>", "a **bold** b"),
    ("<p>a <strong>bold</strong> b</p>", "a **bold** b"),
    ("<p>a <code>x</code> b</p>", "a `x` b"),
    ("<blockquote>said</blockquote>", "> said"),
    ("<ul><li>one</li><li>two</li></ul>", "- one\n- two"),
    # An <ol>'s number used to be dropped (a bare "-", like <ul>), which made
    # every digit `same_words()` still finds in the plain text a WORD the
    # markup was missing - failing the gate and losing the whole document's
    # formatting, not just this list. The number has to survive.
    ("<ol><li>one</li><li>two</li></ol>", "1. one\n2. two"),
])
def test_the_shapes_the_card_can_draw(html, want):
    assert cr.html_to_markdown(html) == want


def test_italic_is_never_emitted_and_that_is_the_point():
    """A single `*` is the one marker the speech pipeline cannot take back.

    Rule f strips `#`, bullets, `**`, `__`, backticks and `>`. It leaves a
    lone `*` alone on purpose - `2 * 3 and 4 * 5` would lose its stars - so
    emitting `*slant*` would have the engine read the stars out loud.
    """
    out = cr.html_to_markdown("<h3>H</h3><p>an <em>emphasised</em> word</p>")
    assert out.endswith("an emphasised word")
    assert "*" not in out


def test_every_marker_this_emits_is_one_rule_f_takes_back():
    """The invariant behind the rule above, checked rather than asserted.

    Convert, then run the SPEECH pipeline over the result: not one marker
    character may survive to the engine.
    """
    html = ("<h2>Title</h2><p>a <b>bold</b> and <code>code</code> word</p>"
            "<ul><li>one</li><li>two</li></ul><blockquote>said</blockquote>")
    spoken = preprocess.preprocess_text(cr.html_to_markdown(html))
    for marker in ("#", "**", "`", ">", "- "):
        assert marker not in spoken, (marker, spoken)
    for word in ("Title", "bold", "code", "one", "two", "said"):
        assert word in spoken


def test_script_and_style_text_is_never_spoken():
    out = cr.html_to_markdown(
        "<style>body{color:red}</style><h3>real words</h3><script>alert(1)</script>")
    assert out == "### real words"


def test_an_empty_bold_leaves_no_stray_stars():
    """`<b></b>` is common in pasted HTML, and `****` breaks the next pair."""
    assert "*" not in cr.html_to_markdown("<h3>H</h3><p>a <b></b> b</p>")


def test_a_nested_list_still_ends_up_as_flat_items():
    out = cr.html_to_markdown("<ul><li>one<ul><li>deep</li></ul></li><li>two</li></ul>")
    assert all(ln.startswith("- ") for ln in out.splitlines() if ln)


def test_a_pre_block_keeps_its_words_and_gains_no_markers():
    out = cr.html_to_markdown("<h3>H</h3><pre>a <b>b</b> c</pre>")
    assert "*" not in out and "a" in out and "c" in out


def test_two_list_items_are_neighbours_not_two_paragraphs():
    """A blank line between bullets is a paragraph pause inside one list."""
    assert cr.html_to_markdown("<ul><li>a</li><li>b</li></ul>") == "- a\n- b"


# --------------------------------------------------------- the words gate


def test_same_words_ignores_every_marker():
    assert cr.same_words("# Title\n\n- **one**", "Title\n\none")


def test_same_words_notices_a_missing_word():
    assert not cr.same_words("Title one", "Title one two")


def test_same_words_notices_an_added_url():
    assert not cr.same_words("see [docs](https://x.example)", "see docs")


def test_same_words_ignores_case():
    assert cr.same_words("TITLE", "title")


# ------------------------------------------------------------- the picker


def test_html_wins_when_it_agrees_with_the_plain_text():
    plain = "Title\n\nbody words"
    markup, source = cr.pick_markup(plain, _cf("<h2>Title</h2><p>body words</p>"))
    assert source == "html" and markup.startswith("## Title")


def test_html_that_says_something_else_is_refused():
    """The whole safety valve, in one test.

    A converter that lost or gained a word would change what is READ OUT
    LOUD. When the words disagree the plain text is used, and the formatting
    is simply not shown.
    """
    plain = "Title\n\nbody words"
    markup, source = cr.pick_markup(plain, _cf("<h2>Something else entirely</h2>"))
    assert source != "html"


def test_layout_is_the_fallback_when_there_is_no_html():
    plain = "My Title\n\nA sentence goes here.\n\n\u2022 one\n\u2022 two"
    markup, source = cr.pick_markup(plain, "")
    assert source == "layout"
    assert markup.startswith("## My Title")
    assert "- one" in markup and "- two" in markup
    assert cr.same_words(markup, plain)


def test_a_numbered_list_keeps_its_digits_and_survives_same_words():
    """The bug: the layout route dropped the number ("1. " -> "- "), and
    `same_words()` then saw a missing word and refused the WHOLE document -
    including the correctly-detected heading in front of the list.
    """
    plain = "Steps\n\n1. First thing\n2. Second thing\n"
    markup, source = cr.pick_markup(plain, "")
    assert source == "layout"
    assert markup == "## Steps\n\n1. First thing\n2. Second thing"
    assert cr.same_words(markup, plain)


def test_an_html_ordered_list_keeps_its_digits_and_survives_same_words():
    """The same defect, reached through the HTML route: an `<ol>` used to
    emit a bare "-" per `<li>`, dropping the number `<ol>` renderers, browsers'
    plain-text fallback and `same_words()` all agree is really there."""
    plain = "Steps\n\n1. First thing\n2. Second thing"
    html = _cf("<h2>Steps</h2><ol><li>First thing</li><li>Second thing</li></ol>")
    markup, source = cr.pick_markup(plain, html)
    assert source == "html"
    assert markup == "## Steps\n\n1. First thing\n2. Second thing"
    assert cr.same_words(markup, plain)


def test_plain_prose_is_left_completely_alone():
    plain = "The card could not show headings.\nIt threw away line breaks."
    assert cr.pick_markup(plain, "") == ("", "")


def test_one_short_line_is_not_a_heading():
    """The commonest clipboard there is: a path, a name, a URL.

    A heading needs something to be the heading of, and drawing every
    one-line copy big and bold is exactly the guess this must not make.
    """
    assert cr.pick_markup(r"C:\Users\alice\Documents\file.html", "") == ("", "")
    assert cr.pick_markup("Example", "") == ("", "")


def test_a_sentence_alone_between_blanks_is_not_a_heading():
    plain = "This line ends in a full stop.\n\nAnd another one here.\n\nAnd more."
    markup, _ = cr.pick_markup(plain, "")
    assert "##" not in markup


def test_a_long_line_alone_between_blanks_is_not_a_heading():
    long_line = " ".join("word%d" % i for i in range(cr.HEADING_MAX_WORDS + 3))
    plain = long_line + "\n\nsomething after it"
    markup, _ = cr.pick_markup(plain, "")
    assert "##" not in markup


def test_a_plain_hyphen_is_not_a_bullet():
    """A hyphen starts a sentence far more often than it starts a list."""
    plain = "- not a list\n\nreally not"
    markup, source = cr.pick_markup(plain, "")
    # Nothing found: not a bullet, and not a heading either. The plain text
    # is read and drawn exactly as it was copied.
    assert (markup, source) == ("", "")


def test_empty_text_asks_for_nothing():
    assert cr.pick_markup("", "<h1>x</h1>") == ("", "")
    assert cr.pick_markup("   ", "") == ("", "")


# ---------------------------------------------- what the card ends up drawing


def test_the_markers_round_trip_into_the_card_renderer():
    """End to end on the pure side: HTML in, drawable shapes out."""
    md = cr.html_to_markdown(
        "<h3>Head</h3><p>a <b>bold</b> word</p><ul><li>item</li></ul>"
        "<blockquote>said</blockquote>")
    shapes = [overlay.md_runs(ln)[1] for ln in md.splitlines() if ln]
    assert shapes == ["h3", "", "li", "quote"]


# ------------------------------------------------------- the reader's guards


def _reader(**live):
    cfg = dict(sc.DEFAULTS)
    cfg["server"] = "http://127.0.0.1:7860"
    r = sc.Reader(cfg)
    r.live.update(live)
    return r


HTML = _cf("<h2>Title</h2><p>body words</p>")
PLAIN = "Title\n\nbody words"


def test_rich_off_sends_the_plain_text_untouched():
    r = _reader(overlay_rich=False, preprocess_enabled=True)
    assert r._markup_for(PLAIN, HTML) == PLAIN


def test_preprocess_off_sends_the_plain_text_untouched():
    """Markers only stay unspoken because rule f removes them.

    With the markdown cleanup switched off a heading would be read as "hash
    hash Title", so the markers must never be added in the first place.
    """
    r = _reader(overlay_rich=True, preprocess_enabled=False)
    assert r._markup_for(PLAIN, HTML) == PLAIN


def test_rich_on_puts_the_shape_back():
    r = _reader(overlay_rich=True, preprocess_enabled=True)
    assert r._markup_for(PLAIN, HTML).startswith("## Title")


def test_rich_on_with_no_html_falls_back_to_the_layout():
    r = _reader(overlay_rich=True, preprocess_enabled=True)
    plain = "My Title\n\nA sentence goes here.\n\n\u2022 one\n\u2022 two"
    assert r._markup_for(plain, "").startswith("## My Title")


def test_a_converter_that_explodes_costs_the_formatting_and_nothing_else():
    r = _reader(overlay_rich=True, preprocess_enabled=True)
    import clipboard_rich
    real = clipboard_rich.pick_markup
    try:
        clipboard_rich.pick_markup = lambda *a, **k: 1 / 0
        assert r._markup_for(PLAIN, HTML) == PLAIN
    finally:
        clipboard_rich.pick_markup = real


def test_handle_speak_carries_the_html_off_the_seam(monkeypatch):
    """`text_fn` is a test seam that answers with a bare string.

    The HTML rides on the function, the way `api_summarize.warning` does, so
    a stub that knows nothing about it reports no markup instead of crashing.
    """
    seen = {}

    class _R:
        cfg = {"server": ""}
        live = {}

        def start(self, text, html=""):
            seen["text"], seen["html"] = text, html

    def _fn():
        return "words"
    _fn.html = "<h1>words</h1>"
    sc.handle_speak(_R(), text_fn=_fn)
    assert seen == {"text": "words", "html": "<h1>words</h1>"}


def test_a_seam_with_no_html_attribute_reports_none(monkeypatch):
    seen = {}

    class _R:
        cfg = {"server": ""}
        live = {}

        def start(self, text, html=""):
            seen["html"] = html

    sc.handle_speak(_R(), text_fn=lambda: "words")
    assert seen["html"] == ""


def test_a_summary_is_never_given_markup():
    """Summarizer prose is new text, not the clipboard - it has no shape.

    `start()` defaults `html` to "", so the summarize lane cannot pick up the
    formatting of whatever happened to be copied.
    """
    import inspect
    src = inspect.getsource(sc.handle_summarize)
    assert "reader.start(" in src
    assert "html=" not in src and ".html" not in src
