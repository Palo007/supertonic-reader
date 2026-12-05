"""Layout turned into pause length — structure.py plus the splitter it feeds.

The pauses are carried by runs of newlines, so most of these tests assert on
newlines rather than on words. The end-to-end ones run the real front of the
pipeline, ``annotate -> preprocess -> split_with_pauses``, because that is
where a lost newline would actually hurt.
"""

import pytest

from app import (PAUSE_HEADING, PAUSE_LINE, PAUSE_PARAGRAPH, PAUSE_SENTENCE,
                 split_for_playback, split_with_pauses)
from preprocess import preprocess_text
from structure import annotate, blocks, heading_ends


def spoken(text: str):
    """The pieces and their pauses, as /api/segments would produce them."""
    return split_with_pauses(preprocess_text(annotate(text)))


# ── annotate: headings get three newlines ───────────────────────────────

def test_heading_gets_two_blank_lines():
    assert annotate("# Title\nBody") == "# Title\n\n\nBody"


def test_heading_blank_lines_are_not_doubled():
    assert annotate("# Title\n\n\n\nBody") == "# Title\n\n\nBody"


def test_setext_heading_found():
    assert annotate("Title\n=====\nBody") == "Title\n=====\n\n\nBody"


def test_hash_inside_a_fence_is_not_a_heading():
    text = "Real text\n```\n# not a heading\n```\nMore"
    assert annotate(text) == text


def test_disabled_is_byte_identical():
    text = "# Title\nBody\n"
    assert annotate(text, enabled=False) == text


def test_plain_text_is_left_alone():
    text = "Just one line."
    assert annotate(text) == text


def test_heading_ends_names_the_last_line():
    assert heading_ends("# One\nbody\n## Two\n") == {0, 2}


# ── annotate: wrapped lines are joined back up ──────────────────────────

def test_wrapped_sentence_is_joined():
    out = annotate("a sentence that keeps\ngoing over the edge.")
    assert out == "a sentence that keeps going over the edge."


def test_sentence_end_is_not_joined():
    text = "One sentence.\nAnother line."
    assert annotate(text) == text


def test_capital_start_is_not_joined():
    text = "No full stop here\nBut a capital starts."
    assert annotate(text) == text


def test_bullets_are_never_joined():
    text = "- bullet one\n- bullet two"
    assert annotate(text) == text


def test_quote_is_never_joined():
    text = "some words\n> quoted line"
    assert annotate(text) == text


def test_wrap_join_stops_at_a_blank_line():
    text = "some words\n\nand more words"
    assert annotate(text) == text


# ── blocks: reading the newline runs back ───────────────────────────────

@pytest.mark.parametrize("text, want", [
    ("a\nb", [("a", 1), ("b", 0)]),
    ("a\n\nb", [("a", 2), ("b", 0)]),
    ("a\n\n\nb", [("a", 3), ("b", 0)]),
    ("a  \n   \n  b", [("a", 2), ("b", 0)]),
])
def test_blocks_count_newlines(text, want):
    assert blocks(text) == want


def test_blocks_drop_empty_lines():
    assert blocks("\n\na\n\n") == [("a", 2)]


# ── the splitter: one pause per piece ───────────────────────────────────

def test_pauses_match_segments_one_for_one():
    segs, pauses = split_with_pauses("One line.\nTwo line.\n\nThree.")
    assert len(segs) == len(pauses)


def test_line_break_is_longer_than_a_sentence():
    assert PAUSE_SENTENCE < PAUSE_LINE < PAUSE_PARAGRAPH < PAUSE_HEADING


def test_split_for_playback_still_returns_only_text():
    out = split_for_playback("One line.\nTwo line.")
    assert out == ["One line.", "Two line."]


def test_a_long_sentence_still_splits_and_keeps_its_pauses():
    long = ("slovo " * 120).strip() + "."
    segs, pauses = split_with_pauses(long)
    assert len(segs) > 1
    assert len(segs) == len(pauses)
    assert pauses[-1] == PAUSE_SENTENCE


# ── end to end ──────────────────────────────────────────────────────────

def test_heading_gets_the_longest_pause():
    segs, pauses = spoken("# Big Title\n\nFirst sentence here.")
    assert segs[0] == "Big Title"
    assert pauses[0] == PAUSE_HEADING


def test_a_bare_line_break_still_pauses():
    segs, pauses = spoken("First line here.\nSecond line here.")
    assert segs == ["First line here.", "Second line here."]
    assert pauses[0] == PAUSE_LINE


def test_a_blank_line_pauses_longer_than_a_line_break():
    _, pauses = spoken("First line.\nSecond line.\n\nThird line.")
    assert pauses[0] == PAUSE_LINE
    assert pauses[1] == PAUSE_PARAGRAPH


def test_bullets_stay_apart():
    segs, _ = spoken("- bullet one\n- bullet two")
    assert segs == ["bullet one", "bullet two"]


def test_hard_wrapped_paragraph_is_read_as_one_sentence():
    segs, _ = spoken("This sentence was wrapped by the\n"
                     "editor and must not be cut in two.")
    assert segs == ["This sentence was wrapped by the editor "
                    "and must not be cut in two."]


def test_preprocess_disabled_keeps_the_text_readable():
    """No structure pass, but nothing may break either."""
    text = "# Title\nBody here."
    segs, pauses = split_with_pauses(preprocess_text(annotate(text, False),
                                                     enabled=False))
    assert segs and len(segs) == len(pauses)
