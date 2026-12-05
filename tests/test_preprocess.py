"""Tests for preprocess.py — deterministic markdown/terminal-noise filter.

TDD: written before preprocess.py existed, so every test failed on import
first, then the module was implemented until green.
"""

from __future__ import annotations

from preprocess import preprocess_text


# ── rule a: ANSI escapes ────────────────────────────────────────────────

def test_ansi_sgr_stripped():
    assert preprocess_text("\x1b[1mBold\x1b[0m text") == "Bold text"


def test_ansi_csi_color_stripped():
    assert preprocess_text("\x1b[32;1mGreen\x1b[0m plain") == "Green plain"


def test_ansi_cursor_hide_variant_stripped():
    assert preprocess_text("a\x1b[?25lb") == "ab"


# ── rule b: fenced code blocks (silent) ─────────────────────────────────

def test_fenced_block_removed_silently():
    out = preprocess_text("Hello\n```python\nprint(1)\n```\nWorld")
    assert out == "Hello\n\nWorld"   # the fence left a blank line, which is a pause


def test_fenced_block_alone_is_empty():
    assert preprocess_text("```py\ncode\n```") == ""


def test_fence_with_language_tag_removed():
    out = preprocess_text("before\n```js\nconst x = 1;\n```\nafter")
    assert out == "before\n\nafter"


# ── rule c: whole-line drops ────────────────────────────────────────────

def test_table_separator_row_dropped():
    out = preprocess_text("intro\n| --- | --- |\nmore")
    assert out == "intro\nmore"


def test_table_row_with_two_pipes_dropped():
    out = preprocess_text("intro\n| a | b |\nmore")
    assert out == "intro\nmore"


def test_single_pipe_shell_survives_as_words():
    assert preprocess_text("cat file | grep x") == "cat file grep x"


def test_horizontal_rules_dropped():
    assert preprocess_text("a\n---\nb") == "a\nb"
    assert preprocess_text("a\n***\nb") == "a\nb"
    assert preprocess_text("a\n===\nb") == "a\nb"


def test_diff_hunk_and_marked_lines_dropped():
    text = "@@ -1,3 +1,3 @@\n-old line\n+new line\n context kept"
    assert preprocess_text(text) == "context kept"


def test_diff_headers_dropped():
    text = "diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\nkept"
    assert preprocess_text(text) == "kept"


def test_minus_temperature_survives():
    assert preprocess_text("-5 °C") == "-5 °C"


def test_plus_phone_prefix_survives():
    assert preprocess_text("+421 901") == "+421 901"


def test_box_drawing_line_dropped():
    assert preprocess_text("a\n─────┼─────\nb") == "a\nb"


# ── rule d: URLs ────────────────────────────────────────────────────────

def test_url_removed_keeping_words():
    assert preprocess_text("see http://x.io now") == "see now"


def test_https_url_with_path_removed():
    assert preprocess_text("Visit https://example.com/a.b for more") == "Visit for more"


def test_url_trailing_sentence_punctuation_kept():
    # Only one trailing punctuation char is spared from the URL token.
    assert preprocess_text("Go to http://x.io. Next") == "Go to. Next"


# ── rule e: paths → basename ────────────────────────────────────────────

def test_windows_path_to_basename():
    assert preprocess_text(r"C:\src\app.py") == "app.py"


def test_posix_path_to_basename():
    assert preprocess_text("src/utils/parser.ts") == "parser.ts"


def test_file_line_citation_to_basename():
    assert preprocess_text("app.py:298") == "app.py"


def test_file_line_col_citation_to_basename():
    assert preprocess_text("parser.ts:10:5") == "parser.ts"


def test_backtick_wrapped_windows_path_to_basename():
    out = preprocess_text(
        "file at `C:\\Users\\alice\\Downloads\\5.23\\Dev_Description_Quick_Filter.html` done"
    )
    assert out == "file at Dev_Description_Quick_Filter.html done"


def test_backtick_wrapped_posix_path_to_basename():
    assert preprocess_text("see `src/utils/parser.ts` now") == "see parser.ts now"


def test_backtick_wrapped_file_line_citation_to_basename():
    assert preprocess_text("see `app.py:298` now") == "see app.py now"


def test_combined_acceptance_example():
    assert preprocess_text("**hi** `x` C:\\a\\b.py http://x.io") == "hi x b.py"


# ── rule f: inline markdown ─────────────────────────────────────────────

def test_bold_stripped():
    assert preprocess_text("**bold**") == "bold"


def test_underline_emphasis_stripped():
    assert preprocess_text("__under__") == "under"


def test_heading_prefix_stripped():
    assert preprocess_text("## Title") == "Title"


def test_bullet_marker_stripped():
    assert preprocess_text("- item") == "item"
    assert preprocess_text("* item") == "item"


def test_ordered_list_marker_stripped():
    assert preprocess_text("1. item") == "item"


def test_backticks_stripped_content_kept():
    assert preprocess_text("`code`") == "code"


# ── rule g: whitespace collapse ─────────────────────────────────────────

def test_repeated_whitespace_collapsed():
    assert preprocess_text("a   b\t\tc") == "a b c"


def test_blank_lines_capped_not_dropped():
    """Blank lines are the pause signal, so at most two of them survive.

    Three newlines mean "a heading just ended"; more says nothing extra.
    Dropping them, as this used to, made every pause the same length.
    """
    assert preprocess_text("a\n\nb") == "a\n\nb"
    assert preprocess_text("a\n\n\nb") == "a\n\n\nb"
    assert preprocess_text("a\n\n\n\n\n\nb") == "a\n\n\nb"
    assert preprocess_text("\n\na\n\n") == "a"


def test_empty_string():
    assert preprocess_text("") == ""


def test_whitespace_only_is_empty():
    assert preprocess_text("   \n  ") == ""


# ── enabled=False: byte-identical bypass ────────────────────────────────

def test_disabled_returns_input_unchanged():
    raw = "- `x`, see C:\\a\\b.py"
    assert preprocess_text(raw, enabled=False) == raw


# ── false-positive passthrough (byte-identical) ─────────────────────────

_PASSTHROUGH = [
    "and/or",
    "2024/05/01",
    "1/2",
    "24/7",
    "w/o",
    "3.14 is pi",
    "2024. Bol to dobrý rok",
    "2024 was a good year",
    "-5 °C bolo ráno",
    "+421 901 234 567",
    "Dobrý deň, ako sa máte?",
    "Príliš žltý kôň úpel ďábelské ódy.",
]


def test_false_positive_passthrough_block():
    for s in _PASSTHROUGH:
        assert preprocess_text(s) == s, f"passthrough changed: {s!r}"


# ── rule h: citation superscripts ─────────────────────────────────────

def test_citation_unicode_superscript_run_stripped():
    assert preprocess_text("Slovensko¹²") == "Slovensko"


def test_sup_digit_block_stripped():
    assert preprocess_text("a<sup>1</sup>b") == "ab"
    assert preprocess_text("<SUP ID=x>2</SUP>") == ""
    assert preprocess_text("a<SUP\nID=x>2</SUP>b") == "ab"


def test_sup_ordinal_content_kept():
    assert preprocess_text("5<sup>th</sup>") == "5th"


def test_sup_unclosed_and_stray_closing_stripped():
    assert preprocess_text("a<sup> stray") == "a stray"
    assert preprocess_text("a</sup> b") == "a b"


def test_citation_bracket_glued_and_spaced_stripped():
    assert preprocess_text("Slovensko[1]") == "Slovensko"
    assert preprocess_text("Slovensko [1]") == "Slovensko"


def test_citation_zero_index_stripped():
    assert preprocess_text("a[0]") == "a"


def test_footnote_marker_stripped():
    assert preprocess_text("x[^1]y") == "xy"


def test_footnote_def_line_deleted_with_newline():
    assert preprocess_text("[^1]: definition here\nafter def\n") == "after def"


def test_citation_trailing_punct_preserved():
    assert preprocess_text("veta[1].") == "veta."


def test_bracket_lookalikes_survive():
    assert preprocess_text("[2026]") == "[2026]"
    assert preprocess_text("[1,2]") == "[1,2]"
    assert preprocess_text("[text][1]") == "[text]"


def test_citation_three_digit_and_multi_digit_stripped():
    assert preprocess_text("see [404] now") == "see now"
    assert preprocess_text("a[12]") == "a"
    assert preprocess_text("[1] item") == "item"


def test_sup_comma_list_content_kept():
    assert preprocess_text("<sup>1,2</sup>") == "1,2"


def test_sup_unit_and_formula_guards_survive():
    assert preprocess_text("m²") == "m²"
    assert preprocess_text("M²") == "M²"
    assert preprocess_text("km²") == "km²"
    assert preprocess_text("E=mc²") == "E=mc²"
    assert preprocess_text("H₂O") == "H₂O"
    assert preprocess_text("H₂₀") == "H₂₀"
    assert preprocess_text("x⁴") == "x"
    assert preprocess_text("µm²") == "µm"


def test_citation_noregress_passthrough():
    assert preprocess_text("[TODO]") == "[TODO]"
    assert preprocess_text("ª") == "ª"
    assert preprocess_text("º") == "º"
    assert preprocess_text("ⁱ") == "ⁱ"
    assert preprocess_text("tâcheʰword") == "tâcheʰword"
