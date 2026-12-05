"""Markdown/terminal-noise filter — pure module, TTS pre-cleanup.

Public API:
    preprocess_text(text: str, enabled: bool = True) -> str

Pure module: no side effects on import, no app-state imports, stdlib ``re``
only. Runs BEFORE caps/clean/respell so downstream stages see clean prose.

Rules, in order (do not merge or reorder):
    a. Strip ANSI escape sequences (CSI/OSC variants) — defensive, for
       TUI screen-selection copies.
    b. Drop fenced code blocks entirely (opening ``` with optional
       language tag through closing ```), silently, including fences.
    c. Drop whole lines: markdown table rows (separator rows matching
       ``^\\s*\\|?(\\s*:?-+:?\\s*\\|)+\\s*$`` or any line with >=2 pipes;
       single-pipe lines survive with each lone ``|`` replaced by a
       space), horizontal rules (lines of only ``---``/``***``/``===``),
       diff artifacts (``@@`` hunks, ``+++``/``---``/``diff --git``
       headers, ``+``/``-`` lines only in confirmed diff context), and
       lines of only box-drawing characters.
    d. Remove http(s) URLs, keeping surrounding words.
    e. Replace file paths with their basename (``C:\\TTS\\app.py`` ->
       ``app.py``). Token-based: only tokens containing ``\\`` or ``/``
       whose final component has a file extension, plus bare
       ``name.ext:line`` citations. LIMIT: path tokens containing spaces
       are out of scope and pass through unchanged.
    f. Inline markdown: strip ``**``/``__``, heading ``#`` prefixes,
       line-start bullets and ``^\\d{1,2}\\.\\s`` ordered markers, and
       backticks (content kept).
     g. Collapse repeated whitespace/blank lines to a readable minimum.
     h. Strip citation/superscript noise: footnote-definition lines,
        digit-only <sup> blocks, Unicode superscript/subscript digit
        runs, inline [n]/[^n] markers (units like m² and H₂O survive;
        [2026]/[1,2]-style survivors are still read aloud).

Basename keeps its literal extension — ``.`` is never expanded to
``dot``; pronunciation is the TTS model's job.
"""

from __future__ import annotations

import re

_ANSI_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"  # CSI sequences (SGR colors et al.)
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC sequences
    r"|\x1b[@-_]",  # single-char escape sequences
)

_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```.*$", re.DOTALL)

_TABLE_SEP_RE = re.compile(r"^\s*\|?(\s*:?-+:?\s*\|)+\s*$")
_HR_RE = re.compile(r"^\s*([-*_=])\1{2,}\s*$")

_BOX_CHARS = frozenset(
    "─│┌┐└┘├┤┬┴┼═║╔╗╚╝╒╓╕╖╘╙╛╜╞╟╠╡╢╣╤╥╦╧╨╩╪╫╬"
    "░▒▓█▄▀■□▪▫"
)

_URL_RE = re.compile(r"https?://\S+")
_URL_TRAIL_PUNCT = frozenset(".,;:!?)")

_PATH_LINE_RE = re.compile(r":\d+(:\d+)?$")
_PATH_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,5}$")
_BARE_FILE_LINE_RE = re.compile(r"^[\w.\-]+\.[A-Za-z0-9]{1,5}:\d+(:\d+)?$")
_TOKEN_EDGE_RE = re.compile(r"^([(\[\"'“‘`]*)(.+?)([.,;:!?)\]\"'”’`]*)$")

_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_HEADING_TRAIL_RE = re.compile(r"(?m)\s+#{1,6}\s*$")
_BULLET_RE = re.compile(r"(?m)^\s*[-*+]\s+")
#: A quote arrow is a marker like a bullet or a hash, and rule f missed it -
#: so "> he said" was read out loud with the arrow in it. Nested arrows count
#: as one: ">>" is a quote of a quote, not two things to say.
_QUOTE_RE = re.compile(r"(?m)^\s*>+\s?")
_ORDERED_RE = re.compile(r"(?m)^\s*\d{1,2}\.\s+")

_WS_RUN_RE = re.compile(r"[ \t]+")

_SUP_DIGIT_RE = re.compile(r"<sup\b[^>]*>\s*\d{1,3}\s*</sup>", re.IGNORECASE | re.DOTALL)
_SUP_OPEN_RE = re.compile(r"<sup\b[^>]*>", re.IGNORECASE)
_SUP_CLOSE_RE = re.compile(r"</sup\s*>", re.IGNORECASE)

_SUP_RUN_RE = re.compile("[\u00b9\u00b2\u00b3\u2070\u2074-\u2079]+")
_SUP23_RE = re.compile("[\u00b2\u00b3\u2072\u2073]+")
_KEEP_TAIL_RE = re.compile(r"(?<![\u00b5\u03bc])(?:km|cm|mm|dm|m|[A-Za-z])$", re.IGNORECASE)
_SUB_RUN_RE = re.compile("[\u2080-\u2089]+")

_FOOTNOTE_DEF_RE = re.compile(r"^[ ]{0,3}\[\^\d{1,3}\]:[^\r\n]*\r?\n?", re.MULTILINE)
_BRACK_CARET_RE = re.compile(r"\[\^\d{1,3}\]")
_BRACK_NUM_RE = re.compile(r"\[\d{1,3}\]")
_PUNCT_SPACE_RE = re.compile(r"[ \t]+([.,;:!?])")


def _strip_ansi(text: str) -> str:
    """Rule a: remove ANSI escape sequences."""
    return _ANSI_RE.sub("", text)


def _drop_fences(text: str) -> str:
    """Rule b: remove fenced code blocks silently, including fences."""
    text = _FENCE_RE.sub("", text)
    return _UNCLOSED_FENCE_RE.sub("", text)


def _is_diff_header(line: str) -> bool:
    s = line.lstrip()
    if _HR_RE.match(line):
        return False  # bare horizontal rule, never a diff header
    return (
        s.startswith("@@")
        or (s.startswith("+++") and len(s.strip()) > 3)
        or (s.startswith("---") and len(s.strip()) > 3)
        or s.startswith("diff --git")
    )


def _drop_lines(text: str) -> str:
    """Rule c: drop table/HR/diff/box-drawing lines; spare single pipes."""
    lines = text.split("\n")
    header_idx = {i for i, ln in enumerate(lines) if _is_diff_header(ln)}
    kept: list[str] = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            kept.append(line)
            continue
        if _TABLE_SEP_RE.match(line) or line.count("|") >= 2:
            continue
        if _HR_RE.match(line):
            continue
        if _is_diff_header(line):
            continue
        stripped = line.lstrip()
        if stripped.startswith("@@"):
            continue
        if stripped[:1] in "+-":
            # +/- lines die ONLY in confirmed diff context (a +++/---
            # header within ±3 lines); otherwise they survive untouched.
            if any(abs(i - h) <= 3 for h in header_idx):
                continue
            kept.append(line)
            continue
        if all(ch in _BOX_CHARS or ch.isspace() for ch in s):
            continue
        if line.count("|") == 1:
            line = line.replace("|", " ")
        kept.append(line)
    return "\n".join(kept)


def _strip_urls(text: str) -> str:
    """Rule d: remove URLs, sparing one trailing sentence-punctuation char."""

    def _repl(m: re.Match[str]) -> str:
        url = m.group(0)
        if url and url[-1] in _URL_TRAIL_PUNCT:
            return url[-1]
        return ""

    return _URL_RE.sub(_repl, text)


def _basename_token(token: str) -> str:
    """Rule e on one whitespace-delimited token."""
    m = _TOKEN_EDGE_RE.match(token)
    if not m:
        return token
    lead, core, trail = m.groups()
    if "://" in core:
        return token  # URL case — rule d owns it
    if "\\" in core or "/" in core:
        final = re.split(r"[\\/]", core)[-1]
        final = _PATH_LINE_RE.sub("", final)
        if _PATH_EXT_RE.search(final):
            return lead + final + trail
        return token
    if _BARE_FILE_LINE_RE.match(core):
        return lead + _PATH_LINE_RE.sub("", core) + trail
    return token


def _paths_to_basenames(text: str) -> str:
    """Rule e: replace path-shaped tokens with their basename."""
    return re.sub(r"\S+", lambda m: _basename_token(m.group(0)), text)


def _strip_inline_markdown(text: str) -> str:
    """Rule f: strip inline markers, keep words."""
    text = _HEADING_RE.sub("", text)
    text = _HEADING_TRAIL_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _ORDERED_RE.sub("", text)
    text = _QUOTE_RE.sub("", text)
    text = text.replace("**", "").replace("__", "")
    return text.replace("`", "")


def _sup_repl(m: re.Match[str]) -> str:
    """Rule h helper: keep ²/³ glued to a unit stem or Latin letter."""
    run = m.group(0)
    if _SUP23_RE.fullmatch(run) and _KEEP_TAIL_RE.search(m.string[: m.start()]):
        return run
    return ""


def _sub_repl(m: re.Match[str]) -> str:
    """Rule h helper: keep subscript runs glued to an alnum (H₂O)."""
    prev = m.string[: m.start()]
    if prev and prev[-1].isalnum():
        return m.group(0)
    return ""


def _strip_citations(text: str) -> str:
    """Rule h: strip citation/superscript noise, keep units and formulas."""
    text = _FOOTNOTE_DEF_RE.sub("", text)
    text = _SUP_DIGIT_RE.sub("", text)
    text = _SUP_OPEN_RE.sub("", text)
    text = _SUP_CLOSE_RE.sub("", text)
    text = _SUP_RUN_RE.sub(_sup_repl, text)
    text = _SUB_RUN_RE.sub(_sub_repl, text)
    text = _BRACK_CARET_RE.sub("", text)
    text = _BRACK_NUM_RE.sub("", text)
    return _PUNCT_SPACE_RE.sub(r"\1", text)


def _collapse_whitespace(text: str) -> str:
    """Rule g: collapse whitespace runs, and blank-line runs to at most two.

    Blank lines are kept, not dropped. A run of one, two or three newlines is
    how ``structure.py`` says "pause for a line, a paragraph, a heading", and
    dropping them here made every pause the same length. A longer run says
    nothing more than three, so it is capped.
    """
    lines = [_WS_RUN_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    out: list[str] = []
    blanks = 0
    for line in lines:
        if line:
            out.append(line)
            blanks = 0
        elif out and blanks < 2:             # never lead with a blank line
            out.append(line)
            blanks += 1
    while out and not out[-1]:
        out.pop()
    return "\n".join(out)


def preprocess_text(text: str, enabled: bool = True) -> str:
    """Clean markdown/terminal noise from *text* before TTS.

    ``enabled=False`` returns *text* unchanged (byte-identical).
    """
    if not enabled:
        return text
    if not text:
        return ""
    text = _strip_ansi(text)
    text = _drop_fences(text)
    text = _drop_lines(text)
    text = _strip_urls(text)
    text = _paths_to_basenames(text)
    text = _strip_inline_markdown(text)
    text = _strip_citations(text)
    return _collapse_whitespace(text)


def display_text(text: str, enabled: bool = True) -> str:
    """Markdown kept for the reading view; the audio path stays clean.

    ``preprocess_text`` strips inline markers (rule f) so nothing meta is
    ever spoken. The reading view wants those markers back, so this is the
    same cleanup with rule f skipped: ANSI, fenced code, table/HR/diff lines,
    URLs, path basenames, citations and whitespace are handled exactly as for
    speech, which keeps the two texts split into the same sentence-shaped
    pieces and word-aligned — while ``**bold**``, ``# headings``, backticks
    and bullet markers survive here for the client-side renderer.

    ``enabled=False`` returns *text* unchanged (byte-identical).
    """
    if not enabled:
        return text
    if not text:
        return ""
    text = _strip_ansi(text)
    text = _drop_fences(text)
    text = _drop_lines(text)
    text = _strip_urls(text)
    text = _paths_to_basenames(text)
    text = _strip_citations(text)
    return _collapse_whitespace(text)
