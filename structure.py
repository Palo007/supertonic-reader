"""Reading structure — layout turned into pause length.

    annotate(text: str, enabled: bool = True) -> str
    blocks(text: str) -> list[tuple[str, int]]

A line break, a blank line and a heading all mean "wait a moment", and the
wait is not the same length. This module is the only place that decides
which is which.

It carries the answer in **runs of newlines**, because a newline is the one
mark that survives the whole text pipeline unharmed — ``normalize``,
``caps``, ``clean_text`` and ``respell`` all leave it alone, while any
sentinel character of our own would be dropped by ``clean_text`` as
something the engine cannot say::

    1 newline  -> line break     2 -> blank line     3 or more -> a heading

So ``annotate`` never removes or rewrites a word. It only *adds* newlines,
which makes it safe to run first, ahead of ``preprocess``.

``markdown-it-py`` reads the text when it is installed. It is worth the
dependency because it finds what a line regex cannot: setext headings
(a title over ``====``), headings inside a quote or a list, and — the one
that really matters — it refuses to call ``# comment`` a heading when the
line sits inside a fenced code block. Without the library a regex does the
same job for plain ``#`` headings only, so the app still runs offline with
one dependency less.

``blocks`` reads the runs back. It also undoes a newline that was never a
pause at all: hard-wrapped prose, where a single break falls in the middle
of a sentence. See ``_ENDS_UNIT``.
"""

from __future__ import annotations

import re

try:                                  # optional: the app runs without it
    from markdown_it import MarkdownIt
except ImportError:                   # pragma: no cover - depends on the venv
    MarkdownIt = None                 # type: ignore[assignment]

# "# Title", up to three spaces of indent, one to six hashes
_ATX_RE = re.compile(r"^\s{0,3}#{1,6}(\s|$)")
# the underline of a setext heading: "====" or "----"
_SETEXT_RE = re.compile(r"^\s{0,3}(=+|-{2,})\s*$")

# A line that ends on one of these has finished saying something, so the
# newline after it is a real pause. Anything else, followed by a lower-case
# start, is a sentence that was merely wrapped by the editor window.
_ENDS_UNIT = re.compile(r"""[.!?:;…"'’”)\]]\s*$""")

# A line that starts a unit of its own is never the tail of a wrapped
# sentence, however it begins. Bullets are the reason: "- bullet two" starts
# in lower case and the line above it ends without a full stop, so without
# this test the two bullets were read as one sentence.
_LIST_RE = re.compile(r"^\s{0,3}([-*+]|\d{1,2}[.)])\s")
_QUOTE_RE = re.compile(r"^\s{0,3}>")

_MD = MarkdownIt("commonmark") if MarkdownIt is not None else None


def _heading_ends_md(text: str) -> set[int]:
    """Line numbers that finish a heading, as markdown-it sees them."""
    ends: set[int] = set()
    for token in _MD.parse(text):                     # type: ignore[union-attr]
        if token.type == "heading_open" and token.map:
            ends.add(token.map[1] - 1)                # last line of the heading
    return ends


def _heading_ends_re(lines: list[str]) -> set[int]:
    """The same, by regex, for plain ``#`` and setext headings only."""
    ends: set[int] = set()
    for i, line in enumerate(lines):
        if _ATX_RE.match(line):
            ends.add(i)
        elif (_SETEXT_RE.match(line) and i
              and lines[i - 1].strip() and not _ATX_RE.match(lines[i - 1])):
            ends.add(i)
    return ends


def heading_ends(text: str) -> set[int]:
    """Zero-based line numbers on which a heading ends."""
    lines = text.split("\n")
    if _MD is not None:
        try:
            return _heading_ends_md(text)
        except Exception:                    # a parser fault must not stop TTS
            pass
    return _heading_ends_re(lines)


def _is_wrapped_tail(prev: str, line: str) -> bool:
    """True when *line* is the rest of the sentence started on *prev*.

    Hard-wrapped prose puts a newline in the middle of a sentence, and that
    newline is not a pause. The test is the pair: the line above did not
    finish a thought, the line below starts in lower case, and neither of
    them is a heading, a quote or a list item.
    """
    return bool(
        prev.strip() and line.strip()
        and not _LIST_RE.match(line) and not _QUOTE_RE.match(line)
        and not _ATX_RE.match(line) and not _SETEXT_RE.match(line)
        and not _ENDS_UNIT.search(prev)
        and line.lstrip()[:1].islower()
    )


def annotate(text: str, enabled: bool = True) -> str:
    """Give every heading two blank lines, and join the wrapped lines back up.

    ``enabled=False`` returns *text* unchanged (byte-identical). No word is
    ever deleted: the ``#`` marks stay for ``preprocess`` to strip. This is
    the only place that can judge a line break, because it is the only place
    that still sees the markdown saying what each line is.
    """
    if not enabled or not text:
        return text

    lines = text.split("\n")
    ends = heading_ends(text)

    out: list[str] = []
    last = -2                                # original line number now at out[-1]
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if (last == i - 1 and out and (i - 1) not in ends
                and _is_wrapped_tail(out[-1], line)):
            out[-1] = f"{out[-1].rstrip()} {line.strip()}"
        else:
            out.append(line)
        last = i

        if i in ends and line.strip():
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1                       # swallow the blank lines already there
            out.extend(["", ""])             # exactly two -> three newlines
            last = -2
            i = j
            continue
        i += 1
    return "\n".join(out)


def _raw_blocks(text: str):
    """Yield (line, how many newlines follow it)."""
    pos = 0
    for m in re.finditer(r"[^\S\n]*\n\s*", text):
        yield text[pos:m.start()], m.group(0).count("\n")
        pos = m.end()
    yield text[pos:], 0


def blocks(text: str) -> list[tuple[str, int]]:
    """The pieces a pause can sit between, with the newline run after each.

    ``annotate`` joined the wrapped lines already, upstream, so every newline
    that reaches here is a real pause.
    """
    out: list[tuple[str, int]] = []
    for body, newlines in _raw_blocks(text):
        body = " ".join(body.split())
        if body:
            out.append((body, newlines))
    return out
