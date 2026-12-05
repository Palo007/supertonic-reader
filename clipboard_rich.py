"""Getting the formatting back, from a clipboard that seems to have none.

The reading card can draw headings, bullets and bold - `overlay.md_runs()`
reads them off markdown markers, the same markers `/api/segments` hands back
in its `display` list. And then nothing was ever drawn, because almost
nothing anybody copies **has** those markers.

Measured on a real clipboard: a selection copied out of a chat window held
789 characters of plain text with no `#`, no `-` and no `**` anywhere in it -
and, on the very same clipboard, an HTML flavour holding `h3` four times,
`strong` twice and `code` once. Windows had the formatting the whole time.
The reader was asking the wrong flavour for it.

So this module is two answers to "what shape was this text?", in the order
they deserve to be believed:

**A. The HTML flavour (`CF_HTML`), when the source app put one there.**
   This is not a guess. It is the formatting the source really had, written
   by the program the text came from - Chrome, a chat window, Word, Outlook,
   a PDF reader. `html_to_markdown()` turns it into the markers the rest of
   the pipeline already speaks.

**B. The layout, when there is no HTML.** A line on its own with a blank
   line under it and no full stop at the end is a heading, and a line that
   starts with a real bullet character is a list item. This IS a guess, and
   it is deliberately a timid one - see `layout_to_markdown()`.

And one rule over both of them, `same_words()`: a markup version is only
accepted when it says **exactly the same words** as the plain text. The
markers are not words, so a faithful conversion passes it untouched; a
converter that dropped a paragraph, doubled a heading or spelled a link's URL
out loud fails it and the plain text is used instead. That is what keeps a
display-only feature from ever changing what is read out loud.

Stdlib only, and nothing here touches the clipboard - `speak_clipboard` owns
that. These are pure functions on strings, so they can all be tested without
a clipboard, a window or Windows.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

#: Blocks that become a markdown line of their own.
_HEADINGS = {"h1": "#", "h2": "##", "h3": "###",
             "h4": "####", "h5": "#####", "h6": "######"}
_BREAKS = {"p", "div", "tr", "section", "article", "header", "footer",
           "figure", "figcaption", "table", "thead", "tbody", "dl", "dt", "dd"}
#: Never spoken and never drawn, so their text is dropped whole.
_MUTE = {"script", "style", "head", "title", "meta", "link", "noscript"}

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def same_words(a: str, b: str) -> bool:
    """Do these two texts say the same words, ignoring every marker?

    The one gate every markup version has to pass. `#`, `*`, `-`, `>` and
    backticks are not word characters, so a conversion that only ADDS markers
    is accepted, while one that lost a paragraph or gained a URL is refused.

    Case is ignored because a converter may meet `<b>` inside a heading the
    source had already upper-cased in CSS, and that is a style, not a word.
    """
    return [w.lower() for w in _WORD.findall(a or "")] == \
           [w.lower() for w in _WORD.findall(b or "")]


# --------------------------------------------------------------------------
# A. the HTML flavour
# --------------------------------------------------------------------------

def cf_html_fragment(raw: str) -> str:
    """The real HTML out of a `CF_HTML` payload.

    Windows wraps clipboard HTML in a small plain-text header, then usually
    the whole source page, and marks the part that was actually selected
    between `<!--StartFragment-->` and `<!--EndFragment-->`. Take the
    fragment: the rest is the page the selection came from, and reading a
    site's navigation menu aloud would be its own bug.

    The byte offsets in the header are counted in BYTES, not characters, and
    we already have the text decoded - so the comments are used instead,
    which say the same thing and cannot drift.
    """
    if not raw:
        return ""
    start = raw.find("<!--StartFragment-->")
    end = raw.find("<!--EndFragment-->")
    if start >= 0 and end > start:
        return raw[start + len("<!--StartFragment-->"):end]
    # No fragment markers: drop the header, which ends at the first tag.
    cut = raw.find("<")
    return raw[cut:] if cut >= 0 else ""


class _ToMarkdown(HTMLParser):
    """HTML in, markdown-lite out - only the shapes the card can draw.

    Deliberately small, and short of one shape on purpose.

    Every marker this emits has to be one the SPEECH pipeline strips again,
    or the engine reads it out: `preprocess` rule f removes `#`, bullets,
    `**`, `__`, backticks and - since this module arrived - a leading `>`.
    It does not remove a single `*`, and it must not: `2 * 3 and 4 * 5` would
    lose its stars. So **italic is not emitted at all**. `<em>` becomes its
    own words, drawn plain.

    Everything else is flattened to its text. Tables, images and form
    controls become the words inside them, or nothing.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []          # finished lines
        self.buf: list[str] = []          # the line being built
        self.prefix = ""                  # "###", "-", ">" for this line
        self.mute = 0                     # inside <script> and friends
        self.quote = 0                    # inside <blockquote>
        self.list_depth = 0               # inside <ul>/<ol>: items are neighbours
        #: One entry per open <ul>/<ol>: None for <ul>, the next number for
        #: <ol>. `same_words()` counts a dropped `<ol>` number as a lost word,
        #: so it has to survive into the markdown, not just the bullet dot.
        self.list_stack: list[int | None] = []
        self.pre = 0                      # inside <pre>: no inline markers
        #: Did this HTML carry any shape the card can draw? A page that is
        #: only paragraphs has none, and answering with its text would claim
        #: "formatting found" and rob the layout rule of its turn.
        self.saw_shape = False

    # ---- lines --------------------------------------------------------
    def _flush(self) -> None:
        body = " ".join("".join(self.buf).split())
        self.buf = []
        prefix = self.prefix
        self.prefix = ""
        if not body:
            # A block with no words still ends a paragraph, and a blank line
            # is how `structure.py` hears "pause". Never two in a row - and
            # never between two list items, which are neighbours on purpose:
            # a blank line there would make every bullet its own paragraph
            # and put a paragraph-length pause inside one list.
            if self.out and self.out[-1] != "" and not self.list_depth:
                self.out.append("")
            return
        if self.quote and not prefix.startswith("#"):
            prefix = ">" if not prefix else "> " + prefix
        self.out.append((prefix + " " + body).strip() if prefix else body)

    # ---- tags ---------------------------------------------------------
    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in _MUTE:
            self.mute += 1
            return
        if self.mute:
            return
        if tag in _HEADINGS:
            self._flush()
            self.prefix = _HEADINGS[tag]
            self.saw_shape = True
        elif tag == "li":
            self._flush()
            if self.list_stack and self.list_stack[-1] is not None:
                self.list_stack[-1] += 1
                self.prefix = "%d." % self.list_stack[-1]
            else:
                self.prefix = "-"
            self.saw_shape = True
        elif tag in ("ul", "ol", "blockquote"):
            self._flush()
            self.saw_shape = True
            if tag == "blockquote":
                self.quote += 1
            else:
                self.list_depth += 1
                self.list_stack.append(0 if tag == "ol" else None)
        elif tag in _BREAKS:
            self._flush()
        elif tag == "br":
            self._flush()
        elif tag == "pre":
            self._flush()
            self.pre += 1
        elif self.pre:
            return                        # no inline markers inside code
        elif tag in ("b", "strong"):
            self.buf.append("**")
            self.saw_shape = True
        elif tag in ("code", "kbd", "samp", "tt"):
            self.buf.append("`")
            self.saw_shape = True

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in _MUTE:
            self.mute = max(0, self.mute - 1)
            return
        if self.mute:
            return
        if tag in _HEADINGS or tag in _BREAKS or tag == "li":
            self._flush()
        elif tag in ("ul", "ol"):
            self.list_depth = max(0, self.list_depth - 1)
            if self.list_stack:
                self.list_stack.pop()
            self._flush()
        elif tag == "blockquote":
            self._flush()
            self.quote = max(0, self.quote - 1)
        elif tag == "pre":
            self._flush()
            self.pre = max(0, self.pre - 1)
        elif self.pre:
            return
        elif tag in ("b", "strong"):
            self._close("**")
        elif tag in ("code", "kbd", "samp", "tt"):
            self._close("`")

    def _close(self, mark: str) -> None:
        """Close an inline marker, or take it back if it wrapped nothing.

        `<b></b>` and `<b> </b>` are both common in pasted HTML, and a `****`
        left in the text is read out loud as nothing but breaks the marker
        after it - `md_runs` would pair the wrong pair of stars.
        """
        if self.buf and self.buf[-1] == mark:
            self.buf.pop()
            return
        self.buf.append(mark)

    def handle_data(self, data):
        if self.mute:
            return
        self.buf.append(data)

    # ---- the answer ----------------------------------------------------
    def markdown(self) -> str:
        self._flush()
        lines = [ln for ln in self.out]
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        out: list[str] = []
        for ln in lines:
            if ln or (out and out[-1]):
                out.append(ln)
        return "\n".join(out)


def html_to_markdown(html: str) -> str:
    """A clipboard HTML flavour, as the markers the card already understands.

    Returns "" on anything it cannot parse, which the caller reads as "no
    markup" - the plain text is then used, exactly as before this existed.
    """
    if not html or "<" not in html:
        return ""
    try:
        p = _ToMarkdown()
        p.feed(cf_html_fragment(html) if "StartFragment" in html or
               html.lstrip().lower().startswith("version:") else html)
        p.close()
        # No heading, list, quote, bold or code anywhere: this HTML has no
        # shape to give. Say so, so the layout rule gets its turn instead of
        # being shut out by a "conversion" that only reflowed the words.
        return p.markdown() if p.saw_shape else ""
    except Exception:
        return ""


# --------------------------------------------------------------------------
# B. the layout, when there is no HTML at all
# --------------------------------------------------------------------------

#: The bullet characters a rendered list leaves behind once the markup is
#: gone. A plain "-" is NOT here on purpose: a hyphen starts a sentence far
#: more often than it starts a list, and getting that wrong turns ordinary
#: prose into a bulleted list.
_BULLETS = "•‣◦⁃∙·▪●○−–—"
_BULLET_RE = re.compile(r"^[%s]\s+(.+)$" % re.escape(_BULLETS))
_NUMBER_RE = re.compile(r"^(\d{1,2})[.)]\s+(.+)$")
#: A heading does not end on one of these. Anything that does is a sentence.
_ENDS_SENTENCE = re.compile(r"[.!?:;,…]$")
#: A line that opens with any list-ish mark is a list item somebody's editor
#: half-converted, never a title. It was `- not a list` becoming a heading
#: that put this here.
_LISTISH = re.compile(r"^[-*+•‣◦⁃∙·▪●○]|^\d{1,2}[.)]")

HEADING_MAX_WORDS = 10     # over this it is a short paragraph, not a title


def layout_to_markdown(text: str) -> str:
    """Guess the shape from the line breaks, when there is no HTML to read.

    This is the fallback, and it is **timid on purpose**. Inventing
    formatting nobody typed is the failure this whole feature has to avoid -
    the same rule `histFieldIsMarkdown()` follows on the page - so a line is
    only promoted when the layout leaves very little room to be wrong:

    * a **heading** is a line alone between blank lines (or at the very top),
      at most `HEADING_MAX_WORDS` words, that does not end in sentence
      punctuation. A real heading looks like that; a sentence almost never
      does, because it ends in a full stop;
    * a **list item** is a line that already starts with a real bullet
      character or `1. `. The bullet is evidence the source app left behind,
      not a guess - which is why a plain hyphen is not accepted.

    Everything else is returned untouched. There is no rule for bold or
    italic here, and there cannot be: plain text keeps no trace of either, so
    any rule would be invention rather than a guess.
    """
    if not text:
        return ""
    lines = str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    # A heading needs something to be the heading OF. One line on its own is
    # the commonest clipboard there is - a path, a name, a URL - and drawing
    # every one of them big and bold would be exactly the guess this rule is
    # trying not to make.
    may_head = sum(1 for ln in lines if ln.strip()) > 1
    out: list[str] = []
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            out.append("")
            continue

        m = _BULLET_RE.match(line)
        if m:
            out.append("- " + m.group(1).strip())
            continue
        m = _NUMBER_RE.match(line)
        if m:
            # The number is not decoration, it is a word `same_words()`
            # counts - drop it and the whole document fails the gate and
            # loses every other bit of formatting with it.
            out.append(m.group(1) + ". " + m.group(2).strip())
            continue

        before_blank = i == 0 or not lines[i - 1].strip()
        after_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        # A heading heads something. The LAST short line of a text has
        # nothing under it, so it is the end of the prose, not a title -
        # which is what "something after it" taught this rule.
        heads_something = any(ln.strip() for ln in lines[i + 1:])
        if (may_head and heads_something and before_blank and after_blank
                and len(line.split()) <= HEADING_MAX_WORDS
                and not _ENDS_SENTENCE.search(line)
                and not _LISTISH.match(line)):
            out.append("## " + line)
            continue

        out.append(line)
    while out and not out[-1]:
        out.pop()
    return "\n".join(out)


# --------------------------------------------------------------------------
# the one call the reader makes
# --------------------------------------------------------------------------

def pick_markup(plain: str, html: str = "") -> tuple[str, str]:
    """The best honest markup for *plain*, and where it came from.

    Returns `(markup, source)` with source `"html"`, `"layout"` or `""`.
    An empty markup means "use the plain text" - the answer before any of
    this existed, and the answer whenever either route fails `same_words()`.

    The order is the point. HTML is what the source app really meant, so it
    is tried first and only falls through when there is none or it disagrees
    with the words on the plain clipboard.
    """
    plain = plain or ""
    if not plain.strip():
        return "", ""

    md = html_to_markdown(html)
    if md and same_words(md, plain):
        return md, "html"

    md = layout_to_markdown(plain)
    # Not just "different words" - a layout pass that found nothing at all
    # is not worth reporting as a source, and the plain text says the same.
    if md and md != plain and same_words(md, plain):
        return md, "layout"
    return "", ""
