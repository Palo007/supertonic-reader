"""Rich text in the History tab: what is drawn rich, and why it is safe.

Two halves.

`node` half - the REAL `mdToEditorHTML`/`mdInlineToHTML` extracted from
static/index.html and executed. These are pure string functions, so they run
without a DOM. They carry the security weight: the D5 invariant is that every
text run is escaped BEFORE any fixed tag is wrapped around it, so hostile
markup can only ever come out as literal words.

Python half - source pins for the parts that need a real DOM
(`sanitizeHistoryHTML` parses through `document.createElement`), plus the
routing rules that decide which entries are drawn rich at all.

The DOM walk itself was driven in a real browser on 2026-09-11 against a live
server: a card holding `<script>alert('xss')</script><img src=x onerror=...>`
rendered 0 script and 0 img elements, the text showed literally, and a
`javascript:` link degraded to plain text while an `https:` one kept its href.

Skipped when node is not installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "static" / "index.html"
HTML = PAGE.read_text(encoding="utf-8")

node_only = pytest.mark.skipif(shutil.which("node") is None,
                               reason="node is not installed")


# -- the node half -----------------------------------------------------

def _extract(start: str, end: str) -> str:
    a = HTML.index(start)
    b = HTML.index(end, a)
    return HTML[a:b]


def _run_js(script: str) -> dict:
    src = _extract("function mdInlineToHTML(s) {", "function setEditorMarkdown(md)")
    prelude = """
function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
                  .replace(/>/g, "&gt;").replace(/"/g, "&quot;")
                  .replace(/'/g, "&#39;");
}
"""
    proc = subprocess.run(["node", "-e", prelude + src + script],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@node_only
def test_markdown_becomes_the_tags_the_allowlist_expects():
    md = ("# Heading\n\n"
          "Body with **bold**, *italic* and `code`.\n\n"
          "- one\n- two\n\n"
          "> quoted\n")
    out = _run_js("console.log(JSON.stringify({html: mdToEditorHTML("
                  + json.dumps(md) + ")}));")["html"]
    for tag in ("<h1>", "<strong>", "<em>", "<code>", "<ul>", "<li>",
                "<blockquote>", "<p>"):
        assert tag in out, f"{tag} missing from {out}"


@node_only
def test_every_tag_it_emits_is_on_the_allowlist():
    """The allowlist must be a superset of what the converter can produce.

    If it ever drifts the other way, a real heading would be silently
    unwrapped into a paragraph and nobody would notice.
    """
    md = ("# h1\n## h2\n### h3\n#### h4\n##### h5\n###### h6\n\n"
          "para **b** *i* `c` [link](https://example.com)\n\n"
          "- li\n\n> quote\n")
    out = _run_js("console.log(JSON.stringify({html: mdToEditorHTML("
                  + json.dumps(md) + ")}));")["html"]
    import re
    emitted = {t.upper() for t in re.findall(r"<([a-zA-Z][a-zA-Z0-9]*)", out)}
    allow_src = HTML[HTML.index("function sanitizeHistoryHTML(html) {"):]
    allow_line = allow_src[allow_src.index("const allow = new Set(["):
                           allow_src.index("const dropWithContent")]
    allowed = set(re.findall(r'"([A-Z0-9]+)"', allow_line))
    assert emitted <= allowed, f"converter emits {emitted - allowed}, not allowed"


@node_only
def test_hostile_markup_comes_out_as_literal_words():
    """D5: esc runs first, so a script tag can only ever be text."""
    md = "<script>alert(1)</script> and <img src=x onerror=alert(2)>"
    out = _run_js("console.log(JSON.stringify({html: mdToEditorHTML("
                  + json.dumps(md) + ")}));")["html"]
    assert "<script" not in out.lower()
    assert "<img" not in out.lower()
    assert "onerror" not in out.lower() or "&lt;img" in out
    assert "&lt;script&gt;" in out


@node_only
def test_only_http_links_keep_an_href():
    out = _run_js("console.log(JSON.stringify({ok: mdInlineToHTML("
                  + json.dumps("[a](https://example.com)")
                  + "), bad: mdInlineToHTML("
                  + json.dumps("[a](javascript:alert(1))") + ")}));")
    assert 'href="https://example.com"' in out["ok"]
    assert "javascript:" not in out["bad"]
    assert "<a" not in out["bad"]


# -- the routing rules -------------------------------------------------

def test_only_a_web_original_is_treated_as_markdown():
    """Hotkey text is raw clipboard and a summary is prose; neither is markdown.

    Drawing those rich would invent formatting nobody typed - a clipboard line
    starting with "- " would become a bullet.
    """
    body = HTML[HTML.index("function histFieldIsMarkdown(it, field) {"):]
    body = body[:body.index("}")]
    assert 'it.origin === "web"' in body
    assert 'field === "text"' in body


def test_the_plain_path_still_uses_textContent():
    body = HTML[HTML.index("function histFillBody(el, text, it, field) {"):]
    body = body[:body.index("\n}")]
    assert "el.textContent = body;" in body
    assert "histRichOn() && histFieldIsMarkdown(it, field)" in body


def test_the_rich_sink_goes_through_both_gates():
    """Conversion is esc-first; the allowlist walk runs on top of it."""
    assert "el.innerHTML = sanitizeHistoryHTML(mdToEditorHTML(body));" in HTML


def test_the_sanitizer_drops_the_dangerous_tags_with_their_content():
    body = HTML[HTML.index("function sanitizeHistoryHTML(html) {"):]
    body = body[:body.index("\n}")]
    for tag in ("SCRIPT", "STYLE", "IFRAME", "OBJECT", "EMBED",
                "LINK", "META", "TITLE"):
        assert f'"{tag}"' in body
    # every attribute is stripped; only an http(s) href is put back
    assert "child.removeAttribute(attr.name)" in body
    assert "/^https?:" in body
    assert 'child.setAttribute("rel", "noopener noreferrer")' in body


# -- the preference ----------------------------------------------------

def test_the_toggle_is_a_per_browser_view_preference():
    """localStorage like tts.dictSort, never clipboard.json.

    Saving it would mean a settings POST that an unrelated bad row could
    reject - the same reason the dictionary sort lives there.
    """
    assert 'const HIST_RICH_KEY = "tts.histRich";' in HTML
    assert "localStorage.getItem(HIST_RICH_KEY)" in HTML
    assert "localStorage.setItem(HIST_RICH_KEY" in HTML
    # ...and it must not have leaked into the settings the server stores
    start = HTML.index("function saveSettings() {")
    assert "histRich" not in HTML[start:HTML.index("\n}", start)]


def test_toggling_redraws_without_refetching():
    """The rows and the cached full texts are already in the browser."""
    body = HTML[HTML.index('$("histRich").addEventListener("change"'):]
    body = body[:body.index("\n}")]
    assert "renderHistory(HIST_ITEMS)" in body
    assert "fetch(" not in body


# -- the thing rich view must never change -----------------------------

def test_play_still_speaks_the_stored_markdown():
    """The pipeline wants the markdown: structure.annotate() reads the layout
    out of it. Speaking the rendered text would flatten every heading."""
    body = HTML[HTML.index("async function histPlay(it, field, what) {"):]
    body = body[:body.index("function histPlayButton(")]
    assert 'const text = String(rec[field] || "");' in body
    assert "mdToEditorHTML" not in body
    assert "sanitizeHistoryHTML" not in body
