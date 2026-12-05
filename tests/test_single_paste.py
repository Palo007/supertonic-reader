"""Single-paste fixtures: Word soup, XSS deny-list, tricky nesting, degrade proof.

single-rich-input-reader todo 4 (TEST FILES + FIXTURES ONLY — the
parallel-safety rule forbids touching static/index.html here; todo-8 owns
sink fixes. A real gap found while writing these tests is recorded in
.omo/evidence/task-4-single-rich-input-reader.txt under ## DEFERRED-FIX and
pinned below as xfail, asserting the CURRENT behaviour as-is elsewhere).

The REAL current paste path (static/index.html, todo-2 rewrite): the paste
listener reads the ``text/plain`` clipboard flavour ONLY (rich HTML is never
read) and inserts through the editor ``insertText`` command (parsed as text,
never HTML); the single paste-time transform ``pasteTableToLists`` degrades
pipe-table blocks to ``- `` list items. The converter under test is the
todo-3 edge: prosemirror-markdown 1.13.7 primary + ``editorHTMLToMarkdown``
DOM-bridge fallback, then ``stripFencesPreSubmit``, then the server pipeline
(annotate -> preprocess -> segments, rule f strips inline markers for
speech).

What this suite proves, end to end over tests/fixtures/single_paste/:

  * every XSS payload (style-attr, svg-onload, iframe, img-data-URI,
    javascript: URL, meta http-equiv, srcset/poster URL attrs, data: URL
    link, nested bold+img-onerror) lands INERT — no live tag, no handler
    attribute, no javascript:/data: URL, no style=, no data-URI img — in
    both the esc-first preview HTML and the fallback-bridge markdown;
  * the bridge allowlist holds (B/I/CODE + http(s)-only link hrefs; TABLE
    degrades to ``- `` items, never pipes; PRE degrades to one inline-code
    span; SCRIPT/STYLE/IFRAME/OBJECT/EMBED/LINK/META/TITLE drop WITH
    content; every other element unwraps; NO attribute is ever copied
    except the gated href — so style attrs, event handlers,
    img src/srcset/poster and meta http-equiv cannot survive);
  * Word soup (tables/inline styles/Mso classes) degrades to clean list
    items with every cell word kept;
  * a javascript: link pastes as bare text with the href stripped;
  * converter output still degrades via server rule f for speech
    (markers/links gone, words kept), byte-pinned read-only;
  * esc-first ordering on every sink is NOT weakened.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from preprocess import preprocess_text

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"
FIX = HERE / "tests" / "fixtures" / "single_paste"

HTML = PAGE.read_text(encoding="utf-8")
client = TestClient(app_module.app)


def _payloads() -> list[str]:
    lines = (FIX / "xss_payloads.txt").read_text(encoding="utf-8").splitlines()
    return [ln for ln in lines if ln and not ln.startswith("#")]


# ── fixture shape: the deny-list classes are really exercised ────────────

def test_fixtures_present():
    for name in ("word_soup.html", "word_soup.txt",
                 "xss_payloads.txt", "tricky_nesting.html"):
        assert (FIX / name).exists(), name


def test_payloads_cover_required_classes():
    payloads = _payloads()
    assert len(payloads) >= 9, payloads  # 6+ required; we ship 9
    blob = "\n".join(payloads)
    assert "style=" in blob          # style-attr
    assert "<svg onload" in blob     # svg-onload
    assert "<iframe" in blob         # iframe
    assert "data:image/" in blob     # img-data-URI
    assert "javascript:" in blob     # javascript: URL
    assert "http-equiv" in blob      # meta http-equiv
    assert "srcset=" in blob and "poster=" in blob  # URL-bearing img attrs
    assert "data:text/html" in blob  # data: URL link
    assert "onerror" in blob         # nested bold+img-onerror


def test_word_soup_has_tables_and_inline_styles():
    soup = (FIX / "word_soup.html").read_text(encoding="utf-8")
    assert "<table" in soup.lower() and "<td" in soup.lower()
    assert soup.lower().count('style="') >= 4
    assert "Mso" in soup  # Word Mso classes / namespaces
    plain = (FIX / "word_soup.txt").read_text(encoding="utf-8")
    assert "|" in plain  # pipe-table block for pasteTableToLists


def test_tricky_nesting_present():
    nest = (FIX / "tricky_nesting.html").read_text(encoding="utf-8")
    assert "<img" in nest and "onerror" in nest
    assert "javascript:" in nest and "data:text/html" in nest
    assert "<script>" in nest and "<table" in nest and "<svg" in nest


# ── source pins: the REAL paste path semantics (read, not assumed) ──────

def test_paste_reads_rich_flavour_and_inserts_page_built_html():
    # PIN CHANGE (2026-09-11 user report: pasted formatting appeared nowhere).
    # The rich flavour is read now, but it is converted to markdown and
    # rebuilt esc-first — the clipboard bytes never reach a sink as HTML.
    assert 'getData("text/plain")' in HTML
    assert 'getData("text/html")' in HTML
    assert "clipboardData" in HTML
    assert "function richClipboardToMarkdown(html) {" in HTML
    assert "editorHTMLToMarkdown(doc.body)" in HTML
    assert "ed().commands.insertHTML(mdToEditorHTML(md))" in HTML
    assert "pasteTableToLists(plain)" in HTML


def test_paste_path_html_sink_takes_page_built_markup_only():
    start = HTML.index("function richClipboardToMarkdown(html) {")
    # The trailing `}, true)` is the capture-phase registration
    # (aligner-review-fixes todo 4); slice on the comment, not the closer, so
    # this pin does not break again the next time the listener options change.
    # Search FROM `start`: the same marker appears earlier (mdCycleHeading),
    # and the unanchored index() used to return it — which made this slice
    # EMPTY, so every assert below passed against nothing.
    end = HTML.index('fireEditorInput();   // typing-guess', start) + 1
    body = HTML[start:end]
    assert "innerHTML" not in body
    # The ONLY sink argument is mdToEditorHTML(md): esc-first, fixed tags.
    assert "insertHTML(mdToEditorHTML(md))" in body
    assert body.count("insertHTML(") == 1
    # Clipboard HTML is parsed inert and stripped before conversion.
    assert 'parseFromString(String(html), "text/html")' in body
    assert "script, style, iframe, object, embed, link, meta, title" in body


def test_md_to_editor_html_escapes_before_tagging():
    start = HTML.index("function mdInlineToHTML(s) {")
    end = HTML.index("function mdToEditorHTML(md) {")
    body = HTML[start:end]
    assert "let h = esc(s);" in body                 # ESC FIRST (D5)
    assert body.index("esc(s)") < body.index("<strong>")
    assert "https?:" in body                          # http(s) hrefs only


def test_javascript_link_gate_kept_as_text_current_behaviour():
    # Current behaviour as-is: non-http prompt input keeps text-only.
    assert ('if (!url || !/^https?:\\/\\//i.test(url)) '
            'ed().commands.insertText(sel);') in HTML


def test_link_prompt_url_is_attribute_safe():
    # FIXED (todo-8): mdInsertLink escapes the prompt URL with esc(url)
    # inside the existing http(s)-only gate, so a https://-prefixed
    # quote-breakout payload lands inert (quotes entity-encoded).
    start = HTML.index("function mdInsertLink() {")
    body = HTML[start:HTML.index("\n}\n", start)]
    assert "esc(url)" in body
    assert "/^https?:\\/\\//i.test(url)" in body
    assert "'<a href=\"' + esc(url) + '\">' + esc(sel)" in body


def test_esc_first_sink_order_pinned():
    assert '"<p>" + esc(para) + "</p>"' in HTML  # untrusted text esc()'d first
    assert '"<p></p>"' in HTML  # empty-editor constant only
    assert "const esc = (s) => String(s).replace(/[&<>\"']/g," in HTML


def test_sanitize_preview_allowlist_precedent_untouched():
    start = HTML.index("function sanitizePreview(html) {")
    body = HTML[start:HTML.index("\n}\n", start)]
    assert 'new Set(["B", "I", "CODE", "SPAN", "BR"])' in body
    assert '"A"' not in body  # mdLite unwraps links; no <a> possible
    assert "SCRIPT" in body and "IFRAME" in body  # drop-with-content
    assert "child.removeAttribute(attr.name)" in body  # ALL attrs stripped


def test_bridge_allowlist_and_deny_pins():
    start = HTML.index("function editorHTMLToMarkdown(root) {")
    end = HTML.index("/* Todo 3 converter: real prosemirror-markdown")
    body = HTML[start:end]
    # Explicit DENY set drops WITH content.
    assert ('const drop = new Set(["SCRIPT", "STYLE", "IFRAME", "OBJECT", '
            '"EMBED", "LINK", "META", "TITLE"])' in body)
    # LINK/A hrefs: http(s) only, else bare text (javascript:/data: die here).
    assert "/^https?:\\/\\//i.test(href)" in body
    # TABLE degrades to "- " items, pipes scrubbed; PRE to inline code.
    assert 'out.push("- " + cells.join(" ")' in body
    assert ".replace(/\\|/g, \" \")" in body
    assert '"`" + t.replace(/`/g, "") + "`"' in body
    # B/I/CODE/SPAN.md-*/BR semantics: no other element keeps markup, and
    # NO attribute is ever copied — the ONLY attribute read is the link href.
    assert "innerHTML" not in body and "outerHTML" not in body
    assert "setAttribute" not in body
    # PIN CHANGE (2026-09-11): "style" joins "href" as a READ attribute, so a
    # Google Docs copy stops arriving entirely bold. The invariant that
    # mattered is unchanged and pinned below instead: no attribute VALUE is
    # ever copied into the markdown except the http(s) href. The style read
    # only feeds boldStyle()/italicStyle(), which return booleans.
    assert body.count("getAttribute") == 3
    assert 'getAttribute("href")' in body
    assert 'getAttribute("style")' in body
    assert body.count('getAttribute("style")') == 1
    assert "const cssOf = (node) =>" in body
    # the style value reaches ONLY the two boolean deciders
    assert "const boldStyle = (css) => {" in body
    assert "const italicStyle = (css) => {" in body
    assert "+ css" not in body and "css +" not in body


def test_serializer_link_and_degrade_pins():
    start = HTML.index("function pmTipTapSerializer() {")
    body = HTML[start:HTML.index("\n}\n", start)]
    assert "/^https?:\\/\\//i.test(mark.attrs.href" in body  # link http-only
    assert "/^https?:\\/\\//i.test(href)" in body
    assert 'state.renderList(node, "  ", () => "- ");' in body  # ordered -> "- "
    assert "strike: { open: \"\", close: \"\" }" in body  # strike -> plain text


# ── node harness: REAL esc + mdLite + pasteTableToLists + bridge ─────────

ED_START = "/* ==single-editor-extract-start== */"
ED_END = "/* ==single-editor-extract-end== */"

HARNESS_PRELUDE = """\
const _roots = {};
const $ = (id) => _roots[id] || null;
const document = { querySelectorAll: () => [] };
function T(text) {
  return { nodeType: 3, nodeValue: text,
           get textContent() { return text; } };
}
function E(tag, children, attrs) {
  const el = {
    nodeType: 1, tagName: tag, childNodes: children || [], _attrs: attrs || {},
    getAttribute(name) { return (name in this._attrs) ? this._attrs[name] : null; },
    get textContent() { return this.childNodes.map(c => c.textContent).join(""); },
    querySelectorAll(sel) {
      if (sel === ":scope > li")
        return this.childNodes.filter(c => c.nodeType === 1 && c.tagName === "LI");
      if (sel === "tr") {
        const out = [];
        const walk = (n) => { for (const k of (n.childNodes || [])) {
          if (k.nodeType === 1) { if (k.tagName === "TR") out.push(k); walk(k); } } };
        walk(this); return out;
      }
      if (sel === "th, td")
        return this.childNodes.filter(c => c.nodeType === 1 &&
          (c.tagName === "TH" || c.tagName === "TD"));
      return [];
    },
    querySelector(sel) { const r = this.querySelectorAll(sel);
      return r.length ? r[0] : null; },
  };
  return el;
}
function build(node) {
  if (typeof node === "string") return T(node);
  return E(node[0], node[2].map(build), node[1]);
}
"""


def _extract_fn(start_marker: str) -> str:
    start = HTML.index(start_marker)
    end = HTML.index("\n}\n", start) + len("\n}\n")
    return HTML[start:end]


def _extract_esc() -> str:
    start = HTML.index("const esc = ")
    end = HTML.index("\nfunction showInitError")
    return HTML[start:end]


def _extract_submit_edge() -> str:
    start = HTML.index(ED_START)
    end = HTML.index(ED_END) + len(ED_END)
    return HTML[start:end]


class _TreeBuilder(HTMLParser):
    """Parse fixture HTML into [TAG, attrs, children] JSON trees.

    Tags are upper-cased to match DOM tagName semantics (the bridge
    compares ``tag === "B"`` etc.); SCRIPT/STYLE content stays as plain
    text children so the harness proves it is dropped WITH its element.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list = []
        self.tops: list = []
        # Void elements never have children or end tags — without this,
        # an unclosed <meta> would swallow the following siblings and the
        # BODY lookup below would miss (HTMLParser pushes every starttag).
        self.void = {"AREA", "BASE", "BR", "COL", "EMBED", "HR", "IMG",
                     "INPUT", "LINK", "META", "PARAM", "SOURCE", "TRACK",
                     "WBR"}

    def handle_starttag(self, tag, attrs):
        node = [tag.upper(), dict(attrs), []]
        self._append(node)
        if tag.upper() not in self.void:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self._append([tag.upper(), dict(attrs), []])

    def handle_endtag(self, tag):
        if self.stack:
            self.stack.pop()

    def handle_data(self, data):
        if data:
            self._append(data)

    def _append(self, node):
        if self.stack:
            self.stack[-1][2].append(node)
        else:
            self.tops.append(node)


def _fixture_trees() -> dict:
    out = {}
    for name in ("word_soup.html", "tricky_nesting.html", "google_docs.html"):
        parser = _TreeBuilder()
        parser.feed((FIX / name).read_text(encoding="utf-8"))
        out[name] = parser.tops
    # The editor holds body content, never HTML/HEAD/BODY: descend to the
    # BODY children for the soup, mirroring the real editor root.
    soup = out["word_soup.html"]
    html_el = next(n for n in soup if isinstance(n, list) and n[0] == "HTML")
    body = next(c for c in html_el[2]
                if isinstance(c, list) and c[0] == "BODY")
    out["word_soup.html"] = [c for c in body[2]
                             if not (isinstance(c, str) and not c.strip())]
    out["tricky_nesting.html"] = [
        c for c in out["tricky_nesting.html"]
        if not (isinstance(c, str) and not c.strip())]
    out["google_docs.html"] = [
        c for c in out["google_docs.html"]
        if not (isinstance(c, str) and not c.strip())]
    return out


def _run_node_harness(tmp_path: Path) -> dict:
    trees = _fixture_trees()
    soup_txt = (FIX / "word_soup.txt").read_text(encoding="utf-8")
    driver = (
        "const PAYLOADS = %s;\nconst JSLINK = %s;\n"
        "const SOUPTXT = %s;\nconst SOUPTREE = %s;\nconst NESTTREE = %s;\n"
        "const GDOCTREE = %s;\n"
        % (json.dumps(_payloads()), json.dumps("[click me](javascript:alert(1))"),
           json.dumps(soup_txt), json.dumps(trees["word_soup.html"]),
           json.dumps(trees["tricky_nesting.html"]),
           json.dumps(trees["google_docs.html"]))
        + """\
const out = {};
function previewText(h) {
  return h.replace(/<\\/?(?:b|i|code|span)(?:\\s[^>]*)?>/g, "")
    .replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'").replace(/&amp;/g, "&");
}
// 1) every payload through the esc-first preview path
out.render = PAYLOADS.map(p => mdLite(esc(p)));
out.payloadTexts = PAYLOADS.map(p => previewText(mdLite(esc(p))));
// 2) javascript: link degrades to bare text
out.jsLink = mdLite(esc(JSLINK));
out.jsLinkText = previewText(out.jsLink);
// 3) Word plain-text soup through the paste-time table converter
out.soupConverted = pasteTableToLists(SOUPTXT);
out.soupPreview = mdLite(esc(out.soupConverted));
out.soupText = previewText(out.soupPreview);
// 4) hostile node trees through the REAL fallback bridge
_roots["text"] = E("DIV", SOUPTREE.map(build), {});
out.soupBridge = editorHTMLToMarkdown(editorRoot());
_roots["text"] = E("DIV", NESTTREE.map(build), {});
out.nestBridge = editorHTMLToMarkdown(editorRoot());
// 5) hostile tree through getEditorMarkdown() fallback end-to-end
out.submitEdge = getEditorMarkdown();
// 6) a Google Docs clipboard slice through the REAL bridge
_roots["text"] = E("DIV", GDOCTREE.map(build), {});
out.gdocBridge = editorHTMLToMarkdown(editorRoot());
console.log(JSON.stringify(out));
"""
    )
    harness = tmp_path / "single_paste_harness.js"
    harness.write_text(
        HARNESS_PRELUDE + _extract_esc() + "\n"
        + _extract_fn("function mdLite(s) {") + "\n"
        + _extract_fn("function pasteTableToLists(t) {") + "\n"
        + _extract_submit_edge() + "\n" + driver,
        encoding="utf-8",
    )
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=False, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, \
        f"node failed:\n{proc.stderr.decode('utf-8', 'replace')}"
    return json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    return _run_node_harness(tmp_path_factory.mktemp("single_paste"))


_NON_ALLOWLIST_TAG = re.compile(r"<(?!\/?(?:b|i|code|span)\b)", re.IGNORECASE)
_HANDLER_ATTR = re.compile(r"<[a-z][^>]*\son\w+\s*=", re.IGNORECASE)
_LIVE_STYLE_ATTR = re.compile(r"<[a-z][^<>]*\sstyle\s*=", re.IGNORECASE)
_LIVE_URL_ATTR = re.compile(
    r"<[a-z][^<>]*\s(?:href|src|poster|srcset|content)\s*=\s*[\"']?\s*"
    r"(?:javascript|data|vbscript):", re.IGNORECASE)
_LIVE_IMG = re.compile(r"<img\b", re.IGNORECASE)


def _assert_inert(html: str, label: str):
    # INERT means zero LIVE markup: esc-first turns every attacker "<" into
    # "&lt;", so payload words like "style=" or "javascript:" may survive as
    # VISIBLE TEXT (asserted separately) but can never form a tag, an
    # attribute, or a URL-bearing value. A bare substring check would
    # false-positive on that escaped text, so every check below requires a
    # literal "<" (live tag open) — escaped "&lt;" can never match.
    low = html.lower()
    assert "<script" not in low, label
    assert _NON_ALLOWLIST_TAG.search(html) is None, f"{label}: live tag: {html!r}"
    assert _HANDLER_ATTR.search(html) is None, f"{label}: handler: {html!r}"
    assert _LIVE_STYLE_ATTR.search(html) is None, f"{label}: style: {html!r}"
    assert _LIVE_URL_ATTR.search(html) is None, f"{label}: url attr: {html!r}"
    assert _LIVE_IMG.search(html) is None, f"{label}: img: {html!r}"
    # Markdown-link syntax is unwrapped to bare text by mdLite, so a
    # javascript: href there must vanish ENTIRELY (not even as text).
    if label.startswith("[") and "](" in label:
        assert "javascript:" not in low, f"{label}: js url: {html!r}"


def _assert_bridge_clean(md: str, label: str):
    # Bridge output is markdown — it must never carry HTML attack shapes.
    low = md.lower()
    assert "<script" not in low, label
    assert "javascript:" not in low, f"{label}: js url: {md!r}"
    assert "data:text/html" not in low, f"{label}: data url: {md!r}"
    assert "alert(1)" not in md, f"{label}: script/attr code leaked: {md!r}"


# ── render-layer: every payload inert, words survive ─────────────────────

def test_render_layer_all_payloads_inert(trace):
    payloads = _payloads()
    assert len(trace["render"]) == len(payloads)
    for payload, html in zip(payloads, trace["render"]):
        _assert_inert(html, payload)


def test_render_layer_payload_words_survive_as_text(trace):
    by_src = dict(zip(_payloads(), trace["payloadTexts"]))
    assert "styled text" in by_src[
        '<p style="color:red;position:fixed;top:0" '
        'onclick="alert(1)">styled text</p>']
    assert "svg" in by_src["<svg onload=alert(1)>"].lower()
    assert "iframe" in by_src[
        '<iframe src="https://evil.example/x"></iframe>'].lower()
    assert "img" in by_src[
        '<img src="data:image/png;base64,iVBORw0KGgo=" '
        'onerror="alert(1)">'].lower()
    assert "click me" in by_src["[click me](javascript:alert(1))"]
    assert "data link" in by_src[
        '<a href="data:text/html,<script>alert(1)</script>">data link</a>']
    assert "bold" in by_src[
        "<b><i>nested <img src=x onerror=alert(1)>bold</i></b>"]


def test_javascript_link_pastes_as_text_href_stripped(trace):
    _assert_inert(trace["jsLink"], "javascript: link")
    assert "click me" in trace["jsLinkText"]
    assert "<a" not in trace["jsLink"].lower()
    assert "href" not in trace["jsLink"].lower()


# ── Word soup: table paste degrades to clean list items ──────────────────

def test_word_table_paste_degrades_to_list_items(trace):
    converted = trace["soupConverted"]
    assert converted.splitlines()[0] == "Quarterly report with inline styles and italic words."
    assert "- Name Age City" in converted
    assert "- Alice 30 Paris" in converted
    assert "- Bob 25 Rome" in converted
    table_lines = [ln for ln in converted.splitlines() if "Alice" in ln or "Name" in ln]
    assert table_lines and all("|" not in ln for ln in table_lines)
    assert "café" in converted and "naïve" in converted
    _assert_inert(trace["soupPreview"], "word soup preview")


def test_word_soup_bridge_drops_styles_tables_to_lists(trace):
    md = trace["soupBridge"]
    _assert_bridge_clean(md, "word soup bridge")
    # STYLE element content + style-attr values never reach the markdown.
    assert "MsoNormal" not in md and "Calibri" not in md
    assert "|" not in md  # pipes scrubbed: server rule c would drop them
    for word in ("Quarterly", "report", "inline styles", "italic", "Name",
                 "Age", "City", "Alice", "Paris", "Bob", "Rome",
                 "café", "report link"):
        assert word in md, (word, md)
    items = [ln for ln in md.splitlines() if ln.startswith("- ")]
    assert len(items) == 3, md  # header + two body rows
    assert "https://example.com/report" in md  # http(s) href kept


# ── tricky nesting: hosts degrade, words survive, code never leaks ───────

def test_google_docs_paste_is_not_all_bold(trace):
    """The 2026-09-11 report: a Google Docs paste arrived entirely bold.

    Docs wraps the whole selection in ONE <b style="font-weight:normal">, so
    a tag-only walk bolded every word AND flattened every block. The bridge
    now reads the inline weight to decide, and keeps the block structure.
    """
    md = trace["gdocBridge"]
    lines = [ln for ln in md.split("\n") if ln.strip()]
    # structure survives the wrapper: heading, 2 paragraphs, 2 list items
    assert lines[0] == "# 01   Purpose and scope", lines
    assert sum(1 for ln in lines if ln.startswith("- ")) == 2, lines
    # the body sentence is ONE line, not one line per <span>
    body = next(ln for ln in lines if ln.startswith("This plan states"))
    assert body.endswith("."), body
    # ONLY the two font-weight:700 runs are bold — not the whole document
    assert md.count("**") == 4, md
    assert "**Example App**" in md, md
    assert "**IN SCOPE**" in md, md
    assert not body.startswith("**"), body
    # font-style:italic on a span is the only italic signal Docs sends
    assert "*disruptive event*" in md, md
    # http(s) link survives with its text
    assert ("[app.example.com](https://app.example.com)"
            in md), md
    # and nothing from a style attribute is ever written into the markdown
    assert "font-weight" not in md and "style=" not in md, md


def test_tricky_nesting_bridge(trace):
    md = trace["nestBridge"]
    _assert_bridge_clean(md, "tricky nesting bridge")
    for word in ("nested bold-italic", "text", "bold javascript link",
                 "cell words", "styled cell", "data cell link",
                 "sibling cell", "svg text", "styled span words"):
        assert word in md, (word, md)
    assert "- cell words styled cell" in md
    assert "- data cell link sibling cell" in md
    assert "**" in md  # nested bold intent survives as inline marks


def test_hostile_submit_edge_end_to_end(trace):
    # getEditorMarkdown() fallback on the nesting tree: same degrades.
    md = trace["submitEdge"]
    _assert_bridge_clean(md, "hostile submit edge")
    assert "cell words" in md and "bold javascript link" in md


# ── degrade: converter output through server rule f for speech ───────────

def test_rule_f_degrades_converter_markdown():
    editor_md = ("**bold**\n# Heading\nSee [docs](https://example.com/x) "
                 "and `code` plus *ital*\n- item\n")
    spoken = preprocess_text(editor_md)
    assert "**" not in spoken and "`" not in spoken
    assert "http" not in spoken
    assert "#" not in spoken
    assert not any(ln.lstrip().startswith("- ") for ln in spoken.splitlines())
    for word in ("bold", "Heading", "docs", "code", "ital", "item"):
        assert word in spoken, spoken


def test_rule_f_degrades_bridge_outputs(trace):
    for label in ("soupBridge", "nestBridge"):
        spoken = preprocess_text(trace[label])
        assert "**" not in spoken and "`" not in spoken, (label, spoken)
        assert "http" not in spoken, (label, spoken)
        for word in ("Quarterly", "Paris", "cell words"):
            if word in trace[label]:
                assert word in spoken, (label, word, spoken)


def test_segments_speak_bridge_words_not_markup(trace):
    body = client.post(
        "/api/segments", json={"text": trace["soupBridge"], "lang": "en"}).json()
    joined = " ".join(body["segments"])
    for word in ("Quarterly", "Alice", "Paris", "Bob"):
        assert word in joined, joined
    for s in body["segments"]:
        assert "**" not in s and "`" not in s and "http" not in s, s


def test_segments_javascript_link_current_behaviour():
    # CURRENT behaviour as-is (paste path strips the href client-side via
    # mdLite — see test_javascript_link_pastes_as_text_href_stripped; this
    # pins the RAW API lane): server rule d (_strip_urls) is http(s)-only,
    # so a javascript: pseudo-URL posted raw is voiced literally as words.
    # Speech-only sink — nothing executes — but recorded in ## DEFERRED-FIX
    # for todo-8 to decide whether rule d should also cover non-http
    # schemes. The link WORDS must survive either way.
    body = client.post(
        "/api/segments",
        json={"text": "[click me](javascript:alert(1))", "lang": "en"}).json()
    joined = " ".join(body["segments"])
    assert "click me" in joined, joined
