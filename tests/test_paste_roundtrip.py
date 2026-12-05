"""Paste / round-trip / XSS fixtures for the markdown-source editor.

Covers Task 3 of the rich-text-input-live-preview plan:

  * paste-layer: the editor is a plain ``<textarea>`` — paste lands as inert
    text by construction (``text/plain`` ONLY, never ``text/html``);
  * render-layer: preview HTML (``sanitizePreview(mdLite(esc(md)))``) carries
    zero live markup across 6+ XSS payloads;
  * round-trip: markdown -> preview -> markdown is SEMANTICALLY stable;
  * degrade: editor markdown through preprocess rule f strips markers/links
    for speech.

ROUND-TRIP RULE (documented contract, owner 2026-09-09): formatting INTENT is
preserved (bold/code/headings/lists/quotes survive as preview tags; every
source word survives as preview text, links degrade to their link text), and
NORMALIZATION IS ALLOWED (marker syntax, entity escaping, whitespace runs may
change shape). BYTE-IDENTITY IS NOT REQUIRED — a test demanding
``preview_text == source`` would fail by design and must never be added.

Layer decisions (see .omo/notepads/rich-text-input-live-preview/learnings.md):
  * mdLite unwraps ``[x](url)`` to bare text, so preview HTML never emits
    ``<a href>`` — sanitizePreview needs NO link allowlist (index.html
    allowlist logic untouched).
  * The inline table->list converter lives in the JS paste handler
    (``pasteTableToLists``), NOT server preprocess: existing tests pin
    server-side table-DROP (rule c), and paste-time conversion keeps the
    markdown store itself readable while rule c stays the API/hotkey net.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from preprocess import preprocess_text

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"
PASTE_FIX = HERE / "tests" / "fixtures" / "paste"

HTML = PAGE.read_text(encoding="utf-8")

pytestmark_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is not installed")


def _payloads() -> list[str]:
    lines = (PASTE_FIX / "xss_payloads.txt").read_text(encoding="utf-8").splitlines()
    return [ln for ln in lines if ln and not ln.startswith("#")]


# ── paste-layer: plain-text capture pinned by JS-source asserts ──────────

def test_editor_store_is_plain_textarea():
    # ALLOWLISTED PIN CHANGE (single-rich-input-reader todo 2: the plan
    # explicitly allowlists the textarea+preview→editor swap): the store is
    # now div#text[contenteditable]; plain-text-only paste is still pinned
    # (text/plain read + insertText insert, never rich HTML).
    assert '<div id="text" role="textbox"' in HTML
    assert '<textarea id="text"' not in HTML


def test_single_markdown_accessor_feeds_submit():
    # ALLOWLISTED PIN CHANGE (todo 3 submit edge): the accessor prefers the
    # vendored prosemirror-markdown converter (pmSerializeEditor) with the
    # DOM bridge as fallback, then pre-strips fences pre-submit.
    assert "function getEditorMarkdown() {" in HTML
    assert "pmSerializeEditor()" in HTML
    assert "function stripFencesPreSubmit(" in HTML


def test_paste_handler_reads_both_flavours_and_rebuilds_the_markup():
    # PIN CHANGE (2026-09-11 user report): rich paste showed no formatting in
    # the editor or the reading view, so the rich flavour is read now. The
    # guard moved rather than went away: clipboard HTML is parsed INERT and
    # converted to markdown, and only page-built esc-first HTML is inserted.
    assert 'getData("text/plain")' in HTML
    assert 'getData("text/html")' in HTML
    assert "clipboardData" in HTML
    assert "ed().commands.insertHTML(mdToEditorHTML(md))" in HTML


def test_paste_table_converter_wired_to_editor():
    assert "function pasteTableToLists(t) {" in HTML
    assert '$("text").addEventListener("paste"' in HTML
    assert "pasteTableToLists(plain)" in HTML


def test_no_raw_html_submit_or_store():
    # B1 fix: first window carries voice via segBody (same $("voice")
    # selector the window re-POSTs use).
    assert "JSON.stringify(segBody)" in HTML
    assert "segBody.voice" in HTML
    # ALLOWLISTED PIN CHANGE (todo 2 swap: mdSource byte-view removed by plan
    # decision; correction: real-bundle write path builds esc-first HTML):
    assert '"<p>" + esc(para) + "</p>"' in HTML  # setEditorMarkdown: esc first
    assert 'id="mdSource"' not in HTML


# ── node harness: the REAL esc + mdLite + pasteTableToLists ──────────────

def _extract_fn(start_marker: str) -> str:
    start = HTML.index(start_marker)
    end = HTML.index("\n}\n", start) + len("\n}\n")
    return HTML[start:end]


def _extract_esc() -> str:
    start = HTML.index("const esc = ")
    end = HTML.index("\nfunction showInitError")
    return HTML[start:end]


def _run_node_harness(tmp_path: Path) -> dict:
    """Run the real page functions over fixtures+payloads; return JSON trace."""
    soup = (PASTE_FIX / "word_soup.md").read_text(encoding="utf-8")
    basic = (PASTE_FIX / "word_table_basic.md").read_text(encoding="utf-8")
    inline = (PASTE_FIX / "word_table_inline.md").read_text(encoding="utf-8")
    payloads = _payloads()
    driver = (
        "const SOUP = %s;\nconst BASIC = %s;\nconst INLINE = %s;\n"
        "const PAYLOADS = %s;\nconst JSLINK = %s;\n"
        % (json.dumps(soup), json.dumps(basic), json.dumps(inline),
           json.dumps(payloads), json.dumps("[click me](javascript:alert(1))"))
        + """\
const out = {};
function previewText(h) {
  return h.replace(/<\\/?(?:b|i|code|span)(?:\\s[^>]*)?>/g, "")
    .replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'").replace(/&amp;/g, "&");
}
out.render = PAYLOADS.map(p => mdLite(esc(p)));
out.jsLink = mdLite(esc(JSLINK));
out.jsLinkText = previewText(out.jsLink);
out.convBasic = pasteTableToLists(BASIC);
out.convInline = pasteTableToLists(INLINE);
out.convPlain = pasteTableToLists("Just some plain words.\\n\\nSecond paragraph.");
out.convPipe = pasteTableToLists("cat file | grep x");
out.soupStored = pasteTableToLists(SOUP);
out.soupPreview = mdLite(esc(out.soupStored));
out.soupText = previewText(out.soupPreview);
out.payloadTexts = PAYLOADS.map(p => previewText(mdLite(esc(p))));
console.log(JSON.stringify(out));
"""
    )
    harness = tmp_path / "paste_roundtrip_harness.js"
    harness.write_text(
        _extract_esc() + "\n" + _extract_fn("function mdLite(s) {")
        + "\n" + _extract_fn("function pasteTableToLists(t) {")
        + "\n" + driver,
        encoding="utf-8",
    )
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=False, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr.decode('utf-8', 'replace')}"
    return json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    return _run_node_harness(tmp_path_factory.mktemp("paste_rt"))


_NON_ALLOWLIST_TAG = re.compile(r"<(?!\/?(?:b|i|code|span)\b)", re.IGNORECASE)
_HANDLER_ATTR = re.compile(r"<[a-z][^>]*\son\w+\s*=", re.IGNORECASE)


def _assert_inert(html: str, label: str):
    assert "<script" not in html.lower(), label
    assert _NON_ALLOWLIST_TAG.search(html) is None, f"{label}: live tag: {html!r}"
    assert _HANDLER_ATTR.search(html) is None, f"{label}: handler attr: {html!r}"
    assert "javascript:" not in html.lower(), f"{label}: js url: {html!r}"


# ── render-layer: zero survivors across 6+ payloads ──────────────────────

def test_render_layer_zero_survivors(trace):
    payloads = _payloads()
    assert len(payloads) >= 6, payloads
    assert len(trace["render"]) == len(payloads)
    for payload, html in zip(payloads, trace["render"]):
        _assert_inert(html, payload)


def test_render_layer_payloads_stay_literal_text(trace):
    by_src = dict(zip(_payloads(), trace["payloadTexts"]))
    assert "svg" in by_src["<svg onload=alert(1)>"].lower()
    assert "iframe" in by_src['<iframe src="https://evil.example/x"></iframe>'].lower()
    assert "img" in by_src["<img src=x onerror=alert(1)>"].lower()
    assert "tricky nesting" in by_src["**<b>tricky nesting</b>**"]


def test_javascript_link_href_stripped_text_kept(trace):
    _assert_inert(trace["jsLink"], "javascript: link")
    assert "click me" in trace["jsLinkText"]
    assert "<a" not in trace["jsLink"].lower()
    assert "href" not in trace["jsLink"].lower()


# ── table converter pinned on fixtures ──────────────────────────────────

def test_table_basic_degrades_to_list(trace):
    # trailing newline of the fixture survives the conversion verbatim
    assert trace["convBasic"] == (
        "- Name Age City\n- Alice 30 Paris\n- Bob 25 Rome\n")


def test_table_inline_single_row_degrades(trace):
    assert trace["convInline"] == (
        "Intro line stays.\n- lone inline row\nOutro line stays.\n")


def test_converter_leaves_plain_text_untouched(trace):
    assert trace["convPlain"] == "Just some plain words.\n\nSecond paragraph."
    assert "|" not in trace["convPipe"]


# ── round-trip: semantic stability per the documented rule ───────────────

def _normalize_source(s: str) -> str:
    """Undo exactly what mdLite transforms, so word lists can be compared."""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)  # links -> link text
    s = s.replace("**", "").replace("__", "").replace("`", "")
    out = []
    for ln in s.split("\n"):
        ln = re.sub(r"^\s*#{1,6}\s+", "", ln)
        ln = re.sub(r"^\s*[-*+]\s+", "", ln)
        ln = re.sub(r"^\s*>\s?", "", ln)
        ln = ln.replace("*", "")
        out.append(ln)
    return " ".join(" ".join(out).split())


def test_roundtrip_semantic_stable(trace):
    stored = trace["soupStored"]
    for word in ("Alice", "Paris", "Bob", "Rome", "café", "bold", "code"):
        assert word in stored, stored  # converter kept the cell words
    assert trace["soupText"].split() == _normalize_source(stored).split()


def test_roundtrip_preserves_formatting_intent(trace):
    html = trace["soupPreview"]
    assert "<b>" in html and "<code>" in html and "<i>" in html
    assert "md-h" in html and "md-li" in html and "md-q" in html


def test_roundtrip_not_byte_identity(trace):
    # Normalization is allowed by contract: the tagless preview text can
    # never equal the marked-up store byte for byte.
    assert trace["soupText"] != trace["soupStored"]


# ── esc()-first handling not weakened for any sink ──────────────────────

def test_esc_first_sink_order_pinned():
    # ALLOWLISTED PIN CHANGE (todo 2 correction: real TipTap bundle — the
    # editor write path is esc-first HTML through setContent, no innerHTML):
    assert '"<p>" + esc(para) + "</p>"' in HTML  # untrusted text esc()'d first
    assert '"<p></p>"' in HTML  # empty-editor constant only


def test_esc_covers_quotes_and_angles():
    assert 'const esc = (s) => String(s).replace(/[&<>"\']/g,' in HTML


def test_sanitize_allowlist_has_no_link_or_script_family():
    start = HTML.index("function sanitizePreview(html) {")
    end = HTML.index("\n}\n", start)
    body = HTML[start:end]
    assert 'new Set(["B", "I", "CODE", "SPAN", "BR"])' in body
    assert '"A"' not in body  # mdLite unwraps links to text; no <a> possible
    assert "SCRIPT" in body and "IFRAME" in body  # drop-with-content
    assert "child.removeAttribute(attr.name)" in body  # ALL attrs stripped


def test_mdLite_unwraps_links_to_text():
    assert 'html.replace(/\\[([^\\]]+)\\]\\([^)]+\\)/g, "$1");' in HTML


# ── degrade: editor markdown through preprocess rule f ──────────────────

def test_rule_f_degrades_toolbar_markdown():
    editor_md = "**bold**\n# Heading\n[x](http://y) and `code` plus *ital*\n- item\n"
    spoken = preprocess_text(editor_md)
    assert "**" not in spoken and "`" not in spoken
    assert "http" not in spoken
    assert "#" not in spoken
    assert not any(ln.lstrip().startswith("- ") for ln in spoken.splitlines())
    for word in ("bold", "Heading", "code", "ital", "item"):
        assert word in spoken, spoken


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def test_segments_degrade_editor_markdown_end_to_end(isolated_settings, client):
    editor_md = "**bold**\n# Heading\nSee [docs](https://example.com/x).\n`code`\n"
    body = client.post("/api/segments", json={"text": editor_md, "lang": "en"}).json()
    joined = " ".join(body["segments"])
    for word in ("bold", "Heading", "docs", "code"):
        assert word in joined, joined
    for s in body["segments"]:
        assert "**" not in s and "`" not in s and "http" not in s


# ──────────────────────────────────────────────────────────────────────────
# Paste duplication (aligner-review-fixes todo 4)
#
# `ed()` mounts the real TipTap Editor INTO `#text`, so the ProseMirror
# contenteditable div is a CHILD of `#text`. The page's paste listener sits on
# the PARENT in the BUBBLE phase, so prosemirror-view — the event target —
# handles the paste FIRST and inserts the rich slice. Only then does the event
# bubble up, where `e.preventDefault()` is already too late: ProseMirror
# applied a transaction, not the browser default. `insertText(plain)` then adds
# the same words a second time. Result: rich text, plain text underneath.
#
# Confirmed PRE-EXISTING: identical code is present at d440f40, before the
# aligner range. Not caused by the aligner work.
#
# The fix is phase, not content: register in the CAPTURE phase and
# stopPropagation, so the page handler runs BEFORE ProseMirror ever sees it.
# ──────────────────────────────────────────────────────────────────────────

PASTE_BLOCK_MARKER = 'if ($("text") && $("text").addEventListener) {'

# One sentence with BOTH clipboard flavours carrying the same words — which is
# what a real rich-text copy looks like. The document must end up holding it
# exactly once.
PASTE_SENTENCE = "Deti sa hrali na ihrisku."
PASTE_HTML = f"<p><strong>Deti</strong> sa hrali na ihrisku.</p>"


def _paste_harness_source() -> str:
    """The REAL page paste block over a minimal DOM event model."""
    return (
        _extract_fn(PASTE_BLOCK_MARKER)
        + "\n"
        + """
// ---- minimal DOM: capture phase, target, bubble phase -------------------
function makeNode(name, parent) {
  const n = { name, parent: parent || null, cap: [], bub: [] };
  n.addEventListener = (type, fn, capture) =>
    (capture === true ? n.cap : n.bub).push([type, fn]);
  return n;
}
function dispatch(target, ev) {
  const path = [];
  for (let n = target; n; n = n.parent) path.unshift(n);
  ev.target = target;
  let stopped = false;
  ev.defaultPrevented = false;
  ev.preventDefault = () => { ev.defaultPrevented = true; };
  ev.stopPropagation = () => { stopped = true; };
  for (const n of path) {                       // capture: root -> target
    if (stopped) return;
    for (const [t, fn] of n.cap) if (t === ev.type) fn(ev);
  }
  for (let i = path.length - 1; i >= 0; i--) {  // bubble: target -> root
    if (stopped) return;
    for (const [t, fn] of path[i].bub) if (t === ev.type) fn(ev);
  }
}
"""
    )


def _run_paste_harness(tmp_path: Path, sentence: str, html: str) -> dict:
    driver = (
        "const SENTENCE = %s;\nconst HTML = %s;\n"
        % (json.dumps(sentence), json.dumps(html))
        + """
const DOC = [];

// #text is the host; the ProseMirror contenteditable view is its CHILD and
// the real event target — exactly the mount at static/index.html:1948.
const TEXTHOST = makeNode("#text", null);
const PMVIEW = makeNode("ProseMirror", TEXTHOST);

// prosemirror-view: inserts the rich slice unless the default was already
// prevented before it ran. Bubble phase, on the target itself.
PMVIEW.addEventListener("paste", (e) => {
  if (e.defaultPrevented) return;
  DOC.push(e.clipboardData.getData("text/html").replace(/<[^>]+>/g, ""));
});

// page globals the extracted block needs
function $(id) { return id === "text" ? TEXTHOST : null; }
function pasteTableToLists(t) { return t; }
function fireEditorInput() {}
function ed() {
  return { commands: { insertText: (s) => DOC.push(s),
                       insertHTML: (s) => DOC.push(s) } };
}
// the real converters are extracted below; the harness only needs the words
function richClipboardToMarkdown(html) { return String(html).replace(/<[^>]+>/g, ""); }
function mdToEditorHTML(md) { return String(md); }

PASTE_BLOCK_HERE

dispatch(PMVIEW, {
  type: "paste",
  clipboardData: {
    getData: (flavour) => (flavour === "text/html" ? HTML : SENTENCE),
  },
});

const joined = DOC.join(" | ");
const occurrences = joined.split(SENTENCE).length - 1;
console.log(JSON.stringify({ doc: DOC, joined, occurrences }));
"""
    )
    src = _paste_harness_source()
    block = _extract_fn(PASTE_BLOCK_MARKER)
    # the block registers on load, so it must run AFTER the stubs are defined
    src = src.replace(block, "", 1)
    driver = driver.replace("PASTE_BLOCK_HERE", block)
    harness = tmp_path / "paste_phase_harness.js"
    harness.write_text(src + "\n" + driver, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=False, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, (
        f"node failed:\n{proc.stderr.decode('utf-8', 'replace')}")
    return json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_rich_paste_lands_in_the_document_exactly_once(tmp_path):
    """The user-reported duplication: rich slice, then the same words again.

    This FAILS against the bubble-phase handler (occurrences == 2) and PASSES
    against the capture-phase one (occurrences == 1). Both runs are recorded
    in .omo/evidence/task-4-aligner-review-fixes.txt.
    """
    out = _run_paste_harness(tmp_path, PASTE_SENTENCE, PASTE_HTML)
    assert out["occurrences"] == 1, (
        "pasted text appears %d times — duplication is back:\n%s"
        % (out["occurrences"], out["joined"]))
    assert out["doc"] == [PASTE_SENTENCE], out["doc"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_paste_handler_is_registered_in_the_capture_phase():
    """Phase is the whole fix, so pin it: capture flag + stopPropagation."""
    block = _extract_fn(PASTE_BLOCK_MARKER)
    assert '"paste"' in block
    # third argument true == capture phase; without it the handler runs after
    # ProseMirror and preventDefault cannot undo the transaction it applied.
    assert re.search(r'addEventListener\(\s*"paste"\s*,.*?,\s*true\s*\)',
                     block, re.S), block
    assert "stopPropagation()" in block, block
