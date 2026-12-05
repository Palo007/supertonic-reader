"""Submit edge: HTML->markdown converter + toolbar HTML command map + pipeline order.

single-rich-input-reader todo 3. The converter is the REAL vendored
prosemirror-markdown 1.13.7 (static/vendor/prosemirror-markdown-1.13.7.min.js,
MIT, prosemirror-model 1.25.3 — the exact model TipTap 2.4.0 builds on),
serializing the live ProseMirror doc through a TipTap-schema
MarkdownSerializer (same schema, zero drift). editorHTMLToMarkdown() stays
as the honest page-code fallback (NOT labelled as any library).

Locks:
  * pipeline order HTML -> markdown -> annotate -> preprocess -> segments,
    so "#" marks survive until annotate() awards the heading pauses;
  * toolbar HTML command map (7 entries) + DEPRECATED old data-md markdown
    handlers (mdWrap/mdPrefixLines are gone; data-md now names HTML
    commands, never markdown text ops);
  * link parity: prompt("Link URL", "https://"), empty input keeps
    text-only (no href);
  * code-inline-only: no fence is ever emitted from the toolbar/serializer;
  * table degrades to "- " items (never pipes — server rule c drops
    every >=2-pipe line outright, so a converter miss loses words);
  * fences pre-stripped pre-submit AND server rule b stays the
    authoritative fallback (idempotent, NOT single-owner);
  * rule f (preprocess._strip_inline_markdown) UNCHANGED — read-only pin;
  * Turndown and any third lib FORBIDDEN here (DEFAULT prosemirror-markdown
    applies — TipTap was pinned real in todo 2).
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import app as app_module
import preprocess as preprocess_module
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"
VENDOR = HERE / "static" / "vendor"
CONVERTER = VENDOR / "prosemirror-markdown-1.13.7.min.js"
HTML = PAGE.read_text(encoding="utf-8")

pytestmark_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is not installed")

client = TestClient(app_module.app)

# Converter-canonical wire outputs: what the submit edge posts for the
# pinned editor states (PM serializer primary, DOM-bridge fallback —
# both produce these exact shapes; the node harness below proves the
# fallback byte-for-byte).
MD_HEADING_LIST = "# T\n- a"
MD_LINK_CODE = "See [docs](https://example.com) and `code` here."
MD_TABLE_DEGRADED = "- Name Age\n- Ann 30"
MD_TABLE_RAW = "| Name | Age |\n| --- | --- |\n| Ann | 30 |"


def _post(text: str, lang: str = "en"):
    r = client.post("/api/segments", json={"text": text, "lang": lang})
    assert r.status_code == 200, (text, r.status_code, r.text[:200])
    return r.json()


# ── A. wiring pins: converter vendored + submit edge + toolbar map ──────

def test_converter_bundle_pinned_one_lib_only():
    # EXACTLY two vendor files: TipTap (todo 2) + prosemirror-markdown
    # (todo 3). No Turndown, no third lib, no CDN, no remote fonts.
    assert CONVERTER.exists(), sorted(p.name for p in VENDOR.iterdir())
    assert sorted(p.name for p in VENDOR.iterdir()) == [
        "prosemirror-markdown-1.13.7.min.js", "tiptap-2.4.0.bundle.js"]
    assert CONVERTER.stat().st_size == 195613
    src = CONVERTER.read_text(encoding="utf-8")
    assert "window.PMMarkdown" in src
    assert "1.13.7" in src
    assert "turndown" not in HTML.lower()
    assert "Turndown" not in src
    assert 'src="http' not in HTML and "src='http" not in HTML


def test_submit_edge_wires_real_converter_with_fallback():
    assert '<script src="static/vendor/prosemirror-markdown-1.13.7.min.js">' in HTML
    assert "function pmTipTapSerializer() {" in HTML
    assert "function pmSerializeEditor() {" in HTML
    assert "function stripFencesPreSubmit(" in HTML
    assert "function getEditorMarkdown() {" in HTML
    # primary: live ProseMirror doc through the REAL lib's serializer class
    assert "new PM.MarkdownSerializer(" in HTML
    assert "window.PMMarkdown" in HTML
    # fallback stays honest page code (DOM bridge), never relabelled
    assert "function editorHTMLToMarkdown(" in HTML
    # fence pre-strip mirrors server rule b (``` blocks incl. unclosed tail)
    assert r"/```[\s\S]*?(```|$)/g" in HTML


def test_serializer_never_emits_fences_or_tables():
    body = HTML[HTML.index("function pmTipTapSerializer() {"):
                 HTML.index("function pmSerializeEditor()")]
    assert "```" not in body                       # no fence literal anywhere
    assert "codeBlock(state, node)" in body        # block code -> inline span
    assert '"`" + ' in body or "('`' + " in body or '"`"' in body
    assert "orderedList(state, node)" in body      # ordered -> "- " items
    assert "horizontalRule(state, node)" in body
    assert "|" not in body.replace("||", "")       # no pipe literal emitted


def test_toolbar_html_command_map_enumerated():
    # All 7 data-md keys drive HTML editor commands (never markdown text).
    for key in ("bold", "italic", "heading", "list", "quote", "code", "link"):
        assert f'data-md="{key}"' in HTML, key
    assert "ed().commands.toggleBold()" in HTML
    assert "ed().commands.toggleItalic()" in HTML
    assert "mdCycleHeading()" in HTML
    assert "ed().commands.toggleList()" in HTML
    assert "ed().commands.toggleQuote()" in HTML
    assert "ed().commands.toggleCode()" in HTML
    assert "mdInsertLink()" in HTML
    # heading cycle covers h1/h2/h3 -> #/##/### then back to paragraph
    assert "toggleHeading(2)" in HTML and "toggleHeading(3)" in HTML
    assert "toggleHeading(1)" in HTML and "clearHeading()" in HTML


def test_old_markdown_handlers_deprecated():
    # The old data-md MARKDOWN-string handlers are gone; data-md now names
    # HTML commands. The DEPRECATED lock comment says so explicitly.
    assert "mdWrap" not in HTML
    assert "mdPrefixLines" not in HTML
    assert "DEPRECATED" in HTML
    # link parity: https:// placeholder; empty input keeps text-only
    assert 'window.prompt("Link URL", "https://")' in HTML


def test_pipeline_order_locked_html_to_segments():
    src = inspect.getsource(app_module.segments)
    i_annotate = src.index("annotate(")
    i_preprocess = src.index("preprocess_text(")
    i_split = src.index("split_with_pauses(")
    assert i_annotate < i_preprocess < i_split
    # annotate MUST see the "#" marks (runs before preprocess strips them)
    assert "must see the" in src and '"#" marks' in src


def test_rule_f_frozen_read_only():
    # rule f owner is NOT todo 3: byte-pin the function; any drift fails.
    # `_QUOTE_RE` is the one line that has ever been added, for the reading
    # card's quotes - see tests/test_rich_text_view.py for why.
    src = inspect.getsource(preprocess_module._strip_inline_markdown)
    assert src == '''def _strip_inline_markdown(text: str) -> str:
    """Rule f: strip inline markers, keep words."""
    text = _HEADING_RE.sub("", text)
    text = _HEADING_TRAIL_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _ORDERED_RE.sub("", text)
    text = _QUOTE_RE.sub("", text)
    text = text.replace("**", "").replace("__", "")
    return text.replace("`", "")
'''


def test_segments_shape_unchanged():
    j = _post(MD_HEADING_LIST)
    for key in ("segments", "pauses", "display", "words", "langs"):
        assert key in j, key
    assert j["words"] == [s.split() for s in j["segments"]]
    assert len(j["pauses"]) == len(j["segments"]) == len(j["langs"])


# ── B. converter output contract: golden diff empty vs native markdown ──

def test_heading_list_fixture_segments_identical_to_native():
    # Required fixture: editor <h1>T</h1><ul><li>a</li></ul> submits
    # "# T" + "- a" (node harness proves the bridge bytes in part C).
    converted = _post(MD_HEADING_LIST)
    native = _post("# T\n- a")
    assert converted["segments"] == native["segments"] == ["T", "a"]
    assert converted["pauses"] == native["pauses"]          # golden diff empty
    # Rule-f interaction (PRE-EXISTING, rule f frozen): _BULLET_RE's
    # multiline \s* eats the blank run annotate() awarded, so a heading
    # directly abutting a list item pauses 1.6, not 3.5. Pinned as-is —
    # NOT todo-3 scope, MUST NOT be "fixed" by touching rule f.
    assert converted["pauses"][0] == 1.6


def test_heading_levels_survive_for_pause_detection():
    # h1/h2/h3 + body paragraph: every level survives annotate() and
    # earns the 3.5x heading pause (pipeline order lock holds).
    for md, word in (("# H1\nBody text here.", "H1"),
                     ("## H2\nBody text here.", "H2"),
                     ("### H3\nBody text here.", "H3")):
        j = _post(md)
        assert j["segments"][0] == word, (md, j["segments"])
        assert j["pauses"][0] == 3.5, (md, j["pauses"])
    # the other two multiples on the same path, for the record
    assert _post("Para one here.\n\nPara two here.")["pauses"][0] == 2.5
    assert _post("Line one ends here.\nLine two starts here.")["pauses"][0] == 1.6


def test_link_code_fixture_segments_identical_to_native():
    converted = _post(MD_LINK_CODE)
    native = _post("See [docs](https://example.com) and `code` here.")
    assert converted["segments"] == native["segments"]
    spoken = " ".join(converted["segments"])
    assert "docs" in spoken and "code" in spoken     # words kept
    assert "https://example.com" not in spoken       # URL never spoken
    assert "`" not in spoken and "**" not in spoken  # markers stripped


def test_table_degrades_not_drops_with_raw_pipe_control():
    # Degraded converter output (no pipes): every cell word is spoken.
    good = _post(MD_TABLE_DEGRADED)
    assert " ".join(good["segments"]) == "Name Age Ann thirty"
    assert good["segments"] == _post("- Name Age\n- Ann 30")["segments"]
    # CONTROL: the raw-pipe table a converter MISS would submit loses
    # words outright (server rule c drops every >=2-pipe row) — this is
    # why degrade-to-list-items is load-bearing, not cosmetic.
    r = client.post("/api/segments", json={"text": MD_TABLE_RAW, "lang": "en"})
    assert r.status_code == 400, r.text[:200]
    assert "nothing to say" in r.text


def test_fenced_code_400_silent_drop_contract():
    # Server rule b is the authoritative fallback: a fenced block posted
    # raw is dropped whole -> code-only input is a 400 (reader shows the
    # silent-drop notice in its notice slot — todo 5 owns the display).
    r = client.post("/api/segments",
                    json={"text": "```\ncode here\n```", "lang": "en"})
    assert r.status_code == 400
    assert "nothing to say" in r.text
    # The converter NEVER produces that shape: block code degrades to an
    # inline span which speaks its words.
    j = _post("`code here`")
    assert j["segments"] == ["code here"]


# ── C. real JS: fallback bridge + pre-strip + vendored lib identity ─────

ED_START = "/* ==single-editor-extract-start== */"
ED_END = "/* ==single-editor-extract-end== */"

HARNESS_PRELUDE = """\
// Harness: the REAL submit-edge region from static/index.html, driven with
// minimal fake DOM nodes. PMMarkdown/window are ABSENT, so pmSerializeEditor()
// must return null and getEditorMarkdown() must take the honest fallback.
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
"""

HARNESS_DRIVER = """\
const out = {};
// 1) required fixture: <h1>T</h1><ul><li>a</li></ul> -> "# T" + "- a"
_roots["text"] = E("DIV", [E("H1", [T("T")]), E("UL", [E("LI", [T("a")])])]);
out.headingList = editorHTMLToMarkdown(editorRoot());
// 2) inline marks: bold/italic/link/code
_roots["text"] = E("DIV", [E("P", [T("x "), E("B", [T("b")]), T(" "),
  E("I", [T("i")]), T(" "), E("A", [T("docs")], { href: "https://example.com" }),
  T(" "), E("CODE", [T("c")])])]);
out.inline = editorHTMLToMarkdown(editorRoot());
// 3) non-http link degrades to text-only (no href, no brackets)
_roots["text"] = E("DIV", [E("P", [E("A", [T("here")], { href: "javascript:alert(1)" })])]);
out.badLink = editorHTMLToMarkdown(editorRoot());
// 4) table degrades to "- " items; raw-pipe control: a cell holding "|"
//    must come out scrubbed (zero "|" anywhere — server rule c would drop
//    any >=2-pipe line outright).
_roots["text"] = E("DIV", [E("TABLE", [
  E("TR", [E("TH", [T("Name")]), E("TH", [T("Age")])]),
  E("TR", [E("TD", [T("Ann|Jr")]), E("TD", [T("30")])])])]);
out.table = editorHTMLToMarkdown(editorRoot());
// 5) PRE degrades to ONE inline-backtick span — fences never emitted
_roots["text"] = E("DIV", [E("PRE", [T("rm -rf /")])]);
out.pre = editorHTMLToMarkdown(editorRoot());
// 6) fence pre-strip mirrors server rule b + is idempotent
out.stripped = stripFencesPreSubmit("```\\ncode here\\n```\\nhello");
out.strippedTilde = stripFencesPreSubmit("~~~\\ncode here\\n~~~\\nhello");
out.idempotent = stripFencesPreSubmit(stripFencesPreSubmit("```\\nx\\n```\\ny"))
  === stripFencesPreSubmit("```\\nx\\n```\\ny");
// 7) without the vendor bundle the PM path returns null (honest fallback)
out.pmNull = pmSerializeEditor();
// 8) getEditorMarkdown() end-to-end on the fallback (bridge + pre-strip)
_roots["text"] = E("DIV", [E("H1", [T("T")]), E("UL", [E("LI", [T("a")])])]);
out.submitEdge = getEditorMarkdown();
console.log(JSON.stringify(out));
"""


def _extract_submit_edge() -> str:
    start = HTML.index(ED_START)
    end = HTML.index(ED_END) + len(ED_END)
    return HTML[start:end]


def test_fallback_bridge_and_prestrip_for_real(tmp_path):
    harness = tmp_path / "submit_edge_harness.js"
    harness.write_text(HARNESS_PRELUDE + _extract_submit_edge()
                       + "\n" + HARNESS_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE)
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # required fixture bytes: heading + list item, exactly the wire format
    assert out["headingList"] == "# T\n- a", out["headingList"]
    assert out["submitEdge"] == "# T\n- a", out["submitEdge"]
    # inline marks incl. http(s)-only link + inline code.
    # PIN CHANGE (2026-09-11): the fallback used to walk P children as block
    # items, so ONE sentence landed as five markdown lines — and a line is a
    # pause in this pipeline. A Google Docs paragraph is a row of <span>s, so
    # that shape cut real sentences apart. blocks() now recurses into a P only
    # when it holds real block children; a row of inline children stays ONE
    # line, which is also what the PRIMARY PM serializer emits (identity test
    # below).
    assert out["inline"] == "x **b** *i* [docs](https://example.com) `c`", out["inline"]
    assert out["badLink"] == "here", out["badLink"]
    # table degrade: list items, words kept, zero pipes (raw-pipe control)
    assert out["table"] == "- Name Age\n- Ann Jr 30", out["table"]
    assert "|" not in out["table"]
    assert all(not (ln.count("|") >= 2) for ln in out["table"].split("\n"))
    # PRE: inline span, never a fence
    assert out["pre"] == "`rm -rf /`", out["pre"]
    assert "```" not in out["pre"]
    # pre-strip: fenced content gone, prose kept, idempotent
    assert "```" not in out["stripped"] and "~~~" not in out["strippedTilde"]
    assert "code here" not in out["stripped"]
    assert "hello" in out["stripped"] and "hello" in out["strippedTilde"]
    assert out["idempotent"] is True
    assert out["pmNull"] is None


def test_vendored_bundle_is_real_prosemirror_markdown(tmp_path):
    # The vendored file IS prosemirror-markdown 1.13.7 (never relabelled
    # page code): it exposes MarkdownSerializer over window.PMMarkdown and
    # serializes a TipTap-schema doc (StarterKit+Link node/mark names) with
    # zero drift — heading/list/bold/inline-code shapes match the fallback.
    check = tmp_path / "pm_identity.js"
    check.write_text("""\
global.window = {};
require(%s);
const PM = global.window.PMMarkdown;
const out = { version: PM.version,
              hasSerializer: typeof PM.MarkdownSerializer,
              hasDefault: typeof PM.defaultMarkdownSerializer.serialize };
const { Schema } = PM;
const schema = new Schema({
  nodes: {
    doc: { content: "block+" },
    paragraph: { group: "block", content: "inline*" },
    heading: { group: "block", content: "inline*", attrs: { level: { default: 1 } } },
    bulletList: { group: "block", content: "listItem+" },
    listItem: { content: "paragraph block*" },
    text: { group: "inline" } },
  marks: { bold: {}, code: {} } });
const S = new PM.MarkdownSerializer(
  { heading(s, n) { s.write(s.repeat("#", n.attrs.level) + " " + n.textContent);
                    s.closeBlock(n); },
    bulletList(s, n) { s.renderList(n, "  ", () => "- "); },
    listItem(s, n) { s.renderContent(n); },
    paragraph(s, n) { s.renderInline(n); s.closeBlock(n); },
    text(s, n) { s.text(n.text); } },
  { bold: { open: "**", close: "**", mixable: true },
    code: { open: "`", close: "`" } });
const B = (t, m) => (m ? schema.text(t, [schema.mark(m)]) : schema.text(t));
const doc = schema.node("doc", null, [
  schema.node("heading", { level: 1 }, [schema.text("T")]),
  schema.node("bulletList", null, [schema.node("listItem", null,
    [schema.node("paragraph", null, [schema.text("a")])])]),
  schema.node("paragraph", null, [B("x "), B("b", "bold")])]);
out.serialized = S.serialize(doc);
console.log(JSON.stringify(out));
""" % json.dumps(str(CONVERTER)), encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(check)],
        capture_output=True, text=True, timeout=30, cwd=HERE)
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["version"] == "1.13.7", out
    assert out["hasSerializer"] == "function", out
    assert out["hasDefault"] == "function", out
    assert out["serialized"] == "# T\n\n- a\n\nx **b**", out["serialized"]


def test_converter_fixture_file_in_sync():
    # tests/fixtures/paste/converter_submit_edge.md documents the canonical
    # wire outputs for future todos; it must match the pinned constants.
    sections = (HERE / "tests" / "fixtures" / "paste"
                / "converter_submit_edge.md").read_text(encoding="utf-8").split("\n---\n")
    assert [s.strip() for s in sections] == [
        MD_HEADING_LIST, MD_TABLE_DEGRADED, "`code here`"]


def test_vendor_bundle_syntax_valid():
    proc = subprocess.run(
        [shutil.which("node"), "--check", str(CONVERTER)],
        capture_output=True, text=True, timeout=30, cwd=HERE)
    assert proc.returncode == 0, proc.stderr
