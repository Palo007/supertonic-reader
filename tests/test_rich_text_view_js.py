"""The rich reading view executed for real by node (DOM stubs, no browser).

Follows tests/test_tab_cycle_js.py: the REAL functions are extracted from
static/index.html and driven with stubbed DOM. Pins the reading-view contract:

  * D5 security invariant: displayHTML escapes FIRST, so pasted
    <script>/<img onerror> stay literal text, never tags;
  * markdown markers become fixed tags around already-escaped words
    (heading / bold / code / italic / list / quote / link-as-text);
  * every displayed word is wrapped in span.w data-k="n";
  * one renderSegs pass marks the ACTIVE chunk .seg.on and carries the word
    spans;
  * the word clock advances .w-on across data-k as audio.currentTime moves,
    and STOPS (rAF cancelled) on pause / segment end — the leaked-frame fail.

Task 4 sink audit (input scope — `grep -n innerHTML static/index.html`):
19 `.innerHTML =` assignments total; delta +2 vs the 17 pre-plan baseline,
both from Todo 2's preview work, both esc-first justified:
  * `host.innerHTML = String(html)` (sanitizePreview parse slot): input is
    already esc-first mdLite output, the host div is detached (never in the
    document), it is allowlist-walked immediately, and only the post-walk
    `host.innerHTML` is returned;
  * `$("mdPreview").innerHTML = sanitizePreview(mdLite(esc(md)))`: esc-first
    -> mdLite fixed tags -> D3 allowlist. The EXACT order string is pinned
    canonically in test_paste_roundtrip.py::test_esc_first_sink_order_pinned
    — referenced here, NOT duplicated.
Error labels ($err/dErr/lerr/vErr, dictErr, voice-card .err) all write via
textContent (never parsed); source view + view-toggle write via textContent.
BOUNDARY: reader-side sinks ($segs, $meta) and the jobs-table HTML belong to
the sibling plan / pre-existing features — out of scope here, named but not
asserted beyond the closed count.

Task 13 sink audit (reader paths — `rg -n innerHTML static/index.html`,
re-run 2026-09-10): 19 assignments, byte-identical target set to the
todo-5/8 audits above; todos 7 (GlobalClock), 9/10/11 (server-only) and 12
(pipe window) added ZERO innerHTML sinks — todo-12's error path
pipeSegError writes via textContent only (tested below). Per-hit
justification (same-line or adjacent esc()/sanitize, else class):
  esc-first interpolated: $("voice") (:886 — esc each name/label/gender),
    $("modelsMeta") (:3826-28), engSel (:3904-05),
    $("modelsList") (:3867 — asset/engine builders esc names/meta/labels),
    $("voiceGrid") (:4013 — voiceCardHtml esc throughout);
  esc-first reader (NEW this plan, tested below): $("segs") (:2511 —
    displayHTML esc-first + esc(err) + esc(langTag)), $("meta") (:2596 —
    numeric counts + constant templates, no user text),
    $("fenceNotice") (:2609 — esc(CONSTANT));
  detached/constant/read-copy: host (:1633 — detached + allowlist-walked,
    only post-walk host.innerHTML returned), $("lvoice") (:887 — read-copy
    of already-escaped voice HTML), $("lang")/$("llang") (:1052-53 —
    constant ALLOWED list), $("jobs") :3696 (constant);
  PRE-EXISTING, unchanged, count-pinned only (sibling plan / prior
    features — NOT re-litigated here): $("dLang") x3 (:1057/:3320/:3329 —
    server-config interpolation).
  FIXED (review pass, 2026-09-18): $("dropName") is no longer an innerHTML
    sink at all — setFile() now builds a <strong> node plus a text node and
    assigns them with replaceChildren(), so the local filename never reaches
    innerHTML. $("jobs") :3708 (renderJob table) keeps its two innerHTML
    assignments (the "No jobs yet" constant and the card-list template) but
    renderJob() now runs j.name/j.error through the file's existing esc()
    helper before they reach the template, the same way voiceCardHtml/
    packCardHtml already escape server-supplied fields.
Input/preview sinks belong to the sibling plan — excluded: the editor write
path is esc-built setContent (test_single_paste.py) and mdPreview/input
sinks were removed by the todo-2 swap (see audit notes above).

Skipped when node is not installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

START = "/* ==rich-reader-extract-start== */"
END = "/* ==rich-reader-extract-end== */"
RENDER_START = "function renderSegs() {"
RENDER_END = "\n$(\"segs\").onclick"
ESC_START = "const esc = "
ESC_END = "\nfunction showInitError"

PRELUDE = """\
// Harness: real esc + the rich-reader block + real renderSegs extracted from
// static/index.html, driven with DOM stubs. Prints a JSON trace.
const P = { playing:false, waiting:false, pausedInGap:false, idx:0, cur:0,
            segs:[], langs:[], blobs:[], failed:[], urls:[],
            displays:[], wordLists:[], wordTimer:null };
// addEventListener/removeEventListener are NOT decoration: the extracted
// block runs `AUD.forEach(el => el.addEventListener("loadedmetadata", ...))`
// at load, so a stub without them kills the whole harness before any test
// assertion runs (TypeError: el.addEventListener is not a function).
const AUD = [ { dataset:{}, currentTime:0, duration:0, paused:false, ended:false,
                pause(){}, play(){ return Promise.resolve(); },
                addEventListener(){}, removeEventListener(){} },
              { dataset:{}, currentTime:0, duration:0, paused:false, ended:false,
                pause(){}, play(){ return Promise.resolve(); },
                addEventListener(){}, removeEventListener(){} } ];
const live = () => AUD[P.cur];
const URL = { revokeObjectURL(){} };
let raf = null;
const requestAnimationFrame = (cb) => { raf = cb; return raf; };
const cancelAnimationFrame = (id) => { if (raf === id) raf = null; };
let row0 = { querySelectorAll: () => [] };
const rows = { "0": row0 };
// Inert stub for every non-segs element the extracted block touches at load
// (editor wiring: addEventListener/value/focus; preview repaint: innerHTML).
const _elStub = () => ({ innerHTML: "", hidden: false, textContent: "",
  value: "", selectionStart: 0, selectionEnd: 0, firstChild: null,
  focus(){}, addEventListener(){}, dispatchEvent(){},
  querySelector: () => null });
const segsEl = { innerHTML: "", scrollTop: 0, clientHeight: 100,
                 querySelector: () => null };
const document = {
  getElementById: (id) => (id === "segs" ? segsEl : _elStub()),
  querySelector: (sel) => (sel === '.seg[data-i="0"]' || sel === '.seg-bg[data-i="0"]' ? rows["0"] : null),
  querySelectorAll: (sel) => [],
  createElement: (tag) => _elStub(),
};
const $ = (id) => document.getElementById(id);
"""

DRIVER = """\
const out = {};
// 1) XSS: escaping happens before any markdown transform (D5).
P.displays = ["<script>alert(1)</script><img src=x onerror=alert(2)>"];
out.xssEscaped = displayHTML(0);
out.xssNoTag = !displayHTML(0).includes("<script>");
P.displays = ["# Title", "**bold** and `code` and *ital* and [link](http://x)"];
const fancy = displayHTML(1);
out.fancy = fancy;
out.mdHeading = displayHTML(0);
out.wordSpans = (displayHTML(0).match(/class="w"/g) || []).length;
out.mdBold = fancy.includes("<b><span class=\\"w\\" data-k=\\"0\\">bold</span></b>");
out.mdCode = fancy.includes("<code>") && fancy.includes("</code>");
out.mdItalic = fancy.includes("<i>") && fancy.includes("</i>");
out.linkAsText = fancy.includes(">link</span>") && !fancy.includes("http://x");
// 2) renderSegs: active chunk + word spans + rich slice in one pass.
//    Todo 5 continuous reader: ONE <article class="flow">, each segment a
//    block-level .seg-bg wrapper carrying .on for the active chunk.
P.segs = ["Title", "Some **bold** text."];
P.displays = ["# Title", "Some **bold** text."];
P.blobs = [null, null]; P.failed = []; P.langs = []; P.detectedLang = "";
P.idx = 0;
renderSegs();
out.segOn = /class="seg[^"]*\\bon\\b/.test(segsEl.innerHTML);
out.segBg = (segsEl.innerHTML.match(/seg-bg/g) || []).length;
out.flowArticle = (segsEl.innerHTML.match(/<article/g) || []).length;
out.segWordSpans = (segsEl.innerHTML.match(/class="w"/g) || []).length;
out.segHeading = segsEl.innerHTML.includes('<span class="md-h md-h1">');
// 3) GlobalClock advances with audio.time via the single on_word path,
//    then stops (raf 0 + marks cleared) on end / pause / gap. timingMode
//    routes word (measured timings[]) vs seg-only (empty -> nothing lit).
const toggles = [];
const mkMarks = (n) => [...Array(n).keys()].map(k => ({
  dataset: { k: String(k) },
  classList: { toggle: (cls, on) => toggles.push([cls, k, on]) },
}));
row0 = { querySelectorAll: (sel) => (sel === ".w" ? mkMarks(4) : []) };
rows["0"] = row0;
P.playing = true; P.waiting = false; P.pausedInGap = false;
P.idx = 0; P.cur = 0;
P.timings = [[{ w: "zero", start: 0, end: 2.5 }, { w: "one", start: 2.5, end: 5 },
              { w: "two", start: 5, end: 7.5 }, { w: "three", start: 7.5, end: 10 }]];
P.pauses = [1];
P.segs = ["zero one two three"]; P.displays = ["zero one two three"];
AUD[0].dataset.seg = "0"; AUD[0].duration = 10; AUD[0].currentTime = 0;
AUD[0].paused = false; AUD[0].ended = false;
out.timingWord = timingMode(0);
const step = () => { const cb = raf; if (cb) cb(); };
startGlobalClock();
AUD[0].currentTime = 0; step();        // t 0   -> word 0 on
AUD[0].currentTime = 5; step();        // t 5   -> word 2 on (advanced!)
AUD[0].ended = true;   step();         // segment over -> clock stops
out.clockRafStoppedAfterEnd = (GlobalClock.raf === 0);
out.clockAdvanced = toggles.some(t => t[0] === "w-on" && t[2] && t[1] === 2);
AUD[0].ended = false;
P.playing = true; startGlobalClock();
P.playing = false; step();             // pause -> clock stops on next tick
out.clockRafStoppedAfterPause = (GlobalClock.raf === 0);
P.timings = [[]];
out.timingSeg = timingMode(0);
out.segOnlyLightsNothing = (() => {    // empty map -> on_word path lights zero spans
  toggles.length = 0;
  on_word(wordAtGlobal(5));
  return !toggles.some(t => t[0] === "w-on" && t[2]);
})();
// 4) Task 4 preview-side: toolbar shapes through esc-first mdLite, and the
//    esc() cover used by textContent-adjacent error labels (labels never
//    parse HTML; interpolated bits elsewhere go through esc — see audit).
P.displays = ["- item", "> quote", "__under__"];
out.mdListItem = displayHTML(0);
out.mdQuoteItem = displayHTML(1);
out.mdUnder = displayHTML(2);
out.errLabelEsc = esc("<img src=x onerror=alert(1)>");
console.log(JSON.stringify(out));
"""


def _extract_rich_block() -> str:
    html = PAGE.read_text(encoding="utf-8")
    start = html.index(START)
    end = html.index(END) + len(END)
    return html[start:end]


def _extract_render_segs() -> str:
    html = PAGE.read_text(encoding="utf-8")
    start = html.index(RENDER_START)
    end = html.index(RENDER_END)
    # include the closing brace of renderSegs (the blank line before onclick)
    tail = html.index("\n", end)
    return html[start:tail]


def _extract_esc() -> str:
    html = PAGE.read_text(encoding="utf-8")
    start = html.index(ESC_START)
    end = html.index(ESC_END)
    return html[start:end]


def test_rich_reader_contract(tmp_path):
    harness = tmp_path / "rich_reader_harness.js"
    block = (_extract_esc() + "\n"
             + _extract_rich_block() + "\n"
             + _extract_render_segs() + "\n")
    harness.write_text(PRELUDE + block + DRIVER, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # D5 security invariant: no attacker tag may survive, angle brackets are
    # escaped even though word-wrapping splits `<script>` into separate spans
    assert out["xssNoTag"] is True, out["xssEscaped"]
    assert "<script" not in out["xssEscaped"].lower(), out["xssEscaped"]
    assert "<img" not in out["xssEscaped"].lower(), out["xssEscaped"]
    assert "&lt;" in out["xssEscaped"], out["xssEscaped"]

    # markdown lite: heading + word spans + inline tags around ESCAPED words
    assert out["mdHeading"].startswith('<span class="md-h md-h1">'), out["mdHeading"]
    assert 'class="w" data-k="0"' in out["mdHeading"], out["mdHeading"]
    assert out["wordSpans"] == 1, out["wordSpans"]
    assert out["mdBold"] is True, out["fancy"]
    assert out["mdCode"] is True, out["fancy"]
    assert out["mdItalic"] is True, out["fancy"]
    assert out["linkAsText"] is True, out["fancy"]

    # renderSegs: active chunk marked, word spans and heading wrapper present
    # (todo 5 allowlisted shape: .on lives on the .seg-bg wrapper inside a
    # single <article class="flow"> — the old exact 'class="seg on"' needle
    # cannot survive the mandated extra class, so the driver matches
    # class="seg[..] on[..]" by regex instead).
    assert out["segOn"] is True
    assert out["segBg"] >= 2, out
    assert out["flowArticle"] == 1, out
    assert out["segWordSpans"] >= 2, out
    assert out["segHeading"] is True

    # GlobalClock: advances (not stuck on the first word) and NEVER leaks
    # a frame; timingMode routes word vs seg-only on the served shape.
    assert out["timingWord"] == "word", out
    assert out["timingSeg"] == "seg", out
    assert out["segOnlyLightsNothing"] is True, out
    assert out["clockAdvanced"] is True, out
    assert out["clockRafStoppedAfterEnd"] is True, out
    assert out["clockRafStoppedAfterPause"] is True, out

    # Task 4 preview-side: toolbar shapes render as fixed tags, never raw meta
    assert "md-li" in out["mdListItem"], out["mdListItem"]
    assert "md-q" in out["mdQuoteItem"], out["mdQuoteItem"]
    assert "<b>" in out["mdUnder"] and "__" not in out["mdUnder"], out["mdUnder"]
    # error-label esc cover: no attacker tag survives esc(), brackets literal
    assert "<img" not in out["errLabelEsc"].lower(), out["errLabelEsc"]
    assert "&lt;" in out["errLabelEsc"], out["errLabelEsc"]


# ── Task 4 preview-side: esc-first asserts on all new sinks ──────────────

import re
from collections import Counter

HTML = PAGE.read_text(encoding="utf-8")

_SINK_RE = re.compile(r"(\S+)\.innerHTML\s*=")

# Closed audit: every `.innerHTML =` assignment in static/index.html, as
# target -> occurrences. single-rich-input-reader todo 2 (allowlisted
# textarea+preview→editor swap, real-bundle correction): the $("mdPreview")
# sink is gone and the correction removed the interim `root` sink too — the
# editor write path is esc-first HTML through TipTap setContent, so this
# list is the pre-existing set minus mdPreview. `host` kept
# (sanitizePreview parse slot); reader-side $("segs")/$("meta") counted but
# owned by the sibling plan.
# ALLOWLISTED PIN CHANGE (single-rich-input-reader todo 5, continuous
# reader): +1 $("fenceNotice") — the fence-drop notice slot, assigned once
# in setFenceNotice() as esc(CONSTANT) (text-only, never raw innerHTML;
# justification + transcripts in
# .omo/evidence/task-5-single-rich-input-reader.txt). The flowing-article
# rewrite reuses the existing $("segs")/$("meta") sinks (same targets,
# same counts); error labels moved to textContent (.seg-err); no other
# new sink.
# TODO-8 RE-AUDIT (single-rich-input-reader todo 8, invariants lockdown):
# `grep -n innerHTML static/index.html` re-run 2026-09-09 — 19 assignments,
# byte-identical target set to the todo-5 audit above (todos 6 and 7 added
# ZERO sinks: transport guard/focus + summarize-history hardening only —
# see .omo/evidence/task-6/task-7-single-rich-input-reader.txt). The ONE
# insertHTML sink (mdInsertLink, fixed todo-8: esc(url) inside the
# http(s)-only gate) is NOT an innerHTML assignment and is enumerated in
# test_single_paste.py::test_link_prompt_url_is_attribute_safe instead.
# HISTORY RICH VIEW RE-AUDIT (2026-09-11): +2 assignments, both on the
# History tab's new rich body, both esc-first AND allowlist-walked:
#   * `host` 1 -> 2 — sanitizeHistoryHTML()'s parse slot, the exact twin of
#     sanitizePreview()'s: a DETACHED div (never in the document), walked
#     immediately, and only the post-walk `host.innerHTML` is returned;
#   * `el` (NEW) — histFillBody()'s rich branch,
#     `el.innerHTML = sanitizeHistoryHTML(mdToEditorHTML(body))`. Two gates,
#     not one: mdToEditorHTML is esc-first (D5 — every text run escaped
#     before any fixed tag is wrapped around it, the same converter the rich
#     paste path already trusts), and the allowlist walk on top keeps only
#     the TipTap StarterKit+Link tag set, stripping every attribute except an
#     http(s) href. It runs only for a web-lane ORIGINAL (the editor's own
#     markdown); hotkey text and summary prose stay on textContent.
#     Pinned in tests/test_history_rich_view.py.
# PACK UI RE-AUDIT (voice-library item 18 session B, 2026-09-11): +2
# assignments, both on the Voices tab's new pack cards, both server-data-only
# and esc()-wrapped at every interpolation:
#   * `$("packsMeta")` — the header line (pack count, bytes on disk, free
#     bytes, cache path), every field through esc();
#   * `$("packsList")` — the card grid, built by packCardHtml(), whose every
#     interpolation is esc(...) over a /api/packs field. No user text reaches
#     either: a pack's id, label, languages, licence and notes come from the
#     adapters' own `assets()` pins, never from the editor or the clipboard.
# The per-file rows kept their own two sinks unchanged; they simply moved
# under the Details toggle. Pinned in tests/test_pack_ui_wiring.py.
#   host (3rd) - renderLocalLaneCard fills #llmList with localLaneCards().
#     Every run in that template goes through esc(), and every value comes
#     from /api/models or /api/summarize/local/status - file names, byte
#     counts, build tags and a path the user typed into #llmPath, which the
#     server echoes back. The scan results next to it are still built as DOM
#     nodes, pinned in tests/test_local_lane_panel.py.
# VOICES-TAB V1 TODO-3 RE-AUDIT (2026-09-26): the net change is -1 `langSel`
# and +1 `host`, and BOTH are deliberate rather than incidental:
#   * `langSel` is GONE. The 52-entry language <select> became a row of chips,
#     so populateVoiceFilters no longer writes <option>s; the selected language
#     moved to a hidden <input id="vLang"> (D5) and the chips write its `.value`.
#     Nothing about that input is a sink - it is a value, never markup.
#   * `host` 3 -> 4 - renderVoiceLangChips()'s
#     `host.innerHTML = voiceLangChipsHtml()`. esc-first at every interpolation:
#     the only user-shaped value in the template is the language code, and it
#     goes through esc(l) (and esc(l) again in the data-lang attribute). The
#     counts beside it are integers from a tally over /api/config's engines and
#     /api/packs' `languages`; `data-act`, `aria-pressed` and the `disabled`
#     flag are built from fixed strings and a boolean. No clipboard text, no
#     file name and no search term reaches this sink - the search term is only
#     ever compared, never rendered. Pinned in
#     tests/test_voices_tab_v1.py (the chip module is extracted and executed).
# VOICES IN THE MENU (2026-10-23): +1 `box` - renderMenuVoices() fills
#   #mvGroups. Every interpolation is esc(...) over /api/config fields
#   (engine label/id, voice label/id/name, language name) or an integer
#   count; class names and data-act values are fixed strings. No clipboard
#   text or search term reaches it. Pinned in tests/test_hidden_voices.py.
_EXPECTED_SINKS = Counter({
    "box": 1,
    '$("voice")': 1,
    '$("lvoice")': 1,
    '$("lang")': 1,
    '$("llang")': 1,
    '$("dLang")': 3,
    "host": 4,
    "el": 1,
    '$("segs")': 1,
    '$("meta")': 1,
    '$("fenceNotice")': 1,
    '$("jobs")': 2,
    '$("modelsMeta")': 1,
    '$("modelsList")': 1,
    '$("packsMeta")': 1,
    '$("packsList")': 1,
    "engSel": 1,
    '$("voiceGrid")': 1,
})


def test_new_sink_audit_closed():
    found = Counter(_SINK_RE.findall(HTML))
    assert found == _EXPECTED_SINKS, (
        "new innerHTML sink without justification: "
        f"{dict(found - _EXPECTED_SINKS)} missing: {dict(_EXPECTED_SINKS - found)}"
    )


_SETFILE_START = "function setFile(f) {"
_SETFILE_END = "\nfunction fmtTime(s) {"
_FMTTIME_START = "function fmtTime(s) {"
_FMTTIME_END = "\nasync function startJob()"
_RENDERJOB_START = "function renderJob(j) {"
_RENDERJOB_END = "\nlet pollTimer = null;"


def _extract_between(start: str, end: str) -> str:
    html = PAGE.read_text(encoding="utf-8")
    s = html.index(start)
    e = html.index(end, s)
    return html[s:e]


def test_dropname_and_jobs_sinks_escape_untrusted_text(tmp_path):
    """Review fix regression: setFile()'s File.name and renderJob()'s
    j.name/j.error are untrusted (a dropped filename; a job name stored and
    echoed back by the server) and must never reach innerHTML raw. setFile()
    now builds DOM nodes via replaceChildren() instead of touching innerHTML
    at all; renderJob() now runs both fields through the file's own esc()
    before they reach the template, same as voiceCardHtml/packCardHtml."""
    harness = tmp_path / "sink_escape_harness.js"
    block = (
        "const created = [];\n"
        "const document = {\n"
        '  createElement: (tag) => { const el = { tag, textContent: "" }; created.push(el); return el; },\n'
        "  createTextNode: (data) => ({ tag: \"#text\", data }),\n"
        "};\n"
        "const dropNameCalls = [];\n"
        'const dropNameEl = { innerHTML: "", replaceChildren: (...nodes) => { dropNameCalls.push(nodes); } };\n'
        'const jnameEl = { value: "" };\n'
        'const els = { dropName: dropNameEl, jname: jnameEl };\n'
        "const $ = (id) => els[id];\n"
        + _extract_between(ESC_START, ESC_END) + "\n"
        + _extract_between(_SETFILE_START, _SETFILE_END) + "\n"
        + _extract_between(_FMTTIME_START, _FMTTIME_END) + "\n"
        + _extract_between(_RENDERJOB_START, _RENDERJOB_END) + "\n"
    )
    driver = """\
const out = {};
setFile({ name: '<img src=x onerror=alert(1)>.txt', size: 2048 });
out.dropNameInnerHTML = dropNameEl.innerHTML;
out.replaceChildrenCalls = dropNameCalls.length;
const nodes = dropNameCalls[0] || [];
out.strongTag = nodes[0] && nodes[0].tag;
out.strongText = nodes[0] && nodes[0].textContent;
out.textNodeData = nodes[1] && nodes[1].data;

out.jobHtml = renderJob({
  id: "j1", status: "done", name: "<script>alert(1)</script>",
  error: "<img src=x onerror=alert(2)>", percent: 100, audio_seconds: 5,
  synth_seconds: 2, voice: "v", lang: "en", total_steps: 1, has_output: false,
});
console.log(JSON.stringify(out));
"""
    harness.write_text(block + driver, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        # node writes UTF-8; without this Windows decodes it as cp1252 and
        # the em dash in the size line comes back as a replacement char.
        capture_output=True, text=True, encoding="utf-8", timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # setFile(): the filename never touches innerHTML — replaceChildren()
    # gets a <strong> textContent node plus a plain text node instead.
    assert out["dropNameInnerHTML"] == "", out
    assert out["replaceChildrenCalls"] == 1, out
    assert out["strongTag"] == "strong", out
    assert out["strongText"] == "<img src=x onerror=alert(1)>.txt", out
    assert out["textNodeData"] == " — 2 KB", out

    # renderJob(): name/error go through esc() before the template.
    assert "<script>alert(1)</script>" not in out["jobHtml"], out["jobHtml"]
    assert "&lt;script&gt;" in out["jobHtml"], out["jobHtml"]
    assert "<img src=x onerror=alert(2)>" not in out["jobHtml"], out["jobHtml"]
    assert "&lt;img src=x onerror=alert(2)&gt;" in out["jobHtml"], out["jobHtml"]


def test_preview_pipeline_wiring_present():
    # ALLOWLISTED PIN CHANGE (todo 2 swap: #mdPreview removed, the editor
    # renders itself): sanitizePreview/mdLite stay for the reading view;
    # the editor write path is pinned below (constant-only innerHTML +
    # text-only construction). Canonical order reference updated in
    # test_paste_roundtrip.py::test_esc_first_sink_order_pinned.
    assert "function sanitizePreview(html) {" in HTML
    assert "function updateMarkdownPreview() {" in HTML
    assert "function getEditorMarkdown()" in HTML
    assert '"<p>" + esc(para) + "</p>"' in HTML
    assert "static/vendor/tiptap-2.4.0.bundle.js" in HTML


def test_preview_source_view_and_toggle_are_text_only():
    # ALLOWLISTED PIN CHANGE (todo 2 swap: mdSource/mdViewToggle removed by
    # plan decision — no stale byte-view; converter round-trip fixture in
    # todo 3 covers it). The remaining write path must stay esc-first.
    assert 'id="mdSource"' not in HTML
    assert "function setEditorMarkdown(" in HTML
    assert '"<p>" + esc(para) + "</p>"' in HTML


def test_error_labels_use_textcontent_never_innerhtml():
    for eid in ("err", "lerr", "vErr"):
        assert re.search(r'\$\("%s"\)\.textContent' % eid, HTML), eid
    assert "box.textContent = msg" in HTML  # dictErr($dErr) single writer
    assert "err.textContent" in HTML  # voice-card .err (querySelector) writer
    for eid in ("err", "dErr", "lerr", "vErr"):
        assert not re.search(r'\$\("%s"\)\.innerHTML' % eid, HTML), eid


# ── Task 8: invariants lockdown (todo-8 extension) ────────────────────
# esc-first on EVERY innerHTML/insertHTML sink: editor nodes (mdInsertLink
# anchor, setEditorMarkdown setContent), reader spans (displayHTML word
# spans, seg-err labels, seg-lang tags), the fence-drop notice slot (m2),
# and generalized URL-attr DENY cases (m3: style/srcset/poster/event
# handlers/javascript:/data:text/html/meta-http-equiv — each inert in the
# editor DOM path). Sink re-audit: 19 innerHTML targets, unchanged since
# todo 5 (see _EXPECTED_SINKS note above); the single insertHTML sink is
# mdInsertLink, fixed todo-8 (esc(url) + http(s)-only gate).

def test_mdinsertlink_url_fix_pins():
    body = HTML[HTML.index("function mdInsertLink() {"):
                HTML.index("\n}\n", HTML.index("function mdInsertLink() {"))]
    assert "/^https?:\\/\\//i.test(url)" in body  # http(s)-only gate kept
    assert "'<a href=\"' + esc(url) + '\">' + esc(sel)" in body  # esc-first
    assert "ed().commands.setLink(url)" in body  # selection path unchanged


def test_editor_write_path_is_esc_first_setcontent():
    body = HTML[HTML.index("function setEditorMarkdown(md) {"):
                HTML.index("\n}\n", HTML.index("function setEditorMarkdown(md) {"))]
    assert "'\"<p>\" + esc(para) + \"</p>\"'" in body or \
        '"<p>" + esc(para) + "</p>"' in body
    assert '"<p></p>"' in body  # empty-editor constant only
    assert "ed().setContent(html);" in body
    assert "innerHTML" not in body


def test_reader_spans_are_esc_first():
    disp = HTML[HTML.index("function displayHTML(i) {"):
                HTML.index("\n}\n", HTML.index("function displayHTML(i) {"))]
    assert "html += esc(t.slice(pos, m.index));" in disp
    assert '`<span class="w" data-k="${k}">${esc(m[0])}</span>`' in disp
    assert "return mdLite(html);" in disp  # esc BEFORE the markdown pass
    segs = HTML[HTML.index("const spans = P.segs.map("):
                HTML.index('html += "</article>";')]
    assert "const err = P.failed[i] ? esc(P.failed[i]) : \"\";" in segs
    assert '`<span class="seg-lang">${esc(P.langs[i])}</span>`' in segs
    assert '<span class="seg-err">${err}</span>' in segs
    # In-place tint path never parses: error labels via textContent only.
    assert 'err.textContent = P.failed[i] ? String(P.failed[i]) : "";' in HTML


def test_fence_notice_slot_is_esc_constant():
    body = HTML[HTML.index("function setFenceNotice(dropped) {"):
                HTML.index("\n}\n", HTML.index("function setFenceNotice(dropped) {"))]
    assert ('$("fenceNotice").innerHTML = dropped ? '
            'esc("Fenced code blocks were skipped (not spoken).") : "";') in body
    assert "P.segs" not in body and "P.displays" not in body  # no user text


def test_bridge_copies_no_url_attr_except_gated_href():
    body = HTML[HTML.index("function editorHTMLToMarkdown(root) {"):
                HTML.index("/* Todo 3 converter: real prosemirror-markdown")]
    assert "innerHTML" not in body and "outerHTML" not in body
    assert "setAttribute" not in body
    # PIN CHANGE (2026-09-11): the bridge also READS "style", so a Google Docs
    # copy — whole selection wrapped in <b style="font-weight:normal">, real
    # bold carried by <span style="font-weight:700"> — stops arriving entirely
    # bold. No URL-bearing attribute joined the list, and no attribute VALUE
    # is copied out except the http(s) href: the style value only feeds the
    # boldStyle()/italicStyle() booleans.
    assert body.count("getAttribute") == 3
    assert 'getAttribute("href")' in body
    assert body.count('getAttribute("style")') == 1
    assert "/^https?:\\/\\//i.test(href)" in body
    for url_attr in ("src", "poster", "srcset", "content", "data-", "action"):
        assert 'getAttribute("%s")' % url_attr not in body


ED_START = "/* ==single-editor-extract-start== */"
ED_END = "/* ==single-editor-extract-end== */"

_BRIDGE_PRELUDE = """\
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


def _extract_bridge() -> str:
    start = HTML.index(ED_START)
    end = HTML.index(ED_END) + len(ED_END)
    return HTML[start:end]


# m3: every URL-attr / handler DENY class as a hostile editor-DOM tree.
# [TAG, attrs, children] — tags upper-cased like DOM tagName.
_DENY_TREES = {
    "style-attr": ["P", {"style": "color:red;position:fixed", "onclick": "alert(1)"},
                   ["styled text"]],
    "svg-onload": ["DIV", {}, [["SVG", {"onload": "alert(1)"}, ["svg text"]]]],
    "img-src-onerror": ["DIV", {}, [["IMG", {"src": "data:image/png;base64,AAAA",
                                               "onerror": "alert(1)"}, []]]],
    "js-href": ["P", {}, [["A", {"href": "javascript:alert(1)"}, ["click me"]]]],
    "data-href": ["P", {}, [["A", {"href": "data:text/html,<script>alert(1)</script>"},
                             ["data link"]]]],
    "meta-equiv": ["DIV", {}, [["META", {"http-equiv": "refresh",
                                        "content": "0;url=javascript:alert(1)"}, []],
                               "body words"]],
    "poster-srcset": ["DIV", {}, [["VIDEO", {"poster": "javascript:alert(1)"}, []],
                                   "film words"]],
    "iframe-src": ["DIV", {}, [["IFRAME", {"src": "https://evil.example/x"}, []],
                               "frame words"]],
}


def _run_bridge_harness(tmp_path):
    import json as _json
    driver = (
        "const CASES = %s;\nconst BREAKOUT = %s;\n"
        % (_json.dumps(_DENY_TREES),
           _json.dumps('https://" onmouseover="alert(1)'))
        + """\
const out = { bridge: {}, anchor: "" };
// 1) every DENY tree through the REAL fallback bridge
for (const [label, tree] of Object.entries(CASES)) {
  _roots["text"] = E("DIV", [build(tree)], {});
  out.bridge[label] = editorHTMLToMarkdown(editorRoot());
}
// 2) the FIXED mdInsertLink anchor shape over a quote-breakout URL
const sel = "text";
const url = BREAKOUT;
out.anchor = '<a href="' + esc(url) + '">' + esc(sel) + "</a>";
// 3) fence-drop notice constant stays literal text through esc
out.notice = esc("Fenced code blocks were skipped (not spoken).");
console.log(JSON.stringify(out));
"""
    )
    harness = tmp_path / "deny_bridge_harness.js"
    esc_src = HTML[HTML.index(ESC_START):HTML.index(ESC_END)]
    harness.write_text(
        _BRIDGE_PRELUDE + esc_src + "\n" + _extract_bridge() + "\n" + driver,
        encoding="utf-8",
    )
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    return _json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def deny_trace(tmp_path_factory):
    return _run_bridge_harness(tmp_path_factory.mktemp("deny_bridge"))


def test_deny_trees_bridge_clean(deny_trace):
    for label, md in deny_trace["bridge"].items():
        low = md.lower()
        assert "javascript:" not in low, f"{label}: js url: {md!r}"
        assert "data:text/html" not in low, f"{label}: data url: {md!r}"
        assert "alert(1)" not in md, f"{label}: handler code leaked: {md!r}"
        assert "<script" not in low, f"{label}: live tag: {md!r}"
        assert "onerror" not in low and "onload" not in low, \
            f"{label}: handler attr: {md!r}"


def test_deny_trees_words_survive(deny_trace):
    want = {"style-attr": "styled text", "svg-onload": "svg text",
            "js-href": "click me", "data-href": "data link",
            "meta-equiv": "body words", "poster-srcset": "film words",
            "iframe-src": "frame words"}
    for label, word in want.items():
        assert word in deny_trace["bridge"][label], (label, deny_trace["bridge"][label])
    # img has no words of its own: the bridge drops the element AND its
    # (empty) content — assert the payload contributes nothing hostile.
    assert deny_trace["bridge"]["img-src-onerror"].strip() == "", deny_trace["bridge"]


def test_mdinsertlink_anchor_shape_inert(deny_trace):
    anchor = deny_trace["anchor"]
    # No raw quote survives esc(url): the href value cannot break out —
    # the whole anchor matches one inert <a href="...">text</a> shape.
    assert re.fullmatch(r'<a href="[^"]*">[^<]*</a>', anchor), anchor
    assert "onmouseover=" not in anchor.replace("onmouseover=&quot;", ""), anchor
    assert "&quot;" in anchor  # the breakout quotes are entity-encoded


def test_fence_notice_constant_inert(deny_trace):
    notice = deny_trace["notice"]
    assert "<" not in notice and ">" not in notice, notice
    assert "Fenced code blocks were skipped" in notice


# ── Task 13: invariants lockdown (todo-13 extension) ─────────────────
# EXACT checkbox (plan lines 155-161):
# `- [ ] 13. Invariants lockdown: no-meta-spoken + escape-then-render
# on reader paths`
# DOM half: every NEW reader sink from todos 5/7/8/9/12 is esc-first —
# displayHTML word-span builders, seg-err error labels, seg-lang tags
# (renderSegs, todo-5 flow rewrite), the fence-notice slot (todo-5),
# and the todo-12 window-fetch error path (pipeSegError, textContent-only).
# Todos 7/8/9/10/11 added no DOM sinks (clock/driver/server-only — the
# closed audit above proves the count stayed 19). Input/preview sinks
# belong to the sibling plan — excluded with reason (see module header).

def test_pipe_seg_error_uses_textcontent_only():
    body = HTML[HTML.index("function pipeSegError(i, msg) {"):
                HTML.index("\n}\n", HTML.index("function pipeSegError(i, msg) {"))]
    assert body.count("textContent") >= 2, body  # .seg-err row + $err
    assert "row.textContent = " in body and "ge.textContent = " in body, body
    assert "innerHTML" not in body, body
    assert '"timings unavailable: " + String(' in body, body  # constant + str


_HOSTILE_SEG_DRIVER = """\
const out = {};
P.segs = ["hello world", "druha veta"];
P.displays = ["hello world", "druha veta"];
P.blobs = [null, null];
P.failed = ["<img src=x onerror=alert(1)>", ""];
P.langs = ["en", 'sk"><script>alert(1)</script>'];
P.pauses = [1, 1]; P.idx = 0;
renderSegs();
out.html = segsEl.innerHTML;
console.log(JSON.stringify(out));
"""


def test_hostile_seg_err_and_lang_render_inert(tmp_path):
    """Hostile P.failed / P.langs through the REAL renderSegs: inert text."""
    harness = tmp_path / "hostile_seg_harness.js"
    block = (_extract_esc() + "\n"
             + _extract_rich_block() + "\n"
             + _extract_render_segs() + "\n")
    harness.write_text(PRELUDE + block + _HOSTILE_SEG_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    html = json.loads(proc.stdout.strip().splitlines()[-1])["html"]
    low = html.lower()
    assert "<img" not in low, html
    assert "<script" not in low, html
    assert "&lt;img" in html, html       # payload rendered as text, not dropped
    assert "&lt;" in html, html          # brackets escaped, not parsed
    assert "&quot;" in html, html        # lang breakout quotes escaped
    assert "seg-err" in html, html       # error label slot still rendered
    assert "seg-lang" in html, html      # lang tag slot still rendered
    assert 'class="w"' in html, html     # span builders intact


def test_meta_sink_has_no_user_text():
    body = HTML[HTML.index('function renderSegs() {'):
                HTML.index('$("segs").innerHTML = html;')]
    assert "P.failed" not in body or "esc(P.failed[i])" in body, body
    meta = HTML[HTML.index("function updateUI() {"):
                HTML.index('$("meta").innerHTML')]
    for leak in ("P.failed[i]", "P.langs", "P.displays", "P.segs[i]",
                   "displayHTML", "segText"):
        assert leak not in meta, (leak, meta)  # counts only, no user text