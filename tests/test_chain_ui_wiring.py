# -*- coding: utf-8 -*-
"""UI wiring and behaviour checks for the Ordered fallback summarizer.

Static string checks against static/index.html, plus node runs of the pure
half between `==chain-ui-start==` / `==chain-ui-end==` (same convention as
tests/test_settings_ui_js.py: skipped when node is missing).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


def _block() -> str:
    start = HTML.index("/* ==chain-ui-start==")
    return HTML[start:HTML.index("/* ==chain-ui-end== */")]


def _run(body: str, tmp_path: Path):
    h = tmp_path / "chain_harness.js"
    h.write_text(_block() + "\n" + body, encoding="utf-8")
    out = subprocess.run([shutil.which("node"), str(h)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_chain_option_after_local():
    region = HTML.split('id="sumAlgo"', 1)[1].split("</select>", 1)[0]
    assert '<option value="chain">Ordered fallback (first that works)</option>' in region
    assert region.index('value="local"') < region.index('value="chain"')


def test_chain_list_lives_in_the_settings_row_not_the_hidden_host():
    host = HTML[HTML.index('<div id="legacyHost"'):HTML.index("</div><!-- /legacyHost -->")]
    assert "chainList" not in host and "chain-list" not in host and "chainBlock" not in host
    assert 'id="chainLive"' in HTML
    live = HTML.split('id="chainLive"', 1)[1].split(">", 1)[0]
    assert 'aria-live="polite"' in live
    assert HTML.index("</div><!-- /legacyHost -->") < HTML.index('id="chainLive"')
    # the registry row, under AI providers, with the adapter the settings code needs
    row = HTML.split('{ el: "_chain"', 1)[1].split("runs:", 1)[0]
    assert 'k: "summarize_chain"' in row and "chain: true" in row
    assert 'dep: "sumAlgo=chain"' in row and "get:" in row and "set:" in row and "def:" in row
    assert HTML.index('id: "ai"') < HTML.index('{ el: "_chain"')
    assert '["Reset order"' in HTML
    assert 'if (item.chain) return "chain"' in HTML
    assert "renderChainInto(ol)" in HTML.split('if (kind === "chain")', 1)[1]
    assert "Alt+\u2191 / Alt+\u2193" in HTML and "Space turns it on or off" in HTML


def test_toggle_ai_blocks_handles_chain():
    fn = HTML.split("function toggleAiBlocks(", 1)[1].split(chr(10) + "}" + chr(10), 1)[0]
    assert '||val==="chain"' in fn            # isAI: shared prompt shows


def test_both_payload_builders_send_the_chain():
    assert HTML.count("summarize_chain: CHAIN") == 2
    assert "CHAIN = chainNormalize(st.summarize_chain)" in HTML


def test_keyboard_handler_covers_the_keys():
    h = HTML.split("function chainWire(", 1)[1]
    for frag in ('"ArrowUp"', '"ArrowDown"', '"Home"', '"End"', "e.altKey", '" "'):
        assert frag in h, frag
    assert "tabIndex = i === chainFocus ? 0 : -1" in HTML
    assert "draggable = true" in HTML


def test_settings_deps_include_chain():
    # Ratio has no sumAlgo gate any more: in percent mode every lane reads it.
    assert 'dep: "sumLength=fixed"' in HTML
    assert 'dep: "sumAlgo=nim|chain"' in HTML
    assert 'dep: "sumAlgo=nim|google|openrouter|local|chain", note: "promptHint"' in HTML


def test_pure_block_stays_pure():
    b = _block()
    for forbidden in ("document.", "window.", "fetch("):
        assert forbidden not in b, forbidden


@requires_node
def test_chain_move_directions_bounds_and_immutability(tmp_path):
    body = """
const L = chainDefault();
const snap = JSON.stringify(L);
const ids = a => a.map(r => r.id);
console.log(JSON.stringify({
  up: ids(chainMove(L, 2, 1)),
  down: ids(chainMove(L, 0, 1)),
  top: ids(chainMove(L, 3, 0)),
  bottom: ids(chainMove(L, 1, 99)),
  below0: ids(chainMove(L, 2, -5)),
  badFrom: ids(chainMove(L, 9, 0)),
  same: ids(chainMove(L, 2, 2)),
  untouched: JSON.stringify(L) === snap,
  fresh: chainMove(L, 0, 0) !== L,
}));
"""
    g = _run(body, tmp_path)
    assert g["up"] == ["openrouter", "nim", "google", "local", "lsa"]
    assert g["down"] == ["google", "openrouter", "nim", "local", "lsa"]
    assert g["top"] == ["local", "openrouter", "google", "nim", "lsa"]
    assert g["bottom"] == ["openrouter", "nim", "local", "lsa", "google"]
    assert g["below0"][0] == "nim"
    assert g["badFrom"] == ["openrouter", "google", "nim", "local", "lsa"]
    assert g["same"] == g["badFrom"]
    assert g["untouched"] and g["fresh"]


@requires_node
def test_chain_toggle_and_normalize(tmp_path):
    body = """
const L = chainDefault();
const T = chainToggle(L, 2);
const N = chainNormalize([{id:"nim",on:false},{id:"nim",on:true},{id:"bogus"},{id:"lsa"}]);
console.log(JSON.stringify({
  on: T.map(r => r.on), orig: L.every(r => r.on),
  n: N.map(r => r.id + ":" + r.on),
  empty: chainNormalize(null).map(r => r.id),
}));
"""
    g = _run(body, tmp_path)
    assert g["on"] == [True, True, False, True, True]
    assert g["orig"] is True
    assert g["n"] == ["nim:false", "lsa:true", "openrouter:true", "google:true", "local:true"]
    assert g["empty"] == ["openrouter", "google", "nim", "local", "lsa"]


def test_enter_steps_into_the_order_list_even_while_greyed():
    """The drawer's Enter looks for a `.kctl`; the order list has none, so it
    needs its own way in. Found by hand: the row was selected and Enter did
    nothing, so Alt+Up/Down could never be reached by keyboard alone."""
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    start = html.index("function setEnterEdit()")
    body = html[start:html.index("function setLeaveEdit()", start)]
    assert '.chain-list' in body, "Enter must find the order list"
    assert body.index('.chain-list') < body.index('classList.contains("dim")'), \
        "the dim check must not block the order list"
    assert ".focus(" in body


def test_drawer_row_click_ignores_the_order_list():
    """Found by hand: the drawer row's own click handler redrew the row, which
    removed the checkbox mid-click, so ticking a lane off did nothing. Both
    row-click handlers must leave clicks inside the list to the list."""
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    assert html.count('.closest(".kctl, .rst, .chain-list")') == 2
    assert '.closest(".kctl, .rst")' not in html


def test_every_inline_script_still_parses(tmp_path):
    """A trailing `//` comment once swallowed the rest of a line and the whole
    page lost its JavaScript while every string-matching test stayed green."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    prog = tmp_path / "parse.js"
    prog.write_text(
        "const h = require('fs').readFileSync(0, 'utf8');\n"
        r"const re = /<script(?![^>]*src)[^>]*>([\s\S]*?)<\/script>/g;" "\n"
        "let m; const bad = [];\n"
        "while ((m = re.exec(h))) { try { new Function(m[1]); } catch (e) { bad.push(e.message); } }\n"
        "if (bad.length) { console.error(bad.join('; ')); process.exit(1); }\n",
        encoding="utf-8")
    r = subprocess.run([node, str(prog)], input=html, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr


def _focus_slice() -> str:
    """renderChainAll .. chainToggleAt, the focus-restoring part of the page JS."""
    a = HTML.index("function renderChainAll()")
    return HTML[a:HTML.index("function chainResetOrder()", a)]


_FOCUS_SHIM = """
let CHAIN = chainDefault(); let chainFocus = 0;
let lists = [], active = null, focused = [], saved = 0;
function mkLists() {
  lists = [0, 1].map(li => {
    const o = { children: [], contains(e) { return this.children.includes(e); } };
    for (let i = 0; i < 5; i++) o.children.push({ focus() { focused.push(li + ":" + i); } });
    return o;
  });
}
mkLists();
const algoEl = { value: "google" };
let blocks = [];
function toggleAiBlocks(v) { blocks.push(v); }
const document = { querySelectorAll: () => lists, getElementById: () => algoEl,
                   get activeElement() { return active; } };
function renderChainInto() {}
function chainSay() {}
function saveSettings() { saved++; }
function setRenderAll() { mkLists(); }      // the redraw replaces every row node
"""


def _run_focus(body: str, tmp_path: Path, drop_focus_line: bool = False):
    src = _focus_slice()
    if drop_focus_line:
        keep = [ln for ln in src.split("\n") if "target.children[chainFocus]" not in ln]
        assert len(keep) < len(src.split("\n"))
        src = "\n".join(keep)
    h = tmp_path / "chain_focus_harness.js"
    h.write_text(_block() + "\n" + _FOCUS_SHIM + src + "\n" + body, encoding="utf-8")
    out = subprocess.run([shutil.which("node"), str(h)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


_MOVE_BODY = """
active = lists[0].children[2];
chainMoveTo(2, 0);
console.log(JSON.stringify({ focused, chainFocus, saved }));
"""


@requires_node
def test_chain_move_refocuses_the_redrawn_row(tmp_path):
    """saveSettings/setRenderAll replace the row nodes, so focus must be put
    back on row chainFocus of the NEW list the user was in."""
    g = _run_focus(_MOVE_BODY, tmp_path)
    assert g["saved"] == 1 and g["chainFocus"] == 0
    assert g["focused"] == ["0:0"]


@requires_node
def test_editing_the_order_switches_the_summarizer_to_chain(tmp_path):
    """The list is ignored unless the Summarizer is "chain", so a change to it
    must switch a single-lane choice (here Gemini) over."""
    g = _run_focus("active = {}; chainToggleAt(1);\n"
                   "console.log(JSON.stringify({ algo: algoEl.value, blocks }));", tmp_path)
    assert g["algo"] == "chain" and g["blocks"] == ["chain"]


@requires_node
def test_chain_move_refocuses_the_second_list_too(tmp_path):
    g = _run_focus("active = lists[1].children[2]; chainMoveTo(2, 1);\n"
                   "console.log(JSON.stringify({ focused }));", tmp_path)
    assert g["focused"] == ["1:1"]


@requires_node
def test_chain_commit_leaves_focus_alone_when_outside_the_lists(tmp_path):
    g = _run_focus("active = {}; chainMoveTo(2, 0);\n"
                   "console.log(JSON.stringify({ focused, saved }));", tmp_path)
    assert g["saved"] == 1 and g["focused"] == []


@requires_node
def test_chain_toggle_keeps_focus_on_the_toggled_row(tmp_path):
    g = _run_focus("active = lists[0].children[3]; chainToggleAt(3);\n"
                   "console.log(JSON.stringify({ focused, chainFocus, on: CHAIN[3].on }));",
                   tmp_path)
    assert g["chainFocus"] == 3 and g["on"] is False
    assert g["focused"] == ["0:3"]


@requires_node
def test_focus_tests_fail_without_the_focus_line(tmp_path):
    """Mutation check on a copy: with chainCommit's focus line deleted the
    restore tests' observation (a focused row) disappears."""
    g = _run_focus(_MOVE_BODY, tmp_path, drop_focus_line=True)
    assert g["focused"] == []
