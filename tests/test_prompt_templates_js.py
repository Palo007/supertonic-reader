# -*- coding: utf-8 -*-
"""The page's prompt-template block, run for real by node.

Same trick as `tests/test_speed_ramp.py`: the marked region between
`==prompt-templates-start==` and `==prompt-templates-end==` is pulled out of
`static/index.html` and executed against a small fake DOM. The behaviour that
makes this rework worth doing is behaviour, not markup, so asserting on ids
would prove nothing:

- picking a template activates it — there is no second "load" button, and
  nothing can silently overwrite the box;
- typing into the built-in FORKS it, so the default can never be edited away;
- delete falls back to the built-in rather than to another template;
- the cap holds.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAGE = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def _block() -> str:
    start = PAGE.index("/* ==prompt-templates-start==")
    end = PAGE.index("/* ==prompt-templates-end== */")
    return PAGE[start:end]


def test_the_block_is_marked_for_extraction():
    block = _block()
    for fn in ("function renderTemplates(", "function onPromptInput(",
               "function tplNew(", "function tplCopy(",
               "function tplRename(", "function tplDelete("):
        assert fn in block, fn


# A fake DOM: just enough for the block to run. `$` is the page's own helper,
# which the block assumes exists.
HARNESS_PREFIX = """
function mkEl(tag) {
  return {
    tag, value: "", textContent: "", _attrs: {}, children: [],
    setAttribute(k, v) { this._attrs[k] = String(v); },
    getAttribute(k) { return k in this._attrs ? this._attrs[k] : null; },
    removeAttribute(k) { delete this._attrs[k]; },
    replaceChildren(...kids) { this.children = kids; },
    appendChild(k) { this.children.push(k); },
  };
}
const ELS = {
  tplPick: mkEl("select"),
  nimPrompt: mkEl("textarea"),
  promptHint: mkEl("div"),
};
globalThis.document = { createElement: mkEl };
globalThis.$ = id => ELS[id] || null;
globalThis.saveSettings = () => { globalThis.SAVES = (globalThis.SAVES || 0) + 1; };
globalThis.setTimeout = (fn) => { fn(); return 0; };
globalThis.clearTimeout = () => {};
globalThis.window = { prompt: () => globalThis.NEXT_NAME,
                      confirm: () => globalThis.NEXT_CONFIRM };
function optionValues() { return ELS.tplPick.children.map(o => o.value); }
function optionLabels() { return ELS.tplPick.children.map(o => o.textContent); }
function fail(msg) { console.error("FAIL: " + msg); process.exit(1); }
function eq(got, want, msg) {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) fail(msg + " -- got " + a + " want " + b);
}
"""


def _run(body: str, tmp_path: Path) -> str:
    node = shutil.which("node")
    harness = tmp_path / "tpl_harness.js"
    harness.write_text(HARNESS_PREFIX + _block() + "\n" + body, encoding="utf-8")
    proc = subprocess.run([node, str(harness)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return proc.stdout


needs_node = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node is not installed")


@needs_node
def test_the_built_in_is_row_zero_and_is_shown_in_full(tmp_path):
    """It used to be an empty box plus a placeholder explaining the rule."""
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"}];
TPL_ACTIVE = "";
renderTemplates();
eq(optionValues(), ["", "t_a"], "built-in is first");
eq(optionLabels()[0], "Built-in (default)", "built-in label");
eq(ELS.nimPrompt.value, "THE DEFAULT", "default text is shown");
eq(ELS.nimPrompt.getAttribute("data-builtin"), "1", "marked read-only-ish");
console.log("ok");
""", tmp_path)


@needs_node
def test_picking_a_template_activates_it_in_one_act(tmp_path):
    _run("""
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"},
            {id: "t_b", name: "Formal", text: "formal"}];
TPL_ACTIVE = "t_b";
renderTemplates();
eq(ELS.nimPrompt.value, "formal", "box follows the active template");
eq(ELS.tplPick.value, "t_b", "dropdown follows too");
eq(ELS.nimPrompt.getAttribute("data-builtin"), null, "not the built-in");
console.log("ok");
""", tmp_path)


@needs_node
def test_typing_into_the_built_in_forks_it_and_keeps_the_default(tmp_path):
    """The one way to leave the built-in view — and it cannot lose the default."""
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [];
TPL_ACTIVE = "";
renderTemplates();
ELS.nimPrompt.value = "THE DEFAULT, edited";
onPromptInput();
eq(TPL_LIST.length, 1, "a template was created");
eq(TPL_LIST[0].name, "Built-in (copy)", "named as a copy");
eq(TPL_LIST[0].text, "THE DEFAULT, edited", "carries the edit");
eq(TPL_ACTIVE, TPL_LIST[0].id, "the copy is now active");
eq(TPL_DEFAULT_PROMPT, "THE DEFAULT", "the default itself is untouched");
console.log("ok");
""", tmp_path)


@needs_node
def test_typing_saves_without_a_button(tmp_path):
    """The old lane needed 'Save prompt -> slot' and could overwrite a slot."""
    _run("""
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"}];
TPL_ACTIVE = "t_a";
renderTemplates();
globalThis.SAVES = 0;
ELS.nimPrompt.value = "shorter";
onPromptInput();
eq(TPL_LIST[0].text, "shorter", "the edit landed in the active template");
eq(globalThis.SAVES, 1, "and it saved itself");
console.log("ok");
""", tmp_path)


@needs_node
def test_a_fork_mid_typing_does_not_rewrite_the_box(tmp_path):
    """renderTemplatePick() refreshes the dropdown only, so the caret stays."""
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [];
TPL_ACTIVE = "";
renderTemplates();
ELS.nimPrompt.value = "x";
onPromptInput();
eq(ELS.nimPrompt.value, "x", "the box still holds what was typed");
console.log("ok");
""", tmp_path)


@needs_node
def test_delete_falls_back_to_the_built_in(tmp_path):
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"},
            {id: "t_b", name: "Formal", text: "formal"}];
TPL_ACTIVE = "t_a";
renderTemplates();
globalThis.NEXT_CONFIRM = true;
tplDelete();
eq(TPL_LIST.map(t => t.id), ["t_b"], "only that one went");
eq(TPL_ACTIVE, "", "back to the built-in, not to another template");
eq(ELS.nimPrompt.value, "THE DEFAULT", "and the box shows it");
console.log("ok");
""", tmp_path)


@needs_node
def test_delete_and_rename_refuse_on_the_built_in(tmp_path):
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"}];
TPL_ACTIVE = "";
renderTemplates();
globalThis.NEXT_CONFIRM = true;
globalThis.NEXT_NAME = "Nope";
tplDelete();
tplRename();
eq(TPL_LIST.length, 1, "nothing was deleted");
eq(TPL_LIST[0].name, "Brief", "nothing was renamed");
console.log("ok");
""", tmp_path)


@needs_node
def test_declining_the_delete_confirm_keeps_the_template(tmp_path):
    _run("""
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"}];
TPL_ACTIVE = "t_a";
renderTemplates();
globalThis.NEXT_CONFIRM = false;
tplDelete();
eq(TPL_LIST.length, 1, "a declined confirm changes nothing");
eq(TPL_ACTIVE, "t_a", "and the active one is unchanged");
console.log("ok");
""", tmp_path)


@needs_node
def test_rename_trims_and_refuses_an_empty_name(tmp_path):
    _run("""
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"}];
TPL_ACTIVE = "t_a";
renderTemplates();
globalThis.NEXT_NAME = "   ";
tplRename();
eq(TPL_LIST[0].name, "Brief", "an all-space name is refused");
globalThis.NEXT_NAME = "  Bullet brief  ";
tplRename();
eq(TPL_LIST[0].name, "Bullet brief", "a real name is trimmed and kept");
console.log("ok");
""", tmp_path)


@needs_node
def test_copy_of_the_built_in_carries_the_default_text(tmp_path):
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [];
TPL_ACTIVE = "";
renderTemplates();
tplCopy();
eq(TPL_LIST.length, 1, "a copy was made");
eq(TPL_LIST[0].text, "THE DEFAULT", "starting from the default");
eq(TPL_ACTIVE, TPL_LIST[0].id, "and it is active");
console.log("ok");
""", tmp_path)


@needs_node
def test_the_cap_holds_for_new_copy_and_the_built_in_fork(tmp_path):
    """Must match app.PROMPT_TEMPLATE_MAX; test_prompt_templates.py pins that."""
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [];
for (let i = 0; i < TPL_MAX; i++) TPL_LIST.push({id: "t_" + i, name: "P" + i, text: "t"});
TPL_ACTIVE = "";
renderTemplates();
tplNew();
eq(TPL_LIST.length, TPL_MAX, "New is refused at the cap");
tplCopy();
eq(TPL_LIST.length, TPL_MAX, "Copy is refused at the cap");
ELS.nimPrompt.value = "edited";
onPromptInput();
eq(TPL_LIST.length, TPL_MAX, "the built-in fork is refused at the cap too");
console.log("ok");
""", tmp_path)


@needs_node
def test_an_active_id_naming_nothing_renders_as_the_built_in(tmp_path):
    """Mirrors the server's own fallback, so the two cannot disagree."""
    _run("""
TPL_DEFAULT_PROMPT = "THE DEFAULT";
TPL_LIST = [{id: "t_a", name: "Brief", text: "short"}];
TPL_ACTIVE = "t_gone";
renderTemplates();
eq(TPL_ACTIVE, "", "the dangling id was cleared");
eq(ELS.nimPrompt.value, "THE DEFAULT", "and the built-in is shown");
console.log("ok");
""", tmp_path)


@needs_node
def test_a_template_name_is_never_written_as_html(tmp_path):
    """Names are user text. textContent, never innerHTML — the audit in
    tests/test_rich_text_view_js.py counts sinks, and this block adds none."""
    out = _run("""
TPL_LIST = [{id: "t_a", name: "<img src=x onerror=1>", text: "short"}];
TPL_ACTIVE = "t_a";
renderTemplates();
eq(optionLabels()[1], "<img src=x onerror=1>", "kept verbatim as text");
console.log("ok");
""", tmp_path)
    assert "ok" in out
    # The property access, not the word: the block's own comment names it.
    assert not re.search(r"\.innerHTML", _block())
