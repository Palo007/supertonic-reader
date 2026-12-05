# -*- coding: utf-8 -*-
"""The settings keyboard map and its search, run for real by node.

`static/index.html` holds the settings UI - one list behind three doors: the
page (the gear tab), the drawer (Ctrl+,) and the palette (Ctrl+K). The block
between `==settings-ui-start==` / `==settings-ui-end==` is the pure half of
it: the index, `setMatches`, `setPaletteRows` and `setKeyAction`. No document,
no fetch - so node can run that exact source.

Why this file exists at all: a keyboard fault is **invisible on screen**.
Building this UI shook out three of them, and every one looked perfectly
correct in a screenshot:

  * a focus move inside `requestAnimationFrame` never ran, because rAF does
    not fire in a hidden window and the app lives in a WebView2 window that is
    hidden whenever it is not in front;
  * re-rendering the list destroyed the focused row, so focus fell to <body>
    and the NEXT key went nowhere;
  * the palette's own focus timer fired after the hand-over and stole focus
    back to a box that was no longer on screen.

A click-through test sees none of those. `setKeyAction` returning the NAME of
what should happen, rather than doing it, is what makes the map checkable here
instead of in front of a reader.

Same arrangement as the speed-ramp, word-estimate, prompt-template,
voice-per-language and voice-mix mirrors.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


def _block() -> str:
    start = PAGE.index("/* ==settings-ui-start==")
    end = PAGE.index("/* ==settings-ui-end== */")
    return PAGE[start:end]


def _run(body: str, tmp_path: Path):
    harness = tmp_path / "settings_ui_harness.js"
    harness.write_text(_block() + "\n" + body, encoding="utf-8")
    out = subprocess.run([shutil.which("node"), str(harness)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_the_block_is_marked_and_holds_the_pure_half():
    block = _block()
    for fn in ("setMatches", "setPaletteRows", "setKeyAction"):
        assert "function %s(" % fn in block, fn
    assert "const SET_GROUPS" in block
    # the pure half must not reach for the page, or node cannot run it
    for forbidden in ("document.getElementById", "fetch(", "window."):
        assert forbidden not in block, forbidden


def test_every_index_entry_is_complete():
    """A row with no name or no element is a row nobody can find or use."""
    block = _block()
    body = """
const flat = SET_GROUPS.reduce((a,g)=>a.concat(g.items.map(i=>({g:g.id, el:i.el, n:i.n}))), []);
console.log(JSON.stringify({
  n: flat.length,
  groups: SET_GROUPS.map(g=>g.id),
  bad: flat.filter(i=>!i.el || !i.n),
  dupes: flat.map(i=>i.el).filter((e,ix,a)=>a.indexOf(e)!==ix),
}));
"""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        got = _run(body, Path(d))
    assert got["bad"] == []
    assert got["dupes"] == [], "one element cannot be two settings"
    assert got["n"] >= 40
    assert len(got["groups"]) == len(set(got["groups"]))


@requires_node
def test_enter_goes_in_and_esc_comes_out(tmp_path):
    """The one rule the whole map is built from, checked at every level.

    Enter is always one step deeper into the thing under the cursor and Esc is
    always one step back out of it. The case that matters most is the last
    one: Esc while a control has focus must NOT close the drawer. One key, one
    step - otherwise Esc is a key you have to be brave about.
    """
    cases = [
        # where,    editing, key,        mods,               want
        ("",        False, ",",          {"ctrl": True},  "open-drawer"),
        ("",        False, "k",          {"ctrl": True},  "open-palette"),
        ("drawer",  False, ",",          {"ctrl": True},  "open-drawer"),
        ("pal",     False, "k",          {"ctrl": True},  "open-palette"),
        ("pal",     False, "Enter",      {},              "reveal"),
        ("drawer",  False, "Enter",      {},              "enter-edit"),
        ("drawer",  True,  "Enter",      {},              "leave-edit"),
        ("drawer",  True,  "Escape",     {},              "leave-edit"),
        ("drawer",  False, "Escape",     {},              "close"),
        ("pal",     False, "Escape",     {},              "close"),
        ("pick",    False, "Escape",     {},              "pick-cancel"),
        ("pick",    False, "Enter",      {},              "pick-take"),
    ]
    body = """
const CASES = %s;
console.log(JSON.stringify(CASES.map(c =>
  setKeyAction(c[0], c[1], c[2], c[3]))));
""" % json.dumps([[c[0], c[1], c[2], c[3]] for c in cases])
    got = _run(body, tmp_path)
    assert got == [c[4] for c in cases]


@requires_node
def test_level_two_leaves_the_browsers_own_keys_alone(tmp_path):
    """While a control has focus we claim back Enter and Esc and nothing else.

    That is the whole reason level 2 needs no keyboard map of its own: a
    <select> opens its list, a text box takes a caret, Ctrl+A selects, and
    Home/End reach the ends of a slider - all because we do not touch them.
    A settings screen that invents its own text keys is one you have to learn.
    """
    keys = ["a", "Z", " ", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
            "Home", "End", "PageUp", "PageDown", "Backspace", "Tab"]
    body = """
const KEYS = %s;
console.log(JSON.stringify(KEYS.map(k => setKeyAction("drawer", true, k, {}))));
""" % json.dumps(keys)
    assert _run(body, tmp_path) == ["pass"] * len(keys)


@requires_node
def test_typing_a_letter_reaches_the_search_box_without_aiming_at_it(tmp_path):
    """In the drawer a printable key starts filtering, so the box never has to
    be found. Space is the exception: on a switch row it is the toggle."""
    body = """
console.log(JSON.stringify({
  letter: setKeyAction("drawer", false, "q", {}),
  digit:  setKeyAction("drawer", false, "7", {}),
  space:  setKeyAction("drawer", false, " ", {}),
  ctrlA:  setKeyAction("drawer", false, "a", {ctrl: true}),
}));
"""
    got = _run(body, tmp_path)
    assert got["letter"] == "to-search"
    assert got["digit"] == "to-search"
    assert got["space"] == "toggle"
    assert got["ctrlA"] == "pass", "a modifier chord is not typing"


@requires_node
def test_the_name_that_IS_the_word_beats_the_name_that_contains_it(tmp_path):
    """Typing "voice" must offer the setting **Voice** first.

    Found by testing the real page: the action "Open Voices" outranked it,
    because both merely matched and actions were listed first. A palette whose
    top row is not the obvious answer is a palette you stop trusting - and
    Enter acts on the top row, so the cost is a wrong action, not a wrong
    reading.
    """
    body = """
const ALL = [
  {el:"autoVoiceSwitch", n:"Auto-switch voice by language", gname:"Reading", h:""},
  {el:"voice",  n:"Voice", gname:"Reading", h:""},
  {el:"lvoice", n:"Job voice", gname:"Long text jobs", h:""},
];
const ACTS = [{n:"Open Voices"}];
console.log(JSON.stringify(
  setPaletteRows(ALL, [], ACTS, "voice", [], 9)
    .map(r => r.kind + ":" + (r.item ? r.item.n : r.act.n))));
"""
    got = _run(body, tmp_path)
    assert got[0] == "set:Voice"
    assert got[-1] == "act:Open Voices"


@requires_node
def test_a_named_value_outranks_the_setting_that_holds_it(tmp_path):
    """You think "Bullet brief", not "Prompt template" - you named it."""
    body = """
const ALL = [{el:"tplPick", n:"Prompt template", gname:"Summarize", h:""}];
const VALS = [{name:"Bullet brief", value:"t_1", of:"Prompt template", el:"tplPick"}];
console.log(JSON.stringify(
  setPaletteRows(ALL, VALS, [], "bullet", [], 9)
    .map(r => r.kind + ":" + (r.val ? r.val.name : r.item.n))));
"""
    assert _run(body, tmp_path) == ["val:Bullet brief"]


@requires_node
def test_an_empty_palette_opens_on_what_you_keep_changing(tmp_path):
    """No query means Recent, then the commonest actions - so the usual trip
    is Ctrl+K, arrow, arrow: no typing and no reading at all."""
    body = """
const ALL = [
  {el:"speed", n:"Speed", gname:"Reading", h:""},
  {el:"gap",   n:"Sentence gap", gname:"Reading", h:""},
  {el:"voice", n:"Voice", gname:"Reading", h:""},
];
const ACTS = [{n:"A"},{n:"B"},{n:"C"},{n:"D"}];
console.log(JSON.stringify(
  setPaletteRows(ALL, [], ACTS, "", ["voice","speed"], 9)
    .map(r => r.kind + ":" + (r.item ? r.item.n : r.act.n))));
"""
    got = _run(body, tmp_path)
    assert got[:2] == ["set:Voice", "set:Speed"], "recent, most recent first"
    assert got[2:] == ["act:A", "act:B", "act:C"], "then three actions, not four"


@requires_node
def test_search_finds_a_setting_by_any_name_a_reader_might_have(tmp_path):
    """Name, group, help text and the element id all count, because a reader
    may know any one of them and none of the others."""
    body = """
const it = {el:"overlayRows", n:"Card height", gname:"Reading card (hotkey)",
            h:"1 to 20 rows of text."};
console.log(JSON.stringify({
  byName:  setMatches(it, "card height"),
  byGroup: setMatches(it, "hotkey"),
  byHelp:  setMatches(it, "rows"),
  byId:    setMatches(it, "overlayRows"),
  nope:    setMatches(it, "summarize"),
  blank:   setMatches(it, "   "),
}));
"""
    got = _run(body, tmp_path)
    assert got == {"byName": True, "byGroup": True, "byHelp": True,
                   "byId": True, "nope": False, "blank": True}


def test_the_settings_still_live_in_exactly_one_place():
    """The rows drive the REAL controls, which stay in the page inside
    #legacyHost. If that host is ever deleted, the settings go with it - and
    every id, listener and saveSettings binding in the file would break at
    once. This pins the arrangement rather than the markup."""
    assert 'id="legacyHost"' in PAGE
    assert "#legacyHost { display: none !important; }" in PAGE
    for el in ("optsCard", "sumAlgo", "nimPrompt", "rampThreshold", "overlayRows"):
        assert 'id="%s"' % el in PAGE, el
    # and the four hotkeys, which had no UI at all before this
    for el in ("hkSpeak", "hkPause", "hkStop", "hkSummarize"):
        assert 'id="%s"' % el in PAGE, el


#: Interactive elements inside #legacyHost that the Settings UI deliberately
#: does NOT surface, each with the reason. Everything else must be reachable.
#: This list is the whole point of the test below: adding to it is a decision
#: someone has to write down, and forgetting is a failure rather than a
#: silently dead button.
DELIBERATELY_NOT_SURFACED = {
    # The wrapper elements toggleAiBlocks() shows and hides. The Settings UI
    # greys the rows instead (dep: "sumAlgo=nim" and friends), so these three
    # containers have no job left.
    "nimBlock": "container; the rows carry the dependency now",
    "googleBlock": "container; the rows carry the dependency now",
    "localBlock": "container; the rows carry the dependency now",
    "sharedPromptBlock": "container; the rows carry the dependency now",
    "alignerHint": "wrapper; its button and text are surfaced by `only`",
    "optsCard": "the old fold itself",
    "summarizeCard": "the old fold itself",
    "aiCard": "the old fold itself",
    "extraHost": "wrapper for the controls that had no home before",
}


def test_nothing_inside_legacyHost_is_left_unreachable():
    """Every control in the hidden block must be reachable from Settings.

    This test exists because the redesign broke exactly this, and none of the
    other tests noticed: hiding `#legacyHost` also hid **ten buttons** that the
    new UI never re-exposed - the template New/Copy/Rename/Delete, both
    "Refresh models", the three local-model buttons and the aligner re-offer.
    The code still ran and the listeners were still bound; nothing could click
    them. The aligner one broke a documented rule outright, because that button
    is the only thing that makes a declined download not permanent.

    A button that cannot be clicked is not a small bug and it is invisible to
    every other kind of test here, so it gets its own.
    """
    host = PAGE[PAGE.index('<div id="legacyHost"'):PAGE.index("</div><!-- /legacyHost -->")]
    found = re.findall(r"<(?:button|input|select|textarea)[^>]*\bid=\"([^\"]+)\"", host)
    # ids named by the index, either as a setting's element or as one of its
    # action buttons
    indexed = set(re.findall(r'\{ el: "([^"]+)"', PAGE))
    indexed |= set(re.findall(r'\["(\w+)", "[^"]*"\]', PAGE))
    unreachable = sorted(set(found) - indexed - set(DELIBERATELY_NOT_SURFACED))
    assert unreachable == [], (
        "these controls are in the page but nothing in Settings can reach them: "
        + ", ".join(unreachable)
        + ". Add each to SET_GROUPS (as a setting, or in an `acts` list), or "
          "to DELIBERATELY_NOT_SURFACED with the reason.")


def test_the_status_lines_are_mirrored_not_reimplemented():
    """`promptHint`, the two model hints and the local-model status are still
    written by the functions that always wrote them; Settings only shows what
    they say. A second copy of that logic would drift from the first."""
    for fn, el in [("function promptHint(", "promptHint"),
                   ("async function refreshNimModels(", "nimHint")]:
        assert fn in PAGE, fn
    assert "function setWatchNotes(" in PAGE
    for el in ("promptHint", "nimHint", "googleHint", "localHint",
               "localFound", "alignerHintText"):
        assert '"%s"' % el in PAGE, el
    # mirrored with textContent: these lines quote server error strings
    watch = PAGE[PAGE.index("const showExtras"):PAGE.index("  return row;\n}")]
    assert "t.textContent = src.textContent" in watch
    assert "innerHTML" not in watch


def test_an_action_button_clicks_the_original_and_never_a_copy():
    """The Settings button is a proxy: it calls `.click()` on the real one, so
    the original listener runs and there is exactly one implementation."""
    body = PAGE[PAGE.index("const showExtras"):PAGE.index("  return row;\n}")]
    assert "src.click();" in body
    assert "b.disabled = !!src.disabled;" in body, "a dead original must look dead"


def test_a_value_dependency_says_which_value_in_words():
    """A greyed row has to explain itself, and "off — Summarizer" would not:
    the reader needs to know WHICH summarizer brings it back."""
    body = PAGE[PAGE.index("function setDeadBy("):PAGE.index("function setLabelOfValue(")]
    assert '"only when "' in body
    assert '"not while "' in body
    assert "setLabelOfValue" in body, "say the label a reader sees, not the stored value"


def test_a_profile_is_a_value_so_it_needs_no_new_keys():
    """Switching profile from the keyboard adds nothing to the key map.

    A profile is a named thing you choose, exactly like a voice or a prompt
    template, so it is a row whose control is the picker. `Ctrl+,` then Enter
    then Enter, or `Ctrl+K` and its name. The chips in the toolbar stay as the
    mouse path; they were the ONLY path, which is the bug this closes.
    """
    block = _block()
    assert 'el: "__profile"' in block
    assert "big: true" in block
    # the picker list is filled from the server, not written in the index
    assert "pick: []" in block
    assert 'row.pick = SET_PROFILES.map(p => p.name);' in PAGE
    # and it is searchable by the name the reader gave it
    vals = PAGE[PAGE.index("function setValueRows("):PAGE.index("function setValueOn(")]
    assert 'of: "Profile"' in vals


def test_the_profile_row_says_where_you_ARE_not_where_you_clicked():
    """Click a profile, then move one slider, and you are no longer on it.

    A row that kept showing the name would be making a claim about 42 other
    rows that had stopped being true. So the answer is computed by comparing,
    and it is "Custom" the moment anything differs - which also means it is
    right after a restart, with nothing stored anywhere to go stale.
    """
    body = PAGE[PAGE.index("function setActiveProfileName("):
                PAGE.index("function setForgetActive(")]
    assert "currentSettingsBody()" in body
    assert '"Custom"' in body
    assert "JSON.stringify" in body
    # compared over the keys the PROFILE stored, so an older profile still
    # matches on what it knows rather than failing on a field it never had
    assert "Object.keys(saved)" in body


def test_forgetting_a_profile_changes_no_setting():
    """A profile is a bookmark. Deleting one takes the bookmark away, and the
    same stance mixes.json already takes is why there is no .bak."""
    body = PAGE[PAGE.index("async function setDeleteProfile("):]
    body = body[:body.index("\n}")]
    assert "method: \"DELETE\"" in body
    assert "No setting changes." in PAGE
    for forbidden in ("saveSettings", "currentSettingsBody", "loadSettings"):
        assert forbidden not in body, forbidden


def test_the_overlays_state_their_own_hidden_rule():
    """`display: flex` on the drawer beats the `hidden` attribute's display:
    none, so a closed drawer stayed on screen. Every overlay says it."""
    assert ".set-drawer[hidden], .set-pal[hidden], .set-shade[hidden] { display: none; }" in PAGE


def test_the_focus_move_does_not_use_requestAnimationFrame():
    """rAF does not fire in a hidden window and this page runs inside a
    WebView2 window that is hidden whenever it is not in front. A focus move
    that silently never happens is the worst kind of keyboard bug."""
    body = PAGE[PAGE.index("function setReveal("):PAGE.index("function setPalOpen(")]
    # the CALL, not the word - the comment above the fix names it on purpose
    assert "requestAnimationFrame(" not in body
    assert "setTimeout(" in body, "the focus move still has to be deferred"
    assert ".focus({ preventScroll: true })" in body


def test_install_rows_are_not_offered_as_values():
    """The voice box also carries "+ Browse more voices…" and one row per
    installable pack, all marked `__pack__:`. Offering one as a value let
    Enter in the palette "choose" a download."""
    assert "function setRealOptions(" in PAGE
    start = PAGE.index("function setRealOptions(")
    end = PAGE.index("function setPickOptions(")
    body = PAGE[start:end]
    assert 'o.value.slice(0, 2) !== "__"' in body
    assert "!o.disabled" in body


# ── the online-lane retry controls: FIVE wiring sites, not four ───────────
#
# Every other setting in this card is declared in five places: markup, the load,
# BOTH settings payloads, the registry, and the auto-save array that binds
# `saveSettings` to `input`/`change`. The fifth is the one a "four places" list
# forgets, and forgetting it produces a switch that renders, loads and is sent
# by Summarize & Speak and still does not persist when the spinner moves - the
# dead-switch class `test_settings_contract.py` was written for. So each site
# gets its own assertion here rather than one "is it mentioned somewhere" grep.

RETRY_IDS = ("sumRetries", "sumRetryDelay")
RETRY_KEYS = ("summarize_retries", "summarize_retry_delay")


def _slice(start_marker: str, end_marker: str) -> str:
    start = PAGE.index(start_marker)
    return PAGE[start:PAGE.index(end_marker, start)]


def _auto_save_ids() -> list[str]:
    """The array literal that wires `input`/`change` to `saveSettings`."""
    start = PAGE.index('["lang", "voice", "steps"')
    return re.findall(r'"(\w+)"', PAGE[start:PAGE.index("]", start) + 1])


def _algo_options() -> str:
    """The real `#sumAlgo` options as JSON, so a dep string is checked against
    the values the dropdown actually holds rather than a hand-copied list."""
    block = _slice('<select id="sumAlgo">', "</select>")
    opts = re.findall(r'<option value="([^"]+)"[^>]*>([^<]*)</option>', block)
    assert {"nim", "google", "openrouter"} <= {v for v, _ in opts}, opts
    return json.dumps([{"value": v, "textContent": t} for v, t in opts])


def _run_dead(body: str, tmp_path: Path):
    """Run the REAL `setDeadBy` under node.

    It sits outside the pure block - it reads the page - so it is sliced from
    the page the same way `test_a_value_dependency_says_which_value_in_words`
    slices it, and `$` is the single thing stubbed: the one `<select>` the dep
    strings point at, carrying the dropdown's own options.
    """
    stub = """
const SUM_ALGO = {value: "lsa", type: "select-one", options: %s};
const PAGE_ELS = {sumAlgo: SUM_ALGO};
function $(id) { return PAGE_ELS[id] || null; }
function setAlgo(v) { SUM_ALGO.value = v; }
function whyOf(el) { const d = setDeadBy(SET_BY_EL[el]); return d ? d.why : null; }
""" % _algo_options()
    harness = tmp_path / "settings_dead_harness.js"
    harness.write_text(
        _block() + "\n"
        + _slice("function setDeadBy(", "function setShownValue(") + "\n"
        + stub + "\n" + body, encoding="utf-8")
    out = subprocess.run([shutil.which("node"), str(harness)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_the_retry_controls_are_number_boxes_holding_the_server_clamps():
    """min/max/value are `app.py`'s clamps, not the markup's own opinion.

    A spinner that offers 10 retries is not a wrong-looking page, it is a page
    that quietly asks the server for something the server silently rewrites.
    """
    for el, mn, mx, step, val in (("sumRetries", "0", "5", "1", "2"),
                                 ("sumRetryDelay", "0.1", "30", "0.1", "1")):
        tag = re.search(r'<input type="number" id="%s"[^>]*>' % el, PAGE)
        assert tag, el
        for attr, want in (("min", mn), ("max", mx), ("step", step), ("value", val)):
            got = re.search(r'%s="([^"]*)"' % attr, tag.group(0))
            assert got and got.group(1) == want, "%s %s=%r, want %r" % (
                el, attr, got and got.group(1), want)
        assert '<span class="val" id="%sVal">' % el in PAGE, el + " readout"


def test_the_retry_rows_are_gated_to_the_online_lanes():
    """`sumAlgo=nim|google|openrouter`, the `=` form - the offline lanes have no retry
    policy at all, so offering them a number would be a lie."""
    block = _block()
    for el, key in zip(RETRY_IDS, RETRY_KEYS):
        row = re.search(r'\{ el: "%s".*?\},\n' % el, block, re.S)
        assert row, el
        assert 'k: "%s"' % key in row.group(0), el
        assert 'dep: "sumAlgo=nim|google|openrouter|chain"' in row.group(0), el
    # Ratio is not gated by sumAlgo: in percent mode every lane reads it.
    # Sentences is the row that goes dead, and only in percent mode.
    ratio = re.search(r'\{ el: "sumRatio".*?\},\n', block, re.S)
    assert ratio and "dep:" not in ratio.group(0)
    assert 'dep: "sumLength=fixed"' in block


def test_the_retry_settings_ride_BOTH_settings_payloads():
    """`currentSettingsBody` AND the POST inside `summarizeAndSpeak`.

    The rule is stated in the file: a key/model that rides only one of them is
    overwritten with defaults by the other.
    """
    for label, body in (("currentSettingsBody",
                         _slice("function currentSettingsBody()", "\n}\n")),
                        ("summarizeAndSpeak",
                         _slice("async function summarizeAndSpeak(", "let postText = original;"))):
        for el, key in zip(RETRY_IDS, RETRY_KEYS):
            assert '%s: +$("%s").value' % (key, el) in body, "%s: %s" % (label, key)


def test_the_retry_controls_load_and_their_readouts_follow():
    """A stored value that never reaches the `.val` span leaves the label
    showing the markup default next to an input showing the stored one."""
    load = _slice("async function loadSettings(", "let saveTimer = null;")
    for el, key in zip(RETRY_IDS, RETRY_KEYS):
        assert ('if (st.%s != null && st.%s !== "") $("%s").value = st.%s;'
                % (key, key, el, key)) in load, el
        assert '$("%sVal").textContent = $("%s").value;' % (el, el) in load, el
        assert '$("%s").oninput = () => $("%sVal").textContent' % (el, el) in PAGE, el


def test_the_retry_controls_are_IN_THE_AUTO_SAVE_ARRAY():
    """THE fifth site. Without this the two spinners never persist on their own.

    Every immediate sibling is in the list; a control left out of it renders,
    loads, and is sent by Summarize & Speak, and moving it changes nothing until
    some other setting happens to move.
    """
    ids = _auto_save_ids()
    for el in RETRY_IDS:
        assert el in ids, "%s is not wired to saveSettings" % el
    for el in ("sumAlgo", "sumRatio", "sumSentences"):
        assert el in ids, "the siblings moved; this test is looking in the wrong place"


@requires_node
def test_a_greyed_retry_control_says_which_summarizer_would_revive_it(tmp_path):
    """The dep gate, run for real: lsa greys both rows, google revives them.

    `setDeadBy` reads the page, so this drives the real function against the
    real registry with only `$` stubbed. The `why` string is checked too,
    because a row that greys without saying why is the other half of the fault.
    """
    body = """
const OUT = {};
["lsa", "google", "nim", "openrouter", "local"].forEach(v => {
  setAlgo(v);
  OUT[v] = %s.map(whyOf);
});
console.log(JSON.stringify(OUT));
""" % json.dumps(list(RETRY_IDS))
    got = _run_dead(body, tmp_path)
    for el in RETRY_IDS:
        assert got["lsa"][RETRY_IDS.index(el)] is not None, \
            "Retries are live for lsa, which has no retry policy"
        assert "Summarizer" in got["lsa"][RETRY_IDS.index(el)], \
            "a dead row must say which summarizer brings it back"
        assert got["google"][RETRY_IDS.index(el)] is None, \
            "google IS an online lane"
    assert got["nim"][0] is None
    assert got["openrouter"][0] is None, "openrouter IS an online lane"
    assert got["local"][0] is not None, "the offline lane is not an online lane"
