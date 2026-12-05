# -*- coding: utf-8 -*-
"""The Voices tab's three-state `Show` switch - item 20, voices-tab-v1 todo 1.

`tests/test_catalogue_ui_wiring.py` (item 18) pinned the switch as TWO states by
string-matching `static/index.html`. V1 adds a third - `Not installed` - the
half of the 176-pack catalogue you do NOT have, which until now could not be
asked for without also being shown everything else.

String checks alone cannot answer the question the third state exists to raise:
*does the view actually contain what it claims?* So this file has two halves:

1. static assertions, in item 18's style, that the three states are named in ONE
   place (`VOICE_SCOPES`) and that the localStorage restore validates against
   that list - a third state the restore does not know about is silently
   discarded on the next page load;
2. a **real** execution harness. The actual `voiceScope()`,
   `voiceScopeShowsInstalled()`, `voiceScopeShowsCatalogue()`,
   `catalogueVoicePacks()` bodies, the real `renderVoiceGrid()`, and the real
   three-way `renderPacks` filter are EXTRACTED from the served HTML and run
   under **node** against a measured-shape fixture. Nothing here re-implements
   the code under test; the harness supplies DOM stubs and asserts.

Fixture numbers are measured, not a toy: 71 installed voices across 3 engines
(kokoro 54 + supertonic 12 + piper 5) and 176 catalogue packs of which 5 are
installed, so the catalogue half must render 171. See
`.cline/evidence/voices-inventory.json`.

Todo 5 replaced the last two STUBS in the harness. `voiceCardHtml` and
`licRow` used to be one-line fakes that emitted a bare `<div>`, so the harness
counted cards and never looked inside one - which is exactly where todo 5's
acceptance lives (the four licence rows behind the disclosure, and the in-use
badges). Both are now extracted verbatim, with `isMixVoice`, `fmtKHz`,
`voiceInUseLangs` and `voiceInUseBadge` alongside them, so a stub can no longer
answer a question about the card.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
HARNESS = ROOT / "tests" / "js" / "check-voices-v1.mjs"


def _between(start: str, end: str) -> str:
    """The text from the first `start` through the following `end`."""
    assert start in HTML, f"anchor moved: {start!r} is gone - update this test"
    tail = HTML.split(start, 1)[1]
    assert end in tail, f"closing anchor moved after {start!r} - update this test"
    return start + tail.split(end, 1)[0] + end


def _fn(signature: str) -> str:
    """A whole `function name(...) { ... }`, closing brace included."""
    return _between(signature, "\n}\n")


def _fn1(signature: str) -> str:
    """A ONE-LINE `function name(...) { return ...; }`.

    Two of todo 4's helpers are one-liners, and `_fn` cannot see them: it looks
    for a closing brace on a line of its own.
    """
    assert signature in HTML, f"anchor moved: {signature!r} is gone - update this test"
    tail = HTML.split(signature, 1)[1]
    return signature + tail[: tail.index("}") + 1]


def _const(decl: str) -> str:
    assert decl in HTML, f"declaration moved: {decl!r} is gone - update this test"
    return decl


def _marked_block() -> str:
    """The text between the two `==voices-v1==` markers, markers included.

    The plan asked for these markers "so a test can extract exactly that text and
    execute it". Signature extraction (`_fn`) is finer-grained and is what most of
    this file uses, but it cannot answer the two questions a block boundary can:
    is the scope/filter/sort layer still ONE piece, and is the whole thing still
    syntactically complete JavaScript? A function can be individually fine while
    the layer around it has rotted - a stray brace, a half-removed statement, a
    helper that drifted outside the boundary - and `_fn` walks straight past all
    of it.
    """
    return _between("/* ==voices-v1-start== */", "/* ==voices-v1-end== */")


# --------------------------------------------------------------------------
# the three states exist, and are named in one place
# --------------------------------------------------------------------------
def test_the_switch_offers_exactly_three_states():
    row = HTML.split('<select id="vScope">', 1)[1].split("</select>", 1)[0]
    assert re.findall(r'value="(\w+)"', row) == ["installed", "notInstalled", "all"]
    assert "Installed only" in row and "Not installed" in row and "All (catalogue)" in row


def test_installed_is_still_the_default():
    """A list where 98% of the rows cannot speak is not a voice list."""
    assert '|| "installed"' in _fn("function voiceScope() {")


def test_the_three_states_are_named_in_one_place():
    """VOICE_SCOPES is the single source of the three strings.

    The restore used to hard-code two literals, so a third state it did not know
    about was thrown away on the next load and the switch sprang back. Pointing
    both the validation and the helpers at one array makes adding a fourth state
    a one-line change.
    """
    assert 'const VOICE_SCOPES = ["installed", "notInstalled", "all"];' in HTML
    assert 'const v = (el && el.value) || "installed";' in HTML
    assert 'return VOICE_SCOPES.indexOf(v) >= 0 ? v : "installed";' in HTML


# --------------------------------------------------------------------------
# the marked block: the scope/filter/sort layer is one piece, and it runs
# --------------------------------------------------------------------------
def test_the_block_markers_exist_exactly_once_each():
    """A marker that appears twice is worse than no marker.

    `_between` takes the FIRST start and the first end after it, so a duplicated
    pair would silently make the block a fraction of the layer it claims to
    cover, and every test below would keep passing on the smaller slice.
    """
    assert HTML.count("==voices-v1-start==") == 1, "the start marker is duplicated"
    assert HTML.count("==voices-v1-end==") == 1, "the end marker is duplicated"
    assert HTML.index("==voices-v1-start==") < HTML.index("==voices-v1-end=="), (
        "the markers are the wrong way round"
    )


def test_the_marked_block_holds_the_whole_decision_layer():
    """Scope, filter, fold, chips and sort - and none of the drawing.

    The boundary is a claim about which code is the tab's DECISION layer. If a
    helper drifts out of it, the block stops being the layer and becomes an
    arbitrary slice, so both directions are pinned: what must be inside, and what
    must stay outside because it renders rather than decides.
    """
    block = _marked_block()
    for symbol in (
        "const VOICE_SCOPE_KEY", "const VOICE_SCOPES", "function voiceScope()",
        "function voiceScopeShowsInstalled", "function voiceScopeShowsCatalogue",
        "function catalogueVoicePacks", "function packMatchesFilters",
        "const VOICE_GROUP_FOLDED", "function voiceGroupFolded",
        "function toggleVoiceGroup", "function voiceLangPool",
        "const VOICE_SORT_KEY", "const VOICE_SORTS", "function voiceSort()",
        "function voiceRecentRank", "function sortVoiceRows",
    ):
        assert symbol in block, f"{symbol!r} left the marked block - move a marker"

    for symbol in ("function renderVoiceGrid", "function voiceCardHtml",
                   "function licRow"):
        assert symbol not in block, (
            f"{symbol!r} is inside the block; the markers claim to wrap the "
            f"decision layer, and this one draws"
        )


def test_the_marked_block_is_complete_javascript(tmp_path):
    """It must PARSE on its own, and it must RUN.

    This is the check `_fn` structurally cannot make. Every other test in this
    file pulls out one function at a time, so a stray brace or a half-deleted
    statement between two of them is invisible: each extracted function is still
    individually valid. Extracting the whole block and handing it to node proves
    the layer is syntactically whole, and executing it proves the real logic
    answers for itself rather than merely compiling.

    Skipped only if node is genuinely absent - and node IS installed here, so
    this is a real gate, not a rubber stamp.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH")

    block = _marked_block()
    script = tmp_path / "voices-v1-block.mjs"
    # The stubs are the same shape the main harness uses: enough for the pure
    # decision functions to run, and nothing that could stand in for them.
    script.write_text(
        "const $ = (id) => (globalThis.__D[id] || null);\n"
        "const PACKS = { packs: [] };\n"
        "const VOICES_CFG = null;\n"
        "const MODELS = { offline: false, assets: [] };\n"
        "const state = {};\n"
        "const localStorage = { getItem: () => null, setItem: () => {} };\n"
        "globalThis.__D = { vScope: { value: 'notInstalled' },"
        " vSort: { value: 'name' }, voice: { value: '' } };\n"
        + block
        + "\nconsole.log(JSON.stringify([voiceScope(), voiceSort(),"
          " voiceScopeShowsInstalled(), voiceScopeShowsCatalogue(),"
          " VOICE_SCOPES, VOICE_SORTS]));\n",
        encoding="utf-8",
    )
    proc = subprocess.run([node, str(script)], capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode == 0, (
        "the marked block is not runnable JavaScript:\n" + proc.stderr
    )
    # And it must produce the REAL answers, not merely exit 0.
    assert proc.stdout.strip() == (
        '["notInstalled","name",false,true,'
        '["installed","notInstalled","all"],["recent","name","lang"]]'
    ), f"the block ran but answered wrongly: {proc.stdout!r}"



    """VOICE_SCOPES is the single source of the three strings.

    The restore used to hard-code two literals, so a third state it did not know
    about was thrown away on the next load and the switch sprang back. Pointing
    both the validation and the helpers at one array makes adding a fourth state
    a one-line change.
    """
    assert 'const VOICE_SCOPES = ["installed", "notInstalled", "all"];' in HTML
    assert 'const v = (el && el.value) || "installed";' in HTML
    assert 'return VOICE_SCOPES.indexOf(v) >= 0 ? v : "installed";' in HTML




# --------------------------------------------------------------------------
# the two-list question is asked in exactly one place
# --------------------------------------------------------------------------
def test_the_two_lists_are_derived_from_the_scope_in_one_place():
    assert 'function voiceScopeShowsInstalled() { return voiceScope() !== "notInstalled"; }' in HTML
    assert 'function voiceScopeShowsCatalogue() { return voiceScope() !== "installed"; }' in HTML


def test_the_grid_gates_each_half_on_its_own_helper():
    body = _fn("function renderVoiceGrid() {")
    assert "const showInstalled = voiceScopeShowsInstalled();" in body
    assert "const showCatalogue = voiceScopeShowsCatalogue();" in body
    assert "if (showCatalogue) {" in body
    assert "showAll" not in body, (
        "a second scope check crept back in - each half must be asked once"
    )


def test_not_installed_does_not_draw_the_installed_groups():
    """It must not render a screen of engine headers that all say
    "nothing you lack". The groups are filtered out, not drawn empty."""
    body = _fn("function renderVoiceGrid() {")
    assert ".filter(() => showInstalled)" in body
    assert "if (showInstalled) total += allVoices.length;" in body
    assert "if (showInstalled) shown += voices.length;" in body, (
        "the shown count would be 242 while the grid draws 171 - the count must follow the half"
    )


def test_the_catalogue_still_excludes_installed_voices():
    """176 packs - 5 installed = 171. The exclusion lives in
    catalogueVoicePacks, so a voice you already have is never drawn twice -
    which is exactly what would make "Not installed" lie."""
    body = _fn("function catalogueVoicePacks() {")
    assert 'p.kind === "voice"' in body
    assert 'p.state !== "installed"' in body


# --------------------------------------------------------------------------
# the packs card: three ways, and NOT a negation
# --------------------------------------------------------------------------
def test_the_pack_card_has_three_branches():
    body = _between('  const scope = voiceScope();\n  const shown = scope === "all"',
                    "\n  const hidden = rows.length - shown.length;")
    assert 'scope === "all" ? rows' in body
    assert 'scope === "notInstalled" ? rows.filter(p => p.state !== "installed")' in body
    assert 'rows.filter(p => p.state !== "missing")' in body


def test_the_middle_branch_is_not_a_complement_of_the_first():
    """A `partial` pack is both "something you have" and "not installed".

    Making the middle branch the strict complement would hide an in-flight
    download from the view the user opened it from. This fails if anyone
    "simplifies" the three-way back into a negation.
    """
    body = _fn("function renderPacks(data) {")
    assert 'rows.filter(p => p.state !== "installed")' in body
    assert 'rows.filter(p => p.state !== "missing")' in body
    assert 'scope === "notInstalled" ? rows.filter(p => p.state === "missing")' not in body, (
        "the middle branch was made a strict complement - partial packs would vanish from it"
    )


# --------------------------------------------------------------------------
# the live half: the real functions, executed
# --------------------------------------------------------------------------
def _extracted_sources() -> dict:
    """The real logic, verbatim, keyed the way the harness expects."""
    logic = "\n".join([
        _const('const VOICE_SCOPES = ["installed", "notInstalled", "all"];'),
        _const("const VOICE_GROUP_FOLDED = {};"),
        _const('const CATALOGUE_GROUP_ID = "catalogue";'),
        _const("const VOICE_CHIP_WIDTH = 12;"),
        # todo 4: the sort. VOICE_SORTS is the whitelist BOTH the default and the
        # localStorage restore validate against, so it travels with them.
        _const('const VOICE_SORT_KEY = "tts.voiceSort";'),
        _const('const VOICE_SORTS = ["recent", "name", "lang"];'),
        _fn("function voiceSort() {"),
        _fn("function voiceQuickName() {"),
        _fn("function voiceInUseNames() {"),
        _fn("function voicePackLastUsed(eng, v) {"),
        _fn("function voiceUsedMs(eng, v) {"),
        _fn("function voiceRecentRank(eng, v) {"),
        _fn1("function voiceLabelKey(v) {"),
        _fn1("function voiceFirstLang(v) {"),
        _fn("function voiceTieBreak(a, b) {"),
        _fn("function voiceCompareByName(a, b) {"),
        _fn("function voiceCompareByLang(a, b) {"),
        _fn("function voiceCompareByRecent(eng, a, b) {"),
        _fn("function sortVoiceRows(eng, voices) {"),
        _fn("function voiceScope() {"),
        _fn("function voiceScopeShowsInstalled() {"),
        _fn("function voiceScopeShowsCatalogue() {"),
        _fn("function voiceGroupFolded(groupId) {"),
        _fn("function toggleVoiceGroup(groupId) {"),
        _fn("function voiceGroupCountHtml(n) {"),
        _fn("function engineGroupHtml(groupId, headHtml, bodyHtml) {"),
        _fn("function engineIsOnePack(engineId) {"),
        _fn("function catalogueVoicePacks() {"),
        _fn("function packMatchesFilters(pack, q, lang, engineId) {"),
        # todo 3: the REAL language filter, not a stub. The chip counts are the
        # product of this function, so a stubbed one would let a chip advertise
        # rows the grid would never draw - the exact lie the acceptance forbids.
        _fn("function voiceMatchesFilters(eng, v, q, lang, engineId) {"),
        # todo 3: the chip module, verbatim.
        _fn("function voiceLangPool() {"),
        _fn("function voiceRowLanguages(row) {"),
        _fn("function voiceLangTally() {"),
        _fn("function voiceLangChipsHtml() {"),
        _fn("function setVoiceLang(lang) {"),
        _fn("function renderVoiceLangChips() {"),
        # todo 5: the card itself. `voiceCardHtml` was a STUB until now - the
        # harness counted what renderVoiceGrid drew and never looked inside a
        # card, which is exactly where this todo's acceptance lives (the
        # disclosure's four rows, the badges). The real body is extracted with
        # its real dependencies - licRow, isMixVoice, fmtKHz and the in-use
        # helpers - so a stub can no longer answer for it.
        _fn("function voiceCardHtml(v) {"),
        _fn("function licRow(label, lic) {"),
        _fn("function isMixVoice(v) {"),
        _fn("function fmtKHz(hz) {"),
        _fn("function voiceInUseLangs(name) {"),
        _fn("function voiceInUseBadge(v) {"),
    ])
    return {
        "logic": logic,
        "grid": _fn("function renderVoiceGrid() {"),
        "packs": _between('  const scope = voiceScope();\n  const shown = scope === "all"',
                          "\n  const hidden = rows.length - shown.length;"),
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")
def test_the_three_states_behave(tmp_path):
    """Run the extracted `renderVoiceGrid` under node and count what it drew.

    71 / 171 / 242 rows, the catalogue excluding the 5 installed Piper voices,
    the three-way packs filter, and the localStorage round-trip for all three
    values including the third one. The harness is
    `tests/js/check-voices-v1.mjs`; it asserts, it does not compute.
    """
    assert HARNESS.exists(), f"missing harness: {HARNESS}"
    src = tmp_path / "voices-v1-src.json"
    src.write_text(json.dumps(_extracted_sources()), encoding="utf-8")
    proc = subprocess.run(
        ["node", str(HARNESS), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
    assert proc.returncode == 0, (
        "the extracted voices-tab scope logic failed its own behavioural checks:\n"
        + proc.stdout + proc.stderr
    )
    # the plan's acceptance numbers, named by the harness's own assertion labels
    # (the raw counts live in the DOM stub, which the harness checks itself)
    for label in ("71 voice cards, 0 catalogue rows",
                  "the count is 171, not 242",
                  "the count is 71 + 171 = 242",
                  "catalogueVoicePacks() returns 171 (176 - 5 installed)",
                  '"notInstalled" survives a reload',
                  # todo 2 - the collapse behaviour, asserted on the real DOM.
                  # These labels deliberately avoid the "·" separator: node writes
                  # UTF-8 and the captured stdout is decoded as cp1252 on this
                  # host, so a middot in an expected label never matches.
                  "collapsing Kokoro removes its 54 cards - 71 - 54 = 17 remain",
                  'a FOLDED header still reads "Kokoro',
                  "a folded group STAYS folded across a re-render from another filter",
                  "folding the catalogue removes all 171 rows",
                  # todo 3 - the language chips. The numbers the plan's acceptance
                  # names (sk 13, en 44) are asserted against the MEASURED
                  # per-voice language distribution, so they are the same numbers
                  # the live tab shows rather than numbers invented for a fixture.
                  "the installed pool tallies en 44 and sk 13",
                  "the sk chip reads 13, the en chip reads 44",
                  "the chips are the widest 12 plus the in-use languages, so 13 is the cap",
                  "a language outside the widest 12 is NOT offered",
                  "sk leaves 13 of 242 rows - 13 installed + 0 not installed",
                  "clicking the selected chip again clears the filter",
                  "a chip with nothing behind it is disabled, not removed",
                  "the SET of offered languages is unchanged by the search",
                  "the SELECTED chip is never disabled, even at 0",
                  "NO sk chip at all - nothing Slovak is missing, so nothing to offer",
                  "clicking en in \"Not installed\" leaves 34 of 171",
                  "under Piper the en chip reads 4 and sk reads 1",
                  # todo 5 - the licence disclosure and the in-use badges, read out
                  # of the REAL card body. As above, the labels avoid the middot
                  # for the same cp1252 reason.
                  "the card carries a one-line licences (4) summary",
                  "all four rows are behind that summary",
                  "the four rows are in the order App, Runtime, Weights, Voice",
                  "the codes are the measured ones - see LICENSE, MIT, Apache-2.0 twice",
                  "the licence links survive, with rel=noopener on each",
                  "the tooltips survive verbatim",
                  "a Piper card shows its four rows too, public domain unlinked",
                  "and the two custom-licence Piper rows warn",
                  "the buttons and their data-act values are untouched by the disclosure",
                  'a voice with no licences still says (4), all four "unknown"',
                  'the Quick voice is badged "in use now", and NOT also "in use - en"',
                  'the other in-use voice is badged "in use - sk", naming its language',
                  "a voice absent from the map gets NO badge at all",
                  "a nameless row gets no badge rather than matching a blank",
                  "the badged set and the sort tier-1 set are the same set",
                  'a Quick voice outside the map still gets "in use now"',
                  "the badge is rendered on the card that earns it",
                  "a mix card still shows its mix badge and its check-licence warning",
                  "the mix badge tooltip still names the recipe",
                  'it is a <details class="vcard-lics">, closed by default',
                  "no data-act was invented for it - the native element needs no wiring"):
        assert label in proc.stdout, f"harness did not report: {label!r}"
    assert "FAIL" not in proc.stdout, "the harness reported a failing assertion"



# --------------------------------------------------------------------------
# todo 2: the groups collapse, and the header carries a count
# --------------------------------------------------------------------------
def test_the_group_header_is_a_button_with_aria():
    """A disclosure that is not a <button> is not keyboard-operable, and one
    without aria-expanded tells a screen reader nothing about the 54 cards it
    is standing in for."""
    body = _fn("function engineGroupHtml(groupId, headHtml, bodyHtml) {")
    assert '<button class="vgroup" type="button"' in body
    assert "aria-expanded=" in body
    assert "aria-controls=" in body
    assert 'data-act="vgroup-toggle"' in body
    # the body is NOT emitted while folded - the plan's acceptance is that the
    # cards are ABSENT from the DOM, not hidden with CSS
    assert '${folded ? "" :' in body, (
        "a folded group still emits its body - display:none is not 'absent from the DOM'"
    )


def test_the_fold_state_survives_a_rerender():
    """The grid is rebuilt from scratch on every filter change, so the state
    cannot live on the DOM node it is drawn into."""
    assert "const VOICE_GROUP_FOLDED = {};" in HTML
    assert "function voiceGroupFolded(groupId) { return !!VOICE_GROUP_FOLDED[groupId]; }" in HTML
    toggle = _fn("function toggleVoiceGroup(groupId) {")
    assert "renderVoiceGrid();" in toggle, (
        "toggling without re-rendering would leave the body un-drawn forever"
    )
    # and it IS persisted (2026-10-23, asked for: a fold survives Ctrl+F5),
    # in localStorage like the sort - a per-browser view preference
    assert 'const VOICE_GROUP_FOLDED_KEY = "tts.voiceGroupsFolded";' in HTML
    assert "localStorage.setItem(VOICE_GROUP_FOLDED_KEY" in toggle


def test_the_header_count_is_the_filtered_count_not_the_engine_size():
    """A header reading '54 voices' over a search that matched 3 is the same
    lie as a shown-of-total line that does not follow the filters."""
    grid = _fn("function renderVoiceGrid() {")
    assert "voiceGroupCountHtml(voices.length)" in grid, (
        "the engine header must count the FILTERED rows"
    )
    assert "voiceGroupCountHtml(matched.length)" in grid, (
        "the catalogue header must count the MATCHED rows"
    )
    assert "voiceGroupCountHtml(allVoices.length)" not in grid
    assert "voiceGroupCountHtml(all.length)" not in grid


def test_the_status_line_survives_next_to_the_count():
    """The count is an ADDITION to the header, not a replacement for the
    version/ready/capabilities line that was already there."""
    grid = _fn("function renderVoiceGrid() {")
    assert "statusBits" in grid
    assert "engineCapsSummary(eng.capabilities)" in grid
    assert "in the catalogue, none of them on disk" in grid, (
        "the catalogue header lost the reason the group exists"
    )


def test_the_shared_engine_head_class_was_not_turned_into_a_button():
    """`.engine-head` is shared with the Model-packs card
    (static/index.html:8084), which puts a Download <button> inside it. Making
    the shared class a button would nest a button in a button, and D4 keeps the
    admin cards as they are - so the collapsible variant has its own class."""
    models = _fn("function renderModels(data) {")
    assert '<div class="engine-head">' in models, (
        "the Model-packs card header changed - it must stay a plain div"
    )
    assert "engine-head" not in _fn("function engineGroupHtml(groupId, headHtml, bodyHtml) {")
    assert ".vgroup" in HTML and ".engine-head {" in HTML


def test_the_toggle_is_wired_by_a_selector_that_exists():
    wiring = _between("""  $("voiceGrid").querySelectorAll('[data-act="vgroup-toggle"]')""",
                      "\n  });")
    assert "toggleVoiceGroup(btn.dataset.group)" in wiring
    assert 'data-group="${esc(groupId)}"' in _fn(
        "function engineGroupHtml(groupId, headHtml, bodyHtml) {"
    ), "the button must carry the group id the wiring reads"


def test_the_details_rows_gained_the_middle_state_too():
    body = _fn("function renderModels(data) {")
    assert 'scope === "all" ? all' in body
    assert 'scope === "notInstalled"' in body
    assert 'a.state === "missing" || a.state === "failed"' in body
    assert "not shown" in body, "the honest 'N not shown' disclosure was lost"


# --------------------------------------------------------------------------
# D6: a <select> with three options, not the mock-up's button group
# --------------------------------------------------------------------------
def test_the_control_is_still_a_select():
    """D6. The mock-up's `.scope3` button group would break
    `packsPageDeps().browse()`, which assigns `$("vScope").value = "all"`
    (static/index.html:7880, pinned by test_catalogue_ui_wiring.py:159) - a
    button group has no `.value`. This is the tripwire that says "do not
    re-litigate this into buttons"."""
    assert '<select id="vScope">' in HTML
    assert '$("vScope").value = "all";' in HTML
    # no button group was introduced: the word may appear in a comment explaining
    # why we did NOT build one, but never as a class on live markup
    assert not re.search(r'class="[^"]*\bscope3\b', HTML), (
        "the mock-up's .scope3 button group crept in - see D6"
    )

def test_the_restore_accepts_the_third_state():
    restore = _between("try {\n  const saved = localStorage.getItem(VOICE_SCOPE_KEY);",
                       "\n} catch (e) {}")
    assert "VOICE_SCOPES.indexOf(saved) >= 0" in restore
    assert 'saved === "all" || saved === "installed"' not in restore, (
        "the two-literal whitelist is back - a third state would not survive a reload"
    )


def test_the_switch_still_drives_all_three_lists():
    """D2: it is not only the voice grid. Unchanged by V1, and load-bearing.

    Note the grid itself is redrawn by `renderPacks`/`renderModels`' own callers
    in the real app, so only the two server-driven lists are asserted here; the
    grid's own reaction is covered by the node harness.
    """
    handler = _between('$("vScope").addEventListener("change"', "\n});")
    assert "renderPacks(PACKS)" in handler
    assert "renderModels(MODELS)" in handler


# --------------------------------------------------------------------------
# todo 3: the language filter is a row of chips with counts
# --------------------------------------------------------------------------
def test_the_language_select_became_a_hidden_input_plus_chips():
    """D5. The 52-entry dropdown is gone; the VALUE is not.

    `renderVoiceGrid` still reads `$("vLang").value` and `voiceMatchesFilters`
    still takes that value as its `lang` argument, so the filter itself is
    untouched - only the way the user picks a language changed.
    """
    assert '<select id="vLang">' not in HTML, (
        "the language <select> is back - todo 3 replaced it with chips"
    )
    assert '<input type="hidden" id="vLang" value="">' in HTML
    assert '<div class="chips" id="vLangChips"' in HTML
    grid = _fn("function renderVoiceGrid() {")
    assert 'const lang = $("vLang").value;' in grid, (
        "the grid must still read the language from a control named vLang"
    )
    assert 'if (lang && !(v.languages || []).includes(lang)) return false;' in _fn(
        "function voiceMatchesFilters(eng, v, q, lang, engineId) {"
    ), "voiceMatchesFilters must stay untouched by the chip rewrite"


def test_the_filter_row_wiring_is_untouched():
    """tests/test_catalogue_ui_wiring.py:88 pins this line verbatim.

    The chips do their own wiring, so nothing needs this pair for `vLang` - but
    the element is still named in the list, and the other three filters are
    still text/select controls that depend on it.
    """
    assert '["vSearch", "vLang", "vEngine", "vScope"].forEach' in HTML
    wiring = HTML.split('["vSearch", "vLang", "vEngine", "vScope"].forEach', 1)[1]
    assert '$(id).addEventListener("input", renderVoiceGrid);' in wiring[:200]
    assert '$(id).addEventListener("change", renderVoiceGrid);' in wiring[:200]


def test_a_chip_is_a_button_that_says_which_language_it_is_on():
    """A chip row of divs is not keyboard-operable and tells a screen reader
    nothing about which language is currently filtering the grid."""
    chips = _fn("function voiceLangChipsHtml() {")
    assert '<button class="chip" type="button" data-act="vlang-chip"' in chips
    assert "aria-pressed=" in chips, "a toggle chip must report its own state"
    assert 'data-lang="${esc(l)}"' in chips, "the chip must carry the language it sets"
    # aria-pressed, not a class alone: .chip.on is the mock-up's mechanism, and a
    # class is invisible to a screen reader.
    assert 'class="chip on"' not in chips, (
        "state must be carried by aria-pressed, not only by a stylesheet class"
    )


def test_a_zero_count_chip_is_disabled_and_never_removed():
    """The plan allows "absent or disabled"; disabled is the better half.

    A chip that vanishes when you narrow the search cannot be clicked to widen it
    again, and its absence reads as "no such language exists" rather than "none
    of them right now".
    """
    chips = _fn("function voiceLangChipsHtml() {")
    assert "const dead = !n && !on;" in chips, (
        "a selected chip must never be disabled - it has to stay clickable to clear"
    )
    assert '${dead ? " disabled" : ""}' in chips
    assert "offer.filter" not in chips and "offer.map" in chips, (
        "the offered set must not be filtered down by the counts"
    )


def test_the_offered_set_is_the_widest_twelve_plus_in_use_plus_the_selection():
    """Three guarantees, in the order they matter: the cap keeps the row short,
    an in-use language is always reachable, and the language you just picked can
    never disappear from under the pointer."""
    chips = _fn("function voiceLangChipsHtml() {")
    assert "const VOICE_CHIP_WIDTH = 12;" in HTML
    assert "ranked.slice(0, VOICE_CHIP_WIDTH).forEach(add);" in chips
    assert "Object.keys(VOICES || {})" in chips, (
        "the in-use languages come from clipboard.json's `voices` map (D3)"
    )
    assert "add(sel);" in chips, (
        "the selected language must be offered even if it is not in the widest 12"
    )
    assert "const size = {};" in _fn("function voiceLangTally() {") and \
        "const shown = {};" in _fn("function voiceLangTally() {"), (
        "the SET and the COUNT are two different quantities - the set must not "
        "be ranked by the filtered count or chips would move while you type"
    )


def test_the_chip_count_is_measured_over_the_rows_the_filter_can_reach():
    """A chip that counted a field the filter never reads would advertise rows
    the grid cannot draw. A Piper pack carries both `languages` and a scalar
    `lang`; only `languages` is what `packMatchesFilters` matches on."""
    assert "return (row.p ? row.p.languages : row.v.languages) || [];" in _fn(
        "function voiceRowLanguages(row) {"
    ), "the chip must count `languages`, the field the filter actually uses"
    # `.lang` alone is what must NOT be read - note `.languages` contains `.lang`
    # as a substring, so the guard has to be about the bare scalar property, not
    # a naive `not in` on the whole body.
    row_langs = _fn("function voiceRowLanguages(row) {")
    assert "row.p.lang " not in row_langs and "row.v.lang " not in row_langs
    assert re.search(r"row\.[pv]\.lang(?![su])", row_langs) is None, (
        "the scalar `lang` crept back in - the filter never reads it, so a chip "
        "counting it would advertise rows the grid cannot draw"
    )
    tally = _fn("function voiceLangTally() {")
    assert 'packMatchesFilters(row.p, q, "", engineFilter)' in tally
    assert 'voiceMatchesFilters(row.eng, row.v, q, "", engineFilter)' in tally, (
        "the chip supplies the language, so the tally must not pass the "
        "currently-selected one - it would count the rows already filtered out"
    )


def test_the_chips_are_wired_and_the_grid_draws_them():
    """A chip row nobody re-renders goes stale the moment any filter changes,
    and an unwired chip is a button that does nothing."""
    assert "renderVoiceLangChips();" in _fn("function renderVoiceGrid() {"), (
        "the chips must be drawn in the same pass as the grid, or a count can "
        "disagree with the rows below it"
    )
    render = _fn("function renderVoiceLangChips() {")
    assert "host.innerHTML = voiceLangChipsHtml();" in render
    assert "btn.onclick = () => setVoiceLang(btn.dataset.lang);" in render
    set_ = _fn("function setVoiceLang(lang) {")
    assert "renderVoiceGrid();" in set_
    assert 'input.value = (input.value === lang) ? "" : lang;' in set_, (
        "clicking the selected chip again must CLEAR it, not be a one-way door"
    )


def test_the_pool_is_built_from_the_same_two_halves_the_grid_draws():
    """A chip set tallied from rows the grid does not draw is a chip set that
    can promise rows that are not there."""
    pool = _fn("function voiceLangPool() {")
    assert "if (voiceScopeShowsInstalled())" in pool
    assert "if (voiceScopeShowsCatalogue())" in pool
    assert "for (const p of catalogueVoicePacks())" in pool, (
        "the catalogue half must go through catalogueVoicePacks(), so the chips "
        "inherit its exclusion of installed packs"
    )


def test_a_stale_language_selection_is_cleared_when_it_stops_being_reachable():
    """The one job the <select> did for us: it could not hold a value it no
    longer offered. A hidden input can, and would filter the grid to nothing
    after an uninstall."""
    pop = _fn("function populateVoiceFilters(cfg) {")
    assert "VOICE_LANGS = langs;" in pop
    assert 'if (langInput && langInput.value && !langs.has(langInput.value)) langInput.value = "";' in pop
    # and the reachable set still spans the catalogue, not just what is on disk:
    # test_catalogue_ui_wiring.py:138 pins exactly this.
    assert "PACKS.packs" in pop and "p.languages" in pop


def test_the_chip_css_is_scoped_to_the_voices_tab():
    """The app already has a .chips/.chip pair (the Settings profile rows at
    static/index.html:153-157). Reusing it is the point; restyling it globally
    would change the Settings tab as a side effect of a Voices-tab todo."""
    for rule in ('#vLangChips .chip .n {', "#vLangChips .chip:disabled {",
                 '#vLangChips .chip[aria-pressed="true"] {',
                 "#vLangChips { margin-top: 10px; }"):
        assert rule in HTML, f"missing chip rule: {rule}"


# --------------------------------------------------------------------------
# todo 4: the sort. The behaviour is proved by the node half above; these are
# the structural claims a string test can make and a rendered card cannot.
# --------------------------------------------------------------------------
def test_the_sort_offers_exactly_three_modes():
    row = HTML.split('<select id="vSort">', 1)[1].split("</select>", 1)[0]
    assert re.findall(r'value="(\w+)"', row) == ["recent", "name", "lang"]
    assert "Recently used" in row and "Language" in row
    # The dash in "A-Z" is an en-dash, so match it rather than pinning the code
    # point: this assertion is about the three MODES, not about typography.
    assert re.search(r"Name \(A.{1,3}Z\)", row), row


def test_recently_used_is_the_default_sort():
    """Same argument as "Installed only" being the default scope: a voice list
    that buries the voice you speak under 70 rows you have never touched is not
    a voice list."""
    assert '|| "recent"' in _fn("function voiceSort() {")
    assert 'VOICE_SORTS.indexOf(v) >= 0 ? v : "recent"' in _fn("function voiceSort() {")


def test_the_three_modes_are_named_in_one_place():
    """VOICE_SORTS is the single source of the three strings, and BOTH the
    default and the localStorage restore validate against it. A mode the restore
    does not know about is silently thrown away on the next load - which is
    exactly the bug the three-state scope had to be fixed for in todo 1."""
    assert 'const VOICE_SORTS = ["recent", "name", "lang"];' in HTML
    assert "VOICE_SORTS.indexOf(v) >= 0" in _fn("function voiceSort() {")
    restore = _between('try {\n  const savedSort = localStorage.getItem(VOICE_SORT_KEY);',
                       "\n} catch (e) {}")
    assert "VOICE_SORTS.indexOf(savedSort) >= 0" in restore, (
        "the restore must validate against VOICE_SORTS, or a sort saved by a "
        "future version is discarded and the control springs back"
    )


def test_the_sort_is_wired_without_disturbing_the_pinned_filter_row():
    """`["vSearch","vLang","vEngine","vScope"].forEach` is pinned verbatim by
    tests/test_catalogue_ui_wiring.py:88, so the sort must NOT be added to it -
    it needs its own listener anyway, because it also persists what it chose."""
    assert '["vSearch", "vLang", "vEngine", "vScope"].forEach' in HTML, (
        "the pinned filter-row wiring line must stay byte-identical"
    )
    wiring = HTML.split('["vSearch", "vLang", "vEngine", "vScope"].forEach', 1)[1]
    wiring = wiring.split("});", 1)[0]
    assert "vSort" not in wiring, (
        "vSort was added to the pinned wiring list - that breaks item 18's pin"
    )
    listener = _between('$("vSort").addEventListener("change"', "\n});")
    assert "localStorage.setItem(VOICE_SORT_KEY" in listener
    assert "renderVoiceGrid();" in listener, (
        "choosing a sort must redraw the grid, or the control does nothing"
    )


def test_the_sort_applies_after_the_filter_and_on_a_copy():
    """Two failures this one line can have, both silent:
    sorting BEFORE the filter would count filtered-out rows into the header;
    sorting the array IN PLACE would mutate /api/config's own voices array,
    which voiceLangPool() walks for the chips - breaking D8's "the offered set
    does not move while you type" - and would leave a second sort unable to
    reorder anything at all."""
    render = _fn("function renderVoiceGrid() {")
    assert "sortVoiceRows(eng," in render
    assert "allVoices.filter(v => voiceMatchesFilters(" in render, (
        "the sort must wrap the FILTERED rows, not the raw config array"
    )
    sorter = _fn("function sortVoiceRows(eng, voices) {")
    assert "const out = (voices || []).slice();" in sorter, (
        "sortVoiceRows must sort a copy - an in-place sort mutates the live "
        "/api/config array the language chips are built from"
    )
    assert ".sort(" in sorter and "return out;" in sorter
    for mode in ("voiceCompareByName", "voiceCompareByLang", "voiceCompareByRecent"):
        assert mode in sorter, f"{mode} is never dispatched"

def test_every_comparator_ends_in_a_deterministic_tie_break():
    """"A-Z" that silently depends on the order /api/config serialised the
    voices in is not a promise. Each comparator must fall through to the id (and
    then the name) so equal rows keep the same relative order every time."""
    for name in ("voiceCompareByName", "voiceCompareByLang", "voiceCompareByRecent"):
        body = _fn(f"function {name}(")
        assert "voiceTieBreak(a, b)" in body or "voiceCompareByName(a, b)" in body, (
            f"{name} has no tie-break: two equal rows could swap places between "
            "renders"
        )
    tie = _fn("function voiceTieBreak(a, b) {")
    # The mutation check deleted the id branch and NOTHING went red, because
    # `a.id` still appears in the now-unused `const ia = ...` above it. So the
    # string has to be the COMPARISON, not just the field name.
    assert "if (ia !== ib) return ia < ib ? -1 : 1;" in tie, (
        "voiceTieBreak must ORDER by id - an unused `const ia` proves nothing"
    )
    assert "if (na !== nb) return na < nb ? -1 : 1;" in tie, (
        "voiceTieBreak must fall through to the name when the ids tie"
    )
    assert "voiceCompareByName(a, b)" in _fn("function voiceCompareByRecent(eng, a, b) {"), (
        "the recent sort must end in a NAME tie-break, not in the timestamp - "
        "the 53 Kokoro rows sharing one engine timestamp all tie on it"
    )


def test_az_and_language_are_case_insensitive_on_the_label():
    assert ".toLowerCase()" in _fn1("function voiceLabelKey(v) {")
    assert "v.label || v.id" in _fn1("function voiceLabelKey(v) {"), (
        "A-Z must sort the LABEL - the card's own title - not the id, or "
        "'af_sarah' files under a"
    )
    # The node half proves that .toLowerCase() is load-bearing: the saved mix is
    # labelled "aa" in lower case, and a case-SENSITIVE sort would file it
    # behind all ten capitalised Supertonic labels instead of ahead of them.
    assert ".toLowerCase()" in _fn1("function voiceFirstLang(v) {")
    assert "languages || [])[0]" in _fn1("function voiceFirstLang(v) {"), (
        "Language must sort the voice's FIRST language - the one Play sample "
        "speaks - not all 31 of a Supertonic voice's languages"
    )


def test_a_never_used_pack_sorts_last_not_first():
    """`last_used` is "" for a pack nobody has spoken with, and `new Date("")` is
    NaN. A NaN timestamp compared as a number makes the comparator return NaN,
    which every engine treats as 0 - a stable no-op that leaves the never-used
    rows wherever the input happened to put them."""
    used = _fn("function voiceUsedMs(eng, v) {")
    assert "if (!iso) return -1;" in used
    assert "isNaN(t) ? -1 : t" in used
    assert "return tb - ta;" in _fn("function voiceCompareByRecent(eng, a, b) {"), (
        "newest FIRST - `ta - tb` would put the never-used (-1) rows on top"
    )


def test_the_recent_order_is_the_three_tiers_d3_describes():
    """Quick voice, then the in-use voices, then each pack's last_used. The tiers
    come from three different places and the acceptance names all three, so each
    one is pinned where it is actually decided."""
    assert '$("voice")' in _fn("function voiceQuickName() {"), (
        "tier 0 is the Quick-tab voice box"
    )
    in_use = _fn("function voiceInUseNames() {")
    assert "VOICES || {}" in in_use, "tier 1 is clipboard.json's `voices` map"
    assert "out.indexOf(n) < 0" in in_use, (
        "two languages pointing at one voice must rank it once, not twice"
    )
    rank = _fn("function voiceRecentRank(eng, v) {")
    assert "voiceQuickName()" in rank and "voiceInUseNames()" in rank
    # Tier 2's source: a Piper pack id EQUALS its voice name, and a built-in
    # engine is one pack owning all of its voices - so the engine id is the
    # fallback. Both branches are needed; neither alone is enough.
    pack = _fn("function voicePackLastUsed(eng, v) {")
    assert "p.id === v.name" in pack
    assert "p.id === eng.id" in pack
    assert "return byVoice || byEngine;" in pack
    assert "(PACKS && PACKS.packs) || []" in pack, (
        "the sort must survive PACKS not being loaded yet"
    )


def test_the_catalogue_group_is_deliberately_not_sorted():
    """The plan's acceptance: "the catalogue's own alphabetical group order is
    unaffected by the sort". Every catalogue row is a pack that is not on disk,
    so none of them has a last_used worth ranking."""
    render = _fn("function renderVoiceGrid() {")
    catalogue = render.split("let catalogueHtml", 1)[1]
    assert "sortVoiceRows(" not in catalogue, (
        "the catalogue half must keep packs.build()'s own order"
    )
    assert "const matched = all.filter(p => packMatchesFilters(" in catalogue


def test_the_sort_added_no_data_act_and_removed_none():
    """Scope OUT: no existing data-act value may change - the wiring finds them
    by name. The sort is a <select> driven by .value, so it needs no data-act at
    all; this fails if someone swaps it for a button group, which D6 settled."""
    render = _fn("function renderVoiceGrid() {")
    for act in ("play", "use", "mix-edit", "mix-delete", "cat-install", "dl-engine",
                "vgroup-toggle"):
        assert f'"{act}"' in render, f"lost data-act {act}"
    assert 'data-act="vsort"' not in HTML and "data-act=\"vsort-chip\"" not in HTML, (
        "the sort is a <select> read through .value; a data-act for it would mean "
        "it had become buttons, and D6 settled that question for this row"
    )


# --------------------------------------------------------------------------
# todo 5: the licence disclosure, and the badges on the voices in use
# --------------------------------------------------------------------------
def test_the_four_licence_rows_moved_behind_one_disclosure():
    """They are behind a `<details>`, not hidden with CSS, and the four licRow
    calls are still the four they were - same labels, same arguments, same
    order. A card that rebuilt the rows by hand could drift from licRow, and
    then a code, a url or a tooltip would change with nobody editing it."""
    body = _fn("function voiceCardHtml(v) {")
    for label, key in (("App", "app"), ("Runtime", "runtime"),
                       ("Weights", "weights"), ("Voice", "voice")):
        assert f'licRow("{label}", v.licences && v.licences.{key})' in body, (
            f"the {label} licence row is no longer the licRow call it was"
        )
    assert '<details class="vcard-lics">' in body
    assert "<summary>licences (" in body
    # The four rows live in an array so the summary can COUNT them. A literal 4
    # would keep saying 4 after a fifth licence was added.
    assert "const licRows = [" in body
    assert "licRows.length" in body, (
        "the summary's count is a literal - a fifth licence would leave it lying"
    )
    assert "${lics}" in body, "the disclosure is built but never placed on the card"


def test_the_disclosure_wraps_the_licences_and_nothing_else():
    """The plan's own wording: 'the licence disclosure wraps all four rows and
    nothing else moves into it'. The buttons have to stay reachable - a
    disclosure that swallowed them would make the card unplayable."""
    body = _fn("function voiceCardHtml(v) {")
    lics = body.split("const lics = `", 1)[1].split("</details>`", 1)[0]
    assert "licRows.join(" in lics
    for moved in ('data-act="play"', 'data-act="use"', 'class="acts"',
                  'class="qname"', "badge-mix", "badge-warn"):
        assert moved not in lics, f"{moved} was pulled into the disclosure"
    # ...and the rows really are inside it, with the badges outside.
    assert body.index("${lics}") < body.index("${voiceInUseBadge(v)}")
    assert body.index("${voiceInUseBadge(v)}") < body.index('<div class="acts">')


def test_the_badge_reads_the_same_in_use_map_the_sort_reads():
    """CRITICAL, carried from todo 4: the badge and the sort's tier 1 must not be
    able to disagree about what "in use" means. Both read the module-level
    VOICES, so the badged set IS the promoted set - this fails if either grows
    its own private copy of the map."""
    langs = _fn("function voiceInUseLangs(name) {")
    assert "VOICES" in langs, (
        "the badge reads something other than the in-use map the sort reads"
    )
    rank = _fn("function voiceRecentRank(eng, v) {")
    names = _fn("function voiceInUseNames() {")
    assert "VOICES" in names and "voiceInUseNames()" in rank
    assert "${voiceInUseBadge(v)}" in _fn("function voiceCardHtml(v) {")


def test_the_quick_voice_is_badged_before_the_map_is_consulted():
    """D12. The Quick voice is the stronger claim, and in the measured data it is
    ALSO `voices.en` - so checking the map first would print two badges saying
    the same thing on the card you look at most. It must also NOT require map
    membership: a voice the user picked by hand is in use without being in the
    map, and 'not in the map' must never read as 'not in use'."""
    body = _fn("function voiceInUseBadge(v) {")
    assert body.index("voiceQuickName()") < body.index("voiceInUseLangs(name)"), (
        "the map is consulted first - a voice that is both Quick and in the map "
        "would wear two badges for one fact"
    )
    assert 'if (!name) return "";' in body
    assert 'if (!langs.length) return "";' in body, (
        "a voice outside the map would be badged anyway"
    )


def test_the_badge_is_escaped_and_named_in_words():
    """Two different claims - 'in use now' and 'in use - sk' - so they must not
    read as the same one, and the language comes from a config file."""
    body = _fn("function voiceInUseBadge(v) {")
    assert "in use now" in body
    assert "in use · ${esc(text)}" in body, (
        "the language is interpolated unescaped - it comes from clipboard.json"
    )
    assert "is-quick" in body, (
        "the Quick badge is styled identically to the map badge, so two "
        "different claims look like one"
    )


def test_the_disclosure_css_is_scoped_to_the_voice_card():
    """`.lic-row` is shared with the catalogue card, whose single row still wants
    the shared `:first-of-type` border gone. The override is therefore scoped to
    the disclosure and must not become a bare `.lic-row` rule.

    The block runs from `.vcard-lics {` to `.badge-warn {` - the next unrelated
    rule. Slicing to `.voice-grid` instead measured an EMPTY string, because the
    `.voice-grid` rule comes BEFORE this block in the file, so `index()` found
    the end before the start and Python's silent slice returned nothing. An
    assertion over an empty string passes or fails by accident; this one is
    anchored on rules that are provably in that order."""
    first = HTML.index(".vcard-lics {")
    last = HTML.index(".badge-warn {")
    assert first < last, "the disclosure CSS is not in the stylesheet"
    block = HTML[first:last]
    assert ".vcard-lics .lic-row:first-of-type" in block, (
        "the first row's top border is not restored under the summary, so the "
        "summary and the first row fuse together"
    )
    assert ".vcard-lics > summary" in block
    # And the badge class is new rather than a shared one, so `check licence`
    # and `mix` cannot be restyled by it. The new rules sit AFTER the two
    # existing badge rules, so each keeps its own declaration block.
    use = HTML[HTML.index(".badge-use {"):HTML.index(".vcard .acts {")]
    assert ".badge-use.is-quick {" in use
    warn = HTML[HTML.index(".badge-warn {"):HTML.index(".badge-use {")]
    assert ".badge-use" not in warn, (
        "the new badge rule was written into the shared badge block"
    )
    mix = HTML[HTML.index(".badge-mix {"):HTML.index(".badge-warn {")]
    assert ".badge-use" not in mix


