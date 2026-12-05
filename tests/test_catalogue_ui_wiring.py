# -*- coding: utf-8 -*-
"""The Voices tab's `Installed only / All` switch - item 18, session C.

The catalogue turned two Piper packs into 176. Three lists on that tab were
written when "every pack" meant four rows, and all three had to learn the
difference between "what I have" and "what exists":

* the voice grid, which gains a second group of cards you cannot audition;
* the pack card grid, which would otherwise be 176 tiles for two voices;
* the `Details` per-file rows, which would otherwise be 528.

And two things had to stop being offered at all, because the catalogue made
them enormous rather than merely long:

* the Quick dropdown's one-row-per-missing-pack, which became 174 greyed
  lines - the exact fault that rule was written to prevent;
* `Download <engine>` for Piper, which now means 11 GB in one click.

Same two halves as `tests/test_pack_ui_wiring.py`: string checks against the
served HTML, then the marked block run for real by **node**.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def _block(name: str, head: str) -> str:
    return HTML.split(head, 1)[1].split("\n}\n", 1)[0]


# --------------------------------------------------------------------------
# the switch itself
# --------------------------------------------------------------------------

def test_the_switch_is_in_the_filters_row():
    assert 'id="vScope"' in HTML
    assert '<option value="installed">Installed only</option>' in HTML
    assert '<option value="notInstalled">Not installed</option>' in HTML
    assert '<option value="all">All (catalogue)</option>' in HTML


def test_installed_only_is_the_default():
    """A list where 98% of the rows cannot speak is not a voice list."""
    row = HTML.split('<select id="vScope">', 1)[1].split("</select>", 1)[0]
    assert row.index('value="installed"') < row.index('value="all"')
    body = _block("voiceScope", "function voiceScope() {")
    assert '|| "installed"' in body


def test_the_three_states_are_named_in_one_place():
    """V1: `installed | notInstalled | all` live in VOICE_SCOPES, and the
    localStorage restore validates against that list rather than a pair of
    literals. A third state the restore does not know about is silently thrown
    away on the next page load, which is the failure this pins shut."""
    assert 'const VOICE_SCOPES = ["installed", "notInstalled", "all"];' in HTML
    restore = HTML.split("try {\n  const saved = localStorage.getItem(VOICE_SCOPE_KEY);", 1)
    assert len(restore) == 2, "the VOICE_SCOPE_KEY restore block moved - update this test"
    block = restore[1].split("} catch (e) {}", 1)[0]
    assert "VOICE_SCOPES.indexOf(saved) >= 0" in block
    # the two-list question is asked in one place, so the three consumers of the
    # switch cannot drift into disagreeing about what "notInstalled" means
    assert 'function voiceScopeShowsInstalled() { return voiceScope() !== "notInstalled"; }' in HTML
    assert 'function voiceScopeShowsCatalogue() { return voiceScope() !== "installed"; }' in HTML


def test_the_choice_is_a_per_browser_view_preference():
    """Like `tts.dictSort` and `tts.histRich`: localStorage, never settings.

    Saving it would mean a POST that an unrelated bad row could reject.
    """
    assert 'const VOICE_SCOPE_KEY = "tts.voiceScope";' in HTML
    assert "localStorage.setItem(VOICE_SCOPE_KEY" in HTML
    assert "localStorage.getItem(VOICE_SCOPE_KEY)" in HTML
    assert "tts.voiceScope" not in HTML.split("function saveSettings", 1)[-1][:4000]


def test_the_switch_redraws_all_three_lists():
    assert '["vSearch", "vLang", "vEngine", "vScope"].forEach' in HTML
    handler = HTML.split('$("vScope").addEventListener("change"', 1)[1].split("});", 1)[0]
    assert "renderPacks(PACKS)" in handler
    assert "renderModels(MODELS)" in handler


# --------------------------------------------------------------------------
# the grid gains a catalogue half
# --------------------------------------------------------------------------

def test_the_catalogue_group_is_separate_from_the_engine_groups():
    """A card you can press "Play sample" on and one you cannot are never side
    by side pretending to be the same thing.

    V1: the catalogue half is now gated by `showCatalogue` rather than by
    `showAll`, because "Not installed" draws the catalogue on its own. The
    separation this test exists to protect is unchanged - the catalogue is
    still its own group, never mixed into the engine groups.
    """
    body = _block("renderVoiceGrid", "function renderVoiceGrid() {")
    assert 'const showCatalogue = voiceScopeShowsCatalogue();' in body
    assert "if (showCatalogue) {" in body
    assert "Available to download" in body
    assert "catalogueVoicePacks()" in body


def test_a_catalogue_card_offers_install_and_not_play():
    card = _block("cataloguePackCardHtml", "function cataloguePackCardHtml(")
    assert 'data-act="cat-install"' in card
    assert 'data-act="play"' not in card
    assert 'data-act="use"' not in card
    assert "fmtBytes(pack.bytes_total" in card


def test_an_uninstalled_card_is_drawn_from_its_pack():
    """`list_voices()` only ever sees the directory, so there is no `Voice`
    record for a voice that is not on disk."""
    body = _block("catalogueVoicePacks", "function catalogueVoicePacks() {")
    assert 'p.kind === "voice"' in body
    assert 'p.state !== "installed"' in body


def test_the_install_button_goes_through_the_same_confirm_sheet():
    assert 'querySelectorAll(\'[data-act="cat-install"]\')' in HTML
    assert "offerPackInstall(btn.dataset.pack, packsPageDeps())" in HTML


def test_the_language_filter_covers_the_catalogue():
    """52 languages, not the 2 on disk. A filter that lists only what is
    installed cannot find the voice you came here to install."""
    body = _block("populateVoiceFilters", "function populateVoiceFilters(cfg) {")
    assert "PACKS.packs" in body and "p.languages" in body


# --------------------------------------------------------------------------
# the two lists that would otherwise explode
# --------------------------------------------------------------------------

def test_the_pack_grid_follows_the_switch():
    """Three states, not two. V1 added the middle one.

    The `Installed` branch (`state !== "missing"`, i.e. what you have plus any
    half-finished pack) and the `Not installed` branch (`state !== "installed"`)
    are deliberately NOT complements: a `partial` pack is honestly both, and
    collapsing them would hide an in-flight download from the view the user
    opened it from. This assertion pins all three branches, so the middle one
    cannot quietly revert to the first.
    """
    body = _block("renderPacks", "function renderPacks(data) {")
    assert 'const scope = voiceScope();' in body
    assert 'scope === "all" ? rows' in body
    assert 'scope === "notInstalled" ? rows.filter(p => p.state !== "installed")' in body
    assert 'rows.filter(p => p.state !== "missing")' in body
    assert "more available" in body          # the count of what is hidden


def test_the_details_rows_follow_the_switch_and_still_say_what_they_said():
    """V1: the `Details` rows gained the same middle state as the other two lists.

    `Not installed` shows the files you do not have - missing and failed, plus
    resumable, so a half-fetched file is not hidden from the view the user
    opened it from. The strings this test pins are the honest-reporting ones
    and must survive the three-way branch unchanged.
    """
    body = _block("renderModels", "function renderModels(data) {")
    assert 'const scope = voiceScope();' in body
    assert 'scope === "all" ? all' in body
    assert 'scope === "notInstalled"' in body
    assert 'a.state === "missing" || a.state === "failed"' in body
    assert "a.present || a.resumable" in body
    assert "not shown" in body
    assert "unpinned — trusted by size only" in body


def test_download_engine_is_not_offered_for_a_per_voice_engine():
    """For Piper that button now means 176 voices and 11 GB in one click."""
    body = _block("renderModels", "function renderModels(data) {")
    assert "engineIsOnePack(engId)" in body
    grid = _block("renderVoiceGrid", "function renderVoiceGrid() {")
    assert "engineIsOnePack(eng.id)" in grid


# --------------------------------------------------------------------------
# the dropdown: 174 greyed lines collapse into one
# --------------------------------------------------------------------------

def test_the_browse_row_is_never_a_download():
    body = _block("offerPackInstall", "async function offerPackInstall(packId, deps) {")
    assert "if (packId === BROWSE_ROW_ID) {" in body
    assert body.index("BROWSE_ROW_ID") < body.index("packById(data, packId)")
    assert "deps.browse()" in body


def test_the_browse_row_opens_the_catalogue():
    deps = _block("packsPageDeps", "function packsPageDeps() {")
    assert 'showTab("voices")' in deps
    assert '$("vScope").value = "all"' in deps


def test_the_block_still_carries_this_logic():
    start = HTML.index("/* ==packs-start==")
    block = HTML[start:HTML.index("/* ==packs-end== */", start)]
    assert "function missingPackRows(" in block
    assert "function engineIsOnePackIn(" in block
    assert "function browseRowLabel(" in block


# --------------------------------------------------------------------------
# the same block, run for real by node
# --------------------------------------------------------------------------

def _packs_block() -> str:
    start = HTML.index("/* ==packs-start==")
    return HTML[start:HTML.index("/* ==packs-end== */", start)]


def _fmt_bytes() -> str:
    start = HTML.index("function fmtBytes(n) {")
    return HTML[start:HTML.index("\n}\n", start) + 3]


def _aligner_engine_id() -> str:
    line = 'const ALIGNER_ENGINE_ID = "aligner";'
    assert line in HTML, "the aligner engine id moved or was renamed"
    return line + "\n"


#: One engine pack, one part-downloaded voice pack, and a hundred untouched
#: voice packs - the shape the Piper catalogue really produces.
CATALOGUE_FIXTURE = {
    "offline": False,
    "offline_env": "SUPERTONIC_OFFLINE",
    "busy": False,
    "packs": [
        {"id": "supertonic", "engine": "supertonic", "kind": "engine",
         "label": "Supertonic", "state": "installed", "voice_count": 6,
         "bytes_total": 400_000_000, "bytes_on_disk": 400_000_000, "languages": ["en"]},
        {"id": "kokoro", "engine": "kokoro", "kind": "engine", "label": "Kokoro",
         "state": "missing", "voice_count": 54, "bytes_total": 337 * 1024 ** 2,
         "bytes_on_disk": 0, "languages": ["en"]},
        {"id": "piper:sk_SK-lili-medium", "engine": "piper", "kind": "voice",
         "label": "Piper - lili (Slovak, medium)", "state": "partial",
         "voice_count": 1, "bytes_total": 63_201_294, "bytes_on_disk": 1_000_000,
         "languages": ["sk"], "voices": ["piper:sk_SK-lili-medium"]},
    ] + [
        {"id": f"piper:xx_XX-v{i}-medium", "engine": "piper", "kind": "voice",
         "label": f"Piper - v{i}", "state": "missing", "voice_count": 1,
         "bytes_total": 63_000_000, "bytes_on_disk": 0, "languages": ["xx"],
         "voices": [f"piper:xx_XX-v{i}-medium"]}
        for i in range(100)
    ],
}

_HARNESS = r"""
__FMT_BYTES__
__ALIGNER_ID__
__BLOCK__

const results = {};
const fail = [];
function check(name, cond, extra) {
  results[name] = !!cond;
  if (!cond) fail.push(name + (extra === undefined ? "" : " :: " + JSON.stringify(extra)));
}

const rows = missingPackRows(FIXTURE);

// 101 missing voice packs must not become 101 lines.
check("no_line_per_missing_voice", rows.length === 3, rows.map(r => r.id));
check("engine_pack_keeps_its_row", rows.some(r => r.id === "kokoro"), rows.map(r => r.id));
check("partial_voice_keeps_its_row",
      rows.some(r => r.id === "piper:sk_SK-lili-medium"), rows.map(r => r.id));
check("installed_pack_absent", !rows.some(r => r.id === "supertonic"));

const browse = rows.filter(r => r.browse);
check("exactly_one_browse_row", browse.length === 1, browse.length);
check("browse_row_is_last", rows[rows.length - 1].browse === true, rows.map(r => r.id));
check("browse_counts_the_voices", /100 voices/.test(browse[0].label), browse[0].label);
check("browse_names_the_total_size", /GB in all/.test(browse[0].label), browse[0].label);
check("every_row_starts_with_plus", rows.every(r => r.label.indexOf("+ ") === 0),
      rows.map(r => r.label));
check("every_row_is_a_pack_row", rows.every(r => isPackRow(r.value)));

// Offline lists them all the same, marked, with no download offer.
const off = JSON.parse(JSON.stringify(FIXTURE));
off.offline = true;
const offRows = missingPackRows(off);
check("offline_same_shape", offRows.length === 3, offRows.length);
check("offline_browse_marked", /offline/.test(offRows[offRows.length - 1].label),
      offRows[offRows.length - 1].label);

// "Download <engine>" is one honest decision only when the engine IS one pack.
check("supertonic_is_one_pack", engineIsOnePackIn(FIXTURE, "supertonic") === true);
check("kokoro_is_one_pack", engineIsOnePackIn(FIXTURE, "kokoro") === true);
check("piper_is_not_one_pack", engineIsOnePackIn(FIXTURE, "piper") === false);

// The browse row opens the catalogue. It confirms nothing, posts nothing, and
// above all never becomes a download.
(async () => {
  const posts = [];
  const confirms = [];
  let browsed = 0;
  let box = "__pack__:__browse__";
  const deps = {
    fetch: async (url, opts) => { posts.push(String(url)); return { ok: true, status: 200, json: async () => ({}) }; },
    apiErr: async (r) => "HTTP " + r.status,
    confirmFn: (m) => { confirms.push(m); return true; },
    packsData: () => FIXTURE,
    state: () => ({ box: box, installed: ["supertonic:F1"], previous: "supertonic:F1",
                    lastPick: "supertonic:F1", voiceForLang: "supertonic:F1" }),
    setVoice: (n) => { box = n; },
    notify: () => {},
    browse: () => { browsed += 1; },
  };
  const out = await handleVoicePick("__pack__:__browse__", deps);
  check("browse_pick_is_a_pack_row", out.pack === true, out);
  check("browse_pick_opens_the_tab", browsed === 1, browsed);
  check("browse_pick_posts_nothing", posts.length === 0, posts);
  check("browse_pick_asks_nothing", confirms.length === 0, confirms);
  check("browse_pick_snaps_back", box === "supertonic:F1", box);
  check("browse_pick_reports_browse", out.reason === "browse", out);

  // A real voice pack row still downloads, exactly as before.
  posts.length = 0;
  const out2 = await handleVoicePick("__pack__:kokoro", deps);
  check("a_real_pack_row_still_installs",
        posts.length === 1 && posts[0] === "/api/packs/kokoro/install", posts);

  if (fail.length) {
    console.error("FAILED: " + fail.join(" | "));
    process.exit(1);
  }
  console.log("ok " + Object.keys(results).length);
})().catch(e => { console.error("threw: " + (e && e.stack || e)); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_catalogue_dropdown_collapse_under_node(tmp_path):
    """101 missing voice packs, one dropdown row. Executed, not grepped."""
    harness = tmp_path / "catalogue_harness.js"
    harness.write_text(
        "const FIXTURE = " + json.dumps(CATALOGUE_FIXTURE) + ";\n"
        + _HARNESS.replace("__ALIGNER_ID__", _aligner_engine_id())
                  .replace("__FMT_BYTES__", _fmt_bytes())
                  .replace("__BLOCK__", _packs_block()),
        encoding="utf-8",
    )
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        "the catalogue dropdown logic is wrong:\n" + proc.stderr + proc.stdout)
    assert re.match(r"ok \d+", proc.stdout.strip()), proc.stdout
