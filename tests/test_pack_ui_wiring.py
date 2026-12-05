# -*- coding: utf-8 -*-
"""UI wiring checks for the pack cards and the Quick dropdown's "+" rows.

Two halves, the same two halves the aligner consent block already uses:

* plain string tests against the served HTML, the `*_ui_wiring.py` pattern;
* the marked `==packs-start==`/`==packs-end==` block pulled out and run for
  real by **node**, the way `tests/test_speed_ramp.py` runs the page's copy of
  the ramp curve. The snap-back is a rule, not a shape - "the box must never
  show a voice that cannot speak when picked" - so it is executed, not grepped.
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


# --------------------------------------------------------------------------
# the tab: pack cards, and the old per-file rows kept under Details
# --------------------------------------------------------------------------

def test_pack_card_shell_is_present():
    for marker in ('id="packsCard"', 'id="packsMeta"', 'id="packsErr"',
                   'id="packsList"'):
        assert marker in HTML, marker


def test_renderpacks_replaced_rendermodels_as_the_tab_head():
    assert "function renderPacks(data)" in HTML
    assert "async function refreshPacks()" in HTML
    assert '"/api/packs"' in HTML


def test_the_per_file_rows_moved_under_details_and_were_not_deleted():
    """They are still the only place that says "unpinned - trusted by size
    only", so the Details toggle hides them; it does not replace them."""
    details = HTML.split('<details id="modelsDetails">', 1)[1].split("</details>", 1)[0]
    assert 'id="modelsMeta"' in details
    assert 'id="modelsList"' in details
    assert "function renderModels(data)" in HTML
    assert "unpinned — trusted by size only" in HTML


def test_the_old_models_endpoints_are_untouched():
    """Packs are a layer on top of `downloads.py`, not a replacement."""
    assert '"/api/models"' in HTML
    assert '"/api/models/download"' in HTML


def test_a_card_shows_what_a_card_has_to_show():
    card = HTML.split("function packCardHtml(", 1)[1].split("\n}\n", 1)[0]
    assert "pack.label" in card
    assert "bytes_total" in card and "bytes_on_disk" in card
    assert "voice" in card                      # the voice count
    assert "languages" in card
    assert "licence" in card
    assert "Last used:" in card


def test_install_repair_and_remove_are_the_three_buttons():
    card = HTML.split("function packCardHtml(", 1)[1].split("\n}\n", 1)[0]
    assert ">Install</button>" in card
    assert ">Repair</button>" in card
    assert ">Remove</button>" in card


def test_remove_asks_first_and_says_what_it_frees():
    body = HTML.split("async function removePackWithConfirm(", 1)[1].split("\n}\n", 1)[0]
    assert body.index("deps.confirmFn(") < body.index("deps.fetch("), \
        "the confirm must come before the request, not after it"
    assert '"confirm": true' in body or "confirm: true" in body
    msg = HTML.split("function packRemoveMessage(", 1)[1].split("\n}\n", 1)[0]
    assert "frees" in msg
    assert "bytes_on_disk" in msg


def test_remove_never_mentions_the_settings_file():
    """Rule one of the four: a removal never rewrites `clipboard.json`."""
    body = HTML.split("async function removePackWithConfirm(", 1)[1].split("\n}\n", 1)[0]
    assert "clipboard" not in body.lower()
    assert "/api/settings" not in body


def test_a_pack_change_refreshes_the_word_timing_hint():
    """The hint has to be re-read whenever a pack changes.

    Removing the Word timing pack unticks the box outright (see the test
    below), so the hint then hides. The path that still needs it is the other
    one: a download that FAILS or is cancelled leaves the box ticked with no
    model, and the hint is the only thing that says so. It used to say nothing
    until the page was reloaded."""
    body = HTML.split("afterChange: async () => {", 1)[1].split("\n    },", 1)[0]
    assert "refreshAlignerHint()" in body
    assert body.index("refreshModels()") < body.index("refreshAlignerHint()"), \
        "the hint reads /api/models, so it must look after that call, not before"


def test_removing_the_word_timing_pack_unticks_accurate_timing():
    """Removing the model and declining its download are different acts.

    A decline leaves the box ticked - "not now" is not "I do not want this" -
    and the hint keeps the offer alive. A removal is the user taking the model
    away, so the box that cannot work without it comes off with it.
    """
    body = HTML.split("async function removePackWithConfirm(", 1)[1].split("\n}\n", 1)[0]
    assert "deps.setAccurateTiming(false)" in body
    assert body.index("setAccurateTiming") < body.index("deps.afterChange"), \
        "untick first: the hint reads the checkbox"
    assert "setAccurateTiming: (on) => {" in HTML
    assert "packOwnsAccurateTiming" in HTML
    msg = HTML.split("function packRemoveMessage(", 1)[1].split("\n}\n", 1)[0]
    assert "Accurate word timing switches off" in msg, \
        "the confirm has to say what else the removal turns off"


def test_a_finished_download_clears_the_word_timing_hint():
    """The same blindness the other way: the hint said "model not installed"
    until the page was reloaded."""
    body = HTML.split("if (wasBusy && !data.busy) {", 1)[1].split("\n    }", 1)[0]
    assert "refreshEngines()" in body
    assert "refreshAlignerHint()" in body


# --------------------------------------------------------------------------
# the dropdown
# --------------------------------------------------------------------------

def test_the_quick_box_gets_the_rows_and_the_long_box_does_not():
    """A job runs unattended; it has nothing to confirm a download with."""
    assert '$("lvoice").innerHTML = html;' in HTML
    # liveHtml: the same rows minus Gemini voices (long recordings only)
    assert '$("voice").innerHTML = liveHtml + missingPackRowsHtml();' in HTML
    assert '$("lvoice").innerHTML = $("voice").innerHTML;' not in HTML


def test_the_rows_are_separated_from_the_installed_voices():
    body = HTML.split("function missingPackRowsHtml(", 1)[1].split("\n}\n", 1)[0]
    assert "<option disabled>" in body
    assert "missingPackRows(PACKS)" in body


def test_a_pack_row_is_not_a_pick():
    assert '$("voice").addEventListener("change", onVoiceSelectChanged);' in HTML
    assert '$("voice").addEventListener("change", rememberVoicePick);' not in HTML
    body = HTML.split("async function onVoiceSelectChanged(", 1)[1].split("\n}\n", 1)[0]
    assert "isPackRow(value)" in body
    assert body.index("handleVoicePick(") < body.index("rememberVoicePick()")


def test_a_pack_id_can_never_reach_the_settings_file():
    assert "function settingsVoice()" in HTML
    assert HTML.count("voice: settingsVoice(),") == 2      # both POST bodies
    assert 'voice: LAST_PICK || $("voice").value' not in HTML


def test_the_saved_id_fallback_skips_pack_rows():
    """"__pack__:kokoro" ends with ":kokoro" and would otherwise match a saved
    bare id of "kokoro"."""
    body = HTML.split("function selectVoiceOrFallback(", 1)[1].split("\n}\n", 1)[0]
    assert "!isPackRow(o.value)" in body


def test_the_snap_back_prefers_the_displaced_voice():
    """Declining a download must change nothing. `voice` in the settings file
    is the last deliberate pick, which is often a different language from the
    box, so LAST_PICK cannot be the first step."""
    body = HTML.split("function snapBackVoice(", 1)[1].split("\n}\n", 1)[0]
    assert body.index("state.previous") < body.index("state.lastPick")
    assert body.index("state.lastPick") < body.index("state.voiceForLang")
    assert "!isPackRow(n)" in body
    assert "previous: PREV_VOICE," in HTML


def test_zero_installed_voices_clears_the_box_instead_of_a_silent_no_op():
    """snapBackVoice() answers "" when nothing at all is installed. The real
    setVoice wired to the page must not treat that as "do nothing" - a no-op
    would leave the box showing the "+" row's own string, which is not a
    voice and is worse than empty."""
    body = HTML.split("function packsPageDeps() {", 1)[1].split("\n}\n", 1)[0]
    assert 'setVoice: (name) => { if (name) setVoiceBox(name); else' in body
    assert "selectedIndex = -1" in body


def test_the_block_is_marked_for_extraction():
    assert "/* ==packs-start==" in HTML
    assert "/* ==packs-end== */" in HTML
    assert "function snapBackVoice(" in _packs_block()


# --------------------------------------------------------------------------
# the same block, run for real by node
# --------------------------------------------------------------------------

def _packs_block() -> str:
    start = HTML.index("/* ==packs-start==")
    return HTML[start:HTML.index("/* ==packs-end== */", start)]


def _aligner_engine_id() -> str:
    """The block asks whether a pack IS the aligner. Node gets the page's own
    id line rather than a second copy of the string."""
    line = 'const ALIGNER_ENGINE_ID = "aligner";'
    assert line in HTML, "the aligner engine id moved or was renamed"
    return line + "\n"


def _fmt_bytes() -> str:
    """The block formats sizes with the page's own `fmtBytes`. Node gets that
    exact function rather than a second copy that could disagree with it."""
    start = HTML.index("function fmtBytes(n) {")
    return HTML[start:HTML.index("\n}\n", start) + 3]


# Kokoro is the case the "one row per pack" rule exists for: 54 voices, one
# row. Supertonic is installed, so it must not appear in the dropdown at all.
PACKS_FIXTURE = {
    "offline": False,
    "offline_env": "SUPERTONIC_OFFLINE",
    "busy": False,
    "free_bytes": 210 * 1024 ** 3,
    "cache_root": "C:/cache",
    "packs": [
        {"id": "supertonic", "label": "Supertonic", "state": "installed",
         "voice_count": 6, "bytes_total": 400_000_000, "bytes_on_disk": 400_000_000,
         "languages": ["en"], "licence": "apache-2.0", "last_used": "2026-09-10T08:00:00+00:00"},
        {"id": "kokoro", "label": "Kokoro", "state": "missing",
         "voice_count": 54, "bytes_total": 337 * 1024 ** 2, "bytes_on_disk": 0,
         "languages": ["en"], "licence": "apache-2.0", "last_used": ""},
        {"id": "aligner", "engine": "aligner", "kind": "engine",
         "label": "Word timing", "state": "installed", "voice_count": 0,
         "bytes_total": 317_341_762, "bytes_on_disk": 317_341_762,
         "languages": [], "licence": "CC-BY-NC-4.0", "last_used": "",
         "notes": "accurate word highlighting; not a voice"},
        {"id": "piper:sk_SK-lili-medium", "label": "Piper — sk_SK-lili-medium",
         "state": "partial", "voice_count": 1, "bytes_total": 63_201_294,
         "bytes_on_disk": 1_000_000, "languages": ["sk"], "licence": "cc0-1.0",
         "last_used": ""},
    ],
}

_HARNESS = r"""
let CONFIRM_ANSWER = true;
const confirmCalls = [];
const posts = [];
let PACKS_DATA = null;
let removeStatus = { ok: true };
let accurateTiming = true;
const timingSets = [];

__ALIGNER_ID__
__FMT_BYTES__
__BLOCK__

function makeDeps(state) {
  return {
    fetch: async (url, opts) => {
      posts.push({ url: String(url), opts: opts || {} });
      if (String(url).endsWith("/remove"))
        return { ok: removeStatus.ok, status: 200, json: async () => ({ freed_bytes: 7 }) };
      return { ok: true, status: 200, json: async () => ({ started: ["x"] }) };
    },
    apiErr: async (r) => "HTTP " + r.status,
    confirmFn: (msg) => { confirmCalls.push(msg); return CONFIRM_ANSWER; },
    packsData: () => PACKS_DATA,
    setAccurateTiming: (on) => { accurateTiming = !!on; timingSets.push(!!on); },
    state: () => state,
    setVoice: (n) => { state.box = n; },
    notify: (m) => { state.notice = m; },
  };
}

const results = {};
const fail = [];
function check(name, cond, extra) {
  results[name] = !!cond;
  if (!cond) fail.push(name + (extra === undefined ? "" : " :: " + JSON.stringify(extra)));
}

(async () => {
  PACKS_DATA = JSON.parse(JSON.stringify(FIXTURE));

  // --- one row per MISSING pack, never one per missing voice --------------
  const rows = missingPackRows(PACKS_DATA);
  check("two_rows", rows.length === 2, rows.map(r => r.id));
  check("aligner_row_absent_when_installed", !rows.some(r => r.id === "aligner"));
  check("installed_pack_absent", !rows.some(r => r.id === "supertonic"));
  check("kokoro_is_one_row", rows.filter(r => r.id === "kokoro").length === 1);
  check("kokoro_row_counts_voices", /54 voices/.test(rows[0].label), rows[0].label);
  check("row_label_starts_with_plus", rows.every(r => r.label.indexOf("+ ") === 0));
  check("partial_row_says_so", /partly downloaded/.test(rows[1].label), rows[1].label);
  check("rows_are_not_voice_names", rows.every(r => isPackRow(r.value)));

  // --- declining a "+" row changes NOTHING -------------------------------
  // The Slovak box showing M2 while `voice` (the last deliberate pick) is the
  // English F3 is the ordinary case, not a corner one. Declining must leave
  // M2 in place; snapping to F3 would read Slovak through an English voice.
  CONFIRM_ANSWER = false;
  let state = { box: "__pack__:kokoro", installed: ["supertonic:M2", "supertonic:F3"],
                previous: "supertonic:M2", lastPick: "supertonic:F3",
                voiceForLang: "supertonic:M2" };
  let out = await handleVoicePick("__pack__:kokoro", makeDeps(state));
  check("decline_no_post", posts.length === 0, posts);
  check("decline_is_a_no_op", state.box === "supertonic:M2", state.box);
  check("decline_reports", out.pack === true && out.reason === "declined", out);

  // --- the displaced voice is gone: LAST_PICK ---------------------------
  state = { box: "__pack__:kokoro", installed: ["supertonic:F1", "supertonic:M1"],
            previous: "kokoro:am_eric", lastPick: "supertonic:M1",
            voiceForLang: "supertonic:F1" };
  await handleVoicePick("__pack__:kokoro", makeDeps(state));
  check("snaps_to_last_pick", state.box === "supertonic:M1", state.box);

  // --- LAST_PICK gone too: the voice_for_lang answer ---------------------
  state = { box: "__pack__:kokoro", installed: ["supertonic:F1"],
            previous: "kokoro:af_heart", lastPick: "kokoro:am_eric",
            voiceForLang: "supertonic:F1" };
  await handleVoicePick("__pack__:kokoro", makeDeps(state));
  check("snaps_to_voice_for_lang", state.box === "supertonic:F1", state.box);

  // --- nothing remembered is installed: still never a "+" row ------------
  state = { box: "__pack__:kokoro", installed: ["piper:sk_SK-lili-medium"],
            previous: "kokoro:af_heart", lastPick: "kokoro:am_eric",
            voiceForLang: "kokoro:af_heart" };
  await handleVoicePick("__pack__:kokoro", makeDeps(state));
  check("snaps_to_an_installed_voice", state.box === "piper:sk_SK-lili-medium", state.box);
  check("never_a_pack_row", !isPackRow(state.box), state.box);

  // --- a "+" row can never be the answer, even if one is remembered ------
  state = { box: "__pack__:kokoro", installed: ["supertonic:F1"],
            previous: "__pack__:kokoro", lastPick: "__pack__:kokoro",
            voiceForLang: "__pack__:kokoro" };
  await handleVoicePick("__pack__:kokoro", makeDeps(state));
  check("pack_ids_are_never_snapped_to", state.box === "supertonic:F1", state.box);

  // --- accepting still does not change the voice -------------------------
  CONFIRM_ANSWER = true;
  state = { box: "__pack__:kokoro", installed: ["supertonic:F1"],
            previous: "supertonic:F1", lastPick: "supertonic:F1",
            voiceForLang: "supertonic:F1" };
  out = await handleVoicePick("__pack__:kokoro", makeDeps(state));
  check("accept_posts_install",
        posts.length === 1 && posts[0].url === "/api/packs/kokoro/install", posts);
  check("accept_leaves_the_old_voice", state.box === "supertonic:F1", state.box);
  check("accept_reports_started", out.started === true, out);

  // --- a real voice is not a pack row ------------------------------------
  posts.length = 0;
  out = await handleVoicePick("supertonic:F1", makeDeps(state));
  check("real_voice_passes_through", out.pack === false, out);
  check("real_voice_no_post", posts.length === 0, posts);

  // --- offline: rows listed, marked, no download offer --------------------
  posts.length = 0;
  confirmCalls.length = 0;
  PACKS_DATA = JSON.parse(JSON.stringify(FIXTURE));
  PACKS_DATA.offline = true;
  const offRows = missingPackRows(PACKS_DATA);
  check("offline_still_lists_rows", offRows.length === 2, offRows.length);
  check("offline_rows_marked", offRows.every(r => /offline/.test(r.label)), offRows.map(r => r.label));
  state = { box: "__pack__:kokoro", installed: ["supertonic:F1"],
            previous: "supertonic:F1", lastPick: "supertonic:F1",
            voiceForLang: "supertonic:F1" };
  out = await handleVoicePick("__pack__:kokoro", makeDeps(state));
  check("offline_no_confirm", confirmCalls.length === 0, confirmCalls);
  check("offline_no_post", posts.length === 0, posts);
  check("offline_says_why", /SUPERTONIC_OFFLINE/.test(state.notice || ""), state.notice);
  check("offline_snaps_back", state.box === "supertonic:F1", state.box);

  // --- remove asks first, and says what it frees -------------------------
  posts.length = 0;
  confirmCalls.length = 0;
  PACKS_DATA = JSON.parse(JSON.stringify(FIXTURE));
  CONFIRM_ANSWER = false;
  let r = await removePackWithConfirm("supertonic", makeDeps({}));
  check("remove_declined_no_post", posts.length === 0, posts);
  check("remove_asked_first", confirmCalls.length === 1, confirmCalls);
  check("remove_names_the_bytes", /381\.5 MB/.test(confirmCalls[0]), confirmCalls[0]);
  check("remove_declined_reports", r.removed === false, r);

  CONFIRM_ANSWER = true;
  r = await removePackWithConfirm("supertonic", makeDeps({}));
  check("remove_posts_once", posts.length === 1, posts);
  check("remove_url", posts[0].url === "/api/packs/supertonic/remove", posts[0].url);
  check("remove_sends_confirm",
        JSON.parse(posts[0].opts.body || "{}").confirm === true, posts[0].opts.body);
  check("remove_reports_freed", r.removed === true && r.freed_bytes === 7, r);
  check("a_voice_pack_leaves_the_timing_box_alone",
        accurateTiming === true && timingSets.length === 0, timingSets);

  // --- removing the Word timing pack unticks the box it feeds ------------
  posts.length = 0;
  confirmCalls.length = 0;
  accurateTiming = true;
  timingSets.length = 0;
  r = await removePackWithConfirm("aligner", makeDeps({}));
  check("aligner_remove_posts", r.removed === true, r);
  check("aligner_remove_unticks", accurateTiming === false, accurateTiming);
  check("aligner_remove_unticks_once", timingSets.length === 1, timingSets);
  check("aligner_remove_warns_first",
        /Accurate word timing switches off/.test(confirmCalls[0]), confirmCalls[0]);

  // A refused removal must not touch the box either.
  CONFIRM_ANSWER = false;
  accurateTiming = true;
  timingSets.length = 0;
  r = await removePackWithConfirm("aligner", makeDeps({}));
  check("declined_aligner_remove_keeps_the_box",
        accurateTiming === true && timingSets.length === 0, timingSets);

  if (fail.length) {
    console.error("FAILED: " + fail.join(" | "));
    process.exit(1);
  }
  console.log("ok " + Object.keys(results).length);
})().catch(e => { console.error("threw: " + (e && e.stack || e)); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_pack_rows_and_snap_back_under_node(tmp_path):
    """The page owns this logic. Node runs the real functions, so "never shows
    a voice that cannot speak" is proved by execution rather than by a grep."""
    harness = tmp_path / "packs_harness.js"
    harness.write_text(
        "const FIXTURE = " + json.dumps(PACKS_FIXTURE) + ";\n"
        + _HARNESS.replace("__ALIGNER_ID__", _aligner_engine_id())
                  .replace("__FMT_BYTES__", _fmt_bytes())
                  .replace("__BLOCK__", _packs_block()),
        encoding="utf-8",
    )
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        "the pack dropdown logic is wrong:\n" + proc.stderr + proc.stdout)
    assert re.match(r"ok \d+", proc.stdout.strip()), proc.stdout
