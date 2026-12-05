# -*- coding: utf-8 -*-
"""The page side of Libra's expressive controls (plan step P2).

The pure logic between the `==expressive-*==` markers is extracted and run
under node, the same arrangement as tests/test_engine_chip_js.py. The rest is
wiring checks on the page source.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def _block() -> str:
    start = HTML.index("/* ==expressive-start== */")
    return HTML[start:HTML.index("/* ==expressive-end== */", start)]


def test_block_is_marked_and_holds_the_functions():
    for fn in ("expressiveFor(", "expressiveShow(", "paceNext(", "expressiveFields(", "tagInsertText("):
        assert "function " + fn in _block()


def test_the_page_has_the_controls_hidden_by_default():
    assert 'id="expressRow" hidden' in HTML
    assert 'id="tagPalette" role="toolbar" aria-label="Sound tags" hidden' in HTML
    assert 'id="styleSel"' in HTML and 'id="paceChip"' in HTML
    # the classes set display, so they carry their own [hidden] escape
    assert ".xrow[hidden], .edtools[hidden] { display: none; }" in HTML


def test_tags_are_built_as_text_never_as_html():
    wiring = HTML[HTML.index("function paintExpressive()"):HTML.index("function insertSoundTag")]
    assert "b.textContent = t" in wiring and "o.textContent" in wiring
    assert "innerHTML" not in wiring
    assert "ed().commands.insertText(tagInsertText(tag))" in HTML


def test_style_and_pace_ride_the_speak_timings_and_settings_requests():
    assert HTML.count("...expressiveBody()") == 1           # /api/speak
    assert 'typeof expressiveBody === "function" ? expressiveBody()' in HTML   # /api/timings
    assert "expressive_style: EXPR.style" in HTML and "expressive_pace: EXPR.pace" in HTML
    assert 'EXPR.style = String(st.expressive_style || "")' in HTML


def test_the_voice_change_repaints_the_controls():
    assert 'try { paintExpressive(); } catch (e) {}' in HTML


_HARNESS = r"""
__BLOCK__
const fail = []; let n = 0;
const check = (name, ok, got) => { n++; if (!ok) fail.push(name + " got " + JSON.stringify(got)); };
const cfg = { engines: [
  { id: "libra", voices: [{ name: "libra:nina" }],
    capabilities: { styles: ["warm", "whispering"], paces: ["slow", "fast"], tags: ["<laugh>", "<sigh>"] } },
  { id: "kokoro", voices: [{ name: "kokoro:af_heart" }],
    capabilities: { styles: [], paces: [], tags: [] } },
  { id: "piper", voices: [{ name: "piper:x" }], capabilities: {} },
] };

let x = expressiveFor(cfg, "libra:nina");
check("libra_lists", x.styles.length === 2 && x.paces.length === 2 && x.tags.length === 2, x);
let s = expressiveShow(x);
check("libra_shows_both", s.controls && s.palette, s);
for (const v of ["kokoro:af_heart", "piper:x", "nope:zzz", "", null]) {
  s = expressiveShow(expressiveFor(cfg, v));
  check("hidden_for_" + v, !s.controls && !s.palette, s);
}
check("bare_voice_name_found_by_voice_list", expressiveFor(cfg, "libra:nina").tags[0] === "<laugh>", 0);
check("no_config_is_empty", !expressiveShow(expressiveFor(null, "libra:nina")).controls, 0);
check("junk_lists_ignored", expressiveFor({ engines: [{ id: "a", capabilities: { styles: "x", tags: [1, "<a>"] } }] }, "a:b").tags.join() === "<a>", 0);

check("pace_cycle_1", paceNext("", ["slow", "fast"]) === "slow", 0);
check("pace_cycle_2", paceNext("slow", ["slow", "fast"]) === "fast", 0);
check("pace_cycle_3", paceNext("fast", ["slow", "fast"]) === "", 0);
check("pace_unknown_restarts", paceNext("zzz", ["slow", "fast"]) === "slow", 0);
check("pace_none_available", paceNext("", []) === "", 0);

check("chip_text", paceChipText("") === "Pace: normal" && paceChipText("slow") === "Pace: slow", 0);
check("no_style_no_fields", JSON.stringify(expressiveFields("", "slow")) === "{}", expressiveFields("", "slow"));
check("style_only", JSON.stringify(expressiveFields("calm", "")) === '{"style":"calm"}', 0);
check("style_and_pace", JSON.stringify(expressiveFields("calm", "fast")) === '{"style":"calm","pace":"fast"}', 0);
check("tag_inserted_as_written_plus_space", tagInsertText("<heavy breath>") === "<heavy breath> ", tagInsertText("<heavy breath>"));

if (fail.length) { console.error("FAILED: " + fail.join(" | ")); process.exit(1); }
console.log("ok " + n);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_expressive_logic_under_node(tmp_path):
    harness = tmp_path / "expressive_harness.js"
    harness.write_text(_HARNESS.replace("__BLOCK__", _block()), encoding="utf-8")
    proc = subprocess.run([shutil.which("node"), str(harness)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.startswith("ok "), proc.stdout
