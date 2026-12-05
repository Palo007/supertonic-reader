# -*- coding: utf-8 -*-
"""The page's half of voice mixing, run for real by node.

`static/index.html` holds the only other copy of the mix grammar. The block
between `==mix-start==` / `==mix-end==` is pure - it takes a config object and
returns strings or arrays - so node can run that exact source against cases
Python generated from `engines.base.parse_mix`. Any drift fails here instead
of quietly offering the reader a Save the server would only refuse.

Same arrangement as the speed-ramp, prompt-template and voice-per-language
mirrors.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from engines.base import parse_mix

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


def _mix_block() -> str:
    start = PAGE.index("/* ==mix-start== */")
    end = PAGE.index("/* ==mix-end== */")
    return PAGE[start:end]


def _run(body: str, tmp_path: Path):
    harness = tmp_path / "mix_harness.js"
    harness.write_text(_mix_block() + "\n" + body, encoding="utf-8")
    return subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)


def test_the_block_is_marked_for_extraction():
    block = _mix_block()
    for fn in ("mixName", "mixIsValid", "mixDefaultLabel", "isMixVoice",
               "mixEngines", "mixableVoices", "mixCanBlend", "mixSavedVoices"):
        assert f"function {fn}(" in block


@requires_node
def test_the_page_agrees_with_parse_mix(tmp_path):
    """`mixIsValid` must refuse exactly what `parse_mix` refuses.

    A page that offered a Save the server turns into a 400 would be worse than
    no page validation at all: the reader would have done the work twice and
    learnt nothing about which half was wrong.
    """
    cases = []
    for a, b in (("F1", "M2"), ("F1", "F1"), ("F1", ""), ("", "M2"),
                 ("en_US-lessac-medium", "en_GB-alan-low")):
        for pct in (-1, 0, 1, 40, 50, 100, 101, 999):
            cases.append({"a": a, "b": b, "pct": pct,
                          "want": parse_mix(f"{a}+{b}@{pct}") is not None})

    proc = _run("const CASES = " + json.dumps(cases) + ";\n" + """
let bad = 0;
for (const c of CASES) {
  const got = mixIsValid(c.a, c.b, c.pct);
  if (got !== c.want) {
    bad++;
    if (bad < 6) console.error(JSON.stringify(c), "js gave", got);
  }
}
if (bad) { console.error(bad + " of " + CASES.length + " disagree"); process.exit(1); }
console.log("ok " + CASES.length);
""", tmp_path)
    assert proc.returncode == 0, (
        "the page's mix validation has drifted from parse_mix:\n" + proc.stderr)


@requires_node
def test_the_name_the_page_builds_is_the_name_the_server_parses(tmp_path):
    proc = _run("""
const got = mixName("supertonic", "F1", "M2", 40);
if (got !== "supertonic:F1+M2@40") { console.error(got); process.exit(1); }
if (mixDefaultLabel("F1", "M2", 40) !== "F1 + M2 (40%)") process.exit(1);
console.log("ok");
""", tmp_path)
    assert proc.returncode == 0, proc.stderr


@requires_node
def test_only_mixable_engines_are_offered(tmp_path):
    """Every engine with a voice gets the mixer (pitch works on all of them),
    but only one that can mix AND has two voices may blend.

    The second case is the one that is easy to miss: `can_mix` says the maths
    exists, not that there is anything to mix.
    """
    cfg = {"engines": [
        {"id": "supertonic", "capabilities": {"can_mix": True},
         "voices": [{"id": "F1"}, {"id": "M2"},
                    {"id": "F1+M2@40", "mix": {"a": "F1", "b": "M2", "pct": 40}}]},
        {"id": "piper", "capabilities": {"can_mix": False},
         "voices": [{"id": "x"}, {"id": "y"}]},
        {"id": "lonely", "capabilities": {"can_mix": True}, "voices": [{"id": "only"}]},
    ]}
    proc = _run("const CFG = " + json.dumps(cfg) + ";\n" + """
const ids = mixEngines(CFG).map(e => e.id);
if (JSON.stringify(ids) !== JSON.stringify(["supertonic", "piper", "lonely"])) {
  console.error("engines offered:", JSON.stringify(ids)); process.exit(1);
}
// a mix is never offered as a parent: the grammar refuses nesting
const parents = mixableVoices(CFG, "supertonic").map(v => v.id);
if (JSON.stringify(parents) !== JSON.stringify(["F1", "M2"])) {
  console.error("parents offered:", JSON.stringify(parents)); process.exit(1);
}
if (mixableVoices(CFG, "piper").length !== 2) process.exit(1);
if (!mixCanBlend(CFG, "supertonic")) process.exit(1);
if (mixCanBlend(CFG, "piper") || mixCanBlend(CFG, "lonely")) process.exit(1);
if (!isMixVoice(CFG.engines[0].voices[2])) process.exit(1);
if (isMixVoice(CFG.engines[0].voices[0])) process.exit(1);
console.log("ok");
""", tmp_path)
    assert proc.returncode == 0, proc.stderr


def test_the_card_offers_delete_only_on_a_mix():
    """`voiceCardHtml` gates both extra buttons on `isMixVoice`."""
    start = PAGE.index("function voiceCardHtml(")
    body = PAGE[start:start + 2500]
    assert 'data-act="mix-delete"' in body
    assert 'data-act="mix-edit"' in body
    assert "const mixActs = mix" in body


def test_delete_says_what_it_really_does():
    """The confirm has to carry the reassuring half, or it reads as data loss."""
    start = PAGE.index("async function deleteMix(")
    body = PAGE[start:start + 900]
    assert "keeps speaking" in body
    assert "settings are not touched" in body
