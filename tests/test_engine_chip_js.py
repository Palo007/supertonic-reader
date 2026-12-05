"""The header says which engine made the last clip, and what that means.

`backend` is a fact about ONE clip: "GPU (DirectML)", "CPU", "CPU (Piper)",
"CPU (Kokoro)" or "cache" - and "cache" means no engine ran at all. It was
drawn as a sentence in the grey line under the title, "Running on cache.",
where it read as the name of a third piece of hardware.

Same arrangement as the speed-ramp mirror: the block between the markers is
extracted and run for real under node, so the label cannot drift from what
the page ships.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def _block() -> str:
    start = HTML.index("/* ==engine-chip-start== */")
    return HTML[start:HTML.index("/* ==engine-chip-end== */", start)]


def test_the_block_is_marked_for_extraction():
    assert "/* ==engine-chip-start== */" in HTML
    assert "/* ==engine-chip-end== */" in HTML
    assert "function engineChipLabel(" in _block()


def test_the_chip_sits_in_the_app_header_beside_the_hotkey_lamp():
    """Which engine ran is a whole-app fact, exactly like the hotkeys, so it
    lives in the header and not in one tab's hint text."""
    head = HTML[HTML.index('<div class="appstate">'):HTML.index("</div>", HTML.index('<div class="appstate">'))]
    assert 'id="engChip"' in head
    assert 'id="hkChip"' in head


def test_the_chip_is_filled_by_text_not_html():
    """The title carries a name the server chose."""
    assert "el.textContent = label.text" in HTML
    assert 'const el = $("engChip");' in HTML


def test_the_grey_line_no_longer_says_it_too():
    """Two places saying the same thing is one place that can go stale."""
    assert 'id="backend"' not in HTML
    assert "Running on " not in HTML


def test_cache_is_drawn_hollow_and_gpu_is_the_only_colour():
    assert "#engChip.cached { border-style: dashed;" in HTML


_HARNESS = r"""
__BLOCK__

const fail = [];
let n = 0;
const check = (name, ok, got) => { n++; if (!ok) fail.push(name + " got " + JSON.stringify(got)); };

// 1. the graphics card is the state the reader asked about, so it is the
//    only one wearing a colour.
let out = engineChipLabel("GPU (DirectML)");
check("gpu_is_short", out.text === "Engine: GPU", out);
check("gpu_is_green", out.cls === "chip-ok", out);
check("gpu_keeps_the_long_name_in_the_title", /DirectML/.test(out.title), out);

// 2. THE POINT: "cache" is not a piece of hardware, and the title has to
//    say so in words.
out = engineChipLabel("cache");
check("cache_is_its_own_state", out.text === "Engine: cache" && out.cls === "cached", out);
check("cache_says_nothing_was_made", /not made|nothing was made/i.test(out.title), out);

// 3. the processor, whichever engine names it
for (const raw of ["CPU", "CPU (Piper)", "CPU (Kokoro)"]) {
  out = engineChipLabel(raw);
  check("cpu_is_short_" + raw, out.text === "Engine: CPU", out);
  check("cpu_has_no_colour_" + raw, out.cls === "", out);
  check("cpu_keeps_the_long_name_" + raw, out.title.indexOf(raw) >= 0, out);
}

// 4. EVERY state explains all three, because the one a reader needs
//    explained is whichever one is not showing.
for (const raw of ["GPU (DirectML)", "CPU", "cache", "", "Something New"]) {
  out = engineChipLabel(raw);
  check("options_listed_" + raw, /GPU:/.test(out.title) && /CPU:/.test(out.title)
                                 && /cache:/.test(out.title), out);
}

// 5. a name we do not know is shown as it came, never guessed into "CPU"
out = engineChipLabel("Something New");
check("unknown_is_itself", out.text === "Engine: Something New" && out.cls === "", out);

// 6. no answer is not a state
out = engineChipLabel("");
check("no_answer_keeps_checking", out.text === "Engine: checking" && out.cls === "", out);

if (fail.length) { console.error("FAILED: " + fail.join(" | ")); process.exit(1); }
console.log("ok " + n);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_engine_chip_label_under_node(tmp_path):
    harness = tmp_path / "engine_chip_harness.js"
    harness.write_text(_HARNESS.replace("__BLOCK__", _block()), encoding="utf-8")
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        "the engine chip label is wrong:\n" + proc.stderr + proc.stdout)
    assert re.match(r"ok \d+", proc.stdout.strip()), proc.stdout
