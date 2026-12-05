"""The per-language voice map, run for real by node.

`voices` is a map from a language to the voice you chose for it, and one
wrong row in it reads a whole Slovak article out loud in an English voice.
That happened: `clipboard.json` held

    "voices": {"sk": "kokoro:af_heart", "en": "supertonic:M2"}

and `kokoro:af_heart` speaks English only.  `applyVoiceForLang()` caught it
and swapped on every read, so the symptom came and went, but the wrong answer
survived in the settings file because `rememberVoicePick()` filed whatever the
Voice box showed under whatever language was current, unchecked.

Two halves, and the page owns both, so node runs the page's own block between
`==voice-lang-start==` / `==voice-lang-end==` rather than a second copy of it
-- the same arrangement as `tests/test_speed_ramp.py`.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def _block() -> str:
    start = HTML.index("/* ==voice-lang-start== */")
    return HTML[start:HTML.index("/* ==voice-lang-end== */", start)]


# /api/config as this machine really answers it, trimmed to what the block
# reads: supertonic speaks Slovak, kokoro:af_heart does not.
FIXTURE = {
    "engines": [
        {"id": "supertonic", "voices": [
            {"name": "supertonic:M1", "languages": ["sk", "cs", "en", "de"]},
            {"name": "supertonic:M2", "languages": ["sk", "cs", "en", "de"]},
        ]},
        {"id": "piper", "voices": [
            {"name": "piper:en_US-lessac-medium", "languages": ["en"]},
            {"name": "piper:sk_SK-lili-medium", "languages": ["sk"]},
        ]},
        {"id": "kokoro", "voices": [
            {"name": "kokoro:af_heart", "languages": ["en"]},
        ]},
    ],
}


# --------------------------------------------------------------------------
# the marks, so the block cannot be renamed out from under the harness
# --------------------------------------------------------------------------

def test_the_block_is_marked_for_extraction():
    assert "/* ==voice-lang-start== */" in HTML
    assert "/* ==voice-lang-end== */" in HTML
    body = _block()
    for fn in ("function voiceSpeaks(", "function cleanVoiceMap(",
               "function applyVoiceForLang(", "function rememberVoicePick("):
        assert fn in body, fn


def test_the_map_is_cleaned_as_it_is_read_off_disk():
    """A settings file poisoned before the guard existed must not stay poisoned."""
    assert "VOICES = cleanVoiceMap(" in HTML


# --------------------------------------------------------------------------
# the block, run for real by node
# --------------------------------------------------------------------------

_HARNESS = r"""
// --- the page's world, stubbed down to what the block touches ----------
const CFG = FIXTURE;
let VOICES = {};
let EFF_LANG = "en";
let swappingVoice = false;
let LAST_PICK = "";
let PREV_VOICE = "";
let HIDDEN_VOICES = new Set();   // nothing hidden: the map rules alone
const LANG_NAMES = { sk: "Slovak", en: "English" };
const DOM = { voice: { value: "" }, voiceHint: { textContent: "" },
              autoVoiceSwitch: { checked: true } };
const $ = id => DOM[id] || { value: "", textContent: "", checked: false };
const isPackRow = n => String(n).startsWith("+");
function notePrevVoice() { const v = $("voice").value; if (v && !isPackRow(v)) PREV_VOICE = v; }
function selectVoiceOrFallback(id, name) { DOM[id].value = name; }
async function handleVoicePick() {}
function packsPageDeps() { return {}; }

__BLOCK__

// --- the checks --------------------------------------------------------
const fail = [];
const results = {};
const check = (name, ok, got) => { results[name] = ok; if (!ok) fail.push(name + " got " + JSON.stringify(got)); };

// 1. THE BUG: Slovak is detected, the reader browses to an English-only
//    voice. That pick must not become the Slovak voice.
VOICES = {}; EFF_LANG = "en"; DOM.voice.value = "supertonic:M2";
applyVoiceForLang("sk");                    // EFF_LANG -> "sk", box stays (M2 speaks sk)
DOM.voice.value = "kokoro:af_heart";        // the reader picks an English voice
rememberVoicePick();
check("english_only_voice_is_not_filed_under_slovak", VOICES.sk === undefined, VOICES);
check("but_it_is_still_your_last_pick", LAST_PICK === "kokoro:af_heart", LAST_PICK);
check("and_the_hint_says_why", /does not speak/.test(DOM.voiceHint.textContent), DOM.voiceHint.textContent);

// 2. a voice that DOES speak the language is remembered, as before
VOICES = {}; EFF_LANG = "sk"; DOM.voice.value = "piper:sk_SK-lili-medium";
rememberVoicePick();
check("a_voice_that_speaks_it_is_remembered", VOICES.sk === "piper:sk_SK-lili-medium", VOICES);

// 3. an entry already on disk is dropped as it is read
const cleaned = cleanVoiceMap({ sk: "kokoro:af_heart", en: "supertonic:M2" });
check("poisoned_row_is_dropped_on_load", cleaned.sk === undefined && cleaned.en === "supertonic:M2", cleaned);

// 4. a bare name the config does not list is left alone (old settings file)
const kept = cleanVoiceMap({ sk: "F1" });
check("an_unlisted_name_is_left_alone", kept.sk === "F1", kept);

// 5. end to end: with the Slovak slot cleaned, Slovak gets a voice that
//    really speaks Slovak instead of an English one.
VOICES = cleanVoiceMap({ sk: "kokoro:af_heart", en: "supertonic:M2" });
EFF_LANG = "en"; DOM.voice.value = "kokoro:af_heart";
applyVoiceForLang("sk");
check("slovak_ends_up_on_a_voice_that_speaks_slovak",
      DOM.voice.value !== "kokoro:af_heart" && DOM.voice.value.startsWith("supertonic:"),
      DOM.voice.value);

// 6. the switch off still means off
VOICES = {}; EFF_LANG = "en"; DOM.voice.value = "kokoro:af_heart";
DOM.autoVoiceSwitch.checked = false;
applyVoiceForLang("sk");
check("switch_off_moves_nothing", DOM.voice.value === "kokoro:af_heart", DOM.voice.value);
DOM.autoVoiceSwitch.checked = true;

if (fail.length) { console.error("FAILED: " + fail.join(" | ")); process.exit(1); }
console.log("ok " + Object.keys(results).length);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_voice_per_language_under_node(tmp_path):
    """Proved by running the page's own functions, not by grepping for them."""
    harness = tmp_path / "voice_lang_harness.js"
    harness.write_text(
        "const FIXTURE = " + json.dumps(FIXTURE) + ";\n"
        + _HARNESS.replace("__BLOCK__", _block()),
        encoding="utf-8",
    )
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        "the per-language voice map is wrong:\n" + proc.stderr + proc.stdout)
    assert re.match(r"ok \d+", proc.stdout.strip()), proc.stdout
