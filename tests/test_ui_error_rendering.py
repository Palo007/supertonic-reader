"""Static checks for the summarize-UI error-rendering fix in static/index.html.

Plain Python string tests (precedent: tests/test_nim_ui_wiring.py) plus a
node-subprocess JS syntax check (precedent: tests/test_tab_cycle_js.py).
Pins:
  * the broken `detail || msg` idiom is gone (it stringifies pydantic's
    array-of-objects detail to "[object Object]");
  * the `apiErr` helper is defined exactly once;
  * all 9 former idiom sites now call it;
  * over-limit input refuses by default (text + message stay put) and the
    50000-char cut is an explicit opt-in button;
  * the page's embedded JS is syntactically valid (node --check).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "static" / "index.html"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

HTML = PAGE.read_text(encoding="utf-8")


def test_broken_idiom_is_gone():
    """The `detail || msg` idiom must not remain anywhere."""
    assert HTML.count("detail || msg") == 0


def test_apiErr_helper_defined_once():
    """The helper that renders a fetch Response as a readable message."""
    assert HTML.count("async function apiErr(") == 1


def test_every_api_failure_uses_the_helper():
    """Every former idiom site now delegates to apiErr.

    Eleven since the offline summarizer's own download joined them.
    Raise the number when you add a site.
    """
    assert HTML.count("throw new Error(await apiErr(res))") == 11


def test_input_clamp_present():
    """The opt-in cut path clamps input to 50000 chars before POSTing."""
    assert "original.length > 50000" in HTML
    assert "text: postText" in HTML
    assert "original.slice(0, 50000)" in HTML
    assert "Summarizing the first 50000 of " in HTML


def test_over_limit_refuses_by_default():
    """Over-limit input must not be processed: refuse, keep text + message."""
    assert "original.length > 50000 && !cutOk" in HTML
    assert "askCutInstead(original.length);" in HTML
    assert "Nothing was summarized." in HTML


def test_cut_is_explicit_opt_in_button():
    """The cut affordance is an inline button re-invoking with literal true."""
    assert HTML.count("function askCutInstead(") == 1
    assert "summarizeAndSpeak(true)" in HTML
    assert "cutOk = cutOk === true;" in HTML
    # the click handler must not pass the event object as cutOk
    assert '$("goSummarize").onclick = () => summarizeAndSpeak();' in HTML


def test_original_preserved_for_restore():
    # ALLOWLISTED PIN CHANGE (single-rich-input-reader todo 2: the plan
    # explicitly allowlists the textarea+preview→editor swap): `original`
    # (getEditorMarkdown() post-conversion output) still feeds editor
    # restore and history (not the clamp) — via setEditorMarkdown.
    assert "setEditorMarkdown(original);" in HTML
    # history gets the full original, not postText
    assert "postSummarizeHistory(original" in HTML


def test_settings_post_bodies_unchanged():
    """The nim_* / google_* keys must still appear exactly twice (save + summarize)."""
    for key in ("nim_api_key", "nim_model", "prompt_templates", "prompt_active",
                "google_api_key", "google_model"):
        assert HTML.count(f"{key}:") == 2, f"{key}: should appear exactly twice"


def test_page_js_syntax_valid(tmp_path):
    """Extract every <script> block and syntax-check it with node."""
    # Gather all inline script blocks
    scripts: list[str] = []
    parts = HTML.split("<script")
    for part in parts[1:]:
        body = part.split(">", 1)[1].split("</script>", 1)[0]
        scripts.append(body)
    assert scripts, "expected at least one <script> block"

    combined = tmp_path / "combined.js"
    combined.write_text("\n;\n".join(scripts), encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), "--check", str(combined)],
        capture_output=True, text=True, timeout=30, cwd=ROOT,
    )
    assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"


QUICK_IDS = [
    "text", "lang", "voice", "voiceHint",
    "steps", "stepsVal", "speed", "speedVal", "gap", "gapVal",
    "sumAlgo", "nimKey", "nimModel", "nimRefresh", "nimHint",
    "googleKey", "googleModel", "googleRefresh", "googleHint",
    "nimPrompt", "tplPick", "tplNew", "tplCopy", "tplRename", "tplDelete",
    "promptHint",
    "sumRatio", "sumRatioVal", "sumSentences", "sumSentencesVal",
    "preprocessEnabled", "normalizeEnabled", "autoVoiceSwitch",
    "go", "goSummarize", "err", "out", "prev", "pp", "next", "stop", "count",
    "segs", "playerA", "playerB", "meta", "detectedBadge", "dl",
]


def test_quick_tab_48_ids_present_exactly_once():
    """Reader-first rework must keep every Quick control reachable (D4)."""
    for qid in QUICK_IDS:
        assert HTML.count(f'id="{qid}"') == 1, f'id="{qid}" must appear exactly once'
    assert HTML.count("id=\"summarizeCard\"") == 1
    assert HTML.count("id=\"optsCard\"") == 1
    # reader-first order: text input -> reader card -> options
    assert HTML.index('<div class="card" id="out">') < HTML.index('id="optsCard"')
