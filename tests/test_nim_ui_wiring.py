# -*- coding: utf-8 -*-
"""UI wiring checks for the AI (NVIDIA NIM) option in static/index.html.

Plain Python string tests against the served HTML (precedent:
`.omo/plans/summarize-web-ui-controls.md:105` — `python -c` `read_text()`
asserts). The key-wipe guard is the exact-twice check on the POST-body
style `nim_api_key:` (with colon): the dot-style `st.nim_api_key` reads in
loadSettings must NOT count toward that number.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

# The prompt itself is no longer a settings key the page writes: the server
# derives nim_prompt / nim_prompt_templates from the named list, so the page
# posts the list and the active id instead.
NIM_KEYS = ["nim_api_key", "nim_model", "prompt_templates", "prompt_active"]


def test_nim_option_present_in_algorithm_select():
    region = HTML.split('id="sumAlgo"', 1)[1].split("</select>", 1)[0]
    assert '<option value="nim">AI (NVIDIA NIM)</option>' in region


def test_both_settings_post_bodies_carry_all_four_keys():
    # exactly twice: saveSettings body + summarizeAndSpeak settings body
    for key in NIM_KEYS:
        assert HTML.count(f"{key}:") == 2, f"{key}: should appear exactly twice"


def test_nim_block_ids_present():
    assert 'id="nimBlock"' in HTML
    assert 'type="password" id="nimKey"' in HTML
    assert 'id="nimModel"' in HTML
    assert 'id="nimRefresh"' in HTML
    assert 'id="nimPrompt"' in HTML
    # One named list: picking IS activating, so there is no load button, and
    # typing saves, so there is no save button.
    assert 'id="tplPick"' in HTML
    assert 'id="tplNew"' in HTML
    assert 'id="tplCopy"' in HTML
    assert 'id="tplRename"' in HTML
    assert 'id="tplDelete"' in HTML
    assert 'id="promptHint"' in HTML
    assert "nimTemplate" not in HTML
    assert 'id="nimHint"' in HTML


def test_nim_models_fetch_and_ratio_disable_present():
    assert "/api/nim/models" in HTML
    assert '$("sumRatio").disabled = isAI' in HTML


def test_loadsettings_nim_guards_use_not_null_style():
    for key in ("nim_api_key", "nim_model"):
        assert f"st.{key} != null" in HTML
    # The list is read straight through Array.isArray, not a != null guard.
    assert "Array.isArray(st.prompt_templates)" in HTML
    assert "st.prompt_active != null" in HTML