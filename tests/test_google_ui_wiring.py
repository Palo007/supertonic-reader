# -*- coding: utf-8 -*-
"""UI wiring checks for the AI (Google Gemini) option in static/index.html.

Mirrors tests/test_nim_ui_wiring.py 1:1: plain Python string asserts against
the served HTML. Google shares the NIM prompt pool (D3) via the shared
#sharedPromptBlock row (nimPrompt textarea + template slots) shown for both
`nim` and `google` — only key + model + Refresh stay mode-specific.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def test_google_option_present_in_algorithm_select():
    region = HTML.split('id="sumAlgo"', 1)[1].split("</select>", 1)[0]
    assert '<option value="google">AI (Google Gemini)</option>' in region
    # order stable: google sits adjacent to the nim option
    assert region.index('value="nim"') < region.index('value="google"')


def test_google_block_ids_present():
    assert 'id="googleBlock"' in HTML
    assert 'type="password" id="googleKey"' in HTML
    assert 'id="googleModel"' in HTML
    assert 'id="googleRefresh"' in HTML
    assert 'id="googleHint"' in HTML


def test_google_block_has_no_prompt_textarea():
    # the mode-specific googleBlock div holds only key + model + Refresh;
    # the prompt lives in the shared block (checked below), never duplicated
    block = HTML.split('id="googleBlock"', 1)[1].split('id="sharedPromptBlock"', 1)[0]
    assert "googlePrompt" not in block
    assert "<textarea" not in block
    assert "Template" not in block


def test_shared_prompt_block_present_for_both_ai_modes():
    assert 'id="sharedPromptBlock"' in HTML
    shared = HTML.split('id="sharedPromptBlock"', 1)[1].split('id="sumRatio"', 1)[0]
    for el in ('id="nimPrompt"', 'id="tplPick"', 'id="tplNew"',
               'id="tplCopy"', 'id="tplRename"', 'id="tplDelete"'):
        assert el in shared
    assert "googlePrompt" not in HTML


def test_shared_prompt_visible_for_both_ai_modes_hidden_for_local():
    fn = HTML.split("function toggleAiBlocks", 1)[1].split("function ", 1)[0]
    assert 'sharedPrompt.style.display = isAI ? "" : "none"' in fn
    assert 'val==="nim"||val==="google"' in fn
    # mode-specific rows stay exclusive; only the shared row uses isAI
    assert 'nimBlock.style.display = val==="nim" ? "" : "none"' in fn
    assert 'googleBlock.style.display = val==="google" ? "" : "none"' in fn


def test_shared_prompt_still_saved_on_both_posts():
    # one shared pool (D3): the named list rides both settings POSTs, and there
    # is still no google_prompt. nim_prompt is now server-derived, so the page
    # never posts it.
    assert HTML.count("prompt_templates:") == 2
    assert HTML.count("prompt_active:") == 2
    assert "nim_prompt:" not in HTML
    assert "google_prompt" not in HTML


def test_google_hint_uses_shared_prompt():
    assert "Uses shared prompt" in HTML


def test_google_models_fetch_present():
    assert "/api/google/models" in HTML
    assert "refreshGoogleModels" in HTML
    assert '$("googleRefresh")' in HTML


def test_toggle_logic_covers_google_and_disables_ratio():
    assert 'val==="google"' in HTML
    assert "isAI" in HTML
    assert 'val==="nim"||val==="google"' in HTML
    assert "googleBlock" in HTML
    assert '$("sumRatio").disabled = isAI' in HTML
    assert '"0.4"' in HTML
    assert "toggleAiBlocks" in HTML
    assert 'toggleAiBlocks($("sumAlgo").value)' in HTML


def test_custom_google_model_option_reinserted():
    assert "st.google_model" in HTML
    assert 'opt.value = st.google_model' in HTML


def test_missing_key_fallback_hint_and_models():
    # fetch failure path repopulates the 4 live-verified bare-id fallbacks
    # (2026-09-06; 2.0-flash retired, 2.5-flash 404s for new users) with a hint
    for model in (
        "gemini-3.6-flash",
        "gemini-flash-latest",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
    ):
        assert f'"{model}"' in HTML
    assert "showing built-in list" in HTML


def test_both_settings_post_bodies_carry_google_keys():
    # exactly twice: saveSettings body + summarizeAndSpeak settings body
    for key in ("google_api_key", "google_model"):
        assert HTML.count(f"{key}:") == 2, f"{key}: should appear exactly twice"


def test_loadsettings_google_guards_use_not_null_style():
    assert "st.google_api_key != null" in HTML
    assert "st.google_model != null" in HTML


def test_nim_wiring_still_intact():
    assert "refreshNimModels" in HTML
    assert "/api/nim/models" in HTML
    assert 'id="nimBlock"' in HTML
    assert 'id="nimPrompt"' in HTML


def test_google_ratio_disable_uses_opacity_hint():
    assert '"0.4"' in HTML
    assert "isAI" in HTML
    assert "googleHint" in HTML


def test_google_model_select_and_refresh_wired():
    assert 'id="googleModel"' in HTML
    assert "refreshGoogleModels" in HTML
    assert "/api/google/models" in HTML
