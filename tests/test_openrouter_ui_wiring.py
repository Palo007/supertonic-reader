# -*- coding: utf-8 -*-
"""UI wiring checks for the AI (OpenRouter) option in static/index.html.

Mirrors tests/test_google_ui_wiring.py: plain Python string asserts against
the served HTML. OpenRouter shares the NIM prompt pool via the shared
#sharedPromptBlock row - only key + model + Refresh stay mode-specific.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def test_openrouter_option_present_in_algorithm_select():
    region = HTML.split('id="sumAlgo"', 1)[1].split("</select>", 1)[0]
    assert '<option value="openrouter">AI (OpenRouter)</option>' in region
    # order stable: openrouter sits after the google option
    assert region.index('value="google"') < region.index('value="openrouter"')


def test_openrouter_block_ids_present():
    assert 'id="openrouterBlock"' in HTML
    assert 'type="password" id="openrouterKey"' in HTML
    assert 'id="openrouterModel"' in HTML
    assert 'id="openrouterRefresh"' in HTML
    assert 'id="openrouterHint"' in HTML


def test_openrouter_block_has_no_prompt_textarea():
    block = HTML.split('id="openrouterBlock"', 1)[1].split('id="sharedPromptBlock"', 1)[0]
    assert "openrouterPrompt" not in block
    assert "<textarea" not in block
    assert "Template" not in block


def test_no_openrouter_prompt_anywhere():
    assert "openrouterPrompt" not in HTML
    assert "openrouter_prompt" not in HTML


def test_openrouter_hint_uses_shared_prompt():
    hint = HTML.split('id="openrouterHint"', 1)[1].split("</div>", 1)[0]
    assert "Uses the shared prompt" in hint


def test_toggle_ai_blocks_shows_openrouter_block():
    fn = HTML.split("function toggleAiBlocks", 1)[1].split("\nfunction ", 1)[0]
    assert 'val==="openrouter"' in fn
    assert 'openrouterBlock.style.display = val==="openrouter" ? "" : "none"' in fn
    assert 'val==="nim"||val==="google"||val==="openrouter"' in fn
    assert 'sharedPrompt.style.display = isAI ? "" : "none"' in fn
    assert 'if (val==="openrouter") refreshOpenRouterModels();' in fn
    # mode-specific rows stay exclusive
    assert 'googleBlock.style.display = val==="google" ? "" : "none"' in fn
    assert 'nimBlock.style.display = val==="nim" ? "" : "none"' in fn


def test_ratio_disabled_for_ai_modes():
    assert '$("sumRatio").disabled = isAI' in HTML
    assert 'toggleAiBlocks($("sumAlgo").value)' in HTML


def test_openrouter_models_fetch_present():
    assert "/api/openrouter/models" in HTML
    assert "async function refreshOpenRouterModels" in HTML
    assert '$("openrouterRefresh")' in HTML
    assert 'addEventListener("click", refreshOpenRouterModels)' in HTML


def test_refresh_function_fetches_the_openrouter_endpoint():
    fn = HTML.split("async function refreshOpenRouterModels", 1)[1].split("\nfunction ", 1)[0]
    assert 'fetch("/api/openrouter/models")' in fn
    assert "openrouterModel" in fn


def test_custom_openrouter_model_option_reinserted():
    assert "st.openrouter_model" in HTML
    assert "opt.value = st.openrouter_model" in HTML


def test_fallback_list_in_page_has_default_model():
    assert '"meta-llama/llama-3.3-70b-instruct"' in HTML
    assert '"openrouter/auto"' in HTML
    assert "showing built-in list" in HTML


def test_both_settings_post_bodies_carry_openrouter_keys():
    # exactly twice: saveSettings body + summarizeAndSpeak settings body
    for key in ("openrouter_api_key", "openrouter_model"):
        assert HTML.count(f"{key}:") == 2, f"{key}: should appear exactly twice"


def test_loadsettings_openrouter_guards_use_not_null_style():
    assert "st.openrouter_api_key != null" in HTML
    assert "st.openrouter_model != null" in HTML


def test_settings_screen_rows_cover_openrouter():
    assert 'k: "openrouter_api_key"' in HTML
    assert 'k: "openrouter_model"' in HTML
    assert 'dep: "sumAlgo=openrouter|chain"' in HTML
    assert "sumAlgo=nim|google|openrouter" in HTML


def test_other_lanes_wiring_still_intact():
    assert "refreshNimModels" in HTML and "/api/nim/models" in HTML
    assert "refreshGoogleModels" in HTML and "/api/google/models" in HTML
    assert 'id="nimBlock"' in HTML and 'id="googleBlock"' in HTML
    assert 'id="sharedPromptBlock"' in HTML
