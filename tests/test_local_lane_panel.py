"""Static pins for the offline summarizer's panel in the Voices screen.

The panel exists because a generic file list cannot describe this lane. Its
model is often a file another tool downloaded — an Ollama blob, an LM Studio
copy — so "missing" is a routine, correct state for the managed row while the
lane is perfectly usable. A list that can only say present/missing therefore
told the user the opposite of the truth, and offered a 2.6 GB download beside
it.

These are string pins, like tests/test_nim_ui_wiring.py: they cannot prove the
panel looks right, only that the three decisions behind it are still in the
page. The behaviour itself was confirmed in a live browser.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


def test_the_engine_group_hands_local_llm_to_its_own_panel():
    """The generic rows and the group Download are skipped for this engine."""
    assert 'if (engId === "local-llm") return "";' in HTML
    # the group-wide button must not reach this engine any more
    before = HTML.index('if (engId === "local-llm") return "";')
    after = HTML.index('data-act="dl-engine"')
    assert before < after, "the early return must come before the group Download"


def test_the_panel_is_a_card_in_the_top_view_not_under_the_details_toggle():
    """The summarizer is a model the user installs and keeps, like a voice
    pack, so it belongs beside them - not two stray file rows behind a click."""
    assert '<div class="card" id="llmCard">' in HTML
    assert '<div id="llmList"></div>' in HTML
    assert 'host.innerHTML = localLaneCards(assets, data);' in HTML
    # it must sit OUTSIDE #modelsDetails, which is the block it moved out of
    details = HTML.index('<details id="modelsDetails">')
    details_end = HTML.index("</details>", details)
    card = HTML.index('<div class="card" id="llmCard">')
    assert card > details_end, "the summarizer card must not be inside Details"


def test_the_model_and_the_runtime_are_each_their_own_card():
    """Two decisions, two cards, drawn with the same pack-card chrome as the
    voice packs above them."""
    assert 'return `<div class="pack-grid">${modelCard}${runtimeCard}</div>`;' in HTML
    assert 'const modelCard = `<div class="pack-card">' in HTML
    assert 'const runtimeCard = `<div class="pack-card">' in HTML


def test_each_download_names_its_own_file():
    """Never the engine's set. The set is the runtime *and* 2.6 GB of model,
    and somebody who already has a GGUF must not be billed for both."""
    assert 'downloadLocalNames([LOCAL_STATUS.model_info.asset_name])' in HTML
    assert 'downloadLocalNames([LOCAL_STATUS.llama.asset_name])' in HTML
    assert 'body: JSON.stringify({ names: names })' in HTML


def test_the_panel_offers_every_model_action():
    """Download, scan, pick, reset, load — all five, on this one screen."""
    for act in ("llm-dl-model", "llm-find", "llm-use", "llm-reset", "llm-load"):
        assert f'data-act="{act}"' in HTML, act
    assert 'data-act="llm-dl-runtime"' in HTML
    assert 'data-act="llama-check"' in HTML


def test_the_runtime_row_reads_its_build_and_date_without_a_click():
    """`b10909` is a designation, not a date, and the date is already on disk."""
    assert 'if (lv.published) rBits.push("released " + lv.published);' in HTML
    assert 'rBits.push("installed here " + lv.installed)' in HTML


def test_an_unpacked_build_is_never_offered_for_download():
    """The zip is only an installer. Deleting it does not uninstall anything."""
    assert 'if (!lv.unpacked && rAsset && !rAsset.present && canFetch)' in HTML


def test_both_screens_are_refreshed_after_a_pick():
    """A model chosen on either screen must not look absent on the other —
    that disagreement is the bug this panel was built to end."""
    assert HTML.count("if (MODELS) await refreshModels();") == 2
    assert 'if ($("localHint")) refreshLocalStatus().catch(() => {});' in HTML


def test_the_scan_results_are_built_as_dom_nodes():
    """Filesystem paths are the last thing to hand to a markup parser, and the
    innerHTML audit in tests/test_rich_text_view_js.py stays closed."""
    body = HTML[HTML.index("async function findLocalModelsHere("):]
    body = body[:body.index("async function loadLocalModelHere(")]
    assert "innerHTML" not in body
    assert 'document.createElement("div")' in body
