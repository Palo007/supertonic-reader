"""Golden baseline: pin shipped TipTap submit + continuous-DOM + transport/keyboard.

Additive test files only — MUST NOT modify app.py, preprocess.py, or
static/index.html behaviour. This file pins, before any rich-text-input
continuous-reader work:

  * POST /api/segments JSON for a pinned EN+SK+markdown fixture (posted
    with lang="auto", so `detected_lang` + per-segment `langs` are pinned
    too) against tests/fixtures/baseline_segments.json "response" — rerun
    fails on drift (no --update-goldens flag anywhere, on purpose);
  * tests/fixtures/baseline_input.json holds the raw request bodies that
    tools/check_additive.py replays (Cycle-5 fix);
  * tests/fixtures/baseline_perf.json holds {first_sound_ms, ms_per_char,
    machine_class} for a 900-char probe — the metric is `ms_per_char`
    ONLY (Cycle-7 fix: no |rtf alternation; Cycle-6 machine-normalization
    fix: machine_class recorded so todo 15 diffs the normalized metric);
  * submit wiring: speakAll reads the editor source through the single
    getEditorMarkdown() accessor (static/index.html:1849), captures
    histText BEFORE /api/segments, and history logs that same value;
  * continuous DOM: ONE flowing <article class="flow"> node in #segs,
    .seg-bg/data-seg spans, jumpTo (:2110) + segs onclick (:2258),
    prev/next (:2683-2702), arrows/Space/Ctrl+Enter matrix;
  * timing estimate badge (:2297) asserted via its DOM-text expression
    (bits -> meta spans), never a hardcoded rendered number;
  * apiErr discipline, 50k-clamp behaviour (summarize path only),
    settings round-trip;
  * edge pins: code-only ``` fence alone returns empty segments without
    500; 50001-char input refuses with askCutInstead (existing clamp
    intact — client opt-in cut on the summarize path, server 422 cap).

Segment-level ONLY: this file never asserts word-level highlight state
(Cycle-3 fix — exempts the todo-7 interim of zero lit words).

Conventions copied from tests/test_rich_text_view.py:63-124
(parallel-array + golden patterns) and
tests/test_ui_error_rendering.py:31-124 (apiErr/clamp patterns) and
tests/test_single_reader_baseline.py (golden request/response/perf shape).
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "static" / "index.html"
SEGMENTS_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "baseline_segments.json"
INPUT_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "baseline_input.json"
PERF_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "baseline_perf.json"

HTML = PAGE.read_text(encoding="utf-8")

# Pinned fixture: EN + SK + markdown in one document, posted as auto so the
# response pins detected_lang + per-segment langs alongside segments.
FIXTURE = (
    "# Golden baseline\n"
    "Some **bold** text with `code`.\n"
    "\n"
    "- first item\n"
    "- second item\n"
    "\n"
    "Ahoj, ako sa máš dnes?\n"
    "\n"
    "See [docs](https://example.com/x) for more.\n"
)
FIXTURE_LANG = "auto"

# 900-char probe backing baseline_perf.json ("The quick brown fox..." unit is
# 45 chars; 20 units = exactly 900).
PROBE_UNIT = "The quick brown fox jumps over the lazy dog. "
PROBE_TEXT = PROBE_UNIT * 20
assert len(PROBE_TEXT) == 900, len(PROBE_TEXT)
PROBE_CHARS = 900


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """Point app.SETTINGS_PATH at a tmp file; yields the tmp path."""
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _speakall_body() -> str:
    """The speakAll function source (submit path); clamp must NOT live here."""
    start = HTML.index("async function speakAll(")
    end = HTML.index("async function apiErr(")
    return HTML[start:end]


def _summarize_body() -> str:
    """The summarize path source (askCutInstead + summarizeAndSpeak)."""
    start = HTML.index("function askCutInstead(")
    end = HTML.index("/* ---------------- history (T6)")
    return HTML[start:end]


def _segments_golden() -> dict:
    return json.loads(SEGMENTS_GOLDEN.read_text(encoding="utf-8"))


def _input_golden() -> dict:
    return json.loads(INPUT_GOLDEN.read_text(encoding="utf-8"))


def _perf_golden() -> dict:
    return json.loads(PERF_GOLDEN.read_text(encoding="utf-8"))


# Locked additive keys (todo-5 C5 contract): present on the wire, absent from
# the todo-1 fixture by design. The pin compares old keys byte-exact; the new
# keys are owned by tools/check_additive.py, not weakened here.
_ADDITIVE_KEYS = ("timings",)


def _without_additive(body: dict) -> dict:
    return {k: v for k, v in body.items() if k not in _ADDITIVE_KEYS}


# ── golden segments JSON ─────────────────────────────────────────────

def test_segments_golden_matches_fixture(isolated_settings, client):
    """POST /api/segments for FIXTURE must equal the golden "response".

    No --update-goldens flag exists on purpose: any pipeline drift
    (preprocess, normalize, caps, respell, split, display align, langs)
    fails here and must be reviewed by hand.
    """
    r = client.post("/api/segments", json={"text": FIXTURE, "lang": FIXTURE_LANG})
    assert r.status_code == 200, r.text
    assert _without_additive(r.json()) == _segments_golden()["response"]


def test_golden_request_pins_fixture(isolated_settings, client):
    """The golden records the exact request it was generated from."""
    golden = _segments_golden()
    assert golden["request"] == {"text": FIXTURE, "lang": FIXTURE_LANG}
    # and the recorded request still reproduces the recorded response
    r = client.post("/api/segments", json=golden["request"])
    assert r.status_code == 200, r.text
    assert _without_additive(r.json()) == golden["response"]


def test_baseline_input_replays_golden(isolated_settings, client):
    """baseline_input.json bodies replay byte-identical (check_additive.py)."""
    inputs = _input_golden()
    assert inputs["requests"], "at least one replay body required"
    assert inputs["requests"][0] == _segments_golden()["request"]
    for body in inputs["requests"]:
        r = client.post("/api/segments", json=body)
        assert r.status_code == 200, r.text
    # the canonical body reproduces the golden response exactly
    r = client.post("/api/segments", json=inputs["requests"][0])
    assert _without_additive(r.json()) == _segments_golden()["response"]


def test_golden_covers_en_sk_markdown(isolated_settings, client):
    """The golden pins EN+SK langs and every markdown family member."""
    golden = _segments_golden()
    response = golden["response"]
    display = response["display"]
    assert any(s.lstrip().startswith("# ") for s in display), display
    assert any("**bold**" in s for s in display), display
    assert any("`code`" in s for s in display), display
    assert any(s.lstrip().startswith("- ") for s in display), display
    assert any("docs" in s for s in display), display
    # spoken twins lost the markers but kept the words
    joined = " ".join(response["segments"])
    for word in ("Golden", "baseline", "bold", "code", "first item",
                 "second item", "docs"):
        assert word in joined, joined
    for s in response["segments"]:
        assert "**" not in s and "`" not in s
    assert "http" not in joined, joined
    # EN+SK: the SK sentence pins per-segment voice switching
    assert "detected_lang" in response, response.keys()
    assert {"en", "sk"} <= set(response["langs"]), response["langs"]
    assert len(response["langs"]) == len(response["segments"])
    # parallel arrays contract
    assert response["words"] == [s.split() for s in response["segments"]]
    assert len(display) == len(response["segments"])
    assert len(response["pauses"]) == len(response["segments"])


# ── submit wiring: editor source → histText → segments POST ──────────

def test_editor_source_single_accessor():
    """One accessor owns the markdown source (static/index.html:1849)."""
    assert HTML.count("function getEditorMarkdown() {") == 1
    assert '<div id="text" role="textbox"' in HTML
    # single accessor still feeds BOTH histText and the POST body
    assert "const histText = getEditorMarkdown();" in HTML
    assert '<textarea id="text"' not in HTML


def test_speakall_reads_editor_source_and_captures_histtext():
    """speakAll submits the editor source and captures histText first."""
    body = _speakall_body()
    assert "const histText = getEditorMarkdown();" in body
    # B1 fix: first window carries the voice (same $("voice") selector the
    # window re-POSTs use) — built as segBody so voice rides the first POST.
    assert "JSON.stringify(segBody)" in body
    assert "segBody.voice" in body
    assert body.count('fetch("/api/segments"') >= 1
    # capture sits BEFORE the /api/segments fetch in source order
    assert body.index("const histText = getEditorMarkdown();") < body.index('fetch("/api/segments"')


def test_speak_button_wires_to_speakall():
    assert '$("go").onclick = () => speakAll();' in HTML


def test_history_captures_before_segments():
    """The history POST logs the same pre-/api/segments value."""
    body = _speakall_body()
    # The guard moved into speakText() when the History tab gained replay.
    # It is the same invariant: the run that logs is the run the editor asked
    # for, and a replay passes history:false so it never logs at all.
    assert "if (logHistory && histText && histText.trim()) postSpeakHistory(histText);" in body
    assert body.index("postSpeakHistory(histText)") < body.index('fetch("/api/segments"')


# ── continuous DOM: single article.flow + seg spans ──────────────────

def test_single_flowing_article_node():
    """renderSegs builds ONE flowing <article class="flow"> in #segs."""
    assert HTML.count("`<article class=\"flow") == 1
    assert '$("segs").innerHTML = html;' in HTML


def test_seg_spans_carry_bg_and_data_seg():
    """Each segment is a .seg-bg span keyed by data-seg/data-i."""
    assert 'cls.push("seg-bg");' in HTML
    assert 'data-seg="${i}"' in HTML
    assert 'data-i="${i}"' in HTML
    assert '<span class="seg-err">' in HTML


# ── jumpTo/prev/next/click/arrows/Space/Ctrl+Enter matrix ────────────

def test_jumpto_clamps_and_wakes_loop():
    body = HTML[HTML.index("function jumpTo(i) {"):HTML.index("function stopPlayback() {")]
    assert "P.idx = Math.max(0, Math.min(P.segs.length - 1, i));" in body
    assert "playCurrent();" in body
    assert "synthLoop(P.run);" in body


def test_prev_next_wire_to_jumpto():
    assert '$("prev").onclick = () => jumpTo(P.idx - 1);' in HTML
    assert '$("next").onclick = () => jumpTo(P.idx + 1);' in HTML


def test_click_segment_jumps():
    assert '$("segs").onclick = (e) => {' in HTML
    assert 'const row = e.target.closest(".seg-bg");' in HTML
    assert "jumpTo(+row.dataset.i);" in HTML


def test_global_keyboard_matrix_guarded():
    """Space/arrows step only outside inputs, only on the Quick pane."""
    assert 'if (t === "TEXTAREA" || t === "INPUT" || t === "SELECT") return;' in HTML
    assert 'if (!$("paneQuick").classList.contains("on") || !P.segs.length) return;' in HTML
    assert 'if (e.key === " ") { e.preventDefault(); togglePlay(); }' in HTML
    assert 'else if (e.key === "ArrowLeft") { e.preventDefault(); jumpTo(P.idx - 1); }' in HTML
    assert 'else if (e.key === "ArrowRight") { e.preventDefault(); jumpTo(P.idx + 1); }' in HTML


def test_ctrl_enter_in_textarea_speaks():
    assert '$("text").addEventListener("keydown", (e) => {' in HTML
    assert 'if ((e.ctrlKey || e.metaKey) && e.key === "Enter") speakAll();' in HTML


# ── timing estimate badge: DOM text, never a hardcoded number ───────

def test_timing_estimate_badge_dom_text():
    """The badge renders via DOM text (bits -> meta spans), not a literal.

    updateUI pushes `timing estimate ~<n> s` into the bits list and paints
    $("meta") from those spans; the test pins that expression path, never
    a rendered number (which moves with every run).
    """
    assert HTML.count("function timingEstimateSec() {") == 1
    assert "`timing estimate ~${timingEstimateSec().toFixed(0)} s`" in HTML
    assert '$("meta").innerHTML = bits.map(t => `<span>${t}</span>`).join("");' in HTML


# ── apiErr discipline ────────────────────────────────────────────────

def test_apiErr_helper_defined_once():
    assert HTML.count("async function apiErr(") == 1


def test_every_api_failure_uses_the_helper():
    """Ten sites now: histFull() joined them when History gained full texts.

    The number is pinned so a new fetch cannot quietly go back to bare
    "HTTP 500" text. Raise it when you add a site that uses the helper.
    """
    assert HTML.count("throw new Error(await apiErr(res))") == 11


def test_broken_idiom_is_gone():
    assert HTML.count("detail || msg") == 0


# ── 50k clamp: summarize path only ───────────────────────────────────

def test_speak_path_has_no_clamp():
    """speakAll has no clamp and none is added here (summarize-only rule)."""
    assert "50000" not in _speakall_body()


def test_summarize_path_refuses_over_limit_by_default():
    """Over-limit input refuses; the cut is an explicit opt-in button."""
    body = _summarize_body()
    assert "original.length > 50000 && !cutOk" in body
    assert "askCutInstead(original.length);" in body
    assert "Nothing was summarized." in body


def test_summarize_path_opt_in_cut():
    body = _summarize_body()
    assert "original.slice(0, 50000)" in body
    assert "text: postText" in body
    assert "Summarizing the first 50000 of " in body
    assert "summarizeAndSpeak(true)" in body
    assert "cutOk = cutOk === true;" in body


def test_segments_server_refuses_50001_chars(isolated_settings, client):
    """50001-char input refuses with askCutInstead (existing clamp intact).

    Client side: the summarize path offers the explicit opt-in cut pinned
    above. Server side: /api/segments caps text at 50000
    (SegmentRequest max_length=50_000) — over-limit refuses with 422,
    never truncates silently.
    """
    long_text = ("word " * 12000).strip()  # ~60k chars, plain words
    assert len(long_text) > 50000
    r = client.post("/api/segments", json={"text": long_text, "lang": "en"})
    assert r.status_code == 422, r.text[:200]
    assert "50000" in r.text


# ── code-only fence: no 500 ──────────────────────────────────────────

def test_code_only_fence_returns_no_500(isolated_settings, client):
    """A fenced-code-only input is skipped silently — never a 500."""
    r = client.post("/api/segments", json={"text": "```\ncode = 1\n```\n", "lang": "en"})
    assert r.status_code != 500, r.text
    assert r.status_code == 400
    assert "nothing to say" in r.json()["detail"]


# ── settings round-trip ──────────────────────────────────────────────

def test_settings_round_trip(isolated_settings, client):
    """GET → POST (speed tweak) → GET reflects; restore afterwards."""
    cur = client.get("/api/settings")
    assert cur.status_code == 200
    before = cur.json()
    assert "speed" in before and "voice" in before and "lang" in before

    new_speed = 2.0 if before.get("speed") != 2.0 else 1.5
    payload = {"lang": before["lang"], "voice": before["voice"], "speed": new_speed}
    if isinstance(before.get("voices"), dict):
        payload["voices"] = before["voices"]
    r = client.post("/api/settings", json=payload)
    assert r.status_code == 200, r.text
    assert r.json()["speed"] == pytest.approx(new_speed)

    again = client.get("/api/settings")
    assert again.status_code == 200
    assert again.json()["speed"] == pytest.approx(new_speed)

    # restore so later tests see the untouched defaults
    restore = {"lang": before["lang"], "voice": before["voice"], "speed": before["speed"]}
    if isinstance(before.get("voices"), dict):
        restore["voices"] = before["voices"]
    rb = client.post("/api/settings", json=restore)
    assert rb.status_code == 200, rb.text


# ── perf golden: ms_per_char ONLY ────────────────────────────────────

def test_perf_golden_metric_is_ms_per_char_only():
    """baseline_perf.json pins ms_per_char + machine; no |rtf alternation."""
    perf = _perf_golden()
    for key in ("first_sound_ms", "ms_per_char", "machine_class"):
        assert key in perf, perf.keys()
    assert "rtf" not in {k.lower() for k in perf}, perf.keys()
    assert perf["probe_chars"] == PROBE_CHARS == len(PROBE_TEXT)
    assert perf["samples"] >= 5, perf
    assert perf["first_sound_ms"] > 0, perf
    assert perf["ms_per_char"] == pytest.approx(
        perf["first_sound_ms"] / perf["probe_chars"])
    assert isinstance(perf["machine_class"], str) and perf["machine_class"].strip()


def _measure_probe_p50(client, samples: int = 5) -> float:
    lat = []
    for _ in range(samples):
        t0 = time.perf_counter()
        r = client.post("/api/segments", json={"text": PROBE_TEXT, "lang": "en"})
        lat.append((time.perf_counter() - t0) * 1000.0)
        assert r.status_code == 200, r.text
    return statistics.median(lat)


def test_perf_live_probe_sane(isolated_settings, client):
    """Live 900-char probe succeeds; guards a pathologically slow machine.

    No exact-equality assert against the golden (timing jitters across
    machines — machine_class exists so todo 15 normalizes); the golden
    holds the pre-change baseline, this run just proves the probe works.
    """
    live_ms = _measure_probe_p50(client)
    assert live_ms > 0, live_ms
    assert live_ms / PROBE_CHARS < 50.0, live_ms  # generous ceiling, not a pin
