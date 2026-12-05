# -*- coding: utf-8 -*-
"""Round-06 review fixes (.omo/plans/aligner-review-fixes.md).

One file for the findings that have no natural home elsewhere. Each test
names the finding it pins and FAILS when that fix is reverted — a test that
passes in both states is not a test (todo 3's rule, applied here too).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import requires_voice

import aligner
import app as app_module


# --------------------------------------------------------------------------
# M2 — product code must not read from tests/
# --------------------------------------------------------------------------

def test_verdict_path_is_runtime_data_not_the_test_tree():
    """The primary path lives beside clipboard.json, never under tests/."""
    assert app_module.TIMING_DECISION_PATH.name == "timing_decision.json"
    assert "tests" not in app_module.TIMING_DECISION_PATH.parts
    assert app_module.TIMING_DECISION_PATH.exists(), (
        "the runtime verdict file is missing — it was moved out of "
        "tests/fixtures/ and must ship at the repo root")


def test_verdict_falls_back_to_the_legacy_path(monkeypatch, tmp_path):
    """A tree that still carries tests/fixtures/ keeps its verdict."""
    legacy = tmp_path / "timing_decision.json"
    legacy.write_text(json.dumps({"aligner_choice": {
        "aligner": "legacy-one", "model": "m", "verdict": "GO"}}),
        encoding="utf-8")
    monkeypatch.setattr(app_module, "TIMING_DECISION_PATH",
                        tmp_path / "absent.json")
    monkeypatch.setattr(app_module, "TIMING_DECISION_LEGACY_PATH", legacy)
    assert app_module._piper_aligner_verdict()["aligner"] == "legacy-one"


def test_no_verdict_file_defaults_to_go_when_the_model_is_ready(
        monkeypatch, tmp_path):
    """M2: an install without tests/ must NOT degrade every voice.

    Before this fix the same situation returned NO-GO with the reason
    "timing_decision.json unreadable", so accurate mode produced no rows on
    any machine whose package omitted the test tree.
    """
    monkeypatch.setattr(app_module, "TIMING_DECISION_PATH",
                        tmp_path / "absent.json")
    monkeypatch.setattr(app_module, "TIMING_DECISION_LEGACY_PATH",
                        tmp_path / "also-absent.json")
    monkeypatch.setattr(aligner, "is_ready", lambda *a, **k: True)
    v = app_module._piper_aligner_verdict()
    assert v["verdict"] == "GO", v
    assert v["aligner"] != "none"


def test_no_verdict_file_and_no_weights_still_says_no_go(monkeypatch, tmp_path):
    """The default is driven by the MODEL, not by optimism."""
    monkeypatch.setattr(app_module, "TIMING_DECISION_PATH",
                        tmp_path / "absent.json")
    monkeypatch.setattr(app_module, "TIMING_DECISION_LEGACY_PATH",
                        tmp_path / "also-absent.json")
    monkeypatch.setattr(aligner, "is_ready", lambda *a, **k: False)
    assert app_module._piper_aligner_verdict()["verdict"] == "NO-GO"


# --------------------------------------------------------------------------
# M3 — control flow must not ride on bare `assert`
#
# `python -O` deletes every assert. Three of them were the ONLY thing
# stopping unvalidated rows from being served on a production path.
# --------------------------------------------------------------------------

import numpy as np


@pytest.fixture
def supertonic_go(monkeypatch):
    """A GO verdict plus a stubbed backend: no model, no audio engine."""
    monkeypatch.setattr(app_module, "_supertonic_aligner_verdict",
                        lambda: {"aligner": "test", "model": "test",
                                 "verdict": "GO"}, raising=False)
    monkeypatch.setattr(app_module, "_piper_aligner_verdict",
                        lambda: {"aligner": "test", "model": "test",
                                 "verdict": "GO"})

    def _spans(spans):
        monkeypatch.setattr(app_module, "_run_supertonic_aligner_backend",
                            lambda *a, **k: spans)
    return _spans


TEXT_2 = "ahoj svet"
RATE = 44100


def _wav(seconds: float = 1.0):
    """Loud, steady tone so trim_silence keeps the whole clip."""
    t = np.arange(int(RATE * seconds), dtype=np.float32) / RATE
    return (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def _call(spans_fixture, spans, **over):
    spans_fixture(spans)
    wav = over.pop("wav", _wav())
    return app_module._supertonic_word_timings(
        TEXT_2, "supertonic:F1", "sk", wav=wav, sample_rate=RATE,
        piece_samples=(0, len(wav)), **over)


def test_provenance_failure_degrades_instead_of_asserting(
        supertonic_go, monkeypatch, capsys):
    """Condition 1: chunk provenance off the anchor -> [] plus a reason."""
    monkeypatch.setattr(app_module, "_provenance_ok", lambda *a, **k: False)
    assert _call(supertonic_go, [(0.0, 0.4), (0.4, 0.9)]) == []
    assert "provenance" in capsys.readouterr().out


def test_rows_past_the_served_anchor_degrade(supertonic_go, capsys):
    """Condition 2: a row ending after the clip -> [] plus a reason.

    Lighting a word after the audio has stopped is the failure this stops.
    """
    assert _call(supertonic_go, [(0.0, 0.4), (0.4, 9.0)]) == []
    assert "past the served anchor" in capsys.readouterr().out


def test_wide_edges_warn_but_still_serve_rows(supertonic_go, capsys):
    """Condition 3 is now SOFT.

    The 0.30/0.60 head/tail budget was calibrated on 12 SK segments that all
    open promptly. A segment that genuinely opens on a long pause has a large
    head through no fault of the aligner, and killing its rows for that is
    worse than reading them — correctness is held by the hard bound above.
    """
    rows = _call(supertonic_go, [(0.55, 0.70), (0.70, 0.85)])
    assert len(rows) == 2, rows
    assert "wide edges" in capsys.readouterr().out


def test_good_rows_are_served_unchanged(supertonic_go):
    """The guard rails must not swallow a healthy segment."""
    rows = _call(supertonic_go, [(0.05, 0.45), (0.50, 0.95)])
    assert [r["w"] for r in rows] == ["ahoj", "svet"], rows
    assert rows[0]["start"] == pytest.approx(0.05, abs=0.01)


# --------------------------------------------------------------------------
# M5 — segment 0 never gained words
#
# `pipeFetchTimings` was only ever called for `i + 1`, at BOTH call sites, so
# segment 0 was never requested — not even on replay. D4 promises "seg-only on
# first play, gains words on the next play"; without a request for the current
# segment that second play never happens.
# --------------------------------------------------------------------------

import shutil
import subprocess

PAGE = Path(__file__).resolve().parent.parent / "static" / "index.html"
PAGE_SRC = PAGE.read_text(encoding="utf-8")


def _slice(start: str, end: str) -> str:
    i = PAGE_SRC.index(start)
    return PAGE_SRC[i:PAGE_SRC.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_segment_zero_is_requested_on_replay(tmp_path):
    """Play segment 0 twice in accurate mode; index 0 must be asked for.

    FAILS before the fix (the recorder only ever sees 1).
    """
    block = _slice("function pipeOnSegStart(i) {", "function pipeNotePlay(i, el) {")
    harness = tmp_path / "seg0_timings_harness.js"
    harness.write_text(
        """
const ASKED = [];
const P = { segs: ["a", "b", "c"], timings: [], blobs: [1, 1, 1],
            failed: [], idx: 0, run: 1, pipeGen: 1, pipeLog: [] };
function pipeEnsureWindow() {}
function pipeEstimateTimings() {}
function pipeFetchTimings(k) { ASKED.push(k); }
function isAccurateTiming() { return true; }
function clearTimeout() {}
function setTimeout() {}
"""
        + block
        + """
pipeOnSegStart(0);   // first play
pipeOnSegStart(0);   // replay
console.log(JSON.stringify({ asked: ASKED }));
""",
        encoding="utf-8",
    )
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    asked = json.loads(proc.stdout.strip().splitlines()[-1])["asked"]
    assert 0 in asked, (
        "segment 0 was never requested — it can never gain words (D4): %r"
        % (asked,))
    assert 1 in asked, "the N+1 prefetch must not be lost: %r" % (asked,)


def test_blob_ready_also_asks_for_the_playing_segment():
    """The second call site must cover P.idx as well as P.idx + 1."""
    line = [ln for ln in PAGE_SRC.splitlines()
            if "pipeFetchTimings(i)" in ln and "P.idx" in ln]
    assert line, "the onBlobReady pipeFetchTimings call site moved"
    # `i === P.idx + 1` alone contains the substring "i === P.idx", so a
    # substring check here would pass on the UNFIXED line. Require the
    # alternation explicitly.
    import re as _re
    assert _re.search(r"i === P\.idx\s*\|\|", line[0]), line[0]
    assert "P.idx + 1" in line[0], line[0]


# --------------------------------------------------------------------------
# M4 — a declined download latched forever
#
# The answer lived in localStorage, so a decline made the offer never return:
# the toggle stayed ON, every segment was silently seg-only, and nothing on
# screen said why. The model is ONE machine-global file, so this was never a
# per-browser view preference (CLAUDE.md's localStorage rule covers those);
# WebView2 and a real browser also keep separate stores.
# --------------------------------------------------------------------------

from fastapi.testclient import TestClient


@pytest.fixture
def settings_client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "clipboard.json")
    return TestClient(app_module.app)


def test_consent_answers_are_server_settings():
    for key in ("aligner_consent_launch", "aligner_consent_toggle"):
        assert key in app_module.SHARED_KEYS, key
        assert app_module.SETTINGS_DEFAULTS[key] == "", key
        assert key in app_module.Settings.model_fields, key


def test_consent_answer_round_trips_and_can_be_cleared(settings_client):
    """Persist a decline, then clear it — clearing is the un-latch."""
    r = settings_client.post("/api/settings",
                             json={"aligner_consent_toggle": "no"})
    assert r.status_code == 200, r.text
    assert r.json()["aligner_consent_toggle"] == "no"
    assert settings_client.get("/api/settings").json()[
        "aligner_consent_toggle"] == "no"

    r = settings_client.post("/api/settings",
                             json={"aligner_consent_toggle": ""})
    assert r.status_code == 200, r.text
    assert r.json()["aligner_consent_toggle"] == ""


def test_junk_consent_value_reads_as_never_asked(settings_client):
    """A junk value must never be mistaken for a decline."""
    r = settings_client.post("/api/settings",
                             json={"aligner_consent_launch": "maybe"})
    assert r.status_code == 200, r.text
    assert r.json()["aligner_consent_launch"] == ""


def test_page_consent_store_is_not_localstorage():
    """The deps store must be the server-backed one, not window.localStorage."""
    i = PAGE_SRC.index("function alignerPageDeps() {")
    deps = PAGE_SRC[i:PAGE_SRC.index("\n}\n", i)]
    assert "alignerConsentStore()" in deps, deps
    # the USE, not the word — the comment above the line explains why the
    # browser store was wrong here, and must be allowed to say "localStorage".
    assert "window.localStorage" not in deps, deps


def test_page_shows_a_hint_and_a_way_to_reoffer():
    """M4's visible half: say why, and offer a way back."""
    assert 'id="alignerHint"' in PAGE_SRC
    assert 'id="alignerHintBtn"' in PAGE_SRC
    assert "model not installed — reading with estimated timings" in PAGE_SRC
    assert "function reofferAlignerDownload(" in PAGE_SRC
    assert "function refreshAlignerHint(" in PAGE_SRC
    # The un-latch clears BOTH stored answers before asking again.
    i = PAGE_SRC.index("async function reofferAlignerDownload(")
    body = PAGE_SRC[i:PAGE_SRC.index("\n}\n", i)]
    assert "alignerConsentToggle" in body and "alignerConsentLaunch" in body
    # ...and it still goes through the consent function, so a Yes is required.
    assert "onAccurateToggleOn(" in body, body


def test_hint_refresh_never_starts_a_download():
    """L3 unchanged: the hint reads /api/models, it never fetches the model."""
    i = PAGE_SRC.index("async function refreshAlignerHint(")
    body = PAGE_SRC[i:PAGE_SRC.index("\n}\n", i)]
    assert "/api/models/download" not in body, body
    assert "queueAlignerDownload" not in body, body


# --------------------------------------------------------------------------
# M7 — the audioless walk on the first-sound path
#
# /api/segments has NO audio, so `_piper_word_timings(part)` and
# `_supertonic_word_timings(part, ...)` were guaranteed to return [] — but not
# before running the verdict read, `_supertonic_spoken_tokens` (which calls
# `slovak.soften`) and `_word_tokens` for all 10 window parts. Ten wasted
# calls and ten log lines, on the path to first sound.
# --------------------------------------------------------------------------

import slovak


@pytest.fixture
def soften_counter(monkeypatch):
    n = {"calls": 0}
    real = slovak.soften

    def _counted(*a, **k):
        n["calls"] += 1
        return real(*a, **k)

    monkeypatch.setattr(slovak, "soften", _counted)
    return n


WINDOW_TEXT = " ".join("Deti sa hrali na ihrisku %d." % i for i in range(12))


def test_segments_does_no_per_segment_timing_work_supertonic(
        settings_client, soften_counter, monkeypatch):
    """Accurate mode, supertonic voice: zero soften calls on /api/segments.

    Reads >= 1 before the fix (once per windowed part).
    """
    monkeypatch.setattr(app_module, "read_settings",
                        lambda: {**app_module.SETTINGS_DEFAULTS,
                                 "word_timing_accurate": True})
    r = settings_client.post("/api/segments",
                             json={"text": WINDOW_TEXT, "lang": "sk",
                                   "voice": "supertonic:F1", "timings": True})
    assert r.status_code == 200, r.text[:200]
    assert all(t == [] for t in r.json()["timings"]), "audioless rows appeared"
    assert soften_counter["calls"] == 0, (
        "%d wasted slovak.soften calls on the path to first sound"
        % soften_counter["calls"])


@requires_voice("piper:en_US-lessac-medium")
def test_segments_does_no_verdict_read_for_piper(settings_client, monkeypatch):
    """Same for piper: the verdict is not even read on the audioless path."""
    n = {"calls": 0}
    real = app_module._piper_aligner_verdict
    monkeypatch.setattr(app_module, "_piper_aligner_verdict",
                        lambda: (n.__setitem__("calls", n["calls"] + 1),
                                 real())[1])
    r = settings_client.post(
        "/api/segments",
        json={"text": WINDOW_TEXT, "lang": "en",
              "voice": "piper:en_US-lessac-medium", "timings": True})
    assert r.status_code == 200, r.text[:200]
    assert all(t == [] for t in r.json()["timings"])
    assert n["calls"] == 0, "%d wasted verdict reads" % n["calls"]


# --------------------------------------------------------------------------
# M9 — the orphan sweep ran on the synthesis critical path
#
# A full `cache_dir().glob("*.timings.json")` plus a per-file `exists()` ran on
# EVERY row write: every Kokoro EN segment as it is synthesized, and every
# /api/timings hit. The sweep only reclaims a few KB per orphan, so it belongs
# on a counter.
# --------------------------------------------------------------------------

import audio_cache


@pytest.fixture
def rows_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_cache, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(app_module, "_rows_written_since_sweep", 0)
    return tmp_path


def test_orphan_sweep_runs_at_most_once_per_n_writes(rows_cache, monkeypatch):
    """50 stale rows files; count the globs across many writes."""
    for i in range(50):
        (rows_cache / ("stale%02d.timings.json" % i)).write_text("[]",
                                                                encoding="utf-8")
    globs = {"n": 0}
    real_glob = Path.glob

    def _counted(self, pat):
        if pat == "*.timings.json":
            globs["n"] += 1
        return real_glob(self, pat)

    monkeypatch.setattr(Path, "glob", _counted)
    rows = [{"w": "x", "start": 0.0, "end": 0.1}]
    writes = app_module.ORPHAN_SWEEP_EVERY * 2
    for i in range(writes):
        app_module._write_timing_rows("k%03d" % i, rows)
    assert globs["n"] <= 2, (
        "%d directory globs for %d writes — the sweep is back on the "
        "critical path" % (globs["n"], writes))


def test_the_sweep_still_happens(rows_cache, monkeypatch):
    """Deferring it must not mean never doing it."""
    orphan = rows_cache / "gone.timings.json"
    orphan.write_text("[]", encoding="utf-8")
    rows = [{"w": "x", "start": 0.0, "end": 0.1}]
    for i in range(app_module.ORPHAN_SWEEP_EVERY):
        app_module._write_timing_rows("k%03d" % i, rows)
    assert not orphan.exists(), "the orphan was never reclaimed"


# --------------------------------------------------------------------------
# M8 — the aligner did not join the CPU lane
#
# `aligner.align` took its own `_run_lock` and nothing else, so a prefetch-lane
# align competed for CPU with preview synthesis — exactly the contention D4's
# 500 ms first-sound budget is measured against.
# --------------------------------------------------------------------------

import time as _time


def test_app_injects_the_lane_gate_into_the_aligner():
    """Injected, not imported: aligner.py must not know about app.py."""
    assert aligner.cpu_lane_open is app_module.cpu_lane_open
    src = (Path(__file__).resolve().parent.parent / "aligner.py").read_text(
        encoding="utf-8")
    assert "import app" not in src, "aligner.py must never import app"


def test_gated_role_waits_while_a_preview_holds_the_cpu(monkeypatch):
    """role='job-cpu' yields; every other role runs straight away."""
    monkeypatch.setattr(aligner, "LANE_RECHECK", 0.01)
    monkeypatch.setattr(aligner, "LANE_MAX_WAIT", 0.20)
    monkeypatch.setattr(aligner, "cpu_lane_open", lambda: False)

    t0 = _time.monotonic()
    aligner._wait_for_cpu_lane(aligner.JOB_CPU)
    waited = _time.monotonic() - t0
    assert waited >= 0.10, "the gated lane did not wait: %.3fs" % waited

    t0 = _time.monotonic()
    aligner._wait_for_cpu_lane("job")
    assert _time.monotonic() - t0 < 0.05, "an ungated role must not wait"


def test_gated_role_returns_at_once_when_the_lane_is_open(monkeypatch):
    monkeypatch.setattr(aligner, "cpu_lane_open", lambda: True)
    t0 = _time.monotonic()
    aligner._wait_for_cpu_lane(aligner.JOB_CPU)
    assert _time.monotonic() - t0 < 0.05


def test_the_wait_is_capped_so_a_row_is_never_lost(monkeypatch):
    """Late is acceptable; never is not."""
    monkeypatch.setattr(aligner, "LANE_RECHECK", 0.01)
    monkeypatch.setattr(aligner, "LANE_MAX_WAIT", 0.10)
    monkeypatch.setattr(aligner, "cpu_lane_open", lambda: False)
    t0 = _time.monotonic()
    aligner._wait_for_cpu_lane(aligner.JOB_CPU)
    assert _time.monotonic() - t0 < 1.0


def test_a_broken_lane_hook_never_blocks_alignment(monkeypatch):
    def _boom():
        raise RuntimeError("hook is broken")

    monkeypatch.setattr(aligner, "cpu_lane_open", _boom)
    t0 = _time.monotonic()
    aligner._wait_for_cpu_lane(aligner.JOB_CPU)
    assert _time.monotonic() - t0 < 0.05


def test_timings_endpoint_passes_the_gated_role(monkeypatch, tmp_path):
    """/api/timings is the prefetch lane, so it must ask for the gate."""
    src = (Path(__file__).resolve().parent.parent / "app.py").read_text(
        encoding="utf-8")
    i = src.index("def timings(req: TimingsRequest):")
    body = src[i:src.index("\nclass SpeakRequest", i)]
    assert body.count("role=JOB_CPU") == 2, body[-900:]


# --------------------------------------------------------------------------
# M6 — non-Latin scripts got nothing, silently
#
# `_fold_token` is NFKD + ascii-ignore, not uroman. Real uroman TRANSLITERATES
# Cyrillic, Greek and CJK; this DELETES them, so every token folds empty and
# the whole segment returns []. The plan's TL;DR promised "Supertonic (every
# language)". Option (b) is taken: Latin-script-only, documented, and the
# degrade is explicit in the log and in the UI.
# --------------------------------------------------------------------------

CYRILLIC = ["привет", "мир"]
GREEK = ["γεια", "κόσμε"]
LATIN_SK = ["ahoj", "svet"]


def test_cyrillic_and_greek_are_reported_as_unreadable(capsys):
    for tokens, expected in ((CYRILLIC, "Cyrillic"), (GREEK, "Greek")):
        assert aligner.is_alignable_script(tokens) is False, tokens
        assert aligner.script_name(" ".join(tokens)) == expected


def test_latin_script_is_still_alignable():
    assert aligner.is_alignable_script(LATIN_SK) is True
    assert aligner.script_name(" ".join(LATIN_SK)) == ""


def test_align_degrades_with_a_named_script_not_silence(capsys, monkeypatch):
    """A clear degrade line, naming the script — never a silent [].

    `_session` is stubbed to prove the refusal happens BEFORE the model is
    touched: 317 MB must never load to say "I cannot read this".
    """
    def _never(*a, **k):
        raise AssertionError("the model was loaded for an unreadable script")

    monkeypatch.setattr(aligner, "_session", _never)
    wav = np.zeros(16000, dtype=np.float32)
    assert aligner.align(wav, 16000, CYRILLIC) == []
    out = capsys.readouterr().out
    assert "Cyrillic" in out, out
    assert "LATIN SCRIPT ONLY" in out, out

    assert aligner.align(wav, 16000, GREEK) == []
    assert "Greek" in capsys.readouterr().out


def test_the_page_says_so_too():
    """The UI degrade: no download can fix a script, so none is offered."""
    assert "ALIGNER_NON_LATIN_LANGS" in PAGE_SRC
    assert "Latin-script languages only" in PAGE_SRC
    i = PAGE_SRC.index("async function refreshAlignerHint(")
    body = PAGE_SRC[i:PAGE_SRC.index("\n}\n", i)]
    assert "alignerScriptSupported(" in body, body
    # the script branch hides the Download button - offering it would lie
    j = body.index("script-unsupported")
    assert "alignerHintBtn\").hidden = true" in body[:j], body[:j][-400:]


# --------------------------------------------------------------------------
# The remaining minors (todo 14)
# --------------------------------------------------------------------------

# ---- m4: one unalignable token must not cost the segment its rows ----------

def _fake_align_env(monkeypatch, n_frames=100):
    """A logits array that makes _viterbi tile the clip over the given ids."""
    monkeypatch.setattr(aligner, "_wait_for_cpu_lane", lambda role: None)


def test_one_digit_token_keeps_the_other_rows(monkeypatch, capsys):
    """`1.2.3` folds empty; `ahoj` and `svet` must still get real spans."""
    monkeypatch.setattr(aligner, "_session", lambda *a, **k: None)
    monkeypatch.setattr(aligner, "_wait_for_cpu_lane", lambda role: None)

    # Replace everything downstream of the fold with a deterministic tiler:
    # this test is about WHICH tokens survive the fold, not about Viterbi.
    def _tile(path, token_ids):
        n = len(token_ids)
        return [(i / n, (i + 1) / n) for i in range(n)]

    monkeypatch.setattr(aligner, "_token_spans", _tile)
    monkeypatch.setattr(aligner, "_viterbi", lambda logp, ids: [0])
    monkeypatch.setattr(aligner, "_confidence", lambda *a: (1.0, -0.1, 1.0))
    monkeypatch.setattr(aligner, "_resample_mono",
                        lambda d, a, b: np.zeros(16000, dtype=np.float32))

    class _Sess:
        def get_inputs(self):
            return [type("I", (), {"name": "input_values"})()]

        def run(self, *a, **k):
            return [np.zeros((1, 50, 31), dtype=np.float32)]

    monkeypatch.setattr(aligner, "_session", lambda *a, **k: _Sess())

    spans = aligner.align(np.zeros(16000, dtype=np.float32), 16000,
                          ["ahoj", "1.2.3", "svet"])
    assert len(spans) == 3, spans
    # the digit token is zero-width, pinned to the end of the word before it
    assert spans[1][0] == spans[1][1], spans
    assert spans[1][0] == spans[0][1], spans
    # the real words keep real, non-zero spans
    assert spans[0][1] > spans[0][0] and spans[2][1] > spans[2][0], spans
    assert "zero-width span" in capsys.readouterr().out


# --------------------------------------------------------------------------
# `_resample_mono` must use the app's real ffmpeg resolution, not a
# hardcoded personal path
# --------------------------------------------------------------------------

def test_resample_mono_uses_app_resolve_ffmpeg(monkeypatch):
    """The docstring claims the app's resolved-path discipline (`<app>\\bin`
    -> shared cache -> PATH -> known spots). It must actually call
    `app._resolve_ffmpeg()` for the path, not a single hardcoded personal
    WinGet path that only exists on one PC."""
    assert not hasattr(aligner, "_FFMPEG_FALLBACK"), (
        "the hardcoded personal ffmpeg path should be gone")

    resolved = "C:\\fake\\resolved\\ffmpeg.exe"
    monkeypatch.setattr(app_module, "_resolve_ffmpeg", lambda: resolved)

    seen_cmd = []

    def _fake_run(cmd, **kwargs):
        seen_cmd.append(cmd)
        return type("R", (), {
            "stdout": np.zeros(16000, dtype=np.float32).tobytes()})()

    monkeypatch.setattr(aligner.subprocess, "run", _fake_run)

    aligner._resample_mono(np.zeros(32000, dtype=np.float32), 32000, 16000)

    assert seen_cmd, "ffmpeg was never invoked"
    assert seen_cmd[0][0] == resolved


def test_all_digit_segment_is_not_reported_as_non_latin(capsys):
    """`["2023"]` folds to no letters this aligner can align, but it is
    plain ASCII digits - Latin script, not a foreign one. The old message
    called it "non-Latin" (script_name() returns "" for digits, and the
    `or "non-Latin"` fallback always fired), which would send anyone
    debugging a missing-timings report chasing the wrong cause."""
    spans = aligner.align(np.zeros(16000, dtype=np.float32), 16000, ["2023"])
    assert spans == []
    out = capsys.readouterr().out
    assert "non-Latin" not in out
    assert "no letters" in out


# ---- m2: the resident ONNX session can be given back ----------------------

def test_unload_frees_the_session(monkeypatch):
    monkeypatch.setattr(aligner, "_sess", object())
    assert aligner.unload() is True
    assert aligner._sess is None
    assert aligner.unload() is False      # idempotent


def test_turning_accurate_mode_off_unloads_the_session(settings_client,
                                                       monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(aligner, "unload",
                        lambda: (calls.__setitem__("n", calls["n"] + 1), True)[1])
    settings_client.post("/api/settings", json={"word_timing_accurate": True})
    assert calls["n"] == 0, "turning it ON must not unload"
    settings_client.post("/api/settings", json={"word_timing_accurate": False})
    assert calls["n"] == 1, "turning it OFF must give the ~300 MB back"


# ---- m7: a corrupt rows file must not be served verbatim ------------------

BAD_ROWS = [
    [{"w": None, "start": 0.0, "end": 0.1}],           # w is not a string
    [{"w": "x", "start": "0.0", "end": 0.1}],          # start is a string
    [{"w": "x", "start": 0.0, "end": []}],             # end is a list
    [{"w": "x", "start": True, "end": 0.1}],           # bool is not a time
    [{"w": "x", "start": -0.5, "end": 0.1}],           # negative time
    [{"w": "x", "start": 0.9, "end": 0.1}],            # end before start
]


@pytest.mark.parametrize("rows", BAD_ROWS)
def test_corrupt_rows_are_refused(rows, rows_cache):
    app_module._timings_rows_path("bad").write_text(
        json.dumps(rows), encoding="utf-8")
    assert app_module._read_timing_rows("bad") is None, rows


def test_good_rows_still_read_back(rows_cache):
    rows = [{"w": "ahoj", "start": 0.0, "end": 0.4},
            {"w": "svet", "start": 0.4, "end": 0.9, "g": 1}]
    app_module._timings_rows_path("good").write_text(
        json.dumps(rows), encoding="utf-8")
    assert app_module._read_timing_rows("good") == rows


# ---- m8: D10's load-bearing assumption, with a control row ----------------
#
# D10 assumes `create_timed` audio equals `create` audio, because the ONE
# timed run's clip is what gets served. A byte compare CANNOT prove that:
# measured 2026-09-11, kokoro-82M is STOCHASTIC. Same text, same voice, same
# speed, two `create` calls:
#
#   create vs create_timed : max |diff| 7.563e-02, mean 2.121e-03
#   create vs create       : max |diff| 1.044e-01   <-- the CONTROL, LARGER
#   (peak |signal| 0.4528, 32768 of 36128 samples differ in both)
#
# So the two paths differ by LESS than one path differs from itself. A
# byte-identity test would fail on the control and prove nothing about
# create_timed; a "the clips differ" test would pass on noise alone. The
# honest assertion is the comparison against that control — which is why the
# control row is in the test and not just in this comment.

KOKORO_TEXT = "Hello there."


@pytest.mark.slow
def test_create_timed_audio_matches_create_within_the_engines_own_noise():
    """D10: the timed run's clip is the clip. Proven against a control row."""
    eng = app_module.engine_for("kokoro:af_heart")
    kw = dict(total_steps=8, speed=1.0, role="preview")
    a = eng.synthesize(KOKORO_TEXT, "af_heart", "en", **kw).wav
    timed = eng.synthesize_timed(KOKORO_TEXT, "af_heart", "en", **kw)
    assert timed is not None, "create_timed refused — D10 has no clip to serve"
    b, rows = timed[0].wav, timed[1]
    a2 = eng.synthesize(KOKORO_TEXT, "af_heart", "en", **kw)

    assert a.shape == b.shape, (a.shape, b.shape)
    assert a.shape == a2.wav.shape, "the control run changed length"

    cross = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
    control = float(np.abs(a.astype(np.float64)
                           - a2.wav.astype(np.float64)).max())
    # The control is what "the same call, twice" costs. create_timed must not
    # cost more than that, or it is not the same audio.
    assert cross <= control * 1.5, (
        "create_timed differs from create by %.3e, but create differs from "
        "itself by only %.3e — the timed path is not producing the same audio"
        % (cross, control))
    assert rows, "the timed run produced no rows"
