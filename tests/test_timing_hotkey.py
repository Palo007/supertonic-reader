# -*- coding: utf-8 -*-
"""Todo-11: zero-waste hotkey timing (D9).

Contract:
- `SegmentRequest.timings` is additive, default True: old clients (no flag)
  get byte-identical responses.
- `timings: false` short-circuits `_segment_timings` to all-[] BEFORE any
  verdict read, model load, or tokenization — zero backend touches.
- Bad-voice 400 parity: validation still runs before the short-circuit.
- The hotkey Reader ALWAYS posts `timings: false` (no timing UI, any mode).
- The page posts `timings: isAccurateTiming()` at BOTH /api/segments sites
  (initial + pipeEnsureWindow re-POST).
- The jobs/long-text path is UNCHANGED (default True) — no code posts
  timings there; see evidence one-liner.

- C1 (round-06): `/api/speak` took the Kokoro timed path for EVERY EN
  synthesis — no `word_timing_accurate` gate, no `timings` flag. The hotkey
  reads through `/api/speak`, so D9 "zero timing work" was not implemented.

NEVER the real 317 MB model in tests: backends that would touch it are
monkeypatched to raise, proving the false path never reaches them.

Why a CALL COUNTER and not a log grep: this file used to assert the literal
`"[kokoro timings]"` is absent from stdout. That string DOES NOT EXIST in the
code (the real one is `kokoro timings fallback`), so the assertion passed on
any output whatsoever and C1 was invisible by construction. A counter on
`KokoroEngine.synthesize_timed` cannot be satisfied vacuously: one test below
asserts it is > 0, so a gate that simply killed the feature fails too.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from conftest import requires_voice
from fastapi.testclient import TestClient

import numpy as np

import app as app_module
import engines.kokoro as kokoro_module
import speak_clipboard
from engines.base import Synth

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"

TEXT = "Deti sa hrali na ihrisku a smiali sa."
VOICES = ["supertonic:F1", "piper:en_US-lessac-medium", "kokoro:af_heart"]


@pytest.fixture
def client():
    return TestClient(app_module.app)


@pytest.fixture
def never_touch_backend(monkeypatch):
    """Every timing backend raises: the false path must never reach any."""
    calls = {"n": 0}

    def _boom(*a, **k):
        calls["n"] += 1
        raise AssertionError("timing backend touched on timings:false")

    monkeypatch.setattr(app_module, "_piper_word_timings", _boom)
    monkeypatch.setattr(app_module, "_supertonic_word_timings", _boom)
    monkeypatch.setattr(app_module, "_spoken_cache_key", _boom)
    monkeypatch.setattr(app_module, "_read_timing_rows", _boom)
    return calls


@pytest.fixture
def timed_counter(monkeypatch):
    """Count `KokoroEngine.synthesize_timed` without loading the real model.

    Both methods are stubbed, so no 317 MB weights are touched. `synthesize_timed`
    returns None on purpose: that is the documented fallback, so the router's
    plain branch is exercised too and `plain` proves the request really did
    synthesize rather than being served from the audio cache.
    """
    n = {"timed": 0, "plain": 0}

    def _timed(self, text, voice, lang, *, total_steps=None, speed=1.0,
               role="job"):
        n["timed"] += 1
        return None

    def _plain(self, text, voice, lang, *, total_steps=None, speed=1.0,
               role="job"):
        n["plain"] += 1
        return Synth(wav=np.zeros(2400, dtype=np.float32), duration=0.1,
                     sample_rate=24000, backend="CPU", elapsed=0.01)

    # Patch the ENGINE INSTANCE, not the class. tests/test_timings_api.py
    # monkeypatches `eng.synthesize` on the instance; undoing that leaves a
    # real INSTANCE attribute holding the original bound method, which then
    # shadows any class-level patch. Patching the same instance is immune.
    eng = app_module.engine_for("kokoro:af_heart")
    monkeypatch.setattr(eng, "synthesize_timed", _timed.__get__(eng))
    monkeypatch.setattr(eng, "synthesize", _plain.__get__(eng))
    return n


@pytest.fixture
def accurate_mode(monkeypatch):
    """Force `word_timing_accurate` without ever writing clipboard.json."""
    real = app_module.read_settings

    def _set(on: bool):
        monkeypatch.setattr(
            app_module, "read_settings",
            lambda: {**real(), "word_timing_accurate": on})

    return _set


def _speak(client, counter, text_tag, **extra):
    """POST /api/speak with an EN Kokoro voice and text unique to this call.

    The text MUST be unique PER RUN, not merely per test: the audio cache is
    a real directory that survives the process, so a fixed sentence is served
    from disk on the second run, never reaches either engine method, reads as
    0/0, and would let a broken gate look correct. Hence the uuid.
    """
    body = {"text": f"Counter probe {text_tag} {uuid.uuid4().hex} sentence.",
            "voice": "kokoro:af_heart", "lang": "en", **extra}
    r = client.post("/api/speak", json=body)
    assert r.status_code == 200, r.text[:200]
    assert counter["plain"] > 0, "served from cache — the probe proves nothing"
    return counter["timed"]


def test_default_true_byte_identical(client):
    """Old body shape (no flag) == new shape with timings:true."""
    old = client.post("/api/segments", json={"text": TEXT, "lang": "sk"})
    new = client.post("/api/segments",
                      json={"text": TEXT, "lang": "sk", "timings": True})
    assert old.status_code == 200
    assert new.status_code == 200
    assert old.json() == new.json()
    assert "timings" in old.json()


@requires_voice("piper:en_US-lessac-medium")
def test_false_short_circuits_all_empty_zero_backend_touch(
        client, never_touch_backend, capsys):
    """timings:false -> all-[] per part, backends never called, no log lines."""
    for voice in [None, *VOICES]:
        langs = ["sk", "sk"]
        parts = ["Deti sa hrali", "na ihrisku smiali"]
        rows = app_module._segment_timings(parts, voice, 0, langs,
                                           timings=False)
        assert rows == [[], []], voice
        r = client.post("/api/segments",
                        json={"text": " ".join(parts), "lang": "sk",
                              "timings": False,
                              **({"voice": voice} if voice else {})})
        assert r.status_code == 200, (voice, r.text[:200])
        assert all(t == [] for t in r.json()["timings"]), voice
    assert never_touch_backend["n"] == 0
    out = capsys.readouterr()
    # These two literals DO exist in app.py (verified by grep), so their
    # absence means something. `[kokoro timings]` used to be the third entry
    # and is a string the code never prints — it is replaced by the real
    # `kokoro timings fallback` here, and by the counter tests below.
    for marker in ("[supertonic-timing]", "[piper-timing]",
                   "kokoro timings fallback"):
        assert marker not in out.out, marker
        assert marker not in out.err, marker


def test_bad_voice_400_parity_with_timings_false(client):
    """400 validation runs BEFORE the short-circuit, flag or no flag."""
    for body in ({"text": TEXT, "lang": "sk", "voice": "F1"},
                 {"text": TEXT, "lang": "sk", "voice": "F1",
                  "timings": False},
                 {"text": TEXT, "lang": "sk", "voice": "nope:X",
                  "timings": False}):
        r = client.post("/api/segments", json=body)
        assert r.status_code == 400, body


def test_hotkey_reader_posts_timings_false(monkeypatch):
    """speak_clipboard.Reader's /api/segments call always sends False."""
    seen = {}

    def _fake_call(server, path, payload, timeout):
        seen["path"] = path
        seen["payload"] = payload
        return json.dumps({"segments": ["Ahoj svet."], "pauses": [1.0],
                           "detected_lang": "sk", "langs": ["sk"]})

    monkeypatch.setattr(speak_clipboard, "_call", _fake_call)
    segs, pauses, langs, display = speak_clipboard.api_segments(
        "http://127.0.0.1:7860", "Ahoj svet.", "sk")
    assert seen["path"] == "/api/segments"
    assert seen["payload"]["timings"] is False
    assert segs == ["Ahoj svet."] and pauses == [1.0] and langs == ["sk"]
    # An older server sends no `display`; the spoken text stands in for it.
    assert display == ["Ahoj svet."]


def test_page_posts_mode_flag_at_both_segments_sites():
    """Grep-level pin: initial + window re-POST gate on wantsServerTimings().

    That helper is `isWordHighlightOn() && isAccurateTiming()` — the highlight
    master switch AND the mode. Either one off means the server is asked for
    no rows, so this stays the single flag both POSTs send.
    """
    page = PAGE.read_text(encoding="utf-8")
    assert "segBody.timings = " in page
    assert "body.timings = " in page
    for anchor in ("segBody.timings = ", "body.timings = "):
        i = page.index(anchor)
        window = page[max(0, i - 400):i + 120]
        assert "wantsServerTimings()" in window, anchor
    assert "function wantsServerTimings() {" in page
    assert "return isWordHighlightOn() && isAccurateTiming();" in page
    # Both POSTs still carry voice/start_seg plumbing untouched.
    assert "body.voice = P.segVoice" in page
    assert "segBody.voice" in page


# --------------------------------------------------------------------------
# C1: the Kokoro timed path is gated (D6 + D9)
# --------------------------------------------------------------------------

def test_speak_skips_timed_path_in_fast_mode(client, timed_counter,
                                             accurate_mode):
    """word_timing_accurate OFF -> no timed run, on any caller (D6/D7)."""
    accurate_mode(False)
    assert _speak(client, timed_counter, "fast") == 0


def test_speak_skips_timed_path_for_the_hotkey(client, timed_counter,
                                               accurate_mode):
    """timings:false -> no timed run even in accurate mode (D9)."""
    accurate_mode(True)
    assert _speak(client, timed_counter, "hotkey", timings=False) == 0


def test_speak_takes_timed_path_in_accurate_mode(client, timed_counter,
                                                 accurate_mode):
    """The gate must not simply kill the feature.

    This is the assertion the old log-grep could not make: it FAILS if the
    timed path is never taken, so the file cannot pass vacuously.
    """
    accurate_mode(True)
    assert _speak(client, timed_counter, "accurate") > 0


def test_speak_request_timings_flag_is_additive():
    """No `timings` key at all behaves exactly like `timings: true`."""
    assert app_module.SpeakRequest(text="x").timings is True
    assert app_module.SpeakRequest(text="x", timings=False).timings is False


def test_hotkey_api_speak_posts_timings_false(monkeypatch):
    """speak_clipboard.api_speak always sends False — the other half of D9.

    /api/segments already sent it; without this the hotkey still paid the
    timed path through /api/speak, which was C1.
    """
    seen = {}

    def _fake_call(server, path, payload, timeout=60):
        seen["path"] = path
        seen["payload"] = payload
        return b"RIFF"

    monkeypatch.setattr(speak_clipboard, "_call", _fake_call)
    speak_clipboard.api_speak("http://127.0.0.1:7860", "Hello there.",
                              {"lang": "en", "voice": "kokoro:af_heart",
                               "total_steps": 8, "speed": 1.0})
    assert seen["path"] == "/api/speak"
    assert seen["payload"]["timings"] is False
