"""Ease into fast speech: the curve, the settings and the three lanes.

The curve lives in exactly one module (`ramp.py`) and the server is the only
thing that runs it, so these tests pin the shape here and then check that each
lane asks the server rather than working it out for itself.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import ramp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


# --------------------------------------------------------------------------
# the curve
# --------------------------------------------------------------------------

def test_below_threshold_is_untouched():
    """A speed the reader can already follow is never slowed down."""
    for target in (0.7, 1.0, 1.25, 1.3):
        assert ramp.speed_at(target, 0.0, threshold=1.3, seconds=8.0) == target


def test_opens_at_the_threshold_and_ends_at_the_target():
    assert ramp.speed_at(2.0, 0.0, 1.3, 8.0) == pytest.approx(1.3)
    assert ramp.speed_at(2.0, 8.0, 1.3, 8.0) == pytest.approx(2.0)
    assert ramp.speed_at(2.0, 99.0, 1.3, 8.0) == pytest.approx(2.0)


def test_never_leaves_the_band():
    """A ramp may only make the opening slower than asked - never faster, and
    never below the threshold the reader set."""
    for elapsed in [x / 4 for x in range(0, 80)]:
        s = ramp.speed_at(2.4, elapsed, 1.3, 8.0)
        assert 1.3 <= s <= 2.4


def test_rises_and_never_falls():
    prev = 0.0
    for elapsed in [x / 4 for x in range(0, 80)]:
        s = ramp.speed_at(2.0, elapsed, 1.3, 8.0)
        assert s >= prev
        prev = s


def test_is_front_loaded_not_linear():
    """Ease-out: half way through the ramp most of the climb is already done.

    This is the whole reason the shape is not a straight line - the listener's
    own catch-up is fastest at the start, so only the opening should be
    clearly slow.
    """
    half = ramp.speed_at(2.0, 4.0, 1.3, 8.0)
    linear = 1.3 + (2.0 - 1.3) * 0.5
    assert half > linear
    fraction = (half - 1.3) / (2.0 - 1.3)
    assert fraction >= 0.7


def test_quantised_to_the_slider_step():
    """The audio cache keys on speed. A ramp that produced 1.7314x would miss
    the clip the same read made last time."""
    for elapsed in [x / 8 for x in range(0, 80)]:
        s = ramp.speed_at(2.0, elapsed, 1.3, 8.0)
        if s in (1.3, 2.0):
            continue
        assert abs(round(s / ramp.RAMP_STEP) - s / ramp.RAMP_STEP) < 1e-6


def test_zero_length_ramp_is_off():
    assert ramp.speed_at(2.0, 0.0, 1.3, 0.0) == pytest.approx(2.0)


# --------------------------------------------------------------------------
# the server wiring
# --------------------------------------------------------------------------

def test_ramped_speed_ignores_callers_that_do_not_ramp():
    import app
    assert app.ramped_speed(2.0, None) == 2.0


def test_ramped_speed_obeys_the_switch():
    import app
    off = {"ramp_enabled": False, "ramp_threshold": 1.3, "ramp_seconds": 8.0}
    on = {"ramp_enabled": True, "ramp_threshold": 1.3, "ramp_seconds": 8.0}
    assert app.ramped_speed(2.0, 0.0, off) == 2.0
    assert app.ramped_speed(2.0, 0.0, on) == pytest.approx(1.3)


def test_ramped_speed_survives_a_junk_settings_file():
    import app
    junk = {"ramp_enabled": True, "ramp_threshold": "fast", "ramp_seconds": None}
    assert app.ramped_speed(2.0, 0.0, junk) == 2.0


def test_settings_keys_are_shared_with_the_hotkey():
    import app
    for key in ("ramp_enabled", "ramp_threshold", "ramp_seconds"):
        assert key in app.SHARED_KEYS
        assert key in app.SETTINGS_DEFAULTS


def test_settings_model_clamps_the_knobs():
    import app
    with pytest.raises(Exception):
        app.Settings(ramp_threshold=9.0)
    with pytest.raises(Exception):
        app.Settings(ramp_seconds=999.0)
    assert app.Settings().ramp_enabled is True


def test_seed_ships_the_defaults():
    seed = json.loads((ROOT / "clipboard.default.json").read_text(encoding="utf-8"))
    assert seed["ramp_enabled"] is True
    assert seed["ramp_threshold"] == ramp.RAMP_THRESHOLD_DEFAULT
    assert seed["ramp_seconds"] == ramp.RAMP_SECONDS_DEFAULT


def test_speak_request_defaults_to_no_ramp():
    import app
    assert app.SpeakRequest(text="hi").ramp_elapsed is None
    assert app.SpeakRequest(text="hi", ramp_elapsed=3.5).ramp_elapsed == 3.5


# --------------------------------------------------------------------------
# the lanes ask the server; they do not own a second copy of the curve
# --------------------------------------------------------------------------

PAGE = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
HOTKEY = (ROOT / "speak_clipboard.py").read_text(encoding="utf-8")


def test_page_never_ramps_at_synthesis():
    """The page rides the ramp on playbackRate, which moves many times a
    second. Asking the server for a slower clip could only change speed at a
    sentence boundary, and the first step was a jump you could hear."""
    assert "ramp_elapsed" not in PAGE


def test_page_keys_timings_on_the_delivered_speed():
    """The timings POST must send the speed that really spoke the segment, or
    it misses the cached clip it wants word rows for."""
    assert "P.speeds && P.speeds[k]" in PAGE


def test_page_resets_the_clock_between_reads():
    assert PAGE.count("rampHeard: 0, rampLast: 0") == 2     # initial state + resetPlayer


def test_page_clock_is_not_request_animation_frame():
    """rAF stops in a hidden window; the ramp must not freeze half way
    through when the app loses focus."""
    block = _page_ramp_block()
    assert "requestAnimationFrame(" not in block   # the CALL; the comment above it may name it
    assert "setInterval(rampTick" in PAGE


def test_page_never_plays_faster_than_asked():
    assert "Math.min(speed, target)" in _page_ramp_block()


def test_hotkey_keeps_the_clock():
    """Whichever way it rides the ramp, the hotkey lane counts the same
    thing: seconds of THIS read already turned into audio, reset per read."""
    assert "self.ramp_acc = 0.0" in HOTKEY
    assert "self.ramp_acc += _wav_seconds(path)" in HOTKEY


def test_hotkey_never_ramps_twice():
    """MCI has no playbackRate, so this lane bakes the curve into the samples
    (`stretch.py`). The server must then NOT ramp the same clip: the request
    sends `ramp_elapsed` only when the bake is not happening.

    A plain `ramp_elapsed=self.ramp_acc` here would slow the opening twice -
    which is exactly what this file used to pin, before the bake existed.
    See `tests/test_hotkey_ramp_bake.py`.
    """
    assert "ramp_elapsed=None if baking else self.ramp_acc" in HOTKEY
    assert "baking = _wants_bake(self.ramp_acc, live)" in HOTKEY


def test_hotkey_does_not_reimplement_the_curve():
    assert not re.search(r"1\s*-\s*\(\s*1\s*-\s*t\s*\)", HOTKEY)


# --------------------------------------------------------------------------
# the page's JS copy of the curve, run for real by node against ramp.py
# --------------------------------------------------------------------------

def _page_ramp_block() -> str:
    """The marked JS region that mirrors `ramp.speed_at`."""
    start = PAGE.index("/* ==ramp-start== */")
    end = PAGE.index("/* ==ramp-end== */")
    return PAGE[start:end]


def test_the_ramp_block_is_marked_for_extraction():
    assert "function rampSpeedAt(" in _page_ramp_block()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js_curve_agrees_with_ramp_py(tmp_path):
    """The page owns the ONLY other copy of this curve. Node runs that exact
    function against a table Python generated; any drift fails here instead of
    quietly giving the browser a different ramp from the hotkey.

    1e-6 is the agreement level, not a fudge: `ramp.speed_at` rounds to six
    decimals to keep float noise out of a cache key, and the page does not
    round at all because nothing it feeds is a key."""
    cases = []
    for target in (1.3, 1.5, 2.0, 2.5, 3.0):
        for threshold in (1.0, 1.3, 1.8):
            for seconds in (1.0, 8.0, 30.0):
                for step in (0.0, 0.05):
                    for elapsed in (0.0, 0.4, 1.0, 2.5, 4.0, 7.9, 8.0, 40.0):
                        cases.append({
                            "target": target, "elapsed": elapsed,
                            "threshold": threshold, "seconds": seconds,
                            "step": step,
                            "want": ramp.speed_at(target, elapsed, threshold,
                                                  seconds, step),
                        })

    harness = tmp_path / "ramp_harness.js"
    harness.write_text(
        # The block also starts the live driver. Node has no <audio> and no
        # page, so the timer is stubbed out - only the pure curve is under
        # test here.
        "globalThis.setInterval = function () { return 0; };\n"
        + _page_ramp_block()
        + "\nconst CASES = " + json.dumps(cases) + ";\n"
        + """
let bad = 0;
for (const c of CASES) {
  const got = rampSpeedAt(c.target, c.elapsed, c.threshold, c.seconds, c.step);
  if (Math.abs(got - c.want) > 1e-6) {
    bad++;
    if (bad < 6) console.error(JSON.stringify(c), "js gave", got);
  }
}
if (bad) { console.error(bad + " of " + CASES.length + " disagree"); process.exit(1); }
console.log("ok " + CASES.length);
""", encoding="utf-8")

    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        "the page's curve has drifted from ramp.py:\n" + proc.stderr)


# --------------------------------------------------------------------------
# the reading view flows; it is not a box marching down a list
# --------------------------------------------------------------------------

def test_sentences_are_inline_runs():
    assert re.search(r"\.seg-bg \{[^}]*display: inline;", PAGE, re.S)


def test_a_wrapped_sentence_keeps_its_whole_highlight():
    assert "box-decoration-break: clone" in PAGE


def test_sentences_sharing_a_line_are_separated():
    assert "const SEG_SEP" in PAGE
    assert PAGE.count("else html += SEG_SEP;") == 2   # continued quote + continued paragraph


def test_jobs_never_ramps():
    """A job makes a file to keep, not a listening session - a ramp baked into
    a saved MP3 could never be turned off again."""
    jobs = (ROOT / "jobs.py").read_text(encoding="utf-8")
    assert "ramp" not in jobs.lower()


# --------------------------------------------------------------------------
# end to end: /api/speak really synthesizes slower, and says so
# --------------------------------------------------------------------------

def _ramp_client(tmp_path, monkeypatch, settings: dict):
    """A TestClient over `/api/speak` with no GPU and no real model, plus a
    settings file holding exactly the ramp knobs under test."""
    import numpy as np
    from fastapi.testclient import TestClient
    import app as app_module

    path = tmp_path / "clipboard.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", path)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)

    seen: list[float] = []

    def fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        seen.append(speed)
        return np.full(2048, 0.5, dtype="float32"), 0.05, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", fake)
    return TestClient(app_module.app), seen


ON = {"ramp_enabled": True, "ramp_threshold": 1.3, "ramp_seconds": 8.0}


def test_speak_eases_in_at_the_start_of_a_read(tmp_path, monkeypatch, isolated_dict):
    client, seen = _ramp_client(tmp_path, monkeypatch, ON)
    r = client.post("/api/speak", json={"text": "Ahoj svet.", "voice": "F1",
                                        "lang": "sk", "speed": 2.0,
                                        "ramp_elapsed": 0.0})
    assert r.status_code == 200, r.text
    assert seen[-1] == pytest.approx(1.3)
    assert float(r.headers["X-Speed-Applied"]) == pytest.approx(1.3)


def test_speak_is_at_full_speed_once_the_ramp_is_over(tmp_path, monkeypatch, isolated_dict):
    client, seen = _ramp_client(tmp_path, monkeypatch, ON)
    r = client.post("/api/speak", json={"text": "Ahoj svet.", "voice": "F1",
                                        "lang": "sk", "speed": 2.0,
                                        "ramp_elapsed": 30.0})
    assert r.status_code == 200, r.text
    assert seen[-1] == pytest.approx(2.0)


def test_speak_without_the_clock_is_byte_for_byte_the_old_behaviour(tmp_path, monkeypatch, isolated_dict):
    """Every caller that does not send `ramp_elapsed` keeps its exact speed,
    ramp on or off. That is what makes the feature additive."""
    client, seen = _ramp_client(tmp_path, monkeypatch, ON)
    r = client.post("/api/speak", json={"text": "Ahoj svet.", "voice": "F1",
                                        "lang": "sk", "speed": 2.0})
    assert r.status_code == 200, r.text
    assert seen[-1] == pytest.approx(2.0)


def test_speak_switch_off_means_off(tmp_path, monkeypatch, isolated_dict):
    off = dict(ON, ramp_enabled=False)
    client, seen = _ramp_client(tmp_path, monkeypatch, off)
    r = client.post("/api/speak", json={"text": "Ahoj svet.", "voice": "F1",
                                        "lang": "sk", "speed": 2.0,
                                        "ramp_elapsed": 0.0})
    assert r.status_code == 200, r.text
    assert seen[-1] == pytest.approx(2.0)


def test_speak_honours_a_moved_threshold(tmp_path, monkeypatch, isolated_dict):
    """Raise the threshold above the target and the ramp has nothing to do."""
    high = dict(ON, ramp_threshold=2.5)
    client, seen = _ramp_client(tmp_path, monkeypatch, high)
    r = client.post("/api/speak", json={"text": "Ahoj svet.", "voice": "F1",
                                        "lang": "sk", "speed": 2.0,
                                        "ramp_elapsed": 0.0})
    assert r.status_code == 200, r.text
    assert seen[-1] == pytest.approx(2.0)


def test_speak_rejects_a_negative_clock(tmp_path, monkeypatch, isolated_dict):
    client, _seen = _ramp_client(tmp_path, monkeypatch, ON)
    r = client.post("/api/speak", json={"text": "Ahoj svet.", "voice": "F1",
                                        "lang": "sk", "speed": 2.0,
                                        "ramp_elapsed": -1.0})
    assert r.status_code == 422
