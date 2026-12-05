# -*- coding: utf-8 -*-
"""The page's half of the speed ceiling, run for real by node.

`static/index.html` holds the block between `==speed-cap-start==` and
`==speed-cap-end==`. It is pure - a `/api/config` payload and a voice name in,
a range and a sentence out - so node runs that exact source against payloads
shaped like the ones `app.speed_range_for` produces.

Same arrangement as the speed-ramp, word-estimate, prompt-template,
voice-per-language and voice-mix mirrors.

The rule itself is NOT mirrored: the server answers `speed_floor` and
`speed_cap` per engine, and the page only reads them. What is pinned here is
that the page reads them, falls back honestly when an older server sends
neither, and never claims a cap a healthy PC does not have.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import app as app_module

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


def _block() -> str:
    start = PAGE.index("/* ==speed-cap-start==")
    end = PAGE.index("/* ==speed-cap-end== */")
    return PAGE[start:end]


def _run(body: str, tmp_path: Path):
    harness = tmp_path / "speed_cap_harness.js"
    harness.write_text(_block() + "\n" + body, encoding="utf-8")
    done = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


class _Caps:
    def __init__(self, speed_min, speed_max, model_speed_limit, handles_speed):
        self.speed_min = speed_min
        self.speed_max = speed_max
        self.model_speed_limit = model_speed_limit
        self.handles_speed = handles_speed


SUPERTONIC = _Caps(0.7, 3.0, 1.5, True)
PIPER = _Caps(0.5, 3.0, 1.0, False)


def _config(ffmpeg_ok: bool, *, with_caps: bool = True) -> dict:
    """A /api/config payload built the way app.py builds one."""
    out = {"ffmpeg": {"available": ffmpeg_ok,
                      "detail": "" if ffmpeg_ok else "ffmpeg was not found on this PC.",
                      "hint": "" if ffmpeg_ok else "Install ffmpeg, then press Check again."},
           "default_engine": "supertonic", "engines": []}
    for eng_id, caps in (("supertonic", SUPERTONIC), ("piper", PIPER)):
        lo, hi = app_module.speed_range_for(caps, ffmpeg_ok=ffmpeg_ok)
        row = {"id": eng_id, "label": eng_id.title(),
               "capabilities": {"speed_min": caps.speed_min,
                                "speed_max": caps.speed_max,
                                "model_speed_limit": caps.model_speed_limit,
                                "handles_speed": caps.handles_speed},
               "voices": [{"name": eng_id + ":V1"}]}
        if with_caps:
            row["speed_floor"], row["speed_cap"] = lo, hi
        row["engines_note"] = None
        out["engines"].append(row)
    return out


def _ask(tmp_path, cfg, voice):
    body = ("const cfg = %s;\n"
            "const r = speedRangeFor(cfg, %s);\n"
            "console.log(JSON.stringify({range: r, "
            "msg: speedCapMessage(cfg.ffmpeg, r)}));\n"
            % (json.dumps(cfg), json.dumps(voice)))
    return _run(body, tmp_path)


@requires_node
def test_the_block_is_marked_for_extraction():
    block = _block()
    for fn in ("speedRangeFor", "speedCapMessage"):
        assert "function %s(" % fn in block
    # The DOM half must stay OUT of the block, or node cannot run it.
    assert "document." not in block
    assert "$(" not in block


@requires_node
def test_a_healthy_pc_is_not_capped_and_says_nothing(tmp_path):
    out = _ask(tmp_path, _config(True), "supertonic:V1")
    assert out["range"]["hi"] == 3.0
    assert out["range"]["capped"] is False
    assert out["msg"] == ""


@requires_node
def test_without_ffmpeg_the_page_draws_the_servers_ceiling(tmp_path):
    out = _ask(tmp_path, _config(False), "supertonic:V1")
    assert out["range"] == {"lo": 0.7, "hi": 1.5, "engine": "Supertonic",
                            "capped": True, "locked": False}
    assert out["msg"].startswith("Speed is capped at 1.50x on this PC.")
    # The two parts a reader needs after the number: why, and what to do.
    assert "ffmpeg was not found" in out["msg"]
    assert "Check again" in out["msg"]


@requires_node
def test_an_ffmpeg_only_engine_reads_as_fixed_not_merely_capped(tmp_path):
    out = _ask(tmp_path, _config(False), "piper:V1")
    assert out["range"]["lo"] == 1.0 and out["range"]["hi"] == 1.0
    assert out["range"]["locked"] is True
    assert out["msg"].startswith("Speed is fixed at 1.00x for this voice")


@requires_node
def test_the_ceiling_follows_the_voice(tmp_path):
    cfg = _config(False)
    assert _ask(tmp_path, cfg, "supertonic:V1")["range"]["hi"] == 1.5
    assert _ask(tmp_path, cfg, "piper:V1")["range"]["hi"] == 1.0


@requires_node
def test_an_older_server_that_sends_no_ceiling_claims_none(tmp_path):
    """Silence is not a limit.

    A server too old to answer `speed_cap` has said nothing about this PC, and
    inventing a cap from its capability list would grey out a slider that may
    well work.
    """
    out = _ask(tmp_path, _config(False, with_caps=False), "supertonic:V1")
    assert out["range"]["hi"] == 3.0
    assert out["range"]["capped"] is False
    assert out["msg"] == ""


@requires_node
def test_a_voice_no_engine_claims_is_left_at_the_full_range(tmp_path):
    out = _ask(tmp_path, _config(False), "whoknows:V9")
    assert out["range"]["hi"] == 3.0
    assert out["msg"] == ""


@requires_node
def test_a_bare_voice_name_is_matched_by_its_voice_list(tmp_path):
    cfg = _config(False)
    cfg["engines"][0]["voices"] = [{"name": "supertonic:V1"}]
    out = _ask(tmp_path, cfg, "supertonic:V1")
    assert out["range"]["hi"] == 1.5


def test_the_notice_is_filled_with_textContent_never_innerHTML():
    """It carries a path and a server error string."""
    start = PAGE.index("function applySpeedCap()")
    end = PAGE.index("async function recheckFfmpeg()")
    body = PAGE[start:end]
    assert "textContent" in body
    # `.innerHTML` - the assignment, not the word in the comment above it.
    assert ".innerHTML" not in body


def test_both_speed_sliders_are_capped():
    """A ceiling on one tab is a ceiling the reader walks around on the other."""
    start = PAGE.index("function applySpeedCap()")
    end = PAGE.index("async function recheckFfmpeg()")
    body = PAGE[start:end]
    assert '"speed", "lspeed"' in body


def test_the_settings_row_carries_the_same_notice_and_repair():
    """One row builder, three doors - the drawer and the palette must say it too."""
    row = PAGE[PAGE.index('{ el: "speed", k: "speed"'):]
    row = row[:row.index("\n    { el: \"steps\"")]
    assert '"speedCapText"' in row
    assert 'only: "speedCapHint"' in row
    assert '"ffmpegRecheck"' in row
    # The download itself, not only the re-check: a drawer that can report the
    # cap but not lift it would send the reader back to the mouse.
    assert '"ffmpegGet"' in row
    assert '"ffmpegProgress"' in row

# --------------------------------------------------------------- the offer

def _offer(tmp_path, payload):
    body = "console.log(JSON.stringify(ffmpegOfferState(%s)));" % json.dumps(payload)
    return _run(body, tmp_path)


def _capped(**over):
    d = {"ffmpeg": {"available": False, "detail": "not found", "hint": "press it"},
         "can_download": True, "download_mb": 76, "models_busy": False,
         "install": {"state": "idle", "done": 0, "total": 0,
                     "fraction": 0.0, "error": ""}}
    d.update(over)
    return d


@requires_node
def test_a_working_ffmpeg_offers_nothing(tmp_path):
    out = _offer(tmp_path, _capped(ffmpeg={"available": True}))
    assert out["show"] is False


@requires_node
def test_the_button_names_the_size_before_anything_is_fetched(tmp_path):
    """The label IS the consent: nothing downloads until it is pressed."""
    out = _offer(tmp_path, _capped())
    assert out["label"] == "Download ffmpeg (76 MB)"
    assert out["disabled"] is False


@requires_node
def test_a_machine_that_cannot_fetch_is_not_shown_a_button(tmp_path):
    """A button the server would refuse makes the cap look permanent again."""
    out = _offer(tmp_path, _capped(can_download=False))
    assert out["show"] is False


@requires_node
def test_a_running_model_download_disables_it_and_says_why(tmp_path):
    out = _offer(tmp_path, _capped(models_busy=True))
    assert out["show"] is True and out["disabled"] is True
    assert "model download" in out["progress"]


@requires_node
def test_a_download_in_flight_shows_its_share(tmp_path):
    out = _offer(tmp_path, _capped(install={"state": "downloading",
                                            "fraction": 0.23, "done": 17_000_000}))
    assert out["label"] == "Downloading... 23%"
    assert out["progress"] == "17 MB of 76 MB"
    assert out["running"] is True


@requires_node
def test_the_checksum_pass_is_named_not_left_looking_stalled(tmp_path):
    """`verifying` moves no bytes; a byte counter there reads as a hang."""
    out = _offer(tmp_path, _capped(install={"state": "verifying", "fraction": 1.0}))
    assert "Checking" in out["progress"]
    assert out["running"] is True


@requires_node
def test_a_failure_says_what_failed_and_offers_another_go(tmp_path):
    out = _offer(tmp_path, _capped(install={"state": "failed",
                                            "error": "checksum mismatch"}))
    assert out["label"] == "Try again"
    assert out["error"] == "checksum mismatch"
    assert out["running"] is False


def test_the_offer_is_drawn_with_textContent():
    """It carries a server error message verbatim."""
    start = PAGE.index("function drawFfmpegOffer()")
    end = PAGE.index("async function recheckFfmpeg()")
    body = PAGE[start:end]
    assert "textContent" in body
    assert ".innerHTML" not in body


def test_the_poll_only_runs_while_something_moves():
    """A timer on a healthy PC is a timer nobody asked for."""
    start = PAGE.index("function adoptFfmpegState(d)")
    end = PAGE.index("async function pollFfmpeg()")
    assert "if (view.running) ffmpegPoll = setTimeout" in PAGE[start:end]
