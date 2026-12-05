"""The hotkey lane's ease-in is baked into the samples, not asked of the server.

`CLAUDE.md` used to say this lane steps "one speed per sentence", because MCI
plays a file at the speed it was made. `stretch.py` removes that limit: the
clip is fetched at the reader's plain target speed and the opening is slowed
down inside it, so the rate moves every ~12 ms and the first sentence has no
audible step.

Everything here is about the two halves of that not fighting each other:

* while baking, `ramp_elapsed` must NOT be sent, or the server ramps a clip
  this lane is about to ramp again;
* outside the ramp window nothing may be touched at all, so the rest of a
  read stays byte for byte what it was;
* every way the bake can fail must land back on the OLD behaviour - the
  server's per-sentence step - and never on a sentence that is not spoken.

No server, no audio device. The clips are made here with `wave`.
"""
from __future__ import annotations

import io
import math
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ramp                                            # noqa: E402
import speak_clipboard as sc                           # noqa: E402

np = pytest.importorskip("numpy")

SR = 44100
LIVE = {"speed": 2.0, "ramp_enabled": True,
        "ramp_threshold": 1.3, "ramp_seconds": 8.0}


def clip(seconds: float, sr: int = SR, channels: int = 1, width: int = 2) -> bytes:
    """A voice-like mono clip: a fundamental plus one harmonic.

    Silence would let the WSOLA search match anywhere, which is not the
    signal the real lane hands it.
    """
    t = np.arange(int(sr * seconds)) / sr
    x = 0.4 * np.sin(2 * math.pi * 180 * t) + 0.2 * np.sin(2 * math.pi * 360 * t)
    pcm = (x * 32767).astype("<i2")
    if channels == 2:
        pcm = np.repeat(pcm, 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes() if width == 2 else pcm.astype("<i4").tobytes())
    return buf.getvalue()


def seconds_of(audio: bytes) -> float:
    with wave.open(io.BytesIO(audio), "rb") as w:
        return w.getnframes() / float(w.getframerate())


# --------------------------------------------------------------------------
# the window: when is there anything to ease in at all
# --------------------------------------------------------------------------

def test_wants_bake_inside_the_window():
    assert sc._wants_bake(0.0, LIVE) is True
    assert sc._wants_bake(7.9, LIVE) is True


def test_wants_bake_says_no_once_the_ramp_is_over():
    """Past `ramp_seconds` the speed IS the target, so there is nothing to
    bake and the rest of the read must cost nothing."""
    assert sc._wants_bake(8.0, LIVE) is False
    assert sc._wants_bake(80.0, LIVE) is False


def test_wants_bake_says_no_at_or_below_the_threshold():
    """The threshold is also the opening speed (ramp.py), so a reader asking
    for 1.3x or less is already at their speed on the first word."""
    assert sc._wants_bake(0.0, dict(LIVE, speed=1.3)) is False
    assert sc._wants_bake(0.0, dict(LIVE, speed=1.0)) is False


def test_wants_bake_obeys_the_off_switch():
    assert sc._wants_bake(0.0, dict(LIVE, ramp_enabled=False)) is False


def test_wants_bake_survives_junk_settings():
    """`live` comes off the wire from /api/settings. A bad value must fall
    back to the default, never raise inside the synth loop."""
    assert sc._wants_bake(0.0, dict(LIVE, ramp_seconds="soon")) is True
    assert sc._wants_bake(0.0, dict(LIVE, speed=None)) is False   # 1.0 default
    assert sc._wants_bake(0.0, dict(LIVE, ramp_threshold=[])) is True


def test_wants_bake_says_no_without_a_stretcher(monkeypatch):
    """No numpy, no bake - and the caller then sends `ramp_elapsed`, so the
    reader keeps the per-sentence step it has always had."""
    monkeypatch.setattr(sc, "_stretcher", lambda: None)
    assert sc._wants_bake(0.0, LIVE) is False


# --------------------------------------------------------------------------
# the bake itself
# --------------------------------------------------------------------------

def test_the_opening_comes_out_longer():
    """Slower speech takes more time to say the same words."""
    src = clip(3.0)
    out = sc._bake_ramp(src, 0.0, LIVE)
    assert seconds_of(out) > seconds_of(src) * 1.1


def test_the_length_matches_the_curve():
    """The bake must ride `ramp.py`, not a curve of its own.

    Integrating the slow-down factor until the whole input is consumed says
    how long the baked clip has to be. WSOLA works a frame at a time, so 3%
    is the quantisation, not slack for a different shape.
    """
    src = clip(3.0)
    out = sc._bake_ramp(src, 0.0, LIVE)

    t, used, dt = 0.0, 0.0, 1e-4
    while used < 3.0:
        used += ramp.speed_at(2.0, t, 1.3, 8.0, step=0) / 2.0 * dt
        t += dt
    assert seconds_of(out) == pytest.approx(t, rel=0.03)


def test_the_clock_carries_across_sentences():
    """`elapsed` is seconds of the READ already heard, so a sentence six
    seconds in is barely slowed while the first one is slowed a lot. A bake
    that restarted the curve every sentence would stretch them equally."""
    src = clip(3.0)
    first = seconds_of(sc._bake_ramp(src, 0.0, LIVE))
    later = seconds_of(sc._bake_ramp(src, 6.0, LIVE))
    assert first > seconds_of(src) * 1.15        # the opening is really slowed
    assert later == pytest.approx(seconds_of(src), rel=0.05)   # almost nothing left
    assert first > later


def test_the_bake_keeps_the_whole_tail():
    """`stretch()` pads the input so its loop runs to the true end. It used to
    stop a frame and a search window short, losing ~28 ms off every baked
    clip - the soft end of the last word. This pins that nothing is lost.
    """
    src = clip(3.0)
    lost = seconds_of(src) - seconds_of(sc._bake_ramp(src, 7.99, LIVE))
    assert abs(lost) < 0.03


def test_past_the_ramp_the_bytes_are_untouched():
    """Not "equal" - the SAME object. Re-encoding a clip the ramp has no
    opinion about would put a lossy pass on the whole rest of the read."""
    src = clip(3.0)
    assert sc._bake_ramp(src, 20.0, LIVE) is src
    assert sc._bake_ramp(src, 0.0, dict(LIVE, ramp_enabled=False)) is src


def test_a_clip_it_cannot_read_is_handed_back():
    """A sentence at the wrong speed beats a sentence not spoken."""
    assert sc._bake_ramp(b"not a wav at all", 0.0, LIVE) == b"not a wav at all"


def test_stereo_and_wide_samples_are_left_alone():
    """Every engine here is 16-bit mono. Anything else is not ours to rewrite."""
    assert sc._bake_ramp(clip(2.0, channels=2), 0.0, LIVE) is not None
    stereo = clip(2.0, channels=2)
    assert sc._bake_ramp(stereo, 0.0, LIVE) == stereo


def test_a_clip_too_short_for_one_hop_is_left_alone():
    """Under a frame plus its search window the stretcher returns nothing."""
    tiny = clip(0.01)
    assert sc._bake_ramp(tiny, 0.0, LIVE) == tiny


def test_a_stretcher_that_raises_never_stops_the_read(monkeypatch):
    class Boom:
        FRAME, SEARCH, HOP_SYN = 1024, 192, 512

        @staticmethod
        def stretch(*_a, **_k):
            raise RuntimeError("no")

    monkeypatch.setattr(sc, "_stretcher", lambda: (np, Boom))
    src = clip(2.0)
    assert sc._bake_ramp(src, 0.0, LIVE) == src


def test_the_baked_clip_is_still_playable_pcm():
    """MCI opens the file the loop writes, so the header has to survive."""
    out = sc._bake_ramp(clip(2.0), 0.0, LIVE)
    with wave.open(io.BytesIO(out), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, SR)
        assert w.getnframes() > 0


# --------------------------------------------------------------------------
# the synth loop: the server must not ramp a clip we are about to ramp
# --------------------------------------------------------------------------

def _reader(**over) -> sc.Reader:
    cfg = {"server": "http://127.0.0.1:7860", "lang": "en", "voice": "F1",
           "total_steps": 8, "speed": 2.0, "gap": 0.4,
           "summarize_algorithm": "lsa", "summarize_ratio": 0.2,
           "summarize_sentences": 3}
    r = sc.Reader(cfg)
    r.live.update(LIVE)
    r.live.update(over)
    r.pinned = dict(r.live)          # hold it against refresh()
    return r


def _drive(r: sc.Reader, monkeypatch, audio: bytes, segments: list[str]):
    """Run `_synth_loop` and report the `ramp_elapsed` sent per sentence."""
    sent: list[float | None] = []

    def fake_api_speak(server, segment, live, ramp_elapsed=None):
        sent.append(ramp_elapsed)
        return audio

    monkeypatch.setattr(sc, "api_speak", fake_api_speak)
    monkeypatch.setattr(sc, "api_settings", lambda _s: {})
    r.total = len(segments)
    # `_synth_loop` waits when it runs LOOKAHEAD sentences ahead of the ear.
    # Nothing plays here, so the ear never moves and the loop would block.
    r.at = len(segments)
    r._synth_loop(r.gen, segments, ["en"] * len(segments))
    return sent


def test_baking_sends_no_ramp_elapsed(monkeypatch):
    """The whole double-ramp guard. `ramp_elapsed` set AND a local bake would
    slow the opening twice."""
    r = _reader()
    sent = _drive(r, monkeypatch, clip(1.5), ["One.", "Two."])
    assert sent == [None, None]


def test_not_baking_still_sends_the_clock(monkeypatch):
    """Ramp off is the old lane exactly: the server decides, per sentence."""
    r = _reader(ramp_enabled=False)
    sent = _drive(r, monkeypatch, clip(1.5), ["One.", "Two."])
    assert sent == [0.0, pytest.approx(1.5, abs=0.05)]


def test_the_loop_falls_back_to_the_server_without_a_stretcher(monkeypatch):
    monkeypatch.setattr(sc, "_stretcher", lambda: None)
    r = _reader()
    sent = _drive(r, monkeypatch, clip(1.5), ["One.", "Two."])
    assert sent == [0.0, pytest.approx(1.5, abs=0.05)]


def test_the_clock_counts_the_baked_length(monkeypatch):
    """`ramp_acc` is seconds the ear will HEAR. A baked clip is longer than
    the one the server sent, so measuring the request would run the ramp
    clock fast and end the ease-in early."""
    r = _reader()
    _drive(r, monkeypatch, clip(1.5), ["One."])
    assert r.ramp_acc > 1.5 * 1.1


def test_the_loop_switches_off_baking_once_the_ramp_ends(monkeypatch):
    """Five sentences take the read past `ramp_seconds`, and the later ones
    must go back to the plain path - which here means a real `ramp_elapsed`
    the server will decline to act on."""
    r = _reader(ramp_seconds=2.0)
    sent = _drive(r, monkeypatch, clip(1.5), ["a.", "b.", "c.", "d."])
    assert sent[0] is None                     # inside the window
    assert sent[-1] is not None                # past it


def test_a_setting_flip_mid_request_cannot_disagree_with_its_own_decision(monkeypatch):
    """`_hold()` calls `refresh()` on the `_work` thread while THIS sentence's
    `api_speak()` is in flight on the synth thread, and could flip
    `ramp_enabled` in between. The pre-request decision already told the
    server whether to ramp (`ramp_elapsed=None` because this lane will bake);
    the post-response bake must honour that same decision, not re-read
    `self.live` and find something else."""
    r = _reader()

    def fake_api_speak(server, segment, live, ramp_elapsed=None):
        assert ramp_elapsed is None, "decided to bake, so the server must not ramp too"
        # Stands in for the other thread's refresh() landing mid-flight.
        r.live["ramp_enabled"] = False
        return clip(1.5)

    monkeypatch.setattr(sc, "api_speak", fake_api_speak)
    monkeypatch.setattr(sc, "api_settings", lambda _s: {})
    r.total = 1
    r.at = 1
    r._synth_loop(r.gen, ["One."], ["en"])
    # The bake still ran on the decision made before the request, not on the
    # flipped value the response found waiting in `self.live`.
    assert r.ramp_acc > 1.5 * 1.1


# --------------------------------------------------------------------------
# the synth thread must never die quietly
# --------------------------------------------------------------------------

def test_a_deleted_temp_folder_is_made_again(monkeypatch):
    """The folder is made at start-up. A temp clean-up that deleted it later
    made the first `write_bytes` raise, the synth thread died without a word
    (pythonw has no stderr), and the card sat on screen with no sound."""
    import shutil
    shutil.rmtree(sc.TEMP_DIR)
    r = _reader(ramp_enabled=False)
    _drive(r, monkeypatch, clip(0.5), ["One."])
    assert r.files[0] and Path(r.files[0]).exists()


def test_an_unexpected_failure_marks_the_sentence_failed(monkeypatch):
    """Anything the loop does not expect must still fill `files[i]`, or the
    player waits for that sentence forever."""
    def boom(server, segment, live, ramp_elapsed=None):
        raise RuntimeError("not a ServerError")

    monkeypatch.setattr(sc, "api_speak", boom)
    monkeypatch.setattr(sc, "api_settings", lambda _s: {})
    r = _reader(ramp_enabled=False)
    r.total, r.at = 2, 2
    r._synth_loop(r.gen, ["One.", "Two."], ["en", "en"])
    assert r.files == {0: "", 1: ""}
