# -*- coding: utf-8 -*-
"""The hotkey lane reports where it is, so a browser extension can highlight
the spoken sentence and word inside the live page.

`speak_clipboard.post_now_playing` is the seam: it posts `start` (once the
segment list is known), `segment` (as each sentence begins to play) and
`stop` (on Stop, and when the last sentence finishes) - never blocking the
reading thread and never letting a dead server, or a broken poster, change
anything about the audio.

Nothing here touches the real server, and nothing here touches
pronunciation.json, clipboard.json, mixes.json, profiles.json or
history.jsonl: `_reader()` builds a plain in-memory config, and every
network call (`api_segments`, `api_speak`, `post_now_playing`) is faked.
"""

from __future__ import annotations

import io
import threading
import time
import wave

import pytest

import speak_clipboard as sc

CFG = {
    "server": "http://127.0.0.1:7860",
    "max_chars": 20000,
    "lang": "en", "voice": "supertonic:F1", "total_steps": 16,
    "speed": 1.0, "gap": 0.0,
    "summarize_algorithm": "lsa", "summarize_ratio": 0.3,
    "summarize_sentences": 3,
    "overlay_enabled": False,        # no real window in this test suite
}


def _reader(**over):
    cfg = dict(CFG)
    cfg.update(over)
    r = sc.Reader(cfg)
    r.refresh = lambda: None         # never reach for the settings endpoint
    return r


class _NoThread:
    """A Thread that runs its target right away, on this thread - the same
    stand-in `test_hotkey_listening.py` uses to keep a whole pipeline
    synchronous and off the network."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target, self._args = target, args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target:
            self._target(*self._args, **self._kwargs)


class FakePlayer:
    """MCI, faked: each clip reports `ticks` polls of "playing"."""

    def __init__(self, ticks=1):
        self.ticks = ticks
        self.left = 0
        self.played: list[str] = []

    def play(self, path):
        self.played.append(path)
        self.left = self.ticks

    def mode(self):
        if self.left > 0:
            self.left -= 1
            return "playing"
        return "stopped"

    def where(self):
        return 0, 0

    def close(self):
        pass


def _tiny_wav_bytes(seconds: float = 0.5, rate: int = 8000) -> bytes:
    """A real, tiny WAV clip - so `_wav_seconds` (what `duration` is read
    from) measures something real instead of failing silently to 0.0."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _drive_a_short_read(monkeypatch, posted: list[dict], segments=("One.", "Two.")):
    """Run `_work` end to end - `api_segments`, `api_speak` and the player
    faked, `post_now_playing` captured - and return the reader."""
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    monkeypatch.setattr(
        sc, "api_segments",
        lambda server, text, lang: (list(segments), [0.0] * len(segments),
                                    ["en"] * len(segments), list(segments)))
    monkeypatch.setattr(sc, "api_speak", lambda *a, **kw: _tiny_wav_bytes())
    monkeypatch.setattr(sc, "player", FakePlayer(ticks=1))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    r = _reader()
    r.gen = 1
    r.np_session = "sess-a"           # `start()` would mint this; set directly
    r._work(1, "hello there")
    return r


# --------------------------------------------------------------- the switch


def test_the_environment_switch_posts_nothing_and_starts_no_thread(monkeypatch):
    monkeypatch.setenv("SUPERTONIC_NO_NOWPLAYING", "1")
    spawned = []
    monkeypatch.setattr(threading, "Thread",
                        lambda **kw: spawned.append(kw) or _NoThread(**kw))
    sc.post_now_playing({"event": "start", "session": "x"})
    assert spawned == []


def test_a_full_read_posts_nothing_with_the_switch_on(monkeypatch):
    monkeypatch.setenv("SUPERTONIC_NO_NOWPLAYING", "1")
    posted: list[dict] = []
    # `post_now_playing` itself is the real one here - the switch inside it
    # is what must do the work, not the test double.
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(
        sc, "api_segments",
        lambda server, text, lang: (["Hi."], [0.0], ["en"], ["Hi."]))
    monkeypatch.setattr(sc, "api_speak", lambda *a, **kw: _tiny_wav_bytes())
    monkeypatch.setattr(sc, "player", FakePlayer(ticks=1))
    monkeypatch.setattr(time, "sleep", lambda s: None)

    spawned = []
    real_thread = threading.Thread

    def spy_thread(target=None, args=(), kwargs=None, daemon=None):
        if target is sc._post_now_playing_sync:
            spawned.append(target)
        return _NoThread(target=target, args=args, kwargs=kwargs, daemon=daemon)

    monkeypatch.setattr(threading, "Thread", spy_thread)
    r = _reader()
    r.gen = 1
    r.np_session = "sess-a"
    r._work(1, "hello")
    assert spawned == []


# ------------------------------------------------------- the three events


def test_the_three_events_are_posted_in_order(monkeypatch):
    posted: list[dict] = []
    r = _drive_a_short_read(monkeypatch, posted, segments=("One.", "Two."))
    kinds = [p["event"] for p in posted]
    assert kinds == ["start", "segment", "segment", "stop"]
    assert all(p["session"] == "sess-a" for p in posted)

    start = posted[0]
    assert start["segments"] == ["One.", "Two."]
    assert start["display"] == ["One.", "Two."]

    seg0, seg1 = posted[1], posted[2]
    assert seg0["index"] == 0 and seg1["index"] == 1
    assert seg0["words"] == ["One."] and seg1["words"] == ["Two."]
    assert seg0["duration"] > 0.0             # the tiny wav, really measured
    assert isinstance(seg0["at"], float)


def test_display_is_empty_when_absent_or_the_wrong_length(monkeypatch):
    posted: list[dict] = []
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    # only one display entry for two spoken sentences: misaligned, so `[]`.
    monkeypatch.setattr(
        sc, "api_segments",
        lambda server, text, lang: (["One.", "Two."], [0.0, 0.0],
                                    ["en", "en"], ["One."]))
    monkeypatch.setattr(sc, "api_speak", lambda *a, **kw: _tiny_wav_bytes())
    monkeypatch.setattr(sc, "player", FakePlayer(ticks=1))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    r = _reader()
    r.gen = 1
    r.np_session = "sess-b"
    r._work(1, "hello there")
    start = next(p for p in posted if p["event"] == "start")
    assert start["display"] == []


# --------------------------------------------------- session, old and new


def test_a_stale_thread_carries_the_old_session_not_the_new_one(monkeypatch):
    """A `_play_loop` still finishing an old read must never pick up the
    session a newer `start()` has since minted - the whole point of
    capturing it once, on `listen`, the way `self.listen` already is."""
    posted: list[dict] = []
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    monkeypatch.setattr(sc, "player", FakePlayer(ticks=1))
    monkeypatch.setattr(time, "sleep", lambda s: None)

    r = _reader()
    r.gen = 1
    r.total = 1
    r.pauses = [0.0]
    r.files = {0: "seg0.wav"}
    old_listen = r._new_listen()
    old_listen.update(np_session="old-session", segments=["Hi."],
                      total=1, seg_words=[1])

    # Meanwhile a brand-new read starts and mints a fresh session - the
    # stale `_play_loop` call below still runs with gen == 1, exactly like
    # a thread that had already begun the sentence it is playing.
    r.np_session = "new-session"

    r._play_loop(1, old_listen, None)

    sessions = {p["session"] for p in posted}
    assert sessions == {"old-session"}
    assert "new-session" not in sessions
    assert [p["event"] for p in posted] == ["segment", "stop"]


def test_a_fresh_start_carries_its_own_new_session(monkeypatch):
    posted: list[dict] = []
    r = _drive_a_short_read(monkeypatch, posted, segments=("Solo.",))
    assert posted and all(p["session"] == "sess-a" for p in posted)


# --------------------------------------------------- a broken poster never breaks a read


def test_a_poster_that_raises_never_reaches_the_reader(monkeypatch):
    def boom(payload):
        raise RuntimeError("network is on fire")

    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", boom)
    monkeypatch.setattr(
        sc, "api_segments",
        lambda server, text, lang: (["One.", "Two."], [0.0, 0.0],
                                    ["en", "en"], ["One.", "Two."]))
    monkeypatch.setattr(sc, "api_speak", lambda *a, **kw: _tiny_wav_bytes())
    monkeypatch.setattr(sc, "player", FakePlayer(ticks=1))
    monkeypatch.setattr(time, "sleep", lambda s: None)

    r = _reader()
    r.gen = 1
    r.np_session = "sess-c"
    r._work(1, "hello there")             # must not raise
    assert r.files.get(0) and r.files.get(1)   # the read still ran to completion

    # Stop must also survive a broken poster.
    r.np_session = "sess-d"
    r.stop()


# --------------------------------------------------------- toggle_pause
#
# The hotkey pump's Ctrl+Alt+P calls `toggle_pause()` straight from
# `GetMessageW` in `main()` - it must answer instantly, so the post to a
# possible extension has to be the same fire-and-forget shape as `stop()`'s:
# through `_post_now_playing_safe`, never inline, never blocking.


class FakeModePlayer:
    """A minimal player double whose `mode()` is set directly - drives all
    three of `toggle_pause`'s branches without a real MCI device."""

    def __init__(self, mode="playing"):
        self._mode = mode

    def mode(self):
        return self._mode

    def pause(self):
        self._mode = "paused"

    def resume(self):
        self._mode = "playing"


def test_toggle_pause_playing_to_paused_posts_pause(monkeypatch):
    posted: list[dict] = []
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    monkeypatch.setattr(sc, "player", FakeModePlayer(mode="playing"))
    r = _reader()
    r.np_session = "sess-p"
    r.paused = False
    r.toggle_pause()
    assert r.paused is True
    assert _no_at(posted) == [{"event": "pause", "session": "sess-p"}]


def test_toggle_pause_paused_to_playing_posts_resume(monkeypatch):
    posted: list[dict] = []
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    monkeypatch.setattr(sc, "player", FakeModePlayer(mode="paused"))
    r = _reader()
    r.np_session = "sess-p"
    r.paused = True
    r.toggle_pause()
    assert r.paused is False
    assert _no_at(posted) == [{"event": "resume", "session": "sess-p"}]


def test_toggle_pause_between_sentences_announces_the_flip(monkeypatch):
    """`mode()` answers neither "playing" nor "paused" - caught in the gap
    between sentences - and `toggle_pause` must still announce whichever
    way `self.paused` just flipped."""
    posted: list[dict] = []
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    monkeypatch.setattr(sc, "player", FakeModePlayer(mode="stopped"))

    r = _reader()
    r.np_session = "sess-g"
    r.paused = False
    r.toggle_pause()
    assert r.paused is True
    assert _no_at(posted) == [{"event": "pause", "session": "sess-g"}]

    r.toggle_pause()
    assert r.paused is False
    assert _no_at(posted[-1]) == {"event": "resume", "session": "sess-g"}


def test_toggle_pause_posts_nothing_without_a_session(monkeypatch):
    posted: list[dict] = []
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    monkeypatch.setattr(sc, "player", FakeModePlayer(mode="playing"))
    r = _reader()
    r.np_session = ""
    r.paused = False
    r.toggle_pause()
    assert r.paused is True          # the audio still pauses
    assert posted == []


def _no_at(posted):
    """The posts with the `at` stamp removed, after checking it is a time."""
    items = [posted] if isinstance(posted, dict) else posted
    out = []
    for p in items:
        p = dict(p)
        assert isinstance(p.pop("at"), float)
        out.append(p)
    return out[0] if isinstance(posted, dict) else out


def test_toggle_pause_with_the_switch_posts_nothing(monkeypatch):
    monkeypatch.setenv("SUPERTONIC_NO_NOWPLAYING", "1")
    spawned = []
    monkeypatch.setattr(threading, "Thread",
                        lambda **kw: spawned.append(kw) or _NoThread(**kw))
    monkeypatch.setattr(sc, "player", FakeModePlayer(mode="playing"))
    r = _reader()
    r.np_session = "sess-s"
    r.paused = False
    r.toggle_pause()
    assert spawned == []


def test_toggle_pause_poster_that_raises_never_stops_the_pause(monkeypatch):
    def boom(payload):
        raise RuntimeError("network is on fire")

    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", boom)
    monkeypatch.setattr(sc, "player", FakeModePlayer(mode="playing"))
    r = _reader()
    r.np_session = "sess-b"
    r.paused = False
    r.toggle_pause()                 # must not raise
    assert r.paused is True          # the audio still pauses despite the broken poster
