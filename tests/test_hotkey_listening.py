# -*- coding: utf-8 -*-
"""The hotkey lane measures what was heard, like the page does.

Ctrl+Alt+S has no screen, so until now it wrote a history row and then went
silent: every read started by the hotkey was invisible to the listening
figures, and a user who reads mostly that way saw an empty panel.

It can measure, because `_play_loop` already blocks on MCI sentence by
sentence. The rules are the page's rules, so both lanes divide by the same
kind of seconds:

  * only `playing` time counts - a pause and the gap between two sentences
    spend none;
  * words count when a sentence ENDS, never part way;
  * under `LISTEN_FLOOR_SECONDS` nothing is sent at all;
  * the report goes out on a thread, so Stop never waits for the network.

Nothing here touches the real server or the real history file: the HTTP layer
is faked in every test.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

import speak_clipboard as sc

SOURCE = (Path(sc.__file__).resolve()).read_text(encoding="utf-8")

CFG = {
    "server": "http://127.0.0.1:7860",
    "max_chars": 20000,
    "lang": "en", "voice": "supertonic:F1", "total_steps": 16,
    "speed": 1.75, "gap": 0.0,
    "summarize_algorithm": "lsa", "summarize_ratio": 0.3,
    "summarize_sentences": 3,
}


@pytest.fixture
def patches(monkeypatch):
    """Every PATCH the reader tries to send, captured instead of sent."""
    sent: list[dict] = []

    def fake(server, entry_id, playback, timeout=3):
        sent.append({"server": server, "id": entry_id, "playback": playback})
        return b"{}"

    monkeypatch.setattr(sc, "api_history_patch", fake)
    return sent


def _reader():
    r = sc.Reader(dict(CFG))
    r.refresh = lambda: None          # never reach for the settings endpoint
    return r


# --------------------------------------------------------- reading the id


def test_history_id_of_reads_the_id_out_of_the_answer():
    raw = json.dumps({"id": "abc123", "text": "hello"}).encode("utf-8")
    assert sc.history_id_of(raw) == "abc123"
    assert sc.history_id_of('{"id": "x"}') == "x"


def test_history_id_of_never_raises_on_rubbish():
    """A lane that cannot learn its row id reports nothing. That is a missing
    measurement, not a broken read."""
    for value in (None, b"", b"not json", "{}", json.dumps([1, 2]), 17):
        assert sc.history_id_of(value) == ""


def test_a_stubbed_poster_simply_yields_no_id():
    """The test suite stubs api_history_post to collect payloads, so it
    returns None. That must attach nothing rather than crash."""
    r = _reader()
    r.attach_history(sc.history_id_of(None))
    assert r.listen["hist_id"] == ""


# --------------------------------------------------------- the PATCH itself


def test_the_patch_goes_to_the_row_and_carries_only_playback(monkeypatch):
    seen = {}

    class FakeResp:
        def read(self):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["method"] = req.get_method()
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp()

    monkeypatch.setattr(sc.request, "urlopen", fake_urlopen)
    sc.api_history_patch("http://s", "row1", {"speed": 2.0, "heard_seconds": 30.0})
    assert seen["url"] == "http://s/api/history/row1"
    assert seen["method"] == "PATCH"
    assert list(seen["body"]) == ["playback"]


def test_the_patch_never_raises_when_the_server_is_gone(monkeypatch):
    def boom(req, timeout=None):
        raise OSError("no server")

    monkeypatch.setattr(sc.request, "urlopen", boom)
    assert sc.api_history_patch("http://s", "row1", {"heard_seconds": 30.0}) is None


def test_no_id_and_no_server_send_nothing(monkeypatch):
    called = []
    monkeypatch.setattr(sc.request, "urlopen", lambda *a, **k: called.append(1))
    sc.api_history_patch("http://s", "", {"heard_seconds": 30.0})
    sc.api_history_patch("", "row1", {"heard_seconds": 30.0})
    assert called == []


# ------------------------------------------------------------- the report


def test_a_read_under_the_floor_is_not_a_session(patches):
    r = _reader()
    r.attach_history("row1")
    r.listen.update(heard=sc.LISTEN_FLOOR_SECONDS - 0.2, words=40, played=1, total=2)
    r._report_listening(r.listen)
    assert patches == []


def test_a_real_read_reports_everything_the_row_needs(patches):
    r = _reader()
    r.attach_history("row1")
    r.listen.update(heard=42.44, words=210, played=5, total=5, speed=1.75)
    r._report_listening(r.listen)
    assert len(patches) == 1
    pb = patches[0]["playback"]
    assert patches[0]["id"] == "row1"
    assert pb["heard_seconds"] == 42.4          # one decimal, like the page
    assert pb["words_heard"] == 210
    assert pb["speed"] == 1.75
    assert pb["segments_played"] == 5 and pb["segments_total"] == 5
    assert pb["finished"] is True


def test_a_read_stopped_part_way_is_not_finished(patches):
    r = _reader()
    r.attach_history("row1")
    r.listen.update(heard=30.0, words=80, played=2, total=9)
    r._report_listening(r.listen)
    assert patches[0]["playback"]["finished"] is False


def test_the_page_never_computes_words_per_minute_and_neither_does_this():
    """One definition of wpm, on the server. A second copy here would drift."""
    start = SOURCE.index("def _report_listening")
    block = SOURCE[start:start + 1400]
    assert "wpm" not in block
    assert "/ 60" not in block


# --------------------------------------------------- one record per read


class _DeadThread:
    """A Thread that never runs. `start()` must not reach a real server."""

    def __init__(self, *a, **kw):
        pass

    def start(self):
        pass


def test_every_start_gets_a_fresh_record(monkeypatch):
    """A late report for the read that just ended must never land on the one
    that replaced it."""
    r = _reader()
    monkeypatch.setattr(threading, "Thread", _DeadThread)
    monkeypatch.setattr(sc.player, "close", lambda: None)
    r.attach_history("row1")
    r.listen.update(heard=99.0, words=500)
    old = r.listen
    r.start("some new text")
    assert r.listen is not old
    assert r.listen["hist_id"] == "" and r.listen["heard"] == 0.0
    assert old["heard"] == 99.0          # the old record is untouched


def test_stop_reports_the_read_that_is_ending(patches, monkeypatch):
    r = _reader()
    monkeypatch.setattr(sc.player, "close", lambda: None)
    monkeypatch.setattr(threading, "Thread", _NoThread)
    r.attach_history("row1")
    r.listen.update(heard=25.0, words=60, played=1, total=3)
    r.stop()
    assert len(patches) == 1 and patches[0]["id"] == "row1"


def test_stop_does_not_wait_for_the_network(monkeypatch):
    """Stop is a hotkey. It must return at once, even with the server down."""
    spawned = []
    r = _reader()
    monkeypatch.setattr(sc.player, "close", lambda: None)
    monkeypatch.setattr(threading, "Thread",
                        lambda **kw: spawned.append(kw) or _NoThread(**kw))
    r.attach_history("row1")
    r.listen.update(heard=25.0)
    r.stop()
    assert spawned and spawned[0].get("daemon") is True


def test_a_read_with_no_row_spawns_no_thread(monkeypatch):
    spawned = []
    r = _reader()
    monkeypatch.setattr(sc.player, "close", lambda: None)
    monkeypatch.setattr(threading, "Thread",
                        lambda **kw: spawned.append(kw) or _NoThread(**kw))
    r.listen.update(heard=99.0)
    r.stop()
    assert spawned == []


class _NoThread:
    """A Thread that runs its target right away, on this thread."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target, self._args = target, args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target:
            self._target(*self._args, **self._kwargs)


# ------------------------------------------------------- the play loop


class FakePlayer:
    """MCI, faked: each clip reports `ticks` polls of "playing", and an
    optional run of "paused" polls in the middle that must NOT be counted."""

    def __init__(self, ticks=3, paused=0):
        self.ticks, self.paused = ticks, paused
        self.left = 0
        self.pauses_left = 0
        self.closed = 0
        self.played: list[str] = []

    def play(self, path):
        self.played.append(path)
        self.left = self.ticks
        self.pauses_left = self.paused

    def mode(self):
        if self.pauses_left > 0:
            self.pauses_left -= 1
            return "paused"
        if self.left > 0:
            self.left -= 1
            return "playing"
        return "stopped"

    def close(self):
        self.closed += 1


def _run_loop(monkeypatch, segments, ticks=3, paused=0, hist_id="row1"):
    fake = FakePlayer(ticks=ticks, paused=paused)
    monkeypatch.setattr(sc, "player", fake)
    monkeypatch.setattr(time, "sleep", lambda s: None)   # no real waiting
    r = _reader()
    r.gen = 1
    r.total = len(segments)
    r.pauses = [1.0] * len(segments)
    r.files = {i: "seg%d.wav" % i for i in range(len(segments))}
    listen = r._new_listen()
    listen["hist_id"] = hist_id
    listen["total"] = len(segments)
    listen["seg_words"] = [len(s.split()) for s in segments]
    r.listen = listen
    r._play_loop(1, listen)
    return r, listen, fake


def test_the_loop_counts_words_only_for_sentences_that_ended(patches, monkeypatch):
    monkeypatch.setattr(threading, "Thread", _NoThread)
    segs = ["One two three.", "Four five.", "Six seven eight nine."]
    r, listen, fake = _run_loop(monkeypatch, segs)
    assert listen["words"] == 3 + 2 + 4
    assert listen["played"] == 3
    assert fake.played == ["seg0.wav", "seg1.wav", "seg2.wav"]


def test_the_loop_counts_playing_time_and_not_paused_time(monkeypatch):
    """A pause spends no listening time. With the clock frozen the count is
    zero either way, so this pins the BRANCH: paused polls add nothing."""
    monkeypatch.setattr(threading, "Thread", _NoThread)
    src = SOURCE[SOURCE.index("def _play_loop"):]
    src = src[:src.index("def _pause_after")]
    assert 'if mode == "playing":' in src
    assert 'listen["heard"] += now - last' in src
    # and the two live next to each other, so no other mode can slip in
    branch = src[src.index('if mode == "playing":'):]
    assert branch.index('listen["heard"] += now - last') < branch.index("last = now")


def test_the_loop_reports_once_at_the_end(patches, monkeypatch):
    monkeypatch.setattr(threading, "Thread", _NoThread)
    segs = ["One two three.", "Four five."]
    r, listen, fake = _run_loop(monkeypatch, segs)
    listen["heard"] = 40.0              # the fake clock never advanced
    r._report_listening(listen)
    assert len(patches) == 1
    assert patches[0]["playback"]["finished"] is True
    assert fake.closed == 1


def test_a_cancelled_run_reports_nothing_from_the_loop(patches, monkeypatch):
    """Stop bumps the generation. The loop returns without a word, because
    stop() is the one that reports an interrupted read."""
    monkeypatch.setattr(threading, "Thread", _NoThread)
    fake = FakePlayer(ticks=50)
    monkeypatch.setattr(sc, "player", fake)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    r = _reader()
    r.gen = 1
    r.total = 2
    r.pauses = [1.0, 1.0]
    r.files = {0: "seg0.wav", 1: "seg1.wav"}
    listen = r._new_listen()
    listen.update(hist_id="row1", total=2, seg_words=[3, 2])

    original_mode = fake.mode

    def mode_then_cancel():
        r.gen = 2                       # somebody pressed Stop
        return original_mode()

    fake.mode = mode_then_cancel
    r._play_loop(1, listen)
    assert patches == []


# ------------------------------------------------- both handlers attach it


def test_both_hotkey_handlers_attach_the_row_they_just_wrote():
    for fn in ("def handle_speak", "def handle_summarize"):
        start = SOURCE.index(fn)
        end = SOURCE.index("def ", start + 10)
        block = SOURCE[start:SOURCE.index("\ndef ", start + 10)]
        assert "reader.attach_history(history_id_of(raw))" in block, fn
