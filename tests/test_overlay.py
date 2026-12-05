"""The hotkey reading card (`overlay.py`), and the promise that off is free.

Three things are pinned here, and the third is the one that was asked for:

1. the maths of the word cursor - the same uniform split the browser makes in
   fast mode, so no server timing row is ever needed for it;
2. the card never reaches Tk on its own: importing this module opens no
   window, and no test here may ever draw one;
3. **switching the card off restores today's behaviour exactly.** No window,
   no thread, no clip polling - and, most of all, `timings: False` still goes
   out on `/api/segments` and on `/api/speak` in every mode. The hotkey lane
   has never paid for word rows and it still does not, whether the card is on
   or off.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import types

import pytest

import overlay
import speak_clipboard as sc

CFG = {
    "server": "http://127.0.0.1:7860",
    "lang": "en", "voice": "F1", "total_steps": 8, "speed": 1.8, "gap": 0.3,
    "max_chars": 5000,
    "summarize_algorithm": "lsa", "summarize_ratio": 0.3,
    "summarize_sentences": 3,
    "overlay_enabled": True,
}


def _reader(**over):
    cfg = dict(CFG)
    cfg.update(over)
    r = sc.Reader(cfg)
    r.refresh = lambda: None            # never reach for the settings endpoint
    return r


# ------------------------------------------------------- the word cursor


def test_the_cursor_is_the_same_uniform_split_the_browser_makes():
    # pipeEstimateTimings: step = duration / words. Word i therefore owns
    # [i/n, (i+1)/n) of the clip, and this must agree with it exactly.
    n = 5
    for i in range(n):
        assert overlay.word_at(n, i / n) == i
        assert overlay.word_at(n, (i + 0.5) / n) == i


def test_the_cursor_is_clamped_at_both_ends():
    # MCI reports a position past the end for a few ms after a clip finishes.
    assert overlay.word_at(4, 1.0) == 3
    assert overlay.word_at(4, 2.5) == 3
    assert overlay.word_at(4, -1.0) == 0


def test_a_sentence_with_no_words_has_no_cursor():
    assert overlay.word_at(0, 0.5) == -1
    assert overlay.word_at(-3, 0.5) == -1


def test_rubbish_gives_the_first_word_and_never_an_exception():
    assert overlay.word_at(4, None) == 0
    assert overlay.word_at(4, "x") == 0


def test_the_head_line_says_the_speed_without_trailing_zeros():
    assert overlay.head_line(1.75) == "Reading  ·  1.75x"
    assert overlay.head_line(2.0) == "Reading  ·  2x"
    assert overlay.head_line(None) == "Reading  ·  1x"


# ------------------------------------------------- nothing starts by itself


def test_importing_the_module_opens_no_window_and_starts_no_thread():
    assert overlay.CARD._thread is None
    assert not any(t.name == "overlay" for t in threading.enumerate())


def test_a_cursor_before_any_show_starts_nothing():
    card = overlay.Overlay()
    card.at(0, 0.5)
    card.hide()
    assert card._thread is None
    assert card._q.empty()


def test_the_environment_switch_makes_every_call_a_no_op(monkeypatch):
    monkeypatch.setenv("SUPERTONIC_NO_OVERLAY", "1")
    card = overlay.Overlay()
    card.show(["one two"], highlight=True, speed=1.0)
    card.at(0, 0.5)
    card.hide()
    assert card._thread is None
    assert card._q.empty()


def test_one_failure_kills_the_card_for_good_and_never_the_read(monkeypatch):
    card = overlay.Overlay()
    monkeypatch.setattr(card, "_ensure", lambda: (_ for _ in ()).throw(RuntimeError("no display")))
    card.show(["one two"])              # must not raise
    assert card._dead is True
    card.show(["three"])                # and must not try again
    assert card._q.empty()


def test_a_bad_value_from_the_caller_never_raises_out_of_show(monkeypatch):
    """The payload used to be built in show() itself, before `_post`'s
    try/except - so a non-numeric speed raised straight out of show() and
    into the reading thread instead of landing on "no card" like every
    other failure here."""
    card = overlay.Overlay()
    monkeypatch.setattr(card, "_ensure", lambda: None)   # no real thread
    card.show(["one two"], speed="not-a-number")         # must not raise
    assert card._dead is True
    assert card._q.empty()


# --------------------------------------------- the card must not fall behind
#
# The bug this guards: the reading loop posts a position every 80 ms, and the
# card applied every one of them in turn. Each repaint cost a MEDIAN of 185 ms
# at the size a clipboard read really is, so the queue grew for ever and the
# card read as stuck on the first word while the voice carried on. A pause let
# it catch up a little, which is exactly what was reported.


class _FakeCard:
    """Enough of `_Card` to run `_drain` against, with no Tk anywhere."""

    def __init__(self, items):
        self.q = queue.Queue()
        for item in items:
            self.q.put(item)
        self.root = types.SimpleNamespace(after=lambda *a, **k: None)
        self.ats: list[tuple] = []
        self.shows: list[tuple] = []
        self.hides = 0
        self._drain = lambda: None   # what the real one reschedules

    def _at(self, seg, frac):
        self.ats.append((seg, frac))

    def _show(self, *a):
        self.shows.append(a)

    def _hide(self):
        self.hides += 1


def test_only_the_newest_position_is_drawn():
    f = _FakeCard([("at", (0, 0.1)), ("at", (0, 0.5)), ("at", (1, 0.25))])
    overlay._Card._drain(f)
    assert f.ats == [(1, 0.25)]      # not three moves, one


def test_a_stale_position_is_dropped_when_a_new_read_starts():
    f = _FakeCard([("at", (7, 0.9)), ("show", (["one two"], True, 1.0))])
    overlay._Card._drain(f)
    assert f.shows and f.ats == []   # the old read's cursor never lands


def test_a_stale_position_is_dropped_when_the_card_is_hidden():
    f = _FakeCard([("at", (3, 0.4)), ("hide", None)])
    overlay._Card._drain(f)
    assert f.hides == 1 and f.ats == []


def test_the_drain_always_asks_to_be_called_again():
    calls = []
    f = _FakeCard([])
    f.root = types.SimpleNamespace(after=lambda *a, **k: calls.append(a))
    overlay._Card._drain(f)
    assert calls and calls[0][0] == overlay.TICK_MS


def test_a_stalled_card_stops_being_told_instead_of_queueing_a_minute():
    card = overlay.Overlay()
    card._thread = threading.current_thread()     # pretend it is up
    for _ in range(overlay.QUEUE_CAP + 50):
        card.at(0, 0.5)
    assert card._q.qsize() <= overlay.QUEUE_CAP + 1


# --------------------------------------- a stale fade must not hide a new read
#
# The bug: `_hide()`'s fade-out and the NEXT `_show()`'s fade-in are two
# independent `root.after` chains on the same window, and nothing stopped the
# old one from finishing after the new one started. `_FakeCard` above cannot
# exercise this - its `root.after` is a no-op, so no chain ever really runs.
# This fake actually queues the callbacks, so a hide-then-show can interleave
# exactly as the real Tk timer would deliver it.


class _FadeRoot:
    def __init__(self):
        self.scheduled: list[tuple] = []
        self.withdrawn = 0

    def attributes(self, name, value):
        pass

    def after(self, delay, func, *args):
        self.scheduled.append((func, args))

    def deiconify(self):
        pass

    def withdraw(self):
        self.withdrawn += 1

    def update_idletasks(self):
        pass


class _FadeFakeCard:
    """The real `_show`/`_hide`/`_fade`, everything else around them faked."""

    _show = overlay._Card._show
    _hide = overlay._Card._hide
    _fade = overlay._Card._fade
    _fade_then = overlay._Card._fade_then

    def __init__(self):
        self.root = _FadeRoot()
        self.shown = False
        self._fade_gen = 0
        self.highlight = True
        self.head = types.SimpleNamespace(configure=lambda **k: None)
        self._set_rows = lambda rows: None
        self._set_size = lambda size: None
        self._fill = lambda segments, rich=False: None
        self._place = lambda: (100, 50)
        self._shape = lambda w, h: None
        self._never_focus = lambda: None


def test_a_stale_fade_out_cannot_hide_the_card_a_new_read_just_opened():
    """Read 1 shows, ends, and read 2 starts before read 1's fade-out chain
    reaches `root.withdraw()`. Without the generation guard, that stale
    `withdraw()` still fires once its own chain reaches alpha 0 - hiding the
    card for the whole of read 2, with nothing on screen to explain it."""
    card = _FadeFakeCard()
    card._show(["one"], True, 1.0)          # read 1 opens the card
    card._hide()                            # read 1 ends - fade-out queued
    card._show(["two"], True, 1.0)          # read 2 opens before it finished

    # Run every queued callback, in the order they were queued - what Tk's
    # own timer would do with the three chains left running.
    while card.root.scheduled:
        func, args = card.root.scheduled.pop(0)
        func(*args)

    assert card.shown is True               # read 2's card is still showing
    assert card.root.withdrawn == 0         # the stale chain never hid it


# ------------------------------------------------------------ the setting


def test_the_setting_defaults_to_on_and_is_clamped_to_a_bool(tmp_path, monkeypatch):
    path = tmp_path / "clipboard.json"
    path.write_text(json.dumps({"overlay_enabled": "yes"}), encoding="utf-8")
    monkeypatch.setattr(sc, "CONFIG_PATH", path)
    assert sc.load_config()["overlay_enabled"] is True

    path.write_text(json.dumps({"overlay_enabled": 0}), encoding="utf-8")
    assert sc.load_config()["overlay_enabled"] is False

    path.write_text(json.dumps({}), encoding="utf-8")
    assert sc.load_config()["overlay_enabled"] is True


def test_off_shows_nothing_at_all(monkeypatch):
    shown = []
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda *a, **k: shown.append(a))
    r = _reader(overlay_enabled=False)
    assert r._open_card(["one two"]) is None
    assert shown == []


def test_on_hands_the_card_the_sentences_and_the_speed(monkeypatch):
    shown = []
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda segs, highlight, speed, **k: shown.append((segs, highlight, speed)))
    r = _reader()
    r.live["word_highlight"] = True
    assert r._open_card(["one two", "three"]) is overlay.CARD
    assert shown == [(["one two", "three"], True, 1.8)]


def test_the_highlight_switch_is_passed_through_untouched(monkeypatch):
    shown = []
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda segs, highlight, speed, **k: shown.append(highlight))
    r = _reader()
    r.live["word_highlight"] = False
    r._open_card(["one two"])
    assert shown == [False]             # card still shows, red word does not


# ------------------------------------------------- off really costs nothing


class _FakePlayer:
    """MCI, faked. `where` counts its calls, because the whole promise of the
    off switch is that it is never asked."""

    def __init__(self, ticks=2):
        self.ticks, self.left = ticks, 0
        self.wheres = 0
        self.closed = 0

    def play(self, path):
        self.left = self.ticks

    def mode(self):
        if self.left > 0:
            self.left -= 1
            return "playing"
        return "stopped"

    def where(self):
        self.wheres += 1
        return 500, 1000

    def close(self):
        self.closed += 1


def _loop(monkeypatch, segments, card=None):
    fake = _FakePlayer()
    monkeypatch.setattr(sc, "player", fake)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(sc.Reader, "_report_async", lambda self, listen: None)
    r = _reader()
    r.gen = 1
    r.total = len(segments)
    r.pauses = [1.0] * len(segments)
    r.files = {i: "seg%d.wav" % i for i in range(len(segments))}
    listen = r._new_listen()
    listen["total"] = len(segments)
    listen["seg_words"] = [len(s.split()) for s in segments]
    r.listen = listen
    r._play_loop(1, listen, card)
    return fake


def test_with_the_card_off_the_clip_position_is_never_asked(monkeypatch):
    fake = _loop(monkeypatch, ["one two", "three four"], card=None)
    assert fake.wheres == 0


class _Spy:
    def __init__(self):
        self.moves = []
        self.hidden = 0

    def at(self, seg, frac):
        self.moves.append((seg, frac))

    def hide(self):
        self.hidden += 1


def test_with_the_card_on_every_playing_poll_moves_the_cursor(monkeypatch):
    spy = _Spy()
    fake = _loop(monkeypatch, ["one two", "three four"], card=spy)
    assert fake.wheres == len(spy.moves) > 0
    assert [seg for seg, _ in spy.moves] == sorted(seg for seg, _ in spy.moves)
    assert all(frac == 0.5 for _, frac in spy.moves)


def test_the_card_goes_away_when_the_read_ends(monkeypatch):
    spy = _Spy()
    _loop(monkeypatch, ["one two"], card=spy)
    assert spy.hidden == 1


def test_stop_hides_the_card_without_waiting(monkeypatch):
    hidden = []
    monkeypatch.setattr(overlay.CARD, "hide", lambda: hidden.append(1))
    monkeypatch.setattr(sc.player, "close", lambda: None)
    monkeypatch.setattr(sc.Reader, "_report_async", lambda self, listen: None)
    _reader().stop()
    assert hidden == [1]


# --------------------------------------- the lane still asks for no timings


def test_segments_still_asks_for_no_word_rows(monkeypatch):
    """The card estimates the cursor itself, so it never buys server rows.

    This is the promise the whole feature rests on: adding the card must not
    quietly switch the hotkey lane onto the timed synthesis path.
    """
    sent = {}

    def fake_call(server, path, body=None, timeout=30):
        sent["body"] = body
        return json.dumps({"segments": ["one"], "pauses": [1.0],
                           "langs": ["en"], "lang": "en"})

    monkeypatch.setattr(sc, "_call", fake_call)
    sc.api_segments(CFG["server"], "one", "en")
    assert sent["body"]["timings"] is False


def test_the_overlay_setting_can_never_reach_the_timings_decision():
    """Not a grep for a hopeful string: the two `timings` lines are counted,
    and the setting's name must appear nowhere among them."""
    src = open(sc.__file__, encoding="utf-8").read()
    # Two callers, one per endpoint. Both were needed: with only the first,
    # `synthesize()` still took the Kokoro timed path for every English
    # sentence the hotkeys read.
    timing_lines = [ln for ln in src.splitlines() if '"timings"' in ln]
    assert len(timing_lines) == 2
    assert all("False" in ln for ln in timing_lines)
    assert not any("overlay" in ln for ln in timing_lines)


# ------------------------------------------------------------- the player


def test_where_reads_the_two_numbers_back(monkeypatch):
    monkeypatch.setattr(sc.player, "_send", lambda c, a="": "1500 4000")
    assert sc.player.where() == (1500, 4000)


def test_where_answers_nowhere_when_mci_declines(monkeypatch):
    for answer in ("", " ", "rubbish", "1 2 3"):
        monkeypatch.setattr(sc.player, "_send", lambda c, a="", v=answer: v)
        assert sc.player.where() == (0, 0)
