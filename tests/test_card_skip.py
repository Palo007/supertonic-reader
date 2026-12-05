# -*- coding: utf-8 -*-
"""`overlay_skip_when_page_highlights` - the reading card stands down while a
browser page is already highlighting the same read.

The design, in full, is `.kilo/plans/overlay-skip-when-page-highlights.md`.
The short version: the card is skipped on a GUESS (the server reports a live
listener) and reopened late on a FACT (a `match` report for this session, or
the lack of one, within `CARD_GRACE_S`). Every failure - a dead server, a
raising watcher, a missing setting - must land on "the card opens", never on
"no card and no highlight".

Nothing here touches the real server, and nothing here touches
pronunciation.json, clipboard.json, mixes.json, profiles.json or
history.jsonl: `_reader()` builds a plain in-memory config, and the one HTTP
seam this feature has - `speak_clipboard._fetch_now_playing_state` - is
monkeypatched everywhere instead of `urllib.request`.
"""

from __future__ import annotations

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


def _spy_show(monkeypatch):
    """Replace `overlay.CARD.show` and return the list of calls it records."""
    shown: list[tuple] = []
    monkeypatch.setattr(overlay.CARD, "show",
                        lambda *a, **k: shown.append((a, k)))
    return shown


def _spy_log(monkeypatch):
    """Replace `speak_clipboard.log` and return the list of lines it gets -
    FIX 2's evidence lane: one line per read naming the branch and numbers a
    decision was made on."""
    lines: list[str] = []
    monkeypatch.setattr(sc, "log", lambda msg: lines.append(msg))
    return lines


# --------------------------------------------------------- the guess, at open


def test_setting_off_always_opens_even_with_a_listener(monkeypatch):
    shown = _spy_show(monkeypatch)
    logged = _spy_log(monkeypatch)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 3})
    r = _reader()                       # overlay_skip_when_page_highlights defaults False
    card = r._open_card(["one two"], session="s1")
    assert card is overlay.CARD
    assert len(shown) == 1
    # FIX 2: the setting-off lane stays exactly as noisy as it always was -
    # no extra line for a decision this read never actually made.
    assert logged == []


def test_setting_on_no_listener_opens(monkeypatch):
    shown = _spy_show(monkeypatch)
    logged = _spy_log(monkeypatch)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 0})
    r = _reader(overlay_skip_when_page_highlights=True)
    card = r._open_card(["one two"], session="s2")
    assert card is overlay.CARD
    assert len(shown) == 1
    assert len(logged) == 1
    assert "opening" in logged[0].lower()
    assert "listening" in logged[0].lower()


def test_setting_on_listener_skips_and_remembers_the_session(monkeypatch):
    shown = _spy_show(monkeypatch)
    logged = _spy_log(monkeypatch)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    r = _reader(overlay_skip_when_page_highlights=True)
    card = r._open_card(["one two"], session="s3")
    assert card is None
    assert shown == []
    assert r._card_skipped_session == "s3"
    assert r._skip_segments == ["one two"]
    assert len(logged) == 1
    assert "skipped" in logged[0].lower()


def test_a_broken_or_timed_out_state_endpoint_opens_the_card(monkeypatch):
    """The state check fails open: a server that did not answer has said
    nothing, and the safe answer is "open the card as usual" - FIX 2 also
    wants the short error named in the one log line this decision gets."""
    shown = _spy_show(monkeypatch)
    logged = _spy_log(monkeypatch)

    def boom():
        raise TimeoutError("no answer")

    monkeypatch.setattr(sc, "_fetch_now_playing_state", boom)
    r = _reader(overlay_skip_when_page_highlights=True)
    card = r._open_card(["one two"], session="s4")
    assert card is overlay.CARD
    assert len(shown) == 1
    assert len(logged) == 1
    assert "no answer" in logged[0]
    assert "opening" in logged[0].lower()


# --------------------------------------------------------- the watcher, later


def test_a_match_with_matched_greater_than_zero_never_opens(monkeypatch):
    shown = _spy_show(monkeypatch)
    r = _reader(overlay_skip_when_page_highlights=True)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    assert r._open_card(["one two"], session="s5") is None

    r.gen = 1
    r.np_session = "s5"
    logged = _spy_log(monkeypatch)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"session": "s5", "match_at": 111.0, "matched": 2,
                                "segments_total": 2})
    r._watch_for_match(1, "s5")
    assert shown == []
    assert r._card_skipped_session == "s5"      # never claimed by _open_late
    assert r._live_card is None                 # never armed - nothing was shown
    # FIX 2: exactly one line, naming the numbers it decided on.
    assert len(logged) == 1
    assert "2" in logged[0] and "matched" in logged[0].lower()


def test_multi_tab_early_zero_then_later_positive_never_opens(monkeypatch):
    """FIX 1's whole point: `paint.js` now runs in every tab and frame, so
    most idle tabs report `matched: 0` before the real tab's positive report
    ever arrives. An early zero must not open the card on a read that is
    being highlighted fine elsewhere - the watcher has to poll the WHOLE
    grace window and decide only when it closes."""
    shown = _spy_show(monkeypatch)
    monkeypatch.setattr(sc, "CARD_GRACE_S", 0.2)
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)
    r = _reader(overlay_skip_when_page_highlights=True)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    assert r._open_card(["one two"], session="s5b") is None

    r.gen = 1
    r.np_session = "s5b"
    calls = {"n": 0}

    def fake_state():
        calls["n"] += 1
        # A handful of idle-frame zeros, then the real tab's positive report.
        if calls["n"] < 5:
            return {"session": "s5b", "match_at": 111.0, "matched": 0,
                    "segments_total": 2}
        return {"session": "s5b", "match_at": 112.0, "matched": 2,
                "segments_total": 2}

    monkeypatch.setattr(sc, "_fetch_now_playing_state", fake_state)
    r._watch_for_match(1, "s5b")
    assert shown == []
    assert r._card_skipped_session == "s5b"
    assert calls["n"] >= 5                       # it really did keep polling


def test_a_match_with_matched_zero_opens_late(monkeypatch):
    shown = _spy_show(monkeypatch)
    monkeypatch.setattr(sc, "CARD_GRACE_S", 0)    # the grace window is instantly over
    r = _reader(overlay_skip_when_page_highlights=True)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    assert r._open_card(["one two"], session="s6") is None

    r.gen = 1
    r.np_session = "s6"
    logged = _spy_log(monkeypatch)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"session": "s6", "match_at": 111.0, "matched": 0,
                                "segments_total": 2})
    r._watch_for_match(1, "s6")
    assert len(shown) == 1
    assert r._card_skipped_session == ""         # claimed, so a second call can't repeat it
    assert r._live_card is overlay.CARD          # FIX 3: armed so _play_loop can follow it
    # FIX 3: the late card is shown with the segments it was skipped with -
    # `_skip_segments`, captured back at `_open_card` time - not blank.
    (shown_segments,), _ = shown[0]
    assert shown_segments == ["one two"]
    assert len(logged) == 1
    assert "0" in logged[0] and "matched" in logged[0].lower()


def test_no_report_at_all_within_the_grace_opens_late(monkeypatch):
    shown = _spy_show(monkeypatch)
    monkeypatch.setattr(sc, "CARD_GRACE_S", 0)    # the grace window is instantly over
    r = _reader(overlay_skip_when_page_highlights=True)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    assert r._open_card(["one two"], session="s7") is None

    r.gen = 1
    r.np_session = "s7"
    logged = _spy_log(monkeypatch)
    # No `match_at` at all: a listener, but nothing reported about THIS session.
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    r._watch_for_match(1, "s7")
    assert len(shown) == 1
    assert len(logged) == 1
    assert "no report" in logged[0].lower()


def test_a_state_endpoint_that_dies_mid_watch_opens_late(monkeypatch):
    """The watcher's own failure path: every failure lands on "the card
    opens", never on "no card and no highlight"."""
    shown = _spy_show(monkeypatch)
    r = _reader(overlay_skip_when_page_highlights=True)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    assert r._open_card(["one two"], session="s8") is None

    r.gen = 1
    r.np_session = "s8"

    def boom():
        raise RuntimeError("connection reset")

    monkeypatch.setattr(sc, "_fetch_now_playing_state", boom)
    r._watch_for_match(1, "s8")               # must not raise
    assert len(shown) == 1


def test_a_late_watcher_whose_session_has_moved_on_opens_nothing(monkeypatch):
    shown = _spy_show(monkeypatch)
    r = _reader(overlay_skip_when_page_highlights=True)
    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})
    assert r._open_card(["one two"], session="s9") is None

    # The reader has since started a brand-new read - a later start() would
    # bump gen and mint a fresh session exactly like this.
    r.gen = 2
    r.np_session = "s9-new"

    monkeypatch.setattr(sc, "_fetch_now_playing_state",
                        lambda: {"listeners": 1})    # no report for the OLD session
    r._watch_for_match(1, "s9")               # the stale gen/session this watcher began with
    assert shown == []


def test_late_card_gets_live_highlighting_via_the_handle():
    """FIX 3: `_play_loop` never learns about the skip/late-open feature at
    all - it just keeps polling whatever `card` it was handed, exactly as it
    always did. `_work` hands it a `_LateCardHandle` for a skipped read,
    which forwards to `r._live_card` fresh on every call. Before anything is
    shown the handle is a quiet no-op, same as `card=None` used to be; once
    `_show_card` arms `r._live_card` (what `_open_late` triggers), a
    `_play_loop` call already in flight starts driving the real card on its
    very next poll, with no change to `_play_loop` itself."""
    r = _reader(overlay_skip_when_page_highlights=True)
    handle = sc._LateCardHandle(r)

    handle.at(2, 0.5)                   # nothing armed yet - must not raise
    handle.hide()

    class _Spy:
        def __init__(self):
            self.moves: list[tuple] = []
            self.hidden = 0

        def at(self, seg, frac):
            self.moves.append((seg, frac))

        def hide(self):
            self.hidden += 1

    spy = _Spy()
    r._live_card = spy                  # what `_show_card` does at open time
    handle.at(2, 0.5)
    handle.hide()
    assert spy.moves == [(2, 0.5)]
    assert spy.hidden == 1


# ------------------------------------------------------------- the setting


def test_the_setting_defaults_to_off_and_is_clamped_to_a_bool(tmp_path, monkeypatch):
    path = tmp_path / "clipboard.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sc, "CONFIG_PATH", path)
    assert sc.load_config()["overlay_skip_when_page_highlights"] is False

    path.write_text('{"overlay_skip_when_page_highlights": 1}', encoding="utf-8")
    assert sc.load_config()["overlay_skip_when_page_highlights"] is True

    path.write_text('{"overlay_skip_when_page_highlights": ""}', encoding="utf-8")
    assert sc.load_config()["overlay_skip_when_page_highlights"] is False
