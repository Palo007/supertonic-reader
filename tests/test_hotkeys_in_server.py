# -*- coding: utf-8 -*-
"""The clipboard hotkeys run as a thread of the server, not a second program.

These pin the thread mode: it starts once, honours the off switches, keeps a
crash inside the lane, and ends cleanly on WM_QUIT through the real
GetMessageW loop - with registration faked, so no real hotkey is grabbed.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

import speak_clipboard as sc

ROOT = Path(__file__).resolve().parent.parent


class FakeReader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.stopped = False

    def stop(self):
        self.stopped = True


@pytest.fixture
def lane(monkeypatch):
    """A clean slate: no running lane, keys never really grabbed."""
    monkeypatch.setattr(sc, "_lane_thread", None)
    monkeypatch.setattr(sc, "_lane_tid", 0)
    monkeypatch.delenv("SUPERTONIC_NO_CLIPBOARD", raising=False)
    monkeypatch.setattr(sc, "Reader", FakeReader)
    monkeypatch.setattr(sc, "register", lambda *a, **k: True)
    monkeypatch.setattr(sc, "start_heartbeat", lambda *a, **k: None)
    monkeypatch.setattr(sc, "start_inbox", lambda *a, **k: None)
    monkeypatch.setattr(sc.user32, "UnregisterHotKey", lambda *a: True)
    monkeypatch.setattr(sc, "load_config", lambda: dict(sc.DEFAULTS))
    yield
    sc.stop_in_server(timeout=5.0)
    sc._beat_stop.clear()


def test_the_lane_runs_on_its_own_named_thread(lane, monkeypatch):
    seen = {}
    release = threading.Event()

    def fake_lane(cfg, reader):
        seen["thread"] = threading.current_thread().name
        seen["reader"] = reader
        release.wait(5)
        return 0

    monkeypatch.setattr(sc, "hotkey_lane", fake_lane)
    assert sc.start_in_server() is True
    first = sc._lane_thread
    assert sc.start_in_server() is True          # a second call starts nothing
    assert sc._lane_thread is first
    release.set()
    first.join(5)
    assert seen["thread"] == "hotkeys"
    assert isinstance(seen["reader"], FakeReader)


def test_enabled_false_starts_nothing(lane, monkeypatch):
    monkeypatch.setattr(sc, "load_config", lambda: {**sc.DEFAULTS, "enabled": False})
    assert sc.start_in_server() is False
    assert sc._lane_thread is None


def test_no_clipboard_starts_nothing(lane, monkeypatch):
    monkeypatch.setenv("SUPERTONIC_NO_CLIPBOARD", "1")
    assert sc.start_in_server() is False


def test_a_crash_stays_inside_the_lane(lane, monkeypatch):
    lines = []
    monkeypatch.setattr(sc, "log", lambda *p: lines.append(" ".join(map(str, p))))

    def boom(cfg, reader):
        raise RuntimeError("lane went away")

    monkeypatch.setattr(sc, "hotkey_lane", boom)
    assert sc.start_in_server() is True
    sc._lane_thread.join(5)
    assert any("Hotkey lane crashed: RuntimeError: lane went away" in l for l in lines)


def test_wm_quit_ends_the_real_message_loop(lane):
    assert sc.start_in_server() is True
    for _ in range(100):                          # wait for the thread id
        if sc._lane_tid:
            break
        threading.Event().wait(0.02)
    assert sc._lane_tid, "the lane never started its loop"
    sc.stop_in_server(timeout=5.0)
    assert not sc._lane_thread.is_alive(), "WM_QUIT did not end GetMessageW"


def test_run_bat_starts_the_separate_reader_only_on_request():
    line = next(l for l in (ROOT / "run.bat").read_text(encoding="utf-8").splitlines()
                if "speak_clipboard.py" in l)
    gate = line.index("SUPERTONIC_HOTKEYS_EXTERNAL")
    assert gate < line.index("Start-Process"), "the old reader must be opt-in"


def test_the_server_starts_the_lane_unless_told_otherwise():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    main = src[src.index('if __name__ == "__main__":'):]
    assert 'os.environ.get("SUPERTONIC_HOTKEYS_EXTERNAL") != "1"' in main
    assert "speak_clipboard.start_in_server()" in main
