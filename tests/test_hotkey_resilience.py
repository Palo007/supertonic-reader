"""The hotkey lane must survive what used to end it silently.

Three faults lived here, and every one of them looked the same from outside:
the web page kept working and the keys simply stopped.

  * a slow handler ran ON the message pump, so Ctrl+Alt+A deafened every key
    for as long as the summary took - up to the 300 s limit on api_summarize;
  * any exception left the pump loop, hit the finally, gave the hotkeys back
    and ended the process. pythonw.exe has no console, so nothing was said
    anywhere - not even in hk.log;
  * one failed RegisterHotKey ended the whole lane, and run.bat hands the new
    reader a predecessor that is still dying.
"""

import threading
import time

import pytest

import speak_clipboard as sc


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clean_worker_state(tmp_path, monkeypatch):
    """Reset the module globals, and keep log() out of the real hk.log.

    `log()` appends to the file beside speak_clipboard.py. A test that lets it
    do that writes test noise into the one place a user looks to find out why
    a hotkey did nothing.
    """
    monkeypatch.setattr(sc, "LOG_PATH", tmp_path / "hk.log")
    sc._work_busy = False
    sc._stop_pressed_at = 0.0
    yield
    sc._work_busy = False
    sc._stop_pressed_at = 0.0


class FakeReader:
    def __init__(self):
        self.stops = 0

    def stop(self):
        self.stops += 1


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------------
# register(): a dying predecessor still holds the key
# --------------------------------------------------------------------------

def _cfg(**keys):
    base = {"speak": "ctrl+alt+s", "stop": "ctrl+alt+x",
            "pause": "ctrl+alt+p", "summarize": "ctrl+alt+a"}
    base.update(keys)
    return {"hotkeys": base}


def test_register_retries_until_the_old_owner_lets_go(monkeypatch):
    tries = []

    def grab(handle, hotkey_id, mods, key):
        tries.append(hotkey_id)
        return len(tries) >= 4          # the corpse finally released it

    monkeypatch.setattr(sc.user32, "RegisterHotKey", grab)

    assert sc.register(_cfg(), "speak", 1, delay=0.0) is True
    assert len(tries) == 4


def test_register_gives_up_and_says_so(monkeypatch, capsys):
    monkeypatch.setattr(sc.user32, "RegisterHotKey", lambda *a: False)

    assert sc.register(_cfg(), "speak", 1, attempts=3, delay=0.0) is False
    out = capsys.readouterr().out
    assert "Could not grab Ctrl+Alt+S" in out


def test_register_does_not_retry_an_unparsable_hotkey(monkeypatch):
    calls = []
    monkeypatch.setattr(sc.user32, "RegisterHotKey",
                        lambda *a: calls.append(a) or False)
    assert sc.register(_cfg(speak="nonsense!!"), "speak", 1) is False
    assert calls == []                  # never even asked Windows


def test_register_retry_budget_is_seconds_not_a_single_shot():
    # The whole point is to outlast a process teardown; one try is no budget.
    assert sc.REGISTER_ATTEMPTS * sc.REGISTER_DELAY_S >= 2.0


def test_register_gives_up_log_names_the_real_wait(monkeypatch, capsys):
    """The loop sleeps once fewer than `attempts` - the last try is never
    followed by a wait - so the give-up line must not claim the full
    `attempts * delay`. 5 attempts at 1s each really wait 4s, not 5."""
    monkeypatch.setattr(sc.user32, "RegisterHotKey", lambda *a: False)
    sleeps = []
    monkeypatch.setattr(sc.time, "sleep", lambda s: sleeps.append(s))

    assert sc.register(_cfg(), "speak", 1, attempts=5, delay=1.0) is False

    assert len(sleeps) == 4
    out = capsys.readouterr().out
    assert "after 4s" in out
    assert "after 5s" not in out


# --------------------------------------------------------------------------
# run_off_pump(): the pump must never do the slow work itself
# --------------------------------------------------------------------------

def test_slow_work_does_not_run_on_the_calling_thread():
    caller = threading.get_ident()
    seen = {}
    released = threading.Event()

    def slow():
        seen["thread"] = threading.get_ident()
        released.wait(2.0)

    started = time.monotonic()
    assert sc.run_off_pump(FakeReader(), slow) is True
    # The dispatch returned while the handler is still inside slow().
    assert time.monotonic() - started < 1.0
    assert wait_until(lambda: "thread" in seen)
    assert seen["thread"] != caller
    released.set()


def test_a_second_press_while_busy_is_refused_not_queued(capsys):
    released = threading.Event()

    def slow():
        released.wait(2.0)

    assert sc.run_off_pump(FakeReader(), slow) is True
    assert wait_until(lambda: sc._work_busy is True)
    assert sc.run_off_pump(FakeReader(), slow) is False
    assert "Busy with the previous hotkey" in capsys.readouterr().out
    released.set()
    assert wait_until(lambda: sc._work_busy is False)


def test_the_slot_is_free_again_after_the_work_ends():
    sc.run_off_pump(FakeReader(), lambda: None)
    assert wait_until(lambda: sc._work_busy is False)
    assert sc.run_off_pump(FakeReader(), lambda: None) is True


# --------------------------------------------------------------------------
# a crash is logged, and it never reaches the pump
# --------------------------------------------------------------------------

def test_a_crashing_handler_is_caught_and_logged(capsys):
    def boom():
        raise RuntimeError("clipboard went away")

    assert sc.run_off_pump(FakeReader(), boom) is True
    assert wait_until(lambda: sc._work_busy is False)
    out = capsys.readouterr().out
    assert "RuntimeError: clipboard went away" in out
    assert "Traceback" in out           # the traceback, not just the message


def test_a_crash_frees_the_slot_so_the_next_press_still_works():
    def boom():
        raise ValueError("nope")

    sc.run_off_pump(FakeReader(), boom)
    assert wait_until(lambda: sc._work_busy is False)
    assert sc.run_off_pump(FakeReader(), lambda: None) is True


# --------------------------------------------------------------------------
# Stop pressed DURING the slow work still stops the read it could not see
# --------------------------------------------------------------------------

def test_stop_during_the_work_drops_the_read_that_follows():
    reader = FakeReader()
    inside = threading.Event()
    release = threading.Event()

    def slow():
        inside.set()
        release.wait(2.0)

    sc.run_off_pump(reader, slow)
    assert inside.wait(2.0)
    sc._note_stop_pressed()             # Stop arrives while the work runs
    release.set()
    assert wait_until(lambda: reader.stops == 1)


def test_no_stop_means_the_read_is_left_alone():
    reader = FakeReader()
    sc.run_off_pump(reader, lambda: None)
    assert wait_until(lambda: sc._work_busy is False)
    time.sleep(0.05)
    assert reader.stops == 0


def test_a_stop_from_before_the_work_does_not_count():
    reader = FakeReader()
    sc._note_stop_pressed()             # an older press, already acted on
    time.sleep(0.01)
    sc.run_off_pump(reader, lambda: None)
    assert wait_until(lambda: sc._work_busy is False)
    time.sleep(0.05)
    assert reader.stops == 0
