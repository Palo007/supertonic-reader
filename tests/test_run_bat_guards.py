"""run.bat starts three programs, and two lines in it could kill one of them.

Neither is reachable from Python, so this file reads the batch file instead.
That is worth doing because both faults were invisible from inside the app:
the server and the hotkeys kept running and looked perfectly healthy.

  * the window watcher force-killed neutralino-win_x64.exe after ONE failed
    port probe. A busy server can miss one connect, and then the web UI was
    gone with nothing else wrong;
  * the hotkey reader was killed and replaced in the same breath. Windows only
    returns a hotkey when the thread holding it has finished dying, so the new
    reader could fail to grab Ctrl+Alt+S and quit - leaving no hotkeys at all.
"""

from pathlib import Path

import pytest

RUN_BAT = Path(__file__).resolve().parent.parent / "run.bat"


@pytest.fixture(scope="module")
def run_bat() -> str:
    return RUN_BAT.read_text(encoding="utf-8", errors="replace")


def _line_with(text: str, needle: str) -> str:
    hits = [l for l in text.splitlines() if needle in l]
    assert hits, f"no line in run.bat holds {needle!r}"
    return hits[0]


# --------------------------------------------------------------------------
# the window watcher
# --------------------------------------------------------------------------

def test_the_watcher_needs_more_than_one_failed_probe(run_bat):
    line = _line_with(run_bat, "$misses")
    assert "$misses -lt 3" in line, "the three-strike rule is gone"
    assert "$misses=0" in line, "a good probe must clear the count"
    assert "$misses++" in line, "a bad probe must raise the count"


def test_the_watcher_no_longer_uses_test_netconnection(run_bat):
    # It also pings and resolves, which is the slow and flaky part of a probe
    # that only ever needed a TCP connect.
    assert "Test-NetConnection" not in run_bat


def test_the_probe_has_its_own_timeout(run_bat):
    line = _line_with(run_bat, "$misses")
    assert "ConnectAsync" in line
    assert "Wait(2000)" in line, "a probe with no timeout can hang the watcher"


# --------------------------------------------------------------------------
# replacing the hotkey reader
# --------------------------------------------------------------------------

def test_the_old_hotkey_reader_is_waited_out(run_bat):
    line = _line_with(run_bat, "speak_clipboard.py")
    assert "Stop-Process" in line
    assert "Wait-Process" in line, "the new reader would race a dying one"
    stop_at = line.index("Stop-Process")
    wait_at = line.index("Wait-Process")
    start_at = line.index("Start-Process")
    assert stop_at < wait_at < start_at, "wait between the kill and the start"


def test_the_kill_still_matches_on_the_process_name_too(run_bat):
    # A command-line match alone also hits the shell running the command.
    line = _line_with(run_bat, "speak_clipboard.py")
    assert "$_.Name -eq 'pythonw.exe'" in line or "$p.Name -eq 'pythonw.exe'" in line


def test_no_pipes_inside_the_for_f_command(run_bat):
    # cmd mangles a pipe inside for /f, which is why this line uses foreach.
    line = _line_with(run_bat, "speak_clipboard.py")
    assert line.lstrip().startswith("if not "), "expected the for /f line"
    payload = line.split("-Command \"", 1)[1].rsplit("\"'", 1)[0]
    assert "|" not in payload
