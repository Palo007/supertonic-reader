"""The hook must stay fast, and it must come back when Windows drops it.

Windows deletes a WH_KEYBOARD_LL hook whose callback runs longer than
LowLevelHooksTimeout (300 ms by default) and says nothing when it does. The
old callback asked Windows which process owned the foreground window on every
Tab press - three API calls and a process handle, inside a server busy with
ONNX work. Ctrl+Tab then stopped for good, with no line in any log.

Two answers, pinned here: the callback reads one cached variable, and the hook
is put back on a timer.
"""

import time

import pytest

import tabhook as th


@pytest.fixture(autouse=True)
def clean_hook_state():
    th._fg_cached = None
    yield
    th._fg_cached = None
    th._sampler_stop.set()


def fake_foreground(monkeypatch, exe):
    monkeypatch.setattr(th.user32, "GetForegroundWindow", lambda: 111)
    monkeypatch.setattr(th.user32, "GetAncestor", lambda hwnd, flag: 0)

    def pid(hwnd, ref):
        ref._obj.value = 99

    monkeypatch.setattr(th.user32, "GetWindowThreadProcessId", pid)
    monkeypatch.setattr(th.kernel32, "OpenProcess", lambda *a: 7)

    def query(handle, flags, buf, size):
        buf.value = f"C:\\somewhere\\{exe}"
        return True

    monkeypatch.setattr(th.kernel32, "QueryFullProcessImageNameW", query)
    monkeypatch.setattr(th.kernel32, "CloseHandle", lambda handle: True)


# --------------------------------------------------------------------------
# the cache
# --------------------------------------------------------------------------

def test_the_cache_answers_and_windows_is_never_asked(monkeypatch):
    asked = []
    monkeypatch.setattr(th.user32, "GetForegroundWindow",
                        lambda: asked.append(1) or 111)
    th._fg_cached = True
    assert th._foreground_is_app() is True
    th._fg_cached = False
    assert th._foreground_is_app() is False
    assert asked == []                  # the whole point: zero API calls


def test_without_a_sampler_the_real_work_still_runs(monkeypatch):
    # Every existing test relies on this, and so does any caller outside the
    # hook. `None` is "no sampler", not "false".
    th._fg_cached = None
    fake_foreground(monkeypatch, th.APP_PROCESS)
    assert th._foreground_is_app() is True
    fake_foreground(monkeypatch, "chrome.exe")
    assert th._foreground_is_app() is False


def test_the_sampler_fills_the_cache_and_stop_empties_it(monkeypatch):
    fake_foreground(monkeypatch, th.APP_PROCESS)
    monkeypatch.setattr(th, "SAMPLE_BUSY_S", 0.01)
    monkeypatch.setattr(th, "SAMPLE_IDLE_S", 0.01)
    th._sampler_stop.clear()
    th._start_sampler()
    try:
        deadline = time.monotonic() + 2.0
        while th._fg_cached is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert th._fg_cached is True
    finally:
        th._sampler_stop.set()
        if th._sampler is not None:
            th._sampler.join(timeout=2)
            th._sampler = None
    assert th._fg_cached is None        # back to asking in the caller


def test_a_sampler_failure_keeps_the_last_good_answer(monkeypatch):
    # `None` means "no sampler", and that sends the hook callback down the
    # slow synchronous path - so a transient read failure (a single raise,
    # the sampler thread stays alive) must not clear the cache. A stale
    # answer costs at most one press, the same stance `_proc` already takes
    # for a failed read; clearing it would reintroduce the 300 ms fault the
    # sampler exists to remove.
    monkeypatch.setattr(th, "_foreground_is_app_now",
                        lambda: (_ for _ in ()).throw(OSError("boom")))
    monkeypatch.setattr(th, "SAMPLE_BUSY_S", 0.01)
    monkeypatch.setattr(th, "SAMPLE_IDLE_S", 0.01)
    th._fg_cached = True
    th._sampler_stop.clear()
    th._start_sampler()
    try:
        time.sleep(0.1)                 # a few failing samples run
        assert th._fg_cached is True    # stale, not None - still a sampler
    finally:
        th._sampler_stop.set()
        if th._sampler is not None:
            th._sampler.join(timeout=2)
            th._sampler = None
    assert th._fg_cached is None        # stopping for real does clear it


# --------------------------------------------------------------------------
# the re-install
# --------------------------------------------------------------------------

def test_reinstall_installs_before_it_unhooks(monkeypatch):
    """Order is the safety. A press landing between the two reaches the NEW
    hook, and a swallowed press returns 1, which ends the chain - so the old
    one cannot count it a second time."""
    order = []
    monkeypatch.setattr(th.user32, "SetWindowsHookExW",
                        lambda *a: order.append("install") or 4343)
    monkeypatch.setattr(th.user32, "UnhookWindowsHookEx",
                        lambda handle: order.append(f"unhook {handle}"))
    th._hook = 1111
    try:
        th._reinstall()
        assert order == ["install", "unhook 1111"]
        assert th._hook == 4343
    finally:
        th._hook = None


def test_a_failed_reinstall_keeps_the_hook_we_have(monkeypatch):
    unhooked = []
    monkeypatch.setattr(th.user32, "SetWindowsHookExW", lambda *a: 0)
    monkeypatch.setattr(th.user32, "UnhookWindowsHookEx", unhooked.append)
    th._hook = 1111
    try:
        th._reinstall()
        assert th._hook == 1111         # unchanged; try again next tick
        assert unhooked == []           # and nothing was given up
    finally:
        th._hook = None


def test_reinstall_keeps_the_callback_object_alive(monkeypatch):
    # ctypes frees a HOOKPROC that nothing holds, and Windows would then call
    # into freed memory. _proc_ref is the only reference there is.
    monkeypatch.setattr(th.user32, "SetWindowsHookExW", lambda *a: 4343)
    monkeypatch.setattr(th.user32, "UnhookWindowsHookEx", lambda handle: None)
    th._hook = 1111
    try:
        th._reinstall()
        assert th._proc_ref is not None
        assert isinstance(th._proc_ref, th.HOOKPROC)
    finally:
        th._hook = None


def test_the_reinstall_cadence_is_set_and_sane():
    assert 10_000 <= th.REINSTALL_MS <= 300_000
