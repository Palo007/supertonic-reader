"""tabhook tests - no real hook is ever installed; user32/kernel32 are faked.

The decision logic is pinned here because it guards a global keyboard hook: a
wrong swallow would eat other apps' Ctrl+Tab, a missing swallow would leave
the feature dead inside the Supertonic window.
"""

import asyncio
import ctypes
import sys
from ctypes import wintypes

import pytest

import tabhook as th


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------

def fake_foreground(monkeypatch, exe):
    """Make _foreground_is_app() see a window owned by `exe`."""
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


_LAST_KEYDOWN = None


def tab_keydown(injected: bool = False, vk: int = th.VK_TAB) -> int:
    """Fabricate the l_param of a WM_KEYDOWN hook event.

    The struct is kept in a module global: an l_param is just an address, and
    a purely local struct would be garbage-collected the moment this helper
    returns - before _proc() dereferences it.
    """
    global _LAST_KEYDOWN
    _LAST_KEYDOWN = th.KBDLLHOOKSTRUCT(
        vkCode=vk, scanCode=0,
        flags=th.LLKHF_INJECTED if injected else 0,
        time=0, dwExtraInfo=None,
    )
    return ctypes.addressof(_LAST_KEYDOWN)


# --------------------------------------------------------------------------
# _should_react
# --------------------------------------------------------------------------

def test_should_react_truth_table(monkeypatch):
    monkeypatch.setattr(th, "clients", 1)
    monkeypatch.setattr(th, "_foreground_is_app", lambda: True)
    assert th._should_react(th.VK_TAB, True, False, False) is True
    assert th._should_react(th.VK_TAB, False, False, False) is False
    assert th._should_react(th.VK_TAB, True, True, False) is False    # Ctrl+Alt+Tab
    assert th._should_react(th.VK_TAB, True, False, True) is False    # injected
    assert th._should_react(0x43, True, False, False) is False        # Ctrl+C is never ours


def test_without_listeners_nothing_ever_reacts(monkeypatch):
    monkeypatch.setattr(th, "clients", 0)
    monkeypatch.setattr(th, "_foreground_is_app", lambda: True)
    assert th._should_react(th.VK_TAB, True, False, False) is False


# --------------------------------------------------------------------------
# _foreground_is_app
# --------------------------------------------------------------------------

def test_foreground_is_app_when_neutralino(monkeypatch):
    fake_foreground(monkeypatch, "neutralino-win_x64.exe")
    assert th._foreground_is_app() is True


def test_foreground_is_not_app_for_other_programs(monkeypatch):
    for exe in ("explorer.exe", "vivaldi.exe", "msedgewebview2.exe"):
        fake_foreground(monkeypatch, exe)
        assert th._foreground_is_app() is False


def test_no_foreground_window(monkeypatch):
    monkeypatch.setattr(th.user32, "GetForegroundWindow", lambda: 0)
    assert th._foreground_is_app() is False


# --------------------------------------------------------------------------
# _proc - the swallow/pass border
# --------------------------------------------------------------------------

def test_proc_swallows_our_press_and_counts_one_pulse(monkeypatch):
    monkeypatch.setattr(th, "clients", 1)
    monkeypatch.setattr(th, "_foreground_is_app", lambda: True)
    monkeypatch.setattr(
        th.user32, "GetAsyncKeyState",
        lambda vk: 0x8000 if vk == th.VK_CONTROL else 0,
    )
    sent = []
    monkeypatch.setattr(th.user32, "CallNextHookEx", lambda *a: sent.append(a) or 777)
    before = th.pulses
    assert th._proc(0, th.WM_KEYDOWN, tab_keydown()) == 1
    assert th.pulses == before + 1
    assert sent == []                # the chain was not called: the key is ours


def test_proc_passes_everything_else_through(monkeypatch):
    monkeypatch.setattr(th, "clients", 1)
    monkeypatch.setattr(th, "_foreground_is_app", lambda: True)
    monkeypatch.setattr(th.user32, "CallNextHookEx", lambda *a: 777)
    # no Ctrl held
    monkeypatch.setattr(th.user32, "GetAsyncKeyState", lambda vk: 0)
    assert th._proc(0, th.WM_KEYDOWN, tab_keydown()) == 777
    # injected Ctrl+Tab (a program replaying the chord must not count)
    monkeypatch.setattr(
        th.user32, "GetAsyncKeyState",
        lambda vk: 0x8000 if vk == th.VK_CONTROL else 0,
    )
    assert th._proc(0, th.WM_KEYDOWN, tab_keydown(injected=True)) == 777
    # n_code < 0 must pass through even when everything else matches
    assert th._proc(-1, th.WM_KEYDOWN, tab_keydown()) == 777
    # other keys, even with Ctrl down
    assert th._proc(0, th.WM_KEYDOWN, tab_keydown(vk=0x43)) == 777
    # non-keydown messages
    assert th._proc(0, 0x0101, tab_keydown()) == 777


def test_proc_passes_through_when_foreground_is_another_app(monkeypatch):
    monkeypatch.setattr(th, "clients", 1)
    monkeypatch.setattr(th, "_foreground_is_app", lambda: False)
    monkeypatch.setattr(th.user32, "GetAsyncKeyState", lambda vk: 0x8000)
    monkeypatch.setattr(th.user32, "CallNextHookEx", lambda *a: 777)
    before = th.pulses
    assert th._proc(0, th.WM_KEYDOWN, tab_keydown()) == 777
    assert th.pulses == before


def test_proc_passes_through_without_listeners(monkeypatch):
    monkeypatch.setattr(th, "clients", 0)
    monkeypatch.setattr(th, "_foreground_is_app", lambda: True)
    monkeypatch.setattr(th.user32, "GetAsyncKeyState", lambda vk: 0x8000)
    monkeypatch.setattr(th.user32, "CallNextHookEx", lambda *a: 777)
    before = th.pulses
    assert th._proc(0, th.WM_KEYDOWN, tab_keydown()) == 777
    assert th.pulses == before


# --------------------------------------------------------------------------
# client counting
# --------------------------------------------------------------------------

def test_client_counting_moves_both_ways():
    before = th.clients
    th.client_enter()
    th.client_enter()
    assert th.clients == before + 2
    th.client_exit()
    th.client_exit()
    assert th.clients == before
    th.client_exit()                 # never dips below zero
    assert th.clients == before


# --------------------------------------------------------------------------
# start / stop
# --------------------------------------------------------------------------

def test_start_refuses_when_disabled(monkeypatch):
    monkeypatch.setenv("SUPERTONIC_NO_TABHOOK", "1")
    assert th.start() is False


def test_start_refuses_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert th.start() is False


def test_start_installs_once_and_stop_unhooks(monkeypatch):
    monkeypatch.delenv("SUPERTONIC_NO_TABHOOK", raising=False)
    installs = []
    def fake_set(hook_id, proc, hmod, tid):
        installs.append(proc)
        return 4242
    monkeypatch.setattr(th.user32, "SetWindowsHookExW", fake_set)
    monkeypatch.setattr(th.user32, "GetMessageW", lambda *a: 0)   # pump exits at once
    monkeypatch.setattr(th.user32, "UnhookWindowsHookEx", lambda handle: None)
    try:
        assert th.start() is True
        assert th.start() is True            # second call reuses the first hook
        assert len(installs) == 1
        assert th._hook == 4242
    finally:
        th.stop()
        if th._thread is not None:
            th._thread.join(timeout=2)
    assert th._hook is None


def test_start_reports_false_when_the_install_fails(monkeypatch):
    monkeypatch.delenv("SUPERTONIC_NO_TABHOOK", raising=False)
    monkeypatch.setattr(th.user32, "SetWindowsHookExW", lambda *a: 0)
    assert th.start() is False
    assert th._hook is None


# --------------------------------------------------------------------------
# the SSE stream in app.py
# --------------------------------------------------------------------------

def test_tab_event_stream_pings_then_pulses():
    import app as app_module

    async def run():
        before_clients = th.clients
        gen = app_module._tab_event_stream()
        first = await asyncio.wait_for(gen.__anext__(), 2)
        assert first == "event: ping\ndata: hello\n\n"
        assert th.clients == before_clients + 1
        before_pulses = th.pulses
        th.pulses += 1
        second = await asyncio.wait_for(gen.__anext__(), 2)
        assert second == "event: tabcycle\ndata: tab\n\n"
        assert th.pulses == before_pulses + 1
        await gen.aclose()               # disconnect -> finally -> client_exit
        assert th.clients == before_clients

    asyncio.run(run())