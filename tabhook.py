"""Ctrl+Tab tab cycling for the Supertonic window.

The web page owns the tabs (static/index.html), and Ctrl+Tab is supposed to
cycle them the way Vivaldi cycles tabs: most-recently-used order, immediate
switch. The catch is delivery - browsers reserve Ctrl+Tab for their own tab
switching, and the WebView2 inside the Neutralino window may do the same, so
the key never reaches the page as a keydown.

So the server watches for it: a low-level keyboard hook (WH_KEYBOARD_LL) that
reacts ONLY while

  * the foreground window belongs to neutralino-win_x64.exe (the Supertonic
    window), and
  * at least one page is listening on /api/tab-events,

swallows that one Tab keydown, and counts it. The page picks the count up over
Server-Sent Events and cycles its tabs. Every other keystroke - and Ctrl+Tab
in every other app - passes through untouched. The hook must never swallow
anything outside the app's own window; that rule guards every branch below.

Start it with tabhook.start() from app.py's __main__ block. It refuses to run
when SUPERTONIC_NO_TABHOOK=1 is set, and it dies with the process (Windows
removes a process's hooks when the process exits).

The keyup half is deliberately left alone: the page needs the Control keydown
and keyup to know when a cycling gesture ends, and plain modifiers are never
browser accelerators, so they reach the page normally.

Install note: a low-level hook's callback fires only while the thread that
*installed* it pumps messages, so SetWindowsHookExW runs inside _pump() on the
hook thread - not in start().
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from ctypes import wintypes

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
VK_TAB = 0x09
VK_CONTROL = 0x11
VK_MENU = 0x12
LLKHF_INJECTED = 0x10
GA_ROOTOWNER = 3
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
WM_TIMER = 0x0113

#: Windows deletes a low-level keyboard hook whose callback runs longer
#: than LowLevelHooksTimeout (300 ms by default). It says nothing when it
#: does. So the hook is put back on this cadence, and the callback itself
#: is kept to one variable read (see _fg_cached below).
REINSTALL_MS = 60_000
REINSTALL_TIMER_ID = 1

#: How often the sampler thread refreshes _fg_cached.
SAMPLE_BUSY_S = 0.10        # a page is listening; the hook may act
SAMPLE_IDLE_S = 0.50        # nobody is listening; keep it warm, cheaply

APP_PROCESS = "neutralino-win_x64.exe"

if sys.platform == "win32":
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # LRESULT is pointer-sized; a c_int callback truncates on x64.
    LRESULT = ctypes.c_ssize_t
    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.SetWindowsHookExW.restype = wintypes.HHOOK
    user32.SetWindowsHookExW.argtypes = [
        ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD,
    ]
    user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
    user32.SetTimer.restype = ctypes.c_void_p
    user32.SetTimer.argtypes = [
        wintypes.HWND, ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p,
    ]
    user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_void_p]
    user32.CallNextHookEx.restype = LRESULT
    user32.CallNextHookEx.argtypes = [
        wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM,
    ]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [
        wintypes.DWORD, wintypes.BOOL, wintypes.DWORD,
    ]
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
else:                       # importable (and testable) on any platform
    user32 = kernel32 = None


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


pulses = 0      # one bump per swallowed Ctrl+Tab; the SSE generator polls it
clients = 0     # pages listening on /api/tab-events; the hook stays passive at 0

_hook = None        # HHOOK, set on the hook thread once the install succeeded
_proc_ref = None    # the callback object - ctypes frees it if nothing holds it
_thread = None
_installed = threading.Event()

#: The foreground answer, refreshed by the sampler thread. `None` means no
#: sampler is running, and then _foreground_is_app() does the work itself -
#: which is what every test sees, so the fakes still reach the real code.
#:
#: The callback must be fast or Windows silently deletes the hook, and asking
#: Windows which process owns the foreground window is three API calls plus a
#: process handle. So the callback reads this one variable instead, and the
#: cost moves to a thread where a slow answer harms nothing.
_fg_cached: bool | None = None
_sampler = None
_sampler_stop = threading.Event()


def client_enter() -> None:
    """One more page is listening; the hook may act while this is above zero."""
    global clients
    clients += 1


def client_exit() -> None:
    global clients
    clients = max(0, clients - 1)


def _should_react(vk_code: int, ctrl_down: bool, alt_down: bool,
                  injected: bool) -> bool:
    """Pure decision, split out so tests can pin the whole truth table."""
    if clients <= 0:                    # nobody is listening - never interfere
        return False
    if vk_code != VK_TAB or injected or not ctrl_down or alt_down:
        return False
    return _foreground_is_app()


def _foreground_is_app() -> bool:
    """True only while a window of the Supertonic app itself is foreground.

    Answered from `_fg_cached` while the sampler thread is running, because
    this is called from the hook callback and that callback has a 300 ms
    budget it must never spend. With no sampler - every test, and any caller
    outside the hook - the real work below still runs.
    """
    cached = _fg_cached
    if cached is not None:
        return cached
    return _foreground_is_app_now()


def _foreground_is_app_now() -> bool:
    """Ask Windows directly. Three API calls and a process handle.

    The WebView2 draws into child windows owned by msedgewebview2.exe, so the
    check walks to the root owner before asking for the process. A browser
    showing this same page must not match - process name only, never the
    window title.
    """
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return False
    hwnd = user32.GetAncestor(hwnd, GA_ROOTOWNER) or hwnd
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return False
    process = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not process:
        return False
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if not kernel32.QueryFullProcessImageNameW(process, 0, buf, ctypes.byref(size)):
            return False
        return buf.value.rsplit("\\", 1)[-1].lower() == APP_PROCESS
    finally:
        kernel32.CloseHandle(process)


def _proc(n_code, w_param, l_param):
    """The hook callback. Return 1 to swallow the key, else pass it on."""
    global pulses
    if n_code >= 0 and w_param == WM_KEYDOWN:
        try:
            info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
            if _should_react(
                info.vkCode,
                bool(user32.GetAsyncKeyState(VK_CONTROL) & 0x8000),
                bool(user32.GetAsyncKeyState(VK_MENU) & 0x8000),
                bool(info.flags & LLKHF_INJECTED),
            ):
                pulses += 1
                return 1                # swallowed: the webview never sees it
        except Exception:
            # No pulse was counted above, so passing the key on can never
            # double-advance; the press may simply be lost to the accelerator
            # table, which the next press heals.
            pass
    return user32.CallNextHookEx(None, n_code, w_param, l_param)


def _sample_foreground() -> None:
    """Keep `_fg_cached` fresh so the hook callback never has to ask Windows.

    A wrong answer here costs at most one press, which the next press heals -
    the same stance `_proc` already takes for a failed read. A slow answer
    inside the callback costs the whole feature, because Windows deletes a
    hook that misses its deadline and never says so.
    """
    global _fg_cached
    while not _sampler_stop.is_set():
        try:
            _fg_cached = _foreground_is_app_now()
        except Exception:
            pass                        # keep the last good answer - `None`
                                         # means "no sampler", and that sends
                                         # the callback to the slow path
        _sampler_stop.wait(SAMPLE_BUSY_S if clients > 0 else SAMPLE_IDLE_S)
    _fg_cached = None


def _reinstall() -> None:
    """Put a fresh hook in place of the current one, on the hook thread.

    Install first, unhook second. A press landing between the two reaches the
    NEW hook first, and a swallowed press returns 1, which ends the chain - so
    the old hook cannot also count it. The other order would leave the feature
    dead until the next timer if the install failed.
    """
    global _hook, _proc_ref
    fresh_ref = HOOKPROC(_proc)
    fresh = user32.SetWindowsHookExW(WH_KEYBOARD_LL, fresh_ref, None, 0)
    if not fresh:
        return                          # keep the old one; try again next tick
    old_hook = _hook
    _hook, _proc_ref = fresh, fresh_ref
    if old_hook:
        user32.UnhookWindowsHookEx(old_hook)


def _pump() -> None:
    """Install on this thread and pump: LL callbacks need both, same thread."""
    global _hook, _proc_ref
    _proc_ref = HOOKPROC(_proc)
    hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, _proc_ref, None, 0)
    if not hook:
        return                          # start() reports False via _installed
    _hook = hook
    _installed.set()
    timer = user32.SetTimer(None, REINSTALL_TIMER_ID, REINSTALL_MS, None)
    msg = wintypes.MSG()
    try:
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            # The hook does its work in the callback. The only message that
            # matters here is our own timer: Windows may have deleted the hook
            # without a word, and a fresh one is the only way back.
            if msg.message == WM_TIMER and _hook is not None:
                _reinstall()
    finally:
        if timer:
            user32.KillTimer(None, timer)


def start() -> bool:
    """Start the hook thread. False means it is not running (and that is fine)."""
    global _thread
    if _hook is not None or (_thread is not None and _thread.is_alive()):
        return True
    if sys.platform != "win32" or user32 is None:
        return False
    if os.environ.get("SUPERTONIC_NO_TABHOOK") == "1":
        return False
    _installed.clear()
    _thread = threading.Thread(target=_pump, name="tabhook", daemon=True)
    _thread.start()
    _installed.wait(2.0)                # the install is fast; never block startup
    if _installed.is_set():
        _start_sampler()
    return _installed.is_set()


def _start_sampler() -> None:
    global _sampler
    if _sampler is not None and _sampler.is_alive():
        return
    _sampler_stop.clear()
    _sampler = threading.Thread(target=_sample_foreground,
                                name="tabhook-fg", daemon=True)
    _sampler.start()


def stop() -> None:
    """Unhook. Only tests call this; production kills the whole process."""
    global _hook, _sampler, _fg_cached
    _sampler_stop.set()
    if _sampler is not None:
        _sampler.join(timeout=2.0)
        _sampler = None
    _fg_cached = None                   # back to asking Windows in the caller
    if _hook is not None:
        user32.UnhookWindowsHookEx(_hook)
        _hook = None
        _installed.clear()