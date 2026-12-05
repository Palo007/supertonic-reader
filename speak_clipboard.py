"""Read the clipboard out loud with a hotkey.

Copy text anywhere in Windows, press Ctrl+Alt+S, and this speaks it through the
local Supertonic server.

    Ctrl+Alt+S   speak the clipboard
    Ctrl+Alt+P   pause / resume
    Ctrl+Alt+X   stop

Those three are only the starting point. `clipboard.json` can change them, and
can switch the whole thing off:

    "enabled": false,
    "hotkeys": { "speak": "ctrl+alt+s", "pause": "ctrl+alt+p",
                 "stop": "ctrl+alt+x" }

A hotkey is one or more of ctrl / alt / shift / win, then one key: a letter, a
digit, f1 to f24, num0 to num9, or space, enter, tab, esc, backspace, insert,
delete, home, end, pageup, pagedown, left, right, up, down. Windows needs at
least one modifier, so "s" on its own does not work.

The text is cut into sentences on the server and spoken one at a time, so the
first words start after about a second instead of after the whole clip.

Start it with `read-clipboard.bat` (no window) or run it here to see messages:
    .venv\\Scripts\\python.exe speak_clipboard.py

Settings live in `clipboard.json` next to this file. Delete it to get defaults.
"""

from __future__ import annotations

import ctypes
import io
import json
import os
import queue
import re
import sys
import tempfile
import time
import threading
import traceback
import wave
from ctypes import wintypes
from pathlib import Path
from urllib import error, request
from urllib.parse import quote

import clipboard_rich
import overlay
import ramp

HERE = Path(__file__).parent
CONFIG_PATH = HERE / "clipboard.json"
LOG_PATH = HERE / "hk.log"


def log(*parts: object) -> None:
    """Print, and also append the line to hk.log.

    run.bat starts this file with pythonw.exe, which has no console, so a bare
    print goes nowhere and every failure is silent. The log file is the only
    place a user can see why a hotkey did nothing.
    """
    line = " ".join(str(p) for p in parts)
    print(line)
    try:
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > 1_000_000:
            LOG_PATH.unlink()                    # keep it small, drop the old half
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    except OSError:
        pass                                     # a log must never break a read

DEFAULT_HOTKEYS = {
    "speak": "ctrl+alt+s",
    "pause": "ctrl+alt+p",
    "stop": "ctrl+alt+x",
    "summarize": "ctrl+alt+a",
}

DEFAULTS = {
    "server": "http://127.0.0.1:7860",
    "lang": "sk",
    "voice": "F1",
    "total_steps": 8,
    "speed": 1.8,
    "max_chars": 5000,
    "gap": 0.4,
    "enabled": True,
    "summarize_algorithm": "lsa",
    "summarize_ratio": 0.2,
    "summarize_sentences": 3,
    "summarize_length_mode": "fixed",
    "overlay_enabled": True,
    "overlay_rich": False,
    "overlay_skip_when_page_highlights": False,
    "overlay_rows": overlay.ROWS,
    "overlay_font_size": overlay.SIZE,
    "overlay_width": overlay.WIDTH,
    "hotkeys": dict(DEFAULT_HOTKEYS),
}

MAX_SERVER_CHARS = 5000     # the /api/speak limit in app.py
MAX_SUMMARIZE_CHARS = 50000   # the /api/summarize limit in app.py; over it the hotkey reports instead of summarizing
OVER_LIMIT_NOTICE = "The selected text exceeds summarization limits"
# Said in front of the reading when a summarize run cannot keep its promise.
# These runs used to be silent: the original went out with no voice and no
# line in hk.log, indistinguishable from a real summary. English like
# OVER_LIMIT_NOTICE - the notice is machine-made, the text behind it is not.
RAW_NOTICE = "Summary unavailable. Reading the original text."
FALLBACK_NOTICE = "AI summary unavailable. A local summary is read instead."
SHORT_NOTICE = "Text too short to summarize. Reading it in full."

TEMP_DIR = Path(tempfile.gettempdir()) / "supertonic_clipboard"
TEMP_DIR.mkdir(exist_ok=True)


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except ValueError as exc:
            log(f"clipboard.json is broken ({exc}); using defaults")
    else:
        CONFIG_PATH.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")
    cfg["max_chars"] = min(int(cfg["max_chars"]), MAX_SERVER_CHARS)
    cfg["gap"] = max(0.0, min(3.0, float(cfg.get("gap", 0.4))))
    cfg["enabled"] = bool(cfg.get("enabled", True))
    cfg["overlay_enabled"] = bool(cfg.get("overlay_enabled", True))
    cfg["overlay_rich"] = bool(cfg.get("overlay_rich", False))
    cfg["overlay_skip_when_page_highlights"] = bool(
        cfg.get("overlay_skip_when_page_highlights", False))
    # Clamped here as well as on the server, because this process reads
    # `clipboard.json` straight off the disk and a hand-edited 500 would make
    # a card taller than the screen it is supposed to float over.
    cfg["overlay_rows"] = overlay.clamp_rows(cfg.get("overlay_rows", overlay.ROWS))
    cfg["overlay_font_size"] = overlay.clamp_size(
        cfg.get("overlay_font_size", overlay.SIZE))
    cfg["overlay_width"] = overlay.clamp_width(
        cfg.get("overlay_width", overlay.WIDTH))
    try:
        cfg["summarize_algorithm"] = str(cfg.get("summarize_algorithm", "lsa")).lower()
    except Exception:
        cfg["summarize_algorithm"] = "lsa"
    if cfg["summarize_algorithm"] not in {"lsa", "lex-rank", "lexrank", "text-rank", "textrank", "text_rank", "luhn", "edmundson", "sum-basic", "sumbasic", "kl", "kl-sum", "reduction", "nim", "google", "openrouter", "local", "chain"}:
        cfg["summarize_algorithm"] = "lsa"
    try:
        cfg["summarize_ratio"] = max(0.05, min(0.5, float(cfg.get("summarize_ratio", 0.2))))
    except Exception:
        cfg["summarize_ratio"] = 0.2
    try:
        cfg["summarize_sentences"] = max(1, min(10, int(cfg.get("summarize_sentences", 3))))
    except Exception:
        cfg["summarize_sentences"] = 3
    from summarize import clamp_length_mode
    cfg["summarize_length_mode"] = clamp_length_mode(cfg.get("summarize_length_mode", "fixed"))
    keys = dict(DEFAULT_HOTKEYS)                 # a partial list keeps the rest
    if isinstance(cfg.get("hotkeys"), dict):
        keys.update({k: v for k, v in cfg["hotkeys"].items() if k in keys})
    cfg["hotkeys"] = keys
    return cfg


# --------------------------------------------------------------------------
# clipboard
# --------------------------------------------------------------------------

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002
user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.GlobalLock.restype = ctypes.c_void_p
kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
user32.GetClipboardData.restype = ctypes.c_void_p
kernel32.GlobalAlloc.restype = ctypes.c_void_p
kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
user32.SetClipboardData.restype = ctypes.c_void_p
user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]


def clipboard_text() -> str:
    """Return the clipboard as text, or "" if it holds something else."""
    for _ in range(10):                      # another app may hold it briefly
        if user32.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            return ""
        try:
            return ctypes.wstring_at(pointer)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


#: `CF_HTML`, registered by name because it has no fixed number. Windows
#: hands it back as UTF-8 BYTES with a small plain-text header, not as
#: UTF-16 like CF_UNICODETEXT - so this one cannot go through
#: `ctypes.wstring_at` and has to be read and decoded itself.
CF_HTML = user32.RegisterClipboardFormatW("HTML Format")


def clipboard_html() -> str:
    """The clipboard's HTML flavour, or "" when the source app left none.

    This is the whole reason rich text on the card was drawing nothing.
    Copy a heading out of a browser or a chat window and the plain flavour
    holds the words with every marker gone, while the HTML flavour - sitting
    on the same clipboard, at the same moment - still says `<h3>`. The reader
    only ever asked for the plain one.

    Every failure answers "" and the caller falls back to the plain text, so
    a clipboard this cannot read costs the formatting and nothing else.
    """
    if not CF_HTML:
        return ""
    for _ in range(10):                      # another app may hold it briefly
        if user32.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        return ""
    try:
        handle = user32.GetClipboardData(CF_HTML)
        if not handle:
            return ""
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            return ""
        try:
            return ctypes.string_at(pointer).decode("utf-8", "replace")
        except Exception:
            return ""
        finally:
            kernel32.GlobalUnlock(handle)
    except Exception:
        return ""
    finally:
        user32.CloseClipboard()


def set_clipboard_text(text: str) -> bool:
    """Put text on the clipboard as CF_UNICODETEXT. False on any failure."""
    data = text.encode("utf-16-le") + b"\x00\x00"
    for _ in range(10):                      # another app may hold it briefly
        if user32.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        return False
    try:
        user32.EmptyClipboard()
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not handle:
            return False
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            kernel32.GlobalFree(handle)
            return False
        try:
            ctypes.memmove(pointer, data, len(data))
        finally:
            kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)      # still ours on failure
            return False
        return True                          # the clipboard owns the handle now
    finally:
        user32.CloseClipboard()


# --------------------------------------------------------------------------
# Win32 INPUT structs (for SendInput) and clipboard/key state queries
# --------------------------------------------------------------------------

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002

VK_CONTROL = 0x11
VK_C = 0x43
VK_MENU = 0x12
VK_SHIFT = 0x10
VK_LWIN = 0x5B
VK_RWIN = 0x5C

# Every modifier that could still be down when the hotkey fires. Ctrl+C
# on top of a held Alt is Ctrl+Alt+C, which copies nothing.
MODIFIER_KEYS = (VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN)


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUTUNION),
    ]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.GetClipboardSequenceNumber.argtypes = []
user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = wintypes.SHORT


def simulate_ctrl_c() -> None:
    """Send Ctrl+C via SendInput (4-event pattern: Ctrl down, C down, C up, Ctrl up).

    If SendInput sends fewer than 4 events, a warning is printed and the
    function returns normally so the caller can fall back to another method.
    """
    arr = (INPUT * 4)()

    # Ctrl down
    arr[0].type = INPUT_KEYBOARD
    arr[0].u.ki.wVk = VK_CONTROL
    arr[0].u.ki.dwFlags = 0

    # C down
    arr[1].type = INPUT_KEYBOARD
    arr[1].u.ki.wVk = VK_C
    arr[1].u.ki.dwFlags = 0

    # C up
    arr[2].type = INPUT_KEYBOARD
    arr[2].u.ki.wVk = VK_C
    arr[2].u.ki.dwFlags = KEYEVENTF_KEYUP

    # Ctrl up
    arr[3].type = INPUT_KEYBOARD
    arr[3].u.ki.wVk = VK_CONTROL
    arr[3].u.ki.dwFlags = KEYEVENTF_KEYUP

    sent = user32.SendInput(4, ctypes.pointer(arr[0]), ctypes.sizeof(INPUT))
    if sent != 4:
        log(f"SendInput sent {sent}/4 events")


def modifiers_down() -> list[int]:
    """Which modifier keys are physically held right now."""
    return [vk for vk in MODIFIER_KEYS if user32.GetAsyncKeyState(vk) < 0]


def force_modifiers_up(keys: list[int]) -> int:
    """Tell Windows the given modifiers are up, without waiting for the user.

    A synthetic key-up for a key the user is still holding is safe: the later
    physical key-up simply repeats it. Doing nothing is not safe - a held Alt
    turns our Ctrl+C into Ctrl+Alt+C and the copy is lost.
    """
    if not keys:
        return 0
    arr = (INPUT * len(keys))()
    for i, vk in enumerate(keys):
        arr[i].type = INPUT_KEYBOARD
        arr[i].u.ki.wVk = vk
        arr[i].u.ki.dwFlags = KEYEVENTF_KEYUP
    return user32.SendInput(len(keys), ctypes.pointer(arr[0]), ctypes.sizeof(INPUT))


def copy_selected_text_or_fallback(
    timeout: float = 1.0, poll: float = 0.03, held_wait: float = 1.5
) -> str:
    """Copy the current selection with Ctrl+C and return the new clipboard text.

    If the selection does not change the clipboard (no selection, secure
    desktop, Ctrl+C rejected), the pre-existing clipboard text is returned
    instead so the caller still has something to read.
    """
    # SendInput serialization alone does not guarantee the physical Ctrl/Alt
    # keys are up, so wait for the user to release the hotkey - otherwise we
    # would inject Ctrl+C on top of held modifiers (Ctrl+Alt+C).
    #
    # Waiting 0.2 s and then giving up used to be the whole guard, and it broke
    # the feature for anyone who does not release a chord inside 200 ms - the
    # copy never happened and the old clipboard was read instead. So: wait
    # longer, and if the key is still down, push the modifiers up ourselves
    # rather than abandoning the copy.
    held_deadline = time.monotonic() + held_wait
    while time.monotonic() < held_deadline:
        if not modifiers_down():
            time.sleep(0.05)
            break
        time.sleep(0.02)
    else:
        still = modifiers_down()
        log(f"hotkey still held after {held_wait}s - releasing {len(still)} modifier(s)")
        force_modifiers_up(still)
        time.sleep(0.05)

    pre_seq = user32.GetClipboardSequenceNumber()
    pre_text = clipboard_text()
    # The HTML flavour has to be taken at the SAME moment as the text, and
    # stashed on the function rather than returned: `text_fn` is a test seam
    # whose stubs return a bare string, and this lane already carries a
    # verdict this way (`api_summarize.warning`). `_work` reads it back with
    # getattr, so a stub reports no markup instead of crashing.
    copy_selected_text_or_fallback.html = ""

    simulate_ctrl_c()

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(poll)
        if user32.GetClipboardSequenceNumber() != pre_seq:
            t = clipboard_text()
            if t.strip():
                log(f"copied selection ({len(t)} characters)")
                copy_selected_text_or_fallback.html = clipboard_html()
                return t
            # Seq changed but read failed/empty (non-text or transient lock):
            # one re-read after a short wait, then fall back to the old text.
            time.sleep(0.05)
            t2 = clipboard_text()
            if t2.strip():
                log(f"copied selection ({len(t2)} characters)")
                copy_selected_text_or_fallback.html = clipboard_html()
                return t2
            log("selection copied but held no text - using clipboard")
            copy_selected_text_or_fallback.html = clipboard_html()
            return pre_text

    # No clipboard change within timeout: no selection, or the window refused
    # our Ctrl+C. A window running as administrator refuses it when this
    # reader does not, so check that first if it never works anywhere.
    log(f"no selection copied in {timeout}s - using clipboard")
    copy_selected_text_or_fallback.html = clipboard_html()
    return pre_text

    # Accepted limitations: the (seq, text) snapshot is not atomic, and a seq
    # bump from an unrelated app between snapshot and poll is indistinguishable
    # from our copy.


# --------------------------------------------------------------------------
# audio player
#
# winsound can only start and purge a sound - there is no pause. MCI can
# pause and resume a wave file, and it is still stdlib-only through ctypes,
# so the player is built on that instead.
# --------------------------------------------------------------------------

winmm = ctypes.WinDLL("winmm")
winmm.mciSendStringW.argtypes = [
    wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_uint, wintypes.HWND,
]
ALIAS = "supertonicTTS"


def mci(command: str) -> str:
    buf = ctypes.create_unicode_buffer(128)
    if winmm.mciSendStringW(command, buf, 127, None):
        return ""                            # errors are not worth reporting here
    return buf.value.strip()


class Player:
    """Plays wave files, with pause and resume.

    Every MCI command runs on this one thread. MCI gives a device to the
    thread that opened it; the same command from any other thread answers
    "device not open" and quietly does nothing. Here the reading thread
    starts sentences while the hotkey thread pauses them, so both post their
    commands to this worker instead of calling MCI themselves.
    """

    def __init__(self):
        self._queue: "queue.Queue[tuple]" = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            command, arg, box, done = self._queue.get()
            try:
                box.append(self._do(command, arg))
            finally:
                done.set()

    def _do(self, command: str, arg: str) -> str:
        if command == "play":
            mci(f"close {ALIAS}")
            mci(f'open "{arg}" type waveaudio alias {ALIAS}')
            # Milliseconds, so `where` can be read as two plain numbers. MCI
            # otherwise answers in frames, whose size depends on the file.
            mci(f"set {ALIAS} time format milliseconds")
            return mci(f"play {ALIAS}")
        if command == "mode":
            return mci(f"status {ALIAS} mode")
        if command == "where":
            # Both halves in one trip: the reading card asks 12 times a
            # second and every trip costs the player thread a round of the
            # queue. An error from either gives "", which `where()` reads
            # back as "nowhere", never as a crash.
            return (mci(f"status {ALIAS} position") + " "
                    + mci(f"status {ALIAS} length"))
        return mci(f"{command} {ALIAS}")      # pause, resume, close

    def _send(self, command: str, arg: str = "") -> str:
        box: list[str] = []
        done = threading.Event()
        self._queue.put((command, arg, box, done))
        done.wait(10)
        return box[0] if box else ""

    def play(self, path: str) -> None:
        self._send("play", path)

    def mode(self) -> str:
        """"playing", "paused", "stopped", or "" once the file is closed."""
        return self._send("mode")

    def where(self) -> tuple[int, int]:
        """How far into the clip, and how long it is, in milliseconds.

        `(0, 0)` means "no answer" - no device open, or MCI declined. The
        reading card reads that as "do not move the cursor", so a clip whose
        length cannot be read simply shows no word cursor.
        """
        try:
            pos, length = self._send("where").split()
            return int(pos), int(length)
        except ValueError:
            return 0, 0

    def pause(self) -> None:
        self._send("pause")

    def resume(self) -> None:
        self._send("resume")

    def close(self) -> None:
        self._send("close")


player = Player()


# --------------------------------------------------------------------------
# talking to the server
# --------------------------------------------------------------------------

class ServerError(RuntimeError):
    pass


class PackMissing(ServerError):
    """The voice is fine; the files it needs are not here any more.

    A `ServerError` subclass on purpose, so every `except ServerError` in this
    file already handles it and nothing has to learn a new failure mode. What
    it adds is the pack: a removal never rewrites `clipboard.json`, so a saved
    voice outlives its files, and "install Kokoro again" is a far better thing
    to read than "HTTP 409".
    """

    def __init__(self, message: str, pack: str = "", bytes_total: int = 0):
        super().__init__(message)
        self.pack = pack
        self.bytes_total = bytes_total


def _pack_missing(body: str) -> PackMissing | None:
    """Turn a 409 body carrying a pack into a sentence a human can act on."""
    try:
        detail = json.loads(body).get("detail")
    except ValueError:
        return None
    if not isinstance(detail, dict) or not detail.get("pack"):
        return None
    size = int(detail.get("bytes") or 0)
    size_mb = f", {size / 1_000_000:.0f} MB" if size else ""
    return PackMissing(
        f"{detail.get('voice', 'That voice')} is not installed. "
        f"Install {detail.get('pack_label') or detail['pack']}{size_mb} "
        f"in the Voices tab.",
        pack=str(detail["pack"]), bytes_total=size)


def _call(server: str, path: str, payload: dict | None = None,
          timeout: int = 180) -> bytes:
    url = f"{server}{path}"
    if payload is None:
        req = request.Request(url)
    else:
        req = request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except error.HTTPError as exc:
        raw = exc.read()
        if exc.code == 409:
            missing = _pack_missing(raw.decode("utf-8", "replace"))
            if missing is not None:
                raise missing
        detail = raw[:200].decode("utf-8", "replace")
        raise ServerError(f"Server said no: HTTP {exc.code} {detail}")
    except OSError:
        raise ServerError(f"Cannot reach {server} - is run.bat running?")


def api_settings(server: str) -> dict:
    """Voice, language, quality, speed and gap, as set by the web page."""
    return json.loads(_call(server, "/api/settings", timeout=10))


# --------------------------------------------------------------------------
# The speed ceiling this PC can really deliver
# --------------------------------------------------------------------------
# Speed above an engine's own limit is an ffmpeg atempo pass on the server, so
# on a PC with no working ffmpeg the server delivers the limit and nothing
# more. This lane has to know that, and not only because of the number it
# logs: `_bake_ramp` divides the ramp curve by the TARGET speed, so a reader
# that believed 2.5x while hearing 1.5x would slow the opening of every read
# by two fifths too much. The server is still the truth about the audio; this
# is the truth this process reasons with.
_SPEED_CAP: dict = {"at": 0.0, "caps": {}, "default": ""}
_SPEED_CAP_TTL = 60.0            # a repair is minutes away, not milliseconds


def _speed_caps(server: str) -> tuple[dict, str]:
    """`({engine_id: cap}, default_engine_id)` from /api/config, cached.

    Never raises and never blocks a read: a server that will not answer
    reports no caps at all, which is exactly the behaviour this lane had
    before the ceiling existed.
    """
    now = time.time()
    if now - _SPEED_CAP["at"] < _SPEED_CAP_TTL:
        return _SPEED_CAP["caps"], _SPEED_CAP["default"]
    caps, default = {}, ""
    try:
        cfg = json.loads(_call(server, "/api/config", timeout=10))
        for eng in cfg.get("engines") or []:
            cap = eng.get("speed_cap")
            if isinstance(eng.get("id"), str) and isinstance(cap, (int, float)):
                caps[eng["id"]] = float(cap)
        default = str(cfg.get("default_engine") or "")
    except (ServerError, ValueError, TypeError, KeyError):
        pass
    _SPEED_CAP.update({"at": now, "caps": caps, "default": default})
    return caps, default


def capped_speed(server: str, voice: object, speed: float) -> float:
    """`speed`, held to what the voice's engine can deliver on this PC.

    A voice of "auto" - which is what this lane sends whenever the reader has
    not picked one - is read against the DEFAULT engine, because that is the
    engine `voice_for_lang()` reaches for first. It is a guess, so it can only
    ever be the same guess the Quick tab draws, and the server caps the audio
    either way.
    """
    caps, default = _speed_caps(server)
    if not caps:
        return speed
    name = str(voice or "")
    engine_id = name.split(":", 1)[0] if ":" in name else default
    cap = caps.get(engine_id)
    return min(speed, cap) if isinstance(cap, float) else speed


def api_summarize(server: str, text: str, lang: str) -> str:
    """Server-side summarize - NIM/Google/OpenRouter (key, model, prompt) lives on the server.

    The server answers 200 even when the lane it was asked for failed and LSA
    wrote the summary instead. This hotkey has no screen to show that on, so
    the verdict has to reach the history row - and `api_fn` is a test seam
    whose stubs take exactly (server, text, lang). So it comes back beside the
    string, on the function: `api_summarize.warning` / `.outcome` / `.attempts`,
    rewritten on every call (never stale), and simply absent on a stub (read
    with getattr, so a stub reports nothing rather than crashing).
    """
    data = json.loads(_call(server, "/api/summarize",
                            {"text": text, "lang": lang}, 300))
    api_summarize.warning = str(data.get("warning") or "")
    api_summarize.outcome = str(data.get("outcome") or "")
    api_summarize.attempts = int(data.get("attempts") or 0)
    # Which summarizer actually answered: matters for the ordered fallback,
    # where the lane asked for ("chain") is not the lane that spoke.
    api_summarize.algorithm = str(data.get("algorithm") or "")
    return (data.get("summary") or "").strip()


api_summarize.warning = ""
api_summarize.outcome = ""
api_summarize.attempts = 0


#: Under this many seconds of real sound a read is a key press, not a
#: listening session. The page uses the same floor before it reports, and the
#: stats endpoint uses it again when it reads the rows back.
LISTEN_FLOOR_SECONDS = 10.0


#: How often this lane tells the server it is alive. The server calls it dead
#: at HOTKEY_BEAT_GRACE times this, so a missed beat is not a verdict.
HEARTBEAT_SECONDS = 10

_beat_stop = threading.Event()


def api_hotkeys_alive(server: str, payload: dict, timeout: int = 2):
    """One beat. Never raises: a server that is down is the normal case here."""
    try:
        return _call(server, "/api/hotkeys/alive", payload, timeout)
    except Exception:
        return None


def start_heartbeat(cfg: dict, grabbed: dict, missing: list,
                    interval: float = HEARTBEAT_SECONDS):
    """Say "the hotkeys are up" every `interval` seconds, on its own thread.

    There is no other way to know. The keys live in a second process that the
    web page cannot see, so a dead reader and a working page looked exactly
    like a working app - you found out by pressing a key and hearing nothing.

    It carries WHICH keys were grabbed, because a partial grab is the other
    half of the same blindness: `speak` can be up while `summarize` is held by
    some other program, and nothing said so.

    Its own thread, so a slow or missing server never touches the pump, and a
    daemon, so it cannot hold the process open. The last beat says `leaving`,
    which turns the light off at once on a clean exit.
    """
    server = cfg.get("server", "")
    if not server:
        return None
    payload = {"pid": os.getpid(), "interval": float(interval),
               "hotkeys": dict(grabbed), "missing": list(missing)}

    def pulse() -> None:
        while not _beat_stop.is_set():
            api_hotkeys_alive(server, payload)
            _beat_stop.wait(interval)
        api_hotkeys_alive(server, dict(payload, leaving=True))

    thread = threading.Thread(target=pulse, name="hotkey-beat", daemon=True)
    thread.start()
    return thread


#: How long one inbox poll waits on the server. The socket timeout sits a
#: little above it, so a normal "nothing came" never looks like an error.
INBOX_WAIT_SECONDS = 25


class _GivenText:
    """A `text_fn` for handle_speak that answers with text it was handed.

    The browser extension's "read this article" arrives with no clipboard
    behind it; this is the same seam the tests use, carrying the article's
    HTML as its display-only shape.
    """

    def __init__(self, text: str, html: str = ""):
        self.text = text
        self.html = html

    def __call__(self) -> str:
        return self.text


def api_read_inbox(server: str, wait: float = INBOX_WAIT_SECONDS):
    """One long poll. The item as a dict, or None when nothing came."""
    raw = _call(server, f"/api/read-inbox?wait={wait:g}", timeout=int(wait) + 10)
    if not raw:
        return None                          # 204: nothing in the wait
    item = json.loads(raw.decode("utf-8", "replace"))
    return item if item.get("text") else None


def start_inbox(reader, cfg: dict):
    """Read what the browser extension sends, on its own thread.

    It goes through run_off_pump like a key press, so it is refused the same
    way while another press is still working, and a crash is logged, not
    silent. Errors back off: a server that is down is the normal case.
    """
    server = cfg.get("server", "")
    if not server:
        return None

    def poll() -> None:
        backoff = 1.0
        while not _beat_stop.is_set():
            try:
                item = api_read_inbox(server)
                backoff = 1.0
            except Exception:
                _beat_stop.wait(backoff)
                backoff = min(backoff * 2, 15.0)
                continue
            if item is None:
                continue
            text = str(item["text"])
            log(f"Browser: reading {len(text)} characters"
                + (f" of \"{item.get('title', '')[:60]}\"" if item.get("title") else "")
                + ".")
            run_off_pump(reader, handle_speak, reader,
                         _GivenText(text, str(item.get("html") or "")))

    thread = threading.Thread(target=poll, name="read-inbox", daemon=True)
    thread.start()
    return thread


def api_history_post(server: str, payload: dict, timeout: int = 2):
    """POST one history entry; never raises so speech never breaks."""
    try:
        return _call(server, "/api/history", payload, timeout)
    except Exception:
        return None


def history_id_of(raw) -> str:
    """The id out of a POST /api/history answer, or "" if there is none.

    Never raises: a lane that cannot learn its row id simply reports no
    listening numbers, which is a missing measurement, not a broken read.
    """
    try:
        if raw is None:
            return ""
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", "replace")
        if isinstance(raw, str):
            raw = json.loads(raw)
        return str(raw.get("id") or "") if isinstance(raw, dict) else ""
    except Exception:
        return ""


def api_history_patch(server: str, entry_id: str, playback: dict,
                      timeout: int = 3):
    """Attach what was heard to one row. Never raises.

    The hotkey lane has no screen, so this is the only place its listening
    figures can go. The server keeps the LARGER heard_seconds, so a late or
    repeated report is harmless and no ordering has to be guaranteed here.
    """
    if not server or not entry_id:
        return None
    url = f"{server}/api/history/{quote(str(entry_id), safe='')}"
    body = json.dumps({"playback": playback}).encode("utf-8")
    req = request.Request(url, data=body, method="PATCH",
                          headers={"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


#: Where the hotkey lane reports its position, for a browser extension to
#: pick up over SSE. Fixed rather than `cfg["server"]`: the wire contract
#: (`.kilo/plans/in-page-highlight-extension.md`) is local-only by design -
#: no CORS, no remote server setting to travel with it.
NOW_PLAYING_URL = "http://127.0.0.1:7860/api/now-playing"

#: Plain-JSON state read, not SSE: "is anybody listening, and did the page
#: already prove it found this read's text." Same host and port as
#: `NOW_PLAYING_URL`, same local-only contract.
NOW_PLAYING_STATE_URL = NOW_PLAYING_URL + "/state"

#: How long the card-skip watcher waits, after `start` is posted, for a
#: `match` report before giving up and opening the card late. Fixed here so
#: `clipboard.json`, the settings page and this file all agree on the name;
#: see `.kilo/plans/overlay-skip-when-page-highlights.md`.
CARD_GRACE_S = 2.5


def _post_now_playing_sync(payload: dict) -> None:
    """The actual POST. Only ever run on the daemon thread `post_now_playing`
    starts - never call this straight from the reading thread."""
    try:
        req = request.Request(
            NOW_PLAYING_URL, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with request.urlopen(req, timeout=2) as resp:
            resp.read()
    except Exception as exc:
        log(f"now-playing: {exc}")


_NP_QUEUE: "queue.Queue[dict]" = queue.Queue()
_NP_LOCK = threading.Lock()
_NP_THREAD: "threading.Thread | None" = None


def _now_playing_worker() -> None:
    """Send queued now-playing posts one at a time, in order. Never raises."""
    while True:
        try:
            payload = _NP_QUEUE.get()
            _post_now_playing_sync(payload)
        except Exception:
            pass


def post_now_playing(payload: dict) -> None:
    """Tell a possible browser extension where the hotkey lane is.

    Fire-and-forget on its own daemon thread, the same stance
    `Reader._report_async` already takes for the listening report: Stop is a
    hotkey and must answer instantly, so this function itself never blocks
    and never raises, whatever the network does - a dead server changes
    nothing about the audio.

    `SUPERTONIC_NO_NOWPLAYING=1` switches it off the same way
    `SUPERTONIC_NO_OVERLAY=1` switches the reading card off: no thread
    starts, and nothing is posted.
    """
    if os.environ.get("SUPERTONIC_NO_NOWPLAYING"):
        return
    # ONE worker, one queue: a thread per post let `segment` overtake `start`
    # and `resume` overtake `pause`, and the page then painted from stale
    # state. Posts leave in the order they were made.
    global _NP_THREAD
    _NP_QUEUE.put(payload)
    with _NP_LOCK:
        if _NP_THREAD is None or not _NP_THREAD.is_alive():
            _NP_THREAD = threading.Thread(target=_now_playing_worker,
                                          daemon=True)
            _NP_THREAD.start()


def _post_now_playing_safe(payload: dict) -> None:
    """Call `post_now_playing`, and swallow whatever it does.

    `post_now_playing` is built not to raise, but every call site on the
    reading thread treats that as a promise worth checking rather than one
    to lean on - a test double standing in for it, or some future change to
    it, must never be able to turn "no reports" into a broken read.
    """
    try:
        post_now_playing(payload)
    except Exception:
        pass


def _fetch_now_playing_state() -> dict | None:
    """GET `NOW_PLAYING_STATE_URL`, parsed - or `None` on any failure.

    The one HTTP call `page_is_listening()` and the card-skip watcher both
    make, kept short and swallowing: this runs on the reading thread (at
    card-open time) and on the watcher's own daemon thread, and neither may
    ever hang on a dead or slow server. A short timeout, not the `2` seconds
    `_post_now_playing_sync` allows itself, because this one sits in front
    of a decision about whether to show something the reader is waiting on.
    """
    try:
        with request.urlopen(NOW_PLAYING_STATE_URL, timeout=0.5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def page_is_listening() -> bool:
    """True only when the server reports at least one live listener.

    Any error, any timeout, any unparseable answer returns False - a server
    that did not answer has said nothing, and the safe answer is "open the
    card as usual", exactly as `.kilo/plans/overlay-skip-when-page-highlights.md`
    spells out.
    """
    try:
        state = _fetch_now_playing_state()
        if not state:
            return False
        return int(state.get("listeners") or 0) >= 1
    except Exception:
        return False


# --------------------------------------------------------------------------
# real word times for the browser highlight
#
# The page estimates where each word falls (extension/word-estimate.js). When
# a page is listening, the forced aligner the web page already ships times the
# words of each sentence from the very clip this lane plays, and the rows ride
# on the `segment` post. Docs: docs/briefs/hotkey-lane-forced-aligner.findings.md
# --------------------------------------------------------------------------

#: Seconds the align thread waits for work before it exits - and gives the
#: ~340 MB model back if THIS lane was the one that loaded it.
ROWS_IDLE_S = 60.0


def _rows_wanted(live: dict, listening=None) -> bool:
    """Whether this read should be aligned at all - decided once per read.

    False costs nothing: no thread, no model, no request. `word_highlight` is
    the outer master switch. `word_timing_accurate` is deliberately NOT asked:
    that setting belongs to the web page's own lane. Only a listening browser
    page uses these rows today - the reading card still estimates - so a read
    nobody is watching is never aligned. The aligner lives in the server
    process, so the separate-process hotkey reader never aligns, and a model
    that is not on disk is never downloaded here: the estimate stays.
    """
    if not live.get("word_highlight", True):
        return False
    if not _in_server():
        return False
    try:
        import aligner
        if not aligner.is_ready():
            log("Word rows: the aligner model is not installed; "
                "the page estimates the words.")
            return False
    except Exception:
        return False
    return bool((listening or page_is_listening)())


def _in_server() -> bool:
    """True when the server module is loaded in THIS process (see
    `aligner._app_attr`). The aligner needs it for ffmpeg, and importing the
    whole app from the standalone reader would be the wrong price."""
    main = sys.modules.get("__main__")
    return "app" in sys.modules or hasattr(main, "_resolve_ffmpeg")


def _engine_for(voice: str, lang: str):
    """The engine that will speak `voice` (or the stand-in the server picks
    for "auto"), or None when it cannot be told."""
    try:
        import aligner
        if not voice or voice == "auto":
            voice = aligner._app_attr("voice_for_lang")(lang)
        return aligner._app_attr("engine_for")(voice)
    except Exception:
        return None


def _spoken_words(words: list[str], lang: str, voice: str = "") -> list[str]:
    """`words` as the voice says them. Mirrors the server
    (`app._supertonic_spoken_tokens`): Slovak is softened and respelled only
    for an engine that reads letters (no native G2P), so a Piper or Kokoro
    voice keeps the plain spellings. Same count in and out, or the plain
    words come back."""
    if lang == "sk":
        try:
            import slovak
            eng = _engine_for(voice, lang)
            if eng is not None and lang not in eng.capabilities.native_g2p:
                said = slovak.engine_fixes(slovak.soften(" ".join(words)),
                                           eng.id).split()
                if len(said) == len(words):
                    return said
        except Exception:
            pass
    return words


def align_rows(audio: bytes, segment: str, lang: str,
               voice: str = "") -> list[dict]:
    """`{w, start, end}` seconds for each word of `segment` in the clip
    `audio`, or `[]` - never a guess - when the clip cannot honestly carry
    them. One row per `segment.split()` word, so the page can map them by
    position. Raises nothing the caller must handle."""
    words = segment.split()
    if not words:
        return []
    try:
        import aligner
        import numpy as np
        with wave.open(io.BytesIO(audio), "rb") as src:
            channels, width = src.getnchannels(), src.getsampwidth()
            rate = src.getframerate()
            frames = src.readframes(src.getnframes())
        if width != 2 or not rate:
            return []
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            x = x.reshape(-1, channels).mean(axis=1)
        spans = aligner.align(x, rate, _spoken_words(words, lang, voice))
    except Exception as exc:                     # noqa: BLE001
        log(f"Word rows: {type(exc).__name__}: {exc}")
        return []
    if len(spans) != len(words):
        return []
    return [{"w": w, "start": round(float(s), 3), "end": round(float(e), 3)}
            for w, (s, e) in zip(words, spans)]


def tidy_lines(text: str) -> str:
    """Tidy clipboard text WITHOUT throwing its layout away.

    This used to be `" ".join(text.split())`, which is one line of code and
    two quiet losses. `structure.annotate()` on the server is the only step
    that still sees the markdown, and it reads the LAYOUT - so a text with
    every newline removed came back with every pause weight at 1.0, and the
    heading and paragraph pauses this lane was supposed to get never arrived.
    The second loss is the reading card: `display` is built from the same
    annotated text, so a heading it could have drawn was never marked as one.

    So the tidy now works a line at a time: runs of spaces and tabs inside a
    line collapse, trailing space goes, and a run of blank lines is cut to
    ONE - two newlines, which is exactly the run `structure.py` reads as
    "blank line" and the server's own `_collapse_whitespace` caps at too.
    """
    lines = [re.sub(r"[ {t}]+".format(t=chr(9)), " ", ln).strip()
             for ln in str(text).replace(chr(13) + chr(10), chr(10))
                                .replace(chr(13), chr(10)).split(chr(10))]
    out: list[str] = []
    for ln in lines:
        if ln or (out and out[-1]):
            out.append(ln)
    while out and not out[-1]:
        out.pop()
    return chr(10).join(out).strip()


def api_segments(server: str, text: str,
                 lang: str = "sk", voice: str | None = None) -> tuple[list[str], list[float], list[str]]:
    """Sentences to read, how long to wait after each one, and the resolved
    language of each one. The server also applies the pronunciation list
    here, once, on the whole text - before it is cut up.

    The second list is a multiple of the gap slider, not seconds: a line break,
    a blank line and a heading each ask for a longer wait. An older server
    sends no such list, and then every wait is one gap, as it always was.

    The third list is one resolved language per sentence, used to switch
    voice mid-run on mixed-language text (see `Reader._synth_loop`). An
    older server sends no `langs` either, so it falls back to the language
    the whole request resolved to, repeated for every sentence - the same
    single-language behaviour as before.

    The fourth is `display`: the same sentences with the markdown markers
    still on them, aligned one for one with the spoken ones. The server has
    built it for the web reading view since the rich editor shipped; this
    lane threw it away until the card learned to draw it. An older server
    sends none, and then the card draws the spoken text, as it always did.
    """
    data = json.loads(
        _call(server, "/api/segments",
              # D9 zero-waste (todo-11): the hotkey Reader has no timing UI
              # in ANY mode, so it never wants word rows — the server skips
              # every timing backend and serves all-[].
              {"text": text, "lang": lang, "timings": False,
               # the voice lets the server size the pieces for its engine
               # (a slow engine gets a short first piece); absent = as before
               **({"voice": voice} if voice and voice != "auto" else {})}, 60)
    )
    segments = data["segments"]
    pauses = data.get("pauses") or [1.0] * len(segments)
    resolved = data.get("detected_lang") or lang
    langs = data.get("langs") or [resolved] * len(segments)
    display = data.get("display") or list(segments)
    if len(display) != len(segments):
        display = list(segments)     # misaligned is worse than unformatted
    return segments, pauses, langs, display


def api_speak(server: str, text: str, live: dict,
              ramp_elapsed: float | None = None) -> bytes:
    """One sentence as WAV bytes.

    `ramp_elapsed` is seconds of this read ALREADY HEARD. The server turns it
    into the opening slow-down (see `ramp.py`); None means no ease-in. The
    curve is not written here on purpose - the web page and this lane would
    then have to agree with the server forever.
    """
    body = {
        "text": text,
        "lang": live["lang"],
        "voice": live["voice"],
        "total_steps": live["total_steps"],
        "speed": live["speed"],
        # these sentences came from /api/segments, already respelled; a second
        # pass could fire a rule on another rule's output
        "bypass_respelling": True,
        # D9 zero-waste: the hotkey has no timing UI in ANY mode, so it never
        # wants word rows here either. /api/segments already says False; this
        # is the other half — without it `synthesize()` took the Kokoro timed
        # path for every EN sentence the hotkey read (C1).
        "timings": False,
    }
    # Expressive controls saved on the page (Libra only; the server ignores
    # them for any other engine). Sent only when set, so a read without them
    # is the same request, and the same cache key, as before.
    style = str(live.get("expressive_style") or "").strip()
    if style:
        body["style"] = style
        pace = str(live.get("expressive_pace") or "").strip()
        if pace:
            body["pace"] = pace
    if ramp_elapsed is not None:
        body["ramp_elapsed"] = ramp_elapsed
    return _call(server, "/api/speak", body)


# --------------------------------------------------------------------------
# reader: one thread makes sentences, another plays them
# --------------------------------------------------------------------------

LOOKAHEAD = 2       # sentences made ahead of the one you are hearing


def _wav_seconds(path) -> float:
    """How long a written sentence lasts. 0.0 for anything unreadable, which
    only means the ease-in clock runs a touch slow - never that speech stops."""
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except Exception:
        return 0.0


# --------------------------------------------------------------------------
# the ease-in, baked into the samples
# --------------------------------------------------------------------------
#
# MCI plays a file at the speed it was made, so this lane could only ever
# change speed at a sentence boundary - and the first step was a jump you
# could hear. `stretch.py` (WSOLA overlap-add, the family ffmpeg's `atempo`
# belongs to - NOT resampling, which would raise the voice about nine
# semitones) moves the rate every ~12 ms INSIDE one clip, so the hotkey lane
# now rides the same continuous curve the page rides on `playbackRate`.
#
# The clip is fetched at the reader's PLAIN target speed - `ramp_elapsed` is
# not sent while baking - and the bake only ever slows the opening DOWN, from
# `threshold / target` back up to 1.0. Three things fall out of that one
# choice:
#
#   * the audio cache keys on speed, so a sentence is ONE entry instead of one
#     per ramp step, and reading the same text twice hits it;
#   * once the ramp is over nothing is touched at all, so the rest of every
#     read is byte for byte what it was before;
#   * the engine still makes the speed it is best at making. The stretcher
#     only borrows back the part the ear has not caught up with yet.
#
# Every fallback lands on the OLD behaviour, never on no ease-in: if numpy or
# `stretch.py` cannot be imported, `_wants_bake()` says no before the request
# goes out and the server steps the ramp per sentence exactly as it used to.

_STRETCH: tuple | None = None            # (numpy, stretch), imported once
_STRETCH_FAILED = False


def _stretcher() -> tuple | None:
    """numpy and `stretch.py`, imported on first use. None if unavailable.

    Imported lazily and not at the top of this file because `pythonw.exe`
    starts it for the hotkeys: a reader who never ramps should not pay
    numpy's import time to find that out.
    """
    global _STRETCH, _STRETCH_FAILED
    if _STRETCH is None and not _STRETCH_FAILED:
        try:
            import numpy
            import stretch
        except Exception as exc:                 # pragma: no cover - env only
            _STRETCH_FAILED = True
            log(f"No time-stretcher ({exc}); the ease-in steps per sentence.")
        else:
            _STRETCH = (numpy, stretch)
    return _STRETCH


def _num(value: object, fallback: float) -> float:
    """A setting as a float. Anything unreadable is the default."""
    try:
        return float(value)                      # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback


def _ramp_window(live: dict) -> tuple[float, float, float]:
    """`(target, threshold, seconds)` for this reader, defaults filled in."""
    return (_num(live.get("speed"), 1.0),
            _num(live.get("ramp_threshold"), ramp.RAMP_THRESHOLD_DEFAULT),
            _num(live.get("ramp_seconds"), ramp.RAMP_SECONDS_DEFAULT))


def _wants_bake(elapsed: float, live: dict) -> bool:
    """Should THIS sentence be baked?

    Asked before the sentence is requested, because the answer decides
    whether `ramp_elapsed` is sent: the server must not also ramp a clip this
    lane is about to ramp itself.
    """
    if not live.get("ramp_enabled", True):
        return False
    target, threshold, seconds = _ramp_window(live)
    if target <= threshold or seconds <= 0 or elapsed >= seconds:
        return False                             # nothing left to ease in
    return _stretcher() is not None


def _bake_ramp(audio: bytes, elapsed: float, live: dict) -> bytes:
    """`audio` with its opening slowed down, on the `ramp.py` curve.

    `elapsed` is seconds of this read ALREADY HEARD, so the curve continues
    across sentence boundaries instead of restarting at every full stop.

    Raises nothing. A clip it cannot read is handed back as it came: a
    sentence spoken at the wrong speed beats a sentence not spoken.
    """
    if not _wants_bake(elapsed, live):
        return audio                             # outside the ramp window
    np, stretch = _stretcher()                   # _wants_bake proved it loads
    target, threshold, seconds = _ramp_window(live)
    try:
        with wave.open(io.BytesIO(audio), "rb") as src:
            channels, width = src.getnchannels(), src.getsampwidth()
            rate = src.getframerate()
            frames = src.readframes(src.getnframes())
    except Exception:
        log("Ease-in: unreadable clip, played as it came.")
        return audio
    if channels != 1 or width != 2 or not rate:
        return audio                             # not ours to rewrite
    x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) < stretch.FRAME + stretch.SEARCH + stretch.HOP_SYN:
        return audio                             # too short for one hop

    def rate_at(heard: float) -> float:
        """A slow-down factor, `threshold/target` up to 1.0.

        `step=0` because nothing here is a cache key - the clip was already
        fetched - so this lane gets the page's continuous curve, not the
        0.05 quantised one the cache needs.
        """
        want = ramp.speed_at(target, elapsed + heard, threshold, seconds, step=0)
        return want / target

    try:
        out, _mapping = stretch.stretch(x, rate, rate_at)
    except Exception:
        log("Ease-in bake failed; sentence played at full speed.")
        log(traceback.format_exc())
        return audio
    if out.size == 0:
        return audio
    pcm = (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(rate)
        dst.writeframes(pcm)
    return buf.getvalue()


class _LateCardHandle:
    """Stands in for `card` in `_play_loop` while a skip decision is still
    pending, so a card opened late still gets `_play_loop`'s live
    highlighting instead of sitting there frozen where it first appeared.

    `_play_loop` only ever asks a `card` two things - `.at(seg, frac)` on
    every playing poll, `.hide()` once at the end - and does so purely
    because `card is not None`; it knows nothing about the skip/late-open
    feature, and must not have to. This object is never `None`, so
    `_play_loop` polls exactly as it does for a real card, but each call is
    a no-op until `reader._live_card` is actually armed - which `_show_card`
    does the moment `_open_late` (or, for that matter, an immediate open)
    really shows one. The forwarding is checked fresh every call, so the
    late card starts following the read on its very next poll after it
    opens, with no change needed to `_play_loop` itself.
    """

    def __init__(self, reader: "Reader") -> None:
        self._reader = reader

    def at(self, seg: int, frac: float) -> None:
        live = self._reader._live_card
        if live is not None:
            live.at(seg, frac)

    def hide(self) -> None:
        live = self._reader._live_card
        if live is not None:
            live.hide()


class Reader:
    """Speaks a text sentence by sentence, with pause, resume and stop.

    Every new read bumps `gen`. Threads from an older read see the change and
    give up, so pressing the hotkey twice never leaves two voices talking.

    Voice, language, quality, speed and gap come from the web page, and are
    asked for again before every sentence. Move a slider mid-read and the
    change lands within a sentence or two: only sentences not yet made can
    take a new voice or speed, and the reader never works more than
    LOOKAHEAD sentences ahead so that wait stays short. The gap is read at
    the moment it starts, so it changes right away.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg                       # server address, size limit
        self.live = {k: cfg[k] for k in
                     ("lang", "voice", "total_steps", "speed", "gap",
                      "summarize_algorithm", "summarize_ratio", "summarize_sentences")}
        self.live["summarize_length_mode"] = cfg.get("summarize_length_mode", "fixed")
        # Asked for with a default rather than taken from `cfg`, so a caller
        # holding an older settings dict still builds a Reader.
        self.live["overlay_enabled"] = bool(cfg.get("overlay_enabled", True))
        self.live["overlay_rich"] = bool(cfg.get("overlay_rich", False))
        self.live["overlay_skip_when_page_highlights"] = bool(
            cfg.get("overlay_skip_when_page_highlights", False))
        self.live["overlay_rows"] = overlay.clamp_rows(
            cfg.get("overlay_rows", overlay.ROWS))
        self.live["overlay_font_size"] = overlay.clamp_size(
            cfg.get("overlay_font_size", overlay.SIZE))
        self.live["overlay_width"] = overlay.clamp_width(
            cfg.get("overlay_width", overlay.WIDTH))
        #: values decided once per run and held against `refresh()`.  On
        #: "auto" the language is detected from the whole text, so every
        #: sentence must keep that answer - and the voice remembered for it.
        self.pinned: dict = {}
        #: whether `_synth_loop` may move `pinned["lang"]` between sentences
        #: for mixed-language text.  Set by `_pin_lang_and_voice()`.
        self.may_switch_lang = False
        self.lock = threading.Lock()
        self.gen = 0
        self.files: dict[int, str] = {}      # index -> path, "" means it failed
        #: index -> aligner rows for the clip that was played. Filled by the
        #: align thread only; a sentence with no entry is estimated.
        self.rows: dict[int, list] = {}
        #: The `gen` of the read that asked for rows (0 = none): decided once
        #: per read by `_rows_wanted`, so a gated-off read never queues a job.
        self.rows_gen = 0
        self._rows_gate_gen = 0              # the gen `rows_gen` was decided for
        self._align_q: "queue.Queue[tuple]" = queue.Queue()
        self._align_thread: "threading.Thread | None" = None
        self.total = 0
        self.at = 0                          # sentence being played
        self.pauses: list[float] = []        # wait after each, in gap units
        self.paused = False
        self.active = False
        #: Ease-in clock: seconds of THIS read already turned into audio.
        #: `_synth_loop` walks the sentences in order, so the running total of
        #: what it has written is exactly what the listener will have heard by
        #: the time the next sentence starts.
        self.ramp_acc = 0.0
        #: What the CURRENT read is being heard as. Replaced whole by
        #: `start()`, never edited in place across runs, so a late report for
        #: the finished read can never land on the one that replaced it.
        self.listen = self._new_listen()
        #: Opaque id of the CURRENT read, for `/api/now-playing`. Minted
        #: whole by `start()`, same reasoning as `self.listen` above: a late
        #: post from a finished read must carry the OLD id, never the new
        #: one, so the server can tell the two apart and drop the stale one.
        self.np_session = ""
        #: The session `_open_card` skipped the card for, and the sentences
        #: it would have shown - "" when nothing is skipped. Read by the
        #: watcher thread to reopen the SAME card late, and to tell "this
        #: read's skip" from a stale one left by an earlier read.
        self._card_skipped_session = ""
        self._skip_segments: list[str] = []
        self._skip_displays: list[str] | None = None
        #: The card actually on screen for the CURRENT read, or `None` -
        #: set by `_show_card`, the one place a card really goes up, so both
        #: an immediate open and a late one (`_open_late`) arm it the same
        #: way. `_LateCardHandle` reads this every poll so a card opened
        #: late still gets `_play_loop`'s live highlighting instead of
        #: sitting there frozen where it first appeared.
        self._live_card = None

    @staticmethod
    def _new_listen() -> dict:
        """A fresh listening record. One per read."""
        return {"hist_id": "", "heard": 0.0, "words": 0, "played": 0,
                "total": 0, "speed": 1.0, "seg_words": []}

    def attach_history(self, entry_id: str) -> None:
        """Name the history row this read belongs to.

        Called AFTER `start()`, because the row is posted once the reader is
        already working. An empty id simply means nothing will be reported.
        """
        self.listen["hist_id"] = str(entry_id or "")

    def _report_listening(self, listen: dict) -> None:
        """Attach what was heard to that row. Never raises, never blocks long."""
        try:
            if not listen or not listen.get("hist_id"):
                return
            heard = round(float(listen.get("heard") or 0.0), 1)
            if heard < LISTEN_FLOOR_SECONDS:
                return
            total = int(listen.get("total") or 0)
            played = int(listen.get("played") or 0)
            api_history_patch(self.cfg.get("server", ""), listen["hist_id"], {
                "speed": float(listen.get("speed") or 1.0),
                "heard_seconds": heard,
                "words_heard": int(listen.get("words") or 0),
                "segments_played": played,
                "segments_total": total,
                "finished": bool(total and played >= total),
            })
        except Exception:
            pass

    def _report_async(self, listen: dict) -> None:
        """Report on a thread, so Stop never waits for the network."""
        if not listen or not listen.get("hist_id"):
            return
        threading.Thread(target=self._report_listening, args=(listen,),
                         daemon=True).start()

    def refresh(self) -> None:
        """Take the newest slider values; keep the old ones if the server is busy."""
        try:
            fetched = api_settings(self.cfg["server"])
        except (ServerError, ValueError):
            fetched = {}
        # Locked: `_synth_loop` (its own thread) and `_hold()` (the `_work`
        # thread, via `_play_loop`) both call `refresh()`, and both read
        # `self.live` straight afterwards - an unlocked `.update()` here
        # could race a snapshot taken there.
        with self.lock:
            self.live.update(fetched)
            self.live.update(self.pinned)    # a pinned run wins over the sliders
            voice, speed = self.live.get("voice"), _num(self.live.get("speed"), 1.0)
        # The ceiling, last of all: the pin decides the voice, and the voice
        # decides the ceiling. Held on `live` rather than at the request, so
        # the ease-in bake, the reading card and the listening figures all
        # reason with the speed the listener really gets. Outside the lock:
        # it is a network call, and the lock must not sit through one.
        try:
            speed = capped_speed(self.cfg["server"], voice, speed)
        except Exception:
            return
        with self.lock:
            self.live["speed"] = speed

    # ---- control -------------------------------------------------------

    def stop(self) -> None:
        # Taken before the generation is bumped: this is the read that is
        # ending, and `start()` is about to hand `self.listen` to the next one.
        ending = self.listen
        ending_session = self.np_session
        with self.lock:
            self.gen += 1
            self.paused = False
        player.close()
        # A queue push and nothing more. Stop is delivered by the hotkey pump,
        # and the pump must answer instantly - it may not wait on a window.
        overlay.CARD.hide()
        self._report_async(ending)
        if ending_session:
            _post_now_playing_safe({"event": "stop", "session": ending_session})

    def toggle_pause(self) -> None:
        mode = player.mode()
        stamp = time.time()   # when the key was pressed, not when the post leaves
        if mode == "playing":
            player.pause()
            self.paused = True
        elif mode == "paused":
            player.resume()
            self.paused = False
        else:
            self.paused = not self.paused    # caught in the gap between sentences
        log("Paused." if self.paused else "Playing.")
        if self.np_session:
            _post_now_playing_safe({
                "event": "pause" if self.paused else "resume",
                "session": self.np_session,
                "at": stamp,
            })

    def start(self, text: str, html: str = "") -> None:
        """Read *text*. `html` is the clipboard's HTML flavour, if it had one.

        It is display-only: `_work` uses it to work out the SHAPE of the text
        for the reading card, never to change the words. A caller with no
        clipboard behind it - a summary, a test - passes nothing and gets
        exactly the old behaviour.
        """
        self.stop()
        self._clear_temp()
        self.pinned = {}
        with self.lock:
            self.gen += 1
            gen = self.gen
            self.files = {}
            self.rows = {}
            self.rows_gen = 0
            self.total = 0
            self.at = 0
            self.pauses = []
            self.active = True
            self._live_card = None       # a new read arms its own card, never the last one's
            self.ramp_acc = 0.0          # a new read eases in again
            self.listen = self._new_listen()
            self.np_session = os.urandom(4).hex()
        threading.Thread(target=self._work, args=(gen, text, html),
                         daemon=True).start()

    # ---- workers -------------------------------------------------------

    def _pin_lang_and_voice(self, text: str) -> None:
        """Settle this run's language and the voice remembered for it.

        The language is detected here rather than left to the server because
        `/api/segments` and every `/api/speak` after it must agree on one
        answer for the whole run.

        The *voice* is only settled here when the user has actually picked one
        for this language.  Otherwise it is left as "auto" and the server
        answers, because choosing a stand-in needs to know which languages
        each installed voice speaks - and only the engines know that.  A voice
        the user picked for English must not be handed Slovak text, which is
        exactly what one shared `voice` used to do.

        This also decides `may_switch_lang`: whether `_synth_loop` is allowed
        to move the language half of this same pin between sentences, for
        text that mixes languages.  That is only safe when nothing more
        specific than "let the server decide" is pinned - an explicit
        language, a remembered or explicit voice, or the off switch all mean
        one voice for the whole run, exactly as before this feature existed.
        """
        requested_lang = self.live.get("lang", "en")
        auto_mode = requested_lang == "auto"
        lang = requested_lang
        if auto_mode:
            lang = _detect_lang_safe(text) or "en"
        switch_allowed = self.live.get("auto_voice_switch", True)
        if not switch_allowed:
            # Off means off here too: pin the settings' own voice and never
            # send "auto", so the server has no remembered-per-language voice
            # to fall back to for this run.
            voice = self.live.get("voice") or "auto"
        else:
            voice = (self.live.get("voices") or {}).get(lang) or "auto"
        self.pinned = {"lang": lang, "voice": voice}
        self.live.update(self.pinned)
        self.may_switch_lang = auto_mode and voice == "auto" and bool(switch_allowed)

    def _work(self, gen: int, text: str, html: str = "") -> None:
        try:
            text = tidy_lines(text)
            if not text:
                log("Clipboard has no text.")
                return
            if len(text) > self.cfg["max_chars"]:
                text = text[: self.cfg["max_chars"]]
                log(f"Text was cut to {self.cfg['max_chars']} characters. "
                      f"Use the Long text tab for anything bigger.")

            self.refresh()
            self._pin_lang_and_voice(text)
            try:
                segments, pauses, langs, displays = api_segments(
                    self.cfg["server"], self._markup_for(text, html),
                    self.live["lang"],
                    **({"voice": self.live["voice"]}
                       if self.live.get("voice") not in (None, "", "auto") else {}))
            except (ServerError, ValueError, KeyError) as exc:
                log(exc)
                return
            if gen != self.gen:
                return

            with self.lock:
                self.total = len(segments)
                self.pauses = pauses
            log(f"Reading {len(text)} characters in {len(segments)} sentences.")

            # The listening record for THIS run, captured once. A later
            # start() swaps self.listen; this thread keeps the one it began
            # with, so two overlapping runs cannot mix their numbers.
            listen = self.listen
            listen["total"] = len(segments)
            listen["speed"] = float(self.live.get("speed", 1.0) or 1.0)
            listen["seg_words"] = [len(seg.split()) for seg in segments]

            # Same capture, same reason: a late now-playing post from a
            # finished read must carry the OLD session, never one a newer
            # start() has since minted. Carried on `listen` - not a new
            # `_play_loop` parameter - because `listen` is already the one
            # object this thread hands that method for exactly this purpose.
            session = self.np_session
            listen["np_session"] = session
            listen["segments"] = list(segments)
            if session:
                # `display`: the rich markdown-ish sentences when the server
                # sent as many of them as there are spoken ones, `[]`
                # otherwise - the same length check `_open_card` makes below,
                # but falling back to nothing rather than to `segments`,
                # because this field is empty-or-real, never a stand-in.
                display = (list(displays)
                          if displays and len(displays) == len(segments)
                          else [])
                _post_now_playing_safe({"event": "start", "session": session,
                                       "segments": list(segments),
                                       "display": display})

            card = self._open_card(segments, displays, session)
            if card is None and session and self._card_skipped_session == session:
                # Only when THIS read's card was actually skipped: a normal
                # open (setting off, or no listener) already has its card up
                # and must never get a second, late one. `_play_loop` gets a
                # `_LateCardHandle` rather than `None`, so if `_open_late`
                # shows a real card later, this read's own `_play_loop` call
                # keeps driving it live - see `_LateCardHandle`.
                card = _LateCardHandle(self)
                threading.Thread(target=self._watch_for_match,
                                 args=(gen, session), daemon=True).start()
            threading.Thread(target=self._synth_loop, args=(gen, segments, langs),
                             daemon=True).start()
            self._play_loop(gen, listen, card)
        finally:
            if gen == self.gen:
                self.active = False

    def _markup_for(self, text: str, html: str) -> str:
        """The text to send, with its shape put back - or the text unchanged.

        Almost nothing anybody copies carries markdown markers. Copy a
        heading out of a browser or a chat window and the plain clipboard
        holds the words with the shape stripped off, which is why rich mode
        drew nothing at all until this existed. `clipboard_rich` finds the
        shape again: the HTML flavour of the same clipboard first, because
        that is what the source app really meant, and the line layout only
        when there is no HTML.

        Three guards, and each one is a way this could change what is SAID:

        - **rich off changes nothing.** No parse, no markers, byte for byte
          the old request. This is a display feature and it is allowed to
          cost nothing when it is switched off;
        - **`preprocess_enabled` off blocks it too.** That switch is what
          strips the markers before the engine sees them. With it off a
          heading would be read out as "hash hash Big Title", so the markers
          must not be added in the first place;
        - **`same_words()` is the last word.** `pick_markup` only returns a
          version that says exactly the same words as the plain text, so a
          converter that lost a paragraph or spelled a URL out loud is
          refused and the plain text goes as it always did.
        """
        if not self.live.get("overlay_rich", False):
            return text
        if not self.live.get("preprocess_enabled", True):
            return text
        try:
            markup, source = clipboard_rich.pick_markup(text, html)
        except Exception:
            log("Reading the text's shape failed; reading it as plain text.")
            log(traceback.format_exc())
            return text
        if not markup:
            return text
        log(f"Card: shape taken from the {source}.")
        return markup

    def _open_card(self, segments: list[str], displays: list[str] | None = None,
                   session: str = ""):
        """Put the reading card up, or return None when it is skipped.

        Off (`overlay_enabled` False) is not "a hidden window". Nothing is
        shown, no thread starts, and `_play_loop` never asks `player.where()`
        - so a reader who does not want the card pays nothing at all for it.
        That is the same stance the `timings: False` on `/api/segments` and
        `/api/speak` already takes, and both of those are untouched by this
        feature: the word cursor is estimated here from the clip MCI is
        already playing, never from a server row.

        `overlay_skip_when_page_highlights` is a second, narrower reason to
        return None: a guess, made on a live listener count, that a browser
        page is about to show these same words. `_work` remembers the guess
        by session and starts a watcher that reopens the card late if the
        guess turns out wrong - see `_watch_for_match`.
        """
        if not self.live.get("overlay_enabled", True):
            return None
        if self.live.get("overlay_skip_when_page_highlights", False):
            # Not `page_is_listening()`: that helper swallows its own
            # exception, and FIX 2 needs the short error text logged here -
            # this is the one place a dead or slow state endpoint is
            # actually decided, not just failed open silently.
            try:
                state = _fetch_now_playing_state()
                listening = bool(state) and int(state.get("listeners") or 0) >= 1
            except Exception as exc:
                log(f"Card: state check failed ({exc}); opening the card.")
                return self._show_card(segments, displays)
            if listening:
                self._card_skipped_session = session
                self._skip_segments = segments
                self._skip_displays = displays
                log("Card: skipped for now - a page reports it is listening.")
                return None
            log("Card: opening - no page reports it is listening.")
        return self._show_card(segments, displays)

    def _show_card(self, segments: list[str], displays: list[str] | None = None):
        """The part of opening the card that always actually shows it.

        Split out of `_open_card` so the watcher can call exactly this, with
        no risk of re-running the skip guess a second time.
        """
        rich = bool(self.live.get("overlay_rich", False))
        # `displays` is the same sentences with the markdown still on them,
        # already aligned one for one by the server. Rich off asks for the
        # spoken text, so off is byte for byte what this lane did before -
        # the whole point of having a switch.
        shown = list(displays) if (rich and displays and
                                   len(displays) == len(segments)) else segments
        card = overlay.CARD
        card.show(shown,
                  highlight=bool(self.live.get("word_highlight", True)),
                  # `Overlay.show()` now coerces speed itself, inside the
                  # try/except that keeps a bad value from ever reaching the
                  # reading thread - only the falsy-value fallback is ours.
                  speed=self.live.get("speed", 1.0) or 1.0,
                  rows=overlay.clamp_rows(self.live.get("overlay_rows", overlay.ROWS)),
                  rich=rich,
                  size=overlay.clamp_size(
                      self.live.get("overlay_font_size", overlay.SIZE)),
                  width=overlay.clamp_width(
                      self.live.get("overlay_width", overlay.WIDTH)))
        # The chokepoint FIX 3 needs: whichever path called this - an
        # immediate open or `_open_late` - `_play_loop`'s `_LateCardHandle`
        # (armed only for a skipped read) reads this every poll, so a card
        # that opens late picks up live highlighting on its very next poll
        # instead of sitting there frozen at sentence zero.
        self._live_card = card
        return card

    def _watch_for_match(self, gen: int, session: str) -> None:
        """Reopen a skipped card late if *session* never proves the page
        found the text within `CARD_GRACE_S`.

        Daemon thread, one per read, started only when `_open_card` actually
        skipped this session's card. The content script runs in every tab
        and every frame, so on any read most report `matched: 0` (no
        selection in that frame) and at most one reports the real number -
        and those reports arrive over time, not all at once. So this polls
        for the WHOLE grace window and keeps only the HIGHEST `matched` seen
        for *session*; it may only exit early on a positive result, the one
        answer no later report can improve on. An early zero from some idle
        tab must never open the card on a read the real tab is highlighting
        fine - that is exactly what deciding only at the deadline prevents.

        Opens late when the window closes with either no report at all for
        *session*, or the best one seen still says `matched == 0`. Every
        failure - a raising poll, a dead server, a stale read - lands on
        "the card opens", never on "no card and no highlight": the one rule
        this whole feature must not break. Exceptions are swallowed and
        logged one line, the same stance `post_now_playing` takes, because
        this must never touch the reading thread or the hotkey pump.
        """
        try:
            deadline = time.monotonic() + CARD_GRACE_S
            reported = False
            best_matched: int | None = None
            best_total = None
            while True:
                if gen != self.gen or session != self.np_session:
                    return          # the read has moved on; open nothing
                state = _fetch_now_playing_state()
                if (state and state.get("session") == session
                        and state.get("match_at")):
                    reported = True
                    matched = int(state.get("matched") or 0)
                    if best_matched is None or matched > best_matched:
                        best_matched = matched
                        best_total = state.get("segments_total")
                    if matched > 0:
                        log(f"Card: staying away - matched {matched} of "
                            f"{state.get('segments_total')}.")
                        return      # proven: the page really did show it -
                                    # cannot be improved on, so stop early
                if time.monotonic() >= deadline:
                    break
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
            if gen != self.gen or session != self.np_session:
                return
            if reported:
                log(f"Card: opening late - matched {best_matched} of "
                    f"{best_total}.")
            else:
                log("Card: opening late - no report.")
            self._open_late(session)
        except Exception as exc:
            log(f"now-playing watcher failed ({exc}); opening the card.")
            try:
                if gen == self.gen and session == self.np_session:
                    self._open_late(session)
            except Exception:
                pass

    def _open_late(self, session: str) -> None:
        """Show the card `_open_card` skipped for *session*, once.

        The caller (`_watch_for_match`) has already logged exactly which
        branch decided this - the numbers, or "no report" - so this stays
        quiet and just shows it, through `_show_card`, the same chokepoint
        an immediate open uses. That is also what arms `self._live_card`,
        so `_play_loop`'s `_LateCardHandle` starts forwarding this read's
        live position to it on the very next poll.
        """
        if session != self._card_skipped_session:
            return                   # a newer read already claimed the skip
        self._card_skipped_session = ""
        self._show_card(self._skip_segments, self._skip_displays)

    def _synth_loop(self, gen: int, segments: list[str], langs: list[str]) -> None:
        for i, segment in enumerate(segments):
            while gen == self.gen and i - self.at > LOOKAHEAD:
                time.sleep(0.05)             # do not run far ahead of the ear
            if gen != self.gen:
                return
            # Anything this thread fails to catch kills it without a word -
            # pythonw has no stderr - and `_play_loop` then waits for
            # `self.files[i]` forever with the card stuck on screen. So every
            # failure marks the sentence as failed, which the player skips.
            try:
                if not self._synth_one(gen, i, segment, langs):
                    return
            except Exception:
                log(f"Sentence {i + 1} failed:")
                log(traceback.format_exc())
                with self.lock:
                    self.files[i] = ""

    def _synth_one(self, gen: int, i: int, segment: str, langs: list[str]) -> bool:
        """Make sentence *i* and file it. False = stop this run."""
        # `refresh()` re-reads the sliders every sentence and then hands
        # the win back to `self.pinned` - the only way a mid-paragraph
        # language swap can survive that is to move the pin itself
        # rather than fight it, exactly like the original single-language
        # pin.  The voice stays "auto", so the server's own
        # `voice_for_lang()` picks the right voice for this language.
        if self.may_switch_lang and i < len(langs) and langs[i] != self.pinned.get("lang"):
            self.pinned["lang"] = langs[i]
        self.refresh()
        # A snapshot, not `self.live` itself: `_hold()` runs `refresh()`
        # too, on the `_work` thread, and re-reading the live dict after
        # the network round trip below could see `ramp_enabled` flip
        # mid-flight - baking on top of a ramp the server was already
        # asked for, or dropping the one it wasn't. One dict, taken once,
        # keeps the pre-request and post-response bake decisions in
        # agreement for this sentence.
        with self.lock:
            live = dict(self.live)
        # Asked BEFORE the request: baking means fetching the clip at the
        # plain target speed, so the server must not ramp it as well.
        baking = _wants_bake(self.ramp_acc, live)
        try:
            audio = api_speak(self.cfg["server"], segment, live,
                              ramp_elapsed=None if baking else self.ramp_acc)
        except PackMissing as exc:
            # Every sentence of this run would fail the same way, so say
            # it once and stop rather than printing the same line forty
            # times. The pinned voice is gone for the whole paragraph.
            log(str(exc))
            self.stop()
            return False
        except ServerError as exc:
            log(f"Sentence {i + 1} failed: {exc}")
            with self.lock:
                self.files[i] = ""
            return True
        if gen != self.gen:
            return False
        if baking:
            audio = _bake_ramp(audio, self.ramp_acc, live)
        # Made again every time: the folder is made once at start-up, and a
        # temp clean-up that deletes it later made every read after that
        # hang on its first sentence.
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        path = TEMP_DIR / f"seg{i:04d}.wav"
        path.write_bytes(audio)
        # Measured on the file that will actually be PLAYED, so a baked
        # clip - which is longer than the one the server sent - spends
        # the ramp clock at the rate the ear really hears it.
        self.ramp_acc += _wav_seconds(path)
        with self.lock:
            self.files[i] = str(path)
        # Sentence 1 is already on its way to the speaker and is estimated
        # anyway, so the gate (a state request) is asked only after it.
        if i >= 1 and self.np_session:
            # Word rows are optional. Whatever goes wrong here must never cost
            # the reader this sentence's audio, so it is swallowed and logged
            # and the page estimates the words instead.
            try:
                if self._rows_gate_gen != gen:
                    self._rows_gate_gen = gen
                    self.rows_gen = gen if _rows_wanted(live) else 0
                if self.rows_gen == gen:
                    # The bytes just written, i.e. the clip that will be PLAYED.
                    self._queue_rows(gen, i, audio, segment,
                                     self.pinned.get("lang") or "en",
                                     self.pinned.get("voice") or live.get("voice") or "")
            except Exception as exc:                 # noqa: BLE001
                self.rows_gen = 0                    # stop trying for this read
                log(f"Word rows: {type(exc).__name__}: {exc}")
        return True

    def _queue_rows(self, gen: int, i: int, audio: bytes, segment: str,
                    lang: str, voice: str = "") -> None:
        """Hand a finished clip to the ONE align thread. Never waits."""
        with self.lock:
            self._align_q.put((gen, i, audio, segment, lang, voice))
            if self._align_thread is None:
                self._align_thread = threading.Thread(
                    target=self._rows_worker, name="word-rows", daemon=True)
                self._align_thread.start()

    def _rows_worker(self) -> None:
        """Align queued clips in order, off the synth thread and the hotkey
        pump, so Stop stays instant. A job from an older read is dropped
        unread; one already running cannot be cancelled and its rows are
        thrown away on arrival (at most ~0.7 s of wasted CPU).

        Exits after `ROWS_IDLE_S` without work. If the model was NOT resident
        before this lane's first align it unloads it then, under the lock -
        the app's own policy is "resident while in use" - and leaves it alone
        if it was already loaded.
        """
        before = None        # was the model resident before OUR first align?
        while True:
            try:
                gen, i, audio, segment, lang, voice = self._align_q.get(
                    timeout=ROWS_IDLE_S)
            except queue.Empty:
                # Decided and done under the lock: a clip queued now finds
                # either this worker still here or no worker at all, never a
                # new worker whose model this one then drops.
                with self.lock:
                    if not self._align_q.empty():
                        continue
                    self._align_thread = None
                    if before is False:
                        try:
                            import aligner
                            aligner.unload()
                        except Exception:
                            pass
                return
            if gen != self.gen:
                continue
            try:
                import aligner
                if before is None:
                    before = aligner.is_loaded()
                rows = align_rows(audio, segment, lang, voice)
            except Exception:
                continue
            if rows:
                with self.lock:
                    if gen == self.gen:
                        self.rows[i] = rows

    def _play_loop(self, gen: int, listen: dict | None = None, card=None) -> None:
        listen = self.listen if listen is None else listen
        i = 0
        while True:
            if gen != self.gen:
                return
            with self.lock:
                total = self.total
                path = self.files.get(i)
                self.at = i
            if i >= total:
                break
            if path is None:                 # not made yet - wait for it
                time.sleep(0.05)
                continue

            if path:                         # "" means that sentence failed
                session = listen.get("np_session") or ""
                words, duration = [], 0.0
                if session:
                    # Never lets a bad read of the clip - or anything else -
                    # reach the reading thread: no report is the worst this
                    # can do, exactly like the listening report beside it.
                    try:
                        texts = listen.get("segments") or []
                        words = texts[i].split() if i < len(texts) else []
                        duration = _wav_seconds(path)
                    except Exception:
                        words, duration = [], 0.0
                player.play(path)
                if session:
                    # Stamped AFTER the sound has started, so the page's word
                    # clock begins when the voice does, not when MCI began
                    # opening the file.
                    post = {
                        "event": "segment", "session": session,
                        "index": i, "duration": duration,
                        "words": words, "at": time.time(),
                    }
                    # Real word times, only if the align thread already has
                    # them - never waited for, so this sentence is estimated
                    # when it does not. One row per word or none at all.
                    with self.lock:
                        rows = self.rows.get(i)
                    if rows and len(rows) == len(words):
                        post["rows"] = rows
                        how = "aligner rows"
                    elif rows:
                        how = f"estimate (aligner gave {len(rows)} rows for {len(words)} words)"
                    else:
                        how = "estimate (no aligner rows yet)"
                    log(f"Word cursor: sentence {i + 1} uses {how}.")
                    _post_now_playing_safe(post)
                last = time.monotonic()
                time.sleep(0.15)             # give MCI a moment to say "playing"
                while gen == self.gen:
                    mode = player.mode()
                    now = time.monotonic()
                    # Only real sound counts. A pause spends no listening
                    # time, and neither does the gap between two sentences -
                    # the same rule the browser's ease-in clock follows, so
                    # both lanes divide by the same kind of seconds.
                    if mode == "playing":
                        listen["heard"] += now - last
                        if card is not None:
                            # Only while there is really sound. A pause holds
                            # the cursor where it is, which is what a reader
                            # coming back to a paused read needs to see.
                            pos, length = player.where()
                            if length > 0:
                                card.at(i, pos / length)
                    last = now
                    if mode not in ("playing", "paused", "seeking"):
                        break
                    time.sleep(0.08)
                if gen != self.gen:
                    return
                # Words count when a sentence ENDS, never part way, so the
                # number can under-report but never over-report.
                words = listen.get("seg_words") or []
                if i < len(words):
                    listen["words"] += words[i]

            i += 1
            listen["played"] = i
            if i < total and not self._hold(gen, self._pause_after(i - 1)):
                return

        if gen == self.gen:
            player.close()
            if card is not None:
                card.hide()
            self._report_async(listen)
            session = listen.get("np_session") or ""
            if session:
                _post_now_playing_safe({"event": "stop", "session": session})
            log("Done.")

    def _pause_after(self, i: int) -> float:
        """How many gaps to wait after sentence *i*."""
        with self.lock:
            if 0 <= i < len(self.pauses):
                return self.pauses[i]
        return 1.0

    def _hold(self, gen: int, weight: float = 1.0) -> bool:
        """Silence between sentences. Freezes while paused. False = cancelled.

        *weight* is the layout's word on the length: 1 gap after a sentence,
        more after a line break, a blank line or a heading.
        """
        self.refresh()                       # the gap slider may have just moved
        end = time.monotonic() + self.live["gap"] * weight
        while gen == self.gen and (time.monotonic() < end or self.paused):
            time.sleep(0.05)
        return gen == self.gen

    def _clear_temp(self) -> None:
        for f in TEMP_DIR.glob("seg*.wav"):
            try:
                f.unlink()
            except OSError:
                pass                         # still open somewhere; harmless


# --------------------------------------------------------------------------
# global hotkeys
# --------------------------------------------------------------------------

MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN = 0x0001, 0x0002, 0x0004, 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
HOTKEY_SPEAK, HOTKEY_STOP, HOTKEY_PAUSE = 1, 2, 3
HOTKEY_SUMMARIZE = 4

MOD_NAMES = {
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN, "windows": MOD_WIN,
}

KEY_NAMES = {
    "space": 0x20, "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B,
    "escape": 0x1B, "backspace": 0x08, "insert": 0x2D, "delete": 0x2E,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
}
KEY_NAMES.update({f"f{n}": 0x6F + n for n in range(1, 25)})      # F1..F24
KEY_NAMES.update({f"num{n}": 0x60 + n for n in range(0, 10)})    # numpad 0..9


def parse_hotkey(text: str) -> tuple[int, int] | None:
    """"ctrl+alt+s" -> (modifier bits, key code). None if it makes no sense."""
    parts = [p.strip().lower() for p in str(text).split("+") if p.strip()]
    if not parts:
        return None
    mods, key = 0, None
    for part in parts:
        if part in MOD_NAMES:
            mods |= MOD_NAMES[part]
        elif key is not None:
            return None                      # two normal keys is not a hotkey
        elif part in KEY_NAMES:
            key = KEY_NAMES[part]
        elif len(part) == 1 and part.isalnum():
            key = ord(part.upper())
        else:
            return None
    if key is None or mods == 0:             # Windows needs at least one modifier
        return None
    return mods | MOD_NOREPEAT, key


def pretty_hotkey(text: str) -> str:
    return "+".join(p.strip().capitalize() for p in str(text).split("+"))


#: A hotkey is held by a thread, and Windows only gives it back when that
#: thread has finished dying. run.bat kills the previous reader and starts
#: this one in the same breath, so the first grab can lose a race with a
#: corpse. One failed grab used to end the whole lane - silently, because
#: pythonw.exe has no console. So: try again for a few seconds first.
REGISTER_ATTEMPTS = 12
REGISTER_DELAY_S = 0.25


def register(cfg: dict, action: str, hotkey_id: int,
             attempts: int = REGISTER_ATTEMPTS,
             delay: float = REGISTER_DELAY_S) -> bool:
    """Grab one hotkey, retrying a dying predecessor out. False = not grabbed."""
    raw = cfg["hotkeys"][action]
    combo = parse_hotkey(raw)
    if combo is None:
        log(f"Hotkey for {action} is not valid: {raw!r} - skipped.")
        return False
    for attempt in range(max(1, attempts)):
        if user32.RegisterHotKey(None, hotkey_id, combo[0], combo[1]):
            if attempt:
                log(f"Grabbed {pretty_hotkey(raw)} on try {attempt + 1}.")
            return True
        if attempt + 1 < attempts:
            time.sleep(delay)
    # One fewer sleep than attempts: the last try is never followed by a
    # wait, so `attempts * delay` overstated how long this actually took.
    log(f"Could not grab {pretty_hotkey(raw)} after "
        f"{max(0, attempts - 1) * delay:.0f}s - another program uses it.")
    return False


def handle_speak(reader, text_fn=copy_selected_text_or_fallback):
    """Speak clipboard content via the given text function (testable seam)."""
    text = text_fn()
    # Taken off the function, not out of a return value: `text_fn` is a test
    # seam whose stubs answer with a bare string, so a stub reports no markup
    # rather than breaking. The same stance `api_summarize.warning` takes.
    reader.start(text, getattr(text_fn, "html", "") or "")
    try:
        server = reader.cfg.get("server", "")
        if server:
            algo = reader.live.get("summarize_algorithm",
                                   reader.cfg.get("summarize_algorithm", "lsa"))
            raw = api_history_post(server, {"origin": "key", "action": "speak",
                                            "algorithm": algo, "text": text},
                                   timeout=2)
            # The row exists now, so the reader can say afterwards what was
            # really heard of it. Without this the hotkey lane - which has no
            # screen - would never appear in the listening figures at all.
            reader.attach_history(history_id_of(raw))
    except Exception:
        pass


def _detect_lang_safe(text: str) -> str | None:
    """Try standalone detect_lang; fall back to None so caller defaults to en."""
    try:
        from detect_lang import detect_lang  # standalone, NOT from app
        return detect_lang(text)
    except Exception:
        return None


def handle_summarize(reader, text_fn=copy_selected_text_or_fallback,
                     summarize_fn=None, api_fn=None):
    """Summarize then speak via the given seams (testable).

    Unlike the speak hotkey, summarize never leaves a trace in the
    clipboard: whatever the selection copy put there is put back before
    this returns.
    """
    if summarize_fn is None:
        from summarize import summarize_text as summarize_fn  # type: ignore[assignment]  # lazy
    if api_fn is None:
        api_fn = api_summarize

    # The clipboard alone can settle this run: an over-limit text sitting
    # there means the only possible outcome is the notice, so take that path
    # without sending Ctrl+C into whatever window has focus (an editor with
    # nothing selected copies the whole current line and would be read out).
    pre_text = clipboard_text()
    if len(pre_text) > MAX_SUMMARIZE_CHARS:
        log(f"Summarize skipped: clipboard holds {len(pre_text)} chars, "
              f"over the {MAX_SUMMARIZE_CHARS}-character limit.")
        reader.start(OVER_LIMIT_NOTICE)
        return

    pre_seq = user32.GetClipboardSequenceNumber()
    text = None
    try:
        text = text_fn()
        if not text.strip():
            return

        if len(text) > MAX_SUMMARIZE_CHARS:
            log(f"Summarize skipped: {len(text)} chars exceeds {MAX_SUMMARIZE_CHARS}")
            reader.start(OVER_LIMIT_NOTICE)
            return

        raw = reader.live.get("lang", reader.cfg.get("lang", "en"))
        if raw == "auto":
            lang = _detect_lang_safe(text) or "en"
        else:
            lang = raw

        algo = reader.live.get("summarize_algorithm", reader.cfg.get("summarize_algorithm", "lsa"))
        warning = ""
        outcome = ""
        attempts = 0
        try:
            if algo in ("nim", "google", "openrouter", "local", "chain"):
                # key/model/prompt (and the local model) live on the server;
                # only the server may hold them
                summary = api_fn(reader.cfg["server"], text, lang)
                warning = str(getattr(api_fn, "warning", "") or "")
                outcome = str(getattr(api_fn, "outcome", "") or "")
                attempts = int(getattr(api_fn, "attempts", 0) or 0)
                if algo == "chain":
                    algo = str(getattr(api_fn, "algorithm", "") or "") or algo
                if not summary:
                    raise ServerError("server returned an empty summary")
            else:
                from summarize import target_sentences
                ratio = reader.live.get("summarize_ratio", reader.cfg.get("summarize_ratio", 0.2))
                summary = summarize_fn(
                    text,
                    lang=lang,
                    algorithm=algo,
                    ratio=ratio,
                    # the same count the server's /api/summarize would ask for
                    sentences=target_sentences(
                        text,
                        reader.live.get("summarize_length_mode", reader.cfg.get("summarize_length_mode", "fixed")),
                        ratio,
                        reader.live.get("summarize_sentences", reader.cfg.get("summarize_sentences", 3))),
                )
        except Exception as exc:  # noqa: BLE001
            summary = text
            # There is no screen on this lane, so the row is the only place
            # this can be said. Without it the card shows a summary that is
            # byte-equal to the original and looks like a short text.
            warning = f"{algo} failed, read the original instead: {exc}"
            outcome = "raw"

        # Every run that cannot keep the summarize promise now says so twice:
        # in hk.log (this lane has no screen) and as one spoken line in front
        # of the reading. Before this, all three paths were silent - the
        # original went out indistinguishable from a real summary. History
        # keeps the clean summary; the row already carries the warning field.
        notice = ""
        if outcome == "raw":
            notice = RAW_NOTICE
            log(f"Summarize failed ({warning or 'no summary produced'}), "
                f"speaking original with a notice")
        elif warning:
            notice = FALLBACK_NOTICE
            log(f"Summarize fell back: {warning}")
        elif summary.strip() == text.strip():
            notice = SHORT_NOTICE
            log(f"Summarize passed the text through unchanged "
                f"({len(text)} chars) - reading it in full")

        # A retry that worked never reaches `notice`: this run read a real AI
        # summary, and FALLBACK_NOTICE would deny it out loud.
        if attempts > 1 and outcome == "ok":
            log(f"Summarize recovered after {attempts} attempts")

        reader.start(f"{notice} {summary}" if notice else summary)
        try:
            server = reader.cfg.get("server", "")
            if server:
                raw = api_history_post(server,
                                       {"origin": "key", "action": "summarize",
                                        "algorithm": algo, "text": text,
                                        "summary": summary,
                                        "warning": warning or None,
                                        "outcome": outcome or None}, timeout=2)
                reader.attach_history(history_id_of(raw))
        except Exception:
            pass
    finally:
        # Put the user's clipboard back. Our own Ctrl+C is the only change
        # that counts, and only while the captured text is still sitting
        # there - if something else was copied meanwhile, leave it alone.
        if (text is not None and pre_text and text != pre_text
                and user32.GetClipboardSequenceNumber() != pre_seq
                and clipboard_text() == text):
            set_clipboard_text(pre_text)
            log("Clipboard restored.")


# --------------------------------------------------------------------------
# the worker lane
#
# GetMessageW is the only thing that hears a hotkey, and it hears nothing
# while the loop is busy. That used to make Ctrl+Alt+A deafen every key for
# as long as the summary took - up to the 300 s limit on api_summarize, and
# routinely 30-80 s on the local model. Stop could not stop it, because Stop
# is delivered by the same loop.
#
# So slow work moves here and the loop only dispatches. Stop and pause stay on
# the loop: they are two variable writes and they must answer instantly.
# --------------------------------------------------------------------------

_work_lock = threading.Lock()
_work_busy = False
_stop_pressed_at = 0.0          # monotonic stamp of the last Stop press


def _note_stop_pressed() -> None:
    global _stop_pressed_at
    _stop_pressed_at = time.monotonic()


def run_off_pump(reader, fn, *args) -> bool:
    """Run one slow handler on a worker thread. False = refused as busy.

    One slot on purpose. A second press cannot be queued, because a press
    acted on a minute late reads a selection the user has long moved on from;
    and it cannot run beside the first, because both drive the one clipboard.
    The refusal is logged, so hk.log says why a press did nothing.
    """
    global _work_busy
    with _work_lock:
        if _work_busy:
            log(f"Busy with the previous hotkey - {getattr(fn, '__name__', fn)} "
                f"ignored. Press the stop hotkey to clear it.")
            return False
        _work_busy = True

    def body() -> None:
        global _work_busy
        started = time.monotonic()
        try:
            fn(*args)
            # A Stop pressed while this was working could not reach the read
            # it was aimed at - the read did not exist yet. Honour it now,
            # before the first sentence comes back from the server.
            if _stop_pressed_at > started:
                reader.stop()
                log("Stop arrived while working - the new read was dropped.")
        except Exception as exc:                 # noqa: BLE001
            # Without this the exception left main()'s loop, the finally gave
            # every hotkey back, and the process ended. pythonw.exe has no
            # console, so that was completely silent: the web page kept
            # working and the keys simply stopped, for good.
            log(f"{getattr(fn, '__name__', fn)} crashed: {type(exc).__name__}: {exc}")
            log(traceback.format_exc().strip())
        finally:
            with _work_lock:
                _work_busy = False

    threading.Thread(target=body, name="hotkey-work", daemon=True).start()
    return True


def main() -> int:
    cfg = load_config()

    if not cfg["enabled"] and "--once" not in sys.argv:
        log('Clipboard reader is off ("enabled": false in clipboard.json).')
        return 0

    reader = Reader(cfg)

    if "--once" in sys.argv:                 # for testing without hotkeys
        reader.start(clipboard_text())        # --once keeps direct clipboard read for tests
        while reader.active:
            time.sleep(0.2)
        return 0

    return hotkey_lane(cfg, reader)


def hotkey_lane(cfg: dict, reader) -> int:
    """Grab the keys and pump WM_HOTKEY until WM_QUIT. Both modes run this.

    RegisterHotKey(None, ...) ties a key to the calling thread's queue, so
    this must run start to finish on one thread: the process's main thread
    as a separate program, or the "hotkeys" thread inside the server.
    """
    if not register(cfg, "speak", HOTKEY_SPEAK):
        return 1                             # without speak there is no point
    # Which keys really answered. A partial grab is normal - another program
    # can hold one combo - and the web page has no other way to learn it.
    grabbed = {"speak": pretty_hotkey(cfg["hotkeys"]["speak"])}
    missing = []
    for action, hotkey_id in (("stop", HOTKEY_STOP), ("pause", HOTKEY_PAUSE),
                              ("summarize", HOTKEY_SUMMARIZE)):
        if register(cfg, action, hotkey_id):
            grabbed[action] = pretty_hotkey(cfg["hotkeys"][action])
        else:
            missing.append(action)
    beat_thread = start_heartbeat(cfg, grabbed, missing)
    start_inbox(reader, cfg)

    log(f"Ready. Server {cfg['server']}.")
    log("  Voice, language, quality, speed and gap follow the Quick tab")
    log("  in the web page, and change while it is reading.")
    log(f"  {pretty_hotkey(cfg['hotkeys']['speak']):<11} speak selection or clipboard")
    log(f"  {pretty_hotkey(cfg['hotkeys']['summarize']):<11} summarize selection or clipboard")
    log(f"  {pretty_hotkey(cfg['hotkeys']['pause']):<11} pause / resume")
    log(f"  {pretty_hotkey(cfg['hotkeys']['stop']):<11} stop")
    log("  Ctrl+C      quit")

    msg = wintypes.MSG()
    try:
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message != WM_HOTKEY:
                continue
            # Every branch is guarded. An error here used to fall straight
            # through to the finally below, which hands the hotkeys back and
            # ends the process - the whole lane lost to one bad press.
            try:
                if msg.wParam == HOTKEY_SPEAK:
                    run_off_pump(reader, handle_speak, reader)
                elif msg.wParam == HOTKEY_SUMMARIZE:
                    run_off_pump(reader, handle_summarize, reader)
                elif msg.wParam == HOTKEY_PAUSE:
                    reader.toggle_pause()
                elif msg.wParam == HOTKEY_STOP:
                    _note_stop_pressed()
                    reader.stop()
                    log("Stopped.")
            except Exception as exc:             # noqa: BLE001
                log(f"Hotkey handler crashed: {type(exc).__name__}: {exc}")
                log(traceback.format_exc().strip())
    except KeyboardInterrupt:
        pass
    finally:
        _beat_stop.set()                     # the last beat says "leaving"
        if beat_thread is not None:
            # Bounded: api_hotkeys_alive's own 2s socket timeout caps the
            # POST, so a hung network call cannot stop the process exiting -
            # it only means the "leaving" beat did not make it out in time.
            beat_thread.join(timeout=3.0)
        reader.stop()
        user32.UnregisterHotKey(None, HOTKEY_SPEAK)
        user32.UnregisterHotKey(None, HOTKEY_SUMMARIZE)
        user32.UnregisterHotKey(None, HOTKEY_STOP)
        user32.UnregisterHotKey(None, HOTKEY_PAUSE)
    return 0


# --------------------------------------------------------------------------
# inside the server
#
# The lane used to be a second program (pythonw speak_clipboard.py) that
# run.bat started, killed and waited out. That cost a process, ~42 MB, and a
# whole class of start-up races: the new reader losing Ctrl+Alt+S to a dying
# old one, or outliving the server it talks to. As a thread of the server it
# starts and dies with it. It still talks to the server over HTTP - the same
# calls, now answered by this process - so nothing else had to change.
# SUPERTONIC_HOTKEYS_EXTERNAL=1 brings the separate program back.
# --------------------------------------------------------------------------

WM_QUIT = 0x0012
WM_USER = 0x0400
_lane_thread: threading.Thread | None = None
_lane_tid = 0
user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT,
                                      wintypes.WPARAM, wintypes.LPARAM]


def start_in_server() -> bool:
    """Run the hotkey lane as a thread of this process. False = not started."""
    global _lane_thread
    if _lane_thread is not None and _lane_thread.is_alive():
        return True
    if os.environ.get("SUPERTONIC_NO_CLIPBOARD") == "1":
        return False
    cfg = load_config()
    if not cfg["enabled"]:
        log('Clipboard reader is off ("enabled": false in clipboard.json).')
        return False

    def body() -> None:
        global _lane_tid
        # A thread has no message queue until it calls a USER function, and
        # PostThreadMessageW to a queueless thread is simply lost. Make the
        # queue first (the documented PeekMessage idiom), then publish the id.
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, WM_USER, WM_USER, 0)
        _lane_tid = kernel32.GetCurrentThreadId()
        try:
            hotkey_lane(cfg, Reader(cfg))
        except Exception as exc:                 # noqa: BLE001
            # The server keeps running; the log says why the keys went quiet.
            log(f"Hotkey lane crashed: {type(exc).__name__}: {exc}")
            log(traceback.format_exc().strip())
        finally:
            _lane_tid = 0

    _lane_thread = threading.Thread(target=body, name="hotkeys", daemon=True)
    _lane_thread.start()
    return True


def stop_in_server(timeout: float = 5.0) -> None:
    """End the in-server lane: WM_QUIT ends its GetMessageW loop cleanly."""
    if _lane_tid:
        user32.PostThreadMessageW(_lane_tid, WM_QUIT, 0, 0)
    if _lane_thread is not None:
        _lane_thread.join(timeout)


if __name__ == "__main__":
    raise SystemExit(main())
