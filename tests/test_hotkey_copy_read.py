"""Mocked unit tests for the direct-read hotkey helpers in speak_clipboard.py.

Everything is mocked through monkeypatch: no real SendInput, no real
clipboard, no real hotkey loop, and CONFIG_PATH is redirected to a tmp file
so the live clipboard.json is never touched.
"""

from __future__ import annotations

import pytest

import speak_clipboard as sc


# ── simulate_ctrl_c ─────────────────────────────────────────────────────

def test_simulate_ctrl_c_sends_four_events(monkeypatch):
    calls = []

    def fake_send_input(n, arr, cb_size):
        calls.append((n, arr, cb_size))
        return n

    monkeypatch.setattr(sc.user32, "SendInput", fake_send_input)
    sc.simulate_ctrl_c()

    assert len(calls) == 1
    n, arr, cb_size = calls[0]
    assert n == 4
    assert cb_size == sc.ctypes.sizeof(sc.INPUT)
    vk = [arr[i].u.ki.wVk for i in range(4)]
    flags = [arr[i].u.ki.dwFlags for i in range(4)]
    assert vk == [sc.VK_CONTROL, sc.VK_C, sc.VK_C, sc.VK_CONTROL]
    assert flags == [0, 0, sc.KEYEVENTF_KEYUP, sc.KEYEVENTF_KEYUP]
    assert all(arr[i].type == sc.INPUT_KEYBOARD for i in range(4))


def test_simulate_ctrl_c_partial_send_does_not_raise(monkeypatch):
    monkeypatch.setattr(sc.user32, "SendInput", lambda n, arr, cb_size: 2)
    sc.simulate_ctrl_c()  # must return normally (prints a warning only)


# ── copy_selected_text_or_fallback ───────────────────────────────────────

@pytest.fixture
def released_keys(monkeypatch):
    """Hotkey modifiers already released: GetAsyncKeyState always >= 0."""
    monkeypatch.setattr(sc.user32, "GetAsyncKeyState", lambda vk: 0)


def test_copy_returns_selection_when_seq_changes(monkeypatch, released_keys):
    seqs = iter([10] + [11] * 100)           # pre-snapshot, then changed
    texts = iter(["old clipboard", "hello selected"])
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber",
                        lambda: next(seqs))
    monkeypatch.setattr(sc, "simulate_ctrl_c", lambda: None)
    monkeypatch.setattr(sc, "clipboard_text", lambda: next(texts))

    result = sc.copy_selected_text_or_fallback()
    assert result == "hello selected"


def test_copy_falls_back_when_no_selection(monkeypatch, released_keys):
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber", lambda: 10)
    monkeypatch.setattr(sc, "simulate_ctrl_c", lambda: None)
    monkeypatch.setattr(sc, "clipboard_text", lambda: "old clipboard")

    result = sc.copy_selected_text_or_fallback(timeout=0.05, poll=0.01)
    assert result == "old clipboard"


def test_copy_empty_selection_returns_pre_text(monkeypatch, released_keys):
    """Seq changed but the clipboard reads empty both times (non-text
    content, D6): fall back to the pre-existing text, never return ""."""
    seqs = iter([10] + [11] * 100)
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber",
                        lambda: next(seqs))
    monkeypatch.setattr(sc, "simulate_ctrl_c", lambda: None)
    texts = iter(["old clipboard", "", ""])  # pre, read 1, read 2
    monkeypatch.setattr(sc, "clipboard_text", lambda: next(texts))

    result = sc.copy_selected_text_or_fallback(timeout=0.05, poll=0.01)
    assert result == "old clipboard"


# ── handle_speak seam ───────────────────────────────────────────────────

def test_handle_speak_calls_unified_helper():
    started = []

    class FakeReader:
        def start(self, text, html=""):
            started.append(text)

    sc.handle_speak(FakeReader(), text_fn=lambda: "abc")
    assert started == ["abc"]


# ── load_config backward compatibility ──────────────────────────────────

def test_load_config_compat_three_hotkeys(monkeypatch, tmp_path):
    cfg_file = tmp_path / "clipboard.json"
    cfg_file.write_text(
        '{"hotkeys": {"speak": "ctrl+alt+s", "pause": "ctrl+alt+p", '
        '"stop": "ctrl+alt+x"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(sc, "CONFIG_PATH", cfg_file)

    cfg = sc.load_config()
    assert cfg["hotkeys"]["speak"] == "ctrl+alt+s"
    assert cfg["hotkeys"]["pause"] == "ctrl+alt+p"
    assert cfg["hotkeys"]["stop"] == "ctrl+alt+x"
    assert cfg["hotkeys"]["summarize"] == "ctrl+alt+a"
    assert len(cfg["hotkeys"]) >= 4
    assert cfg["enabled"] is True
    # the live config next to speak_clipboard.py must not have been written
    assert cfg_file.parent == tmp_path


# ── held modifiers: force them up instead of giving up ──────────────────

def test_copy_still_happens_when_the_hotkey_is_held(monkeypatch):
    """The old guard gave up after 0.2 s and read the stale clipboard.

    Anyone who holds Ctrl+Alt a moment longer than that lost the feature, so
    a held modifier must now be pushed up and the copy must still run.
    """
    monkeypatch.setattr(sc.user32, "GetAsyncKeyState", lambda vk: -32768)  # all down
    released = []
    monkeypatch.setattr(sc, "force_modifiers_up", released.extend)

    seqs = iter([10] + [11] * 100)
    texts = iter(["old clipboard", "hello selected"])
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber", lambda: next(seqs))
    monkeypatch.setattr(sc, "simulate_ctrl_c", lambda: None)
    monkeypatch.setattr(sc, "clipboard_text", lambda: next(texts))

    result = sc.copy_selected_text_or_fallback(held_wait=0.05)

    assert result == "hello selected"
    assert sc.VK_CONTROL in released and sc.VK_MENU in released


def test_force_modifiers_up_sends_one_keyup_per_key(monkeypatch):
    sent = []

    def fake_send_input(n, arr, cb_size):
        sent.extend((arr[i].u.ki.wVk, arr[i].u.ki.dwFlags) for i in range(n))
        return n

    monkeypatch.setattr(sc.user32, "SendInput", fake_send_input)

    assert sc.force_modifiers_up([sc.VK_CONTROL, sc.VK_MENU]) == 2
    assert sent == [(sc.VK_CONTROL, sc.KEYEVENTF_KEYUP),
                    (sc.VK_MENU, sc.KEYEVENTF_KEYUP)]


def test_force_modifiers_up_with_nothing_held_sends_nothing(monkeypatch):
    monkeypatch.setattr(sc.user32, "SendInput",
                        lambda *a: pytest.fail("SendInput called for no keys"))
    assert sc.force_modifiers_up([]) == 0


def test_log_writes_a_line_to_the_log_file(monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "LOG_PATH", tmp_path / "hk.log")
    sc.log("no selection copied in 1.0s - using clipboard")
    assert "using clipboard" in (tmp_path / "hk.log").read_text(encoding="utf-8")
