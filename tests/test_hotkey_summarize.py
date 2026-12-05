"""Mocked unit tests for the summarize hotkey helpers in speak_clipboard.py.

Everything is mocked through monkeypatch: no real SendInput, no real
clipboard, no real hotkey loop, and CONFIG_PATH is redirected to a tmp file
so the live clipboard.json is never touched.
"""

from __future__ import annotations

import pytest

import speak_clipboard as sc


# ── helper ────────────────────────────────────────────────────────────────

class FakeReader:
    def __init__(self, live=None, cfg=None):
        self.live = live if live is not None else {"lang": "en"}
        self.cfg = cfg if cfg is not None else {
            "lang": "en",
            "server": "http://127.0.0.1:7860",
            "summarize_algorithm": "lsa",
            "summarize_ratio": 0.2,
            "summarize_sentences": 3,
        }
        self.started: list[str] = []

    def start(self, text: str, html: str = "") -> None:
        self.started.append(text)


@pytest.fixture(autouse=True)
def hermetic_clipboard(monkeypatch):
    """Keep every test off the real Windows clipboard.

    handle_summarize now consults the clipboard before capturing a selection
    and may restore it afterwards. Defaults here: an empty clipboard, a
    frozen sequence number (so nothing looks changed) and a no-op
    set_clipboard_text. Tests that need clipboard activity override these.
    """
    monkeypatch.setattr(sc, "clipboard_text", lambda: "")
    monkeypatch.setattr(sc, "set_clipboard_text", lambda text: True)
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber", lambda: 7)
    # FakeReader.cfg["server"] is the REAL 127.0.0.1:7860, because several
    # tests below assert that the hotkey asks the server rather than
    # summarizing locally. `api_fn` is stubbed for that - but
    # `api_history_post` was not, so with the app open every run appended a
    # fixture row ("Sentence one. Sentence two.", "captured selection") to the
    # developer's own history.jsonl. `conftest.preserve_tree` put it back at
    # the end of each run, which is exactly why it went unnoticed: a run
    # killed part-way skips the restore and the junk latches, the same trap
    # CLAUDE.md documents for the word list. Found with 30 fixture rows in a
    # 53-row file. Capture the payloads instead of posting them.
    monkeypatch.setattr(sc, "api_history_post",
                        lambda server, payload, timeout=2:
                        HISTORY_POSTS.append(payload))


#: Whatever the tests above would have posted. Readable by a test that cares;
#: never sent anywhere.
HISTORY_POSTS: list[dict] = []


# ── handle_summarize ────────────────────────────────────────────────────

def test_handle_summarize_calls_reader_start_with_summarized_text():
    reader = FakeReader()
    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three. Sentence four.",
        summarize_fn=lambda t, **kw: "SUMMARY",
    )
    assert reader.started == ["SUMMARY"]


def test_handle_summarize_fallback_to_original_on_exception(capsys):
    reader = FakeReader()

    def boom(text, **kw):
        raise ValueError("summarizer exploded")

    original = "Sentence one. Sentence two. Sentence three. Sentence four."
    sc.handle_summarize(reader, text_fn=lambda: original, summarize_fn=boom)
    assert reader.started == [f"{sc.RAW_NOTICE} {original}"]
    out = capsys.readouterr().out
    assert "Summarize failed" in out
    assert "speaking original" in out


# ── spoken notice for degraded runs ────────────────────────────────────

def test_handle_summarize_server_raw_announces_notice(capsys):
    """The server's double-failure (outcome=raw) must not read silently."""
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "google"})
    original = "Sentence one. Sentence two. Sentence three."

    def fake_api(server, text, lang):
        return original

    fake_api.warning = "Google failed, local fallback: also failed"
    fake_api.outcome = "raw"

    sc.handle_summarize(
        reader,
        text_fn=lambda: original,
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=fake_api,
    )
    assert reader.started == [f"{sc.RAW_NOTICE} {original}"]
    out = capsys.readouterr().out
    assert "Summarize failed" in out


def test_handle_summarize_fallback_announces_notice(capsys):
    """Gemini down -> LSA fallback: the notice says the AI summary is gone."""
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "google"})

    def fake_api(server, text, lang):
        return "A LOCAL SUMMARY"

    fake_api.warning = "Google failed, local fallback: HTTP 503"
    fake_api.outcome = "fallback-lsa"

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=fake_api,
    )
    assert reader.started == [f"{sc.FALLBACK_NOTICE} A LOCAL SUMMARY"]
    out = capsys.readouterr().out
    assert "Summarize fell back" in out
    assert "HTTP 503" in out


def test_handle_summarize_passthrough_announces_short_text(capsys):
    """A passthrough summary equals the original - the notice names it."""
    reader = FakeReader()
    original = "Sentence one. Sentence two."
    sc.handle_summarize(
        reader,
        text_fn=lambda: original,
        summarize_fn=lambda t, **kw: original,
    )
    assert reader.started == [f"{sc.SHORT_NOTICE} {original}"]
    out = capsys.readouterr().out
    assert "passed the text through unchanged" in out


def test_handle_summarize_clean_run_reads_bare_summary(capsys):
    """A real summary gets no notice glued in front of it."""
    reader = FakeReader()
    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three. Sentence four.",
        summarize_fn=lambda t, **kw: "A REAL SUMMARY",
    )
    assert reader.started == ["A REAL SUMMARY"]
    out = capsys.readouterr().out
    assert "Summarize failed" not in out
    assert "fell back" not in out
    assert "passed the text through" not in out


# ── a recovered retry: counted, never announced ─────────────────────────

def test_handle_summarize_recovered_retry_is_logged_but_not_announced(capsys):
    """The server retried and got a real summary. Nothing about that may be
    spoken — the run is a success, and FALLBACK_NOTICE would deny the very
    summary it is about to read. It goes to hk.log, once."""
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "google"})

    def fake_api(server, text, lang):
        return "AN AI SUMMARY"

    fake_api.warning = ""
    fake_api.outcome = "ok"
    fake_api.attempts = 2

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=fake_api,
    )
    assert reader.started == ["AN AI SUMMARY"], "a recovered run reads bare"
    out = capsys.readouterr().out
    assert out.count("recovered") == 1
    assert "after 2 attempts" in out
    assert sc.FALLBACK_NOTICE not in out
    assert sc.RAW_NOTICE not in out
    assert sc.SHORT_NOTICE not in out


def test_handle_summarize_first_attempt_success_logs_nothing(capsys):
    """attempts == 1 is the normal case and must stay silent."""
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "google"})

    def fake_api(server, text, lang):
        return "AN AI SUMMARY"

    fake_api.warning = ""
    fake_api.outcome = "ok"
    fake_api.attempts = 1

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=fake_api,
    )
    assert reader.started == ["AN AI SUMMARY"]
    assert "recovered" not in capsys.readouterr().out


def test_handle_summarize_stub_without_attempts_does_not_crash(capsys):
    """`api_fn` is a test seam and its stubs are plain functions with no
    `attempts` attribute. Reading it directly would raise AttributeError
    outside the try that guards the sibling warning/outcome reads."""
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "nim"})

    def fake_api(server, text, lang):
        return "AI SUMMARY"

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=fake_api,
    )
    assert reader.started == ["AI SUMMARY"]
    assert "recovered" not in capsys.readouterr().out


def test_failed_lane_with_retries_still_announces_fallback(capsys):
    """Recovery logging must not swallow the failure notice: attempts > 1
    and a real warning still reads as a fallback."""
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "google"})

    def fake_api(server, text, lang):
        return "A LOCAL SUMMARY"

    fake_api.warning = "Google failed, local fallback: after 3 attempts (2 retries): HTTP 503"
    fake_api.outcome = "fallback-lsa"
    fake_api.attempts = 3

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=fake_api,
    )
    assert reader.started == [f"{sc.FALLBACK_NOTICE} A LOCAL SUMMARY"]
    out = capsys.readouterr().out
    assert "Summarize fell back" in out
    assert "recovered" not in out, "a failed run is not a recovery"


def test_handle_summarize_empty_text_zero_calls():
    reader = FakeReader()
    calls: list[str] = []

    def fake_summarize(text, **kw):
        calls.append(text)
        return "SHOULD NOT REACH"

    sc.handle_summarize(reader, text_fn=lambda: "", summarize_fn=fake_summarize)
    assert reader.started == []
    assert calls == []


def test_handle_summarize_whitespace_zero_calls():
    reader = FakeReader()
    calls: list[str] = []

    def fake_summarize(text, **kw):
        calls.append(text)
        return "SHOULD NOT REACH"

    sc.handle_summarize(reader, text_fn=lambda: "   \n\t  ", summarize_fn=fake_summarize)
    assert reader.started == []
    assert calls == []


def test_handle_summarize_auto_lang_resolves_not_auto(monkeypatch):
    """When live lang is auto, summarize_fn must not receive 'auto'."""
    reader = FakeReader(
        live={"lang": "auto"},
        cfg={"lang": "auto", "summarize_algorithm": "lsa", "summarize_ratio": 0.2, "summarize_sentences": 3},
    )
    seen: dict = {}

    def fake_summarize(text, **kw):
        seen.update(kw)
        return "ok"

    # force deterministic detection
    monkeypatch.setattr(sc, "_detect_lang_safe", lambda t: "sk")

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Ahoj svet. Druha veta. Tretia veta. Stvrta veta.",
        summarize_fn=fake_summarize,
    )
    assert seen.get("lang") != "auto"
    assert seen["lang"] == "sk"
    assert reader.started == ["ok"]


def test_handle_summarize_auto_lang_fallback_to_en_when_detect_none(monkeypatch):
    reader = FakeReader(
        live={"lang": "auto"},
        cfg={"lang": "auto", "summarize_algorithm": "lsa", "summarize_ratio": 0.2, "summarize_sentences": 3},
    )
    seen: dict = {}

    def fake_summarize(text, **kw):
        seen.update(kw)
        return "ok"

    monkeypatch.setattr(sc, "_detect_lang_safe", lambda t: None)

    sc.handle_summarize(reader, text_fn=lambda: "Hello world. Second. Third. Fourth.", summarize_fn=fake_summarize)
    assert seen["lang"] == "en"
    assert reader.started == ["ok"]


def test_handle_summarize_passes_cfg_values():
    reader = FakeReader(
        live={"lang": "en"},
        cfg={"lang": "en", "summarize_algorithm": "lex-rank", "summarize_ratio": 0.35, "summarize_sentences": 5},
    )
    seen: dict = {}

    def fake_summarize(text, **kw):
        seen.update(kw)
        return "done"

    sc.handle_summarize(reader, text_fn=lambda: "Sentence one. Two. Three. Four.", summarize_fn=fake_summarize)
    assert seen["algorithm"] == "lex-rank"
    assert seen["ratio"] == 0.35
    assert seen["sentences"] == 5


# ── NIM lane ─────────────────────────────────────────────────────────────

def test_handle_summarize_nim_uses_api_fn_not_local():
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "nim"})
    seen: dict = {}

    def fake_api(server, text, lang):
        seen["server"] = server
        return "AI SUMMARY"

    def boom(text, **kw):
        raise AssertionError("local summarize_fn must not run for nim")

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=boom,
        api_fn=fake_api,
    )
    assert reader.started == ["AI SUMMARY"]
    assert seen["server"] == "http://127.0.0.1:7860"


def test_handle_summarize_nim_server_error_speaks_original(capsys):
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "nim"})
    original = "Sentence one. Sentence two. Sentence three."

    def boom(server, text, lang):
        raise sc.ServerError("Cannot reach http://127.0.0.1:7860 - is run.bat running?")

    sc.handle_summarize(
        reader,
        text_fn=lambda: original,
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=boom,
    )
    assert reader.started == [f"{sc.RAW_NOTICE} {original}"]
    out = capsys.readouterr().out
    assert "Summarize failed" in out


def test_handle_summarize_nim_empty_summary_speaks_original(capsys):
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "nim"})
    original = "Sentence one. Sentence two. Sentence three."

    def empty(server, text, lang):
        return ""

    sc.handle_summarize(
        reader,
        text_fn=lambda: original,
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=empty,
    )
    assert reader.started == [f"{sc.RAW_NOTICE} {original}"]
    assert "Summarize failed" in capsys.readouterr().out


def test_handle_summarize_google_uses_api():
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "google"})
    seen: dict = {}

    def fake_api(server, text, lang):
        seen["server"] = server
        return "GOOGLE SUMMARY"

    def boom(text, **kw):
        raise AssertionError("local summarize_fn must not run for google")

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=boom,
        api_fn=fake_api,
    )
    assert reader.started == ["GOOGLE SUMMARY"]
    assert seen["server"] == "http://127.0.0.1:7860"


def test_handle_summarize_local_uses_api():
    """The offline model lives on the server, so the hotkey must ask for it.

    It used to fall through to sumy and quietly summarize with LSA instead.
    """
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "local"})
    seen: dict = {}

    def fake_api(server, text, lang):
        seen["server"] = server
        return "LOCAL SUMMARY"

    def boom(text, **kw):
        raise AssertionError("local summarize_fn must not run for the local model")

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=boom,
        api_fn=fake_api,
    )
    assert reader.started == ["LOCAL SUMMARY"]
    assert seen["server"] == "http://127.0.0.1:7860"


def test_handle_summarize_lsa_never_calls_api_fn():
    reader = FakeReader(live={"lang": "en", "summarize_algorithm": "lsa"})
    api_calls: list = []

    sc.handle_summarize(
        reader,
        text_fn=lambda: "Sentence one. Sentence two. Sentence three.",
        summarize_fn=lambda t, **kw: "SUMMARY",
        api_fn=lambda *a, **kw: api_calls.append(a) or "NOPE",
    )
    assert reader.started == ["SUMMARY"]
    assert api_calls == []


# ── over-limit guard ────────────────────────────────────────────────────

def test_handle_summarize_over_limit_speaks_notice_not_original():
    """Text over MAX_SUMMARIZE_CHARS reports by voice, never summarizes or reads."""
    reader = FakeReader()
    huge = "x" * (sc.MAX_SUMMARIZE_CHARS + 1)

    def fake_summarize(text, **kw):
        raise AssertionError("summarizer must not be called for over-limit text")

    sc.handle_summarize(reader, text_fn=lambda: huge, summarize_fn=fake_summarize)
    assert reader.started == [sc.OVER_LIMIT_NOTICE]


def test_handle_summarize_over_limit_does_not_call_api_fn(monkeypatch):
    """Over-limit text must not reach the API lane either."""
    reader = FakeReader(cfg={**reader_cfg(), "summarize_algorithm": "nim"})
    huge = "y" * (sc.MAX_SUMMARIZE_CHARS + 1)
    api_calls = []

    sc.handle_summarize(
        reader,
        text_fn=lambda: huge,
        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
        api_fn=lambda *a, **kw: api_calls.append(a) or "NOPE",
    )
    assert reader.started == [sc.OVER_LIMIT_NOTICE]
    assert api_calls == []


def test_handle_summarize_exactly_at_limit_still_summarizes():
    """Boundary: exactly MAX_SUMMARIZE_CHARS is still summarized."""
    reader = FakeReader()
    text = "a " * (sc.MAX_SUMMARIZE_CHARS // 2)  # length == MAX_SUMMARIZE_CHARS

    sc.handle_summarize(
        reader,
        text_fn=lambda: text,
        summarize_fn=lambda t, **kw: "OK",
    )
    assert reader.started == ["OK"]


def test_handle_summarize_one_over_limit_triggers_guard():
    """Boundary: MAX_SUMMARIZE_CHARS + 1 triggers the notice."""
    reader = FakeReader()
    text = "z" * (sc.MAX_SUMMARIZE_CHARS + 1)
    calls = []

    def fake_summarize(text, **kw):
        calls.append(text)
        return "SHOULD NOT REACH"

    sc.handle_summarize(reader, text_fn=lambda: text, summarize_fn=fake_summarize)
    assert reader.started == [sc.OVER_LIMIT_NOTICE]
    assert calls == []


# ── clipboard restore (summarize must not clobber the clipboard) ────────

def test_over_limit_notice_wording():
    """The spoken notice is the plain message: no constant-name prefix, no typo."""
    assert sc.OVER_LIMIT_NOTICE == "The selected text exceeds summarization limits"


def test_handle_summarize_skips_ctrl_c_when_clipboard_already_over_limit(monkeypatch):
    """An over-limit clipboard is reported without simulating Ctrl+C at all,
    so the focused app (an editor with nothing selected copies its current
    line) can neither hijack the run nor the clipboard."""
    huge = "y" * (sc.MAX_SUMMARIZE_CHARS + 1)
    monkeypatch.setattr(sc, "clipboard_text", lambda: huge)
    sent: list[str] = []

    def capture():
        sent.append("ctrl+c")
        return "hijacked line"

    reader = FakeReader()
    sc.handle_summarize(reader, text_fn=capture, summarize_fn=lambda t, **kw: "NOPE")
    assert sent == []                        # no Ctrl+C was simulated
    assert reader.started == [sc.OVER_LIMIT_NOTICE]


def test_handle_summarize_restores_clipboard_after_over_limit(monkeypatch):
    """A captured selection that turns out over-limit is reported by voice
    and the pre-hotkey clipboard is put back."""
    pre = "the user's original clipboard text"
    captured = "x" * (sc.MAX_SUMMARIZE_CHARS + 1)
    state = {"seq": 100, "on_clipboard": pre}

    monkeypatch.setattr(sc, "clipboard_text", lambda: state["on_clipboard"])
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber", lambda: state["seq"])
    restored: list[str] = []

    def fake_set(text):
        restored.append(text)
        state["on_clipboard"] = text
        state["seq"] += 1
        return True

    monkeypatch.setattr(sc, "set_clipboard_text", fake_set)

    def capture():
        state["seq"] += 1                    # the simulated Ctrl+C changed it
        state["on_clipboard"] = captured
        return captured

    reader = FakeReader()
    sc.handle_summarize(reader, text_fn=capture, summarize_fn=lambda t, **kw: "NOPE")
    assert reader.started == [sc.OVER_LIMIT_NOTICE]
    assert restored == [pre]


def test_handle_summarize_restores_clipboard_on_success(monkeypatch):
    pre = "kept text"
    captured = "Sentence one. Sentence two. Sentence three. Sentence four."
    state = {"seq": 5, "on_clipboard": pre}

    monkeypatch.setattr(sc, "clipboard_text", lambda: state["on_clipboard"])
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber", lambda: state["seq"])
    restored: list[str] = []
    monkeypatch.setattr(sc, "set_clipboard_text",
                        lambda text: restored.append(text) or True)

    def capture():
        state["seq"] += 1
        state["on_clipboard"] = captured
        return captured

    reader = FakeReader()
    sc.handle_summarize(reader, text_fn=capture, summarize_fn=lambda t, **kw: "SUMMARY")
    assert reader.started == ["SUMMARY"]
    assert restored == [pre]


def test_handle_summarize_restores_clipboard_on_blank_capture(monkeypatch):
    pre = "blank-run restore"
    state = {"seq": 9, "on_clipboard": pre}
    monkeypatch.setattr(sc, "clipboard_text", lambda: state["on_clipboard"])
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber", lambda: state["seq"])
    restored: list[str] = []
    monkeypatch.setattr(sc, "set_clipboard_text",
                        lambda text: restored.append(text) or True)

    def capture():
        state["seq"] += 1
        state["on_clipboard"] = ""
        return ""

    reader = FakeReader()
    sc.handle_summarize(reader, text_fn=capture, summarize_fn=lambda t, **kw: "NOPE")
    assert reader.started == []
    assert restored == [pre]


def test_handle_summarize_no_restore_when_clipboard_untouched(monkeypatch):
    """Capture fell back to the clipboard itself (seq unchanged): nothing to do."""
    restored: list[str] = []
    monkeypatch.setattr(sc, "set_clipboard_text",
                        lambda text: restored.append(text) or True)
    # autouse defaults: empty clipboard, sequence number frozen at 7

    reader = FakeReader()
    sc.handle_summarize(reader, text_fn=lambda: "Sentence one. Two. Three. Four.",
                        summarize_fn=lambda t, **kw: "SUMMARY")
    assert reader.started == ["SUMMARY"]
    assert restored == []                    # nothing changed, nothing to restore


def test_handle_summarize_no_restore_when_something_else_was_copied(monkeypatch):
    """If the clipboard no longer holds what we captured, leave it alone."""
    state = {"seq": 3, "on_clipboard": "user copied something else meanwhile"}
    monkeypatch.setattr(sc, "clipboard_text", lambda: state["on_clipboard"])
    monkeypatch.setattr(sc.user32, "GetClipboardSequenceNumber", lambda: state["seq"])
    restored: list[str] = []
    monkeypatch.setattr(sc, "set_clipboard_text",
                        lambda text: restored.append(text) or True)

    def capture():
        state["seq"] += 1
        return "captured selection"

    reader = FakeReader()
    sc.handle_summarize(reader, text_fn=capture, summarize_fn=lambda t, **kw: "SUMMARY")
    assert reader.started == ["SUMMARY"]
    assert restored == []


def reader_cfg():
    return {
        "lang": "en",
        "server": "http://127.0.0.1:7860",
        "summarize_algorithm": "lsa",
        "summarize_ratio": 0.2,
        "summarize_sentences": 3,
    }


# ── load_config backward compat ─────────────────────────────────────────

def test_load_config_backward_compat_old_file_gets_summarize_defaults(monkeypatch, tmp_path):
    cfg_file = tmp_path / "clipboard.json"
    cfg_file.write_text(
        '{"hotkeys": {"speak": "ctrl+alt+s", "pause": "ctrl+alt+p", "stop": "ctrl+alt+x"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(sc, "CONFIG_PATH", cfg_file)

    cfg = sc.load_config()
    assert cfg["hotkeys"]["speak"] == "ctrl+alt+s"
    assert cfg["hotkeys"]["pause"] == "ctrl+alt+p"
    assert cfg["hotkeys"]["stop"] == "ctrl+alt+x"
    assert cfg["hotkeys"]["summarize"] == "ctrl+alt+a"
    assert cfg["summarize_algorithm"] == "lsa"
    assert cfg["summarize_ratio"] == 0.2
    assert cfg["summarize_sentences"] == 3
    assert cfg_file.parent == tmp_path


def test_load_config_partial_hotkeys_gets_summarize(monkeypatch, tmp_path):
    cfg_file = tmp_path / "clipboard.json"
    cfg_file.write_text('{"hotkeys": {"speak": "ctrl+alt+s"}}', encoding="utf-8")
    monkeypatch.setattr(sc, "CONFIG_PATH", cfg_file)

    cfg = sc.load_config()
    assert cfg["hotkeys"]["summarize"] == "ctrl+alt+a"
    assert cfg["summarize_algorithm"] == "lsa"


def test_load_config_keeps_local_algorithm(monkeypatch, tmp_path):
    cfg_file = tmp_path / "clipboard.json"
    cfg_file.write_text('{"summarize_algorithm": "local"}', encoding="utf-8")
    monkeypatch.setattr(sc, "CONFIG_PATH", cfg_file)

    assert sc.load_config()["summarize_algorithm"] == "local"


def test_load_config_keeps_nim_algorithm(monkeypatch, tmp_path):
    cfg_file = tmp_path / "clipboard.json"
    cfg_file.write_text('{"summarize_algorithm": "nim"}', encoding="utf-8")
    monkeypatch.setattr(sc, "CONFIG_PATH", cfg_file)

    assert sc.load_config()["summarize_algorithm"] == "nim"


# ── parse_hotkey ────────────────────────────────────────────────────────

def test_parse_hotkey_ctrl_alt_a():
    result = sc.parse_hotkey("ctrl+alt+a")
    assert result is not None
    mods, vk = result
    assert mods & sc.MOD_CONTROL
    assert mods & sc.MOD_ALT
    assert vk == ord("A")
    # also case-insensitive and spacing tolerant
    assert sc.parse_hotkey("Ctrl+Alt+A") is not None
    assert sc.parse_hotkey("ctrl + alt + a") is not None


def test_parse_hotkey_invalid_returns_none():
    assert sc.parse_hotkey("s") is None  # no modifier
    assert sc.parse_hotkey("ctrl+alt+aa") is None  # two keys
    assert sc.parse_hotkey("") is None
    assert sc.parse_hotkey("ctrl+alt+") is None


# ── register ────────────────────────────────────────────────────────────

def test_register_summarize_returns_true_on_mock_success(monkeypatch):
    cfg = {"hotkeys": {"summarize": "ctrl+alt+a"}}
    monkeypatch.setattr(sc.user32, "RegisterHotKey", lambda a, b, c, d: True)
    assert sc.register(cfg, "summarize", sc.HOTKEY_SUMMARIZE) is True


def test_register_returns_false_on_invalid_hotkey(monkeypatch):
    cfg = {"hotkeys": {"summarize": "not-a-hotkey!!!"}}
    # even if RegisterHotKey would succeed, parse fails first
    monkeypatch.setattr(sc.user32, "RegisterHotKey", lambda a, b, c, d: True)
    assert sc.register(cfg, "summarize", sc.HOTKEY_SUMMARIZE) is False


def test_register_returns_false_when_win32_busy(monkeypatch):
    cfg = {"hotkeys": {"summarize": "ctrl+alt+a"}}
    monkeypatch.setattr(sc.user32, "RegisterHotKey", lambda a, b, c, d: False)
    assert sc.register(cfg, "summarize", sc.HOTKEY_SUMMARIZE) is False
