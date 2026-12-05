"""The hotkey lane says it is alive, and the page can ask.

run.bat starts three processes and supervises none of them. The hotkeys live
in the second one, `pythonw speak_clipboard.py`, which the server never talks
to and the page cannot see. A dead reader and a healthy page therefore looked
exactly alike: you found out by pressing a key and hearing nothing.

The three parts are pinned here — the beat the reader sends, the two routes
that hold and report it, and the label the page draws from the answer.
"""

import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_mod
import speak_clipboard as sc

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def client():
    with app_mod._hotkeys_lock:
        app_mod._hotkeys_beat.clear()
    yield TestClient(app_mod.app)
    with app_mod._hotkeys_lock:
        app_mod._hotkeys_beat.clear()


def _beat(**over):
    payload = {"pid": 4242, "interval": 10.0,
               "hotkeys": {"speak": "Ctrl+Alt+S", "stop": "Ctrl+Alt+X"},
               "missing": []}
    payload.update(over)
    return payload


# --------------------------------------------------------------------------
# the two routes
# --------------------------------------------------------------------------

def test_nothing_reported_is_not_the_same_as_dead(client):
    """"Never reported" and "stopped reporting" are different facts, and the
    reason has to say which - otherwise both read as "off" and neither tells
    the reader what to do about it."""
    body = client.get("/api/hotkeys/status").json()
    assert body["alive"] is False
    assert body["seconds_ago"] is None
    assert "has reported" in body["reason"]


def test_a_beat_lights_it_and_carries_the_keys(client):
    assert client.post("/api/hotkeys/alive", json=_beat()).status_code == 200
    body = client.get("/api/hotkeys/status").json()
    assert body["alive"] is True
    assert body["pid"] == 4242
    assert body["hotkeys"]["speak"] == "Ctrl+Alt+S"
    assert body["reason"] == "Running."


def test_a_partial_grab_is_its_own_state(client):
    """`speak` up while `summarize` is held by another program is exactly the
    case the reader cannot otherwise discover."""
    client.post("/api/hotkeys/alive", json=_beat(missing=["summarize"]))
    body = client.get("/api/hotkeys/status").json()
    assert body["alive"] is True
    assert body["missing"] == ["summarize"]
    assert "summarize" in body["reason"]


def test_one_missed_beat_is_not_a_death(client):
    client.post("/api/hotkeys/alive", json=_beat(interval=10.0))
    with app_mod._hotkeys_lock:                 # one interval late
        app_mod._hotkeys_beat["at"] = time.time() - 12
    assert client.get("/api/hotkeys/status").json()["alive"] is True


def test_silence_past_the_grace_reads_as_off(client):
    client.post("/api/hotkeys/alive", json=_beat(interval=10.0))
    with app_mod._hotkeys_lock:
        app_mod._hotkeys_beat["at"] = time.time() - 10 * app_mod.HOTKEY_BEAT_GRACE - 5
    body = client.get("/api/hotkeys/status").json()
    assert body["alive"] is False
    assert "No word from" in body["reason"]
    assert body["seconds_ago"] > 0


def test_leaving_turns_the_light_off_at_once(client):
    client.post("/api/hotkeys/alive", json=_beat())
    assert client.get("/api/hotkeys/status").json()["alive"] is True
    client.post("/api/hotkeys/alive", json=_beat(leaving=True))
    assert client.get("/api/hotkeys/status").json()["alive"] is False


def test_an_absurd_interval_cannot_keep_a_corpse_lit(client):
    """The interval is the grace period's unit, so it is clamped."""
    client.post("/api/hotkeys/alive", json=_beat(interval=10 ** 9))
    with app_mod._hotkeys_lock:
        assert app_mod._hotkeys_beat["interval"] == 120.0


def test_an_older_reader_that_only_says_hello_still_lights_it(client):
    assert client.post("/api/hotkeys/alive", json={}).status_code == 200
    body = client.get("/api/hotkeys/status").json()
    assert body["alive"] is True
    assert body["hotkeys"] == {}


def test_the_status_is_never_cached(client):
    client.post("/api/hotkeys/alive", json=_beat())
    r = client.get("/api/hotkeys/status")
    assert "no-store" in r.headers.get("cache-control", "")


def test_a_huge_payload_is_trimmed_not_stored(client):
    client.post("/api/hotkeys/alive", json=_beat(
        hotkeys={f"k{i}": "x" * 500 for i in range(50)},
        missing=["y" * 500] * 50))
    with app_mod._hotkeys_lock:
        assert len(app_mod._hotkeys_beat["hotkeys"]) <= 8
        assert len(app_mod._hotkeys_beat["missing"]) <= 8
        assert all(len(v) <= 32 for v in app_mod._hotkeys_beat["hotkeys"].values())


def test_the_beat_never_writes_user_state(client, tmp_path):
    """Memory only. A restarted server relearns the truth within one beat, and
    the first rule in CLAUDE.md is about what writes to user state."""
    watched = [ROOT / n for n in ("clipboard.json", "pronunciation.json",
                                  "history.jsonl")]
    before = {f: (f.stat().st_mtime_ns if f.exists() else None) for f in watched}
    client.post("/api/hotkeys/alive", json=_beat())
    client.get("/api/hotkeys/status")
    after = {f: (f.stat().st_mtime_ns if f.exists() else None) for f in watched}
    assert before == after


# --------------------------------------------------------------------------
# the sender
# --------------------------------------------------------------------------

def test_the_beat_runs_on_its_own_thread_and_carries_the_grab(monkeypatch):
    sent = []
    caller = threading.get_ident()
    monkeypatch.setattr(sc, "api_hotkeys_alive",
                        lambda server, payload, **kw:
                        sent.append((threading.get_ident(), payload)))
    sc._beat_stop.clear()
    thread = sc.start_heartbeat({"server": "http://x"},
                                {"speak": "Ctrl+Alt+S"}, ["summarize"],
                                interval=0.02)
    try:
        deadline = time.monotonic() + 2.0
        while len(sent) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(sent) >= 2, "it beats more than once"
        assert all(t != caller for t, _ in sent), "never on the calling thread"
        assert sent[0][1]["hotkeys"] == {"speak": "Ctrl+Alt+S"}
        assert sent[0][1]["missing"] == ["summarize"]
        assert sent[0][1]["pid"] > 0
    finally:
        sc._beat_stop.set()
        if thread is not None:
            thread.join(timeout=2)
    assert sent[-1][1].get("leaving") is True, "the last beat says goodbye"


def test_main_joins_the_heartbeat_so_the_leaving_beat_is_not_raced(monkeypatch, tmp_path):
    """main()'s finally sets `_beat_stop` then must wait for the pulse thread.

    Every thread in this process is a daemon, so once main() returns and the
    interpreter starts tearing down, the pulse thread is killed outright -
    mid POST if it has not finished. Without a join, a clean exit could
    return before the "leaving" beat ever left the process.
    """
    monkeypatch.setattr(sc, "LOG_PATH", tmp_path / "hk.log")
    cfg = {
        "server": "http://x", "enabled": True, "max_chars": 5000, "gap": 0.4,
        "hotkeys": {"speak": "ctrl+alt+s", "stop": "ctrl+alt+x",
                    "pause": "ctrl+alt+p", "summarize": "ctrl+alt+a"},
        "lang": "auto", "voice": "auto", "total_steps": 8, "speed": 1.0,
        "summarize_algorithm": "lsa", "summarize_ratio": 0.2,
        "summarize_sentences": 3, "overlay_enabled": False,
        "overlay_rich": False, "overlay_rows": 3,
    }
    monkeypatch.setattr(sc, "load_config", lambda: cfg)
    monkeypatch.setattr(sc.user32, "RegisterHotKey", lambda *a: True)
    monkeypatch.setattr(sc.user32, "UnregisterHotKey", lambda *a: True)
    monkeypatch.setattr(sc.user32, "GetMessageW", lambda *a: 0)   # pump exits at once

    sent_leaving = threading.Event()

    def slow_beat(server, payload, **kw):
        if payload.get("leaving"):
            time.sleep(0.2)              # stands in for a slow network POST
            sent_leaving.set()
        return None

    monkeypatch.setattr(sc, "api_hotkeys_alive", slow_beat)
    sc._beat_stop.clear()

    assert sc.main() == 0
    assert sent_leaving.is_set(), \
        "main() returned before the leaving beat finished sending"


def test_the_beat_really_travels_over_http():
    """Not a fake: a real socket, so the URL and the JSON body are proved too.

    A throwaway stdlib server, never the app - two app servers would be two
    writers of the user-state files, which is the first rule in CLAUDE.md.
    """
    import http.server

    got = []

    class Catch(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            got.append((self.path, json.loads(self.rfile.read(n))))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Catch)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        server = f"http://127.0.0.1:{srv.server_address[1]}"
        sc.api_hotkeys_alive(server, _beat())
        assert got, "nothing arrived"
        path, body = got[0]
        assert path == "/api/hotkeys/alive"
        assert body["hotkeys"]["speak"] == "Ctrl+Alt+S"
        assert body["pid"] == 4242
    finally:
        srv.shutdown()
        srv.server_close()


def test_no_server_means_no_beat_thread(monkeypatch):
    assert sc.start_heartbeat({"server": ""}, {}, []) is None


def test_a_dead_server_never_raises(monkeypatch):
    def refuse(*a, **kw):
        raise sc.ServerError("Cannot reach it")

    monkeypatch.setattr(sc, "_call", refuse)
    assert sc.api_hotkeys_alive("http://nowhere", {}) is None


# --------------------------------------------------------------------------
# the README tells a user what to look for, so it has to still be true
#
# Every string below is quoted in "When the hotkeys stop working". A log line
# renamed in the code and left alone in the README sends the reader hunting
# for text that no longer exists, which is worse than no documentation.
# --------------------------------------------------------------------------

README = (ROOT / "README.md").read_text(encoding="utf-8")
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("phrase", [
    "Could not grab",                   # register() gave up
    "Clipboard reader is off",          # "enabled": false
    "is not valid",                     # an unparsable hotkey
    "Busy with the previous hotkey",    # the one worker slot
    "is run.bat running",               # the server is unreachable
])
def test_every_log_line_the_readme_quotes_exists_in_the_code(phrase):
    assert phrase in README, f"README no longer mentions {phrase!r}"
    code = (ROOT / "speak_clipboard.py").read_text(encoding="utf-8")
    assert phrase in code, f"speak_clipboard.py no longer logs {phrase!r}"


@pytest.mark.parametrize("phrase", [
    "Hotkeys: on", "Hotkeys: partly on", "Hotkeys: off", "Hotkeys: no answer",
])
def test_every_chip_wording_the_readme_quotes_is_what_the_page_draws(phrase):
    assert phrase in README, f"README no longer shows {phrase!r}"
    assert phrase in HTML, f"the page no longer draws {phrase!r}"


def test_the_numbers_the_readme_states_are_the_real_ones():
    assert sc.HEARTBEAT_SECONDS == 10
    assert sc.HEARTBEAT_SECONDS * app_mod.HOTKEY_BEAT_GRACE == 25
    assert sc.REGISTER_ATTEMPTS * sc.REGISTER_DELAY_S == 3
    assert "every 10 seconds" in README
    assert "after 25" in README
    assert "retries for 3 seconds" in README


# --------------------------------------------------------------------------
# the label the page draws, run for real by node
# --------------------------------------------------------------------------

def _block() -> str:
    start = HTML.index("/* ==hotkey-status-start== */")
    return HTML[start:HTML.index("/* ==hotkey-status-end== */", start)]


def test_the_block_is_marked_for_extraction():
    assert "/* ==hotkey-status-start== */" in HTML
    assert "/* ==hotkey-status-end== */" in HTML
    assert "function hotkeyChipLabel(" in _block()


def test_the_chip_is_filled_by_text_not_html():
    """The title carries a server string and the user's own hotkey names."""
    assert "el.textContent = label.text" in HTML
    assert "hkChip" in HTML


_HARNESS = r"""
__BLOCK__

const fail = [];
let n = 0;
const check = (name, ok, got) => { n++; if (!ok) fail.push(name + " got " + JSON.stringify(got)); };

// 1. a healthy reader
let out = hotkeyChipLabel({ alive: true, missing: [], hotkeys: { speak: "Ctrl+Alt+S" } });
check("on_is_green", out.cls === "chip-ok" && /on$/.test(out.text), out);
check("on_lists_the_keys", /Ctrl\+Alt\+S/.test(out.title), out);

// 2. THE POINT: a partial grab must not read as "on"
out = hotkeyChipLabel({ alive: true, missing: ["summarize"], hotkeys: {}, reason: "held" });
check("partial_is_its_own_state", out.text === "Hotkeys: partly on" && out.cls === "chip-warn", out);

// 3. a dead reader
out = hotkeyChipLabel({ alive: false, missing: [], hotkeys: {}, reason: "no word" });
check("off_is_warned", out.text === "Hotkeys: off" && out.cls === "chip-warn", out);
check("off_shows_the_servers_reason", out.title === "no word", out);

// 4. THE OTHER POINT: no answer is NOT "off". The server said nothing about
//    the hotkeys, so claiming they are off would be inventing a fact.
out = hotkeyChipLabel(null);
check("no_answer_is_not_off", out.text === "Hotkeys: no answer", out);
check("no_answer_blames_the_server", /server/i.test(out.title), out);

// 5. a reader too old to list its keys still reads as on
out = hotkeyChipLabel({ alive: true });
check("missing_fields_do_not_crash", out.cls === "chip-ok", out);

if (fail.length) { console.error("FAILED: " + fail.join(" | ")); process.exit(1); }
console.log("ok " + n);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_chip_label_under_node(tmp_path):
    harness = tmp_path / "hotkey_status_harness.js"
    harness.write_text(_HARNESS.replace("__BLOCK__", _block()), encoding="utf-8")
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        "the hotkey chip label is wrong:\n" + proc.stderr + proc.stdout)
    assert re.match(r"ok \d+", proc.stdout.strip()), proc.stdout
