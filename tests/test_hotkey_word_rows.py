# -*- coding: utf-8 -*-
"""Real word times for the hotkey lane's browser highlight.

When a page is listening, the lane aligns each finished clip with the forced
aligner and puts the rows on the `segment` post; the extension uses them when
there is one per word. See docs/briefs/hotkey-lane-forced-aligner.findings.md.

No model, no server, no real window and no pronunciation.json: the aligner,
the network and the player are faked, and the align thread is driven on its
own (a `_NoThread` stand-in would spin the worker's loop forever).
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import pytest

import aligner
import speak_clipboard as sc

HERE = Path(__file__).resolve().parent.parent

CFG = {
    "server": "http://127.0.0.1:7860",
    "max_chars": 20000,
    "lang": "en", "voice": "supertonic:F1", "total_steps": 16,
    "speed": 1.0, "gap": 0.0,
    "summarize_algorithm": "lsa", "summarize_ratio": 0.3,
    "summarize_sentences": 3,
    "overlay_enabled": False,
}


def _reader():
    r = sc.Reader(dict(CFG))
    r.refresh = lambda: None
    return r


def _wav(seconds=0.5, rate=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * int(seconds * rate))
    return buf.getvalue()


def _rows(words):
    return [{"w": w, "start": 0.1 * k, "end": 0.1 * k + 0.09}
            for k, w in enumerate(words)]


# ------------------------------------------------------------------ the gate


@pytest.fixture
def ready(monkeypatch):
    """In the server, model on disk - so only the other two inputs decide."""
    monkeypatch.setattr(sc, "_in_server", lambda: True)
    monkeypatch.setattr(aligner, "is_ready", lambda *a, **k: True)


def test_gate_off_when_word_highlight_is_off(ready):
    asked = []
    assert not sc._rows_wanted({"word_highlight": False},
                               lambda: asked.append(1) or True)
    assert asked == []                      # not even a state request


def test_gate_off_when_nobody_is_listening(ready):
    assert not sc._rows_wanted({"word_highlight": True}, lambda: False)


def test_gate_on_when_a_page_is_listening(ready):
    assert sc._rows_wanted({"word_highlight": True}, lambda: True)


def test_gate_ignores_word_timing_accurate(ready):
    live = {"word_highlight": True, "word_timing_accurate": False}
    assert sc._rows_wanted(live, lambda: True)


def test_gate_off_without_the_model_and_never_downloads(monkeypatch, tmp_path):
    import downloads
    monkeypatch.setattr(sc, "_in_server", lambda: True)
    monkeypatch.setattr(aligner, "ALIGNER_DIR", tmp_path)   # real is_ready, empty dir
    monkeypatch.setattr(aligner, "_sess", None)
    monkeypatch.setattr(sc, "log", lambda *a, **k: None)
    fetched = []
    monkeypatch.setattr(downloads, "fetch", lambda *a, **k: fetched.append(1))
    assert not aligner.is_ready()
    assert not sc._rows_wanted({"word_highlight": True}, lambda: True)
    assert sc.align_rows(_wav(), "One two", "en") == []
    assert fetched == []


def test_gate_off_outside_the_server(monkeypatch):
    monkeypatch.setattr(sc, "_in_server", lambda: False)
    assert not sc._rows_wanted({"word_highlight": True}, lambda: True)


# ----------------------------------------------------------------- the rows


def test_rows_are_attached_only_when_the_count_matches(monkeypatch):
    monkeypatch.setattr(aligner, "align",
                        lambda wav, rate, tokens, **k:
                        [(0.1 * n, 0.1 * n + 0.09) for n in range(len(tokens))])
    rows = sc.align_rows(_wav(), "One two three", "en")
    assert [r["w"] for r in rows] == ["One", "two", "three"]
    assert set(rows[0]) == {"w", "start", "end"}

    monkeypatch.setattr(aligner, "align", lambda *a, **k: [(0.0, 0.1)])
    assert sc.align_rows(_wav(), "One two three", "en") == []   # count differs
    monkeypatch.setattr(aligner, "align", lambda *a, **k: [])
    assert sc.align_rows(_wav(), "One two three", "en") == []   # aligner refused


def test_align_rows_never_raises(monkeypatch):
    monkeypatch.setattr(sc, "log", lambda *a, **k: None)

    def boom(*a, **k):
        raise RuntimeError("no weights")
    monkeypatch.setattr(aligner, "align", boom)
    assert sc.align_rows(_wav(), "One two", "en") == []
    assert sc.align_rows(b"not a wav", "One two", "en") == []


# ------------------------------------------------- through the whole reader


class _NoThread:
    def __init__(self, target=None, args=(), kwargs=None, daemon=None, name=None):
        self._target, self._args = target, args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target:
            self._target(*self._args, **self._kwargs)


class _Player:
    def __init__(self):
        self.left = 0

    def play(self, path):
        self.left = 1

    def mode(self):
        if self.left > 0:
            self.left -= 1
            return "playing"
        return "stopped"

    def where(self):
        return 0, 0

    def close(self):
        pass


def _read(monkeypatch, reader, segments, posted):
    monkeypatch.setattr(threading, "Thread", _NoThread)
    monkeypatch.setattr(sc, "post_now_playing", lambda p: posted.append(p))
    monkeypatch.setattr(
        sc, "api_segments",
        lambda server, text, lang: (list(segments), [0.0] * len(segments),
                                    ["en"] * len(segments), list(segments)))
    monkeypatch.setattr(sc, "api_speak", lambda *a, **kw: _wav())
    monkeypatch.setattr(sc, "player", _Player())
    monkeypatch.setattr(time, "sleep", lambda s: None)
    reader.gen = 1
    reader.np_session = "sess-a"
    reader._work(1, "hello there")
    return [p for p in posted if p["event"] == "segment"]


def test_a_gated_off_read_starts_no_thread_and_loads_nothing(monkeypatch):
    monkeypatch.setattr(sc, "_in_server", lambda: True)
    monkeypatch.setattr(aligner, "is_ready", lambda *a, **k: True)
    monkeypatch.setattr(sc, "page_is_listening", lambda: False)
    calls = []
    monkeypatch.setattr(aligner, "align", lambda *a, **k: calls.append(1) or [])
    r = _reader()
    segs = _read(monkeypatch, r, ["One two.", "Three."], [])
    assert r.rows_gen == 0
    assert r._align_thread is None and r._align_q.empty()
    assert calls == []
    assert all("rows" not in s for s in segs)


def test_a_listening_read_queues_every_clip_and_posts_rows_when_ready(monkeypatch):
    monkeypatch.setattr(sc, "_in_server", lambda: True)
    monkeypatch.setattr(aligner, "is_ready", lambda *a, **k: True)
    monkeypatch.setattr(sc, "page_is_listening", lambda: True)
    monkeypatch.setattr(sc.Reader, "_rows_worker", lambda self: None)
    r = _reader()
    r.rows[0] = _rows(["One", "two."])           # ready for sentence 0 only
    r.rows[2] = _rows(["x", "y", "z"])           # wrong count for sentence 2
    segs = _read(monkeypatch, r, ["One two.", "Three.", "Four five."], [])
    assert r.rows_gen == 1
    assert r._align_q.qsize() == 2               # sentence 1 is never queued
    assert [s["index"] for s in segs] == [0, 1, 2]
    assert "rows" in segs[0] and len(segs[0]["rows"]) == 2
    assert "rows" not in segs[1]                 # not ready: estimate
    assert "rows" not in segs[2]                 # count mismatch: estimate


# ------------------------------------------------------------ align thread


def test_worker_stores_rows_drops_stale_jobs_and_unloads_when_idle(monkeypatch):
    monkeypatch.setattr(sc, "ROWS_IDLE_S", 0.3)
    state = {"loaded": False, "unloaded": 0}

    def fake_align(audio, segment, lang, voice=""):
        state["loaded"] = True
        return _rows(segment.split())

    monkeypatch.setattr(sc, "align_rows", fake_align)
    monkeypatch.setattr(aligner, "is_loaded", lambda: state["loaded"])
    r = _reader()
    monkeypatch.setattr(
        aligner, "unload",
        lambda: state.update(unloaded=state["unloaded"] + 1,
                             locked=r.lock.locked()) or True)
    r.gen = 5
    r._queue_rows(4, 0, b"", "stale job", "en")       # an older read
    r._queue_rows(5, 1, b"", "fresh job", "en")
    t = r._align_thread
    assert t is not None
    t.join(5)
    assert not t.is_alive()
    assert 0 not in r.rows and len(r.rows[1]) == 2
    assert state["unloaded"] == 1                      # it loaded it, so it gave it back
    assert state["locked"]                             # decided under the lock
    assert r._align_thread is None


def test_worker_leaves_a_model_the_page_loaded(monkeypatch):
    monkeypatch.setattr(sc, "ROWS_IDLE_S", 0.2)
    unloaded = []
    monkeypatch.setattr(sc, "align_rows", lambda a, s, l, v="": _rows(s.split()))
    monkeypatch.setattr(aligner, "is_loaded", lambda: True)   # already resident
    monkeypatch.setattr(aligner, "unload", lambda: unloaded.append(1) or True)
    r = _reader()
    r.gen = 1
    r._queue_rows(1, 0, b"", "one two", "en")
    r._align_thread.join(5)
    assert unloaded == []


# ------------------------------------------------------- the other pieces


def test_the_session_uses_two_intra_op_threads(monkeypatch, tmp_path):
    import onnxruntime as ort
    (tmp_path / aligner.MODEL_FILE).write_bytes(b"x")
    seen = {}

    class FakeSession:
        def __init__(self, path, opts, providers=None):
            seen["threads"] = opts.intra_op_num_threads
            seen["providers"] = providers

    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(aligner, "_sess", None)
    aligner._session(tmp_path)
    assert seen == {"threads": 2, "providers": ["CPUExecutionProvider"]}
    monkeypatch.setattr(aligner, "_sess", None)


def test_app_attr_prefers_the_module_already_loaded(monkeypatch):
    import sys
    import types
    fake = types.ModuleType("app")
    fake._resolve_ffmpeg = lambda: "ffmpeg-from-loaded-app"
    monkeypatch.setitem(sys.modules, "app", fake)
    assert aligner._app_attr("_resolve_ffmpeg")() == "ffmpeg-from-loaded-app"


def test_now_playing_accepts_rows_and_old_clients_still_work():
    from fastapi.testclient import TestClient
    import app as app_mod
    client = TestClient(app_mod.app)
    with app_mod._now_lock:
        app_mod._now_playing.clear()
    client.post("/api/now-playing", json={"event": "start", "session": "s9",
                                          "segments": ["Hi there."]})
    rows = _rows(["Hi", "there."])
    r = client.post("/api/now-playing", json={
        "event": "segment", "session": "s9", "index": 0, "duration": 1.0,
        "words": ["Hi", "there."], "rows": rows, "at": 1.0})
    assert r.status_code == 200
    with app_mod._now_lock:
        assert app_mod._now_playing["segment"]["rows"] == rows
    r = client.post("/api/now-playing", json={
        "event": "segment", "session": "s9", "index": 1, "duration": 1.0,
        "words": ["Hi"], "at": 2.0})
    assert r.status_code == 200
    with app_mod._now_lock:
        assert app_mod._now_playing["segment"]["rows"] == []
        app_mod._now_playing.clear()


# ------------------------------------------------------------------ paint.js

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

HARNESS = r"""
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8").replace(/\r\n/g, "\n");
const start = src.indexOf("function segmentRows(");
if (start < 0) { console.log("__RESULT__" + JSON.stringify({ error: "not found" })); process.exit(0); }
const end = src.indexOf("\n  }\n", start) + 5;
const fn = src.slice(start, end);
const estimate = function (words, d) {
  return words.map(function (w, i) { return { w: w, start: i, end: i + 1, est: true }; });
};
const api = new Function("wordEstimateRows", "window", fn + "return segmentRows;")(estimate, {});
const words = ["a", "b"];
const good = [{ w: "a", start: 0.1, end: 0.4 }, { w: "b", start: 0.5, end: 0.9 }];
const cases = {
  match: api({ rows: good }, words, 1),
  short: api({ rows: good.slice(0, 1) }, words, 1),
  none: api({}, words, 1),
  empty: api({ rows: [] }, words, 1),
  junk: api({ rows: [{ w: "a" }, { w: "b" }] }, words, 1),
  notarray: api({ rows: "x" }, words, 1),
};
const out = {};
for (const k of Object.keys(cases)) out[k] = cases[k].map(function (r) { return !!r.est; });
console.log("__RESULT__" + JSON.stringify(out));
"""


@requires_node
def test_paint_uses_rows_only_when_their_length_matches(tmp_path):
    harness = tmp_path / "rows.js"
    harness.write_text(HARNESS, encoding="utf-8")
    done = subprocess.run(
        [shutil.which("node"), str(harness),
         str(HERE / "extension" / "paint.js")],
        capture_output=True, text=True, timeout=30)
    line = [l for l in done.stdout.splitlines() if l.startswith("__RESULT__")]
    assert line, done.stderr
    got = json.loads(line[0][len("__RESULT__"):])
    assert "error" not in got, got
    assert got["match"] == [False, False]            # the aligner's rows
    for k in ("short", "none", "empty", "junk", "notarray"):
        assert got[k] == [True, True], k             # the estimate


# ------------------------------------------------------- review follow-ups


class _Caps:
    def __init__(self, native):
        self.native_g2p = frozenset(native)


class _Eng:
    def __init__(self, id, native):
        self.id, self.capabilities = id, _Caps(native)


def test_slovak_fixes_only_for_an_engine_that_reads_letters(monkeypatch):
    import slovak
    seen = []
    monkeypatch.setattr(slovak, "soften", lambda t: t.replace("ti", "ty"))
    monkeypatch.setattr(slovak, "engine_fixes",
                        lambda t, eng: seen.append(eng) or t)
    words = ["tika", "tim"]
    monkeypatch.setattr(sc, "_engine_for", lambda v, l: _Eng("supertonic", []))
    assert sc._spoken_words(words, "sk", "supertonic:M2") == ["tyka", "tym"]
    assert seen == ["supertonic"]                      # the real engine id
    monkeypatch.setattr(sc, "_engine_for", lambda v, l: _Eng("piper", ["sk"]))
    assert sc._spoken_words(words, "sk", "piper:x") == words   # unfixed
    monkeypatch.setattr(sc, "_engine_for", lambda v, l: None)
    assert sc._spoken_words(words, "sk", "?") == words
    assert sc._spoken_words(words, "en", "supertonic:M5") == words


def test_app_attr_finds_the_server_when_it_is_main(monkeypatch):
    import sys
    import types
    main = types.ModuleType("__main__")
    main._resolve_ffmpeg = lambda: "ffmpeg-from-main"
    monkeypatch.delitem(sys.modules, "app", raising=False)
    monkeypatch.setitem(sys.modules, "__main__", main)
    assert aligner._app_attr("_resolve_ffmpeg")() == "ffmpeg-from-main"
    assert "app" not in sys.modules                    # no second import


def _synth_reader(monkeypatch, tmp_path, baking):
    monkeypatch.setattr(sc, "TEMP_DIR", tmp_path)
    plain, baked = _wav(0.5), _wav(0.8)
    monkeypatch.setattr(sc, "api_speak", lambda *a, **k: plain)
    monkeypatch.setattr(sc, "_wants_bake", lambda *a: baking)
    monkeypatch.setattr(sc, "_bake_ramp", lambda *a: baked)
    r = _reader()
    r.gen = 1
    r.np_session = "s"
    r.pinned = {"lang": "en", "voice": "auto"}
    jobs = []
    monkeypatch.setattr(r, "_queue_rows", lambda *a: jobs.append(a))
    return r, plain, baked, jobs


def test_the_queued_bytes_are_the_baked_clip_that_is_played(monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "_rows_wanted", lambda live: True)
    r, plain, baked, jobs = _synth_reader(monkeypatch, tmp_path, baking=True)
    r._synth_one(1, 1, "Two words.", ["en", "en"])
    assert jobs[0][2] == baked != plain
    assert (tmp_path / "seg0001.wav").read_bytes() == baked   # same as played


def test_the_gate_is_asked_after_sentence_one_and_once_per_read(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(sc, "_rows_wanted", lambda live: asked.append(1) or True)
    r, _, _, jobs = _synth_reader(monkeypatch, tmp_path, baking=False)
    r._synth_one(1, 0, "One.", ["en"])
    assert asked == [] and jobs == []                  # first sound is not delayed
    r._synth_one(1, 1, "Two.", ["en"])
    r._synth_one(1, 2, "Three.", ["en"])
    assert asked == [1] and len(jobs) == 2


def test_a_gated_off_synth_queues_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "_rows_wanted", lambda live: False)
    r, _, _, jobs = _synth_reader(monkeypatch, tmp_path, baking=False)
    r._synth_one(1, 1, "Two.", ["en"])
    r._synth_one(1, 2, "Three.", ["en"])
    assert jobs == [] and r.rows_gen == 0


def test_a_failing_rows_step_never_costs_the_sentence(monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "_rows_wanted", lambda live: True)
    monkeypatch.setattr(sc, "log", lambda *a, **k: None)
    r, _, _, _ = _synth_reader(monkeypatch, tmp_path, baking=False)

    def boom(*a):
        raise RuntimeError("no thread for you")

    monkeypatch.setattr(r, "_queue_rows", boom)
    assert r._synth_one(1, 1, "Two.", ["en"]) is True
    assert r.files[1]                                   # audio kept
    assert r.rows_gen == 0                              # stops trying this read


def test_rows_arriving_after_a_newer_read_are_dropped(monkeypatch):
    monkeypatch.setattr(sc, "ROWS_IDLE_S", 0.2)
    r = _reader()
    r.gen = 3

    def slow_align(audio, segment, lang, voice=""):
        r.gen = 4                                      # a new read began mid-align
        return _rows(segment.split())

    monkeypatch.setattr(sc, "align_rows", slow_align)
    monkeypatch.setattr(aligner, "is_loaded", lambda: True)
    r._queue_rows(3, 1, b"", "one two", "en")
    r._align_thread.join(5)
    assert r.rows == {}
