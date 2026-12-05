"""Todo-6: POST /api/timings from the audio cache (D3).

Contract: body {text, lang, voice, speed} -> {"timings": [...]};
cache HIT on a synthesized clip -> align (same _supertonic_word_timings /
_piper_word_timings path with the REAL cached audio) -> locked [{w,start,end}]
rows with plain w (D5); row cache beside the clip makes the replay free;
MISS / OFFLINE / NO-GO -> 200 [], never 500, never an estimate.
400 on a bad engine:voice, matching _segment_timings.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import requires_voice
from fastapi.testclient import TestClient

import app
import audio_cache
import slovak


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Point the audio (+ row) cache at a throwaway directory."""
    monkeypatch.setenv("SUPERTONIC_CACHE_DIR", str(tmp_path / "audio"))
    monkeypatch.delenv("SUPERTONIC_NO_CACHE", raising=False)
    monkeypatch.delenv("SUPERTONIC_OFFLINE", raising=False)
    monkeypatch.setenv("SUPERTONIC_CACHE_MB", "512")
    monkeypatch.setattr(audio_cache, "_bytes_since_sweep", 0)
    assert "pytest" in str(audio_cache.cache_dir()).lower()
    return audio_cache.cache_dir()


@pytest.fixture
def client():
    return TestClient(app.app)


SR = 44100
VOICE = "supertonic:F1"
TEXT = "ahoj svet"
LANG = "sk"


def tone(seconds: float = 1.0, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def body(**kw):
    base = {"text": TEXT, "lang": LANG, "voice": VOICE, "speed": 1.0}
    base.update(kw)
    return base


def stub_align_full_span(calls: dict):
    """Fake aligner: tiles the whole clip, so anchor gates pass honestly."""

    def fake(wav, rate, toks, *, role="job"):
        # `role` is the M8 CPU-lane gate: keyword-only on the real align(),
        # and /api/timings passes role="job-cpu".
        calls["n"] = calls.get("n", 0) + 1
        calls["role"] = role
        dur = len(np.asarray(wav).squeeze()) / rate
        n = len(toks)
        return [(i * dur / n, (i + 1) * dur / n) for i in range(n)]

    return fake


def put_clip(monkeypatch, text=TEXT, lang=LANG, voice=VOICE, speed=1.0,
             total_steps=8, wav=None):
    """Store a clip exactly where synthesize() would have put it."""
    _eng, _chosen, _fixed, _rate, key = app._spoken_cache_key(
        text, voice, lang, total_steps, speed)
    assert audio_cache.put(key, wav if wav is not None else tone(), SR) is True
    return key


# ---- contract: miss / bad voice / bad lang --------------------------------

def test_miss_returns_200_empty(client, cache):
    r = client.post("/api/timings", json=body(text="never synthesized words"))
    assert r.status_code == 200
    assert r.json() == {"timings": []}


def test_unknown_voice_400(client, cache):
    r = client.post("/api/timings", json=body(voice="nope:nobody"))
    assert r.status_code == 400


def test_colonless_voice_400_matches_segment_timings(client, cache):
    assert client.post("/api/timings", json=body(voice="F1")).status_code == 400
    with pytest.raises(Exception):
        app._segment_timings(["a"], "F1", 0)


def test_unknown_lang_400(client, cache):
    assert client.post("/api/timings", json=body(lang="zz")).status_code == 400


def test_blank_text_400(client, cache):
    assert client.post("/api/timings", json=body(text="   ")).status_code == 400


# ---- contract: hit -> locked rows, replay free -----------------------------

def test_hit_returns_locked_rows(client, cache, monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(app.aligner, "align", stub_align_full_span(calls))
    put_clip(monkeypatch)
    r = client.post("/api/timings", json=body())
    assert r.status_code == 200
    rows = r.json()["timings"]
    assert [row["w"] for row in rows] == ["ahoj", "svet"]  # plain w (D5)
    assert all(set(row) == {"w", "start", "end"} for row in rows)
    starts = [row["start"] for row in rows]
    assert all(b > a for a, b in zip(starts, starts[1:]))
    assert calls.get("n") == 1


def test_second_call_served_from_row_cache(client, cache, monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(app.aligner, "align", stub_align_full_span(calls))
    put_clip(monkeypatch)
    first = client.post("/api/timings", json=body()).json()["timings"]
    assert calls.get("n") == 1
    second = client.post("/api/timings", json=body()).json()["timings"]
    assert second == first
    assert calls.get("n") == 1, "replay must not re-align"


@requires_voice("piper:en_US-lessac-medium")
def test_piper_hit_uses_post_ffmpeg_path(client, cache, monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(app.aligner, "align", stub_align_full_span(calls))
    voice = "piper:en_US-lessac-medium"
    put_clip(monkeypatch, text="hello world", lang="en", voice=voice,
             wav=tone())
    # piper voices speak at 22050; the cached clip is what the ear hears
    r = client.post("/api/timings", json=body(
        text="hello world", lang="en", voice=voice))
    assert r.status_code == 200
    assert [row["w"] for row in r.json()["timings"]] == ["hello", "world"]
    assert calls.get("n") == 1


# ---- contract: key agreement with synthesize() ------------------------------

def test_key_matches_synthesize_convention_supertonic_sk():
    """The handler must look up the clip synthesize() stored: for sk on an
    engine without native_g2p the key is built from the SOFTENED text."""
    _eng, chosen, _fixed, _rate, key = app._spoken_cache_key(
        TEXT, VOICE, LANG, 8, 1.0)
    expect = audio_cache.key_for(slovak.soften(TEXT), chosen.id, LANG, 8, 1.0,
                                 engine="supertonic", version="3")
    assert key == expect


def test_key_matches_synthesize_convention_en_plain():
    _eng, _chosen, _fixed, _rate, key = app._spoken_cache_key(
        "hello world", VOICE, "en", 8, 1.0)
    expect = audio_cache.key_for("hello world", "F1", "en", 8, 1.0,
                                 engine="supertonic", version="3")
    assert key == expect


# ---- contract: version bump invalidates rows with the clip ------------------

def test_version_bump_invalidates_rows(client, cache, monkeypatch):
    import engines

    calls: dict = {}
    monkeypatch.setattr(app.aligner, "align", stub_align_full_span(calls))
    put_clip(monkeypatch)
    assert client.post("/api/timings", json=body()).json()["timings"] != []
    eng = engines.resolve(VOICE)[0]
    monkeypatch.setattr(eng, "version", "3-bump")
    try:
        r = client.post("/api/timings", json=body())
        assert r.status_code == 200
        assert r.json() == {"timings": []}
    finally:
        monkeypatch.undo()


# ---- contract: OFFLINE / crash / kokoro-en ----------------------------------

def test_offline_no_model_returns_empty(client, cache, monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(app.aligner, "align", stub_align_full_span(calls))
    monkeypatch.setattr(app.aligner, "is_ready", lambda *a: False)
    monkeypatch.setenv("SUPERTONIC_OFFLINE", "1")
    put_clip(monkeypatch)  # clip present: only OFFLINE may force []
    r = client.post("/api/timings", json=body())
    assert r.status_code == 200
    assert r.json() == {"timings": []}
    assert calls.get("n", 0) == 0, "offline must refuse fetch, never align"


def test_aligner_crash_never_500(client, cache, monkeypatch):
    def boom(*a):
        raise RuntimeError("gpu gone")

    monkeypatch.setattr(app.aligner, "align", boom)
    put_clip(monkeypatch)
    r = client.post("/api/timings", json=body())
    assert r.status_code == 200
    assert r.json() == {"timings": []}


def test_kokoro_en_never_resynthesizes(client, cache, monkeypatch):
    import engines

    calls: dict = {}
    monkeypatch.setattr(app.aligner, "align", stub_align_full_span(calls))
    eng = engines.resolve("kokoro:af_heart")[0]

    def boom(*a, **k):
        raise AssertionError("must not run a second synthesis")

    monkeypatch.setattr(eng, "word_timings", boom)
    put_clip(monkeypatch, text="hello world", lang="en",
             voice="kokoro:af_heart")
    r = client.post("/api/timings", json=body(
        text="hello world", lang="en", voice="kokoro:af_heart"))
    assert r.status_code == 200
    assert r.json() == {"timings": []}  # D10 owns EN rows, not this todo
    assert calls.get("n", 0) == 0


# ---- D10 (todo-8): one timed run serves audio+rows; serve is zero-inference -

def _d10_key(text, lang="en", voice="kokoro:af_heart"):
    """Row-cache key exactly as the D10 segments branch computes it."""
    steps = int(app.read_settings().get("total_steps", 8))
    spd = float(app.read_settings().get("speed", 1.0))
    _, _, _, _, key = app._spoken_cache_key(text, voice, lang, steps, spd)
    return key


def _d10_rows():
    return [{"w": "hello", "start": 0.1, "end": 0.4},
            {"w": "for", "start": 0.45, "end": 0.6, "g": 1},
            {"w": "the", "start": 0.45, "end": 0.6, "g": 1},
            {"w": "world", "start": 0.65, "end": 0.9}]


def _plant_rows(cache, key, rows):
    """Row file + sibling clip, exactly as a timed synthesis leaves them."""
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{key}.timings.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    assert audio_cache.put(key, tone(), SR) is True


def _boom_model(*a, **k):
    raise AssertionError("serve path must not run the model")


def _no_validate(monkeypatch):
    """Stub char validation: `clean_text(text)` with no engine loads the
    supertonic session via default_engine() — and under this file's `cache`
    fixture SUPERTONIC_CACHE_DIR diverts the supertonic WEIGHTS dir into the
    tmp dir, so the loader wipes it and re-downloads 26 model files (todo-8
    e2e finding, recorded in evidence). These serve-path tests pin row
    serving, not char validation; plain-ASCII fixture texts pass validation
    unchanged either way, so identity here is honest, not a shortcut.
    """
    monkeypatch.setattr(app, "clean_text", lambda text, eng=None: (text, []))


def test_d10_segments_serves_cached_rows_zero_inference(
        client, cache, monkeypatch):
    import engines
    eng = engines.resolve("kokoro:af_heart")[0]
    monkeypatch.setattr(eng, "word_timings", _boom_model)
    monkeypatch.setattr(eng, "synthesize", _boom_model)
    monkeypatch.setattr(eng, "synthesize_timed", _boom_model)
    _no_validate(monkeypatch)
    rows = _d10_rows()
    _plant_rows(cache, _d10_key("hello for the world"), rows)
    r = client.post("/api/segments", json={
        "text": "hello for the world", "lang": "en",
        "voice": "kokoro:af_heart", "start_seg": 0})
    assert r.status_code == 200
    assert r.json()["timings"][0] == rows  # verbatim, "g" intact


def test_d10_segments_miss_zero_inference(client, cache, monkeypatch):
    import engines
    eng = engines.resolve("kokoro:af_heart")[0]
    monkeypatch.setattr(eng, "word_timings", _boom_model)
    monkeypatch.setattr(eng, "synthesize", _boom_model)
    monkeypatch.setattr(eng, "synthesize_timed", _boom_model)
    _no_validate(monkeypatch)
    r = client.post("/api/segments", json={
        "text": "never spoken kokoro words here", "lang": "en",
        "voice": "kokoro:af_heart", "start_seg": 0})
    assert r.status_code == 200
    assert r.json()["timings"] == []  # seg-only, no second run


def test_d10_segments_sk_never_native(client, cache, monkeypatch):
    import engines
    eng = engines.resolve("kokoro:af_heart")[0]
    monkeypatch.setattr(eng, "word_timings", _boom_model)
    monkeypatch.setattr(eng, "synthesize", _boom_model)
    monkeypatch.setattr(eng, "synthesize_timed", _boom_model)
    _no_validate(monkeypatch)
    rows = _d10_rows()
    _plant_rows(cache, _d10_key("ahoj svet", lang="sk"), rows)
    r = client.post("/api/segments", json={
        "text": "ahoj svet", "lang": "sk",
        "voice": "kokoro:af_heart", "start_seg": 0})
    assert r.status_code == 200
    assert r.json()["timings"] == []  # SK seg-only even with rows on disk


def test_d10_row_cache_roundtrip_allows_fused_g(client, cache):
    rows = _d10_rows()
    _plant_rows(cache, "d10probe", rows)
    app._write_timing_rows("d10probe", rows)
    assert app._read_timing_rows("d10probe") == rows
    # Bad shape is rejected by validation, not by the orphan sweep: plant a
    # sibling clip first so the file survives the sweep, then overwrite bad.
    _plant_rows(cache, "d10bad", rows)
    app._write_timing_rows("d10bad", [{"w": "x"}])
    assert app._read_timing_rows("d10bad") is None


def _needs_kokoro_model():
    from engines.kokoro import KokoroEngine
    return pytest.mark.skipif(
        not KokoroEngine().is_ready(),
        reason="kokoro model files absent (local-only)")


@_needs_kokoro_model()
def test_d10_synthesize_one_timed_run_stores_rows(client, cache):
    import engines
    eng = engines.resolve("kokoro:af_heart")[0]
    kok = eng._load()
    calls = {"create": 0, "timed": 0}
    oc, ot = kok.create, kok.create_timed
    kok.create = lambda *a, **k: (
        calls.__setitem__("create", calls["create"] + 1),
        oc(*a, **k))[1]
    kok.create_timed = lambda *a, **k: (
        calls.__setitem__("timed", calls["timed"] + 1),
        ot(*a, **k))[1]
    try:
        wav, dur, _elapsed, backend = app.synthesize(
            "She sells seashells by the seashore.", "kokoro:af_heart",
            "en", 8, 1.0, role=app.JOB)
    finally:
        kok.create, kok.create_timed = oc, ot
    assert calls == {"create": 0, "timed": 1}  # one run, not two
    assert backend == "CPU (Kokoro)" and dur > 0 and wav.size > 0
    _, _, _, _, key = app._spoken_cache_key(
        "She sells seashells by the seashore.", "kokoro:af_heart",
        "en", 8, 1.0)
    rows = app._read_timing_rows(key)
    assert rows and [r["w"] for r in rows] == \
        "She sells seashells by the seashore.".split()
    assert all(r["end"] <= dur + 0.08 for r in rows)
