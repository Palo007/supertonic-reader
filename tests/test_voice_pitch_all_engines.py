"""A pitch-shifted voice on every engine, not only Supertonic.

`af_heart~-3` is Kokoro's af_heart three semitones lower. The shift is an
ffmpeg pass on the finished clip, so the model is asked for voice A itself
and any engine can make one. Blends (`A+B@40`) still need `can_mix`.

Every test points `mixes.PATH` at a tmp file, so the real `mixes.json` is
never written. The engines are faked where a real model would be slow or
need a key, so nothing here speaks.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import audio_cache
import engines
import mixes as mixes_module
from engines.base import Mix, Synth


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(mixes_module, "PATH", tmp_path / "mixes.json")
    yield
    app_module._push_mixes()


@pytest.fixture
def client(store):
    return TestClient(app_module.app)


def _first_voice(engine_id: str) -> str:
    eng = engines.get(engine_id)
    voices = eng.list_voices()
    if not voices:
        pytest.skip(f"no {engine_id} voice installed")
    return voices[0].id


@pytest.mark.parametrize("engine_id", ["piper", "kokoro", "google"])
def test_a_solo_recipe_resolves_on_every_engine(engine_id):
    a = _first_voice(engine_id)
    eng, voice = engines.resolve(f"{engine_id}:{a}~-3")
    assert eng.id == engine_id
    assert voice.mix_of == Mix(a, "", 0, pitch=-3.0)
    base = eng.voice(a)
    assert voice.languages == base.languages and voice.gender == base.gender


@pytest.mark.parametrize("engine_id", ["piper", "kokoro", "google"])
def test_a_blend_is_still_refused_where_voices_cannot_be_averaged(engine_id):
    eng = engines.get(engine_id)
    voices = eng.list_voices()
    if len(voices) < 2:
        pytest.skip("needs two voices")
    assert eng.voice(f"{voices[0].id}+{voices[1].id}@40") is None
    assert eng.voice(f"{voices[0].id}+{voices[1].id}@40~-2") is None


@pytest.mark.parametrize("engine_id", ["piper", "kokoro", "google"])
def test_save_list_edit_delete_a_pitched_voice(client, engine_id):
    a = _first_voice(engine_id)
    r = client.post("/api/mixes", json={"engine": engine_id, "a": a,
                                        "pitch": -2, "label": "Deep"})
    assert r.status_code == 200, r.text
    name = f"{engine_id}:{a}~-2"
    assert r.json()["name"] == name

    cfg = client.get("/api/config").json()
    eng = [e for e in cfg["engines"] if e["id"] == engine_id][0]
    rec = [v for v in eng["voices"] if v["name"] == name]
    assert rec and rec[0]["label"] == "Deep" and rec[0]["mix"]["pitch"] == -2

    # rename in place: same recipe, new label, still one row
    r = client.post("/api/mixes", json={"engine": engine_id, "a": a,
                                        "pitch": -2, "label": "Deeper"})
    rows = [m for m in r.json()["mixes"] if m["name"] == name]
    assert len(rows) == 1 and rows[0]["label"] == "Deeper"

    assert client.delete(f"/api/mixes/{name}").status_code == 200
    assert client.delete(f"/api/mixes/{name}").status_code == 404


def test_a_blend_save_on_a_non_mixing_engine_says_why(client):
    voices = engines.get("kokoro").list_voices()
    if len(voices) < 2:
        pytest.skip("needs two kokoro voices")
    r = client.post("/api/mixes", json={"engine": "kokoro", "a": voices[0].id,
                                        "b": voices[1].id, "pct": 40})
    assert r.status_code == 400
    assert "cannot be mixed" in r.json()["detail"]


def test_a_saved_blend_row_is_not_shown_on_a_non_mixing_engine():
    eng = engines.get("kokoro")
    voices = eng.list_voices()
    if len(voices) < 2:
        pytest.skip("needs two kokoro voices")
    try:
        eng.set_mixes([Mix(voices[0].id, voices[1].id, 40),
                       Mix(voices[0].id, "", 0, pitch=2.0)])
        assert [m.id for m in eng.saved_mixes] == [f"{voices[0].id}~+2"]
    finally:
        app_module._push_mixes()


@pytest.mark.parametrize("engine_id", ["piper", "kokoro", "google"])
def test_the_router_asks_the_model_for_voice_a_and_shifts_after(monkeypatch, engine_id):
    a = _first_voice(engine_id)
    eng = engines.get(engine_id)
    monkeypatch.setattr(audio_cache, "get", lambda key: None)
    monkeypatch.setattr(audio_cache, "put", lambda *k: None)
    asked, shifted = [], []

    def fake_synth(text, voice, lang, **_kw):
        asked.append(voice)
        return Synth(wav=np.zeros(2205, np.float32), duration=0.1,
                     sample_rate=22050, backend="fake")

    # On the instance, not the class: an instance attribute left by another
    # test would shadow a class patch and the real model would run.
    monkeypatch.setattr(eng, "synthesize", fake_synth)
    if hasattr(eng, "synthesize_timed"):
        monkeypatch.setattr(eng, "synthesize_timed", lambda *x, **k: None)

    def fake_shift(wav, st, rate=44100, tempo=1.0):
        shifted.append(st)
        return np.asarray(wav, np.float32).squeeze()

    monkeypatch.setattr(app_module, "_pitch_shift", fake_shift)
    lang = eng.voice(a).languages[0]
    app_module.synthesize("Hello there.", f"{engine_id}:{a}~+1.5", lang, 4, 1.0)
    assert asked == [a]
    assert shifted == [1.5]


# -------------------------------------------------------------- the page ---

PAGE = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_offers_pitch_on_every_engine_and_blend_only_where_it_works(tmp_path):
    block = PAGE[PAGE.index("/* ==mix-start== */"):PAGE.index("/* ==mix-end== */")]
    cfg = {"engines": [
        {"id": "supertonic", "capabilities": {"can_mix": True},
         "voices": [{"id": "F1"}, {"id": "M2"},
                    {"id": "M2~-3", "name": "supertonic:M2~-3",
                     "mix": {"a": "M2", "b": "", "pct": 0, "pitch": -3}}]},
        {"id": "kokoro", "capabilities": {"can_mix": False},
         "voices": [{"id": "af_heart"}, {"id": "am_adam"}]},
        {"id": "google", "capabilities": {}, "voices": [{"id": "sk-SK-A"}]},
        {"id": "empty", "capabilities": {"can_mix": True}, "voices": []},
    ]}
    body = "const CFG = " + json.dumps(cfg) + ";\n" + """
const ids = mixEngines(CFG).map(e => e.id);
if (JSON.stringify(ids) !== JSON.stringify(["supertonic", "kokoro", "google"])) {
  console.error("engines:", JSON.stringify(ids)); process.exit(1);
}
if (!mixCanBlend(CFG, "supertonic")) process.exit(2);
if (mixCanBlend(CFG, "kokoro") || mixCanBlend(CFG, "google")) process.exit(3);
if (mixableVoices(CFG, "kokoro").length !== 2) process.exit(4);
const saved = mixSavedVoices(CFG).map(r => r.voice.id);
if (JSON.stringify(saved) !== JSON.stringify(["M2~-3"])) process.exit(5);
if (mixName("kokoro", "af_heart", "", 0, -2) !== "kokoro:af_heart~-2") process.exit(6);
console.log("ok");
"""
    harness = tmp_path / "h.js"
    harness.write_text(block + "\n" + body, encoding="utf-8")
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
