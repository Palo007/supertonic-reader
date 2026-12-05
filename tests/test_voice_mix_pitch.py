"""A pitch-shifted mix: `F1+M2@40~-3` is that blend three semitones lower,
`F1+M2@40~+2` two higher.

Blending Supertonic style vectors cannot move pitch (measured: M2 92 Hz,
every blend 88-96 Hz), so the pitch rides in the recipe and the router shifts
the finished clip with ffmpeg (`app._pitch_shift`), keeping its length.

Every test points `mixes.PATH` at a tmp file, so the real `mixes.json` is
never written.
"""

from __future__ import annotations

import json
import os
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
from engines.base import Mix, parse_mix, pitch_tail


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(mixes_module, "PATH", tmp_path / "mixes.json")
    yield
    engines.set_mixes({})


@pytest.fixture
def client(store):
    return TestClient(app_module.app)


# ------------------------------------------------------------- the name ---

@pytest.mark.parametrize("name, pitch", [
    ("F1+M2@40~-3", -3.0), ("F1+M2@40~-2.5", -2.5), ("M2+F1@0~-6", -6.0),
    ("F1+M2@40~+0.5", 0.5), ("F1+M2@40~+6", 6.0), ("F1+M2@40", 0.0),
])
def test_parse_reads_the_pitch_tail(name, pitch):
    mix = parse_mix(name)
    assert mix is not None and mix.pitch == pitch
    assert mix.id == name                        # one spelling, round trip


@pytest.mark.parametrize("name", [
    "F1+M2@40~-0", "F1+M2@40~+0",           # the plain mix under a second name
    "F1+M2@40~-7", "F1+M2@40~+6.5",         # past PITCH_MAX
    "F1+M2@40~-3.0", "F1+M2@40~+03",        # second spellings of 3
    "F1+M2@40~-1.3",                         # not a half step
    "F1+M2@40~3", "F1+M2@40~", "F1+M2@40~-3~-2", "F1+M2@40~+-3",
])
def test_parse_refuses_bad_tails(name):
    assert parse_mix(name) is None


@pytest.mark.parametrize("pitch, tail", [(0, ""), (-3, "~-3"), (2.5, "~+2.5"),
                                         (-0.5, "~-0.5")])
def test_pitch_tail_spelling(pitch, tail):
    assert pitch_tail(pitch) == tail


def test_each_pitch_is_its_own_cache_key():
    keys = {audio_cache.key_for("Ahoj.", parse_mix(n).id, "sk", 8, 1.0)
            for n in ("M2+F1@0", "M2+F1@0~-3", "M2+F1@0~+3")}
    assert len(keys) == 3


@pytest.mark.parametrize("name, words", [("supertonic:M2+F1@0~-3", "3 st lower"),
                                         ("supertonic:M2+F1@0~+2.5", "2.5 st higher")])
def test_a_shifted_mix_resolves_with_a_label_that_says_so(name, words):
    _eng, voice = engines.resolve(name)
    assert words in voice.label and words in voice.notes


# ------------------------------------------------------------ the store ---

@pytest.mark.parametrize("pitch, name", [(-3, "supertonic:M2+F1@0~-3"),
                                         (2, "supertonic:M2+F1@0~+2")])
def test_save_a_shifted_mix_then_list_it(client, pitch, name):
    r = client.post("/api/mixes", json={"engine": "supertonic", "a": "M2",
                                        "b": "F1", "pct": 0, "pitch": pitch,
                                        "label": "Shifted"})
    assert r.status_code == 200, r.text
    assert r.json()["name"] == name
    cfg = client.get("/api/config").json()
    sup = [e for e in cfg["engines"] if e["id"] == "supertonic"][0]
    row = [v for v in sup["voices"] if v["name"] == name]
    assert row and row[0]["label"] == "Shifted"
    assert row[0]["mix"]["pitch"] == float(pitch)


def test_plain_lower_and_higher_are_three_saved_voices(client):
    for pitch in (0, -2.5, 2.5):
        client.post("/api/mixes", json={"engine": "supertonic", "a": "M2",
                                        "b": "F1", "pct": 0, "pitch": pitch})
    names = [r["name"] for r in client.get("/api/mixes").json()["mixes"]]
    assert names == ["supertonic:M2+F1@0", "supertonic:M2+F1@0~-2.5",
                     "supertonic:M2+F1@0~+2.5"]
    r = client.delete("/api/mixes/supertonic:M2+F1@0~-2.5")
    assert r.status_code == 200
    assert [x["name"] for x in r.json()["mixes"]] == ["supertonic:M2+F1@0",
                                                     "supertonic:M2+F1@0~+2.5"]


@pytest.mark.parametrize("pitch", [7, -6.5, 1.3, 100])
def test_bad_pitch_is_refused(client, pitch):
    r = client.post("/api/mixes", json={"engine": "supertonic", "a": "M2",
                                        "b": "F1", "pct": 0, "pitch": pitch})
    assert r.status_code == 400


def test_an_old_row_without_pitch_reads_as_plain(tmp_path):
    path = tmp_path / "mixes.json"
    path.write_text(json.dumps({"mixes": [
        {"engine": "supertonic", "a": "F1", "b": "M2", "pct": 40, "label": "Old"}]}),
        encoding="utf-8")
    rows = mixes_module.read(path)
    assert rows[0]["pitch"] == 0.0
    assert mixes_module.by_engine(rows)["supertonic"][0] == Mix("F1", "M2", 40, "Old")


@pytest.mark.parametrize("bad", ["x", 7, 1.3, [1]])
def test_a_row_with_a_broken_pitch_is_dropped(tmp_path, bad):
    path = tmp_path / "mixes.json"
    path.write_text(json.dumps({"mixes": [
        {"engine": "supertonic", "a": "F1", "b": "M2", "pct": 40, "pitch": bad}]}),
        encoding="utf-8")
    assert mixes_module.read(path) == []     # never read as the plain blend


@pytest.mark.parametrize("empty", [None, 0])
def test_a_row_with_an_empty_pitch_is_plain(tmp_path, empty):
    path = tmp_path / "mixes.json"
    path.write_text(json.dumps({"mixes": [
        {"engine": "supertonic", "a": "F1", "b": "M2", "pct": 40, "pitch": empty}]}),
        encoding="utf-8")
    rows = mixes_module.read(path)
    assert rows and rows[0]["pitch"] == 0.0


# ------------------------------------------------------------- the solo ---

@pytest.mark.parametrize("name, pitch", [("M2~-3", -3.0), ("M2~+2.5", 2.5)])
def test_a_solo_recipe_is_one_voice_shifted(name, pitch):
    mix = parse_mix(name)
    assert mix == Mix("M2", "", 0, pitch=pitch)
    assert mix.id == name and mix.blend_id == "M2"


@pytest.mark.parametrize("name", ["M2~-0", "M2~3", "M2~-7", "M2~-3.0", "M2~"])
def test_a_solo_recipe_needs_a_real_pitch(name):
    assert parse_mix(name) is None


def test_a_solo_voice_keeps_its_parent_identity():
    _eng, voice = engines.resolve("supertonic:M2~-3")
    _eng, m2 = engines.resolve("M2")
    assert voice.gender == m2.gender and voice.languages == m2.languages
    assert voice.label == f"{m2.label}, 3 st lower"


@pytest.mark.parametrize("pct, parent", [(0, "M2"), (100, "F1")])
def test_a_0_or_100_percent_blend_keeps_that_parents_gender(pct, parent):
    _eng, voice = engines.resolve(f"supertonic:M2+F1@{pct}")
    _eng, p = engines.resolve(parent)
    assert voice.gender == p.gender


def test_save_list_delete_a_solo_recipe(client):
    r = client.post("/api/mixes", json={"engine": "supertonic", "a": "M2",
                                        "pitch": -3, "label": "Low M2"})
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "supertonic:M2~-3"
    rows = client.get("/api/mixes").json()["mixes"]
    assert rows[0]["b"] == "" and rows[0]["pitch"] == -3.0
    cfg = client.get("/api/config").json()
    sup = [e for e in cfg["engines"] if e["id"] == "supertonic"][0]
    row = [v for v in sup["voices"] if v["name"] == "supertonic:M2~-3"]
    assert row and row[0]["mix"] == {"a": "M2", "b": "", "pct": 0, "pitch": -3.0}
    assert client.delete("/api/mixes/supertonic:M2~-3").status_code == 200


def test_a_solo_recipe_without_pitch_is_refused(client):
    r = client.post("/api/mixes", json={"engine": "supertonic", "a": "M2"})
    assert r.status_code == 400


def test_every_pitch_of_one_blend_shares_its_style():
    """Pitch does not touch the vectors, so the style cache keeps one entry."""
    from engines.supertonic import Session

    class Style:
        def __init__(self, ttl, dp):
            self.ttl, self.dp = ttl, dp

    class FakeTTS:
        calls = []

        def get_voice_style(self, voice_name):
            self.calls.append(voice_name)
            return Style(np.ones((1, 2)), np.ones((1, 2)))

    sess = Session.__new__(Session)
    sess.tts, sess.styles = FakeTTS(), {}
    plain = sess.style("M2+F1@40")
    assert sess.style("M2+F1@40~-3") is plain
    assert sess.style("M2+F1@40~+2") is plain
    assert sess.style("M2~-3") is sess.style("M2")
    assert sorted(FakeTTS.calls) == ["F1", "M2"]


# ------------------------------------------------------------- the audio ---

def _have_ffmpeg() -> bool:
    return bool(shutil.which(app_module._FFMPEG) or os.path.exists(app_module._FFMPEG))


@pytest.mark.skipif(not _have_ffmpeg(), reason="no ffmpeg")
@pytest.mark.parametrize("semitones, lo, hi", [(-12, 100, 120), (12, 420, 460)])
def test_pitch_shift_keeps_length_and_moves_frequency(semitones, lo, hi):
    rate = 44100
    t = np.arange(rate) / rate
    tone = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    out = app_module._pitch_shift(tone, semitones, rate)
    assert out is not None
    assert len(out) == len(tone)                 # exact: word timings depend on it
    # the last 50 ms is still the tone, not the zero-fill of a lost tail
    assert np.sqrt(np.mean(out[-rate // 20:] ** 2)) > 0.1
    peak = np.argmax(np.abs(np.fft.rfft(out))) * rate / len(out)
    assert lo < peak < hi                        # one octave from 220 Hz


@pytest.mark.skipif(not _have_ffmpeg(), reason="no ffmpeg")
@pytest.mark.parametrize("tempo", [1.25, 2.5])
def test_pitch_and_speed_in_one_pass_give_the_sped_up_length(tempo):
    rate = 44100
    tone = (0.3 * np.sin(2 * np.pi * 220.0 * np.arange(rate * 2) / rate)).astype(np.float32)
    out = app_module._pitch_shift(tone, -6, rate, tempo=tempo)
    assert out is not None and len(out) == round(len(tone) / tempo)
    peak = np.argmax(np.abs(np.fft.rfft(out))) * rate / len(out)
    assert 150 < peak < 160                      # 220 Hz six semitones down


def test_the_router_shifts_only_a_shifted_mix(monkeypatch):
    monkeypatch.setattr(audio_cache, "get", lambda key: None)
    monkeypatch.setattr(audio_cache, "put", lambda *a: None)
    seen = []

    def fake(wav, st, rate=44100, tempo=1.0):
        seen.append(st)
        return np.asarray(wav, np.float32).squeeze()

    monkeypatch.setattr(app_module, "_pitch_shift", fake)
    for name in ("supertonic:M2+F1@0~-2.5", "supertonic:M2~+1",
                 "supertonic:M2+F1@0", "M2"):
        app_module.synthesize("Hello there.", name, "en", 4, 1.0)
    assert seen == [-2.5, 1.0]


def test_a_failed_pitch_pass_still_delivers_the_speed(monkeypatch):
    monkeypatch.setattr(audio_cache, "get", lambda key: None)
    monkeypatch.setattr(audio_cache, "put", lambda *a: None)
    monkeypatch.setattr(app_module, "_pitch_shift", lambda *a, **k: None)
    sped = []
    real = app_module._faster
    monkeypatch.setattr(app_module, "_faster",
                        lambda w, f, r=44100: sped.append(f) or real(w, f, r))
    app_module.synthesize("Hello there.", "supertonic:M2~-2", "en", 4, 1.4)
    assert sped and abs(sped[0] - 1.25) < 1e-6


def test_a_failed_pitch_pass_is_served_not_cached(monkeypatch):
    monkeypatch.setattr(audio_cache, "get", lambda key: None)
    puts = []
    monkeypatch.setattr(audio_cache, "put", lambda *a: puts.append(a))
    monkeypatch.setattr(app_module, "_pitch_shift", lambda *a, **k: None)
    wav, *_ = app_module.synthesize("Hello there.", "supertonic:M2+F1@0~-2",
                                    "en", 4, 1.0)
    assert len(wav) > 0
    assert puts == []


# -------------------------------------------------------------- the page ---

PAGE = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_agrees_with_parse_mix_on_pitch(tmp_path):
    block = PAGE[PAGE.index("/* ==mix-start== */"):PAGE.index("/* ==mix-end== */")]
    cases = []
    for p in (0, 0.5, -0.5, 2.5, -3, 6, -6, 6.5, -7, 1.3):
        name = f"supertonic:M2+F1@0{pitch_tail(p)}"
        cases.append({"p": p, "want": parse_mix(name.split(":", 1)[1]) is not None,
                      "name": name})
    harness = tmp_path / "h.js"
    harness.write_text(block + "\nconst C = " + json.dumps(cases) + ";\n" + """
let bad = 0;
for (const c of C) {
  const ok = mixIsValid("M2", "F1", 0, c.p);
  if (ok !== c.want) { bad++; console.error("valid", JSON.stringify(c), ok); }
  if (ok && mixName("supertonic", "M2", "F1", 0, c.p) !== c.name) {
    bad++; console.error("name", mixName("supertonic", "M2", "F1", 0, c.p), c.name);
  }
}
const want = {
  low: ["M2", "F1", 0, -3, "M2, 3 st lower"],
  high: ["F1", "M2", 100, 2.5, "M2, 2.5 st higher"],
  blend: ["F1", "M2", 40, -1, "F1 + M2 (40%), 1 st lower"],
  plain: ["F1", "M2", 40, 0, "F1 + M2 (40%)"],
};
for (const [k, [a, b, pct, p, label]] of Object.entries(want)) {
  const got = mixDefaultLabel(a, b, pct, p);
  if (got !== label) { bad++; console.error(k, got); }
}
process.exit(bad ? 1 : 0);
""", encoding="utf-8")
    proc = subprocess.run([shutil.which("node"), str(harness)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
