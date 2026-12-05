"""`hidden_voices`: the voices kept out of the Voice menus.

The list rides /api/settings as its own PATCH, so a full slider save that does
not send it must leave it alone, and junk in it must be cleaned, not stored.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "clipboard.json")
    return TestClient(app_module.app)


def test_default_hides_only_the_gemini_voices(tmp_path, monkeypatch):
    # Each Gemini read spends a free request, so those 30 start hidden.
    client = _client(tmp_path, monkeypatch)
    hv = client.get("/api/settings").json()["hidden_voices"]
    assert len(hv) == 30 and all(n.startswith("gemini:") for n in hv)


def test_round_trip_and_other_saves_keep_it(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    names = ["kokoro:jf_alpha", "kokoro:zf_xiaobei"]
    assert client.post("/api/settings", json={"hidden_voices": names}).status_code == 200
    assert client.post("/api/settings", json={"speed": 1.4}).status_code == 200
    got = client.get("/api/settings").json()
    assert got["hidden_voices"] == names
    assert got["speed"] == 1.4


def test_duplicates_and_blanks_are_dropped(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    sent = ["kokoro:jf_alpha", " ", "kokoro:jf_alpha", "piper:x"]
    r = client.post("/api/settings", json={"hidden_voices": sent})
    assert r.status_code == 200
    assert r.json()["hidden_voices"] == ["kokoro:jf_alpha", "piper:x"]


# --- the page half, run for real by node ----------------------------------
# Same arrangement as tests/test_voice_mix_js.py: the block between the
# ==hidden-voices== markers is extracted and its pure helpers are called.

PAGE = (app_module.HERE / "static" / "index.html").read_text(encoding="utf-8")
requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

CFG = {"engines": [
    {"id": "supertonic", "voices": [
        {"name": "supertonic:F1", "languages": ["sk", "en", "ja"]}]},
    {"id": "kokoro", "voices": [
        {"name": "kokoro:af_heart", "languages": ["en"]},
        {"name": "kokoro:af_bella", "languages": ["en"]},
        {"name": "kokoro:jf_alpha", "languages": ["ja"]},
        {"name": "kokoro:zf_xiaobei", "languages": ["zh"]}]},
]}


def _js(expr: str, tmp_path: Path):
    start = PAGE.index("/* ==hidden-voices-start== */")
    end = PAGE.index("/* ==hidden-voices-end== */")
    harness = tmp_path / "hv_harness.js"
    harness.write_text(PAGE[start:end] + f"\nconst CFG = {json.dumps(CFG)};\n"
                       f"console.log(JSON.stringify({expr}));\n", encoding="utf-8")
    r = subprocess.run([shutil.which("node"), str(harness)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@requires_node
def test_hidden_voice_leaves_the_menu_unless_in_use(tmp_path):
    got = _js("""[
      menuVoiceShown({name: "kokoro:jf_alpha"}, new Set(["kokoro:jf_alpha"]), [], true),
      menuVoiceShown({name: "kokoro:jf_alpha"}, new Set(["kokoro:jf_alpha"]), ["kokoro:jf_alpha"], true),
      menuVoiceShown({name: "kokoro:jf_alpha"}, new Set(["kokoro:jf_alpha"]), [], false),
      menuVoiceShown({name: "kokoro:af_heart"}, new Set(["kokoro:jf_alpha"]), [], true)]""",
              tmp_path)
    # hidden; kept because in use; kept because everything is hidden; not hidden
    assert got == [False, True, True, True]


@requires_node
def test_groups_put_multilingual_voices_apart(tmp_path):
    got = _js("menuVoiceGroups(CFG).map(e => [e.eng.id, e.groups.map(g => g.lang + ':' + g.voices.length)])",
              tmp_path)
    assert got == [["supertonic", ["multi:1"]], ["kokoro", ["en:2", "ja:1", "zh:1"]]]


@requires_node
def test_only_my_languages_keeps_single_hides(tmp_path):
    """Hiding other languages adds to the list; it never un-hides af_bella."""
    got = _js('[...hideOtherLanguages(CFG, new Set(["kokoro:af_bella"]), ["sk", "en"])].sort()',
              tmp_path)
    assert got == ["kokoro:af_bella", "kokoro:jf_alpha", "kokoro:zf_xiaobei"]


@requires_node
def test_prune_drops_uninstalled_names_only(tmp_path):
    got = _js('[...pruneHiddenVoices(CFG, new Set(["kokoro:jf_alpha", "kokoro:gone", '
              '"google:sk-SK-x"]))].sort()', tmp_path)
    # kokoro lists no "gone"; google is not in the config, so its name stays
    assert got == ["google:sk-SK-x", "kokoro:jf_alpha"]
