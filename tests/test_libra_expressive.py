# -*- coding: utf-8 -*-
"""Libra's expressive controls - plan step P2.

Style, pace and the inline sound tags: where the lists come from (the model's
own config.json), that style and pace are in the audio-cache key but only when
used, that tags are kept for Libra and stripped for everyone else, and the
HTTP wiring. The page side is in tests/test_expressive_ui_js.py.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import audio_cache
import engines
from engines.base import Capabilities
from engines.libra import MODEL_DIR, LibraEngine, read_options

needs_model = pytest.mark.skipif(
    not LibraEngine(MODEL_DIR).is_ready(), reason="libra model not built")

CFG = {"styles": {"warm": ["warm and gentle"], "whispering": ["whispering"]},
       "paces": {"slow": "slowly", "fast": "quickly"},
       "tags": ["<laugh>", "<sigh>", "<short pause>"]}
BASE = dict(text="Hello there.", voice="nina", lang="en", total_steps=8, speed=1.0)


@pytest.fixture
def tags(monkeypatch):
    monkeypatch.setattr(engines, "known_tags", lambda: tuple(CFG["tags"]))


# --- capabilities ------------------------------------------------------------

def test_default_capabilities_have_no_expressive_controls():
    c = Capabilities()
    assert c.styles == () and c.paces == () and c.tags == ()


def test_libra_reads_its_lists_from_the_model_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CFG), encoding="utf-8")
    assert read_options(tmp_path) == (("warm", "whispering"), ("slow", "fast"),
                                      ("<laugh>", "<sigh>", "<short pause>"))
    c = LibraEngine(tmp_path).capabilities
    assert c.styles == ("warm", "whispering") and c.paces == ("slow", "fast")
    assert c.tags == ("<laugh>", "<sigh>", "<short pause>")


def test_a_missing_model_means_no_controls(tmp_path):
    assert read_options(tmp_path / "none") == ((), (), ())
    assert LibraEngine(tmp_path / "none").capabilities.styles == ()


@needs_model
def test_the_real_model_offers_12_styles_2_paces_22_tags():
    c = LibraEngine(MODEL_DIR).capabilities
    assert len(c.styles) == 12 and "whispering" in c.styles
    assert c.paces == ("slow", "fast")
    assert len(c.tags) == 22 and all(t.startswith("<") and t.endswith(">") for t in c.tags)


def test_other_engines_declare_none():
    for eng in engines.all_engines():
        if eng.id != "libra":
            assert eng.capabilities.styles == () and eng.capabilities.tags == (), eng.id


# --- cache key ---------------------------------------------------------------

def test_no_style_keeps_todays_key():
    plain = audio_cache.key_for(**BASE, engine="libra", version="v")
    assert plain == audio_cache.key_for(**BASE, engine="libra", version="v", style="", pace="")


def test_style_and_pace_change_the_key():
    k = lambda **kw: audio_cache.key_for(**BASE, engine="libra", version="v", **kw)
    keys = {k(), k(style="whispering"), k(style="whispering", pace="slow"),
            k(style="whispering", pace="fast"), k(style="warm")}
    assert len(keys) == 5


def test_expressive_normalisation_per_engine():
    libra = LibraEngine(MODEL_DIR)
    libra.capabilities = Capabilities(**{**LibraEngine._BASE_CAPS, "styles": ("warm", "whispering"),
                                         "paces": ("slow", "fast"), "tags": ("<sigh>",)})
    assert app_module._expressive(libra, "Whispering", "slow") == ("whispering", "slow")
    assert app_module._expressive(libra, "whispering", "bogus") == ("whispering", None)
    assert app_module._expressive(libra, None, "slow") == (None, None)      # pace needs a style
    assert app_module._expressive(libra, "bogus", None) == (None, None)

    class Plain:
        capabilities = Capabilities()
    assert app_module._expressive(Plain(), "whispering", "slow") == (None, None)


@needs_model
def test_the_router_key_differs_for_libra_and_not_for_others(tags):
    k = lambda v, s=None, p=None: app_module._spoken_cache_key(
        "Hello there.", v, "en", 8, 1.0, s, p)[4]
    assert k("libra:nina") != k("libra:nina", "whispering")
    assert k("libra:nina", "whispering") != k("libra:nina", "whispering", "slow")
    assert k("libra:nina", None, "slow") == k("libra:nina")          # pace alone is dropped
    other = next((v for e, v in engines.all_voices() if e.id == "supertonic"), None)
    if other is not None:
        n = engines.qualify("supertonic", other.id)
        assert k(n) == k(n, "whispering", "slow")                    # ignored, so same clip


# --- tags: kept for Libra, stripped for the rest --------------------------------

@pytest.mark.parametrize("raw,want", [
    ("I can't believe it. <sigh> Okay, let's go.", "I can't believe it. Okay, let's go."),
    ("Okay <sigh>, go.", "Okay, go."),
    ("<laugh> Ha.", "Ha."),
    ("Ha <laugh>", "Ha"),
    ("one<short pause>two", "one two"),
    ("a <b>bold</b> <unknown> <sigh>", "a <b>bold</b> <unknown>"),   # unknown <...> untouched
    ("no tags here", "no tags here"),
])
def test_strip_tags_removes_exactly_the_known_set(tags, raw, want):
    assert engines.strip_tags(raw) == want


def test_strip_tags_without_known_tags_is_a_no_op(monkeypatch):
    monkeypatch.setattr(engines, "known_tags", lambda: ())
    assert engines.strip_tags("a <sigh> b") == "a <sigh> b"


@needs_model
def test_router_strips_for_others_and_keeps_for_libra(tags):
    raw = "I can't believe it. <sigh> Okay."
    kept = app_module._spoken_cache_key(raw, "libra:nina", "en", 8, 1.0)
    assert "<sigh>" in kept[2]
    for e, v in engines.all_voices():
        if e.id == "libra":
            continue
        got = app_module._spoken_cache_key(raw, engines.qualify(e.id, v.id), "en", 8, 1.0)
        assert "<sigh>" not in got[2], e.id
        break


# --- HTTP ----------------------------------------------------------------------

@pytest.fixture
def api(tmp_path, monkeypatch, isolated_dict):
    settings = tmp_path / "clipboard.json"
    settings.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    monkeypatch.setattr(app_module, "note_preview", lambda: None)
    seen = []

    def fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **kw):
        seen.append({"text": text, "voice": voice, **kw})
        return (np.zeros(1200, np.float32), 0.05, 0.0, "CPU")

    monkeypatch.setattr(app_module, "synthesize", fake)
    return TestClient(app_module.app), seen


@needs_model
def test_speak_passes_style_and_pace_through(api):
    client, seen = api
    r = client.post("/api/speak", json={"text": "Hello there.", "voice": "libra:nina",
                                        "lang": "en", "style": "whispering", "pace": "slow"})
    assert r.status_code == 200, r.text
    assert seen[-1]["style"] == "whispering" and seen[-1]["pace"] == "slow"


@needs_model
def test_speak_refuses_an_unknown_style_and_pace_for_libra(api):
    client, _ = api
    for extra in ({"style": "angry"}, {"style": "calm", "pace": "warp"}):
        r = client.post("/api/speak", json={"text": "Hi.", "voice": "libra:nina",
                                            "lang": "en", **extra})
        assert r.status_code == 400, r.text


@needs_model
def test_speak_without_style_sends_none(api):
    client, seen = api
    client.post("/api/speak", json={"text": "Hello there.", "voice": "libra:nina", "lang": "en"})
    assert seen[-1]["style"] is None and seen[-1]["pace"] is None


def test_settings_round_trip_the_two_keys():
    assert "expressive_style" in app_module.SHARED_KEYS
    assert app_module.Settings().expressive_style == ""
    assert app_module.Settings().expressive_pace == ""
