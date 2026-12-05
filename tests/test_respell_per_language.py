# -*- coding: utf-8 -*-
"""Tests for `_respell_per_language`: the Dictionary applied per language
inside a mixed document, instead of once for the whole document.

The bug this fixes: a single whole-document `respell()` call runs the
Dictionary under one resolved language, so a Slovak-only entry never fires
inside an English-dominant document (and the reverse). `isolated_dict`'s
default seed - `atd.` -> `a tak ďalej`, `lang: "sk"` - is exactly that shape.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

import app as app_module

EN = ("This is a long English paragraph about the weather and daily life, "
      "written so that English clearly makes up most of this document "
      "overall.")
SK = "Poznám veľa slovenských slov, napríklad atd. sa niekedy používa na konci vety."


def test_old_single_respell_misses_the_slovak_entry(isolated_dict):
    """Documents the bug being fixed, not the fix: a plain whole-document
    `respell()` under the dominant language ("en") never sees a Slovak-only
    entry at all."""
    text = f"{EN} {SK}"
    old_text, _applied, hits = app_module.respell(text, "en", False)
    assert "a tak ďalej" not in old_text
    assert hits == 0


def test_slovak_entry_fires_inside_english_dominant_document(isolated_dict):
    text = f"{EN} {SK}"
    new_text, applied, hits = app_module._respell_per_language(text, "en", False)
    assert applied is True
    assert hits == 1
    assert "a tak ďalej" in new_text
    assert "English paragraph about the weather" in new_text  # EN span untouched


def test_single_language_document_matches_old_single_respell(isolated_dict):
    """No language switch inside the text -> falls through to one `respell()`
    call, so the result must be byte-identical to the pre-existing path."""
    text = "Idem domov, atd. sa uvidíme zajtra. Bude to fajn."
    assert (app_module._respell_per_language(text, "sk", False)
            == app_module.respell(text, "sk", False))


def test_bypass_short_circuits_before_any_language_detection(isolated_dict, monkeypatch):
    def _boom(*a, **kw):
        raise AssertionError("detect_lang_runs must not run when bypassed")
    monkeypatch.setattr(app_module, "detect_lang_runs", _boom)

    text = f"{EN} {SK}"
    assert app_module._respell_per_language(text, "sk", True) == (text, False, 0)


# --- one entry point, end to end -------------------------------------------

def test_segments_respells_the_slovak_span_of_an_english_document(
    isolated_dict, tmp_path, monkeypatch,
):
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "clipboard.json")
    client = TestClient(app_module.app)
    r = client.post("/api/segments", json={"text": f"{EN} {SK}", "lang": "en"})
    assert r.status_code == 200, r.text
    joined = " ".join(r.json()["segments"])
    assert "a tak ďalej" in joined
