"""One remembered voice per language.

A single saved voice cannot serve both languages: Supertonic speaks 31, but
one Piper voice speaks exactly one, so a Slovak voice would read English out
loud.  The last voice is therefore remembered per *resolved* language.

Every test here points `app.SETTINGS_PATH` at a tmp file, so the real
clipboard.json is never touched (see CLAUDE.md).
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _write(path, **over) -> None:
    data = dict(app_module.SETTINGS_DEFAULTS)
    data.update(over)
    path.write_text(json.dumps(data), encoding="utf-8")


# ---------------------------------------------------------------- helper ---

def test_voice_for_lang_prefers_the_remembered_one(isolated_settings):
    _write(isolated_settings, voice="F1", voices={"en": "supertonic:M4"})
    assert app_module.voice_for_lang("en") == "supertonic:M4"


def test_voice_for_lang_falls_back_to_the_single_voice(isolated_settings):
    _write(isolated_settings, voice="F1", voices={"en": "supertonic:M4"})
    # nothing remembered for Slovak yet: the plain `voice` still answers
    assert app_module.voice_for_lang("sk") == "F1"


def test_voice_for_lang_survives_a_missing_map(isolated_settings):
    _write(isolated_settings, voice="F1")
    del_ = json.loads(isolated_settings.read_text(encoding="utf-8"))
    del_.pop("voices", None)
    isolated_settings.write_text(json.dumps(del_), encoding="utf-8")
    assert app_module.voice_for_lang("sk") == "F1"


def test_voice_for_lang_off_switch_ignores_the_remembered_voice():
    # auto_voice_switch: False means the Voice box is the whole answer, even
    # though "sk" has a perfectly good remembered voice sitting right there.
    settings = {
        "auto_voice_switch": False,
        "voice": "kokoro:am_eric",
        "voices": {"sk": "supertonic:F1"},
    }
    assert app_module.voice_for_lang("sk", settings) == "kokoro:am_eric"


# -------------------------------------------------------------- settings ---

def test_settings_round_trip_the_voices_map(isolated_settings, client):
    _write(isolated_settings)
    body = {"lang": "auto", "voice": "F1", "voices": {"sk": "F1", "en": "M4"}}
    r = client.post("/api/settings", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["voices"] == {"sk": "F1", "en": "M4"}
    assert client.get("/api/settings").json()["voices"] == {"sk": "F1", "en": "M4"}


def test_settings_reject_an_unknown_language_key(isolated_settings, client):
    _write(isolated_settings)
    r = client.post("/api/settings", json={"voices": {"zz": "F1"}})
    assert r.status_code == 400
    assert "zz" in r.text


def test_settings_reject_auto_as_a_voices_key(isolated_settings, client):
    """"auto" is a request for detection, never a language a voice can serve."""
    _write(isolated_settings)
    r = client.post("/api/settings", json={"voices": {"auto": "F1"}})
    assert r.status_code == 400


def test_settings_reject_a_voice_no_engine_claims(isolated_settings, client):
    _write(isolated_settings)
    r = client.post("/api/settings", json={"voices": {"en": "nope:nobody"}})
    assert r.status_code == 400


def test_settings_default_to_an_empty_map(isolated_settings, client):
    _write(isolated_settings)
    assert client.get("/api/settings").json()["voices"] == {}


# ----------------------------------------------------------- speak "auto" ---

def test_speak_auto_voice_uses_the_remembered_one(isolated_settings, client, monkeypatch):
    """voice="auto" resolves against the language the detector settled on."""
    _write(isolated_settings, voices={"en": "supertonic:M4", "sk": "supertonic:F1"})
    seen: dict = {}

    def fake_synth(text, voice, lang, steps, speed, role=None, **_kw):
        seen["voice"] = voice
        seen["lang"] = lang
        import numpy as np
        return np.zeros(1000, dtype=np.float32), 0.1, 0.1, "cpu"

    monkeypatch.setattr(app_module, "synthesize", fake_synth)
    r = client.post("/api/speak", json={
        "text": "Hello, how are you today? This is an English sentence.",
        "lang": "auto", "voice": "auto",
    })
    assert r.status_code == 200, r.text
    assert seen["lang"] == "en"
    assert seen["voice"] == "supertonic:M4"


def test_speak_auto_voice_follows_slovak_text(isolated_settings, client, monkeypatch):
    _write(isolated_settings, voices={"en": "supertonic:M4", "sk": "supertonic:F1"})
    seen: dict = {}

    def fake_synth(text, voice, lang, steps, speed, role=None, **_kw):
        seen["voice"] = voice
        seen["lang"] = lang
        import numpy as np
        return np.zeros(1000, dtype=np.float32), 0.1, 0.1, "cpu"

    monkeypatch.setattr(app_module, "synthesize", fake_synth)
    r = client.post("/api/speak", json={
        "text": "Dobrý deň, toto je slovenská veta a veľmi pekne ďakujem.",
        "lang": "auto", "voice": "auto",
    })
    assert r.status_code == 200, r.text
    assert seen["lang"] == "sk"
    assert seen["voice"] == "supertonic:F1"


def test_speak_keeps_an_explicit_voice(isolated_settings, client, monkeypatch):
    """Only the literal string "auto" opts in; a named voice is still obeyed."""
    _write(isolated_settings, voices={"en": "supertonic:M4"})
    seen: dict = {}

    def fake_synth(text, voice, lang, steps, speed, role=None, **_kw):
        seen["voice"] = voice
        import numpy as np
        return np.zeros(1000, dtype=np.float32), 0.1, 0.1, "cpu"

    monkeypatch.setattr(app_module, "synthesize", fake_synth)
    r = client.post("/api/speak", json={
        "text": "Hello, how are you today?", "lang": "auto", "voice": "F1",
    })
    assert r.status_code == 200, r.text
    assert seen["voice"] == "F1"


# ------------------------------------------------------- the hotkey lane ---
# Ctrl+Alt+S never goes through the browser, so it does the same lookup
# against the settings file itself.  See speak_clipboard.Reader.

import speak_clipboard as sc


def _reader(**live) -> sc.Reader:
    cfg = dict(sc.DEFAULTS)
    r = sc.Reader(cfg)
    r.live.update(live)
    return r


def test_hotkey_pins_the_detected_language_and_its_voice():
    r = _reader(lang="auto", voice="F1",
                voices={"en": "supertonic:M4", "sk": "supertonic:F1"})
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    assert r.live["lang"] == "en"
    assert r.live["voice"] == "supertonic:M4"


def test_hotkey_pin_survives_a_refresh_between_sentences():
    """`refresh()` runs per sentence; it must not undo this run's decision."""
    r = _reader(lang="auto", voice="F1", voices={"en": "supertonic:M4"})
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    r.refresh()                      # no server in the tests: the call is a no-op
    assert r.live["lang"] == "en"
    assert r.live["voice"] == "supertonic:M4"


def test_hotkey_honours_an_explicit_language():
    r = _reader(lang="sk", voice="F1", voices={"en": "supertonic:M4", "sk": "supertonic:M2"})
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    assert r.live["lang"] == "sk"
    assert r.live["voice"] == "supertonic:M2"


def test_hotkey_defers_to_the_server_when_nothing_is_remembered():
    """Only the engines know which languages a voice speaks, so the lane asks."""
    r = _reader(lang="auto", voice="F1", voices={})
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    assert r.live["voice"] == "auto"


# ------------------------------------------ a voice must speak the language ---
# The bug this feature exists to stop: an English-only voice handed Slovak
# text.  `kokoro:am_eric` speaks "en" and nothing else; `supertonic:F1` speaks
# 31 languages including "sk".

def test_a_remembered_voice_that_cannot_speak_the_language_is_skipped(isolated_settings):
    _write(isolated_settings, voice="F1", voices={"sk": "kokoro:am_eric"})
    picked = app_module.voice_for_lang("sk")
    assert picked != "kokoro:am_eric"
    assert app_module._speaks(picked, "sk")


def test_the_current_voice_is_skipped_when_it_cannot_speak_the_language(isolated_settings):
    """The reported bug: an English-only voice stayed put on Slovak text."""
    _write(isolated_settings, voice="kokoro:am_eric", voices={})
    picked = app_module.voice_for_lang("sk")
    assert picked != "kokoro:am_eric"
    assert app_module._speaks(picked, "sk")


def test_the_current_voice_is_kept_when_it_does_speak_the_language(isolated_settings):
    """No pointless swap: a voice that can do the job stays."""
    _write(isolated_settings, voice="kokoro:am_eric", voices={})
    assert app_module.voice_for_lang("en") == "kokoro:am_eric"


def test_the_stand_in_is_not_written_back(isolated_settings):
    """A stand-in must not harden into a choice the user never made."""
    _write(isolated_settings, voice="kokoro:am_eric", voices={})
    app_module.voice_for_lang("sk")
    assert json.loads(isolated_settings.read_text(encoding="utf-8"))["voices"] == {}


def test_speak_auto_never_hands_slovak_to_an_english_only_voice(
        isolated_settings, client, monkeypatch):
    _write(isolated_settings, voice="kokoro:am_eric", voices={})
    seen: dict = {}

    def fake_synth(text, voice, lang, steps, speed, role=None, **_kw):
        seen["voice"], seen["lang"] = voice, lang
        import numpy as np
        return np.zeros(1000, dtype=np.float32), 0.1, 0.1, "cpu"

    monkeypatch.setattr(app_module, "synthesize", fake_synth)
    r = client.post("/api/speak", json={
        "text": "Dobrý deň, toto je slovenská veta a veľmi pekne ďakujem.",
        "lang": "auto", "voice": "auto",
    })
    assert r.status_code == 200, r.text
    assert seen["lang"] == "sk"
    assert seen["voice"] != "kokoro:am_eric"
    assert app_module._speaks(seen["voice"], "sk")


def test_stand_in_prefers_the_default_engine(isolated_settings):
    _write(isolated_settings, voice="kokoro:am_eric", voices={})
    import engines
    eng, _v = engines.resolve(app_module.voice_for_lang("sk"))
    assert eng.id == engines.default_id()


# ---------------------------------- mixed-language text: switch per sentence ---
# `/api/segments` resolves one language per sentence, in a `langs` array
# parallel to `segments`.  The hotkey lane cannot resolve a voice itself - it
# only knows which voices exist by asking the server - so it moves the
# *language* half of its pin between sentences and leaves the voice "auto",
# letting the server's own `voice_for_lang()` answer for each sentence.

def test_api_segments_returns_langs(monkeypatch):
    payload = {"segments": ["Hello.", "Ahoj."], "pauses": [1.0, 2.0],
               "langs": ["en", "sk"], "detected_lang": "en"}

    def fake_call(server, path, data=None, timeout=180):
        return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(sc, "_call", fake_call)
    segments, pauses, langs, _ = sc.api_segments("http://x", "Hello. Ahoj.", "auto")
    assert segments == ["Hello.", "Ahoj."]
    assert langs == ["en", "sk"]


def test_api_segments_falls_back_to_one_language_when_langs_is_absent():
    """An older server sends no `langs` at all - treat every sentence as the
    whole request's resolved language, the same single-language behaviour
    the reader had before this feature existed."""
    payload = {"segments": ["One.", "Two."], "pauses": [1.0, 1.0]}

    def fake_call(server, path, data=None, timeout=180):
        return json.dumps(payload).encode("utf-8")

    import unittest.mock as mock
    with mock.patch.object(sc, "_call", fake_call):
        segments, pauses, langs, _ = sc.api_segments("http://x", "One. Two.", "sk")
    assert langs == ["sk", "sk"]


def _run_synth_loop(r: sc.Reader, segments: list[str], langs: list[str]) -> list[str]:
    """Drive `_synth_loop` with a fake `api_speak` and return the language
    sent for each sentence, in order."""
    seen: list[str] = []

    def fake_api_speak(server, segment, live, ramp_elapsed=None):
        seen.append(live["lang"])
        return b"RIFF...."

    import speak_clipboard as sc_module
    orig = sc_module.api_speak
    sc_module.api_speak = fake_api_speak
    try:
        r._synth_loop(r.gen, segments, langs)
    finally:
        sc_module.api_speak = orig
    return seen


def test_pin_moves_per_sentence_in_full_auto_mode():
    r = _reader(lang="auto", voice="auto", voices={})
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    assert r.may_switch_lang is True

    seen = _run_synth_loop(r, ["Hello.", "Ahoj."], ["en", "sk"])
    assert seen == ["en", "sk"]
    assert r.pinned["lang"] == "sk"


def test_pin_does_not_move_when_the_user_pinned_a_voice():
    """A remembered per-language voice is a deliberate past pick; keep it for
    the whole run rather than swap languages under it."""
    r = _reader(lang="auto", voice="F1", voices={"en": "supertonic:M4"})
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    assert r.may_switch_lang is False

    seen = _run_synth_loop(r, ["Hello.", "Ahoj."], ["en", "sk"])
    assert seen == ["en", "en"]
    assert r.pinned["lang"] == "en"


def test_pin_does_not_move_when_auto_voice_switch_is_off():
    r = _reader(lang="auto", voice="auto", voices={}, auto_voice_switch=False)
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    assert r.may_switch_lang is False

    seen = _run_synth_loop(r, ["Hello.", "Ahoj."], ["en", "sk"])
    assert seen == ["en", "en"]
    assert r.pinned["lang"] == "en"


def test_pin_does_not_move_when_the_language_is_explicit():
    r = _reader(lang="sk", voice="auto", voices={})
    r._pin_lang_and_voice("Hello, how are you today? This is English.")
    assert r.may_switch_lang is False

    seen = _run_synth_loop(r, ["Hello.", "Ahoj."], ["en", "sk"])
    assert seen == ["sk", "sk"]


# ------------------------------------ item 18: the pack is gone, not the pick ---
# Removing a pack never rewrites `clipboard.json`, so a saved voice outlives
# its files.  Steps 1 and 2 therefore ask "is it still installed" as well as
# "does it speak this language", and step 3's stand-in — which is never
# written back — covers the gap until the pack comes home.

def test_a_remembered_voice_whose_pack_is_gone_is_skipped(isolated_settings):
    _write(isolated_settings, voice="F1",
           voices={"sk": "piper:sk_SK-removed-medium"})
    picked = app_module.voice_for_lang("sk")
    assert picked != "piper:sk_SK-removed-medium"
    assert app_module._installed(picked)


def test_the_current_voice_is_skipped_when_its_pack_is_gone(isolated_settings):
    _write(isolated_settings, voice="kokoro:gone_forever", voices={})
    picked = app_module.voice_for_lang("en")
    assert picked != "kokoro:gone_forever"
    assert app_module._installed(picked)
    assert app_module._speaks(picked, "en")


def test_the_stand_in_for_a_gone_pack_is_not_written_back(isolated_settings):
    """The user's English pick must still be there when the pack returns."""
    _write(isolated_settings, voice="F1", voices={"en": "kokoro:gone_forever"})
    app_module.voice_for_lang("en")
    saved = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert saved["voices"] == {"en": "kokoro:gone_forever"}
    assert saved["voice"] == "F1"


def test_the_off_switch_still_means_off_when_the_pack_is_gone(isolated_settings):
    """Off is off: no silent swap. `/api/speak` answers 409 and offers the download."""
    settings = {"auto_voice_switch": False, "voice": "kokoro:gone_forever",
                "voices": {"en": "supertonic:F1"}}
    assert app_module.voice_for_lang("en", settings) == "kokoro:gone_forever"


def test_installed_is_false_for_a_name_no_engine_claims(isolated_settings):
    assert app_module._installed("piper:never-existed") is False
    assert app_module._installed("") is False
    assert app_module._installed("supertonic:F1") is True


def test_speak_auto_still_answers_when_the_remembered_pack_is_gone(
        isolated_settings, client, monkeypatch):
    _write(isolated_settings, voice="F1", voices={"en": "kokoro:gone_forever"})
    seen: dict = {}

    def fake_synth(text, voice, lang, steps, speed, role=None, **_kw):
        seen["voice"] = voice
        import numpy as np
        return np.zeros(1000, dtype=np.float32), 0.1, 0.1, "cpu"

    monkeypatch.setattr(app_module, "synthesize", fake_synth)
    r = client.post("/api/speak", json={
        "text": "Hello, this is a plain English sentence for the detector.",
        "lang": "en", "voice": "auto",
    })
    assert r.status_code == 200, r.text
    assert seen["voice"] != "kokoro:gone_forever"


# ------------------------------------------- a gone pack answers 409, not 400 ---
# A voice nothing claims is a typo, and a typo is not a download.  A voice a
# *pack* claims is a missing file, and the page can offer to fetch it — so the
# body carries the pack, its label and its size.

def _missing_pack(monkeypatch, voice, pack_id="kokoro", label="Kokoro",
                  size=337_000_000):
    import packs as packs_module

    gone = packs_module.Pack(id=pack_id, engine=pack_id, kind="engine",
                             label=label, voice_ids=(voice.partition(":")[2],),
                             bytes_total=size, state=packs_module.MISSING)
    monkeypatch.setattr(app_module, "_pack_list", lambda: [gone])


def test_speak_with_a_gone_pack_answers_409_with_the_pack(
        isolated_settings, client, monkeypatch):
    _write(isolated_settings)
    _missing_pack(monkeypatch, "kokoro:zz_removed")
    r = client.post("/api/speak", json={"text": "Hello there.", "lang": "en",
                                        "voice": "kokoro:zz_removed"})
    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert detail["pack"] == "kokoro"
    assert detail["pack_label"] == "Kokoro"
    assert detail["bytes"] == 337_000_000


def test_a_voice_no_pack_claims_is_still_a_400(isolated_settings, client,
                                               monkeypatch):
    _write(isolated_settings)
    monkeypatch.setattr(app_module, "_pack_list", lambda: [])
    r = client.post("/api/speak", json={"text": "Hello there.", "lang": "en",
                                        "voice": "supertonic:not-a-voice"})
    assert r.status_code == 400, r.text


def test_a_job_with_a_gone_pack_answers_409(isolated_settings, client,
                                            monkeypatch, isolated_jobs):
    _write(isolated_settings)
    _missing_pack(monkeypatch, "kokoro:zz_removed")
    r = client.post("/api/jobs", data={"text": "Hello there.", "lang": "en",
                                       "voice": "kokoro:zz_removed"})
    assert r.status_code == 409, r.text
    assert r.json()["detail"]["pack"] == "kokoro"


def test_the_hotkey_lane_turns_a_409_into_an_install_this_message():
    """The Ctrl+Alt+S reader says which pack, not "HTTP 409"."""
    import speak_clipboard

    body = json.dumps({"detail": {"error": "kokoro:zz_removed is not installed",
                                  "voice": "kokoro:zz_removed", "pack": "kokoro",
                                  "pack_label": "Kokoro",
                                  "bytes": 337_000_000}})
    exc = speak_clipboard._pack_missing(body)
    assert isinstance(exc, speak_clipboard.PackMissing)
    assert isinstance(exc, speak_clipboard.ServerError)
    assert exc.pack == "kokoro"
    assert "Kokoro" in str(exc) and "337 MB" in str(exc)


def test_the_hotkey_lane_leaves_an_ordinary_409_alone():
    import speak_clipboard

    assert speak_clipboard._pack_missing('{"detail": "a download is running"}') is None
    assert speak_clipboard._pack_missing("not json at all") is None
