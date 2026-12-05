# -*- coding: utf-8 -*-
"""Google Cloud TTS: the engine, and the counter that keeps it free.

The counter is the part that matters. Every test here that could spend money
proves the opposite: past the limit nothing reaches `post`, a damaged file
blocks rather than restarts at zero, and a request is booked into both
Pacific-Time months around midnight. No network anywhere - `post` is a fake,
and every file lives in tmp_path, never next to the app.
"""

from __future__ import annotations

import base64
import io
import json
import wave
from datetime import datetime, timezone

import numpy as np
import pytest

from cloud_quota import MonthlyQuota, QuotaExceeded, QuotaUnreadable, billing_months
from engines.google_tts import GoogleTTSEngine, GoogleTTSError, split_for_google, tier_of

SK = "sk-SK-Chirp3-HD-Kore"


def _wav_b64(n: int = 2400) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((np.ones(n, dtype="<i2") * 1000).tobytes())
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def made(tmp_path):
    calls = []

    def post(path, key, body=None):
        calls.append((path, key, body))
        return {"audioContent": _wav_b64()}

    voices = tmp_path / "google_voices.json"
    voices.write_text(json.dumps([
        {"name": SK, "languages": ["sk-SK"], "gender": "female"},
        {"name": "en-US-Studio-O", "languages": ["en-US"], "gender": "female"},
        {"name": "en-US-Wavenet-D", "languages": ["en-US"], "gender": "male"},
    ]), encoding="utf-8")
    quota = MonthlyQuota(tmp_path / "cloud_usage.json",
                         free={"chirp3-hd": 100, "wavenet": 100, "neural2": 100, "standard": 100},
                         share=1.0)
    eng = GoogleTTSEngine(voices, quota, get_key=lambda: "KEY",
                          get_langs=lambda: ["sk"], post=post)
    return eng, quota, calls


# -- the counter ------------------------------------------------------------

def test_refuses_past_limit_and_books_nothing(tmp_path):
    q = MonthlyQuota(tmp_path / "u.json", free={"chirp3-hd": 10}, share=1.0)
    q.reserve("chirp3-hd", 8)
    with pytest.raises(QuotaExceeded):
        q.reserve("chirp3-hd", 3)
    assert q.usage()["tiers"]["chirp3-hd"]["used"] == 8


def test_damaged_file_blocks_instead_of_restarting(tmp_path):
    p = tmp_path / "u.json"
    p.write_text("{not json", encoding="utf-8")
    q = MonthlyQuota(p, free={"chirp3-hd": 10}, share=1.0)
    with pytest.raises(QuotaUnreadable):
        q.reserve("chirp3-hd", 1)
    assert p.read_text(encoding="utf-8") == "{not json"


def test_unknown_tier_is_blocked(tmp_path):
    q = MonthlyQuota(tmp_path / "u.json")
    with pytest.raises(QuotaExceeded):
        q.reserve("studio", 1)


def test_default_limit_is_ninety_percent():
    q = MonthlyQuota("unused.json")
    assert q.limit("chirp3-hd") == 900_000
    assert q.limit("standard") == 3_600_000


def test_midnight_pacific_books_both_months(tmp_path):
    # 07:30 UTC on 1 Nov: already November in PDT, still October in PST.
    t = datetime(2026, 11, 1, 7, 30, tzinfo=timezone.utc)
    assert billing_months(t) == ("2026-10", "2026-11")
    q = MonthlyQuota(tmp_path / "u.json", free={"chirp3-hd": 10}, share=1.0, clock=lambda: t)
    q.reserve("chirp3-hd", 4)
    data = json.loads((tmp_path / "u.json").read_text(encoding="utf-8"))
    assert data["2026-10"]["chirp3-hd"] == 4 and data["2026-11"]["chirp3-hd"] == 4


def test_mid_month_is_one_month():
    assert billing_months(datetime(2026, 10, 15, 12, tzinfo=timezone.utc)) == ("2026-10",)


# -- the engine -------------------------------------------------------------

def test_only_free_tiers_and_wanted_languages_are_listed(made):
    eng, _, _ = made
    assert [v.id for v in eng.list_voices()] == [SK]
    assert tier_of("en-US-Studio-O") is None
    assert tier_of("en-US-Chirp-HD-F") is None          # Chirp HD, not Chirp 3 HD


def test_no_key_means_no_voices(made, tmp_path):
    eng, quota, _ = made
    bare = GoogleTTSEngine(eng.voices_path, quota, get_key=lambda: "")
    assert bare.list_voices() == []


def test_settings_error_means_no_voices(made):
    eng, quota, _ = made

    def boom():
        raise NameError("read_settings")
    assert GoogleTTSEngine(eng.voices_path, quota, get_key=boom).list_voices() == []


def test_synthesize_books_then_sends(made):
    eng, quota, calls = made
    out = eng.synthesize("Dobrý deň.", SK, "sk")
    assert len(calls) == 1
    path, key, body = calls[0]
    assert path == "text:synthesize" and key == "KEY"
    assert body["voice"] == {"languageCode": "sk-SK", "name": SK}
    assert out.sample_rate == 24000 and out.wav.dtype == np.float32 and len(out.wav) == 2400
    assert quota.usage()["tiers"]["chirp3-hd"]["used"] == len("Dobrý deň.")


def test_over_limit_sends_nothing(made):
    eng, _, calls = made
    with pytest.raises(QuotaExceeded):
        eng.synthesize("x" * 101, SK, "sk")
    assert calls == []


def test_non_free_voice_is_refused_unsent(made):
    eng, _, calls = made
    with pytest.raises(GoogleTTSError):
        eng.synthesize("hello", "en-US-Studio-O", "en")
    assert calls == []


def test_offline_mode_sends_nothing(made, monkeypatch):
    eng, _, calls = made
    monkeypatch.setattr("engines.google_tts.offline", lambda: True)
    with pytest.raises(GoogleTTSError):
        eng.synthesize("hello", SK, "sk")
    assert calls == []


def test_split_keeps_every_piece_under_the_byte_limit():
    text = ("Toto je veta s mäkčeňmi. " * 400).strip()
    pieces = split_for_google(text, limit=500)
    assert all(len(p.encode("utf-8")) <= 500 for p in pieces)
    assert " ".join(pieces).split() == text.split()


def test_never_a_stand_in(monkeypatch, made):
    import app as app_module
    import engines
    eng, _, _ = made
    monkeypatch.setattr(engines, "all_voices",
                        lambda: [(eng, v) for v in eng.list_voices()])
    assert app_module._any_voice_for("sk") is None
