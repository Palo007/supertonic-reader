"""Gemini API speech: voices start off, requests are booked, a used-up day pauses."""
import base64
from datetime import datetime, timezone

import numpy as np
import pytest

from cloud_quota import DailyLimitReached, DailyRequests, QuotaUnreadable
from engines import gemini_tts as g


def _audio(seconds=0.5):
    pcm = (np.zeros(int(g.SAMPLE_RATE * seconds)) + 0.1) * 32767
    return base64.b64encode(pcm.astype("<i2").tobytes()).decode()


def _ok(**_):
    return {"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"inlineData": {"data": _audio()}}]}}]}


class _Clock:
    now = datetime(2026, 11, 8, 20, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


@pytest.fixture
def quota(tmp_path):
    return DailyRequests(tmp_path / "gemini_usage.json", limit=3, clock=_Clock())


def _eng(quota, settings=None, post=None, sleeps=None):
    s = {"google_api_key": "k"}
    s.update(settings or {})
    calls = []

    def _post(model, key, body):
        calls.append(model)
        return (post or (lambda **kw: _ok()))(model=model, key=key, body=body)

    eng = g.GeminiTTSEngine(quota, get_settings=lambda: s, post=_post,
                            sleep=(sleeps.append if sleeps is not None else lambda _s: None),
                            log=lambda _m: None)
    return eng, calls


def test_all_thirty_voices_are_listed_with_a_key(quota):
    # Hiding is the Voices tab's job (hidden_voices), not the engine's.
    eng, _ = _eng(quota)
    vs = eng.list_voices()
    assert len(vs) == 30 and {v.gender for v in vs} == {"female", "male"}
    assert all(v.label.endswith("· free") for v in vs)
    assert vs[0].speaks("sk") and vs[0].speaks("ja")


def test_no_key_no_voices(quota):
    eng, _ = _eng(quota, {"google_api_key": ""})
    assert eng.list_voices() == []


def test_one_key_shared_with_summary(quota):
    # An old own TTS key is ignored: there is one Gemini API key now.
    eng, _ = _eng(quota, {"google_api_key": "shared", "gemini_tts_api_key": "own"})
    assert eng.key() == "shared"


def test_live_reading_is_refused_and_books_nothing(quota):
    eng, calls = _eng(quota)
    with pytest.raises(g.GeminiTTSError, match="long recordings only"):
        eng.synthesize("Ahoj.", "Kore", "sk", role="preview")
    assert calls == [] and quota.left(g.DEFAULT_MODEL) == 3


def test_a_request_is_booked_and_decoded(quota):
    eng, calls = _eng(quota)
    out = eng.synthesize("Ahoj svet.", "Kore", "sk")
    assert calls == [g.DEFAULT_MODEL]
    assert abs(out.duration - 0.5) < 0.01 and out.sample_rate == 24000
    assert quota.left(g.DEFAULT_MODEL) == 2


def test_used_up_model_falls_back_then_pauses(quota):
    eng, calls = _eng(quota)
    for _ in range(3):
        quota.reserve(g.DEFAULT_MODEL)
    eng.synthesize("A.", "Kore", "sk")
    other = [m for m in g.MODELS if m != g.DEFAULT_MODEL][0]
    assert calls == [other]
    for _ in range(2):
        quota.reserve(other)
    with pytest.raises(DailyLimitReached) as exc:
        eng.synthesize("B.", "Kore", "sk")
    assert exc.value.pause_job and "Resume" in str(exc.value)


def test_no_fallback_when_turned_off(quota):
    eng, calls = _eng(quota, {"gemini_tts_fallback": False})
    for _ in range(3):
        quota.reserve(g.DEFAULT_MODEL)
    with pytest.raises(DailyLimitReached):
        eng.synthesize("A.", "Kore", "sk")
    assert calls == []


def test_google_day_limit_trusts_google(quota):
    def post(model, **_):
        if model == g.DEFAULT_MODEL:
            raise g._ApiError("day", "RequestsPerDay exceeded")
        return _ok()
    eng, calls = _eng(quota, post=post)
    eng.synthesize("A.", "Kore", "sk")
    assert quota.left(g.DEFAULT_MODEL) == 0 and len(calls) == 2


def test_cut_audio_is_retried_once_then_fails(quota):
    def post(**_):
        r = _ok()
        r["candidates"][0]["finishReason"] = "MAX_TOKENS"
        return r
    sleeps = []
    eng, calls = _eng(quota, post=post, sleeps=sleeps)
    with pytest.raises(g.GeminiTTSError, match="failed twice"):
        eng.synthesize("A.", "Kore", "sk")
    assert len(calls) == 2 and 30 in sleeps


def test_style_changes_the_cache_version(quota):
    a, _ = _eng(quota, {"gemini_tts_style": ""})
    b, _ = _eng(quota, {"gemini_tts_style": "calm"})
    assert a.version != b.version


def test_style_goes_into_the_prompt(quota):
    seen = []
    eng, _ = _eng(quota, {"gemini_tts_style": "calm"},
                  post=lambda body, **_: seen.append(body) or _ok())
    eng.synthesize("Text.", "Kore", "sk")
    assert seen[0]["contents"][0]["parts"][0]["text"].startswith("## Style:\ncalm")


def test_damaged_counter_refuses(tmp_path):
    p = tmp_path / "gemini_usage.json"
    p.write_text("{oops", encoding="utf-8")
    q = DailyRequests(p, limit=10)
    with pytest.raises(QuotaUnreadable):
        q.reserve("m")


def test_split_keeps_sentences_and_size():
    text = " ".join(f"Veta cislo {i} je tu." for i in range(2000))
    parts = g.split_for_gemini(text, 7000)
    assert all(len(p) <= 7000 for p in parts)
    assert " ".join(parts) == text
    assert all(p.endswith(".") for p in parts)


# ---- jobs.py: bigger parts, one lane, a day limit pauses ------------------

def test_job_pauses_with_reason_and_keeps_parts(isolated_jobs):
    import jobs as jobs_mod
    n = {"calls": 0}

    def synth(text, voice, lang, total_steps, speed):
        n["calls"] += 1
        if n["calls"] == 2:
            raise DailyLimitReached("Gemini: used up. Press Resume after 9:00")
        return np.zeros(2400, dtype="float32"), 0.1

    cpu = []
    mgr = jobs_mod.JobManager(synth, synth_cpu=lambda *a, **k: cpu.append(1),
                              one_lane_for=lambda v: True)
    text = " ".join(f"Toto je veta cislo {i}." for i in range(700))
    job = mgr.create(text, "t", "sk", "gemini:Kore", 1, 1.0, max_chars=7000)
    assert len(job.segments) == len(jobs_mod.split_segments(text, max_chars=7000))
    assert len(job.segments) < len(jobs_mod.split_segments(text))
    import time
    for _ in range(100):
        if job.status == "paused":
            break
        time.sleep(0.05)
    assert job.status == "paused" and "Resume" in job.error
    assert job.done == 1 and cpu == []


# -- several keys: one counter per key, rotate when Google says a day is over --

def _keyed_eng(quota, post, extra="k2, k3"):
    s = {"google_api_key": "k1", "gemini_tts_extra_keys": extra}
    calls = []

    def _post(model, key, body):
        calls.append((model, key))
        return post(model=model, key=key)

    eng = g.GeminiTTSEngine(quota, get_settings=lambda: s, post=_post,
                            sleep=lambda _s: None, log=lambda _m: None)
    return eng, calls


def test_keys_main_first_no_repeats(quota):
    eng, _ = _keyed_eng(quota, lambda **_: _ok(), extra=["k2", "k1", " ", "k2", "k3"])
    assert eng.keys() == ["k1", "k2", "k3"]


def test_main_key_keeps_the_plain_counter_and_extra_keys_are_hashed(quota):
    eng, _ = _keyed_eng(quota, lambda **_: _ok())
    assert eng.quota_bucket(g.DEFAULT_MODEL, "k1") == g.DEFAULT_MODEL
    b2 = eng.quota_bucket(g.DEFAULT_MODEL, "k2")
    assert b2.startswith(g.DEFAULT_MODEL + "#") and "k2" not in b2.split("#")[1]


def test_google_day_limit_moves_to_the_next_key_on_the_same_model(quota):
    def post(model, key):
        if key == "k1":
            raise g._ApiError("day", "RequestsPerDay exceeded")
        return _ok()
    eng, calls = _keyed_eng(quota, post)
    eng.synthesize("A.", "Kore", "sk")
    assert calls == [(g.DEFAULT_MODEL, "k1"), (g.DEFAULT_MODEL, "k2")]
    assert quota.left(g.DEFAULT_MODEL) == 0                       # k1 is done
    eng.synthesize("B.", "Kore", "sk")
    assert calls[-1] == (g.DEFAULT_MODEL, "k2")                   # k1 not retried


def test_all_keys_used_up_pauses_with_key_count(quota):
    eng, calls = _keyed_eng(quota, lambda **_: _ok(), extra="k2")
    for m in g.MODELS:
        for k in ("k1", "k2"):
            for _ in range(3):
                quota.reserve(eng.quota_bucket(m, k))
    with pytest.raises(DailyLimitReached) as exc:
        eng.synthesize("A.", "Kore", "sk")
    assert calls == [] and "all 2 keys" in str(exc.value)


def test_refused_key_is_skipped_but_a_bad_request_is_not(quota):
    def post(model, key):
        if key == "k1":
            raise g._ApiError("fatal", "HTTP 400: API key not valid")
        return _ok()
    eng, calls = _keyed_eng(quota, post)
    eng.synthesize("A.", "Kore", "sk")
    assert [k for _, k in calls] == ["k1", "k2"]

    def bad(model, key):
        raise g._ApiError("fatal", "HTTP 400: invalid argument")
    eng, calls = _keyed_eng(quota, bad)
    with pytest.raises(g.GeminiTTSError):
        eng.synthesize("A.", "Kore", "sk")
    assert len(calls) == 1                     # one wasted request, not three


def test_usage_sums_every_key(quota):
    eng, _ = _keyed_eng(quota, lambda **_: _ok())
    quota.reserve(g.DEFAULT_MODEL)
    quota.reserve(eng.quota_bucket(g.DEFAULT_MODEL, "k3"))
    u = eng.usage()
    assert u["keys"] == 3 and u["limit"] == 9 and u["per_key_limit"] == 3
    assert u["used"][g.DEFAULT_MODEL] == 2
