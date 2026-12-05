# -*- coding: utf-8 -*-
"""Every audio path must answer at the speaking voice's own rate.

This file exists because of a bug the whole suite missed. `/api/speak` wrote
its WAV at the module-level `SAMPLE_RATE`, so a 24000 Hz Kokoro clip came back
inside a 44100 Hz container and played at nearly twice the speed. Six hundred
tests were green: every one of them either used Supertonic, where the two
numbers happen to agree, or stubbed out synthesis entirely.

So these tests deliberately go the other way. They assert on the **bytes** -
the rate soundfile reads back out of the returned file, and the rate packed
into a streamed RIFF header - rather than on anything the app says about
itself. A header that claims 24000 while the samples are 44100 is exactly the
failure being guarded against, and only the container can be believed.

Three rates are in play: Supertonic 44100, Piper 22050, Kokoro 24000. Tests
for an engine whose model is not installed skip rather than fail.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import app as app_module

CACHE = Path.home() / ".cache" / "supertonic3"

#: (voice, language, the rate the bytes must carry)
CASES = [
    ("supertonic:F1", "sk", 44100),
    ("piper:sk_SK-lili-medium", "sk", 22050),
    ("kokoro:af_heart", "en", 24000),
]

_INSTALLED = {
    "supertonic:F1": True,
    "piper:sk_SK-lili-medium": (CACHE / "piper" / "sk_SK-lili-medium.onnx").exists(),
    "kokoro:af_heart": (CACHE / "kokoro" / "kokoro-v1.0.onnx").exists(),
}


def _params():
    return [
        pytest.param(voice, lang, rate, id=voice,
                     marks=[] if _INSTALLED[voice]
                     else [pytest.mark.skip(reason=f"{voice} not installed")])
        for voice, lang, rate in CASES
    ]


@pytest.fixture
def client(tmp_path, monkeypatch, isolated_dict):
    """A real client with the audio cache off.

    The cache must be off: a hit returns stored samples and would prove
    nothing about what the route writes, which is the thing under test.
    """
    settings = tmp_path / "clipboard.json"
    settings.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)
    monkeypatch.setattr(app_module.audio_cache, "enabled", lambda: False)
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    return TestClient(app_module.app)


def _text(lang: str) -> str:
    return "Dobry den, toto je test." if lang == "sk" else "Good evening there."


# --------------------------------------------------------------------------
# the whole-file paths
# --------------------------------------------------------------------------

@pytest.mark.parametrize("voice,lang,rate", _params())
def test_api_speak_writes_the_wav_at_the_voices_rate(client, voice, lang, rate):
    r = client.post("/api/speak", json={"text": _text(lang), "voice": voice,
                                        "lang": lang, "total_steps": 8, "speed": 1.0})
    assert r.status_code == 200, r.text
    info = sf.info(io.BytesIO(r.content))
    assert info.samplerate == rate
    assert info.channels == 1
    assert info.duration > 0


@pytest.mark.parametrize("voice,lang,rate", _params())
def test_the_reported_audio_seconds_match_the_file(client, voice, lang, rate):
    """`X-Audio-Seconds` was computed against the global rate too.

    A header that disagrees with the file is worse than no header: the job
    manager and the player both size their progress from it.
    """
    r = client.post("/api/speak", json={"text": _text(lang), "voice": voice,
                                        "lang": lang, "total_steps": 8, "speed": 1.0})
    info = sf.info(io.BytesIO(r.content))
    assert float(r.headers["X-Audio-Seconds"]) == pytest.approx(info.duration, abs=0.02)


@pytest.mark.parametrize("voice,lang,rate", _params())
def test_v1_audio_speech_agrees_with_its_own_header(client, voice, lang, rate):
    r = client.post("/v1/audio/speech",
                    json={"input": _text(lang), "voice": voice,
                          "language": lang, "response_format": "wav"})
    assert r.status_code == 200, r.text
    assert sf.info(io.BytesIO(r.content)).samplerate == rate
    assert r.headers["X-Sample-Rate"] == str(rate)


# --------------------------------------------------------------------------
# the streamed path - the header is written before any audio exists
# --------------------------------------------------------------------------

@pytest.mark.parametrize("voice,lang,rate", _params())
def test_the_streamed_riff_header_carries_the_voices_rate(client, voice, lang, rate):
    """Bytes 24-27 of a RIFF header are the sample rate, little-endian.

    This one is read out of the raw header rather than through soundfile,
    because the streamed body deliberately declares an unknown length and a
    parser may refuse it. The rate field is still exact.
    """
    r = client.post("/api/speak", json={"text": _text(lang), "voice": voice,
                                        "lang": lang, "stream": True, "format": "wav"})
    assert r.status_code == 200, r.text
    assert r.content[:4] == b"RIFF"
    assert struct.unpack("<I", r.content[24:28])[0] == rate


# --------------------------------------------------------------------------
# the pieces underneath
# --------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [22050, 24000, 44100])
def test_the_stream_header_helper_packs_the_rate_it_is_given(rate):
    header = app_module._wav_stream_header(rate)
    assert len(header) == 44
    assert struct.unpack("<I", header[24:28])[0] == rate
    # byte rate is rate * channels * bytes-per-sample; wrong here means a
    # player that trusts it rather than the sample rate still goes wrong.
    assert struct.unpack("<I", header[28:32])[0] == rate * 2


@pytest.mark.parametrize("rate", [22050, 24000, 44100])
def test_trim_silence_keeps_its_margin_in_seconds_not_samples(rate):
    """`TRIM_KEEP` is 0.05 seconds, so the sample count must scale with rate.

    At a fixed 44100 the margin kept on a 22050 Hz clip would be twice as
    long as intended - audible as a gap the sentence-gap slider cannot close.
    """
    quiet = np.zeros(rate, dtype="float32")
    quiet[rate // 2] = 1.0
    kept = app_module.trim_silence(quiet, rate)
    assert len(kept) == pytest.approx(2 * app_module.TRIM_KEEP * rate, rel=0.05)


@pytest.mark.parametrize("rate", [22050, 24000, 44100])
def test_trim_silence_preserves_soft_leading_speech_before_a_loud_word(rate):
    """A first syllable quieter than `TRIM_THRESHOLD` must not be cut.

    Supertonic's soft onsets sit around 0.0005 - under the 0.002 threshold the
    trim used to hunt with - so a soft attack followed by a loud word used to
    find its start from the loud word and shave the soft syllable away. The
    low floor (with the continuity gate) keeps a full margin before the soft
    onset instead.
    """
    keep = int(app_module.TRIM_KEEP * rate)
    soft_start = int(0.20 * rate)
    loud_start = soft_start + int(0.05 * rate)
    n = loud_start + int(0.20 * rate)
    clip = np.zeros(n, dtype="float32")
    clip[soft_start:soft_start + int(0.03 * rate)] = 0.001   # soft, < TRIM_THRESHOLD
    clip[loud_start:loud_start + int(0.05 * rate)] = 0.5     # loud word

    out = app_module.trim_silence(clip, rate)

    above = np.flatnonzero(np.abs(out) > app_module.TRIM_FLOOR)
    assert above.size > 0
    # the clip starts a full margin before the soft onset, so the soft
    # speech (which the old threshold-only trim threw away) is still in there
    assert int(above[0]) == keep
    assert np.any(np.abs(out[keep:keep + int(0.04 * rate)]) > app_module.TRIM_FLOOR)


@pytest.mark.parametrize("rate", [22050, 24000, 44100])
def test_trim_silence_ignores_a_lone_subthreshold_blip_when_finding_the_onset(rate):
    """A single sub-threshold noise sample must not become the trim point.

    The continuity gate exists so one click of near-silence noise is not read
    as speech and given the leading margin; the real (soft) onset further in
    is what fixes the trim start.
    """
    keep = int(app_module.TRIM_KEEP * rate)
    blip = int(0.05 * rate)            # one sample just above the floor
    speech = int(0.30 * rate)           # sustained soft speech with a gap after
    n = speech + int(0.20 * rate)
    clip = np.zeros(n, dtype="float32")
    clip[blip] = 0.0006                 # lone sample, sub-threshold, above floor
    clip[speech:speech + int(0.08 * rate)] = 0.001

    out = app_module.trim_silence(clip, rate)

    above = np.flatnonzero(np.abs(out) > app_module.TRIM_FLOOR)
    assert above.size > 0
    # margin sits before the sustained speech (at `keep`), not before the blip
    assert int(above[0]) == keep


@pytest.mark.parametrize("rate", [22050, 24000, 44100])
def test_trim_silence_preserves_soft_trailing_speech_after_a_loud_word(rate):
    """A final syllable quieter than `TRIM_THRESHOLD` must not be cut.

    The trailing edge uses the last sample above TRIM_FLOOR (no gate),
    so a soft final sound (like the end of "polish") that sits below
    0.002 but above the floor is preserved after the speed-up pass.
    """
    keep = int(app_module.TRIM_KEEP * rate)
    loud_end = int(0.50 * rate)
    soft_start = loud_end
    soft_end = soft_start + int(0.10 * rate)
    n = soft_end + int(0.20 * rate)
    clip = np.zeros(n, dtype="float32")
    clip[int(0.20 * rate):loud_end] = 0.5       # loud word
    clip[soft_start:soft_end] = 0.001             # soft tail, < TRIM_THRESHOLD

    out = app_module.trim_silence(clip, rate)

    above = np.flatnonzero(np.abs(out) > app_module.TRIM_FLOOR)
    assert above.size > 0
    # The soft tail (above floor, below threshold) is preserved
    assert np.any(np.abs(out[-keep - int(0.12 * rate):-keep]) > app_module.TRIM_FLOOR)


@pytest.mark.parametrize("rate", [22050, 24000, 44100])
def test_trim_silence_preserves_soft_tail_with_brief_dips(rate):
    """A soft tail with brief dips below the floor is still preserved.

    Real speech tails have brief dips below the floor. The trailing edge
    uses the last above-floor sample, so these dips don't cause cutoff.
    """
    keep = int(app_module.TRIM_KEEP * rate)
    loud_end = int(0.50 * rate)
    n = loud_end + int(0.15 * rate)
    clip = np.zeros(n, dtype="float32")
    clip[int(0.20 * rate):loud_end] = 0.5       # loud word
    # Soft tail with brief dips below the floor
    soft = np.ones(int(0.15 * rate), dtype="float32") * 0.001
    soft[int(0.05 * rate):int(0.05 * rate) + 3] = 0.0001  # brief dip below floor
    soft[int(0.10 * rate):int(0.10 * rate) + 5] = 0.0001  # another dip
    clip[loud_end:n] = soft

    out = app_module.trim_silence(clip, rate)

    above = np.flatnonzero(np.abs(out) > app_module.TRIM_FLOOR)
    assert above.size > 0
    # The last above-floor sample in the output should be near the end of the tail
    # (within the keep margin of the actual end)
    assert int(above[-1]) >= len(out) - keep - 2


@pytest.mark.parametrize("rate", [22050, 24000, 44100])
def test_trim_silence_trims_trailing_silence_beyond_soft_tail(rate):
    """Trailing silence beyond the soft tail is still trimmed.

    The trim should not preserve excessive silence after the speech ends.
    """
    keep = int(app_module.TRIM_KEEP * rate)
    loud_end = int(0.30 * rate)
    soft_start = loud_end
    soft_end = soft_start + int(0.05 * rate)
    n = soft_end + int(0.50 * rate)  # lots of trailing silence
    clip = np.zeros(n, dtype="float32")
    clip[int(0.10 * rate):loud_end] = 0.5       # loud word
    clip[soft_start:soft_end] = 0.001             # soft tail

    out = app_module.trim_silence(clip, rate)

    # The output should end near the soft tail + keep margin
    # NOT at the end of the original clip (which has 0.5s of silence)
    assert len(out) < n - int(0.3 * rate)


@pytest.mark.parametrize("voice,lang,rate", _params())
def test_rate_for_agrees_with_what_the_route_actually_wrote(client, voice, lang, rate):
    """`rate_for` is what `jobs.py` is handed, so it must not drift."""
    assert app_module.rate_for(voice) == rate
    r = client.post("/api/speak", json={"text": _text(lang), "voice": voice,
                                        "lang": lang, "total_steps": 8, "speed": 1.0})
    assert sf.info(io.BytesIO(r.content)).samplerate == app_module.rate_for(voice)
