# -*- coding: utf-8 -*-
"""`POST /api/phonemes` - what the text would really be pronounced as.

Roadmap item 8's stated payoff for the Dictionary tab. A respelling can look
right and still phonemise to something else entirely, and until now there was
no way to see that: Supertonic does not expose phonemes at all. Piper does,
because it phonemises through espeak-ng.

The route is about *engine selection*, so that is what these test. Real
phonemes are only asserted where a Piper voice is actually installed;
everything else is driven with stand-in engines so the shape of the answer is
covered on a machine with nothing downloaded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import engines
from engines.base import Capabilities, Synth, TTSEngine, Voice

REAL_PIPER_SK = Path.home() / ".cache" / "supertonic3" / "piper" / "sk_SK-lili-medium.onnx"
needs_real = pytest.mark.skipif(
    not REAL_PIPER_SK.exists(), reason="no Piper Slovak voice installed")


@pytest.fixture
def client():
    return TestClient(app_module.app)


class _Talker(TTSEngine):
    """A stand-in engine that can or cannot phonemise, on demand."""

    id = "talker"
    label = "Talker"
    version = "1"
    sample_rate = 16000

    def __init__(self, can: bool = True, answer: str = "tˈɛst", langs=("sk",)):
        self.capabilities = Capabilities(phonemes=can)
        self._answer = answer
        self._langs = tuple(langs)
        self.asked: list[tuple[str, str]] = []

    def list_voices(self):
        return [Voice(id="v1", languages=self._langs)]

    def synthesize(self, text, voice, lang, *, total_steps=None, speed=1.0,
                   role="job"):
        return Synth(np.zeros(10, dtype="float32"), 0.1, self.sample_rate, "CPU")

    def phonemise(self, text, lang):
        self.asked.append((text, lang))
        return self._answer if self.capabilities.phonemes else None


@pytest.fixture
def only(monkeypatch):
    """Replace the whole registry for one test, then put it back.

    The registry is module state, so a stand-in engine left behind would leak
    into every later test file in the same process.
    """
    def install(*built: TTSEngine):
        monkeypatch.setattr(engines, "_factories", {}, raising=False)
        monkeypatch.setattr(engines, "_built", {}, raising=False)
        monkeypatch.setattr(engines, "_order", [], raising=False)
        for eng in built:
            engines.register(eng.id, lambda e=eng: e)
        monkeypatch.setattr(engines, "_default", built[0].id, raising=False)
        return built
    return install


# --------------------------------------------------------------------------
# which engine answers
# --------------------------------------------------------------------------

def test_the_first_engine_that_can_phonemise_answers(client, only):
    """Not the default engine - the first one that can actually do it.

    Supertonic is the default and cannot phonemise at all. Returning nothing
    while an installed Piper had the answer would be unhelpful, so the route
    walks past engines that say they cannot.
    """
    mute = _Talker(can=False)
    mute.id = "mute"
    speaker = _Talker(can=True, answer="dˈobriː")
    only(mute, speaker)

    body = client.post("/api/phonemes", json={"text": "Dobrý", "lang": "sk"}).json()

    assert body["engine"] == "talker"
    assert body["phonemes"] == "dˈobriː"
    assert mute.asked == [], "an engine that says it cannot was still asked"


def test_a_named_voice_pins_the_engine(client, only):
    speaker = _Talker(can=True, answer="pinned")
    only(speaker)

    body = client.post("/api/phonemes",
                       json={"text": "x", "lang": "sk", "voice": "talker:v1"}).json()
    assert body["engine"] == "talker"
    assert body["phonemes"] == "pinned"


def test_an_unknown_voice_is_a_400_not_a_404(client, only):
    only(_Talker(can=True))
    r = client.post("/api/phonemes",
                    json={"text": "x", "lang": "sk", "voice": "nosuch:v1"})
    assert r.status_code == 400


def test_no_engine_can_answer_is_a_404_that_says_what_would_help(client, only):
    """A 404 here is a missing capability, not a missing route.

    The message names every engine that was asked and points at Piper, which
    is the one that could answer if a voice for that language were installed.
    """
    only(_Talker(can=False))
    r = client.post("/api/phonemes", json={"text": "x", "lang": "sk"})
    assert r.status_code == 404
    assert "talker" in r.text and "Piper" in r.text


def test_an_engine_that_returns_nothing_is_passed_over(client, only):
    """`phonemes=True` is a claim about the engine, not about every language.

    Piper can phonemise, but only for a language it has a voice for. An empty
    answer has to fall through to the next engine rather than be returned.
    """
    empty = _Talker(can=True, answer="")
    empty.id = "empty"
    speaker = _Talker(can=True, answer="real")
    only(empty, speaker)

    body = client.post("/api/phonemes", json={"text": "x", "lang": "sk"}).json()
    assert body["engine"] == "talker"
    assert body["phonemes"] == "real"


# --------------------------------------------------------------------------
# input validation
# --------------------------------------------------------------------------

def test_an_unknown_language_is_refused(client):
    r = client.post("/api/phonemes", json={"text": "x", "lang": "klingon"})
    assert r.status_code == 400
    assert "unknown language" in r.text


def test_empty_text_is_refused(client):
    assert client.post("/api/phonemes", json={"text": "", "lang": "sk"}).status_code == 422


def test_the_language_is_lowercased_and_trimmed(client, only):
    speaker = _Talker(can=True)
    only(speaker)
    body = client.post("/api/phonemes", json={"text": "x", "lang": " SK "}).json()
    assert body["lang"] == "sk"
    assert speaker.asked == [("x", "sk")]


def test_the_answer_is_not_cached_by_the_browser(client, only):
    only(_Talker(can=True))
    r = client.post("/api/phonemes", json={"text": "x", "lang": "sk"})
    assert "no-store" in r.headers.get("cache-control", "")


# --------------------------------------------------------------------------
# the real thing
# --------------------------------------------------------------------------

@needs_real
def test_piper_gives_real_slovak_ipa(client):
    """The whole point: `deň` is not `den`, and the phonemes show it."""
    body = client.post("/api/phonemes",
                       json={"text": "Dobrý deň", "lang": "sk"}).json()
    assert body["engine"] == "piper"
    assert "ɲ" in body["phonemes"], body["phonemes"]      # the soft ň
    assert "iː" in body["phonemes"], body["phonemes"]     # the long ý


@needs_real
def test_a_respelling_that_looks_right_can_still_phonemise_differently(client):
    """Why the Dictionary tab wanted this at all."""
    a = client.post("/api/phonemes", json={"text": "deň", "lang": "sk"}).json()
    b = client.post("/api/phonemes", json={"text": "den", "lang": "sk"}).json()
    assert a["phonemes"] != b["phonemes"]
