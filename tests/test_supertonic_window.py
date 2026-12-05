# -*- coding: utf-8 -*-
"""The vector estimator's attention window - why long jobs died at one part.

supertonic-3's vector_estimator cross-attends over the text's unicode ids
under a fixed 1000-wide constant inside the ONNX graph. The library's
chunk_text caps chunks at 300 characters - except a single sentence longer
than the cap, which it emits whole. A citation list ("Dmitrieva NI et al,
... doi ... NIH ...") has no ". " boundary for hundreds of characters, so
one 1206-character run-on arrived as 1216 ids and ONNX died with
"Attempting to broadcast an axis ... 1000 by 1216" - taking a 40-minute job
at its 41st part with it.

These tests pin the fix with no model loaded: the run-on is cut at word
boundaries before it can reach the window, the id count is measured rather
than assumed, the pieces come back joined with the library's own silence,
and the DirectML fallback semantics are untouched - a window overflow is an
input problem (no CPU retry, no failure counted), a driver trip still is.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

import engines.supertonic as st


WINDOW_ERROR = (
    "RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero "
    "status code returned while running Mul node. "
    "Name:'/vector_estimator/vector_field/main_blocks.3/attn/Mul_13' Status "
    "Message: ... onnxruntime::BroadcastIterator::Append axis == 1 || axis == "
    "largest was false. Attempting to broadcast an axis by a dimension other "
    "than 1. 1000 by 1216"
)

#: Boundary-free text like the job's segment 40: a citation run-on with no
#: ". " anywhere for the library's sentence splitter to find.
RUNON = ("Dmitrieva NI et al, eBioMedicine twenty twenty-three (serum sodium "
         "and biological aging; doi j ebiom twenty twenty-two point one zero "
         "four four zero four) - nhlbi NIH news releases Jan twenty "
         "twenty-three and Mar twenty twenty-two ")


class FakeProcessor:
    """The real indexer is char-level: ids ~= chars + a few specials."""

    def __init__(self, ids_per_char: float = 1.0, overhead: int = 10):
        self.ids_per_char = ids_per_char
        self.overhead = overhead

    def __call__(self, texts, lang):
        n = max(0, int(len(texts[0]) * self.ids_per_char) + self.overhead)
        return (np.zeros((1, n), dtype="int64"),
                np.ones((1, 1, n), dtype="float32"))


class FakeTTS:
    """Stands in for supertonic.TTS: records pieces, returns fixed audio."""

    def __init__(self, ids_per_char: float = 1.0,
                 fail_with: Exception | None = None):
        self.model = SimpleNamespace(text_processor=FakeProcessor(ids_per_char))
        self.fail_with = fail_with
        self.calls: list[str] = []

    def synthesize(self, text, voice_style=None, lang=None,
                   total_steps=None, speed=1.0):
        self.calls.append(text)
        if self.fail_with is not None:
            raise self.fail_with
        return np.full((1, 1000), 0.25, dtype="float32"), 1.0


class FakeSession:
    """`engines.supertonic.Session` without the 380 MB of weights."""

    def __init__(self, tts: FakeTTS, name: str = "CPU"):
        self.tts = tts
        self.lock = threading.Lock()
        self.name = name
        self.styles: dict = {}

    def style(self, voice):
        return self.styles.setdefault(voice, object())


def make_engine(providers=("CPUExecutionProvider",),
                tts: FakeTTS | None = None) -> st.SupertonicEngine:
    eng = st.SupertonicEngine(providers=list(providers))
    eng._gpu = FakeSession(
        tts or FakeTTS(),
        "GPU (DirectML)" if providers[0] == "DmlExecutionProvider" else "CPU")
    eng._cpu = FakeSession(FakeTTS(), "CPU")
    return eng


# --------------------------------------------------------------------------
# the splitter
# --------------------------------------------------------------------------

def test_the_exact_runon_that_killed_the_job_is_cut_to_safe_pieces():
    text = (RUNON * 8)[:1206]
    eng = make_engine()

    pieces = eng._pieces(eng._gpu, text, "en")

    assert len(pieces) >= 4                 # one piece would be 1216 ids
    assert max(len(p) for p in pieces) <= 300
    for piece in pieces:
        assert eng._text_ids(eng._gpu, piece, "en") <= st.SAFE_TEXT_IDS
    assert " ".join(pieces).split() == text.split()   # nothing lost, in order


def test_normal_text_is_not_recut():
    text = " ".join(f"Sentence number {i} speaks about nothing much."
                    for i in range(12))
    eng = make_engine()

    assert eng._pieces(eng._gpu, text, "en") == st.chunk_text(text, 300)


def test_ids_inflation_is_measured_not_assumed():
    # A pathological mapping: four ids per character.
    eng = make_engine(tts=FakeTTS(ids_per_char=4.0))

    pieces = eng._pieces(eng._gpu, "word " * 80, "en")

    assert len(pieces) > 1
    for piece in pieces:
        assert eng._text_ids(eng._gpu, piece, "en") <= st.SAFE_TEXT_IDS


def test_token_longer_than_the_cap_is_hard_cut():
    pieces = st._cut_runon("a" * 700, 300)

    assert [len(p) for p in pieces] == [300, 300, 100]
    assert "".join(pieces) == "a" * 700


# --------------------------------------------------------------------------
# the joined result
# --------------------------------------------------------------------------

def test_pieces_are_spoken_and_joined_with_the_library_silence():
    text = RUNON * 30                       # ~1200 chars, one run-on
    eng = make_engine()

    out = eng.synthesize(text, "F1", "en", role=st.JOB)

    n = len(eng._cpu.tts.calls)
    silence = int(st._cfg.DEFAULT_SILENCE_DURATION * st.SAMPLE_RATE)
    assert n >= 4
    assert out.wav.shape == (1, n * 1000 + (n - 1) * silence)
    assert out.duration == pytest.approx(n * 1.0 + (n - 1) * 0.3)
    assert out.backend == "CPU"
    assert all(len(piece) <= 300 for piece in eng._cpu.tts.calls)


def test_short_text_still_makes_exactly_one_call():
    eng = make_engine()

    out = eng.synthesize("Hello there.", "F1", "en", role=st.JOB)

    assert len(eng._cpu.tts.calls) == 1
    assert out.wav.shape == (1, 1000)
    assert out.duration == pytest.approx(1.0)


# --------------------------------------------------------------------------
# the GPU fallback semantics are unchanged
# --------------------------------------------------------------------------

def test_window_overflow_is_an_input_problem_not_a_gpu_failure():
    eng = make_engine(providers=("DmlExecutionProvider", "CPUExecutionProvider"),
                      tts=FakeTTS(fail_with=RuntimeError(WINDOW_ERROR)))

    with pytest.raises(RuntimeError, match="1000 by 1216"):
        eng.synthesize("any text", "F1", "en", role=st.JOB)

    assert eng.gpu_failures == 0
    assert eng._cpu.tts.calls == []         # no doomed CPU retry


def test_driver_trip_still_falls_back_to_the_cpu():
    eng = make_engine(providers=("DmlExecutionProvider", "CPUExecutionProvider"),
                      tts=FakeTTS(fail_with=OSError("the parameter is incorrect")))

    out = eng.synthesize("any text", "F1", "en", role=st.JOB)

    assert out.backend == "CPU"
    assert eng.gpu_failures == 1
    assert len(eng._cpu.tts.calls) == 1


def test_overflow_detector_is_narrow():
    assert st._is_window_overflow(RuntimeError(WINDOW_ERROR))
    assert not st._is_window_overflow(OSError("the parameter is incorrect"))
    assert not st._is_window_overflow(RuntimeError("vector_estimator ran fine"))


def test_job_cpu_lane_never_touches_the_gpu():
    gpu_tts = FakeTTS(fail_with=AssertionError("JOB_CPU must not run here"))
    eng = make_engine(providers=("DmlExecutionProvider", "CPUExecutionProvider"),
                      tts=gpu_tts)

    out = eng.synthesize("any text", "F1", "en", role=st.JOB_CPU)

    assert out.backend == "CPU"
    assert eng.gpu_failures == 0
    assert gpu_tts.calls == []