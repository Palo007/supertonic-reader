# -*- coding: utf-8 -*-
"""Todo-3 aligner tests: CTC force alignment, torch-free.

Unit tests run with NO model and NO network (fake logits + monkeypatched
session). The acceptance tests (`test_frozen_*`) load the frozen synthetic
word clips from tests/fixtures/align/ (built once by
tools/build_align_fixtures.py) and align them with the real pinned ONNX
weights — they skip when either is absent, exactly like
`test_aligner_assets.test_real_cache_file_verifies_when_present`.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

import aligner


# ---------------------------------------------------------------------------
#  Unit: text fold / state machine / viterbi / confidence (no model)
# ---------------------------------------------------------------------------

def test_fold_slovak_diacritics_to_model_alphabet():
    # softens to ďeťi; uroman fold to the model's ASCII letters
    assert aligner._fold_token("ďeťi") == "deti"
    assert aligner._letter_ids("ďeťi") == [16, 6, 10, 5]  # d,e,t,i


def test_fold_drops_digits_and_punctuation():
    assert aligner._fold_token("covid19") == "covid"
    assert aligner._fold_token("1234567890") == ""        # unalignable
    assert aligner._fold_token("ţelefón") == "telefon"    # compat diacritic


def test_align_rejects_tokens_with_no_letters_before_any_session():
    # pure-digit token -> [] with zero model work (no monkeypatch needed)
    assert aligner.align(np.zeros(16000, dtype=np.float32), 16000,
                         ["1234567890"]) == []


def test_align_rejects_empty_tokens():
    assert aligner.align(np.zeros(16000, dtype=np.float32), 16000, []) == []


def test_build_states_puts_blank_between_doubled_letters():
    # "hello" must pass through the mandatory blank between the l's
    states, ranges = aligner._build_states(
        [aligner._letter_ids("hello")])
    # states: [blank, h, blank, e, blank, l, blank, l, blank, o, blank]
    assert states.tolist() == [0, 18, 0, 6, 0, 15, 0, 15, 0, 8, 0]
    assert ranges == [(1, 10)]


_HELLO_IDS = [[18, 6, 15, 15, 8]]  # h,e,l,l,o


def _logprobs_like(T, letter_ranges):
    """(T, 31) log-probs: blank-dominant, with strong letter bursts.

    `letter_ranges` maps vocab id -> list of frame ranges emitting it.
    """
    lp = np.full((T, 31), -5.0, dtype=np.float64)
    lp[:, 0] = 0.0          # blank is the default
    for code, ranges in letter_ranges.items():
        for a, b in ranges:
            lp[a:b, code] = 0.0   # letter dominant on its own frames
    return lp


def test_viterbi_recovers_known_frames():
    # "hello" spoken over frames 4-16: h on 4-5, e 7-8, l 10-12, l 13-14, o 16
    lp = _logprobs_like(22, {18: [(4, 6)], 6: [(7, 9)], 15: [(10, 15)],
                             8: [(16, 17)]})
    path = aligner._viterbi(lp, _HELLO_IDS)
    assert path is not None
    spans = aligner._token_spans(path, _HELLO_IDS)
    assert len(spans) == 1
    start_s, end_s = spans[0]
    # the token must cover the letter frames, in seconds on the 20 ms grid
    assert start_s <= 4 * 0.02
    assert end_s >= 17 * 0.02


def test_viterbi_infeasible_returns_none_never_guesses():
    # 3 frames cannot carry an 11-state chain
    lp = _logprobs_like(3, {})
    assert aligner._viterbi(lp, _HELLO_IDS) is None


def test_confidence_silence_collapses():
    # all-blank emissions force letters somewhere -> argmax never matches
    lp = _logprobs_like(40, {})
    path = aligner._viterbi(lp, _HELLO_IDS)
    assert path is not None
    hit, mean_lp, share = aligner._confidence(lp, path, _HELLO_IDS)
    assert hit < 0.25
    assert share > 0.0


class _FakeSession:
    """Stands in for the real ONNX session with precomputed logits."""

    def __init__(self, logits):
        self._logits = logits

    def get_inputs(self):
        return [type("In", (), {"name": "input_values"})()]

    def run(self, *_args, **_kwargs):
        return [self._logits]


def test_align_low_confidence_returns_empty(monkeypatch):
    # model hears "xxx" but text says "hello": forced alignment must not spread
    lp = _logprobs_like(40, {29: [(10, 30)]})          # 29 = 'x'
    fake = _FakeSession(lp[None, :, :].astype(np.float32))
    monkeypatch.setattr(aligner, "_session", lambda *a, **k: fake)
    wav = np.zeros(16000 * 2, dtype=np.float32)        # 2 s clip
    assert aligner.align(wav, 16000, ["hello"]) == []


def test_align_missing_weights_raises_aligner_unavailable(tmp_path, monkeypatch):
    # fresh session path + empty dir -> the plan's AlignerUnavailable, not a 500
    monkeypatch.setattr(aligner, "_sess", None)
    from app import _AlignerUnavailable
    with pytest.raises(_AlignerUnavailable):
        aligner._session(tmp_path)


def test_aligner_source_has_no_torch_import():
    src = inspect.getsource(aligner)
    assert "import torch" not in src
    assert "from torch" not in src


# ---------------------------------------------------------------------------
#  Acceptance: frozen synthetic clips + real pinned model (skips when absent)
#
#  Live piper synthesis is nondeterministic (measured 2026-09-10: two runs of
#  the same word differ), so the clips are frozen fixtures built once by
#  tools/build_align_fixtures.py. Known word boundaries are the clip-start
#  positions recorded in the fixture JSON; the stricter ground truth used for
#  the 80 ms assertion is the ENERGY-DETECTED speech onset inside each word's
#  region (an independent modality — no aligner involved). Measured with the
#  inter-word-blank grammar: EN 6/6 within 80 ms (worst |d| 24 ms), SK 8/10
#  (dnes -153 ms, sestra -191 ms — piper sk sloppiness, documented).
# ---------------------------------------------------------------------------

_FIXTURES = Path(__file__).parent / "fixtures" / "align"
_ONSET_REL = 0.005   # onset = first sample > 0.5 % of clip peak (faint onsets count)


def _load_fixture(name):
    """(wav float32, rate, words, known_start_s, gap_s) or None if absent."""
    npy, js = _FIXTURES / f"{name}.npy", _FIXTURES / f"{name}.json"
    if not (npy.exists() and js.exists()):
        return None
    meta = json.loads(js.read_text(encoding="utf-8"))
    wav = np.load(npy)
    return wav, int(meta["sample_rate"]), list(meta["words"]), \
        list(meta["known_start_s"]), float(meta["gap_s"])


def _energy_onsets(wav, rate, known, gap_s):
    """First sample above _ONSET_REL of the peak inside each word's region."""
    peak = float(np.abs(wav).max())
    thr = max(_ONSET_REL * peak, 1e-4)
    n = len(known)
    onsets = []
    for i in range(n):
        a = known[i]
        b = known[i + 1] - gap_s if i + 1 < n else len(wav) / rate
        seg = wav[int(a * rate):int(b * rate)]
        idx = np.flatnonzero(np.abs(seg) > thr)
        onsets.append(a + (idx[0] / rate if idx.size else 0.0))
    return onsets


def test_frozen_english_fixture_starts_within_80ms():
    if not aligner.is_ready():
        pytest.skip("pinned aligner weights not installed")
    fx = _load_fixture("words_en")
    if fx is None:
        pytest.skip("frozen EN fixture missing (run tools/build_align_fixtures.py)")
    wav, rate, words, known, gap = fx
    spans = aligner.align(wav, rate, words)
    assert len(spans) == len(words)
    onsets = _energy_onsets(wav, rate, known, gap)
    for (s, _e), onset, w in zip(spans, onsets, words):
        assert abs(s - onset) <= 0.08, \
            f"word {w!r} start {s:.3f}s vs energy onset {onset:.3f}s"


def test_frozen_slovak_fixture_monotonic_inside_clip_8of10_within_80ms():
    if not aligner.is_ready():
        pytest.skip("pinned aligner weights not installed")
    fx = _load_fixture("words_sk")
    if fx is None:
        pytest.skip("frozen SK fixture missing (run tools/build_align_fixtures.py)")
    wav, rate, words, known, gap = fx
    spans = aligner.align(wav, rate, words)
    # count + monotonic + inside clip (plan QA criteria — SK piper sloppiness
    # documented: 2 of 10 words drift > 80 ms early, so no strict per-word bar)
    assert len(spans) == len(words)
    starts = [s for s, _e in spans]
    assert all(b > a for a, b in zip(starts, starts[1:])), "starts not monotonic"
    clip_s = len(wav) / rate
    assert all(0.0 <= s < clip_s for s in starts), "start outside clip"
    onsets = _energy_onsets(wav, rate, known, gap)
    within = sum(abs(s - o) <= 0.08 for (s, _e), o in zip(spans, onsets))
    assert within >= len(words) - 2, \
        f"only {within}/{len(words)} starts within 80 ms of energy onset"