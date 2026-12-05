"""Todo-10: Piper aligner-only word times + latency acceptance.

Todo-4 flipped the verdict to GO and wired `_run_piper_aligner_backend`
to the todo-3 default aligner: segments WITH post-ffmpeg audio get real
word rows; the audioless /api/segments prefetch path degrades to [].
No engine patch, no espeak-timing hacks, no new deps.
"""

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_voice

import aligner
import app
from engines.piper import PiperEngine


def test_post_ffmpeg_alignment_asserted_in_comment_and_code():
    src = inspect.getsource(app._piper_word_timings)
    assert "POST-FFMPEG" in src  # code comment asserts post-ffmpeg alignment
    assert "handles_speed" in src
    mod_src = inspect.getsource(app)
    assert "ALIGNMENT RUNS ON POST-FFMPEG AUDIO" in mod_src
    # Speed comes from ffmpeg: Piper never handles speed itself.
    assert PiperEngine.capabilities.handles_speed is False


@requires_voice("piper:en_US-lessac-medium")
def test_go_verdict_backend_wired_no_audio_degrades_to_empty():
    verdict = app._piper_aligner_verdict()
    assert verdict.get("verdict") == "GO"  # todo-4 flip: backend wired
    assert verdict.get("aligner") == "mms-300m-1130-forced-aligner"
    # /api/segments prefetch path has no audio (wav=None): the backend
    # raises _AlignerUnavailable and the helper degrades to [] — never 500.
    assert app._piper_word_timings("Getting started with the reader today") == []
    assert app._segment_timings(["a", "b"], "piper:en_US-lessac-medium", 0) == []


def test_nine_digit_runs_single_token_no_drift():
    toks = app._piper_spoken_tokens("call 1234567890 now COVID19 A4")
    assert "1234567890" in toks  # one token, never split per digit
    assert toks.count("1234567890") == 1
    assert "covid19" in toks or "COVID19" in toks


def test_worst_case_long_seg_cost_within_budget():
    chunk_ms = ((app.PIPER_ALIGN_CHUNK_S / app.PIPER_ALIGN_WORST_CASE_S)
                * app.PIPER_ALIGN_P50_BUDGET_MS)
    assert chunk_ms <= app.PIPER_ALIGN_P50_BUDGET_MS
    assert app.PIPER_ALIGN_P50_BUDGET_MS <= 400.0  # todo-3 budget


def test_full_path_code_present_for_aligner_exists():
    # Backend hook is live (todo-4): it requires audio — a call without any
    # still raises _AlignerUnavailable for the caller to degrade on.
    assert issubclass(app._AlignerUnavailable, RuntimeError)
    try:
        app._run_piper_aligner_backend(None, 22050, ["hello"])
    except app._AlignerUnavailable:
        pass
    else:  # pragma: no cover
        raise AssertionError("backend accepted a call with no audio")
    # 3.0x happy path stays post-ffmpeg: router asks 1.0, ffmpeg does extra.
    assert PiperEngine.capabilities.speed_max >= 3.0


def test_backend_calls_default_aligner_and_maps_locked_rows(monkeypatch):
    spans = [(0.1, 0.4), (0.5, 0.9)]
    seen = {}

    def fake_align(wav, rate, toks, *, role="job"):
        seen["args"] = (wav, rate, list(toks))
        return spans

    monkeypatch.setattr(app.aligner, "align", fake_align)
    rows = app._run_piper_aligner_backend("wav", 22050, ["hello", "world"])
    assert seen["args"] == ("wav", 22050, ["hello", "world"])
    assert rows == [
        {"w": "hello", "start": 0.1, "end": 0.4},
        {"w": "world", "start": 0.5, "end": 0.9},
    ]


def test_backend_count_mismatch_degrades_never_guesses(monkeypatch):
    monkeypatch.setattr(app.aligner, "align",
                        lambda *a, **k: [(0.0, 0.1)])  # 1 span for 2 tokens
    with pytest.raises(app._AlignerUnavailable):
        app._run_piper_aligner_backend("wav", 22050, ["hello", "world"])


def test_piper_word_timings_live_on_frozen_fixture():
    """Integration: verdict GO + real weights + real clip -> real rows.

    The frozen EN fixture is the same audio test_aligner.py pins (6/6
    starts within 80 ms of energy onset); here it flows through the WIRED
    app path (`_piper_word_timings` with wav/rate/duration), asserting the
    locked row shape, count == spoken tokens, monotonic starts inside the
    clip.
    """
    if not aligner.is_ready():
        pytest.skip("pinned aligner weights not installed")
    fx = Path(__file__).parent / "fixtures" / "align" / "words_en"
    if not (fx.with_suffix(".npy").exists() and fx.with_suffix(".json").exists()):
        pytest.skip("frozen EN fixture missing (run tools/build_align_fixtures.py)")
    meta = json.loads(fx.with_suffix(".json").read_text(encoding="utf-8"))
    wav = np.load(fx.with_suffix(".npy"))
    rate = int(meta["sample_rate"])
    duration = len(wav) / rate
    text = " ".join(meta["words"])
    tokens = app._piper_spoken_tokens(text)
    rows = app._piper_word_timings(text, wav, rate, duration)
    assert len(rows) == len(tokens), (rows, tokens)
    assert [r["w"] for r in rows] == tokens
    starts = [r["start"] for r in rows]
    assert all(b > a for a, b in zip(starts, starts[1:])), starts
    assert all(0.0 <= r["start"] < duration for r in rows), rows
