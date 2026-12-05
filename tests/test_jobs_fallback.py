"""Task 5: WAV+ffmpeg fallback path when MP3 probe fails (Q2=A fallback only).

Forced `jobs.MP3_AVAILABLE=False`: a 2-segment job must still produce a valid
`output.mp3` via the WAV-tmp + ffmpeg-transcode fallback (final parts stay
`*.mp3`, no `.wav` at `part_path`, no orphan `*.wav.tmp`). When ffmpeg itself
is missing the error must be the clear
"MP3 encoder unavailable and ffmpeg not found", never a raw System error.
"""

from __future__ import annotations

import subprocess

import numpy as np


def _dummy_synth(*args, **kwargs):
    return np.zeros(4410, dtype="float32"), 0.5


def _snd_error():
    """A LibsndfileError shaped like the real e989 failure (int code + prefix)."""
    import soundfile as sf

    return sf.LibsndfileError(2, "Error opening 'parts\\00000.mp3.tmp': System error. ")


def _make_manager(monkeypatch, tmp_path):
    import jobs

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)
    return jobs.JobManager(_dummy_synth)


def _make_job(n=2):
    import jobs

    job = jobs.Job(
        id="fallback01",
        name="fallback",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["First part here.", "Second part here."][:n],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    return job


def test_fallback_produces_mp3_output(monkeypatch, tmp_path):
    """Forced MP3_AVAILABLE=False + libsndfile MP3 writes broken: output.mp3 via fallback."""
    import soundfile as sf

    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job(2)

    # Simulate a host whose libsndfile cannot write MP3: MP3 writes fail the
    # way the real e989 host did, WAV writes go through for real.
    real_write = sf.write

    def gated_write(file, data, samplerate, format=None, subtype=None, **kw):
        if format == "MP3":
            raise _snd_error()
        return real_write(file, data, samplerate, format=format, subtype=subtype, **kw)

    monkeypatch.setattr(jobs.sf, "write", gated_write)
    monkeypatch.setattr(jobs, "MP3_AVAILABLE", False)

    mgr._process(job)

    assert job.status == "done"
    assert job.done == 2
    assert job.output.exists() and job.output.stat().st_size > 0
    info = sf.info(str(job.output))
    assert info.format == "MP3", info.format
    for i in range(2):
        part = job.part_path(i)
        assert part.suffix == ".mp3" and part.exists() and part.stat().st_size > 0
    # No WAV landed at part_path, no orphan transcode temps left behind.
    assert list(job.parts_dir.glob("*.wav")) == []
    assert list(job.parts_dir.glob("*.wav.tmp")) == []


def test_fallback_ffmpeg_missing_raises_clear_error(monkeypatch, tmp_path):
    """MP3_AVAILABLE False + no ffmpeg binary: clear message, no orphan wtmp."""
    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job(1)

    monkeypatch.setattr(jobs, "MP3_AVAILABLE", False)

    def no_ffmpeg(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory: 'ffmpeg'")

    monkeypatch.setattr(subprocess, "run", no_ffmpeg)

    try:
        mgr._process(job)
    except Exception as exc:
        assert "MP3 encoder unavailable and ffmpeg not found" in str(exc), str(exc)
    else:
        raise AssertionError("expected a clear MP3/ffmpeg error, _process succeeded")
    assert "MP3 encoder unavailable and ffmpeg not found" in (job.error or ""), job.error
    assert "System error" not in (job.error or ""), job.error
    # A failed transcode must not orphan the WAV temp next to the part.
    assert list(job.parts_dir.glob("*.wav.tmp")) == []
    assert not job.part_path(0).exists()
