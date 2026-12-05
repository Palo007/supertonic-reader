"""Task 6: harden `_join_parts` validation and corrupt-part handling.

`join_valid`: 2-part job -> `output.mp3` duration ~= sum of parts.
`join_corrupt`: 3 good + 1 zero-byte corrupt middle part -> `job.error`
contains "part 1 corrupt" and `status == "error"`, never a silent
wrong-duration file.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

SR = 44100


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype="float32") / SR
    return (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype("float32")


def _write_part(path, seconds: float) -> None:
    sf.write(str(path), _tone(seconds), SR, format="MP3",
             subtype="MPEG_LAYER_III")


def _duration(path) -> float:
    with sf.SoundFile(str(path)) as f:
        return f.frames / float(f.samplerate)


def _make_manager(monkeypatch, tmp_path):
    import jobs

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)

    def _dummy_synth(*args, **kwargs):
        return np.zeros(4410, dtype="float32"), 0.1

    return jobs.JobManager(_dummy_synth)


def _make_job(n: int, job_id: str = "join01"):
    import jobs

    job = jobs.Job(
        id=job_id,
        name="join",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=[f"Segment {i} here." for i in range(n)],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    return job


def test_join_valid_duration_is_sum_of_parts(monkeypatch, tmp_path):
    """2 good parts -> output.mp3 duration ~= sum of part durations."""
    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job(2)

    _write_part(job.part_path(0), 0.5)
    _write_part(job.part_path(1), 0.5)
    expected = _duration(job.part_path(0)) + _duration(job.part_path(1))

    mgr._join_parts(job)

    assert job.output.exists() and job.output.stat().st_size > 0
    got = _duration(job.output)
    assert got == pytest.approx(expected, abs=0.25)


def test_join_corrupt_middle_part_is_user_visible_error(monkeypatch, tmp_path):
    """3 good + 1 zero-byte corrupt middle part -> error, never short file."""
    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job(4, job_id="joincorrupt01")

    _write_part(job.part_path(0), 0.5)
    job.part_path(1).write_bytes(b"")  # zero-byte corrupt middle part
    _write_part(job.part_path(2), 0.5)
    _write_part(job.part_path(3), 0.5)

    with pytest.raises(Exception):
        mgr._join_parts(job)

    assert "part 1 corrupt" in (job.error or ""), job.error
    assert job.status == "error"
    # Never a silent wrong-duration file presented as done.
    assert not job.output.exists(), "corrupt join must not produce output.mp3"
    # Half-written tmp must be removed so the next resume is not confused.
    assert not (job.dir / "output.building.mp3").exists()
    # Valid parts are never deleted on one corrupt part.
    for i in (0, 2, 3):
        assert job.part_path(i).exists() and job.part_path(i).stat().st_size > 0
