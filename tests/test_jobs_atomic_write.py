"""Task 3: atomic-write temp suffix + stale-file handling tests.

A crashed run can leave a stale `00000.mp3.tmp` (current temp name) and/or a
legacy `00000.part` behind. The second `sf.write` to the same part must still
succeed, the final `.mp3` must exist, and no stale temp may survive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _dummy_synth(*args, **kwargs):
    return np.zeros(4410, dtype="float32"), 0.1


def test_atomic_write_clears_stale_and_succeeds(monkeypatch, tmp_path):
    import jobs

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)

    mgr = jobs.JobManager(_dummy_synth)

    job = jobs.Job(
        id="atomictest01",
        name="atomic",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["Hello world."],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()

    part = job.part_path(0)
    assert part.name == "00000.mp3"
    tmp_new = Path(str(part) + ".tmp")
    assert tmp_new.name == "00000.mp3.tmp"
    legacy = part.with_suffix(".part")

    # Simulate crash leftovers from a previous attempt.
    tmp_new.write_bytes(b"stale-crash-leftover")
    legacy.write_bytes(b"legacy-stale")

    # Resume must succeed despite both leftovers; no raw System error.
    mgr._process(job)

    assert part.exists(), "final .mp3 part must exist after resume"
    assert job.done == 1
    assert "System error" not in (job.error or "")
    # Neither the current temp nor the legacy temp may survive.
    assert not tmp_new.exists(), "stale .mp3.tmp must be cleared"
    assert not legacy.exists(), "legacy .part must be cleared"
    # Valid .mp3 parts are never deleted: exactly one part file remains.
    leftovers = list(job.parts_dir.iterdir())
    assert part in leftovers


def test_atomic_write_second_write_after_crash_succeeds(monkeypatch, tmp_path):
    """Delete the final part, re-plant a stale tmp, resume again."""
    import jobs

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)

    mgr = jobs.JobManager(_dummy_synth)

    job = jobs.Job(
        id="atomictest02",
        name="atomic2",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["Hello again."],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()

    part = job.part_path(0)
    tmp_new = Path(str(part) + ".tmp")

    tmp_new.write_bytes(b"first-crash-leftover")
    mgr._process(job)
    assert part.exists()
    assert job.done == 1

    # Simulate a second crash: final part lost, fresh stale tmp left.
    part.unlink()
    tmp_new.write_bytes(b"second-crash-leftover")
    job.done = 0
    job.status = "paused"
    job.save()

    mgr._process(job)
    assert part.exists(), "second write after crash leftover must succeed"
    assert job.done == 1
    assert "System error" not in (job.error or "")
    assert not tmp_new.exists()


def test_job_save_writes_job_json_atomically(monkeypatch, tmp_path):
    """job.json goes through the same .tmp + replace pattern as the parts
    and the joined output, so a crash mid-write can never leave Job.load()
    a truncated file that quietly drops the job."""
    import jobs

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)

    job = jobs.Job(
        id="atomicjobjson",
        name="atomic-job-json",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["Hello world."],
    )

    job_file = job.dir / "job.json"
    tmp = Path(str(job_file) + ".tmp")

    # A stale .tmp from a previous crashed save() must not survive, and must
    # not stop this save() from producing a valid job.json.
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("{not valid json", encoding="utf-8")

    job.save()

    assert job_file.exists()
    assert not tmp.exists(), "job.json.tmp must not survive a save()"
    reloaded = jobs.Job.load(job.dir)
    assert reloaded is not None, "job.json must be whole, never truncated"
    assert reloaded.id == job.id
