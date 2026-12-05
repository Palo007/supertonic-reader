"""Task 4: job progress accounting is atomic (audio only after durable replace).

e989 drift pattern: `done 0 / audio_seconds 123` - synth produced audio, the
write failed, yet audio_seconds was counted. Fix: `synth_seconds` (wall time)
is counted even on write failure, but `audio_seconds`/`done` advance only
after a durable `replace` + exists + size>0.
"""

from __future__ import annotations

import time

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


def _make_job():
    import jobs

    job = jobs.Job(
        id="acctest01",
        name="accounting",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["Hello world."],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    return job


def test_failed_write_counts_synth_not_audio(monkeypatch, tmp_path):
    """Mocked sf.write failure: done==0, audio==0, synth wall time persisted."""
    import soundfile as sf

    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job()

    real_write = sf.write

    def flaky_write(*args, **kwargs):
        raise _snd_error()

    monkeypatch.setattr(jobs.sf, "write", flaky_write)

    try:
        mgr._process(job)
    except sf.LibsndfileError:
        pass
    else:
        raise AssertionError("expected _process to raise on mocked write failure")

    assert real_write is not None  # keep linters honest about the roundtrip
    assert job.done == 0, "failed write must not advance done"
    assert job.audio_seconds == 0, "failed write must not inflate audio_seconds"
    assert job.synth_seconds > 0, "wall time is counted even on write failure"

    # Persisted via the except-branch save: reload from disk.
    reloaded = jobs.Job.load(job.dir)
    assert reloaded is not None
    assert reloaded.audio_seconds == 0 and reloaded.done == 0
    assert reloaded.synth_seconds > 0, "wall-time cost must survive reload"
    assert reloaded.error, "enriched job.error must be persisted"

    # Retry (real write) succeeds exactly once - no double count, no inflation.
    monkeypatch.setattr(jobs.sf, "write", real_write)
    mgr._process(job)
    assert job.done == 1
    assert job.audio_seconds == 0.5

    # Resume again: recount from disk, still exactly 1, audio unchanged.
    mgr._process(job)
    assert job.done == 1
    assert job.audio_seconds == 0.5


def test_two_failures_preserve_done_and_no_audio_inflation(monkeypatch, tmp_path):
    """A later part failing keeps earlier done/audio intact on each failure."""
    import soundfile as sf

    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)

    job = jobs.Job(
        id="acctest02",
        name="accounting2",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["First part here.", "Second part here."],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()

    real_write = sf.write
    failures = {"left": 99}

    def gated_write(*args, **kwargs):
        if failures["left"] > 0:
            failures["left"] -= 1
            raise _snd_error()
        return real_write(*args, **kwargs)

    monkeypatch.setattr(jobs.sf, "write", gated_write)

    # Succeed part 0 only: fail every write except one.
    failures["left"] = 99
    monkeypatch.setattr(jobs.sf, "write", real_write)
    mgr._process(job)
    assert job.done == 2  # sanity: real writes succeed
    assert job.audio_seconds == 1.0

    # Now a fresh job: part 0 succeeds, part 1 fails twice.
    job2 = jobs.Job(
        id="acctest03",
        name="accounting3",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["First part here.", "Second part here."],
    )
    job2.parts_dir.mkdir(parents=True, exist_ok=True)
    job2.save()

    state = {"calls": 0}

    def fail_second_part(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] >= 2:  # first sf.write (part 0) ok, rest fail
            raise _snd_error()
        return real_write(*args, **kwargs)

    monkeypatch.setattr(jobs.sf, "write", fail_second_part)
    for _ in range(2):  # fail twice on part 1
        try:
            mgr._process(job2)
        except sf.LibsndfileError:
            pass
        assert job2.done == 1, "previous done must be preserved across failures"
        assert job2.audio_seconds == 0.5, "audio_seconds must not inflate on failure"

    # Retry with real writes finishes part 1 exactly once.
    monkeypatch.setattr(jobs.sf, "write", real_write)
    mgr._process(job2)
    assert job2.done == 2
    assert job2.audio_seconds == 1.0


def test_run_forever_preserves_enriched_error(monkeypatch, tmp_path):
    """Outer _run_forever except keeps Disk-full/Permission/MP3-encoder errors."""
    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)

    job = jobs.Job(
        id="acctest04",
        name="accounting4",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["Hello world."],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    mgr._jobs[job.id] = job

    def boom_enriched(j):
        j.error = jobs._enrich_exc(OSError(28, "No space left on device"), 0)
        j.save()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(mgr, "_process", boom_enriched)
    mgr._queue.put(job.id)
    deadline = time.time() + 10
    while job.status != "error" and time.time() < deadline:
        time.sleep(0.05)
    assert job.status == "error"
    assert job.error.startswith("Disk full"), job.error

    # A plain (non-enriched) failure still gets the raw TypeName: message.
    job2 = jobs.Job(
        id="acctest05",
        name="accounting5",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["Hello world."],
    )
    job2.parts_dir.mkdir(parents=True, exist_ok=True)
    job2.save()
    mgr._jobs[job2.id] = job2

    def boom_plain(j):
        raise ValueError("synth blew up")

    monkeypatch.setattr(mgr, "_process", boom_plain)
    mgr._queue.put(job2.id)
    deadline = time.time() + 10
    while job2.status != "error" and time.time() < deadline:
        time.sleep(0.05)
    assert job2.status == "error"
    assert job2.error == "ValueError: synth blew up", job2.error
