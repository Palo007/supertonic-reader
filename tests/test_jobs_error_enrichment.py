"""Task 7: write-failure errors are enriched with an actionable cause.

Todo 4's `_enrich_exc(exc, part_idx)` already maps OSError errno (ENOSPC=28,
EACCES=13), Windows winerror==32 and the libsndfile "System error." substring
to load-bearing `job.error` prefixes (`Disk full` / `Permission` /
`MP3 encoder`) that `_run_forever` preserves. These tests lock that mapping
in and require server-side full-traceback logging at the write-failure site
while `job.error` stays concise (no stack trace reaches the UI).

Isolation: `monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path/"jobs")`; the real
`jobs/` dir is never touched.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import soundfile as sf


def _dummy_synth(*args, **kwargs):
    return np.zeros(4410, dtype="float32"), 0.5


def _snd_error(path="parts\\00000.mp3.tmp"):
    """LibsndfileError shaped like the real locked-file failure (int code!)."""
    return sf.LibsndfileError(2, f"Error opening '{path}': System error. ")


def _win32_lock_error():
    """PermissionError shaped like an antivirus lock (WinError 32)."""
    exc = PermissionError(13, "Permission denied")
    exc.winerror = 32
    return exc


def _make_manager(monkeypatch, tmp_path):
    import jobs

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)
    return jobs.JobManager(_dummy_synth)


def _make_job(job_id="errtest01", segments=("Hello world.",)):
    import jobs

    job = jobs.Job(
        id=job_id,
        name="enrichment",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=list(segments),
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    return job


def _fail_process(monkeypatch, mgr, job, exc_factory):
    """Run _process with sf.write failing like `exc_factory` (re-raises)."""
    import jobs

    def failing_write(*args, **kwargs):
        raise exc_factory()

    monkeypatch.setattr(jobs.sf, "write", failing_write)
    try:
        mgr._process(job)
    except Exception:
        pass
    else:
        raise AssertionError("expected _process to raise on mocked write failure")


def test_enospc_maps_to_disk_full(monkeypatch, tmp_path):
    """OSError(28) -> job.error starts with 'Disk full', concise for the UI."""
    import jobs

    assert jobs._enrich_exc(OSError(28, "No space left on device"), 0).startswith(
        "Disk full"
    )

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job("errtest-enospc")
    _fail_process(monkeypatch, mgr, job, lambda: OSError(28, "No space left on device"))

    assert job.error.startswith("Disk full"), job.error
    assert "part 0" in job.error, job.error
    assert "OSError" in job.error, "original exception type must survive in job.error"
    assert "Traceback" not in job.error, "stack trace must not leak to the UI"
    assert "\n" not in job.error, "UI error must stay a single concise line"


def test_enospc_status_error_end_to_end(monkeypatch, tmp_path):
    """Real chain: write fails ENOSPC -> _run_forever keeps status=error."""
    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job("errtest-enospc-e2e")
    mgr._jobs[job.id] = job

    def failing_write(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(jobs.sf, "write", failing_write)
    mgr._queue.put(job.id)
    deadline = time.time() + 10
    while job.status != "error" and time.time() < deadline:
        time.sleep(0.05)
    assert job.status == "error", job.status
    assert job.error.startswith("Disk full"), job.error


def test_system_error_hints_temp_file_antivirus(monkeypatch, tmp_path):
    """LibsndfileError('System error.') -> temp-file/antivirus hint via Permission."""
    import jobs

    msg = jobs._enrich_exc(_snd_error(), 0)
    assert msg.startswith("Permission"), msg
    low = msg.lower()
    assert "temp" in low or "antivirus" in low, msg
    assert "LibsndfileError" in msg, "original type must survive"

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job("errtest-syserr")
    _fail_process(monkeypatch, mgr, job, _snd_error)

    assert "part 0" in job.error, job.error
    assert job.error.startswith("Permission"), job.error
    assert "Traceback" not in job.error


def test_winerror32_permission_antivirus_hint(monkeypatch, tmp_path):
    """PermissionError WinError 32 -> Permission/antivirus-lock hint."""
    import jobs

    msg = jobs._enrich_exc(_win32_lock_error(), 0)
    assert msg.startswith("Permission"), msg
    low = msg.lower()
    assert "antivirus" in low or "locked" in low, msg

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job("errtest-win32")
    _fail_process(monkeypatch, mgr, job, _win32_lock_error)

    assert "part 0" in job.error, job.error
    assert job.error.startswith("Permission"), job.error
    assert "Traceback" not in job.error


def test_eacces_maps_to_permission():
    """OSError EACCES(13) -> Permission prefix (load-bearing for _run_forever)."""
    import jobs

    assert jobs._enrich_exc(OSError(13, "Permission denied"), 2).startswith(
        "Permission"
    )


def test_encoder_missing_maps_to_mp3_prefix():
    """Encoder-missing failure -> 'MP3 encoder' prefix (kept through _run_forever)."""
    import jobs

    msg = jobs._enrich_exc(
        Exception("MP3 encoder unavailable and ffmpeg not found"), 1
    )
    assert msg.startswith("MP3 encoder"), msg
    assert "part 1" in msg, msg


def test_write_failure_logs_full_traceback_serverside(monkeypatch, tmp_path, caplog):
    """Server side keeps the full traceback (with type); UI error stays concise."""
    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job("errtest-logg")

    def failing_write(*args, **kwargs):
        raise _snd_error()

    monkeypatch.setattr(jobs.sf, "write", failing_write)
    with caplog.at_level(logging.ERROR, logger="jobs"):
        try:
            mgr._process(job)
        except sf.LibsndfileError:
            pass
        else:
            raise AssertionError("expected _process to raise on mocked write failure")

    assert job.error, "UI error must still be set"
    assert "Traceback" not in job.error
    assert caplog.text, "a server-side log record is expected at the failure site"
    assert "Traceback" in caplog.text, "server logs must carry the full traceback"
    assert "LibsndfileError" in caplog.text, "original type must be in server logs"


def test_success_path_unaffected_by_mapping(monkeypatch, tmp_path):
    """EN/SK segments still succeed when the mapping never triggers."""
    import jobs

    mgr = _make_manager(monkeypatch, tmp_path)
    job = _make_job("errtest-ok", segments=("Hello world.", "Ahoj svet."))
    mgr._process(job)
    assert job.done == 2, "success path must not be disturbed by the mapping"
    assert job.error == "", job.error
    assert job.status == "done", job.status
