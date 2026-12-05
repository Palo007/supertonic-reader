"""Task 11: JobManager regression net (gap coverage, not duplicates).

The 8 existing split files own the deep coverage (probe / atomic-write /
accounting / fallback / join / enrichment / cleanup / migration). This file
locks the GAPS with one smoke test per area plus the negative guards:

- resume skips existing parts (plan names `test_resume_skips_existing_parts`)
- atomic-write suffix keeps `.mp3` (no `.mp3.tmp` leftover outside quarantine)
- accounting atomic on a failing write (audio not inflated, synth persisted)
- join valid duration + zero-byte corrupt -> `job.error == "part {i} corrupt"`
- cleanup endpoint keeps done jobs
- `split_segments` paragraph/sentence semantics unchanged (chunking lock)
- no global WAV on the True path (parts are `.mp3`)
- no auto-prune on load (reconcile is move-only: zero unlink/rmtree/remove
  on job trees; quarantine dir excluded from scans, `size > 0` gates)

Isolation: the `isolated_jobs` fixture (conftest) patches `jobs.JOBS_DIR`
FIRST; every seed is written afterwards. Each test re-asserts the
`"pytest" in JOBS_DIR` tripwire so a fixture regression fails loudly
instead of touching the real `jobs/` (7 dirs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SR = 44100


def _dummy_synth(*args, **kwargs):
    return np.zeros(4410, dtype="float32"), 0.5


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype="float32") / SR
    return (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype("float32")


def _tripwire():
    import jobs

    assert "pytest" in str(jobs.JOBS_DIR).lower(), (
        f"refusing to run outside an isolated dir: {jobs.JOBS_DIR}"
    )


def _make_job(job_id, n, **kw):
    import jobs

    _tripwire()
    job = jobs.Job(
        id=job_id,
        name=f"manager-{job_id}",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=[f"Segment {i} here." for i in range(n)],
        **kw,
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    return job


def _strays_outside_quarantine(job):
    """Stale temps outside parts/.quarantine (mirrors Get-ChildItem exclusion)."""
    strays = []
    if job.parts_dir.exists():
        for p in job.parts_dir.iterdir():
            if p.is_dir():
                continue  # parts/.quarantine/** excluded by construction
            if p.name.endswith(".part") or p.name.endswith(".tmp"):
                strays.append(p)
    building = job.dir / "output.building.mp3"
    if building.exists():
        strays.append(building)
    return strays


def _duration(path) -> float:
    with sf.SoundFile(str(path)) as f:
        return f.frames / float(f.samplerate)


# --------------------------------------------------------------------------
# resume
# --------------------------------------------------------------------------

def test_resume_skips_existing_parts(isolated_jobs, monkeypatch):
    """Part 0 already on disk: synth runs only for the missing parts."""
    import jobs

    _tripwire()
    calls = []

    def counting_synth(segment, **kw):
        calls.append(segment)
        return np.zeros(4410, dtype="float32"), 0.5

    mgr = jobs.JobManager(counting_synth)
    job = _make_job("resumeskip01", 3)
    sf.write(str(job.part_path(0)), _tone(0.3), SR,
             format="MP3", subtype="MPEG_LAYER_III")

    monkeypatch.setattr(jobs, "MP3_AVAILABLE", True, raising=False)
    mgr._process(job)

    assert job.done == 3, "recount (1) + two fresh parts must total 3"
    assert len(calls) == 2, f"existing part 0 must not be re-synthesized: {calls}"
    assert all("Segment 0" not in c for c in calls)
    for i in range(3):
        assert job.part_path(i).exists() and job.part_path(i).stat().st_size > 0


# --------------------------------------------------------------------------
# atomic write: suffix keeps .mp3
# --------------------------------------------------------------------------

def test_atomic_suffix_keeps_mp3(isolated_jobs, monkeypatch):
    import jobs

    _tripwire()
    monkeypatch.setattr(jobs, "MP3_AVAILABLE", True, raising=False)
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("mgratomic01", 1)

    part = job.part_path(0)
    assert part.suffix == ".mp3" and part.name == "00000.mp3"
    assert Path(str(part) + ".tmp").name == "00000.mp3.tmp"

    mgr._process(job)

    assert part.exists() and part.stat().st_size > 0
    assert _strays_outside_quarantine(job) == []
    assert job.done == 1


# --------------------------------------------------------------------------
# accounting atomic
# --------------------------------------------------------------------------

def test_accounting_atomic_no_audio_inflation(isolated_jobs, monkeypatch):
    """Failing write: done/audio stay 0, synth wall-time persists via except save."""
    import jobs

    _tripwire()
    monkeypatch.setattr(jobs, "MP3_AVAILABLE", True, raising=False)
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("mgraccount01", 1)
    real_write = sf.write

    def boom(*args, **kwargs):
        raise sf.LibsndfileError(2, "Error opening 'x.mp3.tmp': System error. ")

    monkeypatch.setattr(jobs.sf, "write", boom)
    with pytest.raises(sf.LibsndfileError):
        mgr._process(job)

    assert job.done == 0
    assert job.audio_seconds == 0, "failed write must not inflate audio_seconds"
    assert job.synth_seconds > 0, "wall time counts even on write failure"
    reloaded = jobs.Job.load(job.dir)
    assert reloaded is not None and reloaded.synth_seconds > 0
    assert reloaded.audio_seconds == 0 and reloaded.done == 0

    monkeypatch.setattr(jobs.sf, "write", real_write)
    mgr._process(job)
    assert job.done == 1 and job.audio_seconds == 0.5


def test_write_failure_leaves_no_tmp_outside_quarantine(isolated_jobs, monkeypatch):
    """Patched sf.write fails -> no leftover `.mp3.tmp` outside quarantine."""
    import jobs

    _tripwire()
    monkeypatch.setattr(jobs, "MP3_AVAILABLE", True, raising=False)
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("mgrnotmp01", 2)

    def boom(*args, **kwargs):
        raise sf.LibsndfileError(2, "Error opening 'x.mp3.tmp': System error. ")

    monkeypatch.setattr(jobs.sf, "write", boom)
    with pytest.raises(sf.LibsndfileError):
        mgr._process(job)

    assert _strays_outside_quarantine(job) == [], "failed write must leave no .mp3.tmp"
    assert not job.part_path(0).exists() or job.part_path(0).stat().st_size > 0


# --------------------------------------------------------------------------
# join: valid duration + zero-byte corrupt
# --------------------------------------------------------------------------

def test_join_valid_duration_matches_parts(isolated_jobs):
    import jobs

    _tripwire()
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("mgrjoin01", 2)
    for i in (0, 1):
        sf.write(str(job.part_path(i)), _tone(0.5), SR,
                 format="MP3", subtype="MPEG_LAYER_III")
    expected = _duration(job.part_path(0)) + _duration(job.part_path(1))

    mgr._join_parts(job)

    assert job.output.exists() and job.output.stat().st_size > 0
    assert _duration(job.output) == pytest.approx(expected, abs=0.25)


def test_join_zero_byte_part_fails_loud_not_silent(isolated_jobs):
    """Zero-byte middle part -> `job.error == "part {i} corrupt"`, no output."""
    import jobs

    _tripwire()
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("mgrjoinbad01", 3)
    sf.write(str(job.part_path(0)), _tone(0.5), SR,
             format="MP3", subtype="MPEG_LAYER_III")
    job.part_path(1).write_bytes(b"")  # zero-byte corrupt
    sf.write(str(job.part_path(2)), _tone(0.5), SR,
             format="MP3", subtype="MPEG_LAYER_III")

    with pytest.raises(Exception):
        mgr._join_parts(job)

    assert "part 1 corrupt" in (job.error or ""), job.error
    assert job.status == "error"
    assert not job.output.exists(), "corrupt join must never present a short file"


# --------------------------------------------------------------------------
# cleanup keeps done
# --------------------------------------------------------------------------

def test_cleanup_endpoint_keeps_done(isolated_jobs, monkeypatch):
    import jobs
    import app as app_module

    _tripwire()
    monkeypatch.setattr(app_module, "_jobs", None)
    from fastapi.testclient import TestClient

    client = TestClient(app_module.app)
    mgr = app_module.jobs()

    done = _make_job("mgrdone01", 2, status="done", done=2)
    done.output.write_bytes(b"fake-mp3-bytes")
    mgr._jobs[done.id] = done
    err = _make_job("mgrerr01", 2, status="error", done=0)
    mgr._jobs[err.id] = err

    r = client.post("/api/jobs/cleanup")
    assert r.status_code == 200, r.text
    body = r.json()
    assert "mgrerr01" in body["deleted"]
    assert "mgrdone01" in body["kept"]
    listed = {j["id"] for j in client.get("/api/jobs").json()["jobs"]}
    assert "mgrdone01" in listed and "mgrerr01" not in listed


# --------------------------------------------------------------------------
# negative guards
# --------------------------------------------------------------------------

def test_split_segments_semantics_unchanged(isolated_jobs):
    """Paragraph/sentence semantics locked to the test_chunking expectations."""
    from jobs import MAX_SEGMENT_CHARS, split_segments

    _tripwire()
    text = ("Prva veta je tu. Druha veta sleduje.\n\n"
            "Treti odsek zacina. A konci tu.")
    assert split_segments(text) == [text.strip()]

    giant = " ".join(f"slovo{i}" for i in range(400))
    parts = split_segments("x\n\n" + "y " * MAX_SEGMENT_CHARS + "\n\n" + giant)
    words = set(giant.split())
    for p in parts:
        assert p and p == p.strip()
        assert p[0] not in ",;:–—"
        for w in p.split():
            assert w in words or w in {"x"} or w == "y"


def test_true_path_parts_are_mp3_no_global_wav(isolated_jobs, monkeypatch):
    """True path emits `.mp3` parts only: no `.wav` anywhere in the job tree."""
    import jobs

    _tripwire()
    monkeypatch.setattr(jobs, "MP3_AVAILABLE", True, raising=False)
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("mgrnowav01", 2)

    mgr._process(job)

    wavs = [p for p in job.dir.rglob("*") if p.suffix.lower() == ".wav"]
    assert wavs == [], f"True path must not stage WAV files: {wavs}"
    assert job.done == 2
    assert all(job.part_path(i).suffix == ".mp3" for i in range(2))


def test_loader_is_move_only_no_auto_prune(isolated_jobs, monkeypatch):
    """Load quarantines via move only: zero unlink/rmtree/remove on job trees."""
    import shutil
    from pathlib import Path as _Path

    import jobs

    _tripwire()
    job = _make_job("mgrmoveonly01", 3, done=3, status="error")
    job.part_path(0).write_bytes(b"fake-mp3-part-0")
    job.part_path(1).write_bytes(b"")  # zero-byte: size>0 gate must not count it
    (job.parts_dir / "00002.part").write_bytes(b"stale-part")
    (job.parts_dir / "00001.mp3.tmp").write_bytes(b"stale-tmp")

    deleted: list[str] = []
    real_unlink = _Path.unlink

    def spy_unlink(self, *a, **k):
        try:
            if "pytest" in str(self).lower() and ".mp3_probe_tmp" not in str(self):
                deleted.append(str(self))
        finally:
            return real_unlink(self, *a, **k)

    real_rmtree = shutil.rmtree

    def spy_rmtree(target, *a, **k):
        if "pytest" in str(target).lower():
            deleted.append(str(target))
        return real_rmtree(target, *a, **k)

    monkeypatch.setattr(_Path, "unlink", spy_unlink)
    monkeypatch.setattr(shutil, "rmtree", spy_rmtree)

    mgr = jobs.JobManager(_dummy_synth)
    loaded = mgr.get("mgrmoveonly01")

    assert loaded is not None
    assert loaded.done == 1, "only the non-empty part 0 counts (size>0 gate)"
    assert deleted == [], f"loader must never delete from job trees: {deleted}"
    assert _strays_outside_quarantine(loaded) == []
    qdir = loaded.parts_dir / ".quarantine"
    assert len(list(qdir.glob("*.quarantined"))) == 2
    assert loaded.part_path(0).read_bytes() == b"fake-mp3-part-0"
