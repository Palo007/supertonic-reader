"""Task 10: reconcile existing jobs on _load_existing (+ migration for stale temps).

Failing-first: before the migration, `_load_existing` trusts the persisted
`done`/`audio_seconds` and leaves stale `*.part` / `*.mp3.tmp` / `*.tmp` /
`output.building.mp3` files in place. After the change it recomputes `done`
from parts on disk (exists + size>0, so a 0-byte `00000.mp3` never counts),
keeps has_output jobs byte-untouched, resets drifted seconds only when the
recomputed done is 0 with no part 0, and MOVES (never deletes) stale temps
into `parts/.quarantine/<name>.<timestamp>.quarantined`.

Isolation: `monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path/"jobs")` happens
FIRST, every seed is written afterwards, and only then is the `JobManager`
built (its `__init__` runs the real `_load_existing` startup path). The real
`jobs/` dir is never touched. No `input.txt` is ever written or read.
"""

from __future__ import annotations

import json

import numpy as np


def _dummy_synth(*args, **kwargs):
    return np.zeros(4410, dtype="float32"), 0.5


def _isolate(monkeypatch, tmp_path):
    """Patch JOBS_DIR first; every seed afterwards lands in the isolated dir."""
    import jobs

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)
    return isolated


def _load_manager():
    import jobs

    return jobs.JobManager(_dummy_synth)


def _seed(job_id, n_segments, done=0, status="error", audio=0.0, synth=0.0):
    import jobs

    job = jobs.Job(
        id=job_id,
        name=f"migration-{job_id}",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=[f"Segment {i} here." for i in range(n_segments)],
        status=status,
        done=done,
        audio_seconds=audio,
        synth_seconds=synth,
    )
    assert "pytest" in str(jobs.JOBS_DIR).lower(), (
        f"refusing to seed outside an isolated dir: {jobs.JOBS_DIR}"
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    assert not (job.dir / "input.txt").exists(), "seeds never carry input.txt"
    return job


def _stray_temps(job):
    """Stale temps outside the quarantine dir (mirrors the pwsh asserts)."""
    strays = []
    if job.parts_dir.exists():
        for p in job.parts_dir.iterdir():
            if p.is_dir():
                continue  # parts/.quarantine/** is excluded by construction
            if p.name.endswith(".part") or p.name.endswith(".tmp"):
                strays.append(p)
    building = job.dir / "output.building.mp3"
    if building.exists():
        strays.append(building)
    return strays


def test_done48_with_48_parts_recomputed_and_stray_quarantined(monkeypatch, tmp_path):
    """eb4c shape: stale done=48 + 48 real parts + stray 00048.part."""
    _isolate(monkeypatch, tmp_path)
    job = _seed("mig48", 50, done=48, audio=5991.7, synth=498.9)
    for i in range(48):
        job.part_path(i).write_bytes(b"fake-mp3-part-%d" % i)
    (job.parts_dir / "00048.part").write_bytes(b"stale-part-leftover")
    (job.parts_dir / "00010.mp3.tmp").write_bytes(b"stale-tmp-leftover")

    mgr = _load_manager()
    loaded = mgr.get("mig48")
    assert loaded is not None
    assert loaded.done == 48, "done must be recomputed from the 48 parts on disk"

    # Stray temps MOVED (never deleted) to timestamped quarantine names.
    assert _stray_temps(loaded) == [], "no stale temps may remain outside quarantine"
    qdir = loaded.parts_dir / ".quarantine"
    quarantined = sorted(qdir.glob("*.quarantined")) if qdir.exists() else []
    assert len(quarantined) == 2, [p.name for p in quarantined]
    assert any(n.startswith("00048.part.") for n in (p.name for p in quarantined))
    assert any(n.startswith("00010.mp3.tmp.") for n in (p.name for p in quarantined))

    # Valid parts intact; job resumes cleanly from part 48.
    for i in range(48):
        assert loaded.part_path(i).exists(), f"valid part {i} must never move"
    assert mgr.resume("mig48") is True


def test_e989_shape_drift_reset_to_zero(monkeypatch, tmp_path):
    """e989 shape: done 0 / audio 123 with no parts dir at all -> seconds reset."""
    _isolate(monkeypatch, tmp_path)
    import jobs

    job_id = "migdrift"
    job = jobs.Job(
        id=job_id,
        name="migration-migdrift",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=["First part here.", "Second part here.", "Third part here."],
        status="error",
        done=0,
        audio_seconds=123.77,
        synth_seconds=9.5,
    )
    # No parts/ dir: mirrors the real error jobs (sf.write failed first).
    job.dir.mkdir(parents=True, exist_ok=True)
    (job.dir / "job.json").write_text(
        json.dumps({k: v for k, v in job.__dict__.items() if k != "segments"}, indent=1),
        encoding="utf-8",
    )
    (job.dir / "segments.json").write_text(json.dumps(job.segments), encoding="utf-8")

    mgr = _load_manager()
    loaded = mgr.get(job_id)
    assert loaded is not None
    assert loaded.done == 0
    assert loaded.audio_seconds == 0, "drifted audio must reset with done==0, no part 0"
    assert loaded.synth_seconds == 0, "drifted synth must reset with done==0, no part 0"


def test_done_with_output_untouched(monkeypatch, tmp_path):
    """has_output jobs keep status/done/audio; nothing moves (byte-untouched)."""
    _isolate(monkeypatch, tmp_path)
    job = _seed("migdone", 2, done=2, status="done", audio=1.0, synth=2.0)
    for i in range(2):
        job.part_path(i).write_bytes(b"fake-mp3-part-%d" % i)
    job.output.write_bytes(b"fake-output-bytes")
    (job.parts_dir / "00002.part").write_bytes(b"stray-beside-output")
    before = {p.name: p.read_bytes() for p in job.dir.rglob("*") if p.is_file()}

    mgr = _load_manager()
    loaded = mgr.get("migdone")
    assert loaded is not None
    assert loaded.status == "done", "status=done with has_output must never change"
    assert loaded.done == 2
    assert loaded.audio_seconds == 1.0
    assert job.output.read_bytes() == b"fake-output-bytes"
    after = {p.name: p.read_bytes() for p in job.dir.rglob("*") if p.is_file()}
    assert after == before, "has_output job tree must be byte-untouched"
    assert not (job.parts_dir / ".quarantine").exists()


def test_corrupt_segments_skipped_not_crashing(monkeypatch, tmp_path):
    """Corrupt segments.json -> Job.load() returns None; loader skips it."""
    import jobs

    isolated = _isolate(monkeypatch, tmp_path)
    good = _seed("miggood", 2, done=1)
    good.part_path(0).write_bytes(b"fake-mp3-part-0")

    bad_dir = isolated / "migbad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "job.json").write_text(
        json.dumps(
            {
                "id": "migbad",
                "name": "migration-migbad",
                "lang": "en",
                "voice": "F1",
                "total_steps": 8,
                "speed": 1.0,
                "status": "error",
                "done": 0,
                "audio_seconds": 0.0,
                "synth_seconds": 0.0,
                "error": "",
                "created": 1.0,
                "use_respelling": True,
                "detected_lang": None,
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "segments.json").write_text("{not valid json", encoding="utf-8")

    assert jobs.Job.load(bad_dir) is None, "corrupt segments must load as None"
    mgr = _load_manager()
    assert mgr.get("migbad") is None, "corrupt job must be skipped, never crash"
    assert mgr.get("miggood") is not None, "valid sibling must still load"


def test_missing_input_txt_loads_fine(monkeypatch, tmp_path):
    """Missing input.txt (true for all 4 real error jobs) never fails a load."""
    import jobs

    _isolate(monkeypatch, tmp_path)
    job = _seed("mignoin", 3, done=0)
    assert not (job.dir / "input.txt").exists()
    assert jobs.Job.load(job.dir) is not None, "Job.load never reads input.txt"

    mgr = _load_manager()
    loaded = mgr.get("mignoin")
    assert loaded is not None
    assert loaded.segments == ["Segment 0 here.", "Segment 1 here.", "Segment 2 here."]


def test_double_load_idempotent(monkeypatch, tmp_path):
    """Second _load_existing moves nothing new; counts and state are stable."""
    _isolate(monkeypatch, tmp_path)
    job = _seed("migstable", 4, done=0, audio=45.0, synth=7.0)
    job.part_path(0).write_bytes(b"fake-mp3-part-0")
    (job.parts_dir / "00001.part").write_bytes(b"stale-part")
    (job.parts_dir / "00002.mp3.tmp").write_bytes(b"stale-tmp")
    (job.dir / "output.building.mp3").write_bytes(b"stale-building")

    mgr = _load_manager()
    first = mgr.get("migstable")
    assert first is not None
    assert _stray_temps(first) == [], "first load must quarantine every stray"
    qdir = first.parts_dir / ".quarantine"
    names_first = sorted(p.name for p in qdir.glob("*.quarantined"))
    assert len(names_first) == 3, names_first

    mgr._load_existing()  # second load: must be a no-op
    second = mgr.get("migstable")
    assert second is not None
    assert _stray_temps(second) == []
    assert sorted(p.name for p in qdir.glob("*.quarantined")) == names_first
    assert second.done == 1, "only the real part 0 counts"
    assert second.audio_seconds == 45.0, "reset needs done==0 and no part 0"
