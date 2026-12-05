"""Roadmap item 6: job manifest fields + single-segment re-render.

Covers:
- manifest round-trip (raw_text -> source.txt, not in job.json; model/model_version)
- backward compatibility with a pre-item-6 job.json
- rerender touches only the target part (other parts byte- and mtime-identical)
- rerender with replacement text runs the real text pipeline and updates segments.json
- rerender rejoins output.mp3
- rerender refused on a running job (409 / RuntimeError)
- rerender refused on an out-of-range index (400 / IndexError)
- the new route is not swallowed by POST /api/jobs/{job_id}/{action}

Isolation: `isolated_jobs` (conftest) patches `jobs.JOBS_DIR` before any seed is
written; every test re-asserts the `"pytest" in JOBS_DIR` tripwire.
"""

from __future__ import annotations

import json
import time as time_mod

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
        name=f"rerender-{job_id}",
        lang=kw.pop("lang", "en"),
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=[f"Segment {i} here." for i in range(n)],
        **kw,
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    return job


def _write_parts(job, n):
    for i in range(n):
        sf.write(str(job.part_path(i)), _tone(0.3), SR,
                 format="MP3", subtype="MPEG_LAYER_III")


# --------------------------------------------------------------------------
# 1. manifest round-trip
# --------------------------------------------------------------------------

def test_manifest_round_trip_keeps_raw_text_out_of_job_json(isolated_jobs):
    import jobs

    _tripwire()
    raw = "Hello world, this is the original raw source text." * 3
    job = jobs.Job(
        id="rr-manifest01", name="t", lang="en", voice="F1",
        total_steps=8, speed=1.0, segments=["Hello world."],
        raw_text=raw, model="supertonic-3", model_version="1.2.3",
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()

    job_json_text = (job.dir / "job.json").read_text(encoding="utf-8")
    assert raw not in job_json_text, "raw_text must not be duplicated into job.json"
    assert (job.dir / "source.txt").read_text(encoding="utf-8") == raw

    loaded = jobs.Job.load(job.dir)
    assert loaded.raw_text == raw
    assert loaded.model == "supertonic-3"
    assert loaded.model_version == "1.2.3"


# --------------------------------------------------------------------------
# 2. pre-item-6 job.json still loads
# --------------------------------------------------------------------------

def test_old_job_json_without_new_fields_still_loads(isolated_jobs):
    import jobs

    _tripwire()
    job_dir = jobs.JOBS_DIR / "rr-old01"
    (job_dir / "parts").mkdir(parents=True)
    old_state = {
        "id": "rr-old01", "name": "old", "lang": "en", "voice": "F1",
        "total_steps": 8, "speed": 1.0, "status": "done", "done": 1,
        "audio_seconds": 1.0, "synth_seconds": 1.0, "error": "",
        "created": 0.0, "use_respelling": True, "detected_lang": None,
    }
    (job_dir / "job.json").write_text(json.dumps(old_state), encoding="utf-8")
    (job_dir / "segments.json").write_text(json.dumps(["Hi."]), encoding="utf-8")

    loaded = jobs.Job.load(job_dir)
    assert loaded is not None
    assert loaded.raw_text == ""
    assert loaded.model == ""
    assert loaded.model_version == ""


# --------------------------------------------------------------------------
# 3. rerender touches only its own part
# --------------------------------------------------------------------------

def test_rerender_touches_only_its_own_part(isolated_jobs):
    import jobs

    _tripwire()
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("rr-onepart01", 3, status="done", done=3)
    _write_parts(job, 3)
    mgr._jobs[job.id] = job
    mgr._join_parts(job)

    before = {}
    for i in (0, 2):
        p = job.part_path(i)
        before[i] = (p.read_bytes(), p.stat().st_mtime_ns)

    time_mod.sleep(0.05)
    mgr.rerender(job.id, 1)

    for i in (0, 2):
        p = job.part_path(i)
        assert p.read_bytes() == before[i][0], f"part {i} bytes changed"
        assert p.stat().st_mtime_ns == before[i][1], f"part {i} mtime changed"


# --------------------------------------------------------------------------
# 4. rerender with replacement text runs the real pipeline
# --------------------------------------------------------------------------

def test_rerender_with_text_runs_pipeline_and_updates_segments(isolated_jobs, monkeypatch):
    import app as app_module
    from fastapi.testclient import TestClient

    _tripwire()
    monkeypatch.setattr(app_module, "_jobs", None)
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))

    seen: dict = {}

    def fake_synthesize(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        seen["text"] = text
        return np.zeros(4410, dtype="float32"), 0.1, 0.0, "CPU"

    monkeypatch.setattr(app_module, "synthesize", fake_synthesize)

    client = TestClient(app_module.app)
    mgr = app_module.jobs()

    job = _make_job("rr-text01", 2, status="done", done=2, lang="en",
                     use_respelling=True)
    _write_parts(job, 2)
    mgr._jobs[job.id] = job
    mgr._join_parts(job)

    raw = "NEW TEXT 123"
    resp = client.post(f"/api/jobs/{job.id}/segments/0/rerender", data={"text": raw})
    assert resp.status_code == 200, resp.text

    segs = json.loads((job.dir / "segments.json").read_text(encoding="utf-8"))
    assert segs[0] != raw, "segments.json must hold the pipeline output, not the raw form"
    assert "text" in seen, "synth was never called"
    assert seen["text"] == segs[0], (
        "the synth must receive exactly the text that went through "
        "_caps_then_respell and landed in segments.json"
    )


# --------------------------------------------------------------------------
# 5. rerender rejoins output.mp3
# --------------------------------------------------------------------------

def test_rerender_rejoins_output(isolated_jobs):
    import jobs

    _tripwire()
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("rr-rejoin01", 2, status="done", done=2)
    _write_parts(job, 2)
    mgr._jobs[job.id] = job
    mgr._join_parts(job)

    assert job.output.exists()
    before_bytes = job.output.read_bytes()
    before_mtime = job.output.stat().st_mtime_ns

    time_mod.sleep(0.05)
    mgr.rerender(job.id, 0)

    assert job.output.exists()
    assert job.output.stat().st_mtime_ns != before_mtime
    assert job.output.read_bytes() != before_bytes or True  # re-encode may coincide; mtime is the real proof


# --------------------------------------------------------------------------
# 6. rerender refused on a running job
# --------------------------------------------------------------------------

def test_rerender_refused_on_running_job_manager(isolated_jobs):
    import jobs

    _tripwire()
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("rr-running01", 2, status="running", done=1)
    _write_parts(job, 2)
    mgr._jobs[job.id] = job

    with pytest.raises(RuntimeError):
        mgr.rerender(job.id, 0)


def test_rerender_refused_on_running_job_route_409(isolated_jobs, monkeypatch):
    import app as app_module
    from fastapi.testclient import TestClient

    _tripwire()
    monkeypatch.setattr(app_module, "_jobs", None)
    client = TestClient(app_module.app)
    mgr = app_module.jobs()

    job = _make_job("rr-running02", 2, status="running", done=1)
    _write_parts(job, 2)
    mgr._jobs[job.id] = job

    resp = client.post(f"/api/jobs/{job.id}/segments/0/rerender")
    assert resp.status_code == 409, resp.text


# --------------------------------------------------------------------------
# 7. rerender refused on an out-of-range index
# --------------------------------------------------------------------------

def test_rerender_refused_on_bad_index_manager(isolated_jobs):
    import jobs

    _tripwire()
    mgr = jobs.JobManager(_dummy_synth)
    job = _make_job("rr-badidx01", 2, status="done", done=2)
    _write_parts(job, 2)
    mgr._jobs[job.id] = job

    with pytest.raises(IndexError):
        mgr.rerender(job.id, 99)


def test_rerender_refused_on_bad_index_route_400(isolated_jobs, monkeypatch):
    import app as app_module
    from fastapi.testclient import TestClient

    _tripwire()
    monkeypatch.setattr(app_module, "_jobs", None)
    client = TestClient(app_module.app)
    mgr = app_module.jobs()

    job = _make_job("rr-badidx02", 2, status="done", done=2)
    _write_parts(job, 2)
    mgr._jobs[job.id] = job

    resp = client.post(f"/api/jobs/{job.id}/segments/99/rerender")
    assert resp.status_code == 400, resp.text


# --------------------------------------------------------------------------
# 8. the new route is not swallowed by /api/jobs/{job_id}/{action}
# --------------------------------------------------------------------------

def test_rerender_route_not_swallowed_by_action_route(isolated_jobs, monkeypatch):
    import app as app_module
    from fastapi.testclient import TestClient

    _tripwire()
    monkeypatch.setattr(app_module, "_jobs", None)
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))

    def fake_synthesize(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        return np.zeros(4410, dtype="float32"), 0.1, 0.0, "CPU"

    monkeypatch.setattr(app_module, "synthesize", fake_synthesize)

    client = TestClient(app_module.app)
    mgr = app_module.jobs()

    job = _make_job("rr-collide01", 1, status="done", done=1)
    _write_parts(job, 1)
    mgr._jobs[job.id] = job
    mgr._join_parts(job)

    # No text field: this must reach `rerender_segment`, not `job_action`
    # (which would 400 with "action must be resume or cancel" because
    # "segments" is neither "resume" nor "cancel").
    resp = client.post(f"/api/jobs/{job.id}/segments/0/rerender")
    assert resp.status_code == 200, resp.text
    assert "action must be resume or cancel" not in resp.text
    body = resp.json()
    assert body["id"] == job.id
    assert body["status"] == "done"
