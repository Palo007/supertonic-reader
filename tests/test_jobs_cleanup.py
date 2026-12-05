"""Task 9: backend manual cleanup endpoint POST /api/jobs/cleanup.

Failing-first: before the route exists, POST /api/jobs/cleanup falls into
`GET /api/jobs/{job_id}` shadow territory and returns 404. After the route
is added (before the `{job_id}` GET), the same calls return 200.

Delete predicate: `status in ("error","paused","pausing","cancelled") and
not has_output` — the `done` count is irrelevant (covers eb4c: done 48 with
0 parts). `has_output==True` jobs are never deleted. running/queued/done
are never touched. Manual-only: explicit POST, no startup hook.

Isolation: `monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path/"jobs")` plus a
reset `app._jobs` singleton; the real `jobs/` dir is never touched.
"""

from __future__ import annotations


def _make_client(monkeypatch, tmp_path):
    import jobs
    import app as app_module

    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs, "JOBS_DIR", isolated)
    # Reset the jobs() singleton so the fresh manager loads from isolated dir.
    monkeypatch.setattr(app_module, "_jobs", None)

    from fastapi.testclient import TestClient

    client = TestClient(app_module.app)
    mgr = app_module.jobs()
    return client, mgr


def _seed(mgr, job_id, status, done=0, segments=2, with_output=False):
    import jobs

    job = jobs.Job(
        id=job_id,
        name=f"cleanup-{job_id}",
        lang="en",
        voice="F1",
        total_steps=8,
        speed=1.0,
        segments=[f"Segment {i} here." for i in range(segments)],
        status=status,
        done=done,
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    if with_output:
        job.output.write_bytes(b"fake-mp3-bytes")
    mgr._jobs[job.id] = job
    return job


def test_cleanup_deletes_only_error(monkeypatch, tmp_path):
    """Seed 2 error + 1 done-with-output; errors deleted, done kept."""
    client, mgr = _make_client(monkeypatch, tmp_path)
    # eb4c shape: error with done=48 and 0 parts on disk.
    _seed(mgr, "err-48", "error", done=48, segments=50)
    _seed(mgr, "err-plain", "error")
    _seed(mgr, "done-ok", "done", done=2, segments=2, with_output=True)

    r = client.post("/api/jobs/cleanup")
    assert r.status_code == 200, r.text
    body = r.json()
    assert sorted(body["deleted"]) == ["err-48", "err-plain"]
    assert "done-ok" in body["kept"]

    listed = {j["id"] for j in client.get("/api/jobs").json()["jobs"]}
    assert "err-48" not in listed and "err-plain" not in listed
    assert "done-ok" in listed

    # Idempotent: no error jobs left -> empty deleted + kept list, 200 never 500.
    r2 = client.post("/api/jobs/cleanup")
    assert r2.status_code == 200, r2.text
    assert r2.json()["deleted"] == []
    assert "done-ok" in r2.json()["kept"]


def test_cleanup_keeps_running_queued_and_output(monkeypatch, tmp_path):
    """running/queued/done-with-output/error-with-output are never deleted."""
    client, mgr = _make_client(monkeypatch, tmp_path)
    _seed(mgr, "run-1", "running")
    _seed(mgr, "q-1", "queued")
    _seed(mgr, "done-out", "done", done=1, segments=1, with_output=True)
    _seed(mgr, "err-out", "error", with_output=True)
    _seed(mgr, "paused-1", "paused")
    _seed(mgr, "cancelled-1", "cancelled")

    r = client.post("/api/jobs/cleanup")
    assert r.status_code == 200, r.text
    body = r.json()
    assert sorted(body["deleted"]) == ["cancelled-1", "paused-1"]
    for keep in ("run-1", "q-1", "done-out", "err-out"):
        assert keep in body["kept"], body
