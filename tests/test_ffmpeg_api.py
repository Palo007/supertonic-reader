# -*- coding: utf-8 -*-
"""The three routes that lift the speed cap without a restart.

`/api/ffmpeg` says what is wrong and what this machine can do about it,
`/api/ffmpeg/install` does it in the background, `/api/ffmpeg/recheck` asks
again. Every refusal is a 409 with a reason: an install that silently did
nothing would look exactly like one that is still running, and the reader
would be back to a cap that seems permanent.
"""

from __future__ import annotations

import subprocess
import types

import pytest
from fastapi.testclient import TestClient

import app as app_module
import downloads
import ffmpeg_setup


def _broken(*a, **k):
    return types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"")


def _working(*a, **k):
    return types.SimpleNamespace(
        returncode=0, stdout=b"ffmpeg version 8\nlibavcodec 61", stderr=b"")


@pytest.fixture(autouse=True)
def _clean():
    app_module._FFMPEG_PROBE = None
    app_module._ffmpeg_job.update(state="idle", done=0, total=0, error="",
                                  fraction=0.0)
    app_module._ffmpeg_thread = None
    yield
    app_module._FFMPEG_PROBE = None
    app_module._ffmpeg_thread = None


@pytest.fixture
def client():
    return TestClient(app_module.app)


def test_the_state_route_says_what_can_be_done_about_it(client, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _broken)
    d = client.get("/api/ffmpeg").json()
    assert d["ffmpeg"]["available"] is False
    assert d["download_mb"] == ffmpeg_setup.size_mb()
    assert {e["id"]: e["speed_cap"] for e in d["engines"]}["supertonic"] == 1.5
    assert "can_download" in d and "install" in d


def test_a_working_ffmpeg_offers_nothing_to_install(client, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _working)
    d = client.get("/api/ffmpeg").json()
    assert d["ffmpeg"]["available"] is True
    assert {e["id"]: e["speed_cap"] for e in d["engines"]}["supertonic"] == 3.0


def test_the_hint_offers_the_download_when_it_is_possible(monkeypatch):
    """The weakest repair is one that only names a thing to go and do."""
    monkeypatch.delenv(downloads.OFFLINE_ENV, raising=False)
    monkeypatch.setattr(ffmpeg_setup, "can_download", lambda: True)
    assert "Download ffmpeg" in app_module._ffmpeg_hint()


def test_the_hint_says_so_when_offline_rather_than_offering(monkeypatch):
    monkeypatch.setattr(ffmpeg_setup, "can_download", lambda: False)
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")
    hint = app_module._ffmpeg_hint()
    assert downloads.OFFLINE_ENV in hint
    assert "Download ffmpeg" not in hint


def test_install_is_refused_while_offline(client, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _broken)
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")
    res = client.post("/api/ffmpeg/install")
    assert res.status_code == 409
    assert downloads.OFFLINE_ENV in res.json()["detail"]


def test_install_is_refused_while_a_model_is_downloading(client, monkeypatch):
    """One large download at a time - the rule `downloads.py` already keeps.

    Two on a home connection make both slower and both bars meaningless.
    """
    monkeypatch.setattr(subprocess, "run", _broken)
    monkeypatch.setattr(app_module._downloads, "busy", lambda: True)
    res = client.post("/api/ffmpeg/install")
    assert res.status_code == 409
    assert "model download" in res.json()["detail"]


def test_install_is_refused_when_ffmpeg_already_works(client, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _working)
    res = client.post("/api/ffmpeg/install")
    assert res.status_code == 409
    assert "already works" in res.json()["detail"]


def test_install_runs_in_the_background_and_lifts_the_cap(client, monkeypatch):
    """The probe is the verdict, not the copy."""
    monkeypatch.setattr(subprocess, "run", _broken)
    calls = []

    def fake_install(on_progress=None, cancel=None, force=False):
        calls.append(True)
        # what the real one does last: the binary now works
        monkeypatch.setattr(subprocess, "run", _working)
        return ffmpeg_setup.EXE

    monkeypatch.setattr(ffmpeg_setup, "install", fake_install)
    res = client.post("/api/ffmpeg/install")
    assert res.status_code == 200
    app_module._ffmpeg_thread.join(timeout=10)
    assert calls == [True]
    assert app_module._ffmpeg_job_state()["state"] == "done"
    assert app_module.ffmpeg_status()["available"] is True


def test_a_failed_install_leaves_a_sentence_not_a_silence(client, monkeypatch):
    monkeypatch.setattr(subprocess, "run", _broken)

    def boom(on_progress=None, cancel=None, force=False):
        raise downloads.ChecksumError("what arrived is not what was expected")

    monkeypatch.setattr(ffmpeg_setup, "install", boom)
    client.post("/api/ffmpeg/install")
    app_module._ffmpeg_thread.join(timeout=10)
    job = app_module._ffmpeg_job_state()
    assert job["state"] == "failed"
    assert "not what was expected" in job["error"]
    # and the cap is exactly where it was
    assert app_module.speed_range_for(
        app_module.engines.get("supertonic").capabilities)[1] == 1.5


def test_an_install_that_finishes_and_still_will_not_run_is_a_failure(client, monkeypatch):
    """Copying files is not the claim being made. Running is."""
    monkeypatch.setattr(subprocess, "run", _broken)
    monkeypatch.setattr(ffmpeg_setup, "install",
                        lambda on_progress=None, cancel=None, force=False: ffmpeg_setup.EXE)
    client.post("/api/ffmpeg/install")
    app_module._ffmpeg_thread.join(timeout=10)
    assert app_module._ffmpeg_job_state()["state"] == "failed"


def test_a_second_install_is_refused_while_one_runs(client, monkeypatch):
    import threading
    monkeypatch.setattr(subprocess, "run", _broken)
    release = threading.Event()

    def slow(on_progress=None, cancel=None, force=False):
        release.wait(timeout=10)
        return ffmpeg_setup.EXE

    monkeypatch.setattr(ffmpeg_setup, "install", slow)
    try:
        assert client.post("/api/ffmpeg/install").status_code == 200
        assert client.post("/api/ffmpeg/install").status_code == 409
    finally:
        release.set()
        app_module._ffmpeg_thread.join(timeout=10)


def test_the_downloaded_copy_is_found_before_PATH(monkeypatch, tmp_path):
    """A PATH copy that will not start is exactly why one was downloaded."""
    exe = tmp_path / "bin" / "ffmpeg.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(ffmpeg_setup, "EXE", exe)
    monkeypatch.setattr(app_module, "_FFMPEG_BUNDLED", tmp_path / "nothing.exe")
    assert app_module._resolve_ffmpeg() == str(exe)


def test_a_bundled_copy_still_wins(monkeypatch, tmp_path):
    """It is the binary this build was tested against."""
    bundled = tmp_path / "app" / "bin" / "ffmpeg.exe"
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"MZ")
    fetched = tmp_path / "cache" / "ffmpeg.exe"
    fetched.parent.mkdir(parents=True)
    fetched.write_bytes(b"MZ")
    monkeypatch.setattr(app_module, "_FFMPEG_BUNDLED", bundled)
    monkeypatch.setattr(ffmpeg_setup, "EXE", fetched)
    assert app_module._resolve_ffmpeg() == str(bundled)


def test_the_jobs_lane_finds_the_downloaded_copy_too(monkeypatch, tmp_path):
    """`jobs.py` runs ffmpeg for its MP3 fallback and never imports `app`."""
    import jobs
    exe = tmp_path / "bin" / "ffmpeg.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(ffmpeg_setup, "EXE", exe)
    monkeypatch.setattr(jobs, "__file__", str(tmp_path / "nowhere" / "jobs.py"))
    assert jobs._resolve_ffmpeg() == str(exe)
