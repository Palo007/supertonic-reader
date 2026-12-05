# -*- coding: utf-8 -*-
"""Look for the ffmpeg this PC already has, before offering a download.

Asking somebody to fetch 76 MB of a thing they installed last year is the
rudest outcome this feature could produce, and PATH alone does not find it: a
`winget install` writes a shim the app's own process may never have inherited,
and Chocolatey, Scoop and a hand-unzipped `C:\\ffmpeg` are all ordinary.

Two rules, and both are about restraint:

- it is a short fixed list, never a disk scan;
- it never reaches into another application's private copy - borrowing the
  ffmpeg inside a video editor works until that editor updates, and then the
  fault is ours.
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path

import pytest

import app as app_module
import ffmpeg_setup


@pytest.fixture(autouse=True)
def _forget():
    app_module._FFMPEG_PROBE = None
    yield
    app_module._FFMPEG_PROBE = None


def _exe(where: Path) -> Path:
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_bytes(b"MZ")
    return where


def _nothing_installed(monkeypatch, tmp_path):
    """A PC with no ffmpeg anywhere the app knows to look."""
    monkeypatch.setattr(app_module, "_FFMPEG_BUNDLED", tmp_path / "none" / "ffmpeg.exe")
    monkeypatch.setattr(ffmpeg_setup, "EXE", tmp_path / "cache" / "ffmpeg.exe")
    monkeypatch.setattr(app_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(app_module, "_ffmpeg_known_places", list)


# ------------------------------------------------------------------ the list

def test_a_pc_with_nothing_offers_no_candidates(monkeypatch, tmp_path):
    _nothing_installed(monkeypatch, tmp_path)
    assert app_module._ffmpeg_candidates() == []
    assert app_module._resolve_ffmpeg() == "ffmpeg"


def test_a_copy_off_PATH_is_still_found(monkeypatch, tmp_path):
    """The whole point. `winget install ffmpeg` writes a shim this process
    may never see on PATH, and the reader has ffmpeg all the same."""
    _nothing_installed(monkeypatch, tmp_path)
    winget = _exe(tmp_path / "WinGet" / "Links" / "ffmpeg.exe")
    monkeypatch.setattr(app_module, "_ffmpeg_known_places", lambda: [winget])
    assert app_module._ffmpeg_candidates() == [str(winget)]


def test_only_paths_that_exist_are_offered(monkeypatch, tmp_path):
    """The probe must never spawn a process for a name that is not there."""
    _nothing_installed(monkeypatch, tmp_path)
    real = _exe(tmp_path / "choco" / "ffmpeg.exe")
    monkeypatch.setattr(app_module, "_ffmpeg_known_places",
                        lambda: [tmp_path / "ghost" / "ffmpeg.exe", real])
    assert app_module._ffmpeg_candidates() == [str(real)]


def test_the_order_is_bundled_then_ours_then_PATH_then_the_rest(monkeypatch, tmp_path):
    bundled = _exe(tmp_path / "app" / "bin" / "ffmpeg.exe")
    ours = _exe(tmp_path / "cache" / "ffmpeg" / "bin" / "ffmpeg.exe")
    on_path = _exe(tmp_path / "path" / "ffmpeg.exe")
    known = _exe(tmp_path / "choco" / "ffmpeg.exe")
    monkeypatch.setattr(app_module, "_FFMPEG_BUNDLED", bundled)
    monkeypatch.setattr(ffmpeg_setup, "EXE", ours)
    monkeypatch.setattr(app_module.shutil, "which", lambda name: str(on_path))
    monkeypatch.setattr(app_module, "_ffmpeg_known_places", lambda: [known])
    assert app_module._ffmpeg_candidates() == [str(bundled), str(ours),
                                               str(on_path), str(known)]


def test_one_copy_in_two_places_is_listed_once(monkeypatch, tmp_path):
    """PATH often IS the winget shim; probing it twice buys nothing.

    And the two spellings differ: `shutil.which` answers `ffmpeg.EXE` for the
    shim this list names `ffmpeg.exe`. Windows does not care, so neither does
    the de-duplication.
    """
    _nothing_installed(monkeypatch, tmp_path)
    shim = _exe(tmp_path / "WinGet" / "Links" / "ffmpeg.exe")
    loud = shim.with_name("ffmpeg.EXE")
    monkeypatch.setattr(app_module.shutil, "which", lambda name: str(loud))
    monkeypatch.setattr(app_module, "_ffmpeg_known_places", lambda: [shim])
    assert app_module._ffmpeg_candidates() == [str(loud)]


def test_the_known_places_are_a_list_not_a_search():
    """A program that rummages through a disk for a filename has overstepped."""
    import inspect
    src = inspect.getsource(app_module._ffmpeg_known_places)
    assert "rglob" not in src
    assert "os.walk" not in src
    # One bounded glob is allowed: winget buries the real binary under a
    # version folder, and there is no other way to name it.
    assert src.count(".glob(") <= 1


def test_the_usual_windows_installers_are_covered(monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\x\AppData\Local")
    monkeypatch.setenv("ProgramData", r"C:\ProgramData")
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    spots = " ".join(str(p).lower() for p in app_module._ffmpeg_known_places())
    for installer in ("winget", "chocolatey", "scoop", "c:\\ffmpeg"):
        assert installer in spots


# ------------------------------------------------------------- probing them

def test_a_broken_copy_no_longer_hides_a_working_one(monkeypatch, tmp_path):
    """The fault this replaces: a dead ffmpeg on PATH made the app offer a
    download to somebody whose PC could already do 3.0x."""
    _nothing_installed(monkeypatch, tmp_path)
    dead = _exe(tmp_path / "dead" / "ffmpeg.exe")
    good = _exe(tmp_path / "good" / "ffmpeg.exe")
    monkeypatch.setattr(app_module.shutil, "which", lambda name: str(dead))
    monkeypatch.setattr(app_module, "_ffmpeg_known_places", lambda: [good])

    def run(cmd, **kw):
        if cmd[0] == str(dead):
            raise OSError(1114, "A DLL initialization routine failed")
        return types.SimpleNamespace(returncode=0, stdout=b"ffmpeg 8\nlibavcodec 61",
                                     stderr=b"")

    monkeypatch.setattr(subprocess, "run", run)
    status = app_module.ffmpeg_status(refresh=True)
    assert status["available"] is True
    assert status["path"] == str(good)
    assert app_module._FFMPEG == str(good)


def test_it_stops_at_the_first_that_works(monkeypatch, tmp_path):
    """Four copies of ffmpeg should cost one process launch, not four."""
    _nothing_installed(monkeypatch, tmp_path)
    spots = [_exe(tmp_path / str(i) / "ffmpeg.exe") for i in range(4)]
    monkeypatch.setattr(app_module, "_ffmpeg_known_places", lambda: spots)
    calls = []

    def run(cmd, **kw):
        calls.append(cmd[0])
        return types.SimpleNamespace(returncode=0, stdout=b"libavcodec", stderr=b"")

    monkeypatch.setattr(subprocess, "run", run)
    app_module.ffmpeg_status(refresh=True)
    assert calls == [str(spots[0])]


def test_a_present_but_broken_copy_beats_a_missing_one_in_the_message(monkeypatch, tmp_path):
    """"avcodec is missing" is actionable. "not found" is not."""
    _nothing_installed(monkeypatch, tmp_path)
    dead = _exe(tmp_path / "dead" / "ffmpeg.exe")
    monkeypatch.setattr(app_module, "_ffmpeg_known_places",
                        lambda: [tmp_path / "ghost" / "ffmpeg.exe", dead])

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=3221225781, stdout=b"", stderr=b""))
    status = app_module.ffmpeg_status(refresh=True)
    assert status["available"] is False
    assert status["reason"] == "will-not-start"
    assert "avcodec" in status["detail"]


def test_nothing_anywhere_reads_as_not_found(monkeypatch, tmp_path):
    _nothing_installed(monkeypatch, tmp_path)
    status = app_module.ffmpeg_status(refresh=True)
    assert status["available"] is False
    assert status["reason"] == "not-found"
    assert status["hint"].strip()


def test_a_working_pc_is_never_offered_the_download(monkeypatch, tmp_path):
    """The answer to "what if they already have it": nothing is offered."""
    _nothing_installed(monkeypatch, tmp_path)
    good = _exe(tmp_path / "good" / "ffmpeg.exe")
    monkeypatch.setattr(app_module, "_ffmpeg_known_places", lambda: [good])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout=b"ffmpeg 8\nlibavcodec 61", stderr=b""))
    app_module.ffmpeg_status(refresh=True)
    payload = app_module._ffmpeg_payload()
    assert payload["ffmpeg"]["available"] is True
    assert {e["id"]: e["speed_cap"] for e in payload["engines"]}["supertonic"] == 3.0
