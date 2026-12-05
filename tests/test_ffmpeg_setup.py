# -*- coding: utf-8 -*-
"""Fetching ffmpeg from inside the app.

The speed cap above this is only half a feature: a ceiling nobody can lift is
the worse half of the fault it replaces. `ffmpeg_setup.install()` is the lift,
and it borrows `downloads.py` for the download so it inherits resume, sha256,
the disk-space check and offline mode for free.

What is pinned here is everything it does NOT get for free: a version-pinned
URL that matches the installer's own copy, a GPL build refused by running it
rather than by reading its filename, an archive unpacked without trusting its
member names, and ffmpeg.exe written last so a half-install never looks whole.
"""

from __future__ import annotations

import io
import re
import subprocess
import types
import zipfile
from pathlib import Path

import pytest

import downloads
import ffmpeg_setup

HERE = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------ the pinned URL

def test_the_url_is_pinned_to_an_immutable_tag():
    """`latest` is rebuilt daily, so `latest` plus a sha256 fails every day."""
    assert "/autobuild-" in ffmpeg_setup.URL
    assert "/latest/" not in ffmpeg_setup.URL
    assert ffmpeg_setup.URL.endswith(".zip")


def test_the_build_is_the_lgpl_shared_one():
    assert "win64-lgpl-shared" in ffmpeg_setup.URL


def test_the_installer_script_names_the_same_build():
    """Two copies of a pinned URL that could drift are worse than one.

    `installer/fetch-ffmpeg.ps1` runs at setup time, before the app exists;
    this module runs afterwards. They must fetch the same bytes.
    """
    ps1 = (HERE / "installer" / "fetch-ffmpeg.ps1").read_text(encoding="utf-8")
    url = re.search(r'^\$URL\s*=\s*"([^"]+)"', ps1, re.M)
    sha = re.search(r'^\$SHA\s*=\s*"([0-9A-Fa-f]{64})"', ps1, re.M)
    assert url and sha, "the script no longer declares $URL and $SHA"
    assert url.group(1) == ffmpeg_setup.URL
    assert sha.group(1).lower() == ffmpeg_setup.SHA256.lower()


def test_the_build_script_names_the_same_build_too():
    """There is a THIRD copy, and it was not covered.

    `installer/build.ps1 -BundleFfmpeg` puts ffmpeg INSIDE the installer
    instead of letting setup fetch it, so it pins its own URL and sha256. It
    is the copy nobody looks at - the flag is off by default - which is
    exactly why it is the one that would drift unnoticed and ship a different
    binary from the one this module verifies.
    """
    build = (HERE / "installer" / "build.ps1").read_text(encoding="utf-8")
    url = re.search(r'^\$FfmpegUrl\s*=\s*"([^"]+)"', build, re.M)
    sha = re.search(r'^\$FfmpegSha\s*=\s*"([0-9A-Fa-f]{64})"', build, re.M)
    assert url and sha, "build.ps1 no longer declares $FfmpegUrl and $FfmpegSha"
    assert url.group(1) == ffmpeg_setup.URL
    assert sha.group(1).lower() == ffmpeg_setup.SHA256.lower()


def test_the_checksum_is_pinned_and_lowercase():
    assert len(ffmpeg_setup.SHA256) == 64
    assert ffmpeg_setup.SHA256 == ffmpeg_setup.SHA256.lower()


def test_the_asset_carries_the_checksum_and_the_size():
    a = ffmpeg_setup.asset()
    assert a.sha256 == ffmpeg_setup.SHA256
    assert a.size == ffmpeg_setup.ZIP_BYTES > 0
    assert a.target == ffmpeg_setup.ZIP


def test_it_installs_into_the_shared_cache_not_the_checkout():
    """A git checkout must never grow a 147 MB untracked folder."""
    assert downloads.CACHE_ROOT in ffmpeg_setup.EXE.parents
    assert HERE not in ffmpeg_setup.EXE.parents


# ------------------------------------------------------------ the licence gate

def _answers(version: str, filters: str = "atempo\nvolume\n"):
    def run(cmd, **kw):
        text = filters if "-filters" in cmd else version
        return types.SimpleNamespace(returncode=0, stdout=text.encode("utf-8"))
    return run


def test_a_gpl_build_is_refused(monkeypatch):
    """The source here is Apache-2.0. A GPL ffmpeg beside it is the thing
    this check exists to stop, and the release page's word is not evidence."""
    monkeypatch.setattr(subprocess, "run",
                        _answers("configuration: --enable-gpl --enable-shared"))
    with pytest.raises(ffmpeg_setup.InstallError, match="GPL"):
        ffmpeg_setup._licence_ok(Path("ffmpeg.exe"))


def test_a_nonfree_build_is_refused(monkeypatch):
    monkeypatch.setattr(subprocess, "run",
                        _answers("configuration: --enable-nonfree"))
    with pytest.raises(ffmpeg_setup.InstallError, match="non-free"):
        ffmpeg_setup._licence_ok(Path("ffmpeg.exe"))


def test_a_build_without_atempo_is_refused(monkeypatch):
    """atempo is the only reason to install it at all."""
    monkeypatch.setattr(subprocess, "run",
                        _answers("configuration: --enable-shared", filters="volume\n"))
    with pytest.raises(ffmpeg_setup.InstallError, match="atempo"):
        ffmpeg_setup._licence_ok(Path("ffmpeg.exe"))


def test_an_lgpl_build_with_atempo_passes(monkeypatch):
    monkeypatch.setattr(subprocess, "run",
                        _answers("configuration: --enable-shared --enable-version3"))
    ffmpeg_setup._licence_ok(Path("ffmpeg.exe"))       # raises nothing


def test_a_binary_that_will_not_start_is_reported_not_swallowed(monkeypatch):
    def boom(*a, **k):
        raise OSError(1114, "A DLL initialization routine failed")

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(ffmpeg_setup.InstallError, match="will not start"):
        ffmpeg_setup._licence_ok(Path("ffmpeg.exe"))


def test_a_binary_that_hangs_is_reported_not_left_uncaught(monkeypatch):
    """A build that starts but never exits raises TimeoutExpired, not
    OSError - install()'s documented "all one family" contract needs that
    caught too, the same way a binary that will not start at all is."""
    def hangs(*a, **k):
        raise subprocess.TimeoutExpired(cmd=["ffmpeg.exe", "-version"], timeout=60)

    monkeypatch.setattr(subprocess, "run", hangs)
    with pytest.raises(ffmpeg_setup.InstallError, match="will not start"):
        ffmpeg_setup._licence_ok(Path("ffmpeg.exe"))


# ----------------------------------------------------------- unpacking a zip

def _zip(tmp_path: Path, members: dict) -> Path:
    path = tmp_path / "ffmpeg.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _good_members() -> dict:
    return {
        "ffmpeg-n9/bin/ffmpeg.exe": b"MZ exe",
        "ffmpeg-n9/bin/avcodec-62.dll": b"dll",
        "ffmpeg-n9/bin/ffplay.exe": b"18 MB of nothing we run",
        "ffmpeg-n9/bin/ffprobe.exe": b"never called",
        "ffmpeg-n9/LICENSE.txt": b"LGPL v2.1",
        "ffmpeg-n9/doc/ffmpeg.html": b"docs",
    }


def test_only_the_binary_and_its_libraries_are_taken(tmp_path):
    src = _zip(tmp_path, _good_members())
    out = ffmpeg_setup._unpack(src, tmp_path / "x")
    names = sorted(p.name for p in out.iterdir())
    assert names == ["avcodec-62.dll", "ffmpeg.exe"]


def test_the_licence_travels_with_it(tmp_path):
    src = _zip(tmp_path, _good_members())
    ffmpeg_setup._unpack(src, tmp_path / "x")
    assert (tmp_path / "x" / "LICENSE.txt").read_bytes() == b"LGPL v2.1"


def test_an_archive_with_no_licence_is_refused(tmp_path):
    """LGPL is the whole reason this build and not another one."""
    members = _good_members()
    del members["ffmpeg-n9/LICENSE.txt"]
    with pytest.raises(ffmpeg_setup.InstallError, match="LICENSE"):
        ffmpeg_setup._unpack(_zip(tmp_path, members), tmp_path / "x")


def test_an_archive_with_no_ffmpeg_is_refused(tmp_path):
    members = _good_members()
    del members["ffmpeg-n9/bin/ffmpeg.exe"]
    with pytest.raises(ffmpeg_setup.InstallError, match="bin/ffmpeg.exe"):
        ffmpeg_setup._unpack(_zip(tmp_path, members), tmp_path / "x")


def test_a_member_that_climbs_out_of_the_folder_never_lands(tmp_path):
    """A zip is untrusted input; a climbing name is the oldest trick there is.

    Two nets, and the first one catches it: only `<top>/bin/<leaf>` and
    `<top>/LICENSE*` are taken at all, and a climbing name is neither shape.
    The `resolve()` check is the second net, for a name that keeps the shape
    and still points somewhere else.
    """
    members = _good_members()
    members["ffmpeg-n9/bin/../../../escaped.dll"] = b"nope"
    out = ffmpeg_setup._unpack(_zip(tmp_path, members), tmp_path / "x")
    assert sorted(f.name for f in out.iterdir()) == ["avcodec-62.dll", "ffmpeg.exe"]
    assert not (tmp_path / "escaped.dll").exists()
    assert not (tmp_path.parent / "escaped.dll").exists()


def test_the_second_net_is_still_there(tmp_path):
    """It must not rot away unnoticed behind the shape filter."""
    import inspect
    src = inspect.getsource(ffmpeg_setup._unpack)
    assert "resolve()" in src and "unsafe path" in src


# ------------------------------------------------------------- install order

def test_install_writes_the_exe_last(tmp_path, monkeypatch):
    """`installed()` tests for the exe, so it must appear only once the
    libraries it loads are already beside it. The failure this prevents is
    exactly the one the whole feature exists to explain: an ffmpeg.exe that
    is present and will not start."""
    home = tmp_path / "cache" / "ffmpeg"
    monkeypatch.setattr(ffmpeg_setup, "HOME", home)
    monkeypatch.setattr(ffmpeg_setup, "BIN", home / "bin")
    monkeypatch.setattr(ffmpeg_setup, "EXE", home / "bin" / "ffmpeg.exe")
    monkeypatch.setattr(ffmpeg_setup, "ZIP", home / "ffmpeg.zip")
    monkeypatch.setattr(ffmpeg_setup, "LICENCE", home / "ffmpeg-LICENSE.txt")
    home.mkdir(parents=True)
    _zip(home, _good_members()).replace(home / "ffmpeg.zip")

    monkeypatch.setattr(downloads, "fetch", lambda *a, **k: None)
    monkeypatch.setattr(ffmpeg_setup.downloads, "fetch", lambda *a, **k: None)
    monkeypatch.setattr(ffmpeg_setup, "_licence_ok", lambda exe: None)

    order = []
    real = ffmpeg_setup.shutil.copyfile

    def watched(src, dst):
        order.append(Path(dst).name)
        return real(src, dst)

    monkeypatch.setattr(ffmpeg_setup.shutil, "copyfile", watched)
    out = ffmpeg_setup.install()
    assert out == home / "bin" / "ffmpeg.exe"
    assert out.exists()
    assert order.index("avcodec-62.dll") < order.index("ffmpeg.exe")


def test_the_spent_archive_is_deleted(tmp_path, monkeypatch):
    home = tmp_path / "cache" / "ffmpeg"
    monkeypatch.setattr(ffmpeg_setup, "HOME", home)
    monkeypatch.setattr(ffmpeg_setup, "BIN", home / "bin")
    monkeypatch.setattr(ffmpeg_setup, "EXE", home / "bin" / "ffmpeg.exe")
    monkeypatch.setattr(ffmpeg_setup, "ZIP", home / "ffmpeg.zip")
    monkeypatch.setattr(ffmpeg_setup, "LICENCE", home / "ffmpeg-LICENSE.txt")
    home.mkdir(parents=True)
    _zip(home, _good_members()).replace(home / "ffmpeg.zip")
    monkeypatch.setattr(ffmpeg_setup.downloads, "fetch", lambda *a, **k: None)
    monkeypatch.setattr(ffmpeg_setup, "_licence_ok", lambda exe: None)

    ffmpeg_setup.install()
    assert not (home / "ffmpeg.zip").exists()
    assert (home / "ffmpeg-LICENSE.txt").exists()


def test_an_install_already_here_costs_nothing(tmp_path, monkeypatch):
    home = tmp_path / "cache" / "ffmpeg"
    (home / "bin").mkdir(parents=True)
    (home / "bin" / "ffmpeg.exe").write_bytes(b"MZ")
    monkeypatch.setattr(ffmpeg_setup, "EXE", home / "bin" / "ffmpeg.exe")

    def never(*a, **k):
        raise AssertionError("it fetched a file it already had")

    monkeypatch.setattr(ffmpeg_setup.downloads, "fetch", never)
    assert ffmpeg_setup.install() == home / "bin" / "ffmpeg.exe"


def test_offline_refuses_before_a_byte_moves(tmp_path, monkeypatch):
    monkeypatch.setattr(ffmpeg_setup, "EXE", tmp_path / "nothing" / "ffmpeg.exe")
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")
    with pytest.raises(downloads.OfflineError):
        ffmpeg_setup.install()


def test_can_download_says_no_while_offline(monkeypatch):
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")
    assert ffmpeg_setup.can_download() is False
