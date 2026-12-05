# -*- coding: utf-8 -*-
"""Fetch the one LGPL ffmpeg build this app uses, from inside the app.

Speed above an engine's own `model_speed_limit` is an ffmpeg `atempo` pass
(`app._faster`), so without ffmpeg the slider stops at 1.5x for Supertonic and
Kokoro and at 1.0x for Piper. `app.speed_range_for()` now says so out loud
instead of quietly delivering less than it promised - and a ceiling nobody can
lift is the worse half of that same fault. This module is the lift.

Why it is not part of the installer, and why it is 73 MB for a 0.5 MB exe:
`ffmpeg.exe` cannot run without its codec libraries, and `avcodec` alone is
86 MB unpacked. That is also exactly what "avcodec is missing" looks like from
the outside - an ffmpeg.exe on disk that will not start.

It reuses `downloads.py` for the download half, so it inherits every rule
already written there: a `.part` plus a `Range` request, so a broken
connection resumes; sha256 checked before anything is installed; disk space
checked before it starts; and `SUPERTONIC_OFFLINE=1` refuses to touch the
network at all. Three rules are its own:

- **The URL is pinned to an immutable `autobuild-*` tag, never `latest`.**
  BtbN rebuilds `latest` daily, so `latest` plus a sha256 is a check that
  fails every day. `installer/fetch-ffmpeg.ps1` holds the same three
  constants for the installer's own copy of this job, and
  `tests/test_ffmpeg_setup.py` pins that the two agree - two copies of a
  pinned URL that could drift would be worse than one.
- **A GPL build is refused, and the refusal is measured.** It runs the
  downloaded binary and reads the answer, because a filename with "lgpl" in
  it is a hope and not a proof. This repo's source is Apache-2.0; an ffmpeg
  built `--enable-gpl` beside it is the thing this check exists to stop.
- **Nothing half-installed is ever left looking installed.** The DLLs are
  copied first and `ffmpeg.exe` last, so the file everything tests for only
  appears once the libraries it needs are already there.

It installs into the shared cache, not into the app folder. That is where
`downloads.py` already puts ~1.7 GB of models, so the dev copy and the
installed copy share one download, an uninstall leaves it alone, and a git
checkout never grows a 147 MB untracked folder. A packaged build's own
`<app>\bin\ffmpeg.exe` still wins: it is the binary that build was tested
against.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Callable

import downloads

# Pinned to an immutable autobuild tag. To move it: pick a newer `autobuild-*`
# release from github.com/BtbN/FFmpeg-Builds, take the `win64-lgpl-shared`
# asset, and update all four lines here AND the three in
# installer/fetch-ffmpeg.ps1 - a test compares them.
URL = ("https://github.com/BtbN/FFmpeg-Builds/releases/download/"
       "autobuild-2026-09-18-13-22/"
       "ffmpeg-n9.0.1-84-g946fcce07b-win64-lgpl-shared-9.0.zip")
SHA256 = "a2a50423b631cb51e91c2668c16a4807197c50d1f5fc56dd4516ca188a0d731f"
ZIP_BYTES = 76394708
#: What the unpacked bin/ folder needs, measured. Checked before unpacking,
#: because a download that succeeds and then fills the disk is a worse outcome
#: than one that never started.
INSTALL_BYTES = 160 * 1024 * 1024

HOME = downloads.CACHE_ROOT / "ffmpeg"
BIN = HOME / "bin"
EXE = BIN / "ffmpeg.exe"
ZIP = HOME / "ffmpeg-win64-lgpl-shared.zip"
LICENCE = HOME / "ffmpeg-LICENSE.txt"

#: Its own name, so a progress row can be told apart from a model's.
ASSET_NAME = "ffmpeg-win64-lgpl-shared"

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class InstallError(downloads.DownloadError):
    """The bytes arrived but could not be turned into a working ffmpeg."""


def asset() -> downloads.Asset:
    """The zip, as one `downloads.Asset`."""
    return downloads.Asset(
        name=ASSET_NAME, url=URL, target=ZIP, sha256=SHA256, size=ZIP_BYTES,
        engine="ffmpeg",
        notes="LGPL ffmpeg build; only `atempo` (speed above the model's own "
              "limit) needs it.",
    )


def installed() -> Path | None:
    """The ffmpeg this module installed, or None. Never runs it."""
    return EXE if EXE.exists() else None


def _licence_ok(exe: Path) -> None:
    """Run it and read the answer. Raises `InstallError` on anything but LGPL.

    A filename containing "lgpl" proves nothing, and neither does the release
    page: only the build's own `--enable-*` list does.
    """
    def ask(*args: str) -> str:
        try:
            done = subprocess.run([str(exe), "-hide_banner", *args],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=60, creationflags=_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise InstallError(
                f"the downloaded ffmpeg will not start ({exc}). Nothing was "
                f"installed.") from exc
        return (done.stdout or b"").decode("utf-8", "replace")

    version = ask("-version")
    if "--enable-gpl" in version:
        raise InstallError("that build is GPL (--enable-gpl). Refusing to install it.")
    if "--enable-nonfree" in version:
        raise InstallError("that build is non-free (--enable-nonfree). Refusing to install it.")
    if "atempo" not in ask("-filters"):
        raise InstallError("that build has no atempo filter, which is the only "
                           "reason to install it.")


def _unpack(zip_path: Path, into: Path) -> Path:
    """Extract just `<top>/bin/*` and the licence. Returns the bin folder.

    Only what this app runs: `ffplay.exe` is 18 MB and `ffprobe.exe` is never
    called, so both stay in the archive. Every member is resolved against the
    destination before it is written - a zip is untrusted input, and a member
    named `..\\..\\something` is the oldest trick there is.
    """
    into.mkdir(parents=True, exist_ok=True)
    root = into.resolve()
    bin_dir = into / "bin"
    bin_dir.mkdir(exist_ok=True)
    licence_src: Path | None = None
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            # <top>/bin/<file>, or <top>/LICENSE.txt
            if len(parts) == 3 and parts[1] == "bin":
                leaf = parts[2]
                if leaf != "ffmpeg.exe" and not leaf.lower().endswith(".dll"):
                    continue
                dest = bin_dir / leaf
            elif len(parts) == 2 and parts[1].upper().startswith("LICENSE"):
                dest = into / "LICENSE.txt"
            else:
                continue
            if not str(dest.resolve()).startswith(str(root)):
                raise InstallError(f"the archive holds an unsafe path: {info.filename}")
            with zf.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            if dest.name == "LICENSE.txt":
                licence_src = dest
    if not (bin_dir / "ffmpeg.exe").exists():
        raise InstallError("the archive has no bin/ffmpeg.exe.")
    if licence_src is None:
        # Its licence has to travel with it. LGPL is the whole reason this
        # build and not another one, so shipping it without its terms would
        # undo the choice.
        raise InstallError("the archive carries no LICENSE file.")
    return bin_dir


def install(on_progress: Callable[[downloads.Progress], None] | None = None,
            cancel: Callable[[], bool] | None = None,
            force: bool = False) -> Path:
    """Download, check and install ffmpeg. Returns the path to `ffmpeg.exe`.

    Raises `downloads.OfflineError`, `downloads.ChecksumError`,
    `downloads.DownloadError` or `InstallError` - all one family, so a caller
    catches `downloads.DownloadError` and reports `str(exc)` verbatim.
    """
    if not force and installed() is not None:
        return EXE

    downloads.fetch(asset(), on_progress, cancel)
    if cancel is not None and cancel():
        raise downloads.DownloadError("cancelled before installing")

    spare = downloads.free_bytes(HOME)
    if spare < INSTALL_BYTES:
        raise InstallError(
            f"not enough disk space to unpack ffmpeg: need "
            f"{INSTALL_BYTES / 1e6:.0f} MB free, have {spare / 1e6:.0f} MB. "
            f"The download is kept, so freeing space and trying again is cheap.")

    staging = Path(tempfile.mkdtemp(prefix="supertonic-ffmpeg-", dir=str(HOME)))
    try:
        unpacked = _unpack(ZIP, staging)
        _licence_ok(unpacked / "ffmpeg.exe")

        BIN.mkdir(parents=True, exist_ok=True)
        # The DLLs first and ffmpeg.exe LAST. `installed()` and every probe
        # test for the exe, so a run that dies half way through leaves
        # "not installed" rather than "installed and will not start" - which
        # is the very state this whole feature exists to explain.
        for dll in sorted(unpacked.glob("*.dll")):
            shutil.copyfile(dll, BIN / dll.name)
        shutil.copyfile(unpacked / "ffmpeg.exe", EXE)
        licence = staging / "LICENSE.txt"
        if licence.exists():
            shutil.copyfile(licence, LICENCE)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # 73 MB of archive is worth nothing once it is unpacked and verified, and
    # a cache full of spent installers is its own small betrayal.
    try:
        ZIP.unlink()
    except OSError:
        pass
    return EXE


def remove() -> bool:
    """Delete the installed copy. Only the one this module put there."""
    if not HOME.exists():
        return False
    shutil.rmtree(HOME, ignore_errors=True)
    return not EXE.exists()


def size_mb() -> int:
    """What the reader is being asked to download, for the button's label."""
    return round(ZIP_BYTES / 1e6)


def can_download() -> bool:
    """False when offline mode would refuse it anyway."""
    return not downloads.offline() and os.name == "nt"
