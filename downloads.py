# -*- coding: utf-8 -*-
"""Getting model files onto the disk, once. Roadmap item 13.

Everything an engine needs that is too big to ship: Piper's 63 MB voices,
Kokoro's 325 MB model. The rules are the ones a desktop app actually needs,
and each exists because of a specific way this goes wrong:

**Resumable.** A 325 MB download on a bad connection fails at 80%, and
starting again from zero is how people give up. Progress is kept in a
`.part` file next to the target and continued with an HTTP `Range` request.

**Checksummed.** A resumed download is exactly the case where a corrupt file
is plausible, and a corrupt ONNX file fails much later, inside the model
loader, with a message about protobuf. A `sha256` is checked before the
`.part` is put in place, so a bad file never becomes the real one.

**Version-pinned.** The URL and the checksum live together in one `Asset`.
Bumping a model means bumping its engine's `version` too, because that string
is in the audio cache key — new weights are new audio, and clips made by the
old ones must not be served for the new.

**Space-checked first.** Filling the system disk is a much worse failure than
refusing to start, and Windows gives no warning until it happens.

**Offline by choice.** `SUPERTONIC_OFFLINE=1` makes every download raise
`OfflineError` instead of touching the network. That is the difference
between an app that works on a train and one that hangs on it.

Nothing here imports an engine, and no engine imports this. The wiring is in
`app.py`, the same way `jobs.py` is kept at arm's length.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

CACHE_ROOT = Path.home() / ".cache" / "supertonic3"

#: Read every time rather than at import, so a test - or a user - can turn it
#: on for one call without restarting the app.
OFFLINE_ENV = "SUPERTONIC_OFFLINE"

CHUNK = 1 << 20             # 1 MiB; big enough that progress is not chatty
#: Refuse to start unless the free space is the download plus this much. A
#: disk with exactly enough room is a disk that is about to have none.
SPACE_MARGIN = 200 * 1024 * 1024


class DownloadError(RuntimeError):
    """A download could not be finished. The message says what to do next."""


class OfflineError(DownloadError):
    """Offline mode is on and the file is not already here."""


class ChecksumError(DownloadError):
    """What arrived is not what was expected. The `.part` is kept for study."""


def offline() -> bool:
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Asset:
    """One file to fetch, and how to know it arrived intact.

    `sha256` empty means "not pinned yet". That is allowed and it is honest -
    upstream does not publish a checksum for every file - but it is recorded
    as a real state rather than hidden, so `verify()` can say which files are
    only trusted by their size.
    """

    name: str
    url: str
    target: Path
    sha256: str = ""
    size: int = 0               # expected bytes, 0 = unknown
    min_size: int = 0           # a floor that catches a truncated file
    engine: str = ""
    notes: str = ""

    def present(self) -> bool:
        """True when the file is here and passes the cheap checks."""
        try:
            actual = self.target.stat().st_size
        except OSError:
            return False
        if self.size and actual != self.size:
            return False
        if self.min_size and actual < self.min_size:
            return False
        return actual > 0

    @property
    def part(self) -> Path:
        return self.target.with_name(self.target.name + ".part")


@dataclass
class Progress:
    """What a download is doing, for a UI that wants to show a bar."""

    asset: str
    done: int = 0
    total: int = 0
    resumed_from: int = 0
    state: str = "waiting"      # waiting | downloading | verifying | done | failed
    error: str = ""
    started: float = field(default_factory=time.time)

    @property
    def fraction(self) -> float:
        return min(self.done / self.total, 1.0) if self.total else 0.0


def sha256_of(path: Path, chunk: int = CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def free_bytes(where: Path) -> int:
    """Free space on the volume that will hold `where`.

    Walks up to the first directory that exists, because the target's own
    parent is usually the thing we are about to create.
    """
    probe = where if where.is_dir() else where.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _open(url: str, offset: int = 0, timeout: float = 60.0):
    from urllib.request import Request, urlopen

    headers = {"User-Agent": "supertonic3-local-tts"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urlopen(Request(url, headers=headers), timeout=timeout)


def fetch(asset: Asset, on_progress: Callable[[Progress], None] | None = None,
          cancel: Callable[[], bool] | None = None,
          timeout: float = 60.0) -> Progress:
    """Get one asset onto the disk. Safe to call when it is already there.

    Returns a finished `Progress`; raises `DownloadError` (or a subclass) if
    it could not. Nothing partial ever appears at `asset.target`: the bytes
    land in a `.part`, are checked, and only then replace the target.
    """
    p = Progress(asset.name, total=asset.size)

    if asset.present():
        p.state, p.done, p.total = "done", asset.target.stat().st_size, asset.target.stat().st_size
        if on_progress:
            on_progress(p)
        return p

    if offline():
        p.state, p.error = "failed", "offline"
        if on_progress:
            on_progress(p)
        raise OfflineError(
            f"{asset.name} is not downloaded and {OFFLINE_ENV} is set. "
            f"Unset it, or put the file at {asset.target}.")

    asset.target.parent.mkdir(parents=True, exist_ok=True)

    have = asset.part.stat().st_size if asset.part.exists() else 0
    need = max(asset.size - have, 0) if asset.size else 0
    if need:
        spare = free_bytes(asset.target)
        if spare < need + SPACE_MARGIN:
            p.state, p.error = "failed", "no space"
            if on_progress:
                on_progress(p)
            raise DownloadError(
                f"not enough disk space for {asset.name}: need "
                f"{(need + SPACE_MARGIN) / 1e6:.0f} MB free, have {spare / 1e6:.0f} MB")

    p.resumed_from = have
    p.done = have
    p.state = "downloading"
    if on_progress:
        on_progress(p)

    mode = "ab" if have else "wb"
    try:
        with _open(asset.url, have, timeout) as r:
            # A server that ignores Range answers 200 and sends the whole file.
            # Appending to what we already had would corrupt it, so start over.
            if have and getattr(r, "status", 200) != 206:
                have, mode, p.resumed_from, p.done = 0, "wb", 0, 0
            if not p.total:
                length = r.headers.get("Content-Length")
                if length:
                    p.total = int(length) + have

            with open(asset.part, mode) as f:
                while True:
                    if cancel is not None and cancel():
                        p.state, p.error = "failed", "cancelled"
                        if on_progress:
                            on_progress(p)
                        raise DownloadError(f"{asset.name} download cancelled")
                    block = r.read(CHUNK)
                    if not block:
                        break
                    f.write(block)
                    p.done += len(block)
                    if on_progress:
                        on_progress(p)
    except DownloadError:
        raise
    except Exception as exc:
        p.state, p.error = "failed", str(exc)
        if on_progress:
            on_progress(p)
        # The .part is deliberately left behind: it is what the next attempt
        # resumes from, which is the whole point of writing to one.
        raise DownloadError(f"{asset.name} download failed: {exc}") from exc

    p.state = "verifying"
    if on_progress:
        on_progress(p)

    got = asset.part.stat().st_size
    if asset.size and got != asset.size:
        p.state, p.error = "failed", "size mismatch"
        if on_progress:
            on_progress(p)
        raise ChecksumError(
            f"{asset.name} is {got} bytes, expected {asset.size}; "
            f"the partial file is kept at {asset.part}")
    if asset.sha256:
        digest = sha256_of(asset.part)
        if digest.lower() != asset.sha256.lower():
            p.state, p.error = "failed", "checksum"
            if on_progress:
                on_progress(p)
            raise ChecksumError(
                f"{asset.name} failed its checksum (got {digest[:16]}..., "
                f"expected {asset.sha256[:16]}...); the file is kept at "
                f"{asset.part} and was NOT installed")

    asset.part.replace(asset.target)
    p.state = "done"
    if on_progress:
        on_progress(p)
    return p


def verify(assets: Iterable[Asset]) -> list[dict]:
    """What is installed, and how sure we are. Never downloads, never raises.

    Item 12's voice browser reads this: "installed" is not the same claim as
    "installed and checksummed", and a voice trusted only by its size should
    say so rather than imply more.
    """
    out: list[dict] = []
    for a in assets:
        row = {"name": a.name, "engine": a.engine, "target": str(a.target),
               "present": a.present(), "pinned": bool(a.sha256),
               "verified": False, "bytes": 0, "resumable": a.part.exists()}
        try:
            row["bytes"] = a.target.stat().st_size
        except OSError:
            pass
        if row["present"] and a.sha256:
            try:
                row["verified"] = sha256_of(a.target).lower() == a.sha256.lower()
            except OSError:
                row["verified"] = False
        out.append(row)
    return out


class Downloads:
    """A registry of assets plus one background download at a time.

    One at a time on purpose: these are large files on a home connection, and
    two of them racing makes both slower and the progress bars useless.
    """

    def __init__(self):
        self._assets: dict[str, Asset] = {}
        self._order: list[str] = []
        self._progress: dict[str, Progress] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()

    def register(self, asset: Asset) -> None:
        with self._lock:
            if asset.name not in self._assets:
                self._order.append(asset.name)
            self._assets[asset.name] = asset

    def assets(self, engine: str = "") -> list[Asset]:
        with self._lock:
            items = [self._assets[n] for n in self._order]
        return [a for a in items if not engine or a.engine == engine]

    def status(self, engine: str = "") -> list[dict]:
        rows = verify(self.assets(engine))
        with self._lock:
            for row in rows:
                p = self._progress.get(row["name"])
                if p is not None:
                    row.update(state=p.state, done=p.done, total=p.total,
                               fraction=round(p.fraction, 4), error=p.error)
                else:
                    row.update(state="done" if row["present"] else "missing",
                               done=row["bytes"], total=row["bytes"],
                               fraction=1.0 if row["present"] else 0.0, error="")
        return rows

    def busy(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def start(self, names: list[str],
              on_finish: Callable[[set[str]], None] | None = None) -> None:
        """Download these in the background. Raises if one is already running.

        `on_finish` is handed the set of engine ids whose files changed, once
        the run ends either way. That is how an engine learns to rescan: a
        voice that was not installed when the app started is installed now,
        and nothing else would tell it.
        """
        missing = [n for n in names if n not in self._assets]
        if missing:
            raise KeyError(f"unknown asset(s): {', '.join(missing)}")
        if self.busy():
            raise RuntimeError("a download is already running")
        if offline():
            raise OfflineError(
                f"{OFFLINE_ENV} is set; nothing will be downloaded until it is unset")

        self._cancel.clear()
        with self._lock:
            for n in names:
                self._progress[n] = Progress(n, state="waiting")

        def run():
            touched: set[str] = set()
            try:
                for n in names:
                    asset = self._assets[n]
                    try:
                        fetch(asset, self._note, self._cancel.is_set)
                        if asset.engine:
                            touched.add(asset.engine)
                    except DownloadError as exc:
                        print(f"[download] {exc}", flush=True)
                        break           # a failure usually means the next fails too
            finally:
                if on_finish is not None:
                    try:
                        on_finish(touched)
                    except Exception as exc:      # a bad hook must not kill the run
                        print(f"[download] rescan hook failed: {exc}", flush=True)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        """Ask the running download to stop. Its `.part` is kept for resume."""
        self._cancel.set()

    def _note(self, p: Progress) -> None:
        with self._lock:
            self._progress[p.asset] = p
