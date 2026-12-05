# -*- coding: utf-8 -*-
"""Getting model files onto disk - roadmap item 13, `downloads.py`.

Covers `offline()`, `Asset.present()`, `sha256_of`/`free_bytes`, the `fetch()`
state machine (happy path, already-present, offline, resume, a server that
ignores `Range`, checksum failure, disk space, cancel, mid-download network
error), `verify()`, and the `Downloads` registry including a real background
`start()` run.

NO REAL NETWORK ACCESS: every test monkeypatches `downloads._open`, the one
function that opens a URL. A fake that is never supposed to be called simply
raises if invoked, so a regression that adds an unwanted network call fails
the test instead of hanging or hitting the real internet. Nothing here writes
outside `tmp_path`, and `pronunciation.json` / `pronunciation.bak.json` /
`clipboard.json` are never touched.
"""

from __future__ import annotations

import hashlib
import io
import time

import pytest

import downloads
from downloads import (
    Asset, ChecksumError, DownloadError, Downloads, OfflineError, Progress,
    fetch, free_bytes, offline, sha256_of, verify,
)


# --------------------------------------------------------------------------
# shared fakes
# --------------------------------------------------------------------------

class FakeResponse:
    """Stands in for the object `urlopen` returns: a context manager with
    `.read(n)`, `.headers.get(...)` and (optionally) `.status`."""

    def __init__(self, body: bytes, status: int = 200, content_length: bool = True):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body))} if content_length else {}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _never_open(*_a, **_kw):
    raise AssertionError("_open must not be called")


def _asset(tmp_path, name="thing", body=b"", sha=None, size=None, min_size=0, engine=""):
    """Build an Asset whose target lives under tmp_path. Defaults size/sha
    from `body` when not given, so callers only override what they mean to
    test wrong."""
    target = tmp_path / "cache" / f"{name}.bin"
    if sha is None:
        sha = hashlib.sha256(body).hexdigest() if body else ""
    if size is None:
        size = len(body) if body else 0
    return Asset(name=name, url=f"https://example.invalid/{name}", target=target,
                 sha256=sha, size=size, min_size=min_size, engine=engine)


# --------------------------------------------------------------------------
# offline()
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "ON", " 1 "])
def test_offline_true_for_each_accepted_spelling(monkeypatch, value):
    monkeypatch.setenv(downloads.OFFLINE_ENV, value)
    assert offline() is True


@pytest.mark.parametrize("value", ["", "0", "no", "off"])
def test_offline_false_for_each_rejected_spelling(monkeypatch, value):
    monkeypatch.setenv(downloads.OFFLINE_ENV, value)
    assert offline() is False


def test_offline_false_when_env_var_is_unset(monkeypatch):
    monkeypatch.delenv(downloads.OFFLINE_ENV, raising=False)
    assert offline() is False


# --------------------------------------------------------------------------
# Asset.present()
# --------------------------------------------------------------------------

def test_present_is_false_for_a_missing_file(tmp_path):
    a = _asset(tmp_path, name="missing")
    assert a.present() is False


def test_present_is_false_for_an_empty_file(tmp_path):
    a = _asset(tmp_path, name="empty")
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(b"")
    assert a.present() is False


def test_present_is_true_when_size_matches(tmp_path):
    body = b"x" * 100
    a = _asset(tmp_path, name="sized", body=body, size=100)
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(body)
    assert a.present() is True


def test_present_is_false_when_size_does_not_match(tmp_path):
    a = _asset(tmp_path, name="wrongsize", size=999)
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(b"x" * 5)
    assert a.present() is False


def test_present_min_size_floor_rejects_a_short_file(tmp_path):
    a = _asset(tmp_path, name="floor", size=0, min_size=50)
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(b"x" * 10)
    assert a.present() is False


def test_present_min_size_floor_accepts_a_long_enough_file(tmp_path):
    a = _asset(tmp_path, name="floor2", size=0, min_size=50)
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(b"x" * 60)
    assert a.present() is True


def test_present_with_no_size_and_no_min_size_accepts_any_non_empty_file(tmp_path):
    a = _asset(tmp_path, name="unpinned_size", size=0, min_size=0)
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(b"anything")
    assert a.present() is True


def test_part_path_is_the_target_name_with_dot_part_appended(tmp_path):
    a = _asset(tmp_path, name="voice")
    assert a.part == a.target.with_name(a.target.name + ".part")
    assert a.part.parent == a.target.parent


# --------------------------------------------------------------------------
# sha256_of / free_bytes
# --------------------------------------------------------------------------

def test_sha256_of_matches_hashlib_for_a_known_byte_string(tmp_path):
    body = b"the quick brown fox jumps over the lazy dog"
    f = tmp_path / "sample.bin"
    f.write_bytes(body)
    assert sha256_of(f) == hashlib.sha256(body).hexdigest()


def test_free_bytes_walks_up_past_nonexistent_directories(tmp_path):
    # tmp_path itself exists; the requested path is several levels below a
    # directory that has never been created, so free_bytes must climb back
    # up to tmp_path (or above) rather than raising.
    deep = tmp_path / "a" / "b" / "c" / "target.bin"
    assert free_bytes(deep) > 0


# --------------------------------------------------------------------------
# fetch(): happy path
# --------------------------------------------------------------------------

def test_fetch_happy_path_downloads_verifies_and_installs(tmp_path, monkeypatch):
    body = b"model bytes " * 1000
    a = _asset(tmp_path, name="happy", body=body)

    calls = []

    def fake_open(url, offset=0, timeout=60.0):
        calls.append(offset)
        return FakeResponse(body)

    monkeypatch.setattr(downloads, "_open", fake_open)

    seen_states = []
    p = fetch(a, on_progress=lambda prog: seen_states.append(prog.state))

    assert p.state == "done"
    assert not a.part.exists()
    assert a.target.read_bytes() == body
    assert calls == [0]
    assert "downloading" in seen_states


def test_fetch_already_present_never_calls_open(tmp_path, monkeypatch):
    body = b"already here"
    a = _asset(tmp_path, name="present", body=body)
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(body)

    monkeypatch.setattr(downloads, "_open", _never_open)

    p = fetch(a)
    assert p.state == "done"


# --------------------------------------------------------------------------
# fetch(): offline
# --------------------------------------------------------------------------

def test_fetch_offline_with_file_absent_raises_offline_error(tmp_path, monkeypatch):
    a = _asset(tmp_path, name="offline_missing", body=b"x" * 10)
    monkeypatch.setattr(downloads, "_open", _never_open)
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")

    with pytest.raises(OfflineError) as exc_info:
        fetch(a)
    msg = str(exc_info.value)
    assert str(a.target) in msg
    assert downloads.OFFLINE_ENV in msg


def test_fetch_offline_with_file_present_still_succeeds(tmp_path, monkeypatch):
    body = b"already here offline"
    a = _asset(tmp_path, name="offline_present", body=body)
    a.target.parent.mkdir(parents=True)
    a.target.write_bytes(body)

    monkeypatch.setattr(downloads, "_open", _never_open)
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")

    p = fetch(a)
    assert p.state == "done"


# --------------------------------------------------------------------------
# fetch(): resume
# --------------------------------------------------------------------------

def test_fetch_resumes_from_an_existing_part_file(tmp_path, monkeypatch):
    full = b"0123456789" * 50
    have_n = 200
    a = _asset(tmp_path, name="resume", body=full)
    a.part.parent.mkdir(parents=True)
    a.part.write_bytes(full[:have_n])

    def fake_open(url, offset=0, timeout=60.0):
        assert offset == have_n
        return FakeResponse(full[have_n:], status=206)

    monkeypatch.setattr(downloads, "_open", fake_open)

    p = fetch(a)
    assert p.state == "done"
    assert a.target.read_bytes() == full
    assert p.resumed_from == have_n
    assert not a.part.exists()


def test_fetch_restarts_from_zero_when_server_ignores_range(tmp_path, monkeypatch):
    """A server that does not honour Range answers 200 with the whole body.
    Appending the whole body onto what we already had would double it up and
    corrupt the file - this is exactly the case fetch() guards against."""
    full = b"abcdefghij" * 50
    have_n = 200
    a = _asset(tmp_path, name="ignored_range", body=full)
    a.part.parent.mkdir(parents=True)
    a.part.write_bytes(full[:have_n])

    def fake_open(url, offset=0, timeout=60.0):
        assert offset == have_n  # still asked for a resume
        return FakeResponse(full, status=200)  # but got the whole thing back

    monkeypatch.setattr(downloads, "_open", fake_open)

    p = fetch(a)
    assert p.state == "done"
    assert a.target.read_bytes() == full          # not full[:have_n] + full
    assert len(a.target.read_bytes()) == len(full)
    assert p.resumed_from == 0


# --------------------------------------------------------------------------
# fetch(): checksum failure
# --------------------------------------------------------------------------

def test_fetch_checksum_mismatch_keeps_part_and_does_not_install(tmp_path, monkeypatch):
    wrong_body = b"corrupted payload"
    # size=0 (unknown) so the size check does not fire first; only the sha
    # (computed from a different body) is wrong.
    a = _asset(tmp_path, name="badsum", body=b"expected payload", size=0)

    monkeypatch.setattr(downloads, "_open", lambda *a_, **k: FakeResponse(wrong_body))

    with pytest.raises(ChecksumError) as exc_info:
        fetch(a)
    assert "NOT installed" in str(exc_info.value)
    assert not a.target.exists()
    assert a.part.exists()


def test_fetch_size_mismatch_alone_raises_checksum_error(tmp_path, monkeypatch):
    # No sha256 pinned, but size is, and the body will be a different length.
    a = Asset(name="sizeonly", url="https://example.invalid/sizeonly",
              target=tmp_path / "cache" / "sizeonly.bin", sha256="", size=999)

    monkeypatch.setattr(downloads, "_open",
                         lambda url, offset=0, timeout=60.0: FakeResponse(b"too short", content_length=False))

    seen = []
    with pytest.raises(ChecksumError):
        fetch(a, on_progress=lambda prog: seen.append(prog))

    # Mirrors the sha256 branch just below it: a caller polling status()
    # must see "failed", not be left reading "verifying" forever.
    assert seen[-1].state == "failed"
    assert seen[-1].error == "size mismatch"


# --------------------------------------------------------------------------
# unpinned asset: present vs verified
# --------------------------------------------------------------------------

def test_unpinned_asset_downloads_fine_but_verify_reports_unverified(tmp_path, monkeypatch):
    """"present" and "verified" are different claims, which is the whole
    reason both exist: a file with no published checksum can be fully
    downloaded and entirely untrusted at the same time."""
    body = b"no checksum published upstream"
    a = _asset(tmp_path, name="unpinned", body=body, sha="", size=0)

    monkeypatch.setattr(downloads, "_open", lambda *a_, **k: FakeResponse(body))

    p = fetch(a)
    assert p.state == "done"

    rows = verify([a])
    assert rows[0]["present"] is True
    assert rows[0]["pinned"] is False
    assert rows[0]["verified"] is False


# --------------------------------------------------------------------------
# fetch(): disk space
# --------------------------------------------------------------------------

def test_fetch_refuses_to_start_when_disk_space_is_short(tmp_path, monkeypatch):
    a = _asset(tmp_path, name="nospace", body=b"x" * 1000, size=1000)

    monkeypatch.setattr(downloads, "free_bytes", lambda where: 1000)  # far below size + margin
    monkeypatch.setattr(downloads, "_open", _never_open)

    with pytest.raises(DownloadError) as exc_info:
        fetch(a)
    assert "disk space" in str(exc_info.value)


# --------------------------------------------------------------------------
# fetch(): cancel
# --------------------------------------------------------------------------

def test_fetch_cancel_stops_mid_download_and_keeps_part(tmp_path, monkeypatch):
    body = b"y" * (downloads.CHUNK + 10)  # more than one chunk so cancel can bite after block 1
    a = _asset(tmp_path, name="cancelled", body=body)

    monkeypatch.setattr(downloads, "_open", lambda *a_, **k: FakeResponse(body))

    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 1  # let the first block through, then cancel

    with pytest.raises(DownloadError) as exc_info:
        fetch(a, cancel=cancel)
    assert "cancelled" in str(exc_info.value)
    assert not a.target.exists()
    assert a.part.exists()  # kept so a resume is possible


# --------------------------------------------------------------------------
# fetch(): network error mid-download
# --------------------------------------------------------------------------

def test_fetch_wraps_a_mid_download_os_error_and_keeps_part(tmp_path, monkeypatch):
    a = _asset(tmp_path, name="flaky", body=b"z" * 100)

    class FlakyResponse(FakeResponse):
        def __init__(self):
            super().__init__(b"z" * 100)
            self._reads = 0

        def read(self, n=-1):
            self._reads += 1
            if self._reads == 2:
                raise OSError("connection reset")
            return super().read(n)

    monkeypatch.setattr(downloads, "_open", lambda *a_, **k: FlakyResponse())

    with pytest.raises(DownloadError) as exc_info:
        fetch(a)
    assert not isinstance(exc_info.value, ChecksumError)
    assert not isinstance(exc_info.value, OSError)
    assert a.part.exists()


# --------------------------------------------------------------------------
# verify()
# --------------------------------------------------------------------------

def test_verify_reports_flags_for_a_mixed_list_of_assets(tmp_path):
    present_pinned_body = b"pinned and present"
    present_pinned = _asset(tmp_path, name="present_pinned", body=present_pinned_body)
    present_pinned.target.parent.mkdir(parents=True, exist_ok=True)
    present_pinned.target.write_bytes(present_pinned_body)

    present_unpinned = _asset(tmp_path, name="present_unpinned",
                               body=b"present, no checksum", sha="")
    present_unpinned.target.parent.mkdir(parents=True, exist_ok=True)
    present_unpinned.target.write_bytes(b"present, no checksum")

    absent = _asset(tmp_path, name="absent", body=b"never downloaded")

    resumable = _asset(tmp_path, name="resumable", body=b"partial download only")
    resumable.part.parent.mkdir(parents=True, exist_ok=True)
    resumable.part.write_bytes(b"partial")

    # A target whose parent directory does not exist at all must not raise.
    never_created = Asset(name="nodir", url="https://example.invalid/nodir",
                           target=tmp_path / "does" / "not" / "exist" / "f.bin")

    rows = verify([present_pinned, present_unpinned, absent, resumable, never_created])
    by_name = {r["name"]: r for r in rows}

    assert by_name["present_pinned"]["present"] is True
    assert by_name["present_pinned"]["pinned"] is True
    assert by_name["present_pinned"]["verified"] is True

    assert by_name["present_unpinned"]["present"] is True
    assert by_name["present_unpinned"]["pinned"] is False
    assert by_name["present_unpinned"]["verified"] is False

    assert by_name["absent"]["present"] is False
    assert by_name["absent"]["resumable"] is False

    assert by_name["resumable"]["present"] is False
    assert by_name["resumable"]["resumable"] is True

    assert by_name["nodir"]["present"] is False


# --------------------------------------------------------------------------
# Downloads registry
# --------------------------------------------------------------------------

def test_downloads_assets_preserves_registration_order(tmp_path):
    dl = Downloads()
    a1 = _asset(tmp_path, name="first", engine="supertonic")
    a2 = _asset(tmp_path, name="second", engine="piper")
    a3 = _asset(tmp_path, name="third", engine="supertonic")
    dl.register(a1)
    dl.register(a2)
    dl.register(a3)

    assert [a.name for a in dl.assets()] == ["first", "second", "third"]


def test_downloads_assets_filters_by_engine(tmp_path):
    dl = Downloads()
    dl.register(_asset(tmp_path, name="p1", engine="piper"))
    dl.register(_asset(tmp_path, name="s1", engine="supertonic"))
    dl.register(_asset(tmp_path, name="p2", engine="piper"))

    assert [a.name for a in dl.assets("piper")] == ["p1", "p2"]


def test_downloads_register_replaces_rather_than_duplicates(tmp_path):
    dl = Downloads()
    dl.register(_asset(tmp_path, name="dup", engine="piper"))
    dl.register(_asset(tmp_path, name="dup", engine="supertonic"))  # same name, re-registered

    assets = dl.assets()
    assert len(assets) == 1
    assert assets[0].engine == "supertonic"


def test_downloads_start_unknown_name_raises_key_error(tmp_path):
    dl = Downloads()
    dl.register(_asset(tmp_path, name="known"))
    with pytest.raises(KeyError):
        dl.start(["nope"])


def test_downloads_start_while_offline_raises_offline_error(tmp_path, monkeypatch):
    dl = Downloads()
    dl.register(_asset(tmp_path, name="known"))
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")
    with pytest.raises(OfflineError):
        dl.start(["known"])


def test_downloads_status_reports_missing_and_done_correctly(tmp_path):
    dl = Downloads()
    absent = _asset(tmp_path, name="missing_one")
    body = b"already installed"
    present = _asset(tmp_path, name="present_one", body=body)
    present.target.parent.mkdir(parents=True, exist_ok=True)
    present.target.write_bytes(body)

    dl.register(absent)
    dl.register(present)

    rows = {r["name"]: r for r in dl.status()}
    assert rows["missing_one"]["state"] == "missing"
    assert rows["missing_one"]["fraction"] == 0.0
    assert rows["present_one"]["state"] == "done"
    assert rows["present_one"]["fraction"] == 1.0


def _wait_until_idle(dl: Downloads, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while dl.busy():
        if time.monotonic() > deadline:
            raise AssertionError("download thread did not finish within timeout")
        time.sleep(0.02)


def test_downloads_start_runs_fetch_for_each_name_and_reports_touched_engines(tmp_path, monkeypatch):
    dl = Downloads()
    a1 = _asset(tmp_path, name="one", engine="piper")
    a2 = _asset(tmp_path, name="two", engine="supertonic")
    dl.register(a1)
    dl.register(a2)

    seen = []

    def fake_fetch(asset, on_progress=None, cancel=None, timeout=60.0):
        seen.append(asset.name)
        return Progress(asset.name, state="done", done=1, total=1)

    monkeypatch.setattr(downloads, "fetch", fake_fetch)

    finished = {}

    def on_finish(touched):
        finished["touched"] = touched

    dl.start(["one", "two"], on_finish=on_finish)
    _wait_until_idle(dl)

    assert seen == ["one", "two"]
    assert finished["touched"] == {"piper", "supertonic"}


def test_downloads_start_stops_after_first_failure_but_still_calls_on_finish(tmp_path, monkeypatch):
    dl = Downloads()
    a1 = _asset(tmp_path, name="fails", engine="piper")
    a2 = _asset(tmp_path, name="never_attempted", engine="supertonic")
    dl.register(a1)
    dl.register(a2)

    seen = []

    def fake_fetch(asset, on_progress=None, cancel=None, timeout=60.0):
        seen.append(asset.name)
        raise DownloadError("simulated failure")

    monkeypatch.setattr(downloads, "fetch", fake_fetch)

    finished = {}
    dl.start(["fails", "never_attempted"], on_finish=lambda touched: finished.update(touched=touched))
    _wait_until_idle(dl)

    assert seen == ["fails"]  # never_attempted was never tried
    assert finished["touched"] == set()


def test_downloads_start_on_finish_exception_does_not_kill_the_thread(tmp_path, monkeypatch):
    dl = Downloads()
    a1 = _asset(tmp_path, name="ok", engine="piper")
    dl.register(a1)

    def fake_fetch(asset, on_progress=None, cancel=None, timeout=60.0):
        return Progress(asset.name, state="done", done=1, total=1)

    monkeypatch.setattr(downloads, "fetch", fake_fetch)

    def bad_on_finish(_touched):
        raise RuntimeError("a badly written hook")

    dl.start(["ok"], on_finish=bad_on_finish)
    _wait_until_idle(dl)  # must not hang or raise despite the hook blowing up

    assert dl.busy() is False
