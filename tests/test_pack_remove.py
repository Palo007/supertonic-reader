"""Removing a pack: boring on purpose.

Item 17, session A. Four things this must never do, and three of them are
about deletion:

- delete anything outside `downloads.CACHE_ROOT`;
- use `rmtree` or a glob instead of the exact paths in `assets()`;
- run while a download or a job is using that engine;
- **rewrite `clipboard.json`.**

The last one is what makes "remove now, re-add in three months" pleasant
rather than destructive: the user's `voice` and their per-language `voices`
map outlive the files, and `voice_for_lang()`'s stand-in covers the gap in the
meantime. It is checked here byte for byte.
"""

from __future__ import annotations

import hashlib

import pytest

import downloads
import packs

from conftest import ROOT

SETTINGS = ROOT / "clipboard.json"


def _asset(cache, name, engine, size=100):
    return downloads.Asset(name=name, url=f"https://example.invalid/{name}",
                           target=cache / engine / name, sha256="ab" * 32,
                           size=size, engine=engine)


def _registry(*assets):
    reg = downloads.Downloads()
    for a in assets:
        reg.register(a)
    return reg


def _write(asset):
    asset.target.parent.mkdir(parents=True, exist_ok=True)
    asset.target.write_bytes(b"x" * asset.size)
    return asset


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    root.mkdir()
    monkeypatch.setattr(downloads, "CACHE_ROOT", root)
    packs._touched_at.clear()
    return root


@pytest.fixture
def kokoro(cache):
    """An installed two-file pack, plus the registry it lives in."""
    model = _write(_asset(cache, "kokoro-v1.0.onnx", "kokoro", size=300))
    bank = _write(_asset(cache, "voices-v1.0.bin", "kokoro", size=200))
    return _registry(model, bank), [model, bank]


# ----------------------------------------------------------- the happy path ---

def test_remove_deletes_exactly_the_packs_files(kokoro):
    reg, assets = kokoro
    out = packs.remove("kokoro", reg, confirm=True)
    assert out["pack"] == "kokoro"
    assert out["freed_bytes"] == 500
    assert sorted(out["removed"]) == ["kokoro-v1.0.onnx", "voices-v1.0.bin"]
    assert not any(a.target.exists() for a in assets)


def test_remove_leaves_the_directory_standing(kokoro):
    """Never `rmtree`: the folder may hold something no pack claims."""
    reg, assets = kokoro
    stranger = assets[0].target.parent / "notes.txt"
    stranger.write_text("mine", encoding="utf-8")
    packs.remove("kokoro", reg, confirm=True)
    assert assets[0].target.parent.is_dir()
    assert stranger.read_text(encoding="utf-8") == "mine"


def test_remove_takes_the_part_file_with_it(cache):
    """A leftover `.part` is disk a user asked to get back."""
    a = _write(_asset(cache, "kokoro-v1.0.onnx", "kokoro", size=300))
    a.part.write_bytes(b"y" * 40)
    out = packs.remove("kokoro", _registry(a), confirm=True)
    assert out["freed_bytes"] == 340
    assert not a.part.exists()


def test_remove_of_a_half_gone_pack_is_fine(cache):
    model = _write(_asset(cache, "kokoro-v1.0.onnx", "kokoro", size=300))
    bank = _asset(cache, "voices-v1.0.bin", "kokoro", size=200)      # never arrived
    out = packs.remove("kokoro", _registry(model, bank), confirm=True)
    assert out["removed"] == ["kokoro-v1.0.onnx"]
    assert out["freed_bytes"] == 300


def test_remove_twice_is_a_no_op_the_second_time(kokoro):
    reg, _assets = kokoro
    packs.remove("kokoro", reg, confirm=True)
    again = packs.remove("kokoro", reg, confirm=True)
    assert again["removed"] == []
    assert again["freed_bytes"] == 0


def test_remove_rescans_the_engine(kokoro):
    """The voice box rebuilds itself; that part already works."""
    reg, _assets = kokoro
    seen: list[str] = []
    packs.remove("kokoro", reg, confirm=True, rescan=seen.append)
    assert seen == ["kokoro"]


def test_a_broken_rescan_hook_does_not_undo_the_removal(kokoro):
    reg, assets = kokoro

    def boom(_engine):
        raise RuntimeError("nope")

    packs.remove("kokoro", reg, confirm=True, rescan=boom)
    assert not assets[0].target.exists()


def test_removing_a_piper_voice_leaves_the_other_one_alone(cache):
    """One pack per voice means exactly one voice goes."""
    mine = _write(_asset(cache, "sk_SK-lili-medium.onnx", "piper", size=60))
    mine_cfg = _write(_asset(cache, "sk_SK-lili-medium.onnx.json", "piper", size=5))
    theirs = _write(_asset(cache, "en_US-lessac-medium.onnx", "piper", size=60))
    reg = _registry(mine, mine_cfg, theirs)

    packs.remove("piper:sk_SK-lili-medium", reg, confirm=True)
    assert not mine.target.exists() and not mine_cfg.target.exists()
    assert theirs.target.exists()


# ------------------------------------------------------------- the refusals ---

def test_remove_needs_confirm(kokoro):
    reg, assets = kokoro
    with pytest.raises(packs.NeedsConfirm):
        packs.remove("kokoro", reg)
    assert assets[0].target.exists()


def test_remove_refuses_while_a_download_runs(kokoro, monkeypatch):
    reg, assets = kokoro
    monkeypatch.setattr(reg, "busy", lambda: True)
    with pytest.raises(packs.PackBusy):
        packs.remove("kokoro", reg, confirm=True)
    assert assets[0].target.exists()


def test_remove_refuses_while_that_engine_is_speaking(kokoro):
    reg, assets = kokoro
    with pytest.raises(packs.PackBusy):
        packs.remove("kokoro", reg, confirm=True, in_use=lambda e: e == "kokoro")
    assert assets[0].target.exists()


def test_a_job_on_another_engine_does_not_block(kokoro):
    reg, assets = kokoro
    packs.remove("kokoro", reg, confirm=True, in_use=lambda e: e == "piper")
    assert not assets[0].target.exists()


def test_remove_refuses_a_pack_that_ships_with_the_app(cache):
    with pytest.raises(packs.PackError):
        packs.remove("supertonic", _registry(), confirm=True)


def test_remove_raises_for_an_unknown_pack(cache):
    with pytest.raises(packs.UnknownPack):
        packs.remove("nope", _registry(), confirm=True)


# ------------------------------------------------------------- the path guard ---

def test_a_path_outside_the_cache_root_deletes_nothing(cache, tmp_path):
    """This should be impossible, which is exactly why it is checked."""
    outside = tmp_path / "precious.txt"
    outside.write_text("do not touch", encoding="utf-8")
    stray = downloads.Asset("precious.txt", "https://example.invalid/p",
                            outside, "", 12, engine="kokoro")
    good = _write(_asset(cache, "kokoro-v1.0.onnx", "kokoro", size=300))

    with pytest.raises(packs.UnsafePath):
        packs.remove("kokoro", _registry(good, stray), confirm=True)

    assert outside.read_text(encoding="utf-8") == "do not touch"
    assert good.target.exists(), "the guard must run before the first unlink"


def test_a_dot_dot_escape_is_caught(cache, tmp_path):
    outside = tmp_path / "escaped.bin"
    outside.write_bytes(b"still here")
    stray = downloads.Asset("escaped.bin", "https://example.invalid/e",
                            cache / ".." / "escaped.bin", "", 10, engine="kokoro")
    with pytest.raises(packs.UnsafePath):
        packs.remove("kokoro", _registry(stray), confirm=True)
    assert outside.read_bytes() == b"still here"


def _packs_code_only() -> str:
    """`packs.py` with every comment and string literal taken out.

    The prose in this module says "never `rmtree`" in several places, so a
    plain substring search over the file finds the *rule* and calls it a
    violation. Tokenising is the difference between reading the code and
    reading the sentence that describes it.
    """
    import io
    import tokenize

    source = packs.Path(packs.__file__).read_text(encoding="utf-8")
    kept = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            kept.append(tok.string)
    return " ".join(kept)


def test_remove_source_never_uses_rmtree_or_a_glob():
    """The exact paths in `assets()`, and nothing a pattern happened to match."""
    code = _packs_code_only()
    assert "unlink" in code, "the stripper ate the code, so this proves nothing"
    for forbidden in ("rmtree", "glob", "rglob", "shutil"):
        assert forbidden not in code, forbidden


def test_packs_py_never_names_the_settings_file():
    """A removal has no business knowing which voice the user picked."""
    assert "clipboard" not in _packs_code_only()


# ----------------------------------------- settings are never rewritten ---

def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def test_clipboard_json_is_byte_identical_after_a_remove(kokoro):
    """The rule that makes "remove now, re-add later" pleasant.

    Removing a pack must not touch `voice` or `voices`, so installing Kokoro
    again in three months leaves the user's English pick exactly where it was.
    Hashed before and after, on the real file, because a helpful rewrite that
    only reorders keys would still destroy that promise.
    """
    reg, _assets = kokoro
    before = _digest(SETTINGS)
    packs.remove("kokoro", reg, confirm=True)
    assert _digest(SETTINGS) == before


def test_a_refused_remove_does_not_touch_the_settings_either(kokoro):
    reg, _assets = kokoro
    before = _digest(SETTINGS)
    with pytest.raises(packs.NeedsConfirm):
        packs.remove("kokoro", reg)
    assert _digest(SETTINGS) == before


def test_the_last_used_record_outlives_the_files(kokoro):
    """"Last used: 3 months ago" is exactly what you want on a missing pack."""
    reg, _assets = kokoro
    packs.touch("kokoro")
    stamp = packs.usage()["kokoro"]
    packs.remove("kokoro", reg, confirm=True)
    assert packs.usage()["kokoro"] == stamp
    assert packs.get("kokoro", reg).state == packs.MISSING


# ------------------------------------------------------------------- API ---

def test_api_remove_without_confirm_is_400():
    from fastapi.testclient import TestClient

    import app as app_module

    r = TestClient(app_module.app).post("/api/packs/kokoro/remove", json={})
    assert r.status_code == 400
    assert "confirm" in r.text


def test_api_remove_of_an_unknown_pack_is_404():
    from fastapi.testclient import TestClient

    import app as app_module

    r = TestClient(app_module.app).post("/api/packs/nope/remove",
                                        json={"confirm": True})
    assert r.status_code == 404


def test_api_remove_of_a_builtin_pack_is_refused():
    from fastapi.testclient import TestClient

    import app as app_module

    r = TestClient(app_module.app).post("/api/packs/supertonic/remove",
                                        json={"confirm": True})
    assert r.status_code == 400
    assert "nothing to remove" in r.text


def test_api_remove_while_busy_is_409(monkeypatch):
    """A download in flight owns the file it is writing."""
    from fastapi.testclient import TestClient

    import app as app_module

    monkeypatch.setattr(app_module._downloads, "busy", lambda: True)
    r = TestClient(app_module.app).post("/api/packs/kokoro/remove",
                                        json={"confirm": True})
    assert r.status_code == 409


def test_api_remove_while_a_job_runs_is_409(monkeypatch):
    from fastapi.testclient import TestClient

    import app as app_module

    monkeypatch.setattr(app_module, "_engine_in_use", lambda engine: True)
    r = TestClient(app_module.app).post("/api/packs/kokoro/remove",
                                        json={"confirm": True})
    assert r.status_code == 409


def test_engine_in_use_reads_the_running_jobs(monkeypatch):
    import app as app_module

    class FakeManager:
        def list(self):
            return [{"status": "running", "voice": "kokoro:af_heart"},
                    {"status": "done", "voice": "piper:sk_SK-lili-medium"}]

    monkeypatch.setattr(app_module, "_jobs", FakeManager())
    assert app_module._engine_in_use("kokoro") is True
    assert app_module._engine_in_use("piper") is False


def test_engine_in_use_does_not_build_the_job_manager(monkeypatch):
    """Asking "is anything running" must not be the thing that starts one up."""
    import app as app_module

    monkeypatch.setattr(app_module, "_jobs", None)
    monkeypatch.setattr(app_module, "jobs",
                        lambda: pytest.fail("jobs() must not be called"))
    assert app_module._engine_in_use("kokoro") is False
