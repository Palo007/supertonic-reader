"""Packs: the grouping, the state, and the last-used record.

Item 17, session A. `packs.py` is a *view over* `downloads.py`, so every test
here builds its own tiny `Downloads` registry over a tmp cache directory. That
is not only isolation: it is the point. A pack must be describable, and its
state must be readable, without ever touching the real cache — and without
hashing anything, because the Voices tab draws this on every visit.

`tests/test_pack_remove.py` covers the delete side.
"""

from __future__ import annotations

import json

import pytest

import downloads
import packs


# ----------------------------------------------------------------- setup ---

def _asset(cache, name, engine, size=100, sha="ab" * 32):
    return downloads.Asset(name=name, url=f"https://example.invalid/{name}",
                           target=cache / engine / name, sha256=sha, size=size,
                           engine=engine)


def _registry(*assets):
    reg = downloads.Downloads()
    for a in assets:
        reg.register(a)
    return reg


def _write(asset, size=None):
    asset.target.parent.mkdir(parents=True, exist_ok=True)
    asset.target.write_bytes(b"x" * (asset.size if size is None else size))
    return asset


def _piper_trio(cache, voice):
    return [
        _asset(cache, f"{voice}.onnx", "piper", size=600),
        _asset(cache, f"{voice}.onnx.json", "piper", size=50),
        downloads.Asset(f"{voice}.MODEL_CARD", "https://example.invalid/card",
                        cache / "piper" / f"{voice}.MODEL_CARD",
                        "", 0, min_size=1, engine="piper"),
    ]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A throwaway CACHE_ROOT. Nothing here may reach the real one."""
    root = tmp_path / "cache"
    root.mkdir()
    monkeypatch.setattr(downloads, "CACHE_ROOT", root)
    packs._touched_at.clear()
    return root


# -------------------------------------------------------------- grouping ---

def test_piper_is_one_pack_per_voice(cache):
    reg = _registry(*_piper_trio(cache, "sk_SK-lili-medium"),
                    *_piper_trio(cache, "en_US-lessac-medium"))
    ids = [p.id for p in packs.build(reg) if p.engine == "piper"]
    assert ids == ["piper:sk_SK-lili-medium", "piper:en_US-lessac-medium"]


def test_a_piper_pack_holds_all_three_of_its_files(cache):
    reg = _registry(*_piper_trio(cache, "sk_SK-lili-medium"))
    pack = packs.get("piper:sk_SK-lili-medium", reg)
    assert sorted(pack.asset_names) == [
        "sk_SK-lili-medium.MODEL_CARD",
        "sk_SK-lili-medium.onnx",
        "sk_SK-lili-medium.onnx.json",
    ]


def test_the_onnx_json_does_not_become_its_own_pack(cache):
    """`.onnx.json` must be stripped before `.onnx`, or the voice splits in two."""
    assert packs._piper_voice_of("sk_SK-lili-medium.onnx.json") == "sk_SK-lili-medium"
    assert packs._piper_voice_of("sk_SK-lili-medium.onnx") == "sk_SK-lili-medium"
    assert packs._piper_voice_of("sk_SK-lili-medium.MODEL_CARD") == "sk_SK-lili-medium"


def test_kokoro_is_one_pack_for_both_its_files(cache):
    """54 voices live inside one bank; pretending they are separable would lie."""
    reg = _registry(_asset(cache, "kokoro-v1.0.onnx", "kokoro", size=300),
                    _asset(cache, "voices-v1.0.bin", "kokoro", size=200))
    kok = [p for p in packs.build(reg) if p.engine == "kokoro"]
    assert len(kok) == 1
    assert kok[0].id == "kokoro"
    assert len(kok[0].asset_names) == 2


def test_the_aligner_is_a_pack_with_no_voices(cache):
    reg = _registry(_asset(cache, "aligner.onnx", "aligner", size=7))
    pack = packs.get("aligner", reg)
    assert pack.kind == "engine"
    assert pack.voice_count == 0
    assert pack.voice_ids == ()


def test_supertonic_is_a_pack_that_cannot_be_removed(cache):
    """It ships with the app, so there is no file of its own to delete."""
    pack = packs.get("supertonic", _registry())
    assert pack.removable is False
    assert pack.state == packs.INSTALLED
    assert pack.asset_names == ()


def test_a_registry_with_nothing_in_it_still_has_the_builtins(cache):
    assert [p.id for p in packs.build(_registry())] == ["supertonic"]


# ----------------------------------------------------------------- state ---

def test_state_is_missing_when_no_file_is_here(cache):
    reg = _registry(*_piper_trio(cache, "de_DE-thorsten-medium"))
    assert packs.get("piper:de_DE-thorsten-medium", reg).state == packs.MISSING


def test_state_is_installed_when_every_file_is_here(cache):
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    for a in trio:
        _write(a, size=a.size or 40)
    assert packs.get("piper:sk_SK-lili-medium", _registry(*trio)).state == packs.INSTALLED


def test_state_is_partial_when_only_some_of_it_is_here(cache):
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    _write(trio[0])
    assert packs.get("piper:sk_SK-lili-medium", _registry(*trio)).state == packs.PARTIAL


def test_a_part_file_alone_is_partial_not_missing(cache):
    """A resumable download is halfway in, and "Repair" is the honest button."""
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    trio[0].part.parent.mkdir(parents=True, exist_ok=True)
    trio[0].part.write_bytes(b"half")
    assert packs.get("piper:sk_SK-lili-medium", _registry(*trio)).state == packs.PARTIAL


def test_bytes_on_disk_counts_the_part_file_too(cache):
    """It is what a removal frees, so it has to include what is really there."""
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    _write(trio[0])
    trio[1].part.write_bytes(b"y" * 9)
    pack = packs.get("piper:sk_SK-lili-medium", _registry(*trio))
    assert pack.bytes_on_disk == 600 + 9


def test_bytes_total_is_the_pinned_size_not_the_disk_size(cache):
    reg = _registry(*_piper_trio(cache, "sk_SK-lili-medium"))
    pack = packs.get("piper:sk_SK-lili-medium", reg)
    assert pack.bytes_total == 650        # 600 + 50; the MODEL_CARD is unpinned
    assert pack.bytes_on_disk == 0


# --------------------------------------------------------- no stray I/O ---

def test_build_hashes_nothing(cache, monkeypatch):
    """`/api/models` is the place that checksums. This one draws a page."""
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    for a in trio:
        _write(a, size=a.size or 40)

    def boom(*_a, **_k):
        raise AssertionError("build() must not hash anything")

    monkeypatch.setattr(downloads, "sha256_of", boom)
    assert packs.build(_registry(*trio))


def test_build_touches_nothing_outside_the_cache_directory(cache, monkeypatch):
    """Every path it stats must live under CACHE_ROOT — it is a disk read, not a scan."""
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    _write(trio[0])
    seen: list[str] = []
    real_stat = downloads.Path.stat

    def watched(self, *a, **k):
        seen.append(str(self))
        return real_stat(self, *a, **k)

    monkeypatch.setattr(downloads.Path, "stat", watched)
    packs.build(_registry(*trio))
    assert seen, "the watcher saw nothing, so this proves nothing"
    root = str(cache.resolve())
    strays = [p for p in seen if not str(downloads.Path(p).resolve()).startswith(root)]
    assert strays == [], strays


# `packs.py` never naming `clipboard.json`, and never reaching for `rmtree`
# or a glob, are checked in `tests/test_pack_remove.py` — they are claims
# about the delete side, and that is where the byte-identical settings test
# lives too.


# ------------------------------------------------------------ last used ---

def test_last_used_is_empty_when_nothing_was_ever_played(cache):
    """A brand new install has no history and must not look broken."""
    assert packs.usage() == {}
    assert packs.get("supertonic", _registry()).last_used == ""


def test_touch_writes_the_timestamp_and_build_reads_it_back(cache):
    reg = _registry(_asset(cache, "kokoro-v1.0.onnx", "kokoro"))
    assert packs.touch("kokoro") is True
    assert packs.get("kokoro", reg).last_used.startswith("20")


def test_touch_is_throttled_so_a_sentence_does_not_rewrite_the_file(cache):
    """`synthesize()` calls it once per sentence; a json rewrite each time is silly."""
    assert packs.touch("kokoro") is True
    assert packs.touch("kokoro") is False
    assert packs.touch("kokoro", force=True) is True


def test_touch_keeps_the_other_packs(cache):
    packs.touch("kokoro")
    packs.touch("piper:sk_SK-lili-medium")
    assert set(packs.usage()) == {"kokoro", "piper:sk_SK-lili-medium"}


def test_touch_survives_a_broken_usage_file(cache):
    packs.usage_path().write_text("{not json", encoding="utf-8")
    assert packs.usage() == {}
    assert packs.touch("kokoro") is True
    assert "kokoro" in packs.usage()


def test_touch_never_raises_when_the_cache_cannot_be_written(cache, monkeypatch):
    """The timestamp is a convenience; the audio is the product."""
    def boom(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr(packs.Path, "write_text", boom)
    assert packs.touch("kokoro") is False


def test_pack_id_for_matches_what_build_produced(cache):
    """The hot path uses the rule, not the list; the two must not drift."""
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    reg = _registry(*trio, _asset(cache, "kokoro-v1.0.onnx", "kokoro"))
    built = {p.id for p in packs.build(reg)}
    assert packs.pack_id_for("piper", "sk_SK-lili-medium") in built
    assert packs.pack_id_for("kokoro", "af_heart") in built
    assert packs.pack_id_for("supertonic", "F1") in built


# ----------------------------------------------- which pack owns a voice ---

def test_pack_for_voice_finds_a_piper_voice_that_is_not_installed(cache):
    """Piper knows its voice ids from the asset names, files or no files."""
    reg = _registry(*_piper_trio(cache, "de_DE-thorsten-medium"))
    pack = packs.pack_for_voice("piper:de_DE-thorsten-medium", packs.build(reg))
    assert pack is not None and pack.state == packs.MISSING


def test_pack_for_voice_falls_back_to_the_engine_prefix(cache):
    """Kokoro's 54 names live inside the file, so a removed one cannot list them."""
    reg = _registry(_asset(cache, "kokoro-v1.0.onnx", "kokoro"),
                    _asset(cache, "voices-v1.0.bin", "kokoro"))
    pack = packs.pack_for_voice("kokoro:af_heart", packs.build(reg))
    assert pack is not None and pack.id == "kokoro"


def test_pack_for_voice_says_nothing_for_a_name_no_pack_claims(cache):
    """A typo is not a download, and the router has to answer 400 for it."""
    reg = _registry(*_piper_trio(cache, "sk_SK-lili-medium"))
    assert packs.pack_for_voice("zeta:nope", packs.build(reg)) is None
    assert packs.pack_for_voice("", packs.build(reg)) is None


def test_pack_for_voice_will_not_cross_engines(cache):
    reg = _registry(*_piper_trio(cache, "sk_SK-lili-medium"))
    assert packs.pack_for_voice("kokoro:sk_SK-lili-medium", packs.build(reg)) is None


def test_missing_asset_names_lists_only_what_is_absent(cache):
    trio = _piper_trio(cache, "sk_SK-lili-medium")
    _write(trio[0])
    reg = _registry(*trio)
    pack = packs.get("piper:sk_SK-lili-medium", reg)
    assert packs.missing_asset_names(pack, reg) == [
        "sk_SK-lili-medium.onnx.json", "sk_SK-lili-medium.MODEL_CARD"]


def test_get_raises_for_an_unknown_pack(cache):
    with pytest.raises(packs.UnknownPack):
        packs.get("nope", _registry())


# ------------------------------------------------------------------ API ---

def test_api_packs_answers_with_the_real_registry():
    from fastapi.testclient import TestClient

    import app as app_module

    body = TestClient(app_module.app).get("/api/packs").json()
    assert body["cache_root"]
    assert isinstance(body["free_bytes"], int)
    ids = [p["id"] for p in body["packs"]]
    assert "supertonic" in ids
    assert all(isinstance(p["bytes_total"], int) for p in body["packs"])


def test_api_packs_install_of_an_installed_pack_starts_nothing():
    from fastapi.testclient import TestClient

    import app as app_module

    c = TestClient(app_module.app)
    installed = [p for p in c.get("/api/packs").json()["packs"]
                 if p["state"] == "installed" and p["assets"]]
    if not installed:
        pytest.skip("nothing downloadable is installed on this machine")
    r = c.post(f"/api/packs/{installed[0]['id']}/install")
    assert r.status_code == 200, r.text
    assert r.json() == {"started": [], "busy": False, "already_installed": True}


def test_api_packs_install_of_an_unknown_pack_is_404():
    from fastapi.testclient import TestClient

    import app as app_module

    assert TestClient(app_module.app).post("/api/packs/nope/install").status_code == 404


def test_api_models_is_untouched():
    """Packs are a layer on top of downloads, never a replacement."""
    from fastapi.testclient import TestClient

    import app as app_module

    body = TestClient(app_module.app).get("/api/models").json()
    assert set(body) == {"offline", "offline_env", "busy", "cache_root",
                         "free_bytes", "assets"}
    assert isinstance(body["assets"], list)


def test_usage_json_lives_beside_the_cache_it_describes(cache):
    assert packs.usage_path() == cache / "usage.json"
    packs.touch("kokoro")
    assert json.loads((cache / "usage.json").read_text(encoding="utf-8"))
