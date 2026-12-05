# -*- coding: utf-8 -*-
"""The shipped Piper catalogue - roadmap item 18, session C.

`engines/piper_voices.json` replaced two hardcoded voices with 176. It is
written by `scripts/gen_piper_catalogue.py` and **committed**, because the
whole point is that nothing reads a checksum off the network at run time.

The test that matters most is `test_the_two_old_voices_are_byte_identical`.
Everything else here checks the shape of a generated file; that one checks
that generating it did not quietly change what the app already installs. The
sha256 of `sk_SK-lili-medium.onnx` was in the source before this catalogue
existed, and a voice already on disk must still verify against it - a changed
pin would make a working install look corrupt.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from engines import piper

CATALOGUE = piper.CATALOGUE_PATH
RAW = CATALOGUE.read_text(encoding="utf-8")
DATA = json.loads(RAW)
VOICES = DATA["voices"]

SHA256 = re.compile(r"^[0-9a-f]{64}$")


#: What `engines/piper.py` hardcoded before the catalogue existed, copied here
#: verbatim. This is the regression fixture, so it is deliberately NOT read
#: from the module - a test that imports the value it is checking proves
#: nothing.
OLD_KNOWN_VOICES = {
    "sk_SK-lili-medium": {
        "path": "sk/sk_SK/lili/medium",
        "onnx": ("d8e21603e0165252849efe0bcb3fbffd1b3193c36bd1f556e1106911e8015526",
                 63201294),
        "json": ("b7c474eba411913f9feb65b9da322463e8698e7b200d2b757f6e684802951333",
                 4963),
    },
    "en_US-lessac-medium": {
        "path": "en/en_US/lessac/medium",
        "onnx": ("5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
                 63201294),
        "json": ("efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
                 4885),
    },
}


# --------------------------------------------------------------------------
# the file itself
# --------------------------------------------------------------------------

def test_catalogue_is_committed_and_parses():
    assert CATALOGUE.exists(), f"{CATALOGUE} is not committed"
    assert DATA["source"] == "rhasspy/piper-voices"
    assert DATA["format"] == 1
    assert re.fullmatch(r"[0-9a-f]{40}", DATA["revision"]), DATA["revision"]


def test_the_whole_library_is_here():
    """176 voices across 52 languages - the number the research settled on."""
    assert len(VOICES) == 176
    assert DATA["voice_count"] == len(VOICES)
    langs = {v["lang"] for v in VOICES.values()}
    assert len(langs) == 52
    assert DATA["language_count"] == len(langs)


def test_no_duplicate_keys():
    """`json.loads` keeps the last of a duplicated key, so it cannot see one.

    Reparsing with a pairs hook is the only way to catch a generator that
    wrote the same voice twice with different checksums.
    """
    seen: list[str] = []
    json.loads(RAW, object_pairs_hook=lambda pairs: seen.extend(k for k, _ in pairs) or dict(pairs))
    voice_keys = [k for k in seen if "-" in k and "_" in k]
    assert len(voice_keys) == len(set(voice_keys))


@pytest.mark.parametrize("field", ["onnx", "json"])
def test_every_entry_carries_sha256_and_size(field):
    bad = []
    for name, spec in VOICES.items():
        value = spec.get(field)
        if not (isinstance(value, list) and len(value) == 2
                and SHA256.fullmatch(str(value[0])) and int(value[1]) > 0):
            bad.append(name)
    assert not bad, f"{len(bad)} entries have no usable {field} checksum: {bad[:5]}"


def test_every_entry_has_a_path_that_ends_in_its_own_directory():
    for name, spec in VOICES.items():
        assert spec["path"], name
        assert not spec["path"].startswith("/"), name
        assert ".." not in spec["path"].split("/"), name


def test_the_model_card_is_still_unchecksummed():
    """It is prose upstream may reword. Refusing an install over it is absurd."""
    assert not any("model_card" in k.lower() for spec in VOICES.values() for k in spec)


# --------------------------------------------------------------------------
# the regression that matters
# --------------------------------------------------------------------------

def test_the_two_old_voices_are_byte_identical():
    """Catalogue entries must repeat the old pins exactly, not approximately."""
    for name, old in OLD_KNOWN_VOICES.items():
        spec = VOICES[name]
        assert spec["path"] == old["path"], name
        assert tuple(spec["onnx"]) == old["onnx"], name
        assert tuple(spec["json"]) == old["json"], name


def test_known_voices_still_exposes_the_old_shape():
    """`KNOWN_VOICES[name]["onnx"]` must still unpack as (sha, size)."""
    for name, old in OLD_KNOWN_VOICES.items():
        spec = piper.KNOWN_VOICES[name]
        assert spec["path"] == old["path"]
        assert tuple(spec["onnx"]) == old["onnx"]
        assert tuple(spec["json"]) == old["json"]


def test_assets_for_the_two_old_voices_are_byte_identical(tmp_path):
    """The real regression: the `Asset` records an install is built from.

    Voice files already on disk were fetched from these URLs and verify
    against these checksums. A catalogue that changed either one would make a
    working install look corrupt, so every field is compared - not just the
    sha.
    """
    expected = {}
    for name, old in OLD_KNOWN_VOICES.items():
        base = f"{piper.VOICES_BASE}/{old['path']}"
        expected[f"{name}.onnx"] = (
            f"{base}/{name}.onnx?download=true", tmp_path / f"{name}.onnx",
            old["onnx"][0], old["onnx"][1], 0, "piper")
        expected[f"{name}.onnx.json"] = (
            f"{base}/{name}.onnx.json?download=true", tmp_path / f"{name}.onnx.json",
            old["json"][0], old["json"][1], 0, "piper")
        expected[f"{name}.MODEL_CARD"] = (
            f"{base}/MODEL_CARD", tmp_path / f"{name}.MODEL_CARD",
            "", 0, 32, "piper")

    got = piper.assets(tmp_path, only=list(OLD_KNOWN_VOICES))
    assert len(got) == 6
    for a in got:
        assert (a.url, a.target, a.sha256, a.size, a.min_size, a.engine) == expected[a.name], a.name


# --------------------------------------------------------------------------
# assets() over the whole catalogue
# --------------------------------------------------------------------------

def test_assets_builds_three_records_per_voice(tmp_path):
    got = piper.assets(tmp_path)
    assert len(got) == 3 * len(VOICES)
    assert len({a.name for a in got}) == len(got)          # no name collisions
    assert all(a.engine == "piper" for a in got)
    assert all(tmp_path in a.target.parents for a in got)


def test_only_still_filters(tmp_path):
    got = piper.assets(tmp_path, only=["sk_SK-lili-medium"])
    assert [a.name for a in got] == [
        "sk_SK-lili-medium.onnx", "sk_SK-lili-medium.onnx.json",
        "sk_SK-lili-medium.MODEL_CARD",
    ]


def test_every_url_is_ascii(tmp_path):
    """One voice upstream is spelled `pt_PT-tugão-medium`.

    urllib cannot send a raw non-ASCII path, so the URL is percent-encoded
    while the file on disk keeps the real letters - that name is the voice id
    `list_voices()` reads back.
    """
    odd = [a for a in piper.assets(tmp_path) if not a.url.isascii()]
    assert not odd, [a.name for a in odd]
    one = piper.assets(tmp_path, only=["pt_PT-tugão-medium"])
    assert one, "the non-ASCII voice is missing from the catalogue"
    assert "tug%C3%A3o" in one[0].url
    assert one[0].target.name == "pt_PT-tugão-medium.onnx"


# --------------------------------------------------------------------------
# the two hard rules
# --------------------------------------------------------------------------

def test_list_voices_does_no_io_outside_its_own_directory(tmp_path, monkeypatch):
    """A 176-entry catalogue must cost a page load nothing.

    The catalogue is read once at import, never on discovery. This asserts
    that by failing any `open()` that lands outside `voices_dir` while
    `list_voices()` runs.
    """
    (tmp_path / "xx_XX-fake-medium.onnx").write_bytes(b"")
    (tmp_path / "xx_XX-fake-medium.onnx.json").write_text(
        json.dumps({"language": {"family": "xx"}, "audio": {"sample_rate": 22050}}),
        encoding="utf-8")

    real_open = Path.open
    touched: list[str] = []

    def watched(self, *a, **kw):
        touched.append(str(self))
        if tmp_path not in Path(self).resolve().parents:
            raise AssertionError(f"list_voices() read outside its directory: {self}")
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", watched)
    voices = piper.PiperEngine(tmp_path).list_voices()
    assert [v.id for v in voices] == ["xx_XX-fake-medium"]
    assert touched, "the scan read nothing at all, so this proves nothing"


def test_the_catalogue_is_never_fetched_at_run_time(monkeypatch):
    """No import, no call in the adapter may reach the network."""
    import urllib.request

    def boom(*a, **kw):
        raise AssertionError("engines/piper.py touched the network")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert len(piper._load_catalogue()) == len(VOICES)
    assert len(piper.assets()) == 3 * len(VOICES)


# --------------------------------------------------------------------------
# the fallback
# --------------------------------------------------------------------------

def test_an_unreadable_catalogue_falls_back_to_the_shipped_two(tmp_path):
    """Losing the file must cost two voices, not the whole engine."""
    missing = tmp_path / "not-here.json"
    assert piper._load_catalogue(missing) == piper._FALLBACK_VOICES

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert piper._load_catalogue(broken) == piper._FALLBACK_VOICES

    # and the fallback is itself the old pins, byte for byte
    for name, old in OLD_KNOWN_VOICES.items():
        assert piper._FALLBACK_VOICES[name] == old


def test_entries_without_checksums_are_dropped_not_trusted(tmp_path):
    p = tmp_path / "half.json"
    p.write_text(json.dumps({"voices": {
        "good-one": {"path": "a/b", "onnx": ["a" * 64, 1], "json": ["b" * 64, 2]},
        "no-sha": {"path": "c/d"},
    }}), encoding="utf-8")
    got = piper._load_catalogue(p)
    assert list(got) == ["good-one"]


def test_catalogue_meta_is_reloaded_by_load(tmp_path):
    piper._load_catalogue()                       # restore the real header
    assert piper.CATALOGUE_META["source"] == "rhasspy/piper-voices"
    assert piper.CATALOGUE_META["voice_count"] == len(VOICES)


# --------------------------------------------------------------------------
# packs on top of the catalogue
# --------------------------------------------------------------------------

def test_a_missing_voice_gets_a_readable_label_and_a_language():
    """A pack for an uninstalled voice has no `Voice` record to read.

    Without the catalogue its card would say "Piper - ar_JO-kareem-low" and
    nothing else, which is the state item 18 exists to end.
    """
    import packs

    label = packs._piper_label("ar_JO-kareem-low", [])
    assert "kareem" in label and "Arabic" in label and "low" in label
    assert packs._piper_catalogue("ar_JO-kareem-low")["lang"] == "ar"
