"""Mixed voices: a name that is also a recipe.

Two Supertonic voices average into a third. The maths is two array adds; the
design is the *name*. `supertonic:F1+M2@40` carries everything needed to
rebuild the voice, so every lane downstream of the router - the settings file,
the per-language map, the audio cache key, `jobs.py`, the hotkey lane - keeps
working without learning anything new.

The tests that matter most are at the bottom: deleting a saved mix must leave
`clipboard.json` untouched and must not stop the voice speaking. That is the
whole reason the recipe lives in the name.

Every test here points `mixes.PATH` at a tmp file, so the real `mixes.json` is
never written (see CLAUDE.md).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import engines
import mixes as mixes_module
from engines.base import Mix, parse_mix, stricter, Licence, Licences
from engines.supertonic import blend


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A mixes.json of our own, and engines that forget it afterwards."""
    path = tmp_path / "mixes.json"
    monkeypatch.setattr(mixes_module, "PATH", path)
    yield path
    engines.set_mixes({})


@pytest.fixture
def client(store):
    return TestClient(app_module.app)


# ------------------------------------------------------------- the name ---

@pytest.mark.parametrize("name, want", [
    ("F1+M2@40", Mix("F1", "M2", 40)),
    ("F1+M2@0", Mix("F1", "M2", 0)),
    ("F1+M2@100", Mix("F1", "M2", 100)),
    ("en_US-lessac-medium+en_GB-alan-low@50",
     Mix("en_US-lessac-medium", "en_GB-alan-low", 50)),
])
def test_parse_mix_reads_a_recipe(name, want):
    assert parse_mix(name) == want


@pytest.mark.parametrize("name", [
    "F1", "", "F1+M2", "F1@40", "F1+M2@101", "F1+M2@-1", "F1+M2@abc",
    "F1+F1@50",              # a voice mixed with itself is just that voice
    "F1+M2@50+M3@50",        # no nesting: one hop deep by construction
    "supertonic:F1+M2@40",   # the engine prefix is stripped before we get here
])
def test_parse_mix_refuses_everything_else(name):
    assert parse_mix(name) is None


def test_the_name_round_trips():
    mix = parse_mix("F3+M1@25")
    assert mix.id == "F3+M1@25"
    assert mix.alpha == 0.25


# ------------------------------------------------------------ the maths ---

class FakeStyle:
    """Stands in for supertonic's `Style` - two arrays and nothing else."""

    def __init__(self, ttl, dp):
        self.ttl = np.asarray(ttl, dtype="float32")
        self.dp = np.asarray(dp, dtype="float32")


def test_blend_is_a_straight_line():
    a = FakeStyle([0.0, 10.0], [4.0])
    b = FakeStyle([1.0, 20.0], [8.0])
    out = blend(a, b, 0.25)
    assert np.allclose(out.ttl, [0.25, 12.5])
    assert np.allclose(out.dp, [5.0])
    assert isinstance(out, FakeStyle)


@pytest.mark.parametrize("alpha, want_ttl", [(0.0, [0.0, 10.0]), (1.0, [1.0, 20.0])])
def test_blend_at_the_ends_is_the_parent(alpha, want_ttl):
    """@0 and @100 must be the plain voices, or the ends of the slider lie."""
    a = FakeStyle([0.0, 10.0], [4.0])
    b = FakeStyle([1.0, 20.0], [8.0])
    assert np.allclose(blend(a, b, alpha).ttl, want_ttl)


def test_blend_refuses_different_shapes():
    with pytest.raises(ValueError):
        blend(FakeStyle([0.0], [1.0]), FakeStyle([0.0, 0.0], [1.0]), 0.5)


def test_session_style_blends_and_caches(monkeypatch):
    """`Session.style()` asks the model for the parents, then blends once."""
    from engines import supertonic as st

    asked = []

    class FakeTTS:
        def get_voice_style(self, voice_name):
            asked.append(voice_name)
            return FakeStyle([1.0] if voice_name == "F1" else [3.0], [0.0])

    sess = st.Session.__new__(st.Session)
    sess.tts = FakeTTS()
    sess.styles = {}

    out = sess.style("F1+M2@50")
    assert np.allclose(out.ttl, [2.0])
    assert asked == ["F1", "M2"]

    sess.style("F1+M2@50")            # second read is the cache, not the model
    assert asked == ["F1", "M2"]


# ----------------------------------------------------------- resolution ---

def test_a_mix_name_resolves_without_being_saved():
    """The point of the whole design: the name alone is enough."""
    eng, voice = engines.resolve("supertonic:F1+M2@40")
    assert eng.id == "supertonic"
    assert voice.id == "F1+M2@40"
    assert voice.mix_of == Mix("F1", "M2", 40)


def test_a_mix_speaks_what_both_parents_speak():
    _eng, voice = engines.resolve("supertonic:F1+M2@40")
    assert voice.speaks("sk") and voice.speaks("en")


def test_a_mix_of_an_unknown_voice_is_not_a_voice():
    with pytest.raises(LookupError):
        engines.resolve("supertonic:F1+NOPE@40")


def test_piper_refuses_to_mix():
    """Two Piper voices are two whole models; there is nothing to average."""
    piper = engines.get("piper")
    assert piper.capabilities.can_mix is False
    assert piper.voice("a+b@50") is None


def test_a_mix_gender_is_neither_parent():
    _eng, voice = engines.resolve("supertonic:F1+M2@40")
    assert voice.gender == "mixed"


# ------------------------------------------------------------- licences ---

def test_stricter_keeps_the_unfree_one():
    assert stricter(Licence("MIT"), Licence("unknown")).code == "unknown"
    assert stricter(Licence("custom"), Licence("MIT")).code == "custom"


def test_stricter_of_two_different_free_licences_is_custom():
    """Nobody has read both sets of terms, so the honest answer is "read them"."""
    assert stricter(Licence("MIT"), Licence("CC0-1.0")).code == "custom"


def test_a_mix_is_never_freer_than_its_parents():
    free = Licences(Licence("MIT"), Licence("MIT"), Licence("MIT"), Licence("MIT"))
    murky = Licences(Licence("MIT"), Licence("MIT"), Licence("MIT"), Licence("unknown"))
    assert free.redistributable() is True
    from engines.base import stricter_licences
    assert stricter_licences(free, murky).redistributable() is False


# ------------------------------------------------------------ the store ---

def test_save_then_list(client, store):
    r = client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                        "b": "M2", "pct": 40, "label": "Reader"})
    assert r.status_code == 200
    assert r.json()["name"] == "supertonic:F1+M2@40"

    rows = client.get("/api/mixes").json()["mixes"]
    assert [x["name"] for x in rows] == ["supertonic:F1+M2@40"]
    assert rows[0]["label"] == "Reader"


def test_saving_the_same_recipe_renames_it(client):
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40, "label": "First"})
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40, "label": "Second"})
    rows = client.get("/api/mixes").json()["mixes"]
    assert len(rows) == 1 and rows[0]["label"] == "Second"


def test_a_saved_mix_appears_in_the_voice_list(client):
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40, "label": "Reader"})
    cfg = client.get("/api/config").json()
    sup = [e for e in cfg["engines"] if e["id"] == "supertonic"][0]
    row = [v for v in sup["voices"] if v["name"] == "supertonic:F1+M2@40"]
    assert len(row) == 1
    assert row[0]["label"] == "Reader"
    assert row[0]["mix"] == {"a": "F1", "b": "M2", "pct": 40, "pitch": 0.0}


def test_plain_voices_carry_no_mix_row(client):
    cfg = client.get("/api/config").json()
    sup = [e for e in cfg["engines"] if e["id"] == "supertonic"][0]
    plain = [v for v in sup["voices"] if v["id"] == "F1"][0]
    assert plain["mix"] is None


def test_mixes_come_after_the_plain_voices(client):
    """A stand-in voice should reach for a real one first."""
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40})
    cfg = client.get("/api/config").json()
    sup = [e for e in cfg["engines"] if e["id"] == "supertonic"][0]
    ids = [v["id"] for v in sup["voices"]]
    assert ids.index("F1+M2@40") == len(ids) - 1


@pytest.mark.parametrize("body, why", [
    ({"engine": "supertonic", "a": "F1", "b": "F1", "pct": 40}, "itself"),
    ({"engine": "supertonic", "a": "F1", "b": "NOPE", "pct": 40}, "not installed"),
    ({"engine": "piper", "a": "x", "b": "y", "pct": 40}, "cannot be mixed"),
    ({"engine": "nosuch", "a": "F1", "b": "M2", "pct": 40}, "unknown engine"),
])
def test_bad_mixes_are_refused(client, body, why):
    assert client.post("/api/mixes", json=body).status_code == 400


def test_a_percent_outside_the_slider_is_refused(client):
    assert client.post("/api/mixes", json={
        "engine": "supertonic", "a": "F1", "b": "M2", "pct": 101}).status_code == 422


def test_add_refuses_rather_than_dropping_the_new_mix_when_full():
    """A caller that does not pre-check the cap (unlike /api/mixes, which
    already refuses with a 400 before calling add()) must get a refusal, not
    a 200-shaped list of 64 rows that quietly does not include the one just
    asked for."""
    rows: list[dict] = []
    for i in range(mixes_module.MAX_MIXES):
        rows = mixes_module.add(rows, "supertonic", Mix(f"A{i}", f"B{i}", 10))
    assert len(rows) == mixes_module.MAX_MIXES

    with pytest.raises(mixes_module.MixesFull):
        mixes_module.add(rows, "supertonic", Mix("NEW", "VOICE", 10))


def test_add_still_renames_in_place_when_already_full():
    """A rename removes one row before appending, so it must never raise -
    the count does not grow."""
    rows: list[dict] = []
    for i in range(mixes_module.MAX_MIXES):
        rows = mixes_module.add(rows, "supertonic", Mix(f"A{i}", f"B{i}", 10))

    renamed = mixes_module.add(rows, "supertonic",
                               Mix("A0", "B0", 10, label="Renamed"))
    assert len(renamed) == mixes_module.MAX_MIXES
    row = [r for r in renamed if r["a"] == "A0" and r["b"] == "B0"][0]
    assert row["label"] == "Renamed"


def test_an_unreadable_file_is_an_empty_list(store):
    store.write_text("{ not json", encoding="utf-8")
    assert mixes_module.read() == []


def test_a_broken_row_is_dropped_not_repaired(store):
    store.write_text(json.dumps({"mixes": [
        {"engine": "supertonic", "a": "F1", "b": "M2", "pct": 40},
        {"engine": "supertonic", "a": "F1", "b": "F1", "pct": 40},
        {"nonsense": True},
    ]}), encoding="utf-8")
    assert [r["a"] for r in mixes_module.read()] == ["F1"]


# ------------------------------------------------------------ deleting ---
#
# The three rules from CLAUDE.md's first section, applied to a new file:
# deleting touches one list and nothing else, and it can never make a saved
# setting unspeakable.

def test_delete_removes_the_row(client):
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40})
    r = client.delete("/api/mixes/supertonic:F1+M2@40")
    assert r.status_code == 200
    assert r.json()["mixes"] == []
    assert client.get("/api/mixes").json()["mixes"] == []


def test_deleting_twice_is_a_404(client):
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40})
    client.delete("/api/mixes/supertonic:F1+M2@40")
    assert client.delete("/api/mixes/supertonic:F1+M2@40").status_code == 404


def test_delete_never_opens_the_settings_file(client, tmp_path, monkeypatch):
    """The rule `packs.remove()` already follows, now pinned for mixes too."""
    settings = tmp_path / "clipboard.json"
    data = dict(app_module.SETTINGS_DEFAULTS)
    data["voice"] = "supertonic:F1+M2@40"
    data["voices"] = {"en": "supertonic:F1+M2@40"}
    settings.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)
    before = settings.read_bytes()

    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40})
    client.delete("/api/mixes/supertonic:F1+M2@40")

    assert settings.read_bytes() == before


def test_a_deleted_mix_still_speaks(client):
    """A card is gone; a voice is not. The name is still the whole recipe."""
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40})
    client.delete("/api/mixes/supertonic:F1+M2@40")

    eng, voice = engines.resolve("supertonic:F1+M2@40")
    assert voice.id == "F1+M2@40"
    assert eng.capabilities.can_mix


def test_a_deleted_mix_leaves_the_voice_list_alone(client):
    """Only the mix goes. The ten real voices are not this route's business."""
    before = len(client.get("/api/config").json()["engines"][0]["voices"])
    client.post("/api/mixes", json={"engine": "supertonic", "a": "F1",
                                    "b": "M2", "pct": 40})
    client.delete("/api/mixes/supertonic:F1+M2@40")
    after = len(client.get("/api/config").json()["engines"][0]["voices"])
    assert before == after
