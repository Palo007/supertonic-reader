import json

import numpy as np
import pytest

from tools.sk_diff import cache, ear


@pytest.fixture(autouse=True)
def plain_pipeline(monkeypatch):
    monkeypatch.setattr(cache, "pipeline_text", lambda s: s)


def fake_render(text):
    n = 800 + len(text)
    return np.linspace(-0.5, 0.5, n, dtype=np.float32), 16000


ITEMS = [
    ("01", "tunel", [("old", "tuňel"), ("new", "tunèl")]),
    ("02", "kredencov", [("old", "kreďencov"), ("new", "kredèncov"), ("new2", "kreDencov")]),
    ("03", "vtedy", [("live", ear.LIVE), ("vtedhy", "vtedhy")]),
]


def build(tmp_path, items=ITEMS, **kw):
    return ear.build(items, tmp_path, renderer=fake_render, extra_path=tmp_path / "none.json",
                     log=lambda m: None, **kw)


def test_page_has_ids_and_no_spellings(tmp_path):
    s = build(tmp_path)
    assert s["items"] == 3 and s["clips"] == 7
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    for iid in ("01", "02", "03"):
        assert f'"id": "{iid}"' in page
    for spelling in ("tuňel", "tunèl", "kreďencov", "kredèncov", "kreDencov", "vtedhy"):
        assert spelling not in page
    assert "Save verdicts" in page and "Blob" in page
    assert "sounds right" in page and "both fine" in page and "cannot tell" in page
    for f in (tmp_path / "clips").iterdir():
        assert not any(x in f.name for x in ("tun", "kred", "vted"))


def test_key_decodes_verdicts(tmp_path):
    build(tmp_path)
    key = json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))
    assert set(key["01"]) == {"word", "A", "B"} and set(key["02"]) == {"word", "A", "B", "C"}
    spells_01 = {key["01"]["A"]["spell"], key["01"]["B"]["spell"]}
    assert spells_01 == {"tuňel", "tunèl"}
    new_letter = next(l for l in "AB" if key["01"][l]["label"] == "new")
    v = tmp_path / "verdicts.json"
    v.write_text(json.dumps({"01": new_letter, "02": "fine"}), encoding="utf-8")
    out = tmp_path / "ev" / "decoded.json"
    decoded, lines = ear.read(v, tmp_path / "key.json", out)
    assert decoded["01"]["spell"] == "tunèl" and decoded["01"]["label"] == "new"
    assert decoded["02"]["choice"] == "fine" and decoded["03"]["choice"] is None
    assert len(lines) <= 20 and "01 tunel: new (tunèl)" in lines
    assert json.loads(out.read_text(encoding="utf-8"))["items"]["01"]["spell"] == "tunèl"


def test_shuffle_is_per_item_and_stable(tmp_path):
    build(tmp_path)
    a = json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))
    build(tmp_path)
    assert a == json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))


def test_item_cap(tmp_path):
    many = [(f"{i:02d}", "tunel", [("a", "tuňel"), ("b", "tunèl")]) for i in range(21)]
    with pytest.raises(ValueError):
        build(tmp_path, many)
    assert len(ear.ITEMS) <= ear.MAX_ITEMS
    assert build(tmp_path, many[:20])["items"] == 20


def test_invalid_option_dropped_and_reported(tmp_path):
    def validate(t):
        return ("tunèl" not in t, ["è"] if "tunèl" in t else [])
    s = build(tmp_path, ITEMS[:2], validate=validate)
    assert any("tunèl" in d and "invalid" in d for d in s["dropped"])
    assert any(d.startswith("01") and "skipped" in d for d in s["dropped"])
    assert s["items"] == 1


def test_best_option_from_extra_json(tmp_path):
    ex = tmp_path / "extra.json"
    fin = [{"label": "raw", "spell": "podíde", "stats": {"right_frac": 0.1, "dist": 5}},
           {"label": "podýde", "spell": "podýde", "stats": {"right_frac": 0.3, "dist": 2}},
           {"label": "x", "spell": "poDíde", "stats": {"right_frac": 0.5, "dist": 1}}]
    ex.write_text(json.dumps({"words": {"podíde": {"final": fin}}}), encoding="utf-8")
    items = [("03", "podíde", [("raw", "podíde"), ("podýde", "podýde"), ("best", ear.BEST)])]
    s = ear.build(items, tmp_path / "o", renderer=fake_render, extra_path=ex, log=lambda m: None)
    key = json.loads((tmp_path / "o" / "key.json").read_text(encoding="utf-8"))
    assert {key["03"][l]["spell"] for l in "ABC"} == {"podíde", "podýde", "poDíde"}
    assert s["clips"] == 3


def test_read_writes_only_under_given_out(tmp_path, monkeypatch):
    build(tmp_path)
    v = tmp_path / "v.json"
    v.write_text("{}", encoding="utf-8")
    before = {p for p in tmp_path.rglob("*")}
    out = tmp_path / "only" / "here.json"
    ear.main(["--read", str(v), "--dir", str(tmp_path), "--out", str(out)])
    new = {p for p in tmp_path.rglob("*")} - before
    assert out in new and all(tmp_path / "only" in p.parents or p == tmp_path / "only" for p in new)
