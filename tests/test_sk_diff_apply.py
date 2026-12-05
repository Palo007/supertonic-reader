"""sk_diff apply: the fix-file merge, choose(), collisions, promote. Temp files only."""
import json

import pytest

import slovak
from tools.sk_diff import apply as A


def _setup(tmp_path, monkeypatch, main=None, diff=None):
    monkeypatch.setattr(slovak, "_FIXES_DIR", tmp_path)
    monkeypatch.setattr(slovak, "_fixes", {})
    if main is not None:
        (tmp_path / "sk_fixes.test.json").write_text(
            main if isinstance(main, str) else json.dumps({"words": main}), encoding="utf-8")
    if diff is not None:
        (tmp_path / "sk_fixes.test.diff.json").write_text(
            diff if isinstance(diff, str) else json.dumps({"words": diff}), encoding="utf-8")


def _table(engine="test"):
    return slovak._load_fixes(engine)[0]


# -- merge rule ------------------------------------------------------------
def test_diff_row_is_added(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, {"tím": {"from": "ťím", "say": "tým"}},
           {"tunel": {"from": "tuňel", "say": "tunèl"}})
    assert _table() == {"ťím": "tým", "tuňel": "tunèl"}


def test_ear_main_row_wins_same_from(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch,
           {"a": {"from": "ťím", "say": "EAR", "source": "ear"}},
           {"b": {"from": "ťím", "say": "DIFF"}})
    assert _table()["ťím"] == "EAR"


def test_ear_main_row_wins_same_key(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch,
           {"tunel": {"from": "tuňel", "say": "EAR", "source": "judge+ear"}},
           {"tunel": {"from": "tuňel", "say": "DIFF"}})
    assert _table() == {"tuňel": "EAR"}


def test_overrides_ear_wins(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch,
           {"a": {"from": "ťím", "say": "EAR", "source": "ear"}},
           {"b": {"from": "ťím", "say": "DIFF", "overrides_ear": True}})
    assert _table() == {"ťím": "DIFF"}


@pytest.mark.parametrize("source", [None, "rule", "espeak+wikipron"])
def test_non_ear_main_row_loses(tmp_path, monkeypatch, source):
    row = {"from": "ťím", "say": "MAIN"}
    if source:
        row["source"] = source
    _setup(tmp_path, monkeypatch, {"a": row}, {"b": {"from": "ťím", "say": "DIFF"}})
    assert _table() == {"ťím": "DIFF"}


@pytest.mark.parametrize("bad", ["", "{", '{"words": [1]}', '{"words": {"x": {"from": "a"}}}',
                                 '{"words": {"x": 5}}'])
def test_malformed_diff_is_ignored(tmp_path, monkeypatch, bad):
    _setup(tmp_path, monkeypatch, {"tím": {"from": "ťím", "say": "tým"}}, bad)
    assert _table() == {"ťím": "tým"}
    assert slovak.engine_fixes("ťím", "test") == "tým"


def test_malformed_diff_logs_one_warning(tmp_path, monkeypatch, caplog):
    _setup(tmp_path, monkeypatch, {"tím": {"from": "ťím", "say": "tým"}}, '{"words": {"x": {"from": "a"}}}')
    with caplog.at_level("WARNING", logger="slovak"):
        assert _table() == {"ťím": "tým"}
    assert len([r for r in caplog.records if "ignored" in r.getMessage()]) == 1


def test_missing_diff_file_is_ignored(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, {"tím": {"from": "ťím", "say": "tým"}})
    assert _table() == {"ťím": "tým"}


def test_main_only_matches_old_behaviour(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, {"tím": {"from": "ťím", "say": "tým"}})
    assert slovak.engine_fixes("Ťím a ťímy, ťím.", "test") == "Tým a ťímy, tým."
    assert slovak.engine_fixes("ťím", "other") == "ťím"


def test_diff_alone_works_and_cache_follows_both_files(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, None, {"tunel": {"from": "tuňel", "say": "tunèl"}})
    assert slovak.engine_fixes("tuňel", "test") == "tunèl"
    import os
    p = tmp_path / "sk_fixes.test.diff.json"
    p.write_text(json.dumps({"words": {"tunel": {"from": "tuňel", "say": "X"}}}), encoding="utf-8")
    os.utime(p, (1, 1_900_000_000))                  # force a different mtime
    assert slovak.engine_fixes("tuňel", "test") == "X"


def test_engine_fixes_end_to_end_with_diff(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, {"tím": {"from": "ťím", "say": "tým"}},
           {"tunel": {"from": "tuňel", "say": "tunèl"}})
    assert slovak.engine_fixes("Tuňel, ťím a tuňely; tuňel.", "test") == "Tunèl, tým a tuňely; tunèl."


# -- choose ------------------------------------------------------------------
def _cand(label, spell, frac=1.0, n=30, ok=True):
    return {"label": label, "spell": spell, "pass": ok,
            "stats": {"n": n, "right_frac": frac}}


def _rec(*cands):
    return {"final": [_cand("raw", "tunel", 0.0, ok=False), _cand("live", None, 0.0, ok=False),
                      *cands]}


def test_choose_prefers_lever_type_over_fraction():
    rec = _rec(_cand("brk", "tun·ile", 1.0), _cand("h", "tunhile", 1.0),
               _cand("cap", "tuNile", 1.0), _cand("ä", "tunilä", 0.9),
               _cand("è", "tunilè", 0.85), _cand("y", "tunyle", 0.82))
    rec["final"][0]["spell"] = "tunile"
    assert A.choose(rec)["spell"] == "tunyle"
    del rec["final"][-1]
    assert A.choose(rec)["spell"] == "tunilè"
    del rec["final"][-1]
    assert A.choose(rec)["spell"] == "tunilä"
    del rec["final"][-1]
    assert A.choose(rec)["lever"] == "cap"
    del rec["final"][-1]
    got = A.choose(rec)
    assert got["lever"] == "h" and got["needs_ear"]
    del rec["final"][-1]
    got = A.choose(rec)
    assert got["lever"] == "break" and got["needs_ear"]


def test_choose_higher_fraction_inside_a_type():
    rec = _rec(_cand("è", "tunèl", 0.9), _cand("ä", "tunäl", 1.0), _cand("è2", "tunéél", 0.95))
    assert A.choose(rec)["spell"] == "tunèl"
    rec = {"final": [_cand("raw", "kredencov", 0.7, ok=False),
                     _cand("a", "kred·encov", 0.9), _cand("b", "kred'encov", 1.0)]}
    got = A.choose(rec)
    assert got["spell"] == "kred'encov" and got["needs_ear"] and got["lever"] == "break"


def test_choose_requires_pass_and_n30_and_a_real_respelling():
    assert A.choose(_rec(_cand("è", "tunèl", 1.0, n=12))) is None
    assert A.choose(_rec(_cand("è", "tunèl", 0.5, ok=False))) is None
    assert A.choose(_rec()) is None                     # raw/live never win


def test_lever_detection():
    assert A.lever_type("tunika", "tunyka") == "y"
    assert A.lever_type("tuník", "tunýk") == "y"
    assert A.lever_type("tunel", "tunèl") == "è"
    assert A.lever_type("tunel", "tunäl") == "ä"
    assert A.lever_type("kredencov", "kreDencov") == "cap"
    assert A.lever_type("vtedy", "vtedhy") == "h"
    assert A.lever_type("vtedy", "vtèdhy") == "h"            # worst lever counts
    for b in "'-·​":
        assert A.lever_type("tunel", "tun" + b + "el") == "break"


# -- forms, collisions -------------------------------------------------------
def test_collect_forms_keeps_inflections_and_reports_drops():
    lines = ["tunel 5", "tunely 4", "tunelov 3", "tunelové 2", "tunelov. 1", "tunelujú 1",
             "tunelovaním 1", "tunelmi 1", "other 9"]
    kept, dropped = A.collect_forms(lines, "tunel")
    assert kept == ["tunel", "tunely", "tunelov", "tunelmi"]
    why = {d["form"]: d["reason"] for d in dropped}
    assert set(why) == {"tunelové", "tunelov.", "tunelujú", "tunelovaním"}
    assert "punctuation" in why["tunelov."] and "longer" in why["tunelovaním"]


def test_respell_form_levers():
    assert A.respell_form("tuniku", "tuňiku", 2) == ("tunyku", "y")
    assert A.respell_form("tunelom", "tuňelom", 2) == ("tunèlom", "è")
    assert A.respell_form("tunéty", "tuňéty", 2)[0] is None
    assert A.respell_form("kredenc", "kreďenc", 3) == ("kredènc", "è")
    # other softening elsewhere in the word survives
    assert A.respell_form("tuniti", "tuňiťi", 2) == ("tunyťi", "y")
    assert A.respell_form("tunak", "tunak", 2)[0] is None


def test_collisions_rejected():
    main = {"x": {"from": "tuňely", "say": "y"}, "tunika": {"from": "tuňika", "say": "z",
                                                             "source": "ear"}}
    rows = [{"key": "tunely", "from": "tuňely"},          # from used by main row x
            {"key": "tunika", "from": "tuňika"},          # ear key in main
            {"key": "paniky", "from": "paňiky"},
            {"key": "a", "from": "dup"}, {"key": "b", "from": "dup"},
            {"key": "tuniky", "from": "tuňiky"}]
    ok, bad = A.split_collisions(rows, main)
    assert [r["key"] for r in ok] == ["paniky", "tuniky"]
    assert {b["key"] for b in bad} == {"tunely", "tunika", "a", "b"}


def test_same_key_non_ear_main_row_is_not_a_collision():
    ok, bad = A.split_collisions([{"key": "tunel", "from": "tuňel"}],
                                 {"tunel": {"from": "tuňel", "say": "t"}})
    assert ok and not bad


# -- stage / promote ---------------------------------------------------------
def test_stage_with_fake_measurer(tmp_path):
    fs = {"words": {"tunel": {"guard": False, "screened": [], "final": [
        _cand("raw", "tunel", 0.0, ok=False), _cand("è", "tunèl", 1.0)]},
        "vtedy": {"guard": False, "screened": [], "final": [_cand("raw", "vtedy", 0.0, ok=False),
                                                           _cand("h", "vtedhy", 0.9)]},
        "podíde": {"guard": False, "screened": [], "final": [_cand("raw", "podíde", 0.0, ok=False)]}}}
    (tmp_path / "fs.json").write_text(json.dumps(fs), encoding="utf-8")
    (tmp_path / "freq.txt").write_text("tunel 5\ntunely 4\ntunelové 1\n", encoding="utf-8")
    (tmp_path / "main.json").write_text(json.dumps({"words": {}}), encoding="utf-8")

    class Fake:
        renders = failed = 0

        def measure(self, form, say, idx, takes):
            return dict(n=12, right=12 if form == "tunely" else 3,
                        right_frac=1.0 if form == "tunely" else 0.25)
    out = A.stage(Fake(), tmp_path / "fs.json", tmp_path / "freq.txt", tmp_path / "main.json",
                  tmp_path / "none.json")
    rep = out["report"]
    assert "tunel" in out["rows"] and out["rows"]["tunel"]["say"] == "tunèl"
    assert [x["word"] for x in rep["needs_ear"]] == ["vtedy"]
    assert [x["word"] for x in rep["stuck"]] == ["podíde"]
    assert "vtedy" not in out["rows"]
    assert rep["dropped"]["tunel"][0]["form"] == "tunelové"
    assert "tunely" in out["rows"] and out["rows"]["tunely"]["say"] == "tunèly"
    assert out["rows"]["tunely"]["from"] == slovak.soften("tunely").lower()


OK_GATE = lambda w, s: (True, [])          # noqa: E731  - tests inject the gate; no test uses the real one


def _words(p):
    return json.loads(p.read_text(encoding="utf-8"))["words"]


def test_promote_copies_to_target_with_its_own_note(tmp_path):
    staged, target = tmp_path / "staged.json", tmp_path / "live.diff.json"
    A.write_staged({"tunel": {"from": "tuňel", "say": "tunèl"}}, staged, gate_fn=OK_GATE)
    assert not target.exists()
    assert A.promote(staged, target, gate_fn=OK_GATE) == target
    assert _words(target)["tunel"]["say"] == "tunèl"
    note = json.loads(target.read_text(encoding="utf-8"))["note"]
    assert "staged, not read" not in note and note == A.LIVE_NOTE
    with pytest.raises(FileNotFoundError):
        A.promote(tmp_path / "missing.json", tmp_path / "t2.json", gate_fn=OK_GATE)
    assert not (tmp_path / "t2.json").exists()


def test_promote_gates_every_non_identical_row_and_writes_nothing_on_refusal(tmp_path):
    staged, target = tmp_path / "staged.json", tmp_path / "live.diff.json"
    live_row = {"from": "a", "say": "b"}
    target.write_text(json.dumps({"words": {"same": live_row}}), encoding="utf-8")
    staged.write_text(json.dumps({"words": {"same": dict(live_row, extra=1), "good": {"from": "c", "say": "d"},
                                            "bad": {"from": "e", "say": "f"}}}), encoding="utf-8")
    seen = []

    def gate(w, say):
        seen.append(w)
        return (w != "bad", ["(a) not WRONG"])
    before = target.read_text(encoding="utf-8")
    with pytest.raises(A.PromoteRefused) as e:
        A.promote(staged, target, gate_fn=gate)
    assert seen == ["good", "bad"] and "bad" in str(e.value)               # the identical row is not re-gated
    assert target.read_text(encoding="utf-8") == before
    staged.write_text(json.dumps({"words": {"same": live_row, "good": {"from": "c", "say": "d"}}}), encoding="utf-8")
    A.promote(staged, target, gate_fn=gate)
    assert sorted(_words(target)) == ["good", "same"]


def test_promote_refuses_to_drop_live_rows_without_allow_drop(tmp_path):
    staged, target = tmp_path / "staged.json", tmp_path / "live.diff.json"
    target.write_text(json.dumps({"words": {"old": {"from": "o", "say": "p"}, "kept": {"from": "k", "say": "l"}}}),
                      encoding="utf-8")
    staged.write_text(json.dumps({"words": {"kept": {"from": "k", "say": "l"}}}), encoding="utf-8")
    with pytest.raises(A.PromoteRefused) as e:
        A.promote(staged, target, gate_fn=OK_GATE)
    assert "old" in str(e.value) and "--allow-drop" in str(e.value)
    assert sorted(_words(target)) == ["kept", "old"]
    A.promote(staged, target, gate_fn=OK_GATE, allow_drop=True)
    assert sorted(_words(target)) == ["kept"]


def test_write_staged_merges_into_the_existing_staged_file(tmp_path):
    staged = tmp_path / "staged.json"
    A.write_staged({"a": {"from": "a", "say": "x"}, "b": {"from": "b", "say": "y"}}, staged, gate_fn=OK_GATE)
    A.write_staged({"b": {"from": "b", "say": "z"}, "c": {"from": "c", "say": "w"}}, staged, gate_fn=OK_GATE)
    w = _words(staged)
    assert sorted(w) == ["a", "b", "c"] and w["b"]["say"] == "z"
    A.write_staged({"d": {"from": "d", "say": "q"}}, staged, gate_fn=lambda w_, s_: (False, ["no"]))
    assert sorted(_words(staged)) == ["a", "b", "c"]                       # a refused row is not staged, none dropped


def test_a_tmp_path_is_gated_like_any_other(tmp_path):
    from tools.sk_diff import verdict as V
    kept, bad = V.filter_rows({"a": {"say": "x"}}, tmp_path / "s.json", lambda w, s: (False, ["no"]))
    assert kept == {} and bad[0]["reasons"] == ["no"]


def test_stage_drops_a_form_the_guard_does_not_pass(tmp_path):
    fs = {"words": {}}
    (tmp_path / "fs.json").write_text(json.dumps(fs), encoding="utf-8")
    (tmp_path / "freq.txt").write_text("tunely 4\ntuneli 3\n", encoding="utf-8")
    (tmp_path / "main.json").write_text(json.dumps({"words": {}}), encoding="utf-8")

    class Fake:
        renders = failed = 0

        def measure(self, form, say, idx, takes):
            return dict(n=12, right=12, right_frac=1.0)
    guard = lambda w, say: {"verdict": "fail" if w == "tuneli" else "pass"}      # noqa: E731
    out = A.stage(Fake(), tmp_path / "fs.json", tmp_path / "freq.txt", tmp_path / "main.json",
                  tmp_path / "none.json", guard_fn=guard)
    assert "tunely" in out["rows"] and "tuneli" not in out["rows"]
    assert any(u["form"] == "tuneli" and u["error"] == "guard fail" for u in out["report"]["unverified"])
