"""apply --stage-ear: blind ear verdicts -> staged rows (fakes only, tmp paths)."""
import json

import slovak
from tools.sk_diff import apply as A

SENT3 = "Prvé satelity konštelácie boli na orbitu vynesené."
CLIP_SAT = "Prvéé satèlyty konšťelaácie boli na orbitu vynesenéé."


def _pages(tmp_path):
    v2 = {"items": {
        "01": {"title": "pán  (long á)", "choice": "A", "label": "lever", "spell": "paán"},
        "02": {"title": "panikou", "choice": "B", "label": "panykou", "spell": "panykou"},
        "03": {"title": "podídem: hard d?", "choice": "A", "label": "y-spelling", "spell": "podýdem"},
        "04": {"title": "tráva", "choice": "same"},
    }}
    k2 = {"02": {"B": {"label": "panykou", "spell": "panykou", "text": "Dnes čítam slovo panykou veľmi pomaly."}}}
    v3 = {"items": {
        "01": {"title": "satelyty", "choice": "B", "label": "grave", "spell": "satèlyty"},
        "02": {"title": "konšťelaácie", "choice": "B", "label": "grave", "spell": "konštèlaácie"},
        "03": {"title": "piateho", "choice": "B", "label": "grave", "spell": "piatèho"},
        "04": {"title": "kraásneho", "choice": "B", "label": "live", "spell": "kraásneho"},
    }}
    k3 = {"01": {"B": {"label": "grave", "spell": "satèlyty", "text": CLIP_SAT}},
          "02": {"B": {"label": "grave", "spell": "konštèlaácie", "text": "Prvéé satelyty konštèlaácie boli na orbitu vynesenéé."}}}
    paths = []
    for name, v, k in (("p2", v2, k2), ("p3", v3, k3)):
        (tmp_path / f"{name}-v.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
        (tmp_path / f"{name}-k.json").write_text(json.dumps(k, ensure_ascii=False), encoding="utf-8")
        paths.append((name, tmp_path / f"{name}-v.json", tmp_path / f"{name}-k.json"))
    sentences = {"p3:01": SENT3, "p3:02": SENT3}
    return paths, sentences


def test_unlengthen_inverts_the_supertonic_rule():
    for w in ("konštelácie", "satelity", "dlhé", "víno", "dobrý", "tón", "múdry", "pán"):
        assert A.unlengthen(slovak._supertonic_lengthen(w)) == w


def test_ear_rows_pick_only_one_word_respellings(tmp_path):
    pages, sent = _pages(tmp_path)
    rows, skipped = A.ear_rows(pages, sent, date="2026-11-17")
    assert set(rows) == {"panikou", "satelity", "konštelácie"}
    r = rows["satelity"]
    assert (r["from"], r["say"], r["clip"], r["lever"], r["source"]) == ("satelyty", "satèlyty", "satèlyty", "grave", "ear")
    assert rows["konštelácie"]["from"] == "konšťelácie" and rows["konštelácie"]["say"] == "konštèlácie"   # no doubling
    assert rows["konštelácie"]["clip"] == "konštèlaácie"
    assert rows["panikou"]["from"] == "paňikou" and rows["panikou"]["say"] == "panykou"
    why = {s["item"]: s["reason"] for s in skipped}
    assert "rule" in why["p2:01"] and "rule" in why["p2:03"] and "no respelling" in why["p2:04"]
    assert "D17" in why["p3:03"] and "live" in why["p3:04"]


def test_engine_text_equals_the_clip_word(tmp_path):
    pages, sent = _pages(tmp_path)
    rows, _ = A.ear_rows(pages, sent)
    got = {v["word"]: v for v in A.verify_engine_text(rows)}
    assert got["satelity"]["engine_word"] == "satèlyty" and got["satelity"]["equal"]
    assert got["konštelácie"]["engine_word"] == "konštèlaácie" and got["konštelácie"]["equal"]
    assert got["panikou"]["equal"]
    assert A.with_rows is not None and "satèlyty" not in slovak.engine_fixes("satelity", "supertonic")   # patch undone


def test_edit_end():
    assert A.edit_end("satelyty", "satèlyty") == 4
    assert A.edit_end("noťebooky", "noTebooky") == 3
    assert A.edit_end("ab", "ab") is None and A.edit_end("ab", "abc") is None


def test_siblings_transfer_the_lever_at_the_same_site(tmp_path):
    pages, sent = _pages(tmp_path)
    rows, _ = A.ear_rows(pages, sent)
    freq = ["satelit 100", "satelitu 90", "satelitný 50", "satelity 80", "konštelácii 5", "konštelácia 9",
            "panika 10", "paniky 7"]
    sib, rep = A.sibling_rows(rows, freq, taken_from={"paňika": "panyka"})
    assert set(sib) == {"paniky"}                      # t/d/n before e: needs an ear, never a listener gate
    status = {x["form"]: x["status"] for x in rep}
    assert status["satelit"] == status["satelitu"] == status["konštelácii"] == "needs-ear"
    assert status["panika"] == "already-present" and status["satelitný"] == "dropped"
    assert "satèlytu" in next(x["reason"] for x in rep if x["form"] == "satelitu")
    assert sib["paniky"]["say"] == "panyky" and sib["paniky"]["from"] == "paňiky"


def _d(ok=False, before="WRONG", after="RIGHT", guard="pass", reasons=()):
    return dict(ok=ok, before=before, after=after, guard=guard, reasons=list(reasons))


def test_classify_gate_ear_needs_only_the_guard():
    assert A.classify_gate(_d(after="CANNOT_TELL", reasons=["(c) x"]), "ear")[:2] == (True, "ear")
    assert not A.classify_gate(_d(after="CANNOT_TELL", guard="fail", reasons=["(d) guard fail"]), "ear")[0]
    assert A.classify_gate(_d(ok=True), "ear-sibling")[:2] == (True, "gate")


def test_classify_gate_sibling_relaxed_only_for_listeners_disagree():
    dis = ["(a) live spelling not measured WRONG (CANNOT_TELL, listeners-disagree)",
           "(c) candidate word verdict CANNOT_TELL (listeners-disagree), fix_requires RIGHT"]
    assert A.classify_gate(_d(before="CANNOT_TELL", after="CANNOT_TELL", reasons=dis), "ear-sibling")[:2] == (True, "listeners-disagree")
    assert not A.classify_gate(_d(before="CANNOT_TELL", after="CANNOT_TELL", guard="fail", reasons=dis), "ear-sibling")[0]
    worse = dis + ["(b) site SOFT:t was RIGHT, candidate CANNOT_TELL"]
    assert not A.classify_gate(_d(before="CANNOT_TELL", after="CANNOT_TELL", reasons=worse), "ear-sibling")[0]
    wrong = ["(c) candidate site SOFT:t is WRONG", "(c) candidate word verdict WRONG, fix_requires RIGHT"]
    assert not A.classify_gate(_d(before="WRONG", after="WRONG", reasons=wrong), "ear-sibling")[0]
    nodis = ["(c) candidate word verdict CANNOT_TELL (no-truth), fix_requires RIGHT"]
    assert not A.classify_gate(_d(before="WRONG", after="CANNOT_TELL", reasons=nodis), "ear-sibling")[0]


def test_stage_ear_writes_only_the_staged_file_and_merges(tmp_path):
    pages, sent = _pages(tmp_path)
    freq = tmp_path / "freq.txt"
    freq.write_text("satelit 100\nsatelitu 90\npaniky 5\npanikou 4\n", encoding="utf-8")
    staged = tmp_path / "x.diff.staged.json"
    live = tmp_path / "x.diff.json"
    staged.write_text(json.dumps({"version": 1, "engine": "supertonic", "words": {
        "tunika": {"from": "tuňika", "say": "tunyka"}}}), encoding="utf-8")
    seen = []

    def detail(w, say):
        seen.append((w, say))
        if w == "paniky":                               # sibling the strict gate refuses and the ear cannot excuse
            return _d(before="WRONG", after="WRONG", reasons=["(c) candidate site SOFT:t is WRONG"])
        return _d(ok=True)
    rep = A.stage_ear(pages, sent, freq_path=freq, staged_path=staged, main_path=tmp_path / "none.json",
                      diff_path=live, detail_fn=detail)
    doc = json.loads(staged.read_text(encoding="utf-8"))["words"]
    assert "tunika" in doc and not live.exists()
    assert doc["satelity"]["source"] == "ear" and "satelitu" not in doc
    assert {x["form"] for x in rep["needs_ear"]} == {"satelit", "satelitu"}
    assert "paniky" not in doc and [r["word"] for r in rep["refused"]] == ["paniky"]
    assert all(v["equal"] for v in rep["engine_text"])
    assert "sentence" not in doc["satelity"]


def test_stage_ear_refuses_the_live_file(tmp_path):
    import pytest
    pages, sent = _pages(tmp_path)
    with pytest.raises(ValueError):
        A.stage_ear(pages, sent, staged_path=A.DIFF_FILE, detail_fn=lambda w, s: _d(ok=True), write=False)


def test_promote_uses_the_ear_gate_for_ear_rows_only(tmp_path, monkeypatch):
    staged, live = tmp_path / "s.json", tmp_path / "l.json"
    staged.write_text(json.dumps({"version": 1, "engine": "supertonic", "words": {
        "satelity": {"from": "satelyty", "say": "satèlyty", "source": "ear"}}}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(A, "ear_gate", lambda w, s, src, detail_fn=None: (calls.append(src) or (True, "ear", [])))
    A.promote(staged, live)
    assert calls == ["ear"] and json.loads(live.read_text(encoding="utf-8"))["words"]["satelity"]["say"] == "satèlyty"


def test_tdn_before_e_is_detected_for_every_ear_lever():
    assert A.tdn_before_e("satelyty", "satèlyty") and A.tdn_before_e("konšťelácie", "konštèlácie")
    assert A.tdn_before_e("noťebooky", "noTebooky")
    assert not A.tdn_before_e("paňikou", "panykou") and not A.tdn_before_e("techniky", "technyky")


def test_owner_override_passes_without_guard():
    from tools.sk_diff import apply as A

    def boom(word, say):
        raise AssertionError("no audio for an override")
    assert A.ear_gate("panikou", "paNikou", "ear", detail_fn=boom) == (True, "ear-override", [])


def test_override_never_covers_siblings():
    from tools.sk_diff import apply as A
    ok, mode, _ = A.ear_gate("panikou", "paNikou", "ear-sibling",
                             detail_fn=lambda w, s: {"ok": False, "guard": "fail", "reasons": ["guard fail"]})
    assert not ok and mode == "refused"
