"""tools/sk_diff/sweep.py with fakes: no model, no real data files."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from tools.sk_diff import apply as A
from tools.sk_diff import cache
from tools.sk_diff import fixsearch as F
from tools.sk_diff import sweep as S

WORD_RE = re.compile(r"[^\W\d_]+")


# ---------------------------------------------------------------- fakes
class FakeTruth:
    """expected(word): one SOFT site at the first t/d/n before e/i; `table` overrides."""

    def __init__(self, table=None):
        self.table = table or {}

    def expected(self, word):
        if word in self.table:
            return {"sites": self.table[word]}
        sites = []
        for i, c in enumerate(word[:-1]):
            if c in "tdn" and word[i + 1] in "eéií":
                sites.append(site(i, word[i:i + 2]))
        return {"sites": sites}


def site(start, letters, status="auto", agreed="hard", fams=("C", "R")):
    return {"class": "SOFT", "span": [start, start + 2], "letters": letters, "status": status,
            "agreed": agreed, "families": list(fams)}


class FakeEngine:
    """soft unless the text holds one of the markers (then hard); wav[0] carries the answer."""

    def __init__(self, markers=()):
        self.markers = tuple(markers)
        self.calls = 0

    def validate_text(self, text):
        return True, []

    def synthesize(self, text, voice, lang, total_steps=None):
        self.calls += 1
        hard = any(m in text for m in self.markers)
        return SimpleNamespace(wav=np.full(800, 0.1 if hard else 0.9, dtype=np.float32),
                               sample_rate=16000)


class FakeJudge:
    def logprobs(self, wav, sr):
        return np.array([[float(wav[0])]], dtype=np.float32)


class FakeScorer:
    def __init__(self, extra_soft=()):
        self.judge = FakeJudge()
        self.extra_soft = extra_soft          # positions that are always heard soft

    def __call__(self, lp, sentence, word, slot):
        soft = float(lp[0, 0]) > 0.5
        out = []
        for k in range(len(F.sites(word))):
            s = soft if k not in self.extra_soft else True
            out.append((s, 1.0 if s else -1.0))
        return out


@pytest.fixture(autouse=True)
def _plain_pipeline(monkeypatch):
    monkeypatch.setattr(cache, "pipeline_text", lambda s: s)


def hear_for(soft_words):
    def fn(lp, sentence, slot):
        w = WORD_RE.findall(sentence)[slot].lower()
        return [{"class": "SOFT", "index": 0, "heard": "soft" if w in soft_words else "hard"}]
    return fn


def rows_of(*words):
    return [{"word": w, "count": 100 - i, "rank": i + 1} for i, w in enumerate(words)]


# ---------------------------------------------------------------- 1. candidate filter
def test_candidate_filter():
    freq = rows_of("tunel", "tuneli", "tenis", "tek", "Tunel", "kredencov", "bezpečnosť",
                   "audienciu", "tunelxxxxxxxx", "tunik", "denne", "sedem", "tunely")
    truth = FakeTruth({
        "tenis": [site(0, "te", status="hold-ear", agreed="hard", fams=("C",))],   # not auto
        "denne": [site(0, "de", agreed="soft")],                                 # auto, but soft
        "tunik": [site(2, "ni", fams=("U", "R"))],                               # user votes, no Czech
    })
    loans = {"tunel", "tuneli", "tenis", "tek", "kredencov", "bezpečnosť", "audienciu",
             "tunelxxxxxxxx", "tunik", "denne", "tunely"}
    cands, st = S.find_candidates(
        freq, truth, fixed={"tuneli"}, gold_words={"audienciu"}, skip={"tunely"},
        loan_fn=lambda w: 0.9 if w in loans else 0.1)
    assert [c["word"] for c in cands] == ["tunel", "kredencov"]
    assert st["qualified"] == 2
    assert st["fixed"] == 1 and st["gold"] == 1 and st["staged"] == 1
    assert st["not_loan"] == 1                                     # sedem
    assert st["no_auto_hard"] == 4                                  # tenis, bezpečnosť, tunik, denne
    assert cands[0]["sites"][0]["auto_hard"] and cands[0]["loan_score"] == 0.9


def test_candidate_cap_and_qualified_count():
    words = ["tunel" + "abcdefgh"[i % 8] * (i // 8 + 1) for i in range(30)]
    words = [w[:10] for w in words]
    words = sorted(set(words))
    cands, st = S.find_candidates(rows_of(*words), FakeTruth(), loan_fn=lambda w: 1.0, limit=5)
    assert st["qualified"] == len(words) and len(cands) == 5
    assert [c["word"] for c in cands] == words[:5]


def test_top_rank_and_length_bounds(tmp_path):
    p = tmp_path / "freq.txt"
    p.write_text("\n".join(f"w{i} {1000 - i}" for i in range(10)) + "\n", encoding="utf-8")
    assert len(S.load_freq_rows(p, top=4)) == 4
    assert S.load_freq_rows(p, top=4)[-1]["rank"] == 4
    cands, _ = S.find_candidates(rows_of("ten", "tenisovaniaxxxx"), FakeTruth(),
                                 loan_fn=lambda w: 1.0)
    assert cands == []


# ---------------------------------------------------------------- 2. flag rule
def test_flag_rule_majority_of_judged_renders(tmp_path):
    cands, _ = S.find_candidates(rows_of("tunel", "kredenc", "tenis"), FakeTruth(),
                                 loan_fn=lambda w: 1.0)
    det, tot = S.detect(cands, engine=FakeEngine(), judge=FakeJudge(),
                        hear_fn=hear_for({"tunel", "tenis"}), cache_dir=tmp_path)
    assert det["tunel"]["flagged"] and det["tenis"]["flagged"] and not det["kredenc"]["flagged"]
    assert det["tunel"]["flagged_starts"] == [2]
    assert det["tunel"]["sites"][0]["soft_frac"] == 1.0
    assert tot == {"renders": 4, "failed": 0}               # 1 sentence x 2 voices x 2 takes


def test_flag_needs_a_majority(tmp_path):
    state = {"n": 0}

    def fn(lp, sentence, slot):
        state["n"] += 1
        return [{"class": "SOFT", "index": 0, "heard": "soft" if state["n"] % 2 else "hard"}]
    cands, _ = S.find_candidates(rows_of("tunel"), FakeTruth(), loan_fn=lambda w: 1.0)
    det, _ = S.detect(cands, engine=FakeEngine(), judge=FakeJudge(), hear_fn=fn, cache_dir=tmp_path)
    assert det["tunel"]["sites"][0]["soft_frac"] == 0.5 and not det["tunel"]["flagged"]


def test_unjudged_renders_do_not_count(tmp_path):
    def fn(lp, sentence, slot):
        return [{"class": "SOFT", "index": 0, "heard": "cannot-hear"}]
    cands, _ = S.find_candidates(rows_of("tunel"), FakeTruth(), loan_fn=lambda w: 1.0)
    det, _ = S.detect(cands, engine=FakeEngine(), judge=FakeJudge(), hear_fn=fn, cache_dir=tmp_path)
    assert not det["tunel"]["flagged"]


def test_packing_three_per_sentence():
    ps = S.pack_sentences(["a1", "b2", "c3", "d4"])
    assert len(ps) == 2 and ps[0]["real"] == 3 and ps[1]["real"] == 1
    assert ps[0]["sentence"] == "A1, b2, c3, to sú slová."


# ---------------------------------------------------------------- 3. levers
def test_lever_per_vowel():
    assert S.lever_spelling("tunika", [2]) == "tunyka"
    assert S.lever_spelling("panír", [2]) == "panýr"
    assert S.lever_spelling("tunel", [2]) == "tunèl"
    assert S.lever_spelling("éra", [0]) is None
    assert S.lever_spelling("déli", [0]) is None                 # é has no lever


def test_multi_site_same_lever_at_every_site():
    assert S.lever_spelling("nekropoli", [0, 7]) == "nèkropoly"
    assert S.cap_spelling("tunelen", [2, 4]) == "tuNeLen"
    c = S.make_candidates("tenedi", [2, 4])
    assert [x["label"] for x in c] == ["lever", "cap"] and len(c) == 2
    assert c[0]["spell"] == "tenèdy" and c[1]["spell"] == "teNeDi"


def test_cap_is_inner_only_and_candidates_are_at_most_two():
    assert S.cap_spelling("tunel", [2]) == "tuNel"
    assert S.cap_spelling("denne", [0]) is None
    assert [c["label"] for c in S.make_candidates("denne", [0])] == ["lever"]
    assert [c["spell"] for c in S.make_candidates("audienciu", [2])] == ["audyenciu", "auDienciu"]
    assert S.make_candidates("tunelé", [2])[0]["spell"] == "tunèlé"


# ---------------------------------------------------------------- measurement
def _search(markers, tmp_path, extra_soft=()):
    return F.Search(engine=FakeEngine(markers), scorer_factory=lambda: FakeScorer(extra_soft),
                    cache_dir=tmp_path), FakeEngine


def _cand(word):
    cands, _ = S.find_candidates(rows_of(word), FakeTruth(), loan_fn=lambda w: 1.0)
    return cands[0]


def test_search_passes_with_lever_and_goes_to_30(tmp_path):
    search, _ = _search(("unèl",), tmp_path)
    saved = (F.EXPECT.get("tunel"), F.ALL_EXPECT.get("tunel"))
    rec = S.search_word(_cand("tunel"), [2], search, F)
    assert rec["status"] == "pass" and rec["best"]["spell"] == "tunèl"
    assert rec["best"]["n"] == 30 and rec["best"]["right_frac"] == 1.0
    labels = {c["label"]: c for c in rec["candidates"]}
    assert labels["lever"]["stage1"]["n"] == 12 and labels["cap"]["stage1"]["right_frac"] == 0.0
    assert "stage2" not in labels["cap"]
    assert F.EXPECT.get("tunel") == saved[0] and F.ALL_EXPECT.get("tunel") == saved[1]   # restored


def test_search_fails_when_nothing_helps(tmp_path):
    search, _ = _search((), tmp_path)
    rec = S.search_word(_cand("tunel"), [2], search, F)
    assert rec["status"] == "failed" and rec["best"]["pass"] is False
    assert rec["best"]["n"] == 12                                    # never promoted to 30


def test_unflagged_site_worse_than_raw_fails(tmp_path):
    word = "tenero"                                                  # sites at 0 (te) and 2 (ne)
    truth = FakeTruth({word: [site(0, "te"), site(2, "ne", status="hold-ear", agreed="hard",
                                                   fams=("C",))]})
    cand = S.find_candidates(rows_of(word), truth, loan_fn=lambda w: 1.0)[0][0]

    class Raw(FakeScorer):
        # the unflagged position is soft exactly when the flagged one is hard (candidate renders)
        def __call__(self, lp, sentence, w, slot):
            out = super().__call__(lp, sentence, w, slot)
            cand_render = not out[0][0]
            return [out[0], (cand_render, 1.0 if cand_render else -1.0)]
    search = F.Search(engine=FakeEngine(("ènero",)), scorer_factory=lambda: Raw(), cache_dir=tmp_path)
    rec = S.search_word(cand, [0], search, F)
    assert rec["raw"] is not None
    assert rec["status"] == "failed" and rec["candidates"][0]["unflagged_worse"]


def test_unflagged_site_equal_to_raw_passes(tmp_path):
    word = "tenero"
    truth = FakeTruth({word: [site(0, "te"), site(2, "ne", status="hold-ear", agreed="hard",
                                                   fams=("C",))]})
    cand = S.find_candidates(rows_of(word), truth, loan_fn=lambda w: 1.0)[0][0]
    search = F.Search(engine=FakeEngine(("ènero",)),
                      scorer_factory=lambda: FakeScorer(extra_soft=(1,)), cache_dir=tmp_path)
    rec = S.search_word(cand, [0], search, F)
    assert rec["status"] == "pass" and rec["best"]["spell"] == "tènero"
    assert rec["raw"]["n"] == 12


def test_not_worse_tolerance():
    raw = {"n": 12, "soft_frac": [0.5, 0.2]}
    un = [{"pos": 1, "start": 4, "want": "H"}]
    assert S.not_worse({"soft_frac": [0.0, 0.35]}, raw, un)[0]
    assert not S.not_worse({"soft_frac": [0.0, 0.4]}, raw, un)[0]
    assert S.not_worse({"soft_frac": [0.0, 0.0]}, raw, [{"pos": 1, "start": 4, "want": "S"}])[0] is False
    assert S.not_worse({"soft_frac": [0.0, 0.0]}, None, [])[0]


# ---------------------------------------------------------------- 4. staging, run, caps
def _setup(tmp_path, staged=None, diff=None, main=None):
    for name, rows in (("main", main), ("diff", diff), ("staged", staged)):
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"version": 1, "words": rows or {}}, ensure_ascii=False), encoding="utf-8")
    return {"main_path": tmp_path / "main.json", "diff_path": tmp_path / "diff.json",
            "staged_path": tmp_path / "staged.json", "out_path": tmp_path / "out.json"}


def _run(tmp_path, words, flagged, markers, froms=None, **kw):
    paths = kw.pop("paths")
    kw.setdefault("guard_fn", lambda w, say: {"verdict": "pass"})
    kw.setdefault("gate_fn", lambda w, say: (True, []))
    return S.run(freq_rows=rows_of(*words), truth=FakeTruth(), engine=FakeEngine(markers),
                 judge=FakeJudge(), hear_fn=hear_for(set(flagged)),
                 scorer_factory=lambda: FakeScorer(),
                 check_positions=lambda ws: None,
                 soften_from=(lambda w: ((froms or {}).get(w, w[:2] + "ň" + w[3:]), "")),
                 cache_dir=tmp_path / "cache", loan_fn=lambda w: 1.0, gold_words=set(),
                 **paths, **kw)


def test_staged_rows_are_added_and_existing_kept(tmp_path):
    old = {"tunika": {"from": "tuňika", "say": "tunyka", "class": "SOFT_OVER", "lemma": "tunik",
                      "lever": "y", "source": "sk_diff", "date": "2026-11-16"}}
    paths = _setup(tmp_path, staged=old)
    out = _run(tmp_path, ["tunel", "kredenc"], ["tunel"], ("unèl",), paths=paths)
    doc = json.loads(paths["staged_path"].read_text(encoding="utf-8"))
    assert doc["words"]["tunika"] == old["tunika"]
    row = doc["words"]["tunel"]
    assert row["say"] == "tunèl" and row["from"] == "tuňel" and row["lemma"] == "tunel"
    assert row["class"] == "SOFT_OVER" and row["source"] == "sk_diff.sweep" and row["date"] == "2026-11-16"
    assert row["lever"] == "è" and row["renders"] == 30 and row["right_frac"] == 1.0
    assert out["staged_rows_before"] == 1 and out["staged_rows_after"] == 2
    assert [s["word"] for s in out["staged"]] == ["tunel"]
    assert json.loads(paths["out_path"].read_text(encoding="utf-8"))["staged"][0]["say"] == "tunèl"
    assert not [l for l in S.summary(out) if len(l) > 200] and len(S.summary(out)) <= 20


def test_collision_with_main_diff_and_batch_is_rejected(tmp_path):
    paths = _setup(tmp_path,
                   main={"other": {"from": "tuňel", "say": "x"}},
                   diff={"third": {"from": "kreňenc", "say": "y"}})
    out = _run(tmp_path, ["tunel", "kredenc", "tenero", "tenera"],
               ["tunel", "kredenc", "tenero", "tenera"], ("unèl", "redèc", "ènero", "ènera"),
               froms={"tunel": "tuňel", "kredenc": "kreňenc", "tenero": "same", "tenera": "same"},
               paths=paths)
    rej = {r["word"]: r["reason"] for r in out["rejected"]}
    assert "tunel" in rej and "kredenc" in rej                       # main / diff `from`
    assert "tenero" in rej or "tenera" in rej                        # shared inside the batch
    doc = json.loads(paths["staged_path"].read_text(encoding="utf-8"))
    assert "tunel" not in doc["words"] and "kredenc" not in doc["words"]


def test_caps_limit_and_search_cap(tmp_path):
    words = ["tunel", "tunela", "tunelu", "tunele", "tunelo"]
    paths = _setup(tmp_path)
    out = _run(tmp_path, words, words, ("unèl",), paths=paths, limit=4, search_cap=2)
    assert len(out["candidates"]) == 4 and out["candidate_stats"]["qualified"] == 5
    assert len(out["measurements"]) == 2
    assert out["not_searched"] == ["tunelu", "tunele"]               # most frequent first, then cut
    assert out["detect_totals"]["renders"] == 8                      # 2 sentences x 4


def test_detect_only_writes_nothing_to_staged(tmp_path):
    paths = _setup(tmp_path, staged={"x": {"from": "x", "say": "y"}})
    before = paths["staged_path"].read_bytes()
    out = _run(tmp_path, ["tunel"], ["tunel"], ("unèl",), paths=paths, detect_only=True)
    assert paths["staged_path"].read_bytes() == before and out["measurements"] == {}
    assert out["candidates"][0]["detection"]["flagged"]


def test_staged_keys_are_not_candidates(tmp_path):
    paths = _setup(tmp_path, staged={"tunel": {"from": "tuňel", "say": "tunèl"}})
    out = _run(tmp_path, ["tunel", "kredenc"], ["tunel", "kredenc"], ("redèc",), paths=paths)
    assert [c["word"] for c in out["candidates"]] == ["kredenc"]


def test_add_rows_creates_file_and_keeps_fields(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"version": 1, "engine": "supertonic", "note": "n", "words": {"a": {"from": "a"}}}),
                 encoding="utf-8")
    assert S.add_rows(p, {"b": {"from": "b"}}, gate_fn=lambda w, s: (True, [])) == 2
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["note"] == "n" and list(d["words"]) == ["a", "b"]


def test_a_row_the_guard_does_not_pass_is_not_staged(tmp_path):
    paths = {"main_path": tmp_path / "main.json", "diff_path": tmp_path / "diff.json",
             "staged_path": tmp_path / "staged.json", "out_path": tmp_path / "out.json"}
    out = _run(tmp_path, ["tunel", "kredenc"], ["tunel"], ("unèl",), paths=paths,
               guard_fn=lambda w, say: {"verdict": "fail"})
    assert out["staged"] == []
    assert any("guard fail" in r["reason"] for r in out["rejected"])
    assert not paths["staged_path"].exists() or json.loads(
        paths["staged_path"].read_text(encoding="utf-8"))["words"] == {}
