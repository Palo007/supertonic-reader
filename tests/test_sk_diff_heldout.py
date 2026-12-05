"""tools/sk_diff/heldout.py with fakes only: no model, no render, no perl."""
import json

import pytest

from tools.sk_diff import heldout as H
from tools.sk_diff import verdict as V


class FakeTruth:
    def __init__(self, table):
        self.table = table

    def expected(self, w, prev=None, nxt=None, context=None, inherit=True):
        return self.table[w]


def site(cls, letters, agreed, status="auto", fams=("E", "W")):
    return {"class": cls, "letters": letters, "agreed": agreed, "status": status, "families": list(fams)}


def clip(voice, ci, exp, **heard):
    return {"voice": voice, "take": 0, "ci": ci, "rendered": True, "expected": exp, "heard": heard}


def test_wilson_matches_known_value():
    lo, hi = H.wilson(27, 30)
    assert abs(lo - 0.7438) < 2e-3 and abs(hi - 0.9654) < 2e-3
    assert H.wilson(0, 0) == (0.0, 1.0)


def test_gate_needs_all_three_and_enough_words():
    assert H.gate_ok(0.95, 0.85, 0.7, 30)
    assert not H.gate_ok(0.95, 0.85, 0.7, 24)
    assert H.gate_ok(0.95, 0.85, 0.7, 20, min_words=20)
    assert not H.gate_ok(0.89, 0.85, 0.7, 30)
    assert not H.gate_ok(0.95, 0.79, 0.7, 30)
    assert not H.gate_ok(0.95, 0.85, 0.59, 30)
    assert not H.gate_ok(None, 0.0, 0.0, 30)


def test_classify_cells():
    tr = FakeTruth({
        "dedina": {"loan": False, "loan_score": 0.0, "sites": [site("SOFT", "de", "soft")]},
        "ten": {"loan": False, "sites": [site("SOFT", "te", "hard")]},
        "deti": {"loan": False, "sites": [site("SOFT", "di", "soft")]},
        "nie": {"loan": False, "sites": [site("SOFT", "nie", "soft")]},
        "tunel": {"loan": True, "sites": [site("SOFT", "ne", "hard", fams=("W", "R"))]},
        "tunely": {"loan": True, "sites": [site("SOFT", "ne", "hard", fams=("R", "L"))]},
        "dve": {"loan": False, "sites": [site("SOFT", "de", "soft"), site("SOFT", "ti", "soft")]},
        "kde": {"loan": False, "sites": [site("SOFT", "de", "soft", status="conflict")]},
        "hradne": {"loan": False, "sites": [site("SOFT", "ne", "hard", fams=("W", "G"))]},
        "soft_g": {"loan": False, "sites": [site("SOFT", "ne", "soft", fams=("E", "G"))]},
    })
    assert H.classify(tr, "dedina")["cell"] == "soft_e"
    assert H.classify(tr, "ten")["cell"] == "hard_e"
    assert H.classify(tr, "deti")["cell"] == "soft_i"
    assert H.classify(tr, "nie") is None            # ie diphthong is not a plain e site
    assert H.classify(tr, "tunel")["cell"] == "loan_hard"
    assert H.classify(tr, "tunely") is None         # settled only with L (R+L): not W/C/U
    assert H.classify(tr, "dve") is None            # two SOFT sites: ambiguous
    assert H.classify(tr, "kde") is None            # not auto
    assert H.classify(tr, "hradne")["has_G"] is True and H.classify(tr, "hradne")["cell"] == "hard_e"
    assert H.classify(tr, "soft_g") is None         # a soft cell never rests on G


def test_voice_sites_unique_letters_and_auto_only():
    tr = FakeTruth({"vtak": {"sites": [site("VOICE", "b", "voiceless"), site("VOICE", "d", "voiced", status="hold-ear"),
                                       site("VOICE", "v", "f"), site("VOICE", "z", "voiced", fams=("E", "L"))]},
                    "dup": {"sites": [site("VOICE", "b", "voiceless"), site("VOICE", "b", "voiceless")]}})
    got = H.voice_sites(tr, "vtak")
    assert [(g["letters"], g["value"]) for g in got] == [("b", "voiceless")]
    assert got[0]["kind"] == "assim"
    assert H.voice_sites(tr, "dup") == []


def test_g2p_label_needs_one_to_one_alignment():
    assert H.g2p_label(["f", "t", "a:", "k"], ["v", "t", "á", "k"], 0) == "voiceless"
    assert H.g2p_label(["d", "U", "p"], ["d", "u", "b"], 2) == "voiceless"
    assert H.g2p_label(["J\\", "E"], ["d", "e"], 0) == "voiced"
    assert H.g2p_label(["a"], ["a", "b"], 0) is None


def test_word_decision_uses_verdict_functions():
    ok = [clip("F3", 0, "soft", phones="soft", probe="soft") for _ in range(6)]
    d = H.word_decision(ok, ("phones", "probe"))
    assert d["verdict"] == V.RIGHT and d["fractions"] == {"phones": 1.0, "probe": 1.0}
    bad = [clip("F3", 0, "soft", phones="hard", probe="hard") for _ in range(6)]
    assert H.word_decision(bad, ("phones", "probe"))["verdict"] == V.WRONG
    split = [clip("F3", 0, "soft", phones="soft", probe="hard") for _ in range(6)]
    d = H.word_decision(split, ("phones", "probe"))
    assert d["verdict"] == V.CANNOT_TELL and d["reason"] == V.R_DISAGREE
    unstable = ok[:3] + [clip("F3", 0, "soft", phones="hard", probe="soft")] * 3
    assert H.word_decision(unstable, ("phones", "probe"))["reason"] == V.R_UNSTABLE
    silent = [clip("F3", 0, "soft", phones="soft", probe=None) for _ in range(4)]
    assert H.word_decision(silent, ("phones", "probe"))["verdict"] == V.CANNOT_TELL


def test_clip_decision():
    L = ("phones", "probe")
    assert H.clip_decision(clip("F3", 0, "soft", phones="soft", probe="soft"), L) == "right"
    assert H.clip_decision(clip("F3", 0, "soft", phones="hard", probe="hard"), L) == "wrong"
    assert H.clip_decision(clip("F3", 0, "soft", phones="soft", probe="hard"), L) == "split"
    assert H.clip_decision(clip("F3", 0, "soft", phones="soft", probe=None), L) is None
    assert H.clip_decision(clip("F3", 0, "soft", phones="cannot-hear", probe="soft"), L) is None


def rec(word, answers, exp="soft"):
    return {"word": word, "clips": [clip(v, 0, exp, phones=a[0], probe=a[1]) for v, a in answers]}


def test_cell_stats_accuracy_coverage_and_wilson():
    L = ("phones", "probe")
    right = [rec(f"r{i}", [("F3", ("soft", "soft")), ("M3", ("soft", "soft")), ("F2", ("soft", "soft"))]) for i in range(26)]
    wrong = [rec("w", [("F3", ("hard", "hard")), ("M3", ("hard", "hard")), ("F2", ("hard", "hard"))])]
    split = [rec(f"s{i}", [("F3", ("soft", "hard")), ("M3", ("soft", "hard"))]) for i in range(3)]
    st = H.cell_stats(right + wrong + split, L)
    b = st["both_agree_word"]
    assert (b["right"], b["wrong"], b["cannot_tell"], b["answered"]) == (26, 1, 3, 27)
    assert b["accuracy"] == round(26 / 27, 3) and b["coverage"] == round(27 / 30, 3)
    assert b["wilson"][0] == round(H.wilson(26, 27)[0], 3)
    assert st["gate_pass"] is True and st["n_words"] == 30
    assert set(st["per_voice"]) == {"F3", "M3", "F2"}
    assert st["clip_level"]["split"] == 6
    few = H.cell_stats(right[:10], L)
    assert few["gate_pass"] is False                      # fewer than 25 words


def test_cell_stats_drops_words_whose_expected_varies_between_carriers():
    r = {"word": "x", "clips": [clip("F3", 0, "voiced", phones="voiced", letters="voiced"),
                                clip("F3", 1, "voiceless", phones="voiced", letters="voiced")]}
    st = H.cell_stats([r], ("phones", "letters"))
    assert st["n_words"] == 0 and st["excluded_context_varies"] == 1


def test_cell_stats_single_listener_majority():
    rows = [rec("a", [("F3", ("soft", "hard"))] * 3), rec("b", [("F3", ("hard", "hard"))] * 3)]
    st = H.cell_stats(rows, ("phones", "probe"))
    assert st["single_listener_word"]["phones"]["k"] == 1 and st["single_listener_word"]["phones"]["n"] == 2
    assert st["single_listener_word"]["probe"]["k"] == 0


def test_site_clips_picks_the_site_key():
    clips = [{"voice": "F3", "take": 0, "index": 3, "sentence": "s",
              "res": {"SOFT|te|0": {"expected": "soft", "heard": {"phones": "soft"}}}},
             {"voice": "M3", "take": 0, "index": 3, "sentence": "s", "res": None}]
    out = H.site_clips(clips, "SOFT", "te", 0)
    assert out[0]["expected"] == "soft" and out[0]["rendered"] and out[1]["rendered"] is False


def test_disk_guard():
    assert H.disk_guard(0, lambda: 5.0) == 0
    assert H.disk_guard(100, lambda: 0.1) == 100               # not due yet: no check, no raise
    with pytest.raises(H.DiskLow):
        H.disk_guard(0, lambda: 1.49)
    with pytest.raises(H.DiskLow):
        H.disk_guard(H.DISK_EVERY, lambda: 1.0)
    assert H.disk_guard(H.DISK_EVERY, lambda: 9.0) == 0


def test_plan_entries_conditions_and_ids():
    items = {"cells": {"soft_e": [{"word": "kde", "letters": "de"}],
                       "loan_hard": [{"word": "tunel", "letters": "ne", "row": True}, {"word": "klinika", "letters": "ni", "row": False}],
                       "voice_voiced": [{"word": "kde", "letters": "d"}]}}
    ids = [e["id"] for e in H.plan_entries(items)]
    assert ids == ["soft_e|kde|raw", "loan_hard|tunel|fixed", "loan_hard|tunel|unfixed", "loan_hard|klinika|live",
                   "voice_voiced|kde#d|raw"]


def test_run_all_resumes_and_stops_on_low_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "RUN", tmp_path / "run.jsonl")
    monkeypatch.setattr(H, "append_run", lambda r, path=None: (tmp_path / "run.jsonl").open("a", encoding="utf-8").write(json.dumps(r) + "\n"))
    monkeypatch.setattr(H, "load_run", lambda path=None: {json.loads(l)["id"]: json.loads(l) for l in
                                                           (tmp_path / "run.jsonl").read_text().splitlines()} if (tmp_path / "run.jsonl").exists() else {})
    entries = [{"id": f"soft_e|w{i}|raw", "cell": "soft_e", "cond": "raw", "item": {}} for i in range(3)]
    seen = []
    r = H.run_all(entries=entries, runner=lambda e: seen.append(e["id"]) or {"id": e["id"], "cell": "soft_e", "cond": "raw"},
                  free_fn=lambda: 9.0, log=lambda *_: None)
    assert r["status"] == "done" and len(seen) == 3
    r = H.run_all(entries=entries, runner=lambda e: seen.append(e["id"]), free_fn=lambda: 9.0, log=lambda *_: None)
    assert len(seen) == 3                                       # nothing re-run
    entries2 = entries + [{"id": "soft_e|w9|raw", "cell": "soft_e", "cond": "raw", "item": {}}]
    r = H.run_all(entries=entries2, runner=lambda e: seen.append(e["id"]), free_fn=lambda: 1.0, log=lambda *_: None)
    assert r["status"] == "disk-low" and len(seen) == 3


def test_proposal_restricts_to_passing_cells():
    def cell(acc, lo, cov, n=30, gate=True):
        return {"n_words": n, "gate_pass": gate, "both_agree_word": {"accuracy": acc, "wilson": [lo, 1.0], "coverage": cov,
                                                                      "right": 1, "wrong": 0, "cannot_tell": 0}}
    cells = {"soft_e/raw": cell(0.5, 0.3, 0.7, gate=False), "hard_e/raw": cell(0.97, 0.88, 0.8),
             "soft_i/raw": cell(0.97, 0.88, 0.8), "hard_y/raw": cell(0.97, 0.88, 0.8),
             "loan_hard/app_now": cell(0.97, 0.88, 0.8), "voice_voiced/raw": cell(0.9, 0.8, 0.7),
             "voice_voiceless/raw": cell(0.9, 0.8, 0.7)}
    p = H.proposal(cells)
    assert p["applied"] is False
    assert "soft_e" in p["SOFT"]["rule"] and "CANNOT_TELL for: soft_e" in p["SOFT"]["rule"]
    assert p["VOICE"]["rule"] == "both-agree"


def test_ud_counts_and_candidate_stream(tmp_path):
    f = tmp_path / "x.conllu"
    f.write_text("# c\n1\tTeraz\tteraz\tADV\t_\t_\t0\troot\t_\t_\n2\t.\t.\tPUNCT\t_\t_\t1\tp\t_\t_\n"
                 "3\tTeraz\tteraz\tADV\t_\t_\t0\troot\t_\t_\n4\tIvan\tIvan\tPROPN\t_\t_\t0\troot\t_\t_\n", encoding="utf-8")
    c = H.ud_counts([f])
    assert c == {"teraz": 2}
    got = list(H.candidate_stream({"kniha", "nebo"}, c, ["teraz", "kniha", "xx", "nebo"]))
    assert got == [("teraz", "ud", 2), ("kniha", "freq", 1), ("nebo", "freq", 3)]


def test_rec_wraps_ear_and_records_answers():
    class Ear:
        def hear(self, c):
            return {("SOFT", "te", 0): {"expected": "soft", "heard": {"phones": "soft", "probe": "soft"}}}

        marker = 7

    class C:
        voice, take, index, sentence = "F3", 0, 3, "s"

    r = H.Rec(Ear())
    assert r.marker == 7
    r.hear(C())
    assert H.site_clips(r.clips, "SOFT", "te", 0)[0]["heard"]["probe"] == "soft"
