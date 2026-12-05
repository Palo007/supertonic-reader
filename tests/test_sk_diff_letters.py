import numpy as np
import pytest

from tools.sk_diff import letters as L

VOCAB = {"<blk>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "▁": 4, "a": 5, "b": 6, "ť": 7, "t": 8, "i": 9, "y": 10,
         "á": 11, "d": 12, "e": 13, "h": 14, "c": 15, "n": 16}


def test_normalize_and_strict_ids(tmp_path):
    assert L.normalize("Dnes, ČÍTAM  slovo-ťa!") == "dnes čítam slovo ťa"
    assert L.text_ids("ab, ab", VOCAB) == [5, 6, 4, 5, 6]
    with pytest.raises(L.LetterError):
        L.text_ids("abq", VOCAB)
    with pytest.raises(L.LetterError):
        L.text_ids("a1", VOCAB)
    p = tmp_path / "vocab.txt"
    p.write_text("<blk> 0\n▁ 4\nť 7\n", encoding="utf-8")
    assert L.load_vocab(p) == {"<blk>": 0, "▁": 4, "ť": 7}


def test_soft_pairs():
    u = ["t", "i", "c", "h", "ý"]
    assert L.soft_pair(u, 0) == ("tichý", "tychý", "i")
    assert L.soft_pair(["n", "í", "z"], 0) == ("níz", "nýz", "i")
    assert L.soft_pair(["d", "e", "ň"], 0, "A") == ("ďeň", "deň", "e")
    assert L.soft_pair(["d", "e", "ň"], 0, "B") == ("deň", "dyeň", "e")
    assert L.soft_pair(["t", "y", "p"], 0) == ("tip", "typ", "y")
    assert L.soft_pair(["t", "a", "n"], 0) == ("ťan", "tan", "a")
    assert L.soft_pair(["t", "r", "a"], 0) is None
    assert L.soft_pair(["a", "t"], 1) is None


def test_other_pairs():
    assert L.length_pair(["m", "á", "m"], 1) == ("mám", "mam")
    assert L.length_pair(["m", "a", "m"], 1) == ("mám", "mam")
    assert L.length_pair(["m", "m"], 0) is None
    assert L.hiatus_pair(["v", "ia", "c"], 1) == ("vijac", "viac")
    assert L.hiatus_pair(["a", "b"], 0) is None
    assert L.voice_pair(["b", "a"], 0) == ("ba", "pa")
    assert L.voice_pair(["h", "a"], 0) == ("ha", "cha")
    assert L.voice_pair(["ch", "a"], 0) == ("ha", "cha")
    assert L.voice_pair(["dž", "a"], 0) == ("dža", "ča")
    assert L.voice_pair(["a"], 0) is None
    assert L.lsoft_pair("ľad", 0) == ("ľad", "lad")
    assert L.lsoft_pair("lad", 0) == ("ľad", "lad")
    assert L.lsoft_pair("lad", 1) is None
    assert L.pair_for("LSOFT", ["l", "a", "d"], 0) == ("ľad", "lad", "")
    assert L.replace_slot("Čítam, slovo tam.", 1, "ťam") == "Čítam, ťam tam."


def _letters(tmp_path):
    d = tmp_path / "model"
    d.mkdir(exist_ok=True)
    (d / "vocab.txt").write_text("\n".join(f"{t} {i}" for t, i in VOCAB.items()), encoding="utf-8")
    return L.Letters(model_dir=d, cache_dir=tmp_path)     # no session is opened


def test_ctc_toy_lattice(tmp_path):
    lt = _letters(tmp_path)
    lp = np.full((4, 3), np.log(1e-6), dtype=np.float32)
    for t, c in enumerate([1, 0, 2, 2]):             # a, blank, b, b
        lp[t, c] = np.log(0.999)
    good = lt.ctc(lp, [1, 2])
    bad = lt.ctc(lp, [2, 1])
    assert good > -0.1 and bad < -10
    assert lt.ctc(lp, [1, 1, 1, 1, 1]) == float("-inf")      # longer than the frames allow
    assert lt.blank == 0


def test_status_rule():
    assert L.status_rule(0.95, 0.85) == "trusted"
    assert L.status_rule(0.95, 0.79) == "cannot-hear"
    assert L.status_rule(0.89, 0.85) == "cannot-hear"
    assert L.status_rule(None, None) == "cannot-hear"
    assert L.status_rule(0.90, 0.80) == "trusted"


def test_agreement_rule():
    pv = {f"w{i}": dict(verdict="soft", truth="soft", right=i != 0, sub="", group="soft") for i in range(4)}
    lv = {f"w{i}": dict(verdict="soft" if i != 1 else "hard", truth="soft", right=i != 1, sub="", group="soft")
          for i in range(4)}
    pv["w0"]["verdict"] = "hard"
    a = L.agreement(pv, lv)
    assert (a["both_right"], a["only_phones_right"], a["only_letters_right"], a["both_wrong"]) == (2, 1, 1, 0)
    assert a["agree_rule"]["answered"] == 2 and a["agree_rule"]["accuracy"] == 1.0
    assert a["agree_rule"]["coverage"] == 0.5


def test_logprob_cache_key_and_greedy(tmp_path):
    lt = _letters(tmp_path)
    p = tmp_path / "wav" / "abc.wav"
    cp = lt._cache_path(p)
    assert cp.parent == tmp_path / "logp_letters" and cp.name.startswith("abc.") and cp.suffix == ".npz"
    lp = np.full((5, len(VOCAB)), -20.0, dtype=np.float32)
    ids = [lt.vocab["d"], 0, lt.vocab["n"], lt.vocab["▁"], lt.vocab["e"]]
    for t, i in enumerate(ids):
        lp[t, i] = -0.01
    assert lt.greedy_tokens(lp) == "dn e"


# ---------------------------------------------------------------- anchored decision
def test_anchor_spellings_force_soft_and_use_the_project_hard_levers():
    sp = L.anchor_spellings(["t", "u", "n", "i", "k", "a"], 2)
    assert sp["soft"] == "tuňika" and sp["hard"]["y"] == "tunyka" and sp["hard"]["cap"] == "tuNika"
    sp = L.anchor_spellings(["n", "e", "k"], 0)
    assert sp["soft"] == "ňek" and sp["hard"]["è"] == "nèk"
    assert L.anchor_spellings(["t", "y", "p"], 0)["soft"] == "ťip"
    assert L.anchor_spellings(["t", "y", "p"], 0)["hard"]["raw"] == "typ"
    assert L.anchor_spellings(["b", "e", "š", "t", "ie"], 3)["hard"]["y"] == "beštye"
    assert L.anchor_spellings(["t", "r", "a"], 0) is None and L.anchor_spellings(["a", "t"], 1) is None


def test_hs_margin_flips_the_sign_and_keeps_none():
    assert L.hs_margin(2.5) == -2.5 and L.hs_margin(None) is None and L.hs_margin(float("nan")) is None


@pytest.mark.parametrize("m_test,want", [(-10.0, "soft"), (-1.0, "hard"), (3.0, "hard"), (-12.0, "soft"),
                                          (-6.0, None)])
def test_anchored_decide_position_between_the_anchors(m_test, want):
    # soft anchor -10, hard anchor -2: the offset (spelling memory) is in all three numbers
    r = L.anchored_decide(m_test, -10.0, -2.0, delta=2.0, band=0.1)
    assert r["decision"] == want


def test_anchored_decide_no_answer_reasons():
    assert L.anchored_decide(-5, -10, -9, delta=2.0, band=0.0)["reason"] == "no-separation"
    assert L.anchored_decide(-5, -2, -10, delta=0.0, band=0.0)["reason"] == "no-separation"       # inverted anchors
    assert L.anchored_decide(None, -10, -2, 2.0, 0.1)["reason"] == "no-clips"
    assert L.anchored_decide(-6.0, -10, -2, 2.0, 0.1)["reason"] == "dead-band"
    assert L.anchored_decide(-6.0, -10, -2, 2.0, 0.0)["decision"] == "hard"      # p == 0.5 exactly, band 0 -> hard


def test_constant_offset_cancels():
    for off in (0.0, -9.0, 14.5):
        r = L.anchored_decide(-1 + off, -10 + off, -2 + off, 2.0, 0.1)
        assert r["decision"] == "hard" and r["p"] == pytest.approx(1.125)


def test_anchored_uses_medians_over_clips_and_all_hard_levers():
    site = {"units": ["t", "u", "n", "i", "k", "a"], "k": 2}
    clips = ["c1", "c2", "c3"]
    marg = {"c1": -9.0, "c2": -1.0, "c3": -2.0}                      # median test -2.0
    anchors = {"tuňika": -10.0, "tunyka": -1.0, "tuNika": -3.0}  # soft -10; hard median(-1,-3 x3) = -2

    def margin_of(c):
        return marg[c] if c in marg else anchors[c[1]]

    def anchor_clip_of(c, spell):
        return None if spell == "missing" else (c, spell)

    r = L.anchored("tunika", site, clips, {"delta": 2.0, "band": 0.1}, margin_of=margin_of, anchor_clip_of=anchor_clip_of)
    assert (r["m_test"], r["m_soft"], r["m_hard"]) == (-2.0, -10.0, -2.0)
    assert r["decision"] == "hard" and r["n"] == {"test": 3, "soft": 3, "hard": 6}
    r = L.anchored("tunika", site, clips, None, margin_of=margin_of, anchor_clip_of=anchor_clip_of)
    assert r["decision"] is None and r["reason"] == "medians-only" and r["m_hard"] == -2.0


def test_anchored_without_any_anchor_clip_gives_no_answer():
    site = {"units": ["t", "u", "n", "i", "k", "a"], "k": 2}
    r = L.anchored("tunika", site, ["c"], {"delta": 1.0, "band": 0.1}, margin_of=lambda c: -3.0,
                   anchor_clip_of=lambda c, s: None)
    assert r["decision"] is None and r["reason"] == "no-clips"
    r = L.anchored("zzz", {"units": ["z", "z", "z"], "k": 0}, ["c"], None, margin_of=lambda c: 0.0,
                   anchor_clip_of=lambda c, s: c)
    assert r["reason"] == "no-anchor"


def test_score_decisions_and_the_anchored_gate():
    rows = [("soft", "soft")] * 9 + [("hard", "hard")] * 9 + [("hard", "soft"), ("soft", None), ("hard", None)]
    sc = L.score_decisions(rows)
    assert (sc["n"], sc["answered"], sc["correct"]) == (21, 19, 18)
    assert sc["coverage"] == pytest.approx(19 / 21, abs=1e-3) and sc["poles"]["soft"]["answered"] == 9
    assert not L.anchored_gate(sc)                                   # 18/19 answered right: Wilson lower bound ~0.75 < 0.80
    good = L.score_decisions([("soft", "soft")] * 20 + [("hard", "hard")] * 20)
    assert L.anchored_gate(good)
    low_cov = L.score_decisions([("soft", "soft")] * 10 + [("hard", None)] * 10)
    assert not L.anchored_gate(low_cov)
    assert not L.anchored_gate(L.score_decisions([("soft", None)]))


def test_fit_anchored_picks_on_fit_items_only():
    mk = lambda truth, mt: {"truth": truth, "m_test": mt, "m_soft": -10.0, "m_hard": -2.0}
    fit = {"B": [mk("soft", -9.5)] * 12 + [mk("hard", -2.5)] * 12 + [mk("soft", -6.0)],
           "A": [mk("soft", -3.0)] * 12 + [mk("hard", -9.0)] * 12}           # A is wrong-way round
    r = L.fit_anchored(fit, ("B", "A"))
    assert r["contrast"] == "B" and r["reached_fit_objective"] and r["delta"] is not None
    # the ambiguous item (p = 0.5) must be left unanswered by the chosen band
    assert r["fit"]["coverage"] == pytest.approx(24 / 25) and r["fit"]["accuracy"] == 1.0
