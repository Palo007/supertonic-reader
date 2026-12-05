"""tools/sk_diff hear + calibrate pure parts: no model, synthetic log-probs, tiny vocab."""
import json
import math

import numpy as np
import pytest

from tools.sk_diff import calibrate, hear, truth

VOCAB = {"<pad>": 0, "d": 1, "ɟ": 2, "t": 3, "c": 4, "e": 5, "i": 6, "a": 7, "aː": 8, "n": 9, "ɲ": 10,
         "j": 11, "ja": 12, "p": 13, "b": 14, "k": 15, "o": 16, "r": 17, "u": 18, "m": 19, "s": 20}
PHONES = {"deti": ["d", "e", "t", "i"], "dnes": ["d", "n", "e", "s"], "mama": ["m", "a", "m", "a"],
          "dub": ["d", "u", "p"], "piatok": ["p", "j", "a", "t", "o", "k"], "mára": ["m", "a", "r", "a"],
          "ráno": ["r", "aː", "n", "o"]}
TRUSTED = {"SOFT": {"status": "trusted", "kinds": {}, "line": {"thr": 0.0, "dir": 1}},
           "LENGTH": {"status": "trusted", "kinds": {}, "line": {"thr": 0.0, "dir": 1}}}


def tr():
    return truth.Truth(e_fn=lambda w: list(PHONES.get(w, ["m", "a"])))


def logp_for(labs, vocab=VOCAB, per=3, extra_blank=1):
    """frames that put (almost) all mass on the label sequence, blank between labels"""
    V = max(vocab.values()) + 1
    rows = []
    for lab in labs:
        for _ in range(per):
            rows.append(vocab[lab])
        for _ in range(extra_blank):
            rows.append(0)
    lp = np.full((len(rows), V), math.log(0.01 / (V - 1)), dtype=np.float32)
    for t, i in enumerate(rows):
        lp[t, i] = math.log(0.99)
    return lp


def sentence_flat(*words):
    return [p for w in words for p in PHONES[w]]


def test_soft_label_in_audio_is_heard_soft_and_adjacent_sites_are_joint():
    # expected hard d/t (truth.E says d e t i), audio says ɟ e c i
    audio = ["ɟ", "e", "c", "i"]
    res = hear.hear_word(logp_for(audio), "deti", 0, vocab=VOCAB, thresholds=TRUSTED, truth=tr())
    soft = [r for r in res if r["class"] == "SOFT"]
    assert len(soft) == 2
    assert all(r["heard"] == "soft" and r["expected"] == "hard" for r in soft)
    assert all(r["joint"] for r in soft)
    assert all(r["margins"]["m"] > 3 for r in soft)


def test_hard_audio_is_heard_hard():
    res = hear.hear_word(logp_for(["d", "e", "t", "i"]), "deti", 0, vocab=VOCAB, thresholds=TRUSTED, truth=tr())
    assert [r["heard"] for r in res if r["class"] == "SOFT"] == ["hard", "hard"]


def test_alternative_with_unknown_label_is_unjudgeable():
    vocab = {k: v for k, v in VOCAB.items() if k not in ("c", "ɟ")}
    res = hear.hear_word(logp_for(["d", "e", "t", "i"], vocab), "deti", 0, vocab=vocab,
                         thresholds=TRUSTED, truth=tr())
    soft = [r for r in res if r["class"] == "SOFT"]
    assert soft and all(r["heard"] == "unjudgeable" and "no label" in r["reason"] for r in soft)


def test_untrusted_class_cannot_hear_but_reports_margins():
    th = {"SOFT": {"status": "trusted-low-n", "kinds": {}, "line": {"thr": 0.0, "dir": 1}}}
    res = hear.hear_word(logp_for(["ɟ", "e", "c", "i"]), "deti", 0, vocab=VOCAB, thresholds=th, truth=tr())
    assert all(r["heard"] == "cannot-hear" and r["margins"]["m"] is not None for r in res if r["class"] == "SOFT")
    res = hear.hear_word(logp_for(["ɟ", "e", "c", "i"]), "deti", 0, vocab=VOCAB, thresholds={}, truth=tr())
    assert all(r["heard"] == "cannot-hear" for r in res)


def test_per_kind_threshold_beats_class_line():
    th = {"SOFT": {"status": "trusted", "kinds": {"d": {"thr": 100.0, "dir": 1}, "t": {"thr": -100.0, "dir": 1}},
                   "line": {"thr": 0.0, "dir": 1}}}
    res = hear.hear_word(logp_for(["ɟ", "e", "c", "i"]), "deti", 0, vocab=VOCAB, thresholds=th, truth=tr())
    by = {r["subtype"]: r["heard"] for r in res if r["class"] == "SOFT"}
    assert by == {"d": "hard", "t": "soft"}


def test_length_site_and_target_found_by_index_with_punctuation():
    sent = 'Dnes, "mama"; potom ráno.'
    # words: dnes mama potom ráno -> index 3; ráno expected long á; audio says short a
    ctx = lambda w: PHONES.get(w, ["m", "a"])   # noqa: E731
    flat = ctx("dnes") + ctx("mama") + ["m", "a"] + ["r", "a", "n", "o"]
    res = hear.hear_word(logp_for(flat), sent, 3, vocab=VOCAB, thresholds=TRUSTED, truth=tr())
    ln = [r for r in res if r["class"] == "LENGTH"]
    assert len(ln) == 1 and ln[0]["expected"] == "long" and ln[0]["heard"] == "short"
    with pytest.raises(IndexError):
        hear.hear_word(logp_for(flat), sent, 9, vocab=VOCAB, thresholds=TRUSTED, truth=tr())


def test_hiatus_readings_include_composite_and_three_values():
    sp = hear.spec_for("HIATUS", "ia", ["j", "a"], VOCAB)
    tags = [t for t, _ in sp["readings"]]
    assert sp["expected"] == "diph" and sorted(set(tags)) == ["D", "G", "P"]
    assert ["ja"] in [r for _, r in sp["readings"]]
    audio = ["p", "i", "a", "t", "o", "k"]       # syllabic i: P reading
    lp = logp_for(audio)
    sc = hear.score_sites(lp, ["p", "j", "a", "t", "o", "k"],
                          [{"start": 1, "end": 3, "readings": sp["readings"]}], VOCAB)
    mg = hear.margins_of("HIATUS-iV", sc[0]["best"])
    assert mg["syl"] > 3


def test_greedy_decode_collapses_repeats_and_drops_blank():
    lp = logp_for(["d", "e"], per=3)
    assert hear.greedy_decode(lp, VOCAB) == ["d", "e"]


def test_fit_threshold_separates_two_poles():
    rng = np.random.default_rng(0)
    pos = list(rng.normal(3, 1, 200))
    neg = list(rng.normal(-3, 1, 200))
    thr, ba = calibrate.fit_threshold(pos, neg, 1)
    assert -1 < thr < 1 and ba > 0.97
    thr2, ba2 = calibrate.fit_threshold(neg, pos, -1)       # the pole sits below the line
    assert ba2 == pytest.approx(ba) and thr2 == pytest.approx(thr)


def test_wilson_ci_sanity():
    lo, hi = calibrate.wilson(40, 40)
    assert 0.90 < lo < 0.92 and hi == pytest.approx(1.0)
    lo, hi = calibrate.wilson(9, 10)
    assert lo < 0.9 < hi and 0.55 < lo < 0.60
    assert calibrate.wilson(0, 0) == (0.0, 1.0)
    lo, hi = calibrate.wilson(50, 100)
    assert lo < 0.5 < hi and abs((0.5 - lo) - (hi - 0.5)) < 1e-9


def test_status_rule_and_sha_stability():
    ev = {"n": 80, "overall": 0.912, "ci95": [0.83, 0.957], "agree": {"a": 0.825, "b": 1.0}}
    assert calibrate.status_of(ev) == "trusted" and calibrate.weak_poles(ev) == ["a"]
    assert calibrate.status_of({"n": 40, "overall": 0.95, "ci95": [0.835, 0.986], "agree": {}}) == "trusted"
    assert calibrate.status_of({"n": 80, "overall": 0.688, "ci95": [0.58, 0.78], "agree": {}}) == "cannot-hear"
    assert calibrate.status_of({"n": 10, "overall": 0.9, "ci95": [0.6, 0.98], "agree": {}}) == "cannot-hear"
    th = {"X": {"status": "trusted", "weak_pole": "a", "kinds": {"k": {"thr": 1.0}}, "line": {"thr": 0}}}
    assert calibrate.numeric_block(th) == {"X": {"kinds": {"k": {"thr": 1.0}}, "line": {"thr": 0}}}
    b1 = {"X": {"status": "trusted", "kinds": {"a": {"thr": 1.0}}}}
    b2 = json.loads(json.dumps(b1))
    assert calibrate.sha_of(b1) == calibrate.sha_of(b2) and len(calibrate.sha_of(b1)) == 64
