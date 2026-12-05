"""tools/sk_diff/guard: synthetic log-prob arrays and fakes, no model, no audio."""
import numpy as np
import pytest

from tools.sk_diff import guard

VOCAB = {"<pad>": 0, "f": 1, "t": 2, "e": 3, "d": 4, "i": 5, "h": 6, "a": 7, "k": 8, "c": 9, "ɟ": 10,
         "v": 11, "o": 12}
TRUSTED = {"intruder": {"thr": 0.0, "status": "trusted"}, "fidelity": {"d": 0.5}}
UNTRUSTED = {"intruder": {"thr": 0.0, "status": "cannot-judge"}, "fidelity": {"d": 0.5}}


class FakeTruth:
    def __init__(self, sites=()):
        self.sites = list(sites)

    def expected(self, w, prev=None, nxt=None):
        if w == "vtedy":
            return {"phones": ["f", "t", "e", "d", "i"], "sites": self.sites}
        return {"phones": ["a"], "sites": []}


SOFT_SITE = {"index": 0, "class": "SOFT", "span": [1, 3], "letters": "te", "status": "hold-ear", "families": []}


def make_logp(seq, frames_per=3):
    """A path that says `seq` clearly: label frames separated by blanks."""
    rows = []
    for lab in seq:
        for _ in range(frames_per - 1):
            r = np.full(len(VOCAB), -20.0, dtype=np.float32)
            r[VOCAB[lab]] = -0.01
            rows.append(r)
        b = np.full(len(VOCAB), -20.0, dtype=np.float32)
        b[0] = -0.01
        rows.append(b)
    return np.stack(rows)


class FakeRenders:
    """audio(spell, plan) -> phone sequence that is 'said' for that spelling."""

    def __init__(self, audio, n=12):
        self.audio, self.n = audio, n

    def get(self, word, spell, combos=None):
        out = []
        for i in range(self.n):
            ci = i % 3
            plan = guard.plan_for(word, ci, FakeTruth(), VOCAB)
            out.append({"ci": ci, "voice": "F1", "take": i // 3, "logp": make_logp(self.audio(spell, plan))})
        return out


def say_expected(spell, plan):
    return list(plan["flat"])


def say_with_h(spell, plan):
    seq = list(plan["flat"])
    seq.insert(plan["off"] + 4, "h")
    return seq


_TRUTH = FakeTruth()


def run(word, spell, audio, th=TRUSTED, truth=None):
    return guard.check(word, spell, renders=FakeRenders(audio), truth=truth or _TRUTH, vocab=VOCAB,
                       thresholds=th)


def test_inserted_letters_and_plan():
    assert guard.inserted_letters("vtedy", "vtedhy") == [{"at": 4, "text": "h"}]
    assert guard.inserted_letters("vtedy", "vtèdy") == []
    assert guard.inserted_letters("audienciu", "auDienciu") == []
    assert guard.insertion_plan("vtedy", "vtedhy") == {"kind": "h", "units": [3], "why": ""}
    assert guard.insertion_plan("vtedy", "ftedy")["kind"] == "none"
    assert guard.insertion_plan("vtedy", "vted'y")["kind"] == "none"           # an apostrophe is no sound
    assert guard.insertion_plan("vtedy", "vtedky")["kind"] == "unsupported"
    assert guard.insertion_plan("vtedy", "vhtedy") == {"kind": "h", "units": [0], "why": ""}
    assert guard.insertion_plan("vtedy", "hvtedy")["kind"] == "unsupported"     # no consonant before it


def test_intruder_not_heard_is_ok_and_passes():
    r = run("vtedy", "vtedhy", say_expected)
    assert r["intruder"] == "ok" and r["fidelity"] == "ok" and r["verdict"] == "pass"
    assert r["intruder_margin"] < 0


def test_intruder_heard_fails():
    r = run("vtedy", "vtedhy", say_with_h)
    assert r["intruder"] == "heard" and r["verdict"] == "fail" and r["intruder_margin"] > 0


def test_cannot_judge_propagates_when_the_test_is_not_trusted():
    r = run("vtedy", "vtedhy", say_expected, th=UNTRUSTED)
    assert r["intruder"] == "cannot-judge" and r["fidelity"] == "ok" and r["verdict"] == "cannot-judge"
    # a measured failure still outranks cannot-judge
    bad = lambda spell, plan: (["k" if p == "t" else p for p in plan["flat"]]    # noqa: E731
                               if spell != "vtedy" else list(plan["flat"]))
    r = run("vtedy", "vtedhy", bad, th=UNTRUSTED)
    assert r["intruder"] == "cannot-judge" and r["fidelity"] == "worse" and r["verdict"] == "fail"
    # no thresholds at all: cannot-judge, not a crash
    r = run("vtedy", "vtedhy", say_expected, th={})
    assert r["verdict"] == "cannot-judge"


def test_not_applicable_when_nothing_is_inserted():
    r = run("vtedy", "ftedy", say_expected)
    assert r["intruder"] == "not-applicable" and r["verdict"] == "pass"
    r = run("vtedy", "ftedy", say_expected, th=UNTRUSTED)
    assert r["intruder"] == "not-applicable" and r["verdict"] == "pass"


def test_fidelity_worse_versus_ok_and_d_margin():
    wrong_t = lambda spell, plan: ["k" if p == "t" else p for p in plan["flat"]]   # noqa: E731
    audio = lambda spell, plan: wrong_t(spell, plan) if spell == "fkedy" else say_expected(spell, plan)  # noqa: E731
    r = run("vtedy", "fkedy", audio)
    assert r["fidelity"] == "worse" and r["verdict"] == "fail" and r["f_cand"] < r["f_raw"] - 0.5
    r = run("vtedy", "ftedy", say_expected)
    assert r["fidelity"] == "ok" and abs(r["f_cand"] - r["f_raw"]) < 1e-6
    r = run("vtedy", "fkedy", audio, th={**TRUSTED, "fidelity": {"d": 50.0}})     # a huge noise allowance
    assert r["fidelity"] == "ok"


def test_best_alternative_of_a_site_is_free_in_f():
    soft = lambda spell, plan: ["c" if p == "t" else p for p in plan["flat"]]      # noqa: E731
    audio = lambda spell, plan: soft(spell, plan) if spell == "ftedy" else say_expected(spell, plan)  # noqa: E731
    t_site, t_plain = FakeTruth([SOFT_SITE]), FakeTruth()      # kept alive: hear caches by id(truth)
    with_site = guard.check("vtedy", "ftedy", renders=FakeRenders(audio), truth=t_site,
                            vocab=VOCAB, thresholds=TRUSTED)
    no_site = guard.check("vtedy", "ftedy", renders=FakeRenders(audio), truth=t_plain, vocab=VOCAB,
                          thresholds=TRUSTED)
    assert with_site["fidelity"] == "ok" and no_site["fidelity"] == "worse"


def test_too_few_renders_cannot_judge():
    r = guard.check("vtedy", "ftedy", renders=FakeRenders(say_expected, n=3), truth=FakeTruth(), vocab=VOCAB,
                    thresholds=TRUSTED)
    assert r["fidelity"] == "cannot-judge" and r["verdict"] == "cannot-judge"


def test_noise_d_is_a_percentile_of_half_differences():
    rng = np.random.default_rng(1)
    fs = {"a": list(rng.normal(-1, 0.1, 30)), "b": list(rng.normal(-2, 0.1, 30)), "tiny": [0.0, 1.0]}
    res = guard.noise_d(fs, n_splits=100)
    assert res["n_words"] == 2 and 0.0 < res["d"] < 0.3
    assert guard.noise_d({"x": [1.0]})["d"] is None


def test_intruder_fit_and_trust_rule():
    obs = []
    for i in range(10):
        for v in ("F1", "M1", "F3", "M3"):
            obs.append({"word": f"p{i}", "truth": "heard", "voice": v, "take": 0, "frame": 0, "margin": 5.0 + i})
            obs.append({"word": f"n{i}", "truth": "silent", "voice": v, "take": 0, "frame": 0, "margin": -5.0 - i})
    f = guard.fit_intruder(obs)
    assert f["status"] == "trusted" and f["heldout"]["overall"] == 1.0 and -5 < f["thr"] < 5
    for o in obs:                                    # held-out voices disagree with the fit voices
        if o["voice"] in ("F3", "M3"):
            o["margin"] = -o["margin"]
    assert guard.fit_intruder(obs)["status"] == "cannot-judge"


def test_store_guard_adds_only_its_own_key(tmp_path):
    import json
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"schema": 1, "thresholds": {"SOFT": {"status": "trusted"}}}), encoding="utf-8")
    guard.store_guard({"intruder": {"thr": 1}}, p)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["guard"] == {"intruder": {"thr": 1}} and d["thresholds"] == {"SOFT": {"status": "trusted"}}


@pytest.fixture(autouse=True)
def _fresh_expected_cache():
    from tools.sk_diff import hear
    hear._EXP.clear()          # hear caches by id(truth); a freed fake's id can be reused by the next one
    yield
    hear._EXP.clear()
