"""tools/sk_diff.verdict with fakes only: fake truth, fake ear (both listeners), tmp_path files."""
import json

import pytest

from tools.sk_diff import check, hear, verdict as V

TRUST = {"classes": {
    "SOFT": {"rule": "both-agree", "listeners": ["phones", "letters"]},
    "VOICE": {"rule": "both-agree", "listeners": ["phones", "letters"]},
    "LENGTH": {"rule": "cannot-tell"},
}, "selftest": {"min_match": 0.9}}


class FakeTruth:
    """expected(word) -> sites from a table {word: [(class, letters, status)]}."""

    def __init__(self, table):
        self.table = table

    def expected(self, word, prev=None, nxt=None):
        sites = [{"index": i, "class": c, "letters": l, "status": st, "span": [i, i + 1], "families": [],
                  "derived": False} for i, (c, l, st) in enumerate(self.table.get(word, []))]
        return {"phones": ["a"], "sites": sites, "loan": None}


class FakeEar:
    """hear(clip) -> per site key: phones/letters decisions from `plan[(class, letters)] = (phones, letters)` lists
    indexed by clip number (so tests can make a site flip between clips)."""

    def __init__(self, plan, expected="soft"):
        self.plan, self.expected, self.n = plan, expected, 0
        self.items_seen = 0

    def hear(self, clip):
        i = self.n
        self.n += 1
        out = {}
        for (cls, letters), (ph, le) in self.plan.items():
            out[(cls, letters, 0)] = {"expected": self.expected, "status": "auto",
                                      "heard": {"phones": ph[i % len(ph)], "letters": le[i % len(le)]}}
        return out

    def decide_item(self, item):
        self.items_seen += 1
        return item["decide"]


def ctx_for(table, ear, st_ok=True, trust=None):
    hear._EXP.clear()      # hear._expected memoizes on id(truth); a freed FakeTruth's id can be reused
    return V.Ctx(truth=FakeTruth(table), trust=trust or TRUST, ear=ear, text_fn=lambda s, ci, sp: f"{s}|{sp}",
                 selftest_fn=lambda: {"ok": st_ok, "match": {"phones": 1.0, "letters": 1.0}, "n": 40})


def run(word, table, plan, st_ok=True, expected="soft"):
    return V.verdict(word, takes=2, voices=("F1",), ctx=ctx_for(table, FakeEar(plan, expected), st_ok))


S = ["soft"]
H = ["hard"]


# ---------------------------------------------------------------- rule table
def test_rule_table():
    assert V.rule_of(TRUST, "SOFT")["listeners"] == ["phones", "letters"]
    assert V.rule_of(TRUST, "LENGTH") is None            # cannot-tell
    assert V.rule_of(TRUST, "HIATUS") is None            # not listed
    real = V.load_trust()
    assert V.rule_of(real, "SOFT")
    assert not any(V.rule_of(real, c) for c in ("VOICE", "LENGTH", "HIATUS", "LSOFT"))
    assert V.rule_of(real, "SOFT")["untrusted_vowels"] == ["e", "é"]


def test_soft_site_before_e_is_untrusted_but_before_i_is_judged():
    trust = {**TRUST, "classes": {**TRUST["classes"], "SOFT": {**TRUST["classes"]["SOFT"],
                                                               "untrusted_vowels": ["e", "é"]}}}
    table = {"w": [("SOFT", "ti", "auto"), ("SOFT", "ne", "auto")]}
    ear = FakeEar({("SOFT", "ti"): (S, S), ("SOFT", "ne"): (S, S)})
    r = V.verdict("w", takes=1, voices=("F1",), ctx=ctx_for(table, ear, trust=trust))
    sites = {x["letters"]: x for x in r["words"][0]["sites"]}
    assert sites["ti"]["verdict"] == "RIGHT"
    assert sites["ne"]["verdict"] == "CANNOT_TELL" and sites["ne"]["reason"] == "class-untrusted"
    assert r["words"][0]["verdict"] == "RIGHT" and r["words"][0]["unchecked"]


@pytest.mark.parametrize("fracs,want", [
    ({"phones": 1.0, "letters": 1.0}, ("RIGHT", None)),
    ({"phones": 0.75, "letters": 0.9}, ("RIGHT", None)),
    ({"phones": 0.0, "letters": 0.25}, ("WRONG", None)),
    ({"phones": 1.0, "letters": 0.0}, ("CANNOT_TELL", "listeners-disagree")),
    ({"phones": 0.5, "letters": 1.0}, ("CANNOT_TELL", "unstable")),
    ({"phones": 0.26, "letters": 0.0}, ("CANNOT_TELL", "unstable")),
    ({"phones": 0.74, "letters": 1.0}, ("CANNOT_TELL", "unstable")),
    ({"phones": None, "letters": 1.0}, ("CANNOT_TELL", "listeners-disagree")),
])
def test_decide_site(fracs, want):
    assert V.decide_site(fracs) == want


def test_fraction_ignores_unheard_clips():
    assert V.fraction(["soft", "hard", "cannot-hear", None, "soft"], "soft") == (2 / 3, 3)
    assert V.fraction(["cannot-hear"], "soft") == (None, 0)


def test_letters_decision_follows_the_threshold_line():
    e = {"thr": 1.0, "dir": 1}
    assert V.letters_heard(2.0, e, "SOFT") == "soft" and V.letters_heard(0.0, e, "SOFT") == "hard"
    assert V.letters_heard(2.0, {"thr": 1.0, "dir": -1}, "VOICE") == "voiceless"
    assert V.letters_heard(None, e, "SOFT") is None


# ---------------------------------------------------------------- site and word verdicts
def test_class_rules_and_reasons_per_site():
    table = {"w": [("SOFT", "ti", "auto"), ("LENGTH", "ú", "auto"), ("VOICE", "v", "conflict")]}
    r = run("w", table, {("SOFT", "ti"): (S, S)})
    sites = {s["class"]: s for s in r["words"][0]["sites"]}
    assert sites["SOFT"]["verdict"] == "RIGHT"
    assert (sites["LENGTH"]["verdict"], sites["LENGTH"]["reason"]) == ("CANNOT_TELL", "class-untrusted")
    assert (sites["VOICE"]["verdict"], sites["VOICE"]["reason"]) == ("CANNOT_TELL", "no-truth")
    w = r["words"][0]
    assert (w["verdict"], w["reason"]) == ("CANNOT_TELL", "no-truth")      # an undecided site blocks RIGHT
    assert w["unchecked"] == ["LENGTH:ú"]


def test_word_right_with_only_untrusted_extras():
    r = run("w", {"w": [("SOFT", "ti", "auto"), ("LENGTH", "ú", "auto")]}, {("SOFT", "ti"): (S, S)})
    w = r["words"][0]
    assert w["verdict"] == "RIGHT" and w["unchecked"] == ["LENGTH:ú"]
    assert r["exit"] == 0


def test_word_wrong_if_any_site_wrong():
    table = {"w": [("SOFT", "ti", "auto"), ("VOICE", "z", "auto")]}
    r = run("w", table, {("SOFT", "ti"): (S, S), ("VOICE", "z"): (H, H)})
    assert r["words"][0]["verdict"] == "WRONG" and r["exit"] == 1


def test_only_untrusted_sites_is_cannot_tell_class_untrusted():
    r = run("w", {"w": [("LENGTH", "ú", "auto")]}, {})
    assert (r["words"][0]["verdict"], r["words"][0]["reason"]) == ("CANNOT_TELL", "class-untrusted")
    assert r["exit"] == 2


def test_no_sites_at_all_is_no_truth():
    r = run("w", {}, {})
    assert (r["words"][0]["verdict"], r["words"][0]["reason"]) == ("CANNOT_TELL", "no-truth")


def test_listeners_disagree_and_unstable_through_the_clips():
    r = run("w", {"w": [("SOFT", "ti", "auto")]}, {("SOFT", "ti"): (S, H)})
    assert r["words"][0]["sites"][0]["reason"] == "listeners-disagree"
    # phones alternate right/wrong over the clips: right-fraction 0.5 -> unstable
    r = run("w", {"w": [("SOFT", "ti", "auto")]}, {("SOFT", "ti"): (["soft", "hard"], S)})
    assert r["words"][0]["sites"][0]["reason"] == "unstable"
    assert r["exit"] == 2


def test_clips_are_the_same_for_both_listeners_and_counted_like_check():
    ear = FakeEar({("SOFT", "ti"): (S, S)})
    V.verdict("w", takes=2, voices=("F1", "M1"), ctx=ctx_for({"w": [("SOFT", "ti", "auto")]}, ear))
    assert ear.n == 3 * 2 * 2                      # three carriers x voices x takes, one hear() per clip
    assert V.TAKES == check.TAKES and V.VOICES == check.VOICES and V.CARRIER_SLOT == check.CARRIER_SLOT


def test_no_listening_when_no_site_needs_it():
    ear = FakeEar({})
    V.verdict("w", ctx=ctx_for({"w": [("LENGTH", "ú", "auto")]}, ear))
    assert ear.n == 0


def test_sentence_mode_lists_words_without_sites():
    table = {"dnes": [("SOFT", "ne", "auto")]}
    r = V.verdict("Dnes je deň.", takes=1, voices=("F1",), ctx=ctx_for(table, FakeEar({("SOFT", "ne"): (S, S)})))
    assert [w["word"] for w in r["words"]] == ["dnes"] and r["no_sites"] == ["je", "deň"]
    assert r["exit"] == 0


def test_plain_output_shape():
    r = run("w", {"w": [("SOFT", "ti", "auto")]}, {("SOFT", "ti"): (S, S)})
    assert V.format_lines(r) == ["w | RIGHT | - | SOFT:ti=RIGHT"]


# ---------------------------------------------------------------- exit codes
def test_exit_codes():
    right, wrong, ct = {"verdict": "RIGHT"}, {"verdict": "WRONG"}, {"verdict": "CANNOT_TELL"}
    assert V.exit_code([right, right]) == 0
    assert V.exit_code([right, ct]) == 2
    assert V.exit_code([ct, wrong]) == 1
    assert V.exit_code([]) == 2
    assert V.exit_code([right], selftest_ok=False) == 3


def test_failed_selftest_makes_everything_cannot_tell_and_exit_3():
    ear = FakeEar({("SOFT", "ti"): (S, S)})
    r = V.verdict("w", takes=1, voices=("F1",), ctx=ctx_for({"w": [("SOFT", "ti", "auto")]}, ear, st_ok=False))
    w = r["words"][0]
    assert (w["verdict"], w["reason"]) == ("CANNOT_TELL", "selftest-failed")
    assert w["sites"][0]["reason"] == "selftest-failed" and r["exit"] == 3 and ear.n == 0


# ---------------------------------------------------------------- self-test
SHAS = {"phones_model": "aa", "letters_model": "bb", "thresholds": {"phones": "t1"}, "trust": "tr"}


def canary(n=10, bad=0):
    items = [{"decide": {"phones": "soft", "letters": "soft"}, "expected": {"phones": "soft", "letters": "soft"}}
             for _ in range(n)]
    for it in items[:bad]:
        it["expected"] = {"phones": "hard", "letters": "soft"}
    return {"shas": SHAS, "items": items}


def test_selftest_pass_and_threshold():
    assert V.selftest(FakeEar({}), canary(), SHAS)["ok"]
    r = V.selftest(FakeEar({}), canary(10, bad=1), SHAS, 0.9)          # 9/10 = 0.9 passes
    assert r["ok"] and r["match"]["phones"] == 0.9
    r = V.selftest(FakeEar({}), canary(10, bad=2), SHAS, 0.9)          # 0.8 fails
    assert not r["ok"] and "phones match 0.8 < 0.9" in r["why"]


def test_selftest_fails_on_model_sha_change_and_empty_canary():
    r = V.selftest(FakeEar({}), canary(), {**SHAS, "letters_model": "zz"})
    assert not r["ok"] and not r["models_equal"]
    assert not V.selftest(FakeEar({}), {"shas": SHAS, "items": []}, SHAS)["ok"]


@pytest.mark.parametrize("change", [{"trust": "other"}, {"thresholds": {"phones": "t2"}}, {"phones_model": "zz"}])
def test_selftest_fails_on_trust_or_thresholds_or_phones_sha_change(change):
    r = V.selftest(FakeEar({}), canary(), {**SHAS, **change})
    assert not r["ok"] and r["why"] and "sha changed" in r["why"][0]
    assert r["trust_equal"] == ("trust" not in change) and r["thresholds_equal"] == ("thresholds" not in change)


def test_selftest_probe_weights_sha_is_checked_when_the_canary_pins_it():
    c = {**canary(), "shas": {**SHAS, "probe_weights": "p1"}}
    assert V.selftest(FakeEar({}), c, {**SHAS, "probe_weights": "p1"})["ok"]
    assert not V.selftest(FakeEar({}), c, {**SHAS, "probe_weights": "p2"})["ok"]


class NoLettersEar(FakeEar):
    def available(self, listener):
        return listener != "letters"

    def decide_item(self, item):
        got = super().decide_item(item)
        return {k: v for k, v in got.items() if k != "letters"}      # a missing model decides nothing


def test_selftest_skips_a_missing_listener_and_reports_it():
    r = V.selftest(NoLettersEar({}), canary(), {**SHAS, "letters_model": "None+None"})
    assert r["ok"] and r["missing"] == ["letters:listener-missing"] and "letters" not in r["match"]
    r = V.selftest(FakeEar({}), canary(), {**SHAS, "letters_model": "None+None"})     # present listener: sha counts
    assert not r["ok"] and r["missing"] == []


def test_verdict_voice_is_listener_missing_while_soft_keeps_working():
    table = {"w": [("SOFT", "ti", "auto"), ("VOICE", "z", "auto")], "v": [("VOICE", "z", "auto")]}
    trust = {**TRUST, "classes": {**TRUST["classes"], "SOFT": {"rule": "both-agree", "listeners": ["phones"]}}}
    ear = NoLettersEar({("SOFT", "ti"): (S, S)})
    hear._EXP.clear()
    ctx = V.Ctx(truth=FakeTruth(table), trust=trust, ear=ear, text_fn=lambda s_, ci, sp: f"{s_}|{sp}",
                selftest_fn=lambda: {"ok": True, "n": 40})
    r = V.verdict("w", takes=2, voices=("F1",), ctx=ctx)
    sites = {x["class"]: x for x in r["words"][0]["sites"]}
    assert sites["SOFT"]["verdict"] == "RIGHT" and sites["VOICE"]["reason"] == "listener-missing"
    assert r["words"][0]["verdict"] == "CANNOT_TELL" and r["words"][0]["reason"] == "listener-missing"
    n_before = ear.n
    r = V.verdict("v", takes=2, voices=("F1",), ctx=ctx)
    assert r["words"][0]["reason"] == "listener-missing" and ear.n == n_before     # no listening for it


def test_realear_available_follows_the_model_files(monkeypatch, tmp_path):
    from tools.sk_diff import letters as L
    monkeypatch.setattr(L, "MODEL_DIR", tmp_path)
    ear = V.RealEar()
    assert not ear.available("letters") and ear.available("phones")
    (tmp_path / "model.onnx").write_bytes(b"x")
    (tmp_path / "model.onnx.data").write_bytes(b"x")
    assert ear.available("letters")


def test_ensure_selftest_caches_a_fresh_pass_and_reruns_on_sha_change(tmp_path):
    cp, sp = tmp_path / "canary.json", tmp_path / "selftest.json"
    cp.write_text(json.dumps(canary()), encoding="utf-8")
    ear = FakeEar({})
    ctx = V.Ctx(trust=TRUST, ear=ear)
    kw = dict(canary_path=cp, cache_path=sp)
    assert V.ensure_selftest(ctx, shas_fn=lambda: SHAS, **kw)["ok"] and ear.items_seen == 10
    assert V.ensure_selftest(ctx, shas_fn=lambda: SHAS, **kw)["ok"] and ear.items_seen == 10      # fresh pass reused
    res = V.ensure_selftest(ctx, shas_fn=lambda: {**SHAS, "phones_model": "new"}, **kw)
    assert not res["ok"] and ear.items_seen == 20                                                   # replayed, fails
    assert not V.ensure_selftest(ctx, shas_fn=lambda: SHAS, canary_path=tmp_path / "none.json", cache_path=sp)["ok"]


def test_file_sha_follows_content_and_memoises(tmp_path):
    p, memo = tmp_path / "m.bin", tmp_path / "memo.json"
    p.write_bytes(b"one")
    a = V.file_sha(p, memo)
    assert a == V.file_sha(p, memo) and len(a) == 12
    p.write_bytes(b"three")
    assert V.file_sha(p, memo) != a


# ---------------------------------------------------------------- the gate
def vres(word_verdict, sites):
    return {"words": [{"word": "w", "verdict": word_verdict, "reason": None,
                       "sites": [{"class": "SOFT", "letters": k, "occ": 0, "verdict": v, "reason": None}
                                 for k, v in sites.items()]}]}


def gate(live, cand, guard="pass"):
    return V.gate_detail("w", "x", verdict_fn=lambda w, spell=None: live if spell is None else cand,
                         guard_fn=lambda w, s: {"verdict": guard})


def test_gate_accepts_a_real_fix():
    d = gate(vres("WRONG", {"ti": "WRONG", "ne": "RIGHT"}), vres("RIGHT", {"ti": "RIGHT", "ne": "RIGHT"}))
    assert d["ok"] and d["reasons"] == [] and (d["before"], d["after"]) == ("WRONG", "RIGHT")


def test_gate_a_live_must_be_measured_wrong():
    for v in ("RIGHT", "CANNOT_TELL"):
        d = gate(vres(v, {"ti": v}), vres("RIGHT", {"ti": "RIGHT"}))
        assert not d["ok"] and d["reasons"][0].startswith("(a)")


def test_gate_b_candidate_must_fix_every_wrong_site_and_keep_the_right_ones():
    live = vres("WRONG", {"ti": "WRONG", "ne": "RIGHT"})
    d = gate(live, vres("WRONG", {"ti": "RIGHT", "ne": "WRONG"}))
    assert not d["ok"] and any("ne was RIGHT, candidate WRONG" in r for r in d["reasons"])
    d = gate(live, vres("CANNOT_TELL", {"ti": "RIGHT", "ne": "CANNOT_TELL"}))
    assert not d["ok"] and any("ne was RIGHT, candidate CANNOT_TELL" in r for r in d["reasons"])
    d = gate(live, vres("WRONG", {"ti": "CANNOT_TELL", "ne": "RIGHT"}))
    assert not d["ok"] and any("ti was WRONG" in r for r in d["reasons"])


def test_gate_c_guard_must_pass():
    live, cand = vres("WRONG", {"ti": "WRONG"}), vres("RIGHT", {"ti": "RIGHT"})
    for g in ("fail", "cannot-judge"):
        d = gate(live, cand, g)
        assert not d["ok"] and d["reasons"] == [f"(d) guard {g}"]
    d = V.gate_detail("w", "x", verdict_fn=lambda w, spell=None: live if spell is None else cand,
                      guard_fn=lambda w, s: 1 / 0)
    assert not d["ok"] and d["guard"].startswith("error")


def test_gate_tuple_form():
    ok, why = V.gate("w", "x", verdict_fn=lambda w, spell=None: vres("RIGHT", {"ti": "RIGHT"}),
                     guard_fn=lambda w, s: {"verdict": "pass"})
    assert not ok and why


def test_gate_m1_a_cannot_tell_site_must_not_become_wrong():
    live = vres("WRONG", {"ti": "WRONG", "ne": "CANNOT_TELL"})
    d = gate(live, vres("WRONG", {"ti": "RIGHT", "ne": "WRONG"}))
    assert not d["ok"] and any("ne was CANNOT_TELL, candidate WRONG" in r for r in d["reasons"])


def test_gate_m1_any_candidate_site_wrong_even_one_the_live_spelling_lacks():
    d = gate(vres("WRONG", {"ti": "WRONG"}), vres("WRONG", {"ti": "RIGHT", "extra": "WRONG"}))
    assert not d["ok"] and any("candidate site SOFT:extra is WRONG" in r for r in d["reasons"])


def test_gate_m1_candidate_word_verdict_must_be_right():
    live = vres("WRONG", {"ti": "WRONG", "ne": "CANNOT_TELL"})
    cand = vres("CANNOT_TELL", {"ti": "RIGHT", "ne": "CANNOT_TELL"})
    cand["words"][0]["reason"] = "unstable"
    d = gate(live, cand)
    assert not d["ok"] and d["after"] == "CANNOT_TELL"
    assert any("candidate word verdict CANNOT_TELL (unstable)" in r for r in d["reasons"])
    assert gate(live, vres("RIGHT", {"ti": "RIGHT", "ne": "CANNOT_TELL"}))["ok"]     # word RIGHT: unchecked sites do not block


def test_gate_measures_the_live_spelling_with_the_row_under_test_removed(tmp_path, monkeypatch):
    import slovak
    monkeypatch.setattr(slovak, "_FIXES_DIR", tmp_path)
    monkeypatch.setattr(slovak, "_fixes", {})
    (tmp_path / "sk_fixes.test.diff.json").write_text(
        json.dumps({"words": {"tunel": {"from": "tuňel", "say": "tunèl"}, "other": {"from": "zzz", "say": "yyy"}}}),
        encoding="utf-8")
    seen = {}

    def vf(w, spell=None):
        seen[spell] = slovak.engine_fixes("tuňel zzz", "test")
        return vres("WRONG" if spell is None else "RIGHT", {"ti": "WRONG" if spell is None else "RIGHT"})
    monkeypatch.setattr(V, "ENGINE", "test")
    orig = slovak._load_fixes
    d = V.gate_detail("tunel", "x", verdict_fn=vf, guard_fn=lambda w, s: {"verdict": "pass"})
    assert d["ok"] and seen[None] == "tuňel yyy"                  # the row under test is gone, the others stay
    assert slovak._load_fixes is orig                             # and the table is restored afterwards
    assert slovak.engine_fixes("tuňel zzz", "test") == "tunèl yyy"


def test_gate_memo_key_follows_the_inputs(monkeypatch):
    calls = []
    monkeypatch.setattr(V, "_GATE_MEMO", {})
    monkeypatch.setattr(V, "gate_detail", lambda w, c, **kw: calls.append(w) or {"ok": True, "reasons": []})
    sig = ["a"]
    monkeypatch.setattr(V, "gate_inputs_sig", lambda: sig[0])
    V.gate("w", "x")
    V.gate("w", "x")
    assert len(calls) == 1
    sig[0] = "b"                                                  # the live file, staged file or truth changed
    V.gate("w", "x")
    assert len(calls) == 2


def test_gate_inputs_sig_changes_with_the_live_file(tmp_path, monkeypatch):
    live = tmp_path / "live.json"
    live.write_text("1", encoding="utf-8")
    monkeypatch.setattr(V, "LIVE_FILE", live)
    monkeypatch.setattr(V, "SHA_MEMO", tmp_path / "memo.json")
    a = V.gate_inputs_sig()
    live.write_text("22", encoding="utf-8")
    assert V.gate_inputs_sig() != a


# ---------------------------------------------------------------- the gate guards the staging paths
def test_filter_rows_uses_the_injected_gate_whatever_the_path(tmp_path):
    rows = {"a": {"say": "x"}, "b": {"say": "y"}}
    kept, bad = V.filter_rows(rows, tmp_path / "s.json", lambda w, s: (True, []))
    assert kept == rows and bad == []
    kept, bad = V.filter_rows(rows, tmp_path / "s.json", lambda w, s: (w == "a", ["no"]))
    assert list(kept) == ["a"] and bad == [{"word": "b", "say": "y", "reasons": ["no"]}]
    kept, bad = V.filter_rows(rows, V.STAGED, lambda w, s: (False, ["no"]))
    assert kept == {} and len(bad) == 2
    assert not hasattr(V, "default_gate_for")


def test_stage_row_refuses_a_row_the_gate_refuses(tmp_path):
    p = tmp_path / "s.json"
    with pytest.raises(SystemExit):
        check.stage_row("deti", "ďeťi", "dyti", p, gate_fn=lambda w, s: (False, ["(a) not WRONG"]))
    assert not p.exists()
    check.stage_row("deti", "ďeťi", "dyti", p, gate_fn=lambda w, s: (True, []))
    assert "deti" in json.loads(p.read_text(encoding="utf-8"))["words"]


def test_autoear_stage_rows_and_sweep_add_rows_honour_the_gate(tmp_path):
    from tools.sk_diff import autoear, sweep
    p = tmp_path / "s.json"
    autoear.stage_rows({"a": {"from": "a", "say": "x"}, "b": {"from": "b", "say": "y"}}, p,
                       gate_fn=lambda w, s: (w == "a", ["no"]))
    assert list(json.loads(p.read_text(encoding="utf-8"))["words"]) == ["a"]
    q = tmp_path / "t.json"
    sweep.add_rows(q, {"c": {"say": "x"}, "d": {"say": "y"}}, gate_fn=lambda w, s: (w == "d", ["no"]))
    assert list(json.loads(q.read_text(encoding="utf-8"))["words"]) == ["d"]


def test_autoear_decide_stops_a_fix_the_gate_refuses():
    from tools.sk_diff import autoear
    from tests.test_sk_diff_autoear import FakeEnv, meas
    table = {None: meas(0.1), "tunel": meas(0.4), "tunèl": meas(1.0), "tuNel": meas(0.6)}
    env = FakeEnv(table)
    assert autoear.decide("tunel", env)["decision"] == "fix"            # an env without a gate behaves as before
    env = FakeEnv(table)
    env.gate = lambda w, s: (False, ["(a) live spelling not measured WRONG (CANNOT_TELL)"])
    r = autoear.decide("tunel", env)
    assert r["decision"] == "stuck" and r["reason"].startswith("verdict gate:") and "row" not in r
    env = FakeEnv(table)
    env.gate = lambda w, s: (True, [])
    assert autoear.decide("tunel", env)["decision"] == "fix"


# ---------------------------------------------------------------- recheck of the staged file
def test_recheck_keeps_drops_and_writes_only_on_request(tmp_path):
    staged, live, out = tmp_path / "staged.json", tmp_path / "live.json", tmp_path / "ev.json"
    rows = {"same": {"from": "a", "say": "b"}, "good": {"from": "c", "say": "d"}, "bad": {"from": "e", "say": "f"}}
    staged.write_text(json.dumps({"version": 1, "words": rows}), encoding="utf-8")
    live.write_text(json.dumps({"words": {"same": {"from": "a", "say": "b", "extra": 1}}}), encoding="utf-8")
    seen = []

    def detail(w, s):
        seen.append(w)
        ok = w == "good"
        return {"ok": ok, "reasons": [] if ok else ["(a) live spelling not measured WRONG (RIGHT)"],
                "before": "WRONG" if ok else "RIGHT", "after": "RIGHT", "guard": "pass"}

    before = staged.read_text(encoding="utf-8")
    res = V.recheck_staged(staged, live, detail_fn=detail, out_path=out)
    assert seen == ["good", "bad"]                                  # the identical row is not rechecked
    assert (res["checked"], res["kept"], [d["word"] for d in res["dropped"]]) == (2, 1, ["bad"])
    assert staged.read_text(encoding="utf-8") == before and not res["written"]
    assert json.loads(out.read_text(encoding="utf-8"))["dropped"][0]["decision"] == "drop"
    res = V.recheck_staged(staged, live, write=True, detail_fn=detail, out_path=out)
    assert sorted(json.loads(staged.read_text(encoding="utf-8"))["words"]) == ["good", "same"] and res["written"]
    assert V.line_of_recheck(res["table"][1]).startswith("bad | f | RIGHT | RIGHT | pass | drop")


def test_recheck_judges_ear_rows_like_promote(tmp_path):
    staged, live, out = tmp_path / "staged.json", tmp_path / "live.json", tmp_path / "ev.json"
    rows = {"ear_ok": {"from": "a", "say": "b", "source": "ear"}, "ear_bad": {"from": "c", "say": "d", "source": "ear"},
            "plain": {"from": "e", "say": "f"}}
    staged.write_text(json.dumps({"version": 1, "words": rows}), encoding="utf-8")
    live.write_text(json.dumps({"words": {}}), encoding="utf-8")

    def detail(w, s):                    # the strict gate refuses all three (no-truth); only the guard differs
        return {"ok": False, "reasons": ["(c) candidate word verdict CANNOT_TELL (no-truth)"], "before": "CANNOT_TELL",
                "after": "CANNOT_TELL", "guard": "fail" if w == "ear_bad" else "pass"}

    res = V.recheck_staged(staged, live, detail_fn=detail, out_path=out)
    assert {t["word"]: t["decision"] for t in res["table"]} == {"ear_ok": "keep", "ear_bad": "drop", "plain": "drop"}


# ---------------------------------------------------------------- anchored letters decision (SOFT)
class AnchoredEar(FakeEar):
    """FakeEar whose letters listener is anchored for SOFT: anchored_site returns a fixed answer."""

    def __init__(self, plan, answer, classes=("SOFT",), expected="soft"):
        super().__init__(plan, expected)
        self.anchored_classes = set(classes)
        self.answer, self.anchored_calls = answer, []

    def anchored_site(self, word, site, clips):
        self.anchored_calls.append((word, site["class"], len(clips)))
        return self.answer


def run_anchored(answer, phones, expected="hard", classes=("SOFT",), table=None):
    ear = AnchoredEar({("SOFT", "ti"): (phones, ["soft"])}, answer, classes, expected)   # absolute letters would say soft
    table = table or {"w": [("SOFT", "ti", "auto")]}
    return V.verdict("w", takes=2, voices=("F1",), ctx=ctx_for(table, ear)), ear


def test_anchored_letters_replaces_the_absolute_decision_for_soft():
    r, ear = run_anchored({"decision": "hard", "p": 0.9, "sep": 4.0, "reason": None}, ["hard"])
    s = r["words"][0]["sites"][0]
    assert s["verdict"] == "RIGHT" and s["listeners"]["letters"]["right_fraction"] == 1.0
    assert s["listeners"]["letters"]["anchored"]["decision"] == "hard"
    assert ear.anchored_calls == [("w", "SOFT", 6)]            # all 3 carriers x 1 voice x 2 takes go in as one site


def test_anchored_wrong_when_both_listeners_hear_the_wrong_pole():
    r, _ = run_anchored({"decision": "soft", "p": 0.1, "sep": 4.0, "reason": None}, ["soft"])
    assert r["words"][0]["sites"][0]["verdict"] == "WRONG" and r["exit"] == 1


def test_anchored_no_answer_is_cannot_tell_not_a_guess():
    r, _ = run_anchored({"decision": None, "reason": "no-separation"}, ["hard"])
    s = r["words"][0]["sites"][0]
    assert (s["verdict"], s["reason"]) == ("CANNOT_TELL", "listeners-disagree")
    assert s["listeners"]["letters"]["right_fraction"] is None and s["listeners"]["letters"]["anchored"]["reason"] == "no-separation"


def test_anchored_disagreeing_with_phones_is_cannot_tell():
    r, _ = run_anchored({"decision": "hard", "p": 1.0, "sep": 3.0, "reason": None}, ["soft"])
    assert r["words"][0]["sites"][0]["reason"] == "listeners-disagree"


def test_absolute_letters_decision_stays_for_classes_not_anchored():
    table = {"w": [("SOFT", "ti", "auto")]}
    ear = AnchoredEar({("SOFT", "ti"): (S, S)}, {"decision": "hard"}, classes=("VOICE",))
    r = V.verdict("w", takes=2, voices=("F1",), ctx=ctx_for(table, ear))
    assert r["words"][0]["sites"][0]["verdict"] == "RIGHT" and ear.anchored_calls == []
    # a plain ear without the attribute behaves exactly as before
    assert run("w", table, {("SOFT", "ti"): (S, S)})["words"][0]["verdict"] == "RIGHT"
    r = V.verdict("wv", takes=2, voices=("F1",), ctx=ctx_for({"wv": [("VOICE", "z", "auto")]},
                  AnchoredEar({("VOICE", "z"): (["voiced"], ["voiced"])}, {"decision": "soft"}), ))
    assert r["words"][0]["sites"][0]["listeners"]["letters"].get("anchored") is None


def test_realear_anchored_classes_follow_the_trusted_block():
    mk = lambda blk, classes=("SOFT", "VOICE"): V.RealEar(letters_thresholds=blk, letter_classes=classes)
    assert mk({"SOFT_anchored": {"status": "trusted"}}).anchored_classes == {"SOFT"}
    assert mk({"SOFT_anchored": {"status": "cannot-hear"}}).anchored_classes == set()
    assert mk({}).anchored_classes == set()
    assert mk({"SOFT_anchored": {"status": "trusted"}}, ("VOICE",)).anchored_classes == set()


def test_gate_uses_the_anchored_verdict_through_the_ear():
    table = {"w": [("SOFT", "ti", "auto")]}

    class SpellEar(AnchoredEar):
        def hear(self, clip):
            self.answer = {"decision": "hard" if clip.text.endswith("|fix") else "soft"}
            self.plan = {("SOFT", "ti"): (["hard"] if clip.text.endswith("|fix") else ["soft"], ["soft"])}
            return super().hear(clip)

    ear = SpellEar({("SOFT", "ti"): (["soft"], ["soft"])}, {"decision": "soft"}, expected="hard")
    ctx = ctx_for(table, ear)
    d = V.gate_detail("w", "fix", takes=2, voices=("F1",), ctx=ctx, guard_fn=lambda w, s: {"verdict": "pass"})
    assert d["before"] == "WRONG" and d["after"] == "RIGHT" and d["ok"], d


def test_near_items_pick_the_second_quartile_of_the_distance_to_the_threshold():
    mk = lambda i: (i / 10, {"key": f"k{i}", "word": f"w{i}", "label": "voiced"}, {"phones": "voiced", "letters": "voiced"})  # noqa: E731
    pool = {("VOICE", "voiced"): [mk(i) for i in range(1, 17)], ("VOICE", "voiceless"): [mk(i) for i in range(1, 5)]}
    got = V.near_items(pool, taken={"k5"})
    assert [g["key"] for g in got] == ["k6", "k7"]                  # ranks 4..7 of 16 = the second quartile; k5 is taken
    assert all(g["near_threshold"] and g["expected"] == {"phones": "voiced", "letters": "voiced"} for g in got)
    assert V.near_items({}, set()) == []                            # a pool that is too small adds nothing


def test_untrusted_site_without_truth_does_not_block_the_word():
    # manikúra: SOFT ni judged RIGHT, LENGTH ú is hold-ear (no truth) and its class is never judged
    r = run("w", {"w": [("SOFT", "ti", "auto"), ("LENGTH", "ú", "hold-ear")]}, {("SOFT", "ti"): (S, S)})
    w = r["words"][0]
    assert w["sites"][1]["reason"] == "class-untrusted"
    assert w["verdict"] == "RIGHT" and w["unchecked"] == ["LENGTH:ú"]


def test_trusted_site_without_truth_still_blocks():
    r = run("w", {"w": [("SOFT", "ti", "auto"), ("SOFT", "ni", "hold-ear")]}, {("SOFT", "ti"): (S, S)})
    assert r["words"][0]["verdict"] == "CANNOT_TELL" and r["words"][0]["reason"] == "no-truth"
