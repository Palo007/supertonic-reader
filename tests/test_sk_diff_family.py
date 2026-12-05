"""tools/sk_diff/family.py with fakes only: no model, no render, no truth data."""
from tools.sk_diff import family as F


def _sites(w, status_of, agreed="hard"):
    out, i = [], w.find("ni")
    if i >= 0:
        out.append({"class": "SOFT", "letters": "ni", "span": (i, i + 2), "status": status_of(w), "agreed": agreed,
                    "key": ("SOFT", "ni", 0)})
    j = w.find("te")
    if j >= 0:
        out.append({"class": "SOFT", "letters": "te", "span": (j, j + 2), "status": status_of(w), "agreed": agreed,
                    "key": ("SOFT", "te", 0)})
    if w.endswith("ov"):
        out.append({"class": "VOICE", "letters": "v", "span": (len(w) - 1, len(w)), "status": status_of(w),
                    "agreed": "voiceless", "key": ("VOICE", "v", 0)})
    return out


class FakeEnv:
    def __init__(self, words, verdicts, *, no_truth=(), other_truth=(), gate_ok=(), search_fix=(), lemmas=None, rows=None, site_verdicts=None, search_result=None):
        self.site_verdicts, self.search_result = site_verdicts or {}, search_result
        self.words = sorted(words)
        self.verdicts = verdicts            # word -> RIGHT | WRONG
        self.no_truth, self.other_truth = set(no_truth), set(other_truth)
        self.gate_ok, self.search_fix = set(gate_ok), set(search_fix)
        self.lemmas, self.rows = lemmas or {}, rows or {}
        self.calls = {"gate": [], "search": [], "stage": [], "verdict": []}

    def check_disk(self):
        pass

    def site_list(self, w):
        return _sites(w, lambda x: "hold-ear" if x in self.no_truth else "auto",
                      "soft" if w in self.other_truth else "hard")

    def verdict(self, text):
        self.calls["verdict"].append(text)
        w = text
        sites = []
        for s in self.site_list(w):
            if s["status"] != "auto":
                v, r = "CANNOT_TELL", "no-truth"
            else:
                v, r = self.site_verdicts.get((w, s["class"]), self.verdicts.get(w, "RIGHT")), None
            sites.append({"class": s["class"], "letters": s["letters"], "occ": 0, "status": s["status"], "verdict": v,
                          "reason": r})
        wv = "CANNOT_TELL" if any(s["verdict"] == "CANNOT_TELL" for s in sites) else self.verdicts.get(w, "RIGHT")
        if any(s["verdict"] == "WRONG" for s in sites):
            wv = "WRONG"
        return {"words": [{"word": w, "verdict": wv, "reason": "no-truth" if wv == "CANNOT_TELL" else None,
                           "sites": sites}]}

    def lemma_of(self, w):
        return self.lemmas.get(w, [])

    def forms_of_lemmas(self, lemmas):
        return []

    def sorted_words(self):
        return self.words

    def rank(self, w):
        return 0

    def live_row(self, w):
        return self.rows.get(w)

    def gate_detail(self, w, cand):
        self.calls["gate"].append((w, cand))
        ok = w in self.gate_ok
        return {"ok": ok, "reasons": [] if ok else ["(c) candidate word verdict WRONG"], "before": "WRONG",
                "after": "RIGHT" if ok else "WRONG", "guard": "pass"}

    def search(self, w):
        self.calls["search"].append(w)
        if self.search_result:
            return self.search_result
        if w in self.search_fix:
            return {"decision": "fix", "row": {"from": w, "say": w.replace("ni", "ny"), "guard": "pass"}, "guard": "pass"}
        return {"decision": "stuck", "reason": "no letter lever"}

    def make_row(self, w, cand, d):
        return {"from": w, "say": cand}

    def stage(self, rows):
        self.calls["stage"].append(dict(rows))


WORDS = ["trunik", "trunika", "trunike", "trunikou", "trunikový", "trunický", "trunikár", "trunk", "truniky"]


def test_position_kinds():
    assert F.position("tunika", "tunik", (2, 4)) == "stem-internal"
    assert F.position("kabinete", "kabinet", (6, 8)) == "stem-final+ending"
    assert F.position("kabinetom", "kabinet", (7, 9)) == "ending"
    assert F.position("podide", "pod", (2, 4)) == "prefix-boundary"
    assert F.guess_stem("panikou") == "panik"
    assert F.guess_stem("tunelom") == "tunel"
    assert F.guess_stem("x", ["tunika"]) == "tunik"


def test_group_expansion_inflected_and_derived_not_other_lemma():
    env = FakeEnv(WORDS, {"trunikou": "WRONG"}, lemmas={"trunk": ["trunk"]})
    d = F.diagnose(env, "trunikou")
    assert d["stem"] == "trunik" and [t["letters"] for t in d["tracked"]] == ["ni"]
    members, info = F.expand(env, d, 20)
    got = {m["word"]: m["kind"] for m in members}
    assert got["trunikou"] == "reported"
    assert got["trunika"] == got["trunike"] == got["truniky"] == got["trunik"] == "inflected"
    assert got["trunikový"] == "derived" and got["trunický"] == "derived"      # shares the stem, palatal alternation
    assert "trunk" not in got                                                   # another lemma, no 'ni' site


def test_other_truth_not_in_group():
    env = FakeEnv(WORDS, {"trunikou": "WRONG"}, other_truth={"trunikový"})
    members, info = F.expand(env, F.diagnose(env, "trunikou"), 20)
    assert "trunikový" not in {m["word"] for m in members}
    assert info["excluded_other_truth"] == 1


def test_ending_site_only_same_ending_vowel_and_never_derived():
    words = ["kabinete", "kabinety", "kabinet", "kabinetný", "kabinetom"]
    env = FakeEnv(words, {"kabinete": "WRONG"})
    d = F.diagnose(env, "kabinete")
    assert d["tracked"][0]["pos"] == "stem-final+ending"
    members, _ = F.expand(env, d, 20)
    assert [m["word"] for m in members] == ["kabinete"]      # nothing else puts 'e' after the stem-final t


def test_lever_kinds_and_transfer():
    sites = [{"class": "SOFT", "letters": "ni", "span": (3, 5), "key": ("SOFT", "ni", 0)}]
    k = F.lever_kinds("trunika", "trunyka", sites)
    assert k == {("SOFT", "ni"): "lever"}
    tr = [{"class": "SOFT", "letters": "ni"}]
    ms = [{"span": (3, 5), "class": "SOFT"}]
    assert F.transfer("trunikou", ms, k, tr) == "trunykou"
    kc = F.lever_kinds("trunika", "truNika", sites)
    assert kc == {("SOFT", "ni"): "cap"} and F.transfer("trunike", ms, kc, tr) == "truNike"


def test_transfer_to_e_gives_grave():
    tr = [{"class": "SOFT", "letters": "ne"}]
    assert F.transfer("tunelom", [{"span": (2, 4), "class": "SOFT"}], {("SOFT", "ne"): "lever"}, tr) == "tunèlom"


def test_gate_refusal_per_member_and_staging_only_gated_rows():
    env = FakeEnv(WORDS, {"trunikou": "WRONG", "trunike": "WRONG", "trunikový": "WRONG", "truniky": "RIGHT"},
                  gate_ok={"trunikou", "trunike"}, search_fix={"trunikou"})
    out = F.run("trunikou", env, stage=True, max_forms=20, log=lambda m: None)
    st = {r["member"]: r["status"] for r in out["members"]}
    assert st["trunikou"] == F.STAGED
    assert st["trunike"] == F.STAGED
    assert st["trunikový"] == F.REFUSED and st["truniky"] == F.RIGHT_ALREADY
    assert any(w == "trunikový" for w, _ in env.calls["gate"])             # its own gate ran ...
    assert env.calls["search"].count("trunikový") == 1                      # ... then exactly one member search
    assert set(env.calls["stage"][0]) == {"trunikou", "trunike"}            # only gated rows reach staging


def test_dry_run_stages_nothing_and_no_truth_untouched():
    env = FakeEnv(WORDS, {"trunikou": "WRONG", "trunika": "WRONG"}, no_truth={"trunika", "trunike"},
                  gate_ok={"trunikou"}, search_fix={"trunikou"})
    out = F.run("trunikou", env, stage=False, max_forms=20, log=lambda m: None)
    assert env.calls["stage"] == []
    st = {r["member"]: r["status"] for r in out["members"]}
    assert st["trunikou"] == F.WOULD
    assert st["trunika"] == st["trunike"] == F.NOTRUTH
    assert not any(w in ("trunika", "trunike") for w, _ in env.calls["gate"])
    assert "trunika" not in env.calls["search"] and "trunike" not in env.calls["search"]
    assert out["counts"][F.NOTRUTH] == 2
    assert any("DRY RUN" in line for line in F.format_table(out))


def test_reported_word_with_live_row_gives_lever_to_siblings():
    env = FakeEnv(WORDS, {"trunike": "WRONG"}, rows={"trunika": "trunyka"}, gate_ok={"trunike"})
    out = F.run("trunika", env, stage=True, max_forms=20, log=lambda m: None)
    st = {r["member"]: (r["status"], r["candidate"]) for r in out["members"]}
    assert st["trunika"][0] == F.RIGHT_ALREADY
    assert st["trunike"] == (F.STAGED, "trunyke")
    assert env.calls["search"] == []


def test_group_built_from_the_lemma_when_reported_site_is_an_ending():
    words = ["trunikov", "trunika", "trunike", "trunikom", "trunk"]
    env = FakeEnv(words, {"trunika": "WRONG"},
                  site_verdicts={("trunikov", "VOICE"): "WRONG", ("trunikov", "SOFT"): "RIGHT"})
    d = F.diagnose(env, "trunikov")
    assert [(t["class"], t["pos"]) for t in d["tracked"]] == [("VOICE", "ending")]
    assert {(t["class"], t["pos"]) for t in d["group"]} == {("VOICE", "ending"), ("SOFT", "stem-internal")}
    members, _ = F.expand(env, d, 20)
    assert {"trunika", "trunike", "trunikom"} <= {m["word"] for m in members}
    assert "trunk" not in {m["word"] for m in members}


def test_lever_borrowed_from_sibling_row_and_gated_before_any_search():
    env = FakeEnv(WORDS, {"trunike": "WRONG", "trunikový": "WRONG"}, no_truth={"trunikou"},
                  rows={"trunika": "trunyka"}, gate_ok={"trunike"})
    out = F.run("trunikou", env, stage=True, max_forms=20, log=lambda m: None)
    rows = {r["member"]: r for r in out["members"]}
    assert out["borrowed_from"] == "trunika"
    assert rows["trunikou"]["status"] == F.NOTRUTH
    assert rows["trunike"]["status"] == F.STAGED and rows["trunike"]["candidate"] == "trunyke"
    assert rows["trunike"]["lever"].startswith("borrowed(trunika)")
    # a member whose gate refuses the borrowed candidate is gated first, then searched exactly once
    gated = [w for w, _ in env.calls["gate"]]
    assert gated.index("trunikový") >= 0 and env.calls["search"] == ["trunikový"]
    assert set(env.calls["stage"][0]) == {"trunike"}


def test_search_timeout_is_reported_not_staged():
    env = FakeEnv(WORDS, {"trunikou": "WRONG", "trunike": "WRONG"}, gate_ok=set(),
                  search_result={"decision": "search-timeout", "reason": "no answer within 600 s"})
    out = F.run("trunikou", env, stage=True, max_forms=20, log=lambda m: None)
    st = {r["member"]: r["status"] for r in out["members"]}
    assert st["trunike"] == F.TIMEOUT and st["trunikou"] == F.TIMEOUT
    assert env.calls["stage"] == []
    assert F.TIMEOUT == "search-timeout"


def test_run_with_deadline_stops_search_and_restores_methods():
    class E:
        def __init__(self):
            self.n = 0

        def measure(self, *a):
            self.n += 1
            return self.n

        def guard(self, *a):
            return "pass"

    e = E()
    ticks = iter(range(0, 100, 10))
    clock = lambda: next(ticks)                          # 0 at start, then 10, 20 ...

    def decide():
        for _ in range(10):
            e.measure()
        return {"decision": "fix"}

    out = F.run_with_deadline(decide, e, 25, clock)
    assert out["decision"] == "search-timeout" and e.n == 2        # third measure was past the deadline
    assert e.measure.__func__ is E.measure                          # the wrapper was removed
    assert F.run_with_deadline(lambda: {"decision": "fix"}, e, 25, lambda: 0)["decision"] == "fix"
