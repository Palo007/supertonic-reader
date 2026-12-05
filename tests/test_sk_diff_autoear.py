"""tools/sk_diff/autoear: the decision logic on a fake environment (no engine, judge or truth)."""
import json

from tools.sk_diff import autoear


def site(cls="SOFT", letters="ne", frac=1.0, status="auto", expected="hard", n=30, occ=0):
    return {"class": cls, "letters": letters, "occ": occ, "status": status, "expected": expected,
            "n": n, "right_frac": frac, "trusted": True, "checked": status == "auto" and frac is not None}


def meas(frac, e=0.0, sites=None, n=None):
    return {"n": n, "all_right_frac": frac, "e_mean": e, "sites": sites if sites is not None else [site(frac=frac)]}


class FakeEnv:
    def __init__(self, table, *, exp=None, ear=None, guard=None, frm="tuňel", clash=None):
        self.table, self.ear, self.frm, self.clash = table, ear, frm, clash
        self.guards = guard or {}
        self.exp = exp or {"sites": [{"class": "SOFT", "letters": "ne", "span": [2, 4], "status": "auto"}],
                           "l": {"vote": True}}
        self.measured = []

    def expected(self, word):
        return self.exp

    def measure(self, word, spell, takes):
        self.measured.append((spell, takes))
        m = dict(self.table[spell])
        m["n"] = m["n"] if m.get("n") else (12 if takes == 2 else 30)
        return m

    def ear_row(self, word):
        return self.ear

    def soften_from(self, word):
        return self.frm, ""

    def collision(self, word, frm):
        return self.clash

    def lever_type(self, word, spell):
        return "è"

    def guard(self, word, spell):
        return {"verdict": self.guards.get(spell, "pass")}


def test_lever_candidates_are_letter_levers_only():
    c = autoear.lever_candidates("tunel", [2], [])
    assert [x["spell"] for x in c] == ["tunel", "tunèl", "tuNel"]
    c = autoear.lever_candidates("vtedy", [1], [(0, "voiceless")], skip={"vtedy"})
    spells = [x["spell"] for x in c]
    assert "vtèdy" in spells and "ftèdy" in spells and "vtedy" not in spells
    for x in autoear.lever_candidates("odvtedy", [3, 5], [(2, "voiceless")], cap=8):
        assert "h" not in x["spell"] and "'" not in x["spell"] and "-" not in x["spell"]
        assert len(x["spell"]) == len("odvtedy")          # nothing inserted, nothing doubled
    assert len(autoear.lever_candidates("odvtedy", [3, 5], [(2, "voiceless")], cap=3)) == 3


def test_needs_annotation_when_a_soft_site_is_open_and_l_is_silent():
    exp = {"sites": [{"class": "SOFT", "letters": "ne", "span": [2, 4], "status": "hold-ear"}], "l": {"vote": False}}
    env = FakeEnv({}, exp=exp)
    r = autoear.decide("tunel", env)
    assert r["decision"] == "needs-annotation" and env.measured == []      # nothing rendered, nothing guessed
    exp["l"]["vote"] = True
    env = FakeEnv({None: meas(1.0)}, exp=exp)
    assert autoear.decide("tunel", env)["decision"] == "ok-as-is"          # with an L vote the word is heard


def test_ok_as_is_when_every_auto_site_is_heard():
    env = FakeEnv({None: meas(0.9)})
    r = autoear.decide("tunel", env)
    assert r["decision"] == "ok-as-is" and "row" not in r
    assert env.measured == [(None, 5)]


def test_fix_is_accepted_and_staged(tmp_path, monkeypatch):
    from tools.sk_diff import verdict as V
    monkeypatch.setattr(V, "gate", lambda w, s: (True, []))   # fakes only: tunel's SOFT site is before e (untrusted, D18)
    env = FakeEnv({None: meas(0.1), "tunel": meas(0.4), "tunèl": meas(1.0), "tuNel": meas(0.6)})
    r = autoear.decide("tunel", env)
    assert r["decision"] == "fix" and r["spelling"] == "tunèl" and r["guard"] == "pass"
    row = r["row"]
    assert row["from"] == "tuňel" and row["say"] == "tunèl" and row["right_frac"] == 1.0 and row["renders"] == 30
    assert "overrides_ear" not in row and row["source"] == autoear.SOURCE
    assert ("tunèl", 5) in env.measured and ("tunèl", 2) in env.measured
    p = tmp_path / "staged.json"
    p.write_text(json.dumps({"version": 1, "words": {"old": {"from": "a", "say": "b"}}}), encoding="utf-8")
    out = autoear.run(["tunel"], env, staged_path=p)
    doc = json.loads(p.read_text(encoding="utf-8"))["words"]
    assert set(doc) == {"old", "tunel"} and out[0]["decision"] == "fix"


def test_a_candidate_the_guard_fails_is_never_accepted():
    env = FakeEnv({None: meas(0.1), "tunel": meas(0.2), "tunèl": meas(1.0), "tuNel": meas(0.9)},
                  guard={"tunèl": "fail", "tuNel": "cannot-judge"})
    r = autoear.decide("tunel", env)
    assert r["decision"] == "stuck" and "row" not in r
    reasons = {c["spell"]: c["reasons"] for c in r["candidates"] if c["reasons"]}
    assert any("guard fail" in x for x in reasons["tunèl"])
    # the runner-up that passes the guard wins when the best one fails it
    env = FakeEnv({None: meas(0.1), "tunel": meas(0.2), "tunèl": meas(1.0), "tuNel": meas(0.9)},
                  guard={"tunèl": "fail"})
    assert autoear.decide("tunel", env)["spelling"] == "tuNel"


def test_a_site_that_got_worse_or_a_low_vowel_score_rejects():
    live = meas(0.2, e=0.0, sites=[site(frac=0.2), site(cls="LENGTH", letters="é", frac=1.0, expected="long")])
    bad = meas(1.0, sites=[site(frac=1.0), site(cls="LENGTH", letters="é", frac=0.6, expected="long")])
    env = FakeEnv({None: live, "tunel": meas(0.1), "tunèl": bad, "tuNel": meas(1.0, e=-9.0)})
    r = autoear.decide("tunel", env)
    assert r["decision"] == "stuck"
    why = " ".join(x for c in r["candidates"] for x in (c["reasons"] or []))
    assert "worse than live" in why and "vowel e-score" in why


def test_existing_ear_row_is_kept_unless_beaten_by_thirty_points():
    ear = {"from": "tuňel", "say": "tunèl", "source": "ear"}
    env = FakeEnv({None: meas(0.5), "tunel": meas(0.3), "tunèl": meas(0.7), "tuNel": meas(0.6)}, ear=ear)
    r = autoear.decide("tunel", env)
    assert r["decision"] == "keep-ear-row" and "row" not in r
    env = FakeEnv({None: meas(0.5), "tunel": meas(0.3), "tunèl": meas(0.95), "tuNel": meas(0.6)}, ear=ear)
    r = autoear.decide("tunel", env)
    assert r["decision"] == "fix" and r["row"]["overrides_ear"] is True
    env = FakeEnv({None: meas(0.95)}, ear=ear)                          # live already right: the ear row stays
    assert autoear.decide("tunel", env)["decision"] == "keep-ear-row"


def test_collision_makes_a_fix_stuck():
    env = FakeEnv({None: meas(0.1), "tunel": meas(0.2), "tunèl": meas(1.0), "tuNel": meas(0.3)},
                  clash="`from` already used by ['x']")
    r = autoear.decide("tunel", env)
    assert r["decision"] == "stuck" and "already used" in r["reason"]
