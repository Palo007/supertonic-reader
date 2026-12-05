import numpy as np
import pytest

from tools.sk_diff import cache, fixsearch as F


class FakeSyn:
    def __init__(self):
        self.wav = np.linspace(-1, 1, 1600, dtype=np.float32)
        self.sample_rate = 16000


class FakeEngine:
    def __init__(self, refuse=""):
        self.calls, self.refuse = 0, refuse

    def validate_text(self, t):
        if self.refuse and self.refuse in t:
            return False, [self.refuse]
        return True, []

    def synthesize(self, text, voice, lang, **kw):
        self.calls += 1
        return FakeSyn()


class FakeJudge:
    def logprobs(self, wav, sr):
        return np.zeros((5, 7), dtype=np.float32)


class FakeScorer:
    """Hears HARD exactly when the engine text... always soft=False, margin -1."""
    judge = FakeJudge()

    def __call__(self, logp, sentence, word, slot):
        return [(False, -1.0) for _ in F.ALL_EXPECT[word]]

    def vowel(self, *a):
        return 1.0


def spells(w, cap=F.CAP):
    return [c["spell"] for c in F.candidates(w, cap)]


def test_generators_tunel():
    s = spells("tunel")
    assert s[0] == "tunel"
    for want in ("tunèl", "tunäl", "tunhel", "tuNel", "tunnel", "tun'el", "tun-el",
                 "tun·el", "tun​el"):
        assert want in s


def test_generators_tunika_podide():
    assert spells("tunika") == ["tunika", "tunyka"]
    p = spells("podíde")
    assert p[0] == "podíde" and "podýde" in p and "podýďe" in p
    assert "audyenciu" in spells("audienciu")


def test_vtedy_variants_and_cap():
    s = spells("vtedy")
    assert s[0] == "vtedy" and "ftedy" in s and "vteDy" in s
    assert len(s) <= 12 and len(spells("odvtedy", 5)) == 5


def test_replace_token_keeps_punct_and_case():
    assert F.replace_token("Tuňel,", "tunèl") == "Tunèl,"
    assert F.replace_token("tuňel.", "tunel") == "tunel."
    assert F.replace_token("(tuňel)", "tuNel") == "(tuNel)"


def test_engine_string_replaces_slot(monkeypatch):
    monkeypatch.setattr(cache, "pipeline_text", lambda s: s.replace("tunel", "tuňel"))
    s = "Dnes čítam slovo tunel veľmi pomaly."
    assert F.engine_string(s, 1, "tunèl") == "Dnes čítam slovo tunèl veľmi pomaly."
    assert F.engine_string(s, 1, None) == "Dnes čítam slovo tuňel veľmi pomaly."
    assert F.engine_string("Posledné slovo dnes je tunel.", 2, "tunhel") == "Posledné slovo dnes je tunhel."


def test_pass_rule():
    assert F.is_pass(0.8, 1.0, 1.0)
    assert not F.is_pass(0.79, 1.0, 1.0)
    assert not F.is_pass(0.9, -5.0, 1.0)      # vowel destroyed
    assert F.is_pass(0.9, None, 1.0)
    assert not F.is_pass(None, None, None)


def test_right():
    assert F.right([(False, -1)], F.EXPECT["tunel"])
    assert not F.right([(True, 1)], F.EXPECT["tunel"])
    assert F.right([(False, -1), (True, 1)], F.EXPECT["podíde"])
    assert not F.right([], F.EXPECT["tunel"])


def test_invalid_recorded_not_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "pipeline_text", lambda s: s)
    eng = FakeEngine(refuse="tunèl")
    s = F.Search(voices=["F1"], engine=eng, scorer_factory=FakeScorer, judges=1, cache_dir=tmp_path)
    data, tot = s.run(["tunel"])
    d = data["tunel"]
    assert any(i["spell"] == "tunèl" for i in d["invalid"])
    assert all(c["spell"] != "tunèl" for c in d["final"])
    raw = next(c for c in d["final"] if c["label"] == "raw")
    assert raw["stats"]["right_frac"] == 1.0 and raw["pass"]
    assert tot["failed"] == 0 and len(F.summary(data, tot)) <= 20


def test_guard_only_raw_live(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "pipeline_text", lambda s: s)
    s = F.Search(voices=["F1"], engine=FakeEngine(), scorer_factory=FakeScorer, judges=1, cache_dir=tmp_path)
    data, _ = s.run(["beštie"])
    assert {c["label"] for c in data["beštie"]["final"]} == {"raw", "live"}
    assert all(c["stats"]["right_frac"] == 0.0 for c in data["beštie"]["final"])


def test_parse_candidates():
    got = F.parse_candidates(["podíde=podýde, pod·íde,pod-íde", "podíde=potdíde", "audienciu=audijenciu"])
    assert got == {"podíde": ["podýde", "pod·íde", "pod-íde", "potdíde"], "audienciu": ["audijenciu"]}
    assert F.parse_candidates(None) == {}
    for bad in ("podíde", "podíde=", "=x", "nonword=x"):
        with pytest.raises(SystemExit):
            F.parse_candidates([bad])


def test_extra_candidates_measured_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "pipeline_text", lambda s: s)
    eng = FakeEngine(refuse="pod'íde")
    s = F.Search(voices=["F1", "M1"], engine=eng, scorer_factory=FakeScorer, judges=1, cache_dir=tmp_path)
    data, tot = s.run(["podíde"], extra={"podíde": ["podýde", "pod'íde"]}, top_n=6)
    d = data["podíde"]
    assert [i["spell"] for i in d["invalid"]] == ["pod'íde"]
    assert {c["spell"] for c in d["final"]} == {"podíde", "podýde"} | {c["spell"] for c in d["final"] if c["label"] == "live"}
    raw = next(c for c in d["final"] if c["label"] == "raw")
    assert raw["stats"]["n"] == 30 and set(raw["stats"]["by_voice"]) == {"F1", "M1"}
    assert raw["stats"]["by_voice"]["F1"]["n"] == 15
