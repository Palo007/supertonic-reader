"""tools/sk_diff.check with fakes: no model, no judge, no network (renders go to tmp_path)."""
import json
import math
from types import SimpleNamespace

import numpy as np

from tools.sk_diff import check, hear, truth

VOCAB = {"<pad>": 0, "d": 1, "ɟ": 2, "t": 3, "c": 4, "e": 5, "i": 6, "a": 7, "aː": 8, "n": 9, "ɲ": 10,
         "j": 11, "ja": 12, "p": 13, "b": 14, "k": 15, "o": 16, "r": 17, "u": 18, "m": 19, "s": 20}
PHONES = {"deti": ["d", "e", "t", "i"], "dnes": ["d", "n", "e", "s"], "mama": ["m", "a", "m", "a"],
          "ráno": ["r", "aː", "n", "o"]}
SOFT_TRUSTED = {"SOFT": {"status": "trusted", "kinds": {}, "line": {"thr": 0.0, "dir": 1}}}
BOTH_TRUSTED = {**SOFT_TRUSTED, "LENGTH": {"status": "trusted", "kinds": {}, "line": {"thr": 0.0, "dir": 1}}}


def tr():
    return truth.Truth(e_fn=lambda w: list(PHONES.get(w, ["m", "a"])), w={k: [v] for k, v in PHONES.items()})


def logp_for(labs, per=3):
    V = max(VOCAB.values()) + 1
    rows = []
    for lab in labs:
        rows += [VOCAB[lab]] * per + [0]
    lp = np.full((len(rows), V), math.log(0.01 / (V - 1)), dtype=np.float32)
    for t, i in enumerate(rows):
        lp[t, i] = math.log(0.99)
    return lp


class FakeEngine:
    """Every distinct text gets a wav whose length is its id; no audio is made."""

    def __init__(self):
        self.texts = []

    def validate_text(self, text):
        return True, []

    def synthesize(self, text, voice, lang, total_steps=None):
        if text not in self.texts:
            self.texts.append(text)
        return SimpleNamespace(wav=np.zeros(100 + self.texts.index(text), dtype=np.float32), sample_rate=16000)


class FakeJudge:
    """logprobs(wav) = the log-probs of what the test says the clip contains, found by wav length."""

    def __init__(self, engine, audio_of):
        self.engine, self.audio_of, self.calls = engine, audio_of, 0

    def logprobs(self, wav, sr):
        self.calls += 1
        return logp_for(self.audio_of(self.engine.texts[len(wav) - 100]))


def audio_for(replace: dict):
    """The phones of a whole sentence at expected values, with some words said differently."""
    def f(sentence):
        out = []
        for w, _b, _a in hear.sentence_words(sentence):
            out += replace.get(w) or tr().expected(w)["phones"]
        return out
    return f


def run(text, audio, tmp_path, thresholds, **kw):
    eng = FakeEngine()
    judge = FakeJudge(eng, audio)
    res = check.run(text, voices=("F1",), takes=1, engine=eng, judge=judge, truth=tr(), thresholds=thresholds,
                    vocab=VOCAB, text_fn=lambda s: s, cache_dir=tmp_path, **kw)
    return res, judge


def test_soft_audio_at_an_auto_hard_site_is_wrong(tmp_path):
    res, judge = run("deti", audio_for({"deti": ["ɟ", "e", "c", "i"]}), tmp_path, SOFT_TRUSTED)
    w = res["words"][0]
    soft = [s for s in w["sites"] if s["class"] == "SOFT"]
    assert w["word"] == "deti" and len(soft) == 2
    assert all(s["status"] == "auto" and s["expected"] == "hard" and s["heard"] == "soft" for s in soft)
    assert all(s["verdict"] == "WRONG" and s["k"] == s["n"] == 3 for s in soft)      # 3 carriers x 1 voice x 1 take
    assert judge.calls == 3
    text = "\n".join(check.format_lines(res))
    assert "WRONG" in text and "3/3" in text


def test_hard_audio_is_ok_and_logits_are_cached(tmp_path):
    res, judge = run("deti", audio_for({}), tmp_path, SOFT_TRUSTED)
    assert [s["verdict"] for s in res["words"][0]["sites"] if s["class"] == "SOFT"] == ["ok", "ok"]
    first = judge.calls
    res2, judge2 = run("deti", audio_for({}), tmp_path, SOFT_TRUSTED)      # same cache_dir: nothing is judged again
    assert first == 3 and judge2.calls == 0 and res2["words"][0]["sites"] == res["words"][0]["sites"]


def test_cannot_hear_class_is_reported_as_such(tmp_path):
    res, _ = run("ráno", audio_for({"ráno": ["r", "a", "n", "o"]}), tmp_path, SOFT_TRUSTED)
    ln = [s for s in res["words"][0]["sites"] if s["class"] == "LENGTH"]
    assert ln and all(s["verdict"] == "cannot hear" and s["heard"] is None for s in ln)
    assert "cannot hear" in "\n".join(check.format_lines(res))
    res2, _ = run("ráno", audio_for({"ráno": ["r", "a", "n", "o"]}), tmp_path, BOTH_TRUSTED)
    assert [s["verdict"] for s in res2["words"][0]["sites"] if s["class"] == "LENGTH"] == ["WRONG"]


def test_non_auto_site_is_check_by_ear_not_wrong():
    heard = check.Counter({"soft": 5, "hard": 1})
    assert check.verdict_of(heard, "hard", "hold-ear")["verdict"] == "check by ear"
    assert check.verdict_of(heard, "hard", "conflict")["verdict"] == "check by ear"
    assert check.verdict_of(heard, "soft", "conflict")["verdict"] == "ok"
    assert check.verdict_of(heard, "hard", "auto") == {"verdict": "WRONG", "heard": "soft", "n": 6, "k": 5}
    assert check.verdict_of(check.Counter({"unjudgeable": 3}), "hard", "auto")["verdict"] == "unjudgeable"
    assert check.verdict_of(check.Counter({"cannot-hear": 3}), "hard", "auto")["verdict"] == "cannot hear"


def test_sentence_checks_only_words_with_sites_and_lists_the_skipped(tmp_path):
    text = "Dnes mama ráno."
    res, _ = run(text, audio_for({}), tmp_path, SOFT_TRUSTED)
    assert res["mode"] == "sentence"
    assert [w["word"] for w in res["words"]] == ["dnes"]
    assert res["skipped"] == [{"word": "ráno", "classes": ["LENGTH"]}]
    assert "mama" in res["no_sites"]
    out = "\n".join(check.format_lines(res))
    assert "ráno(LENGTH)" in out
    assert res["words"][0]["sites"][0]["verdict"] == "ok"


def test_output_is_capped_for_a_single_word():
    site = {"class": "SOFT", "letters": "te", "subtype": "t", "status": "auto", "expected": "hard",
            "verdict": "ok", "heard": "hard", "n": 6, "k": 6}
    res = {"mode": "word", "words": [{"word": "x", "sent_as": "x", "phones": ["a"], "sites": [site] * 60}],
           "skipped": [], "no_sites": [], "failed_renders": 0}
    lines = check.format_lines(res)
    assert len(lines) <= check.LINE_CAP and "more lines" in lines[-1]


def test_fix_goes_through_autoear_decision_and_writes_nothing(tmp_path, monkeypatch):
    seen = {}

    def runner(word):
        seen["word"] = word
        return {"decision": "fix", "row": {"from": "ďeťi", "say": "dyti", "lever": "y"},
                "candidates": [{"label": "lever", "spell": "dyti", "right_frac": 0.93, "n": 30,
                                "accepted": True, "guard": "pass"},
                               {"label": "raw", "spell": "deti", "right_frac": 0.1, "n": 30,
                                "accepted": False, "guard": "pass"}]}

    staged = tmp_path / "staged.json"
    monkeypatch.setattr(check, "STAGED", staged)
    res, _ = run("deti", audio_for({"deti": ["ɟ", "e", "c", "i"]}), tmp_path, SOFT_TRUSTED, fix=True,
                 fix_runner=runner)
    assert seen["word"] == "deti"
    f = res["fix"]["deti"]
    assert f["status"] == "found" and f["candidates"][0]["spell"] == "dyti"
    assert f["row"]["key"] == "deti" and f["row"]["say"] == "dyti"
    out = "\n".join(check.format_lines(res))
    assert '"say": "dyti"' in out and "--stage dyti" in out and "guard=pass" in out
    assert not staged.exists()


def test_fix_shows_a_guard_stuck_word_without_a_row(tmp_path):
    def runner(word):
        return {"decision": "stuck", "candidates": [{"label": "lever", "spell": "dyti", "right_frac": 0.9, "n": 30,
                                                     "accepted": False, "guard": "fail"}]}

    res, _ = run("deti", audio_for({"deti": ["ɟ", "e", "c", "i"]}), tmp_path, SOFT_TRUSTED, fix=True,
                 fix_runner=runner)
    assert res["fix"]["deti"]["row"] is None
    assert "stuck" in "\n".join(check.format_lines(res))


def test_fix_reports_not_wired_when_the_search_cannot_take_the_word(tmp_path):
    def runner(word):
        raise RuntimeError("no judge")

    res, _ = run("deti", audio_for({"deti": ["ɟ", "e", "c", "i"]}), tmp_path, SOFT_TRUSTED, fix=True,
                 fix_runner=runner)
    assert res["fix"]["deti"]["status"] == "not-wired"
    assert "not wired" in "\n".join(check.format_lines(res))


def test_stage_row_writes_only_the_staged_file(tmp_path):
    p = check.stage_row("deti", "ďeťi", "dyti", tmp_path / "s.json", gate_fn=lambda w, s: (True, []))
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["words"]["deti"]["say"] == "dyti" and d["words"]["deti"]["from"] == "ďeťi"
    check.stage_row("tunel", "tuňel", "tunèl", p, gate_fn=lambda w, s: (True, []))
    assert sorted(json.loads(p.read_text(encoding="utf-8"))["words"]) == ["deti", "tunel"]
