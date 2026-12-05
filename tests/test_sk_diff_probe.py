"""The acoustic probe: synthetic signals and toy data only (no engine, no model)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from tools.sk_diff import probe as P


def test_mel_filterbank_shape_and_support():
    fb = P.mel_filterbank()
    assert fb.shape == (P.NMELS, P.NFFT // 2 + 1)
    assert (fb >= 0).all()
    assert (fb.sum(axis=1) > 0).all()
    peaks = fb.argmax(axis=1)
    assert (np.diff(peaks) > 0).all()            # centres rise with the band index


def test_logmel_frames_hop_and_tone_band():
    t = np.arange(SR := P.SR) / SR
    wav = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    lm, times = P.logmel(wav)
    assert lm.shape[1] == P.NMELS
    assert abs(times[1] - times[0] - 0.005) < 1e-9
    assert abs(len(times) - 200) <= 2             # 1 s at 5 ms
    centres = P.mel_centers()
    best = int(lm[100].argmax())
    assert abs(centres[best] - 1000) < 250


def _synthetic(c0=0.30, c1=0.36, total=0.6):
    times = np.arange(0, total, 0.005)
    lm = np.zeros((len(times), P.NMELS), dtype=np.float32)
    lm += np.random.RandomState(0).normal(0, 0.01, lm.shape).astype(np.float32)
    lm[(times >= c0) & (times < c1)] += 3.0                       # consonant: loud
    lm[(times >= c1) & (times < c1 + 0.03)] += 1.0                # vowel 0-30 ms
    lm[(times >= c1 + 0.03) & (times < c1 + 0.06)] -= 1.0         # vowel 30-60 ms
    return lm, times


def test_feature_window_layout_and_values():
    lm, times = _synthetic()
    x = P.site_features(lm, times, 0.30, 0.36)
    assert x.shape == (2 * 3 * P.NMELS + 2,)
    mean_c, mean_v1, mean_v2 = (x[0:P.NMELS].mean(), x[2 * P.NMELS:3 * P.NMELS].mean(),
                                x[4 * P.NMELS:5 * P.NMELS].mean())
    assert mean_c > mean_v1 > mean_v2                              # the three windows are the three regions
    assert x[-2] == pytest.approx(60.0)                            # consonant duration in ms
    assert x[-1] > 0                                               # centroid in kHz


def test_features_do_not_depend_on_clip_level():
    lm, times = _synthetic()
    a = P.site_features(lm, times, 0.30, 0.36)
    b = P.site_features(lm * 2.0 + 5.0, times, 0.30, 0.36)        # louder, tilted-free channel change
    assert np.allclose(a[:-1 - 1], b[:-2], atol=1e-3)


def test_slope_sign():
    times = np.arange(0, 0.2, 0.005)
    z = np.tile((times * 100.0)[:, None], (1, P.NMELS))            # rises 1 per 10 ms
    m, s = P.seg_mean_slope(z, times, 0.05, 0.15)
    assert np.allclose(s, 1.0, atol=1e-6)


def test_logreg_separates_toy_data():
    rng = np.random.RandomState(1)
    X = np.vstack([rng.normal(-1.5, 1, (80, 6)), rng.normal(1.5, 1, (80, 6))])
    y = np.r_[np.zeros(80), np.ones(80)]
    m = P.fit_logreg(X, y, 1.0)
    p = P.predict_p(m, X)
    assert ((p > 0.5) == (y == 1)).mean() > 0.95
    strong = P.fit_logreg(X, y, 1e5)
    assert np.abs(strong["w"]).max() < np.abs(m["w"]).max()        # L2 shrinks


def test_dead_band():
    assert P.decide(0.9, 0.2) == "soft"
    assert P.decide(0.1, 0.2) == "hard"
    assert P.decide(0.55, 0.2) is None
    assert P.decide(0.45, 0.0) == "hard"


def test_fit_band_widens_on_noisy_middle():
    p = np.r_[np.full(50, 0.95), np.full(50, 0.05), np.full(20, 0.52), np.full(20, 0.48)]
    y = np.r_[np.ones(50), np.zeros(50), np.zeros(20), np.ones(20)]    # the middle is always wrong
    band = P.fit_band(p, y)
    assert 0.02 <= band <= 0.45
    assert abs(0.52 - 0.5) < band


def test_split_by_word_has_no_leakage():
    words = [f"w{i}" for i in range(100)] * 3                       # repeated clips of the same words
    fit, held = P.split_words(words, 0.2)
    assert len(held) == 20 and not set(fit) & set(held)
    assert (fit, held) == P.split_words(list(reversed(words)), 0.2)  # order independent


def test_probe_refuses_failed_weights(tmp_path):
    f = tmp_path / "w.json"
    f.write_text(json.dumps({"status": "failed-gate", "feature_ver": 1, "band": 0.1, "mode": "pooled",
                             "models": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        P.Probe(f)
    assert P.Probe(f, allow_failed=True).band == 0.1


def test_probe_hear_with_fake_features(monkeypatch, tmp_path):
    m = {"mu": [0.0], "sd": [1.0], "w": [4.0], "b": 0.0}
    f = tmp_path / "w.json"
    f.write_text(json.dumps({"status": "trusted", "feature_ver": 1, "band": 0.1, "mode": "per",
                             "models": {"n": m, "t": m, "d": m}}), encoding="utf-8")
    pr = P.Probe(f)
    vals = iter([1.0, -1.0, 0.01])
    monkeypatch.setattr(P, "clip_features", lambda *a, **k: (np.array([next(vals)]), (0.0, 0.1)))
    flat = ["t", "u", "ɲ", "i"]
    assert pr.hear(None, 16000, None, flat, 2, {}) == "soft"
    assert pr.hear(None, 16000, None, flat, 0, {}) == "hard"
    assert pr.hear(None, 16000, None, flat, 2, {}) is None          # |p-0.5| < band
    assert pr.hear(None, 16000, None, ["k"], 0, {}) is None         # not a t/d/n site


# ---------------------------------------------------------------- verdict wiring (fakes only)
from tools.sk_diff import verdict as V  # noqa: E402

PROBE_TRUST = {"classes": {"SOFT": {"rule": "both-agree", "listeners": ["phones", "probe"]}},
               "selftest": {"min_match": 0.9}}
OLD_TRUST = {"classes": {"SOFT": {"rule": "both-agree", "listeners": ["phones", "letters"]}}}


class _Truth:
    def expected(self, word, prev=None, nxt=None):
        return {"phones": ["a"], "loan": None, "sites": [
            {"index": 0, "class": "SOFT", "letters": "ni", "status": "auto", "span": [2, 4], "families": [],
             "derived": False}]}


_TRUTH = _Truth()          # kept alive: hear._EXP memoizes on id(truth)


class _Ear:
    def __init__(self, phones, probe):
        self.phones, self.probe = phones, probe

    def hear(self, clip):
        return {("SOFT", "ni", 0): {"expected": "hard", "status": "auto",
                                    "heard": {"phones": self.phones, "probe": self.probe}}}


def _verdict(phones, probe, trust=PROBE_TRUST):
    ctx = V.Ctx(truth=_TRUTH, trust=trust, ear=_Ear(phones, probe), text_fn=lambda s, c, p: s,
                selftest_fn=lambda: {"ok": True})
    return V.verdict("tunika", takes=2, voices=("F1",), ctx=ctx)["words"][0]


def test_probe_listener_decides_from_the_trust_table():
    assert _verdict("hard", "hard")["verdict"] == "RIGHT"
    assert _verdict("soft", "soft")["verdict"] == "WRONG"
    w = _verdict("hard", "soft")
    assert w["verdict"] == "CANNOT_TELL" and w["sites"][0]["reason"] == "listeners-disagree"
    assert set(w["sites"][0]["listeners"]) == {"phones", "probe"}
    assert _verdict("hard", None)["verdict"] == "CANNOT_TELL"       # dead band = no answer


def test_ctx_real_builds_the_ear_from_the_listener_list():
    c = V.Ctx(truth=_TRUTH, trust=PROBE_TRUST, selftest_fn=lambda: {"ok": True}).real()
    assert c.ear.probe_classes == {"SOFT"} and c.ear.letter_classes == set()
    c = V.Ctx(truth=_TRUTH, trust=OLD_TRUST, selftest_fn=lambda: {"ok": True}).real()
    assert c.ear.probe_classes == set() and c.ear.letter_classes == {"SOFT"}
    real = V.load_trust()                                            # the shipped table is untouched
    assert real["classes"]["SOFT"]["listeners"][0] == "phones"


def test_realear_probe_heard_uses_the_site_phone(monkeypatch, tmp_path):
    import soundfile as sf
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(1600, dtype=np.float32), 16000)

    class FakeProbe:
        def hear(self, wavd, sr, plp, flat, a, vocab, blank=0):
            return "hard" if flat[a] == "n" else "soft"

    monkeypatch.setattr(P, "site_spans", lambda tr, sentence, index: ({2: 1}, ["t", "n", "i"]))
    ear = V.RealEar(truth=_TRUTH, vocab={"<pad>": 0}, probe_classes=("SOFT",), probe=FakeProbe())
    tgt = _Truth().expected("x")
    clip = V.Clip("Dnes slovo tunika.", 2, "F1", 0, "x", "k")
    r = {"class": "SOFT", "index": 0, "expected": "hard"}
    assert ear._probe_heard(clip, wav, None, r, tgt) == "hard"
    assert ear._probe_heard(clip, wav, None, {**r, "class": "VOICE"}, tgt) is None
