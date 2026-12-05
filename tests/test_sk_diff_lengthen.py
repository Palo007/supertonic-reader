"""Synthetic checks for tools.sk_diff.lengthen: no model, no data files, no engine."""
import numpy as np

from tools.sk_diff import lengthen as Lg


def _tone(sr, dur, f=220.0, amp=0.3):
    t = np.arange(int(sr * dur)) / sr
    return amp * np.sin(2 * np.pi * f * t)


def _burst(sr, dur, amp=0.3, seed=0):
    return amp * np.random.default_rng(seed).standard_normal(int(sr * dur))


def test_lever_table_and_spell():
    t = Lg.lever_table("í")
    assert t["plain"] == "í" and t["short"] == "i" and t["VV"] == "íí" and t["Vv"] == "íi" and t["vV"] == "ií"
    assert t["V:"] == "í:" and t["Vː"] == "íː" and t["V-"] == "í-"
    assert Lg.spell("podíde", "VVV") == "pod" + "í" * 3 + "de"
    assert Lg.spell("dobrý", "vv") == "dobryy"
    assert Lg.spell("zvláštne", "short") == "zvlaštne"
    assert Lg.long_pos("zvláštne") == 3 and Lg.long_pos("pes") == -1


def test_clip_text_is_raw_and_capitalised_at_start():
    assert Lg.clip_text("podiide", 0).startswith("Podiide je slovo")
    assert "slovo podiide veľmi" in Lg.clip_text("podiide", 1)
    assert "Dnes" in Lg.clip_text("x", 1)            # no softening: Dnes stays Dnes


def test_env_vowel_span_measures_a_tone_between_noise():
    sr = 16000
    sig = np.concatenate([_burst(sr, 0.10, 0.02), _tone(sr, 0.20), _burst(sr, 0.10, 0.02)])
    env = Lg.voicing_env(sig, sr)
    s, e = Lg.env_vowel_span(env, 0.0, 0.40)
    assert abs((e - s) - 0.20) < 0.04
    sig2 = np.concatenate([_burst(sr, 0.10, 0.02), _tone(sr, 0.40), _burst(sr, 0.10, 0.02)])
    s2, e2 = Lg.env_vowel_span(Lg.voicing_env(sig2, sr), 0.0, 0.60)
    assert (e2 - s2) > 1.7 * (e - s)               # a twice longer tone measures about twice as long


def test_lowpass_removes_fricative_energy():
    sr = 16000
    hi = _tone(sr, 0.2, 5000.0)
    assert float(np.abs(Lg.lowpass(hi, sr)).max()) < 0.01
    lo = _tone(sr, 0.2, 300.0)
    assert float(np.abs(Lg.lowpass(lo, sr)).max()) > 0.25


def test_reartic_dip_sees_two_nuclei_not_one():
    sr = 16000
    one = np.concatenate([_tone(sr, 0.30)])
    two = np.concatenate([_tone(sr, 0.15), _tone(sr, 0.06, amp=0.01), _tone(sr, 0.15)])
    assert Lg.reartic_dip(Lg.voicing_env(one, sr), 0.0, 0.30) < 3.0
    assert Lg.reartic_dip(Lg.voicing_env(two, sr), 0.0, 0.36) > Lg.DIP_DB


def test_reartic_dip_ignores_a_quiet_neighbour():
    sr = 16000
    sig = np.concatenate([_tone(sr, 0.20), _tone(sr, 0.10, amp=0.002), _tone(sr, 0.05, amp=0.02)])
    assert Lg.reartic_dip(Lg.voicing_env(sig, sr), 0.0, 0.35, level_db=12.0) < 1.0


def test_sign_test():
    assert Lg.sign_test_p(10, 0) < 0.01
    assert Lg.sign_test_p(5, 5) == 1.0
    assert Lg.sign_test_p(0, 0) == 1.0
    assert abs(Lg.sign_test_p(8, 2) - 0.109375) < 1e-9


def test_transcript_clean():
    s = "Dnes čítam slovo podíde veľmi pomaly."
    assert Lg.transcript_clean("dnes čítam slovo podíde veľmi pomaly", s, 3)
    assert Lg.transcript_clean("dnes čítam slovo podide veľmi pomaly", s, 3)        # substitution, same length
    assert not Lg.transcript_clean("dnes čítam slovo podiide veľmi pomaly", s, 3)   # inserted vowel
    assert not Lg.transcript_clean("dnes čítam slovo pod ide veľmi pomaly", s, 3)   # split by a pause
    assert not Lg.transcript_clean("dnes čítam slovo podhíde veľmi pomaly", s, 3)   # inserted consonant


def test_short_tempo_and_ratio_helpers():
    flat = ["d", "a", "m", "e", "i", "t", "o", "k"]
    spans = [(0, 1), (1, 3), (3, 4), (4, 6), (6, 7), (7, 8), (8, 12), (12, 13)]
    # lone short vowels: a (2 frames), o (4); e is followed by i (a vowel) -> ignored; target = [3, 5)
    t = Lg.short_tempo_s(flat, spans, 0.02, 3, 5)
    assert abs(t - 0.06) < 1e-9
    assert Lg.ratio([2.0, 2.2, 1.8], [1.0, 1.0, 1.0]) == 2.0
    assert Lg.ratio([], [1.0]) is None


def test_lever_stats_on_a_fake_result():
    def clips(norm, dip=False):
        return [{"norm": norm, "env_norm": norm, "clean": True, "dip": dip, "key": "k"}] * 4
    res = {}
    for w in ("a", "b", "c", "d", "e"):
        res[w] = {"short": {"clips": clips(1.0)}, "plain": {"clips": clips(1.2)},
                  "VV": {"clips": clips(1.9), "guard": {"verdict": "pass", "fidelity": "ok"}},
                  "VVV": {"clips": clips(1.1, dip=True), "guard": {"verdict": "fail", "fidelity": "worse"}}}
    st = Lg.lever_stats(res, "VV")
    assert abs(st["align"]["ratio_lever"] - 1.9) < 1e-9 and st["align"]["share_up"] == 1.0
    assert st["align"]["sign_p"] < 0.1 and st["clean"] == 1.0 and st["dip"] == 0.0 and st["guard_pass"] == 1.0
    assert all(Lg.criteria(st).values())
    bad = Lg.lever_stats(res, "VVV")
    assert not Lg.criteria(bad)["dip<=10%"] and not Lg.criteria(bad)["ratio>=1.5"]


def test_flips_detects_a_majority_change():
    res = {"w": {"plain": {"soft": {"phones": ["hard"] * 10 + ["soft"] * 2, "probe": ["hard"] * 12}},
                 "VV": {"soft": {"phones": ["soft"] * 10 + ["hard"] * 2, "probe": ["hard"] * 12}},
                 "V:": {"soft": {"phones": ["hard"] * 11 + ["soft"], "probe": ["hard"] * 12}}}}
    assert Lg.flips(res, "VV", ["w"])["flipped"] == ["w"]
    assert Lg.flips(res, "V:", ["w"])["flipped"] == []


def test_by_vowel_groups_words():
    g = Lg.by_vowel(["pán", "tráva", "víno"])
    assert g == {"á": ["pán", "tráva"], "í": ["víno"]}
    assert len(Lg.DEV) == 30 and len(Lg.HELD) == 20 and not set(Lg.DEV) & set(Lg.HELD)
    assert all(Lg.long_pos(w) >= 0 for w in Lg.DEV + Lg.HELD)
