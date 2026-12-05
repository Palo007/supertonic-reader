"""Synthetic checks for tools.sk_diff.duration: no model, no data files."""
import numpy as np

from tools.sk_diff import duration as D


def _toy_logp(plan, n_tok=4):
    """plan: list of state labels per frame (token index or -1 blank) -> sharp log-probs, blank = col 0."""
    lp = np.full((len(plan), n_tok + 1), -12.0)
    for t, s in enumerate(plan):
        lp[t, 0 if s < 0 else s + 1] = -0.01
    return lp


def test_viterbi_and_spans_toy():
    # tokens ids 1,2,3 ; frames: b 1 1 1 b b 2 b 3 3 b
    plan = [-1, 0, 0, 0, -1, -1, 1, -1, 2, 2, -1]
    path = D.viterbi_path(_toy_logp(plan, 3), [1, 2, 3], 0)
    sp = D.spans_from_path(path, 3)
    assert sp[0] == (1.0, 4 + 1.0)          # 3 frames + half of the 2 blanks after
    assert sp[1][0] == 5.0 and sp[1][1] == 7 + 0.5
    assert sp[2] == (7.5, 10.0)             # trailing blank not counted


def test_repeated_letter_needs_blank():
    plan = [0, 0, -1, 0]
    path = D.viterbi_path(_toy_logp(plan, 1), [1, 1], 0)
    assert path.tolist()[-1] in (3, 4)
    sp = D.spans_from_path(path, 2)
    assert sp[0][1] <= sp[1][0] + 1e-9


def test_too_short_raises():
    try:
        D.viterbi_path(np.zeros((1, 3)), [1, 2], 0)
    except D.AlignError:
        return
    raise AssertionError


def test_word_chars_and_tempo_normalization():
    norm = "ta ma sa ruka"             # words: ta, ma, sa, ruka
    # lone short vowels 'a' of ta/ma/sa last 2 frames; target word = 'ruka' (index 3)
    spans, pos = [], 0.0
    for ch in norm:
        d = 2.0 if ch != " " else 1.0
        spans.append((pos, pos + d))
        pos += d
    assert D.word_chars(norm, 3) == (9, 13)
    assert D.tempo(spans, norm, 3) == 2.0
    # same clip at half speed -> raw durations double, normalized feature unchanged
    slow = [(a * 2, b * 2) for a, b in spans]
    f1 = D.length_features(spans, norm, 3, 10)      # 'u'
    f2 = D.length_features(slow, norm, 3, 10)
    assert abs(f1["dur"] - f2["dur"]) < 1e-9 and abs(f1["dur"] - 1.0) < 1e-9


def test_tempo_ignores_vowels_next_to_vowels_and_target():
    norm = "tia ma"
    spans = [(0, 5), (5, 6), (6, 12), (12, 13), (13, 15), (15, 16)][:6]
    # target word 'tia' (0): only the 'a' of 'ma' (index 5) is a lone vowel outside -> its own 1 frame
    assert D.tempo(spans, norm, 0) == 1.0


def _env_from(levels, per=1):
    return np.repeat(np.asarray(levels, dtype=float), per)


def test_peak_counter():
    one = _env_from([-40, -20, -10, -20, -40])
    two = _env_from([-40, -10, -25, -10, -40])
    shallow = _env_from([-40, -10, -12, -10, -40])      # 2 dB dip < 3 dB: one nucleus
    quiet_bump = _env_from([-60, -10, -30, -40, -35, -60])   # second bump 25 dB under: ignored
    assert D.count_peaks(one, 0, 5) == 1
    assert D.count_peaks(two, 0, 5) == 2
    assert D.count_peaks(shallow, 0, 5) == 1
    assert D.count_peaks(quiet_bump, 0, 6) == 1
    assert D.count_peaks(two, 3, 3) == 0
    assert D.dip_db(two, 0, 5) == 15.0 and D.dip_db(one, 0, 5) == 0.0


def test_rms_envelope_two_bursts():
    sr = D.RATE
    t = np.arange(int(0.4 * sr)) / sr
    x = np.sin(2 * np.pi * 150 * t) * (((t > 0.02) & (t < 0.14)) | ((t > 0.22) & (t < 0.34)))
    env = D.rms_env_db(x)
    assert abs(len(env) - (len(x) - D.ENV_WIN) // D.ENV_HOP - 1) <= 0
    assert D.count_peaks(env, 0, len(env)) == 2
    y = np.sin(2 * np.pi * 150 * t) * ((t > 0.02) & (t < 0.34))
    assert D.count_peaks(D.rms_env_db(y), 0, len(env)) == 1


def test_env_span_frames_to_hops():
    assert D.env_span((3.0, 5.0)) == (6, 10)
    lo, hi = D.env_span((3.0, 3.0))
    assert hi == lo + 1


def test_hiatus_features_two_nuclei():
    norm = "ta ma sa dia"
    spans, pos = [], 0.0
    for ch in norm:
        spans.append((pos, pos + 2.0))
        pos += 2.0
    env = _env_from([-40] * 100)
    lo, hi = D.env_span((spans[10][0], spans[11][1]))
    env[lo + 1], env[hi - 2] = -10.0, -10.0
    env[lo + 2:hi - 2] = -30.0
    f = D.hiatus_features(spans, norm, 3, 10, env)
    assert f["peaks"] == 2.0 and f["dip_db"] >= 15
    assert abs(f["iv_dur"] - 2.0) < 1e-9


def test_status_rule_and_feature_fit():
    assert D.status_rule(0.95, 0.85) == "trusted"
    assert D.status_rule(0.95, 0.79) == "cannot-hear"
    assert D.status_rule(0.89, 0.85) == "cannot-hear"
    assert D.status_rule(None, None) == "cannot-hear"
    rng = np.random.default_rng(0)
    obs = []
    for i in range(40):
        long_ = i % 2 == 0
        obs.append(dict(word=f"w{i}", cls="LENGTH", kind="x", group="long" if long_ else "short",
                        truth="long" if long_ else "short", voice="F1",
                        margins={"dur": (2.0 if long_ else 1.0) + rng.normal(0, 0.05), "rel": rng.normal(0, 1)}))
    fitted, table = D.fit_feature(obs, "LENGTH", ("F1",))
    assert fitted["line"]["margin"] == "dur" and fitted["line"]["dir"] == 1
    assert 1.0 < fitted["line"]["thr"] < 2.0 and table["dur+"] > 0.95


def test_pair_helpers():
    assert D.pair_vowel_index("sud", "súd") == 1
    assert D.swap_word("Pol je slovo, ktoré dnes čítam.", "pol", "pól").startswith("Pól je")
    assert D.swap_word("Dnes čítam slovo sud veľmi pomaly.", "sud", "súd") == "Dnes čítam slovo súd veľmi pomaly."
    try:
        D.pair_vowel_index("sud", "sút")
    except ValueError:
        pass
    else:
        raise AssertionError
    for s, l in D.MINIMAL_PAIRS:
        D.pair_vowel_index(s, l)
    assert len(D.MINIMAL_PAIRS) >= 20
