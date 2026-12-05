"""Third listener: an acoustic probe of hard vs soft d/t/n, with no spelling knowledge.

    python -m tools.sk_diff.probe --plan | --render | --align-compare | --fit [--ver 1|2] | --loans

The probe never reads letters.  It takes the engine's audio around ONE consonant (consonant start to 60 ms into the
following vowel; the site is located by a CTC forced alignment of the sentence on the phone recognizer's log-probs),
summarizes log-mel frames (mean and slope per segment, consonant duration, spectral centroid) and a per-clip
z-normalization, and feeds them to an L2 logistic regression trained on words whose softness is certain by Slovak
spelling (native words only).  Output: p(soft) per clip, or no answer inside a dead band.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ENGINE = "supertonic"
SR = 16000
WIN, HOP, NFFT, NMELS = 400, 80, 512, 40       # 25 ms window, 5 ms hop
FMIN, FMAX = 50.0, 8000.0
V1_S, V2_S = 0.030, 0.060                       # first 30 ms of the vowel, 30-60 ms
CONS = ("d", "t", "n")
SOFT_PHONE = {"t": "c", "d": "ɟ", "n": "ɲ"}
FIT_VOICES = ("F1", "M1")
HELD_VOICES = ("F3", "M3")
TAKES = 2
PER_CELL = 66
HELD_FRAC = 0.20
CARRIER_SLOT = (0, 3, 4)
WEIGHTS = ROOT / "data" / "sk_diff_probe.json"
CAL_FILE = ROOT / "docs" / "evidence" / "sk-diff-probe-calibration.json"
PLAN_FILE = ROOT / "out" / "sk-diff" / "probe-plan.json"
EVID = ROOT / ".kilo" / "evidence" / "task-probe-sk-patterns.txt"
UD = [ROOT / "data" / "sources" / f"sk_snk-ud-{p}.conllu" for p in ("train", "dev", "test")]
GATE_ACC, GATE_LOW, GATE_CLASS = 0.90, 0.80, 0.85


def log(*a) -> None:
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        EVID.parent.mkdir(parents=True, exist_ok=True)
        with open(EVID, "a", encoding="utf-8") as f:
            f.write(s + "\n")
    except OSError:
        pass


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ------------------------------------------------------------------ acoustics (numpy only)
def mel_filterbank(n_mels: int = NMELS, n_fft: int = NFFT, sr: int = SR, fmin: float = FMIN,
                   fmax: float = FMAX) -> np.ndarray:
    """HTK triangular filters, shape (n_mels, n_fft // 2 + 1)."""
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)

    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        dn = (hi - freqs) / max(hi - mid, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    return fb


def mel_centers(n_mels: int = NMELS, sr: int = SR, fmin: float = FMIN, fmax: float = FMAX) -> np.ndarray:
    m = np.linspace(2595.0 * np.log10(1 + fmin / 700.0), 2595.0 * np.log10(1 + fmax / 700.0), n_mels + 2)
    return (700.0 * (10.0 ** (m / 2595.0) - 1.0))[1:-1]


_FB = None


def logmel(wav16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (log-mel [frames, NMELS], frame-centre times in seconds); 25 ms Hann window, 5 ms hop."""
    global _FB
    if _FB is None:
        _FB = mel_filterbank()
    x = np.asarray(wav16, dtype=np.float64)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    x = np.pad(x, (WIN // 2, WIN // 2), mode="reflect")
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(WIN)[None, :]
    pw = np.abs(np.fft.rfft(frames, NFFT, axis=1)) ** 2
    lm = np.log(pw @ _FB.T + 1e-10)
    return lm.astype(np.float32), (np.arange(n) * HOP / SR)


def znorm_clip(lm: np.ndarray) -> np.ndarray:
    """Per-mel z-score over the whole clip (removes voice / channel level and tilt)."""
    return (lm - lm.mean(axis=0, keepdims=True)) / (lm.std(axis=0, keepdims=True) + 1e-6)


def _seg_idx(times: np.ndarray, lo: float, hi: float) -> np.ndarray:
    idx = np.nonzero((times >= lo) & (times < hi))[0]
    if len(idx) == 0:
        idx = np.array([int(np.argmin(np.abs(times - (lo + hi) / 2.0)))])
    return idx


def seg_mean_slope(z: np.ndarray, times: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean and least-squares slope (per 10 ms) of every mel band over the frames centred in [lo, hi)."""
    idx = _seg_idx(times, lo, hi)
    seg = z[idx]
    mean = seg.mean(axis=0)
    if len(idx) < 2:
        return mean, np.zeros(z.shape[1])
    x = times[idx] * 100.0
    xc = x - x.mean()
    den = float((xc * xc).sum())
    slope = (xc[:, None] * (seg - mean)).sum(axis=0) / den if den > 0 else np.zeros(z.shape[1])
    return mean, slope


def segments(c0: float, c1: float, ver: int = 1):
    """The windows of one site: consonant, vowel 0-30 ms, vowel 30-60 ms (ver 2: finer cuts of the same span)."""
    if ver == 2:
        d = max(c1 - c0, 0.005)
        cut = [(c0, c0 + d / 3), (c0 + d / 3, c0 + 2 * d / 3), (c0 + 2 * d / 3, c1)]
        cut += [(c1 + 0.015 * i, c1 + 0.015 * (i + 1)) for i in range(4)]
        return cut
    return [(c0, c1), (c1, c1 + V1_S), (c1 + V1_S, c1 + V2_S)]


def site_features(lm: np.ndarray, times: np.ndarray, c0: float, c1: float, ver: int = 1) -> np.ndarray:
    """Feature vector of one site from raw log-mels (z-normalization happens here, per clip).

    ver 1: mean + slope of (consonant, vowel 0-30 ms, vowel 30-60 ms) -> 240, + consonant duration (ms) +
    consonant spectral centroid (kHz) = 242.
    ver 2: means only of 3 consonant thirds + four 15 ms vowel windows, plus the difference between the vowel
    onset and the consonant tail (the F2 transition), + duration + centroid."""
    z = znorm_clip(lm)
    segs = segments(c0, c1, ver)
    parts = []
    if ver == 2:
        ms = [seg_mean_slope(z, times, lo, hi)[0] for lo, hi in segs]
        parts = ms + [ms[3] - ms[2], ms[4] - ms[3]]
    else:
        for lo, hi in segs:
            m, s = seg_mean_slope(z, times, lo, hi)
            parts += [m, s]
    idx = _seg_idx(times, c0, max(c1, c0 + 1e-3))
    pw = np.exp(lm[idx].astype(np.float64)).mean(axis=0)
    cen = float((mel_centers() * pw).sum() / (pw.sum() + 1e-12)) / 1000.0
    return np.concatenate(parts + [np.array([(c1 - c0) * 1000.0, cen])]).astype(np.float64)


def resample16(wav: np.ndarray, sr: int) -> np.ndarray:
    from tools.sk_diff.letters import _resample
    return _resample(np.asarray(wav, dtype=np.float32), int(sr))


# ------------------------------------------------------------------ alignment on the phone recognizer
def phone_site_times(logp: np.ndarray, ids: list[int], blank: int, j: int, dur_s: float) -> tuple[float, float]:
    """Forced alignment of the phone string `ids` on `logp`; seconds (start, end) of phone j."""
    from tools.sk_diff import duration as D
    path = D.viterbi_path(np.asarray(logp, dtype=np.float64), list(ids), blank)
    spans = D.spans_from_path(path, len(ids))
    spf = dur_s / len(logp)
    s, e = spans[j]
    return s * spf, e * spf


def letter_site_times(lt, wav_path, sentence: str, token_index: int, char_in_word: int, dur_s: float):
    """The same for the letter recognizer: seconds (start, end) of one character of the word."""
    from tools.sk_diff import duration as D
    lp = lt.logprobs(wav_path)
    norm, spans = D.align(lp, sentence, lt=lt)
    a, _b = D.word_chars(norm, token_index)
    s, e = spans[a + char_in_word]
    spf = dur_s / len(lp)
    return s * spf, e * spf


# ------------------------------------------------------------------ logistic regression (numpy)
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def fit_logreg(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 60):
    """L2 logistic regression by Newton steps on standardized X; the intercept is not penalized.
    -> dict(mu, sd, w, b).  y in {0, 1} (1 = soft)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    n, d = Z.shape
    A = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(d + 1)
    R = np.eye(d + 1) * lam
    R[d, d] = 0.0
    for _ in range(iters):
        p = sigmoid(A @ w)
        g = A.T @ (p - y) + R @ w
        W = p * (1 - p) + 1e-9
        H = (A * W[:, None]).T @ A + R + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if float(np.abs(step).max()) < 1e-7:
            break
    return {"mu": mu, "sd": sd, "w": w[:d], "b": float(w[d])}


def predict_p(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.atleast_2d(np.asarray(X, dtype=np.float64)) - np.asarray(model["mu"])) / np.asarray(model["sd"])
    return sigmoid(Z @ np.asarray(model["w"]) + model["b"])


def decide(p: float, band: float):
    """'soft' / 'hard' / None (dead band: |p - 0.5| < band)."""
    if abs(p - 0.5) < band:
        return None
    return "soft" if p > 0.5 else "hard"


def fit_band(p: np.ndarray, y: np.ndarray, target: float = 0.95, fallback: float = 0.25) -> float:
    """Largest-coverage dead band whose answered accuracy on (train-only) data is >= target."""
    best = None
    for band in np.arange(0.0, 0.46, 0.01):
        keep = np.abs(p - 0.5) >= band
        if keep.sum() < max(10, 0.2 * len(p)):
            continue
        acc = float(((p[keep] > 0.5) == (y[keep] == 1)).mean())
        if acc >= target:
            best = float(round(band, 2))
            break
    return fallback if best is None else best


def split_words(words, frac: float = HELD_FRAC, key=lambda w: w) -> tuple[list, list]:
    """Deterministic split by WORD (hash order): (fit, held).  No word is in both."""
    ws = sorted(set(words), key=lambda w: hashlib.sha1(str(key(w)).encode("utf-8")).hexdigest())
    n_held = int(round(len(ws) * frac))
    return ws[n_held:], ws[:n_held]


# ------------------------------------------------------------------ the words (certain by spelling)
SOFT_LETTERS = "ďťň"
VOW_I, VOW_E = ("i", "í", "y", "ý"), ("e", "é", "ä")


def ud_counts() -> dict:
    cnt: Counter = Counter()
    for p in UD:
        for line in open(p, encoding="utf-8"):
            if line.startswith("#") or not line.strip():
                continue
            f = line.split("\t")
            if len(f) < 4 or "-" in f[0] or "." in f[0] or f[3] in ("PROPN", "PUNCT", "NUM", "X", "SYM"):
                continue
            if f[1].isalpha() and f[1] == f[1].lower():
                cnt[f[1]] += 1
    return cnt


def classify_word(w: str, tr) -> dict | None:
    """One certain site of a native word, or None.  Exactly one d/t/n/ď/ť/ň letter, followed by a vowel or the
    end of the word; the pole follows from the spelling and the espeak phone must agree with it."""
    from tools.sk_diff import loan, truth as T
    if not (2 <= len(w) <= 10) or loan.is_loan(w) or tr.loan_score(w) >= tr.threshold:
        return None
    units = T.parse_units(w)
    if not units:
        return None
    ks = [k for k, u in enumerate(units) if len(u.text) == 1 and u.text in "dtnďťň"]
    if len(ks) != 1:
        return None
    k = ks[0]
    letter = units[k].text
    nxt = units[k + 1].text if k + 1 < len(units) else ""
    if nxt and nxt[0] not in "aáeéiíoóuúyýô":
        return None
    cons = {"ď": "d", "ť": "t", "ň": "n"}.get(letter, letter)
    if letter in SOFT_LETTERS:
        pole, group = "soft", "explicit"
    elif nxt[:1] in ("i", "í"):
        pole, group = "soft", ("di" if nxt in ("i", "í") else "dia")
    else:
        pole, group = "hard", ""
    vclass = "i" if nxt in VOW_I else "e" if nxt in VOW_E else "other"
    ph = list(tr.expected(w)["phones"])
    al = T.align(units, ph)
    if not al:
        return None
    j0, j1, _ = al[k]
    want = SOFT_PHONE[cons] if pole == "soft" else cons
    if j1 - j0 != 1 or ph[j0] != want:
        return None
    return {"word": w, "cons": cons, "pole": pole, "vclass": vclass, "unit": k, "letter": letter,
            "start": units[k].start, "group": group}


def _pick(pool: list, quotas: list, total: int) -> list:
    """pool in frequency order; quotas = [(predicate, n)]; one word per 4-letter prefix, relaxed to fill."""
    chosen, seen = [], set()
    for pred, n in quotas:
        got = 0
        for e in pool:
            if got >= n:
                break
            if e in chosen or not pred(e) or e["word"][:4] in seen:
                continue
            chosen.append(e); seen.add(e["word"][:4]); got += 1
    for relax in (False, True):
        for e in pool:
            if len(chosen) >= total:
                break
            if e in chosen or (not relax and e["word"][:4] in seen):
                continue
            chosen.append(e); seen.add(e["word"][:4])
    return chosen[:total]


def harvest(tr, per_cell: int = PER_CELL) -> list[dict]:
    from tools.sk_diff import gold
    cnt = ud_counts()
    pools: dict = defaultdict(list)
    for w, _c in cnt.most_common():
        if w in gold.GOLD:
            continue
        info = classify_word(w, tr)
        if info:
            pools[(info["cons"], info["pole"])].append(info)
    out = []
    third = per_cell // 3
    for cons in CONS:
        hard = _pick(pools[(cons, "hard")],
                     [(lambda e: e["vclass"] == "e", third), (lambda e: e["vclass"] == "i", third),
                      (lambda e: e["vclass"] == "other", third)], per_cell)
        sp = sorted(pools[(cons, "soft")], key=lambda e: e["group"] != "explicit")
        half = per_cell // 2
        soft = _pick(sp, [(lambda e: e["group"] == "di", half), (lambda e: e["group"] != "di", half)], per_cell)
        out += hard + soft
    for cell in {(e["cons"], e["pole"]) for e in out}:
        for vc in ("e", "i", "other"):
            grp = [e for e in out if (e["cons"], e["pole"]) == cell and e["vclass"] == vc]
            fit, held = split_words([e["word"] for e in grp], HELD_FRAC)
            for e in grp:
                e["split"] = "held" if e["word"] in held else "fit"
    for split, voices in (("fit", FIT_VOICES), ("held", HELD_VOICES)):
        ws = sorted((e for e in out if e["split"] == split),
                    key=lambda e: hashlib.sha1(e["word"].encode()).hexdigest())
        for i, e in enumerate(ws):
            e["voice"] = voices[i % 2]
    return out


# ------------------------------------------------------------------ sentences, phones, renders
def carriers(word: str) -> list[tuple[str, int]]:
    from tools.sk_diff import gold
    return list(zip(gold.carrier_sentences(word), CARRIER_SLOT))


def sentence_flat(tr, sentence: str, index: int):
    """(flat phones of the sentence, offset of the target word, phones of the target word) as hear_word builds them."""
    from tools.sk_diff import hear
    ws = hear.sentence_words(sentence)
    per = []
    for i, (w, before, after) in enumerate(ws):
        per.append(hear._expected(tr, w, None if before else ws[i - 1][0], None if after else ws[i + 1][0]))
    flat = [p for r in per for p in r["phones"]]
    off = sum(len(r["phones"]) for r in per[:index])
    return flat, off, per[index]["phones"]


def target_site(word: str, phones: list[str], unit: int):
    from tools.sk_diff import truth as T
    units = T.parse_units(word)
    al = T.align(units, phones) if units else None
    if not al or unit >= len(al):
        return None
    j0, j1, _ = al[unit]
    return (j0, j1) if j1 - j0 == 1 else None


def render_plan_jobs(entries) -> list[tuple]:
    from tools.sk_diff import cache
    jobs = []
    for e in entries:
        for sentence, idx in carriers(e["word"]):
            text = cache.raw_text(sentence)
            for t in range(TAKES):
                jobs.append((e, sentence, idx, text, e["voice"], t))
    return jobs


def cmd_plan() -> list[dict]:
    from tools.sk_diff import hear
    tr = hear.default_truth()
    entries = harvest(tr)
    PLAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    PLAN_FILE.write_text(json.dumps(entries, ensure_ascii=False, indent=0), encoding="utf-8")
    c = Counter((e["cons"], e["pole"], e["split"]) for e in entries)
    log("plan: words", len(entries), "renders", len(entries) * 3 * TAKES)
    for k in sorted(c):
        log("  ", k, c[k])
    vc = Counter((e["pole"], e["vclass"], e["split"]) for e in entries)
    log("  vowel classes (pole, class, split):", dict(sorted(vc.items())))
    return entries


def load_plan() -> list[dict]:
    return json.loads(PLAN_FILE.read_text(encoding="utf-8"))


def cmd_render() -> None:
    import time
    from tools.sk_diff import cache
    from tools.sk_loop import judge as J
    entries = load_plan()
    jobs = render_plan_jobs(entries)
    judge = J.Judge(threads=4)
    t0, fails = time.time(), 0
    for n, (e, sentence, idx, text, voice, take) in enumerate(jobs, 1):
        r = cache.render(ENGINE, voice, "sk", text, take, None)
        if r is None:
            fails += 1
            continue
        key = cache.key_of(ENGINE, voice, "sk", text, take, None)
        cache.logits(judge, key, r[0], r[1])
        if n % 100 == 0:
            log(f"  renders {n}/{len(jobs)} failed={fails} {time.time() - t0:.0f}s")
    log(f"render done: {len(jobs)} jobs, {fails} failed, {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ rows: audio -> features
def phone_decision(logp, flat, a, b, letters, vocab, block, blank):
    """The phone listener's own decision on the site (the one RealEar.decide_item makes)."""
    from tools.sk_diff import hear, labels
    try:
        spec = hear.spec_for("SOFT", letters, flat[a:b], vocab)
        sc = hear.score_sites(logp, flat, [{"start": a, "end": b, "readings": spec["readings"]}], vocab, blank)
        return hear.verdict(spec, hear.margins_of(spec["space"], sc[0]["best"]), block)
    except (hear.Unjudgeable, labels.UnknownLabel):
        return "unjudgeable"


def clip_features(wav, sr, logp, flat, a, vocab, blank, ver=1, aligner="phones", extra=None):
    """-> (features, (c0, c1) seconds) for the phone at flat[a]."""
    from tools.sk_diff import labels
    dur = len(wav) / sr
    if aligner == "letters":
        c0, c1 = letter_site_times(*extra, dur_s=dur)
    else:
        c0, c1 = phone_site_times(logp, labels.strict_ids(flat, vocab), blank, a, dur)
    lm, times = logmel(resample16(wav, sr))
    return site_features(lm, times, c0, c1, ver), (c0, c1)


def build_rows(entries, ver=1, aligner="phones", limit=None, lt=None) -> tuple[list[dict], Counter]:
    import soundfile as sf
    from tools.sk_diff import cache, hear, labels
    tr = hear.default_truth()
    vocab = labels.load_vocab()
    blank = vocab.get("<pad>", 0)
    block = hear._block(hear.load_thresholds())
    rows, dropped = [], Counter()
    for e in entries[:limit]:
        for ci, (sentence, idx) in enumerate(carriers(e["word"])):
            text = cache.raw_text(sentence)
            flat, off, ph = sentence_flat(tr, sentence, idx)
            site = target_site(e["word"], ph, e["unit"])
            want = SOFT_PHONE[e["cons"]] if e["pole"] == "soft" else e["cons"]
            for take in range(TAKES):
                key = cache.key_of(ENGINE, e["voice"], "sk", text, take, None)
                base = {"word": e["word"], "cons": e["cons"], "pole": e["pole"], "vclass": e["vclass"],
                        "split": e["split"], "voice": e["voice"], "carrier": ci, "take": take, "key": key}
                wp = cache.clip_path(key)
                if not wp.exists():
                    dropped[(e["split"], e["pole"], "no-render")] += 1
                    continue
                if site is None or flat[off + site[0]] != want:
                    dropped[(e["split"], e["pole"], "no-site")] += 1
                    continue
                a = off + site[0]
                try:
                    logp = cache.logits(None, key, None, None)
                except Exception:
                    dropped[(e["split"], e["pole"], "no-logits")] += 1
                    continue
                heard = phone_decision(logp, flat, a, a + 1, e["letter"], vocab, block, blank)
                if heard != e["pole"]:
                    dropped[(e["split"], e["pole"], "phones-disagree:" + str(heard))] += 1
                    continue
                wav, sr = sf.read(wp, dtype="float32")
                try:
                    extra = None
                    if aligner == "letters":
                        extra = (lt, wp, sentence, idx, e["start"])
                    f, (c0, c1) = clip_features(wav, sr, logp, flat, a, vocab, blank, ver, aligner, extra)
                except Exception as ex:   # AlignError etc.
                    dropped[(e["split"], e["pole"], "align:" + type(ex).__name__)] += 1
                    continue
                rows.append({**base, "x": f, "c": (c0, c1)})
                dropped[(e["split"], e["pole"], "kept")] += 1
    return rows, dropped


# ------------------------------------------------------------------ steadiness of the two aligners
def cmd_align_compare(n_words: int = 120) -> str:
    from tools.sk_diff import letters as L
    from tools.sk_diff import cache
    entries = [e for e in load_plan() if cache.clip_path(cache.key_of(
        ENGINE, e["voice"], "sk", cache.raw_text(carriers(e["word"])[2][0]), 1, None)).exists()]
    step = max(1, len(entries) // n_words)
    sub = entries[::step][:n_words]
    lt = L.Letters()
    res = {}
    for name in ("phones", "letters"):
        rows, drop = build_rows(sub, 1, name, lt=lt)
        d = np.array([(r["c"][1] - r["c"][0]) * 1000 for r in rows])
        grp = defaultdict(list)
        for r, x in zip(rows, d):
            grp[(r["cons"], r["pole"], r["vclass"])].append(x)
        cvs = [np.std(v) / max(np.mean(v), 1e-9) for v in grp.values() if len(v) >= 5]
        # boundary steadiness: the consonant-end must sit where the spectrum changes (flux at c1 vs 40 ms either side)
        res[name] = {"n": len(rows), "mean_ms": float(d.mean()), "median_ms": float(np.median(d)),
                     "cv": float(np.mean(cvs)), "degenerate": float(np.mean((d < 20) | (d > 200))),
                     "dropped_align": int(sum(v for k, v in drop.items() if k[2].startswith("align")))}
        log(f"  aligner={name}: {res[name]}")
    pick = min(res, key=lambda k: (res[k]["cv"] + res[k]["degenerate"]))
    log(f"align-compare: steadier aligner = {pick} (lower mean CV of consonant duration within word-class groups "
        f"plus share of <20 ms or >200 ms spans)")
    return pick


# ------------------------------------------------------------------ fit / score
def arrays(rows):
    X = np.array([r["x"] for r in rows])
    y = np.array([1 if r["pole"] == "soft" else 0 for r in rows])
    c = np.array([r["cons"] for r in rows])
    return X, y, c


def add_cons(X, c):
    return np.hstack([X, np.array([[ch == k for k in CONS] for ch in c], dtype=float)])


LAMS = (0.3, 1, 3, 10, 30, 100, 300, 1000)


def select_config(rows) -> dict:
    """Choose per-consonant vs pooled and the L2 strength on a validation part of the TRAIN words only."""
    fit_w, val_w = split_words([r["word"] for r in rows], 0.25)
    vs = set(val_w)
    tr_rows = [r for r in rows if r["word"] not in vs]
    va_rows = [r for r in rows if r["word"] in vs]
    Xt, yt, ct = arrays(tr_rows)
    Xv, yv, cv_ = arrays(va_rows)
    table = {}
    for lam in LAMS:
        m = fit_logreg(add_cons(Xt, ct), yt, lam)
        p = predict_p(m, add_cons(Xv, cv_))
        table[("pooled", None, lam)] = p
        for k in CONS:
            mt, mv = ct == k, cv_ == k
            mm = fit_logreg(Xt[mt], yt[mt], lam)
            q = np.full(len(yv), 0.5)
            q[mv] = predict_p(mm, Xv[mv])
            table[("per", k, lam)] = q

    def acc(p, mask=None):
        mask = np.ones(len(yv), bool) if mask is None else mask
        return float(((p[mask] > 0.5) == (yv[mask] == 1)).mean())

    best_pooled = max(LAMS, key=lambda l: (acc(table[("pooled", None, l)]), l))
    per_lam, p_per = {}, np.full(len(yv), 0.5)
    for k in CONS:
        per_lam[k] = max(LAMS, key=lambda l: (acc(table[("per", k, l)], cv_ == k), l))
        p_per[cv_ == k] = table[("per", k, per_lam[k])][cv_ == k]
    a_pool, a_per = acc(table[("pooled", None, best_pooled)]), acc(p_per)
    mode = "per" if a_per > a_pool else "pooled"
    p_val = p_per if mode == "per" else table[("pooled", None, best_pooled)]
    band = fit_band(p_val, yv)
    return {"mode": mode, "lam_pooled": best_pooled, "lam_per": per_lam, "val_acc_pooled": a_pool,
            "val_acc_per": a_per, "band": band, "n_val_clips": len(yv), "n_val_words": len(vs),
            "val_acc_by_lam_pooled": {str(l): acc(table[("pooled", None, l)]) for l in LAMS}}


def fit_final(rows, cfg) -> dict:
    X, y, c = arrays(rows)
    if cfg["mode"] == "pooled":
        return {"pooled": fit_logreg(add_cons(X, c), y, cfg["lam_pooled"])}
    return {k: fit_logreg(X[c == k], y[c == k], cfg["lam_per"][k]) for k in CONS}


def predict_rows(models: dict, rows) -> np.ndarray:
    X, _y, c = arrays(rows)
    if "pooled" in models:
        return predict_p(models["pooled"], add_cons(X, c))
    p = np.full(len(rows), 0.5)
    for k in CONS:
        m = c == k
        if m.any():
            p[m] = predict_p(models[k], X[m])
    return p


def tally(ok, mask) -> dict:
    n = int(mask.sum())
    k = int(ok[mask].sum())
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "acc": (k / n if n else None), "wilson": [round(lo, 3), round(hi, 3)]}


def score_heldout(models, band, rows) -> dict:
    p = predict_rows(models, rows)
    _X, y, c = arrays(rows)
    ok = (p > 0.5) == (y == 1)
    pole = np.array([r["pole"] for r in rows])
    vcl = np.array([r["vclass"] for r in rows])
    words = np.array([r["word"] for r in rows])
    uniq = sorted(set(words))
    # word level: majority of the word's clip decisions (mean p)
    wp = {w: float(p[words == w].mean()) for w in uniq}
    wy = {w: int(y[words == w][0]) for w in uniq}
    wc = {w: c[words == w][0] for w in uniq}
    wv = {w: vcl[words == w][0] for w in uniq}
    wpl = {w: pole[words == w][0] for w in uniq}
    wok = np.array([(wp[w] > 0.5) == (wy[w] == 1) for w in uniq])
    wcs = np.array([wc[w] for w in uniq]); wvs = np.array([wv[w] for w in uniq]); wps = np.array([wpl[w] for w in uniq])
    ans = np.abs(p - 0.5) >= band
    out = {"clips": {"overall": tally(ok, np.ones(len(ok), bool))}, "words": {"overall": tally(wok, np.ones(len(wok), bool))}}
    for name, arr_c, arr_w in (("cons", c, wcs), ("pole", pole, wps), ("vclass", vcl, wvs)):
        for v in sorted(set(arr_c)):
            out["clips"][f"{name}={v}"] = tally(ok, arr_c == v)
            out["words"][f"{name}={v}"] = tally(wok, arr_w == v)
    for v in ("i", "e", "other"):
        for pl in ("soft", "hard"):
            m = (vcl == v) & (pole == pl)
            if m.any():
                out["clips"][f"vclass={v},pole={pl}"] = tally(ok, m)
    out["dead_band"] = {"band": band, "coverage": float(ans.mean()),
                        "answered_acc": float(ok[ans].mean()) if ans.any() else None,
                        "answered": int(ans.sum()), "of": int(len(ans))}
    return out


def gate_of(res: dict) -> dict:
    w = res["words"]
    ov = w["overall"]
    i_ = w.get("vclass=i", {}).get("acc")
    e_ = w.get("vclass=e", {}).get("acc")
    g = {"acc": ov["acc"] is not None and ov["acc"] >= GATE_ACC,
         "wilson_low": ov["wilson"][0] >= GATE_LOW,
         "class_i": i_ is not None and i_ >= GATE_CLASS,
         "class_e": e_ is not None and e_ >= GATE_CLASS}
    g["passed"] = all(g.values())
    return g


def cmd_fit(ver: int = 1, aligner: str = "phones", write: bool = True) -> dict:
    entries = load_plan()
    lt = None
    if aligner == "letters":
        from tools.sk_diff import letters as L
        lt = L.Letters()
    rows, dropped = build_rows(entries, ver, aligner, lt=lt)
    log(f"fit ver={ver} aligner={aligner}: rows kept {len(rows)}")
    drop_tab = defaultdict(dict)
    for (split, pole, why), n in sorted(dropped.items()):
        drop_tab[f"{split}/{pole}"][why] = n
    for k, v in drop_tab.items():
        log("  clips", k, v)
    train = [r for r in rows if r["split"] == "fit"]
    held = [r for r in rows if r["split"] == "held"]
    assert not ({r["word"] for r in train} & {r["word"] for r in held}), "word leakage"
    assert not ({r["voice"] for r in train} & set(HELD_VOICES)), "held-out voice in training"
    cfg = select_config(train)
    log("  selection (train words only):", {k: v for k, v in cfg.items() if k != "val_acc_by_lam_pooled"})
    models = fit_final(train, cfg)
    res = score_heldout(models, cfg["band"], held)             # scored ONCE
    gate = gate_of(res)
    log("  HELD-OUT (words, majority of clips):", json.dumps(res["words"], ensure_ascii=False))
    log("  HELD-OUT (clips):", json.dumps(res["clips"], ensure_ascii=False))
    log("  dead band:", res["dead_band"])
    log("  gate:", gate, f"=> {'PASSED' if gate['passed'] else 'FAILED'}")
    out = {"date": dt.date.today().isoformat(), "ver": ver, "aligner": aligner,
           "gate_rule": {"acc": GATE_ACC, "wilson_low": GATE_LOW, "class_i_e": GATE_CLASS, "unit": "word (majority of clips)"},
           "n_words": {"fit": len({r["word"] for r in train}), "held": len({r["word"] for r in held})},
           "n_clips": {"fit": len(train), "held": len(held)},
           "dropped": {k: v for k, v in drop_tab.items()}, "selection": cfg, "heldout": res, "gate": gate,
           "voices": {"fit": list(FIT_VOICES), "held": list(HELD_VOICES)}}
    if write:
        CAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        key = f"attempt_ver{ver}_{aligner}"
        prev = json.loads(CAL_FILE.read_text(encoding="utf-8")) if CAL_FILE.exists() else {}
        prev[key] = out
        prev["latest"] = key
        CAL_FILE.write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
        dump = {"version": 1, "status": "trusted" if gate["passed"] else "failed-gate", "feature_ver": ver,
                "aligner": aligner, "mode": cfg["mode"], "band": cfg["band"], "classes": ["SOFT"],
                "gate": gate, "heldout_words": res["words"]["overall"],
                "models": {k: {a: np.asarray(b).tolist() if a != "b" else b for a, b in m.items()}
                           for k, m in models.items()}}
        WEIGHTS.write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    return out


# ------------------------------------------------------------------ runtime listener
class Probe:
    """Loads data/sk_diff_probe.json; hears one site of one clip."""

    def __init__(self, path: Path | None = None, allow_failed: bool = False):
        d = json.loads(Path(path or WEIGHTS).read_text(encoding="utf-8"))
        if d.get("status") != "trusted" and not allow_failed:
            raise ValueError("probe weights did not pass their gate")
        self.ver, self.band, self.mode = d["feature_ver"], d["band"], d["mode"]
        self.models = {k: {"mu": np.array(m["mu"]), "sd": np.array(m["sd"]), "w": np.array(m["w"]), "b": m["b"]}
                       for k, m in d["models"].items()}

    def p_soft(self, x: np.ndarray, cons: str) -> float:
        if "pooled" in self.models:
            return float(predict_p(self.models["pooled"], add_cons(np.atleast_2d(x), [cons]))[0])
        return float(predict_p(self.models[cons], x)[0])

    def hear(self, wav, sr, logp, flat, a, vocab, blank=0, cons: str | None = None):
        """-> 'soft' / 'hard' / None for flat[a] (a t/d/n or its soft partner); None = dead band or no alignment."""
        from tools.sk_diff import hear as H
        ph = flat[a]
        cons = cons or H.HARD_OF.get(ph, ph)
        if cons not in CONS:
            return None
        try:
            x, _ = clip_features(wav, sr, logp, flat, a, vocab, blank, self.ver)
        except Exception:
            return None
        return decide(self.p_soft(x, cons), self.band)


def site_spans(tr, sentence: str, index: int):
    """({site index: flat position of its phone}, flat) for the SOFT sites of the word at `index`."""
    from tools.sk_diff import truth as T
    flat, off, ph = sentence_flat(tr, sentence, index)
    word = __import__("tools.sk_diff.hear", fromlist=["x"]).sentence_words(sentence)[index][0]
    units = T.parse_units(word)
    al = T.align(units, ph) if units else None
    out = {}
    if not al:
        return out, flat
    for k, u in enumerate(units):
        j0, j1, _ = al[k]
        if j1 - j0 == 1 and ph[j0] in ("t", "d", "n", "c", "ɟ", "ɲ"):
            out[u.start] = off + j0
    return out, flat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--align-compare", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--ver", type=int, default=1)
    ap.add_argument("--aligner", default="phones")
    ap.add_argument("--loans", action="store_true")
    a = ap.parse_args(argv)
    if a.plan:
        cmd_plan()
    if a.render:
        cmd_render()
    if a.align_compare:
        cmd_align_compare()
    if a.fit:
        cmd_fit(a.ver, a.aligner)
    if a.loans:
        from tools.sk_diff import probe_loans
        probe_loans.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
