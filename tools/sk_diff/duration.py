"""Measuring judge: durations from a CTC forced alignment, not "which sound is it".

    python -m tools.sk_diff.duration --calibrate        # LENGTH + HIATUS, same items/labels/split as calibrate.py
    python -m tools.sk_diff.duration --minimal-pairs    # does the letters listener hear vowel length, or spelling?

Alignment: Viterbi over the letter CTC log-probs of the whole carrier sentence (20 ms frames).  A letter's
duration = frames on the letter state + half of each adjacent blank run.  Everything is divided by the clip's own
tempo (median duration of the lone short vowels in the sentence, outside the target word).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import letters as L  # noqa: E402
from tools.sk_diff.letters import status_rule  # noqa: E402,F401  (same rule as calibrate.py)

FRAME_S = 0.02            # CTC frame
RATE = 16000
ENV_HOP = 160             # 10 ms
ENV_WIN = 320             # 20 ms
VOWELS = "aeiouyáéíóúýäô"
SHORT_VOWELS = "aeiouy"
THRESH_FILE = ROOT / "data" / "sk_diff_thresholds.duration.json"
CAL_FILE = ROOT / "docs" / "evidence" / "sk-diff-duration-calibration.json"
PAIRS_FILE = ROOT / "docs" / "evidence" / "sk-diff-length-minimal-pairs.json"
FEATURES = {"LENGTH": ("dur", "rel"), "HIATUS": ("i_dur", "iv_dur", "peaks", "dip_db")}
PEAK_DIP_DB = 3.0         # fixed a priori: a second nucleus must dip >= 3 dB between its neighbours
PEAK_FLOOR_DB = 15.0      # ignore peaks more than 15 dB under the span's own maximum


class AlignError(ValueError):
    pass


# ---------------------------------------------------------------- forced alignment
def viterbi_path(logp: np.ndarray, ids: list[int], blank: int = 0) -> np.ndarray:
    """Best CTC state path (state 2i+1 = ids[i], even states = blank) -> int array [T]."""
    T, N = len(logp), len(ids)
    if N == 0 or T < N:
        raise AlignError("too few frames")
    S = 2 * N + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = ids
    NEG = -1e30
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    delta = np.full(S, NEG)
    delta[0] = logp[0, blank]
    delta[1] = logp[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        c1 = np.concatenate(([NEG], delta[:-1]))
        c2 = np.concatenate(([NEG, NEG], delta[:-2]))
        c2 = np.where(skip_ok, c2, NEG)
        st = np.stack([delta, c1, c2])
        arg = st.argmax(axis=0)
        bp[t] = arg
        delta = st[arg, np.arange(S)] + logp[t, ext]
    s = S - 1 if delta[S - 1] >= delta[S - 2] else S - 2
    if delta[s] < NEG / 2:
        raise AlignError("no path")
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    return path


def spans_from_path(path: np.ndarray, n: int) -> list[tuple[float, float]]:
    """Per token (start_frame, end_frame): letter frames + half of each adjacent inner blank run."""
    out = []
    for i in range(n):
        idx = np.nonzero(path == 2 * i + 1)[0]
        if len(idx) == 0:
            raise AlignError("token not on path")
        before = int((path == 2 * i).sum()) if i > 0 else 0
        after = int((path == 2 * i + 2).sum()) if i < n - 1 else 0
        out.append((float(idx[0]) - before / 2.0, float(idx[-1] + 1) + after / 2.0))
    return out


def align(logp: np.ndarray, text: str, vocab_ids=None, blank: int = 0, lt=None):
    """-> (norm_text, [(start, end)] per character of the normalized text).  `lt` supplies ids/blank."""
    norm = L.normalize(text)
    ids = lt.ids(text) if lt is not None else vocab_ids
    b = lt.blank if lt is not None else blank
    path = viterbi_path(np.asarray(logp, dtype=np.float64), list(ids), b)
    return norm, spans_from_path(path, len(ids))


def word_chars(norm: str, token_index: int) -> tuple[int, int]:
    """[start, end) character offsets of the token_index-th word of the normalized text."""
    pos = 0
    for i, w in enumerate(norm.split(" ")):
        if i == token_index:
            return pos, pos + len(w)
        pos += len(w) + 1
    raise IndexError(token_index)


def word_span(spans, norm: str, token_index: int) -> tuple[float, float]:
    a, b = word_chars(norm, token_index)
    return spans[a][0], spans[b - 1][1]


def tempo(spans, norm: str, token_index: int) -> float:
    """Median frames of the lone short vowels (aeiouy not touching another vowel) outside the target word."""
    a, b = word_chars(norm, token_index)
    durs, allv = [], []
    for i, ch in enumerate(norm):
        if ch == " " or a <= i < b:
            continue
        d = spans[i][1] - spans[i][0]
        allv.append(d)
        prev = norm[i - 1] if i > 0 else " "
        nxt = norm[i + 1] if i + 1 < len(norm) else " "
        if ch in SHORT_VOWELS and prev not in VOWELS and nxt not in VOWELS:
            durs.append(d)
    pool = durs or allv
    return max(float(np.median(pool)), 1.0) if pool else 1.0


# ---------------------------------------------------------------- waveform envelope
def rms_env_db(wav16: np.ndarray) -> np.ndarray:
    """Smoothed RMS envelope in dB, 10 ms hop (20 ms window, [1,2,1] smoothing)."""
    x = np.asarray(wav16, dtype=np.float64)
    if len(x) < ENV_WIN:
        x = np.pad(x, (0, ENV_WIN - len(x)))
    n = 1 + (len(x) - ENV_WIN) // ENV_HOP
    idx = np.arange(ENV_WIN)[None, :] + ENV_HOP * np.arange(n)[:, None]
    rms = np.sqrt((x[idx] ** 2).mean(axis=1))
    if len(rms) >= 3:
        rms = np.convolve(np.pad(rms, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return 20.0 * np.log10(rms + 1e-6)


def count_peaks(env: np.ndarray, lo: int, hi: int, min_dip_db: float = PEAK_DIP_DB,
                floor_db: float = PEAK_FLOOR_DB) -> int:
    """Sonority peaks (nuclei) of env[lo:hi]: local maxima, neighbours merged unless the valley between
    them is >= min_dip_db under the LOWER peak; peaks > floor_db under the span maximum are ignored."""
    lo, hi = max(0, int(lo)), min(len(env), int(hi))
    if hi - lo < 1:
        return 0
    seg = env[lo:hi]
    top = float(seg.max())
    cand = []
    for i in range(lo, hi):
        left = env[i - 1] if i > 0 else -np.inf
        right = env[i + 1] if i + 1 < len(env) else -np.inf
        if env[i] >= left and env[i] > right and env[i] >= top - floor_db:
            cand.append(i)
    if not cand:
        return 1
    merged = [cand[0]]
    for q in cand[1:]:
        p = merged[-1]
        valley = float(env[p:q + 1].min())
        if min(env[p], env[q]) - valley < min_dip_db:
            if env[q] > env[p]:
                merged[-1] = q
        else:
            merged.append(q)
    return len(merged)


def dip_db(env: np.ndarray, lo: int, hi: int) -> float:
    """Continuous version of the peak count: deepest valley between a left and a right part of the span,
    measured under the lower of the two part maxima (0 when the envelope is single-humped)."""
    lo, hi = max(0, int(lo)), min(len(env), int(hi))
    if hi - lo < 3:
        return 0.0
    seg = env[lo:hi]
    lmax = np.maximum.accumulate(seg)
    rmax = np.maximum.accumulate(seg[::-1])[::-1]
    best = 0.0
    for s in range(1, len(seg) - 1):
        best = max(best, float(min(lmax[s - 1], rmax[s + 1]) - seg[s]))
    return best


def env_span(span: tuple[float, float]) -> tuple[int, int]:
    """Frame span -> envelope index span (one frame = 2 hops of 10 ms)."""
    per = FRAME_S * RATE / ENV_HOP
    return int(round(span[0] * per)), max(int(round(span[1] * per)), int(round(span[0] * per)) + 1)


# ---------------------------------------------------------------- features
def length_features(spans, norm, token_index, char_index) -> dict:
    t = tempo(spans, norm, token_index)
    d = spans[char_index][1] - spans[char_index][0]
    w0, w1 = word_span(spans, norm, token_index)
    return {"dur": d / t, "rel": d / max(w1 - w0, 1.0)}


def hiatus_features(spans, norm, token_index, char_index, env) -> dict:
    t = tempo(spans, norm, token_index)
    i0, v1 = spans[char_index], spans[char_index + 1]
    lo, hi = env_span((i0[0], v1[1]))
    return {"i_dur": (i0[1] - i0[0]) / t, "iv_dur": (v1[1] - i0[0]) / t,
            "peaks": float(count_peaks(env, lo, hi)), "dip_db": dip_db(env, lo, hi)}


def load_wav16(path) -> np.ndarray:
    import soundfile as sf
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return L._resample(wav, int(sr))


# ---------------------------------------------------------------- calibration (same items/labels/split as calibrate.py)
def build_obs(ctrl, jobs, keys, lt: L.Letters):
    """Observations shaped as letters.build_items, margins = duration features (LENGTH and HIATUS sites only)."""
    from tools.sk_diff import calibrate as C, truth as T
    obs, skipped = [], Counter()
    unit_cache: dict = {}

    def units_of(w, ph):
        if w not in unit_cache:
            us = T.parse_units(w)
            al = T.align(us, ph) if us else None
            unit_cache[w] = ([u.text for u in us], al) if us and al else (None, None)
        return unit_cache[w]

    for s, v, t, final in jobs:
        key = keys.get((s["sentence"], v, t))
        if key is None or not L._wav_path(key).exists():
            skipped["no-clip"] += 1
            continue
        wp = L._wav_path(key)
        lp = lt.logprobs(wp)
        try:
            norm, spans = align(lp, s["sentence"], lt=lt)
        except (AlignError, L.LetterError) as e:
            skipped[f"align:{e}"] += 1
            continue
        env = None
        toks = [m.group().lower() for m in __import__("re").finditer(r"[^\W\d_]+", s["sentence"])]
        slots = C.SLOTS[s["frame"]]
        for si, w in enumerate(s["words"]):
            ti = slots[si]
            if toks[ti] != w or norm.split(" ")[ti] != w:
                skipped["slot-mismatch"] += 1
                continue
            if w not in ctrl["words"]:
                continue
            texts, al = units_of(w, ctrl["words"][w]["phones"])
            if texts is None:
                skipped["no-units"] += 1
                continue
            w0, _ = word_chars(norm, ti)
            for st in ctrl["words"][w]["sites"]:
                if st["cls"] not in FEATURES:
                    continue
                k = next((i for i, (a, b, _) in enumerate(al) if a == st["start"] and b == st["end"]
                          and texts[i] == st["letters"]), None)
                if k is None:
                    skipped["no-unit-for-site"] += 1
                    continue
                ci = w0 + sum(len(x) for x in texts[:k])
                if st["cls"] == "LENGTH":
                    if len(texts[k]) != 1:
                        skipped["length-multichar"] += 1
                        continue
                    mg = length_features(spans, norm, ti, ci)
                else:
                    if len(texts[k]) != 2:
                        skipped["hiatus-not-2char"] += 1
                        continue
                    if env is None:
                        env = rms_env_db(load_wav16(wp))
                    mg = hiatus_features(spans, norm, ti, ci, env)
                obs.append(dict(word=w, cls=st["cls"], kind=st["kind"], group=st["pole"], truth=st["truth"],
                                voice=v, take=t, frame=s["frame"], slot=si, sub="", margins=mg))
    return obs, dict(skipped)


def fit_feature(obs, cls: str, voices) -> tuple[dict, dict]:
    """Single best (feature, direction, threshold) on `voices` only -> (fitted, fit table of all candidates)."""
    from tools.sk_diff import calibrate as C
    rows = [o for o in obs if o["cls"] == cls and o["voice"] in voices]
    table, best = {}, None
    for name in FEATURES[cls]:
        pos = [o["margins"][name] for o in rows if o["truth"] == C.POS[cls] and o["margins"].get(name) is not None]
        neg = [o["margins"][name] for o in rows if o["truth"] == C.NEG[cls] and o["margins"].get(name) is not None]
        for d in (1, -1):
            if not pos or not neg:
                continue
            thr, ba = C.fit_threshold(pos, neg, d)
            ent = {"thr": round(thr, 4), "dir": d, "margin": name, "bal_acc_fit": round(ba, 4)}
            table[f"{name}{'+' if d > 0 else '-'}"] = ent["bal_acc_fit"]
            if best is None or ba > best["bal_acc_fit"] + 1e-12:
                best = ent
    if best is None:
        return {"kinds": {}, "line": None}, table
    if cls == "HIATUS":
        return {"kinds": {"iV": best}, "line": None}, table
    return {"kinds": {}, "line": best}, table


def calibrate_run(lt: L.Letters | None = None) -> None:
    from tools.sk_diff import calibrate as C, cache, gold, labels, truth as T
    lt = lt or L.Letters()
    vocab = labels.load_vocab()
    wp = T.load_wikipron(T.SRC / "slk_latn_broad.tsv")
    freq = C.load_freq()
    ctrl = C.select_controls(wp, freq, set(gold.GOLD), vocab)
    jobs = C.render_plan(C.triples(sorted(ctrl["words"])), C.FIT_VOICES + C.HELD_VOICES)
    keys = {(s["sentence"], v, t): cache.key_of(C.ENGINE, v, "sk", final, t, None) for s, v, t, final in jobs}
    missing = sum(not L._wav_path(k).exists() for k in keys.values())
    print(f"controls: words={len(ctrl['words'])} clips={len(jobs)} missing={missing}", flush=True)
    dobs, dskip = build_obs(ctrl, jobs, keys, lt)
    lobs, lskip = L.build_items(ctrl, {}, jobs, keys, lt)
    print(f"duration obs={len(dobs)} skipped={dskip}; letter obs={len(lobs)} skipped={lskip}", flush=True)

    block, report, agree, fit_tables = {}, {}, {}, {}
    for cls in ("HIATUS", "LENGTH"):
        fitted, table = fit_feature(dobs, cls, C.FIT_VOICES)
        ev_fit = C.evaluate(dobs, cls, fitted, C.FIT_VOICES)
        ev_held = C.evaluate(dobs, cls, fitted, C.HELD_VOICES)           # scored ONCE
        st = status_rule(ev_held["overall"], ev_held["ci95"][0]) if (fitted["kinds"] or fitted["line"]) else "cannot-hear"
        block[cls] = {"status": st, "kinds": fitted["kinds"], **({"line": fitted["line"]} if fitted["line"] else {})}
        fit_tables[cls] = table
        dv = L.word_verdicts(dobs, cls, fitted, C.HELD_VOICES)
        lf = C.fit_class(lobs, cls, C.FIT_VOICES)
        lv = L.word_verdicts(lobs, cls, lf, C.HELD_VOICES)
        lev = C.evaluate(lobs, cls, lf, C.HELD_VOICES)
        ag = L.agreement(dv, lv)
        ag["duration_acc"], ag["letters_acc"] = ag.pop("phones_acc"), ag["letters_acc"]
        ag["only_duration_right"] = ag.pop("only_phones_right")
        agree[cls] = ag
        report[cls] = {"fit": ev_fit, "heldout": ev_held, "status": st, "chosen": fitted,
                       "fit_table_bal_acc": table, "letters_heldout": {"overall": lev["overall"], "ci95": lev["ci95"],
                                                                      "n": lev["n"], "status": L.status_rule(lev["overall"], lev["ci95"][0])}}
        h = ev_held
        print(f"{cls}: chosen={fitted} fit={ev_fit['overall']} held={h['overall']} CI={h['ci95']} n={h['n']} "
              f"poles={h['agree']} -> {st}", flush=True)
        print(f"  fit table (bal acc, fit only): {table}", flush=True)
        print(f"  letters held={lev['overall']} CI={lev['ci95']}; AGREEMENT: {json.dumps(ag)}", flush=True)

    today = dt.date.today().isoformat()
    digest = C.sha_of(C.numeric_block(block))
    n_words = {cls: {p: len({o['word'] for o in dobs if o['cls'] == cls and o['group'] == p})
                     for p in sorted({o['group'] for o in dobs if o['cls'] == cls})} for cls in FEATURES}
    THRESH_FILE.write_text(json.dumps({
        "schema": 1, "listener": "duration", "model_sha256_prefix": L.model_sha256_prefix(lt.model_dir),
        "date": today, "thresholds_sha256_numeric": digest, "status_rule_version": 2,
        "voices": {"fit": list(C.FIT_VOICES), "heldout": list(C.HELD_VOICES)}, "takes": C.TAKES,
        "n_words": n_words, "thresholds": block}, ensure_ascii=False, indent=1), encoding="utf-8")
    CAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    CAL_FILE.write_text(json.dumps({
        "listener": "duration", "date": today, "thresholds_sha256_numeric": digest, "n_words": n_words,
        "obs": len(dobs), "skipped": {"duration": dskip, "letters": lskip}, "classes": report, "agreement": agree,
        "labels": {"HIATUS": "WikiPron dictionary pronunciation of the spelled word (hear.spec_for): j+V = diph, "
                             "i+V / i+j+V = hiatus; the rendered text is the plain spelling, engine not forced",
                   "LENGTH": "spelling-and-dictionary: long letter with WikiPron long, short letter with short"},
        "features": {k: list(v) for k, v in FEATURES.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {THRESH_FILE.name} sha={digest[:12]} and {CAL_FILE.name}", flush=True)


# ---------------------------------------------------------------- Part B: minimal pairs
# (short, long) spellings; both members are real Slovak words; they differ in the length of ONE vowel only.
MINIMAL_PAIRS = [
    ("sud", "súd"), ("pas", "pás"), ("vila", "víla"), ("latka", "látka"), ("babka", "bábka"),
    ("sad", "sád"), ("rad", "rád"), ("zastavka", "zástavka"), ("muka", "múka"), ("pila", "píla"),
    ("krik", "krík"), ("pol", "pól"), ("raz", "ráz"), ("vina", "vína"), ("bar", "bár"),
    ("mur", "múr"), ("pili", "píli"), ("mala", "mála"), ("žil", "žíl"), ("pani", "páni"),
    ("tuto", "túto"), ("mile", "míle"), ("kola", "kóla"), ("pasa", "pása"),
]
PAIR_VOICES = ("F3", "M3")
PAIR_TAKES = 2


def pair_vowel_index(short: str, long_: str) -> int:
    d = [i for i, (a, b) in enumerate(zip(short, long_)) if a != b]
    if len(short) != len(long_) or len(d) != 1 or L.SHORT_OF.get(long_[d[0]]) != short[d[0]]:
        raise ValueError(f"not a one-vowel-length pair: {short}/{long_}")
    return d[0]


def swap_word(sentence: str, spoken: str, new: str) -> str:
    """Replace the (single) token spelled `spoken` by `new`, keeping a sentence-initial capital."""
    import re
    ms = [m for m in re.finditer(r"[^\W\d_]+", sentence) if m.group().lower() == spoken]
    m = ms[0]
    repl = new[:1].upper() + new[1:] if m.group()[:1].isupper() else new
    return sentence[:m.start()] + repl + sentence[m.end():]


def pair_clip_features(lt, wav_path, sentence, word, other, offset):
    """Duration feature of the target vowel, averaged over the two alignments (spelled as `word` / as `other`),
    so neither spelling decides the alignment."""
    lp = lt.logprobs(wav_path)
    vals = []
    for spelled in (word, other):
        s = swap_word(sentence, word, spelled) if spelled != word else sentence
        norm, spans = align(lp, s, lt=lt)
        ti = norm.split(" ").index(spelled.lower())
        w0, _ = word_chars(norm, ti)
        vals.append(length_features(spans, norm, ti, w0 + offset))
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def minimal_pairs_run(lt: L.Letters | None = None) -> None:
    from tools.sk_diff import calibrate as C, cache, gold
    lt = lt or L.Letters()
    freq = C.load_freq()
    rank = {w: i for i, w in enumerate(freq)}
    th = json.loads(THRESH_FILE.read_text(encoding="utf-8"))["thresholds"]["LENGTH"]["line"]
    lth = json.loads(L.THRESH_FILE.read_text(encoding="utf-8"))["thresholds"]["LENGTH"]["line"]
    rows, t0 = [], __import__("time").time()
    for si_, (short, long_) in enumerate(MINIMAL_PAIRS):
        off = pair_vowel_index(short, long_)
        for spoken, other, pole in ((short, long_, "short"), (long_, short, "long")):
            for ci, sent in enumerate(gold.carrier_sentences(spoken)):
                text = cache.raw_text(sent)
                for v in PAIR_VOICES:
                    for t in range(PAIR_TAKES):
                        key = cache.key_of(C.ENGINE, v, "sk", text, t, None)
                        if not L._wav_path(key).exists():
                            cache.render(C.ENGINE, v, "sk", text, t, None)
                        wp = L._wav_path(key)
                        if not wp.exists():
                            rows.append(dict(pair=[short, long_], pole=pole, carrier=ci, voice=v, take=t, error="no-clip"))
                            continue
                        r = dict(pair=[short, long_], pole=pole, carrier=ci, voice=v, take=t)
                        try:
                            lp = lt.logprobs(wp)
                            s_long = swap_word(sent, spoken, long_) if pole == "short" else sent
                            s_short = swap_word(sent, spoken, short) if pole == "long" else sent
                            m = lt.ctc(lp, lt.ids(s_long)) - lt.ctc(lp, lt.ids(s_short))
                            f = pair_clip_features(lt, wp, sent, spoken, other, off)
                            r.update(letters_margin=float(m), letters_argmax="long" if m > 0 else "short",
                                     letters_thr="long" if m > lth["thr"] else "short", dur=f["dur"], rel=f["rel"],
                                     duration="long" if (f[th["margin"]] > th["thr"]) == (th["dir"] > 0) else "short")
                        except (AlignError, L.LetterError) as e:
                            r["error"] = str(e)
                        rows.append(r)
        print(f"  pair {si_ + 1}/{len(MINIMAL_PAIRS)} {short}/{long_} t={__import__('time').time() - t0:.0f}s", flush=True)

    def acc(sel, key):
        ok = [r for r in rows if "error" not in r and sel(r)]
        k = sum(r[key] == r["pole"] for r in ok)
        lo, hi = C.wilson(k, len(ok))
        return {"right": k, "n": len(ok), "acc": round(k / len(ok), 3) if ok else None,
                "ci95": [round(lo, 3), round(hi, 3)]}

    out = {"date": dt.date.today().isoformat(), "voices": list(PAIR_VOICES), "takes": PAIR_TAKES, "text": "raw",
           "pairs": [list(p) for p in MINIMAL_PAIRS],
           "freq_rank": {w: rank.get(w) for p in MINIMAL_PAIRS for w in p},
           "duration_rule": th, "letters_rule": lth,
           "errors": sum("error" in r for r in rows), "clips": len(rows),
           "note": "lower bound: the engine itself may mispronounce; nothing tuned on this set", "results": {}}
    for key, name in (("letters_argmax", "letters (argmax long vs short spelling)"),
                      ("letters_thr", "letters (calibrated LENGTH threshold)"), ("duration", "duration (calibrated)")):
        out["results"][name] = {"all": acc(lambda r: True, key), "long": acc(lambda r: r["pole"] == "long", key),
                                "short": acc(lambda r: r["pole"] == "short", key)}
        print(name, json.dumps(out["results"][name]), flush=True)
    out["rows"] = rows
    PAIRS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PAIRS_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {PAIRS_FILE.name}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.duration")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--minimal-pairs", action="store_true")
    a = ap.parse_args(argv)
    if a.calibrate:
        calibrate_run()
    if a.minimal_pairs:
        minimal_pairs_run()


if __name__ == "__main__":
    main()
