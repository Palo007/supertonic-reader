"""Side-effect guard: does a respelling damage the word it was meant to fix?

    python -m tools.sk_diff.guard --calibrate            # intruder threshold + fidelity noise d
    python -m tools.sk_diff.guard --word vtedy --say vtedhy
    python -m tools.sk_diff.guard --sanity               # every staged row + the held candidates

A respelling can fix the target site and still hurt: an inserted letter can be pronounced
(`vtedhy` read with an h), or the rest of the word can drift. Two scripted checks replace the ear.

(a) intruder  A candidate that INSERTS a letter (h after a consonant) is acceptable only when the
    inserted sound is not heard. Per render: margin = logP(expected phones with h inserted after
    that consonant) - logP(expected phones). One threshold, calibrated on natural words (WikiPron /
    espeak phones) that really contain consonant + h versus frequent words with the same consonants
    and no h, rendered like calibrate.py (3 words per sentence, F1+M1 fit, F3+M3 held-out, 2 takes).
    The test is `trusted` only when the held-out word agreement is >= 0.90, else `cannot-judge`.
    One fit; the held-out score is reported, never used to re-tune.
(b) fidelity  f = logP(best expected phone string of the sentence; every site of the target may take
    its best alternative) / number of labels, per render. The candidate's renders are compared with
    the RAW spelling's renders (same carriers, voices, takes): `ok` when median f(candidate) >=
    median f(raw) - d, d = 95th percentile of the |median difference| of two random halves of the
    raw renders over all words that have them (take-to-take noise).

check() -> {intruder: ok|heard|cannot-judge|not-applicable, fidelity: ok|worse|cannot-judge,
            f_raw, f_cand, d, verdict: pass|fail|cannot-judge}; a failure outranks cannot-judge.
Phones and positions always come from the ORIGINAL word (truth), the audio from the candidate.
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import itertools
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold, hear, labels, loan, truth as T  # noqa: E402
from tools.sk_diff.calibrate import (FIT_VOICES, HELD_VOICES, SLOTS, THRESH_FILE, TAKES, eligible,  # noqa: E402
                                     espeak_phones, fit_threshold, load_freq, load_logp, render_plan,
                                     run_renders, triples, wilson)
from tools.sk_diff.fixsearch import SLOT, engine_string  # noqa: E402

ENGINE = "supertonic"
VOICES = ("F1", "M1")
TRUST_AGREE = 0.90
MIN_RENDERS = 6              # fewest renders per side for a fidelity verdict
MIN_RAW_FOR_D = 8            # a word needs this many cached raw renders to enter the noise estimate
N_SPLITS = 200
MAX_TAKES = 5
COMBO_CAP = 32               # alternative readings enumerated jointly for f
INSERTABLE = {"h": "h"}      # inserted letter -> recognizer label
CONSONANTS = set("bcčdďfgjklĺľmnňprŕsštťvzž")
POS_LETTERS = set("bdlrvz")  # consonants before h in native words (the prefixes od/pod/nad/roz/bez/v/z + h)
POS_CAP_PER_LETTER = 6
N_PER_POLE = 20
GUARD_CAL = ROOT / "docs" / "evidence" / "sk-diff-guard-calibration.json"
GUARD_OUT = ROOT / "docs" / "evidence" / "sk-diff-guard.json"
EVIDENCE_WORD_FILES = ("sk-diff-fixsearch-soft.json", "sk-diff-fixsearch-extra.json", "sk-diff-sweep.json")
# held candidates of the sanity run: (word, spelling)
HELD = (("vtedy", "vtedhy"), ("vtedy", "ftedy"), ("odvtedy", "odvtedhy"), ("podíde", "podhíde"),
        ("audienciu", "audhienciu"), ("audienciu", "auDienciu"))


# ---------------------------------------------------------------- what a spelling inserts
def inserted_letters(word: str, spell: str) -> list[dict]:
    """Insertions of `spell` against `word` (case-insensitive): [{at, text}] with `at` the letter index of
    `word` before which `text` stands. Substitutions (y for i, è for e, a capital) are not insertions."""
    a, b = word.lower(), spell.lower()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "insert":
            out.append({"at": i1, "text": b[j1:j2]})
        elif tag == "replace" and (j2 - j1) > (i2 - i1):
            out.append({"at": i2, "text": b[j1 + (i2 - i1):j2]})
    return out


def insertion_plan(word: str, spell: str) -> dict:
    """{"kind": "none" | "h" | "unsupported", "units": [unit index after which h is inserted], "why"}."""
    ins = inserted_letters(word, spell)
    sounds = [x for x in ins if any(c.isalpha() for c in x["text"])]
    if not sounds:
        return {"kind": "none", "units": [], "why": ""}
    units = T.parse_units(word.lower())
    ks = []
    for x in sounds:
        if x["text"] not in INSERTABLE:
            return {"kind": "unsupported", "units": [], "why": f"inserted {x['text']!r}"}
        k = next((k for k, u in enumerate(units) if u.end == x["at"]), None)
        if k is None or units[k].text not in CONSONANTS:
            return {"kind": "unsupported", "units": [], "why": "inserted letter does not follow a consonant"}
        ks.append(k)
    return {"kind": "h", "units": ks, "why": ""}


# ---------------------------------------------------------------- the sentence plan (phones from the RAW word)
def plan_for(word: str, ci: int, truth, vocab: dict) -> dict:
    sentence = gold.carrier_sentences(word)[ci]
    idx = SLOT[ci]
    ws = hear.sentence_words(sentence)
    per = []
    for i, (w, before, after) in enumerate(ws):
        prev = None if before else ws[i - 1][0]
        nxt = None if after else ws[i + 1][0]
        per.append(hear._expected(truth, w, prev, nxt))
    flat = [p for r in per for p in r["phones"]]
    off = sum(len(r["phones"]) for r in per[:idx])
    tgt = per[idx]
    units = T.parse_units(ws[idx][0])
    al = T.align(units, tgt["phones"]) if units else None
    sites = []
    if al:
        for s in tgt["sites"]:
            k = next((k for k, u in enumerate(units) if u.start == s["span"][0]), None)
            if k is None:
                continue
            j0, j1, _ = al[k]
            try:
                sp = hear.spec_for(s["class"], units[k].text, tgt["phones"][j0:j1], vocab)
            except hear.Unjudgeable:
                continue
            sites.append({"start": off + j0, "end": off + j1, "readings": sp["readings"]})
    return {"flat": flat, "off": off, "al": al, "sites": sites, "phones": tgt["phones"]}


class Scorer:
    """CTC scores of phone strings on one logp array, memoized."""

    def __init__(self, logp, vocab):
        self.logp, self.vocab, self.blank, self.memo = logp, vocab, vocab.get("<pad>", 0), {}

    def __call__(self, seq) -> float:
        k = tuple(seq)
        if k not in self.memo:
            self.memo[k] = hear.ctc(self.logp, labels.strict_ids(list(seq), self.vocab), self.blank)
        return self.memo[k]


def fidelity_f(logp, plan: dict, vocab: dict) -> float:
    """logP(best expected string) / its number of labels; the target's sites may take any reading."""
    sc = Scorer(logp, vocab)
    flat, sites = plan["flat"], plan["sites"]
    best = (sc(flat), len(flat))
    if sites:
        order = sorted(sites, key=lambda s: (s["start"], s["end"]))
        overlap = any(b["start"] < a["end"] for a, b in zip(order, order[1:]))
        n = 1
        for s in order:
            n *= len(s["readings"])
        if not overlap and n <= COMBO_CAP:
            cands = [[(s["start"], s["end"], s["readings"][c][1]) for s, c in zip(order, combo)]
                     for combo in itertools.product(*[range(len(s["readings"])) for s in order])]
        else:                                    # independent best per site, then the winners together
            cands, win = [], []
            for s in order:
                one = [[(s["start"], s["end"], labs)] for _t, labs in s["readings"]]
                cands += one
                win.append(max(one, key=lambda r: sc(hear._replace(flat, r)))[0])
            if not overlap:
                cands.append(win)
        for repl in cands:
            seq = hear._replace(flat, repl)
            v = sc(seq)
            if v / max(len(seq), 1) > best[0] / max(best[1], 1):
                best = (v, len(seq))
    return best[0] / max(best[1], 1)


def intruder_margin(logp, plan: dict, units: list[int], vocab: dict) -> float:
    """logP(expected phones with h inserted after each listed unit) - logP(expected phones)."""
    al = plan["al"]
    if not al or "h" not in vocab:
        raise hear.Unjudgeable("no alignment or no h label")
    flat = plan["flat"]
    at = sorted((plan["off"] + al[k][1] for k in units), reverse=True)
    withh = list(flat)
    for p in at:
        withh.insert(p, "h")
    sc = Scorer(logp, vocab)
    return sc(withh) - sc(flat)


# ---------------------------------------------------------------- renders
def _logp_path(key: str, cache_dir=None) -> Path:
    return Path(cache_dir or cache.CACHE_DIR) / "logp" / f"{key}.npz"


class CacheRenders:
    """Renders of (word, spelling) in the three carriers: from the logits cache, the missing ones rendered.

    get(word, spell, combos=None) -> [{ci, voice, take, logp}]. `combos` = [(ci, voice, take)]; when
    omitted, the combinations already in the cache for this spelling, else take 0..1 of both voices."""

    def __init__(self, engine=None, judge=None, cache_dir=None, voices=VOICES, render_missing=True,
                 min_takes=2):
        self.engine, self.judge, self.cache_dir = engine, judge, cache_dir
        self.voices, self.render_missing, self.min_takes = tuple(voices), render_missing, min_takes
        self.rendered = 0

    def _key(self, word, spell, ci, voice, take):
        text = engine_string(gold.carrier_sentences(word)[ci], ci, spell)
        return text, cache.key_of(ENGINE, voice, "sk", text, take, None)

    def cached_combos(self, word, spell):
        out = []
        for ci in range(3):
            for v in self.voices:
                for t in range(MAX_TAKES):
                    if _logp_path(self._key(word, spell, ci, v, t)[1], self.cache_dir).exists():
                        out.append((ci, v, t))
        return out

    def get(self, word, spell, combos=None):
        combos = combos or self.cached_combos(word, spell) or [
            (ci, v, t) for ci in range(3) for v in self.voices for t in range(self.min_takes)]
        out = []
        for ci, v, t in combos:
            text, key = self._key(word, spell, ci, v, t)
            p = _logp_path(key, self.cache_dir)
            if not p.exists():
                if not self.render_missing:
                    continue
                r = cache.render(ENGINE, v, "sk", text, t, None, engine=self.engine, cache_dir=self.cache_dir)
                if r is None:
                    continue
                self.rendered += 1
                if self.judge is None:
                    from tools.sk_diff.sweep import LazyJudge
                    self.judge = LazyJudge()
                cache.logits(self.judge, key, r[0], r[1], cache_dir=self.cache_dir)
            with np.load(p) as z:
                out.append({"ci": ci, "voice": v, "take": t, "logp": z["logp"].astype(np.float32)})
        return out


# ---------------------------------------------------------------- thresholds
def load_guard(path: Path | None = None) -> dict | None:
    th = hear.load_thresholds(path)
    return (th or {}).get("guard")


def store_guard(block: dict, path: Path | None = None) -> None:
    """Add / replace the top-level key `guard` only; the file is re-read immediately before writing."""
    p = Path(path or THRESH_FILE)
    d = json.loads(p.read_text(encoding="utf-8"))
    d["guard"] = block
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def _median(xs):
    return float(statistics.median(xs)) if xs else None


# ---------------------------------------------------------------- the check
def check(word: str, spell: str, *, renders=None, truth=None, vocab=None, thresholds=None) -> dict:
    """See the module docstring. `renders` provides get(word, spell, combos=None); `thresholds` is the
    `guard` block of data/sk_diff_thresholds.json."""
    word = word.lower()
    vocab = vocab or labels.load_vocab()
    truth = truth or hear.default_truth()
    g = thresholds if thresholds is not None else (load_guard() or {})
    renders = renders or CacheRenders()
    ins = insertion_plan(word, spell)
    cand = renders.get(word, spell)
    combos = [(r["ci"], r["voice"], r["take"]) for r in cand]
    raw = renders.get(word, word, combos) if combos else []
    plans: dict = {}

    def plan(ci):
        if ci not in plans:
            plans[ci] = plan_for(word, ci, truth, vocab)
        return plans[ci]

    out = {"word": word, "spell": spell, "n_cand": len(cand), "n_raw": len(raw), "reasons": []}
    # (a) intruder
    ent = g.get("intruder") or {}
    if ins["kind"] == "none":
        out["intruder"] = "not-applicable"
    elif ins["kind"] == "unsupported":
        out["intruder"] = "cannot-judge"
        out["reasons"].append(f"intruder: {ins['why']}")
    else:
        try:
            ms = [intruder_margin(r["logp"], plan(r["ci"]), ins["units"], vocab) for r in cand]
        except (hear.Unjudgeable, labels.UnknownLabel) as e:
            ms = []
            out["reasons"].append(f"intruder: {e}")
        ms = [m for m in ms if math.isfinite(m)]
        out["intruder_margin"] = _median(ms)
        if ent.get("status") != "trusted" or "thr" not in ent:
            out["intruder"] = "cannot-judge"
            out["reasons"].append("intruder test not trusted" if ms else "intruder: no renders")
            if ms:
                out["heard_frac_untrusted"] = round(sum(m > ent.get("thr", 0.0) for m in ms) / len(ms), 3)
        elif not ms:
            out["intruder"] = "cannot-judge"
        else:
            frac = sum(m > ent["thr"] for m in ms) / len(ms)
            out["heard_frac"] = round(frac, 3)
            out["intruder"] = "heard" if frac > 0.5 else "ok"
    # (b) fidelity
    d = (g.get("fidelity") or {}).get("d")
    out["d"] = d
    try:
        fc = [fidelity_f(r["logp"], plan(r["ci"]), vocab) for r in cand]
        fr = [fidelity_f(r["logp"], plan(r["ci"]), vocab) for r in raw]
    except (hear.Unjudgeable, labels.UnknownLabel) as e:
        fc = fr = []
        out["reasons"].append(f"fidelity: {e}")
    fc, fr = [x for x in fc if math.isfinite(x)], [x for x in fr if math.isfinite(x)]
    out["f_cand"], out["f_raw"] = _median(fc), _median(fr)
    if len(fc) < MIN_RENDERS or len(fr) < MIN_RENDERS or d is None:
        out["fidelity"] = "cannot-judge"
        out["reasons"].append("fidelity: too few renders or no d")
    else:
        out["fidelity"] = "ok" if out["f_cand"] >= out["f_raw"] - d else "worse"
    if out["intruder"] == "heard" or out["fidelity"] == "worse":
        out["verdict"] = "fail"
    elif "cannot-judge" in (out["intruder"], out["fidelity"]):
        out["verdict"] = "cannot-judge"
    else:
        out["verdict"] = "pass"
    return out


# ---------------------------------------------------------------- calibration (a): intruder controls
def select_controls(wp, freq, vocab, tr=None) -> dict:
    """{"words": {w: {phones, has_h, after (phone index after the consonant), letter, rank, src}},
    "pos": [w], "neg": [w]}. Positives: frequent native words with consonant + h (WikiPron entry preferred,
    else espeak). Negatives: frequent native words without h that have the same consonants before a vowel."""
    def native(w):
        return loan.loan_score(w) < loan.THRESHOLD and not any(x in w for x in ("th", "ph", "sh", "w", "q", "x"))

    def phones_of(w):
        prons = {tuple(p) for p in wp.get(w, [])}
        if len(prons) == 1:
            return list(next(iter(prons))), "W"
        return list(T._espeak_word(w)), "E"

    rank = {w: i for i, w in enumerate(freq)}
    pos, per_letter, prefixes = [], defaultdict(int), set()
    cand = []
    for w in freq[:40000]:
        if not (4 <= len(w) <= 12) or not w.isalpha() or "h" not in w or not native(w) or w in gold.GOLD:
            continue
        units = T.parse_units(w)
        ks = [k for k, u in enumerate(units) if u.text == "h" and k > 0
              and units[k - 1].text in POS_LETTERS]
        if units and ks:
            cand.append((w, units, ks))
    cand.sort(key=lambda x: (x[0] not in wp, rank[x[0]]))                   # WikiPron entries first
    chosen = []
    for w, units, ks in cand:
        if len(chosen) >= N_PER_POLE:
            break
        ph, src = phones_of(w)
        al = T.align(units, ph)
        if not al or w[:5] in prefixes:
            continue
        k = next((k for k in ks if ph[al[k][0]:al[k][1]] == ["h"]), None)
        if k is None:
            continue
        letter = units[k - 1].text
        if per_letter[letter] >= POS_CAP_PER_LETTER:
            continue
        try:
            labels.strict_ids(ph, vocab)
        except labels.UnknownLabel:
            continue
        per_letter[letter] += 1
        prefixes.add(w[:5])
        chosen.append((w, dict(phones=ph, has_h=True, after=al[k - 1][1], hpos=al[k][0], letter=letter,
                               rank=rank[w], src=src)))
    words = {w: i for w, i in chosen}
    want = defaultdict(int)
    for _w, i in chosen:
        want[i["letter"]] += 1
    neg_prefix, neg = set(), []
    have = defaultdict(int)
    vowels = "aáäeéiíyýoóôuú"
    for w in freq[:20000]:
        if len(neg) >= len(chosen):
            break
        if not (4 <= len(w) <= 10) or not w.isalpha() or "h" in w or not native(w) or w in gold.GOLD or w in words:
            continue
        ph, src = phones_of(w)
        units = T.parse_units(w)
        al = T.align(units, ph) if units else None
        if not al or w[:5] in neg_prefix:
            continue
        try:
            labels.strict_ids(ph, vocab)
        except labels.UnknownLabel:
            continue
        for k, u in enumerate(units[:-1]):
            nxt = units[k + 1].text
            if u.text in want and have[u.text] < want[u.text] and nxt[0] in vowels \
                    and not (u.text in ("d", "t", "n") and nxt[0] in "eéií"):
                have[u.text] += 1
                neg_prefix.add(w[:5])
                neg.append(w)
                words[w] = dict(phones=ph, has_h=False, after=al[k][1], hpos=None, letter=u.text,
                                rank=rank[w], src=src)
                break
    return {"words": words, "pos": [w for w, _ in chosen], "neg": neg}


def score_controls(ctrl: dict, jobs, keys, vocab) -> list[dict]:
    """One observation per (control word, voice, take, slot): margin = logP(with h) - logP(without h)."""
    blank = vocab.get("<pad>", 0)
    words, obs = ctrl["words"], []
    for s, v, t, final in jobs:
        key = keys.get((s["sentence"], v, t))
        if key is None:
            continue
        try:
            logp = load_logp(key)
        except Exception:
            continue
        toks = [m.group().lower() for m in hear.WORD_RE.finditer(s["sentence"])]
        flat, offs = [], []
        for w in toks:
            offs.append(len(flat))
            flat += words[w]["phones"] if w in words and w in s["words"] else espeak_phones(w)
        sc = Scorer(logp, vocab)
        for si, w in enumerate(s["words"]):
            info = words[w]
            a = offs[SLOTS[s["frame"]][si]]
            if info["has_h"]:
                withh = list(flat)
                without = flat[:a + info["hpos"]] + flat[a + info["hpos"] + 1:]
            else:
                without = list(flat)
                withh = flat[:a + info["after"]] + ["h"] + flat[a + info["after"]:]
            try:
                m = sc(withh) - sc(without)
            except labels.UnknownLabel:
                continue
            if math.isfinite(m):
                obs.append({"word": w, "truth": "heard" if info["has_h"] else "silent", "voice": v, "take": t,
                            "frame": s["frame"], "margin": m})
    return obs


def evaluate(obs, thr: float, voices) -> dict:
    """Word-level agreement: a word is right when more than half of its renders agree with its truth."""
    per = defaultdict(list)
    tr = {}
    for o in obs:
        if o["voice"] in voices:
            per[o["word"]].append((o["margin"] > thr) == (o["truth"] == "heard"))
            tr[o["word"]] = o["truth"]
    poles = defaultdict(lambda: [0, 0])
    wrong = []
    for w, oks in per.items():
        right = sum(oks) / len(oks) > 0.5
        poles[tr[w]][1] += 1
        poles[tr[w]][0] += right
        if not right:
            wrong.append({"word": w, "truth": tr[w], "agree": round(sum(oks) / len(oks), 2), "n": len(oks)})
    K = sum(v[0] for v in poles.values())
    N = sum(v[1] for v in poles.values())
    lo, hi = wilson(K, N)
    return {"n_words": {g: v[1] for g, v in poles.items()},
            "agree": {g: round(v[0] / v[1], 3) for g, v in poles.items() if v[1]},
            "overall": round(K / N, 3) if N else None, "ci95": [round(lo, 3), round(hi, 3)], "n": N,
            "disagreements": wrong}


def fit_intruder(obs) -> dict:
    """One threshold on the fit voices; held-out agreement decides `trusted`."""
    fit = [o for o in obs if o["voice"] in FIT_VOICES]
    pos = [o["margin"] for o in fit if o["truth"] == "heard"]
    neg = [o["margin"] for o in fit if o["truth"] == "silent"]
    thr, ba = fit_threshold(pos, neg, 1)
    ev_fit, ev_held = evaluate(obs, thr, FIT_VOICES), evaluate(obs, thr, HELD_VOICES)
    ok = ev_held["overall"] is not None and ev_held["overall"] >= TRUST_AGREE
    return {"thr": round(thr, 4), "bal_acc_fit": round(ba, 4), "status": "trusted" if ok else "cannot-judge",
            "rule": f"held-out word agreement >= {TRUST_AGREE}", "fit": ev_fit, "heldout": ev_held}


def step_intruder(engine=None, judge_factory=None, log=print) -> tuple[dict, dict]:
    vocab = labels.load_vocab()
    wp = T.load_wikipron(T.SRC / "slk_latn_broad.tsv")
    ctrl = select_controls(wp, load_freq(), vocab)
    sents = triples(sorted(ctrl["words"]))
    jobs = render_plan(sents, FIT_VOICES + HELD_VOICES)
    log(f"controls: {len(ctrl['pos'])} with h, {len(ctrl['neg'])} without; sentences={len(sents)} renders={len(jobs)}")
    keys, stats = run_renders(jobs, engine, judge_factory=judge_factory)
    obs = score_controls(ctrl, jobs, keys, vocab)
    return {"controls": ctrl, "stats": stats, "obs": len(obs), **fit_intruder(obs)}, ctrl


# ---------------------------------------------------------------- calibration (b): fidelity noise
def evidence_words(evidence_dir: Path | None = None) -> list[str]:
    d = Path(evidence_dir or ROOT / "docs" / "evidence")
    out: dict = {}
    for name in EVIDENCE_WORD_FILES:
        p = d / name
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        ws = doc.get("words") or doc.get("measurements") or {}
        for w in ws:
            out[w] = 1
        for c in doc.get("candidates", []) if isinstance(doc.get("candidates"), list) else []:
            if isinstance(c, dict) and "word" in c:
                out[c["word"]] = 1
    return list(out)


def noise_d(f_by_word: dict[str, list[float]], n_splits: int = N_SPLITS, seed: int = 0,
            min_n: int = MIN_RAW_FOR_D) -> dict:
    """95th percentile of |median(half A) - median(half B)| over random halves of each word's raw renders."""
    rng = random.Random(seed)
    diffs, used = [], []
    for w, fs in sorted(f_by_word.items()):
        if len(fs) < min_n:
            continue
        used.append(w)
        idx = list(range(len(fs)))
        for _ in range(n_splits):
            rng.shuffle(idx)
            h = len(idx) // 2
            a, b = [fs[i] for i in idx[:h]], [fs[i] for i in idx[h:2 * h]]
            diffs.append(abs(statistics.median(a) - statistics.median(b)))
    if not diffs:
        return {"d": None, "n_words": 0, "n_splits": 0}
    return {"d": round(float(np.percentile(diffs, 95)), 4), "n_words": len(used), "words": used,
            "n_splits_per_word": n_splits, "median_abs_diff": round(float(np.median(diffs)), 4),
            "seed": seed}


def step_noise(truth, vocab, words=None, renders=None) -> dict:
    renders = renders or CacheRenders(render_missing=False)
    f_by_word = {}
    for w in words or evidence_words():
        try:
            rs = renders.get(w, w)
            f_by_word[w] = [fidelity_f(r["logp"], plan_for(w, r["ci"], truth, vocab), vocab) for r in rs]
        except (hear.Unjudgeable, labels.UnknownLabel, IndexError):
            continue
    f_by_word = {w: [x for x in fs if math.isfinite(x)] for w, fs in f_by_word.items()}
    res = noise_d(f_by_word)
    res["raw_renders"] = {w: len(fs) for w, fs in f_by_word.items() if fs}
    return res


# ---------------------------------------------------------------- sanity run
def staged_rows(path: Path | None = None) -> list[tuple[str, str]]:
    p = Path(path or ROOT / "data" / f"sk_fixes.{ENGINE}.diff.json")
    rows = json.loads(p.read_text(encoding="utf-8")).get("words", {})
    return [(w, r["say"]) for w, r in rows.items()]


def step_sanity(renders=None, truth=None, vocab=None, thresholds=None, log=print) -> dict:
    vocab = vocab or labels.load_vocab()
    truth = truth or hear.default_truth()
    renders = renders or CacheRenders()
    g = thresholds if thresholds is not None else load_guard()
    res = {"rows": [], "held": []}
    for kind, pairs in (("rows", staged_rows()), ("held", list(HELD))):
        for w, sp in pairs:
            r = check(w, sp, renders=renders, truth=truth, vocab=vocab, thresholds=g)
            res[kind].append(r)
            log(f"{kind[:4]} {w}->{sp}: {r['verdict']} (intruder={r['intruder']} fidelity={r['fidelity']} "
                f"f_raw={r['f_raw']} f_cand={r['f_cand']} n={r['n_raw']}/{r['n_cand']})")
    return res


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.guard")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--word")
    ap.add_argument("--say")
    ap.add_argument("--no-render", action="store_true", help="never render: use the cache only")
    a = ap.parse_args(argv)
    vocab = labels.load_vocab()
    lines = []

    def say(m):
        print(m, flush=True)
        lines.append(m)

    if a.calibrate:
        truth = hear.default_truth()
        cal, _ctrl = step_intruder(log=say)
        noise = step_noise(truth, vocab)
        block = {"date": dt.date.today().isoformat(), "voices": {"fit": list(FIT_VOICES), "heldout": list(HELD_VOICES)},
                 "takes": TAKES,
                 "intruder": {k: cal[k] for k in ("thr", "bal_acc_fit", "status", "rule")}
                 | {"fit_agree": cal["fit"]["overall"], "heldout_agree": cal["heldout"]["overall"],
                    "heldout_ci95": cal["heldout"]["ci95"],
                    "n_words": cal["heldout"]["n_words"]},
                 "fidelity": {"d": noise["d"], "n_words": noise["n_words"],
                              "rule": "95th percentile of |median difference| of random raw halves"}}
        store_guard(block)
        GUARD_CAL.parent.mkdir(parents=True, exist_ok=True)
        GUARD_CAL.write_text(json.dumps({**block, "intruder_detail": {
            k: v for k, v in cal.items() if k != "controls"}, "controls": {
            w: {k: v for k, v in i.items() if k != "phones"} | {"phones": " ".join(i["phones"])}
            for w, i in cal["controls"]["words"].items()}, "noise": noise}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        h, f = cal["heldout"], cal["fit"]
        say(f"intruder: n pos/neg words={cal['heldout']['n_words']} thr={cal['thr']} "
            f"fit={f['overall']} CI={f['ci95']} held={h['overall']} CI={h['ci95']} poles={h['agree']} -> {cal['status']}")
        say(f"fidelity noise: d={noise['d']} words={noise['n_words']} splits/word={noise.get('n_splits_per_word')}")
    if a.word and a.say:
        r = check(a.word, a.say, renders=CacheRenders(render_missing=not a.no_render), vocab=vocab)
        say(json.dumps(r, ensure_ascii=False, default=float))
    if a.sanity:
        res = step_sanity(renders=CacheRenders(render_missing=not a.no_render), vocab=vocab, log=say)
        rows, held = res["rows"], res["held"]
        npass = sum(r["verdict"] == "pass" for r in rows)
        GUARD_OUT.write_text(json.dumps({"date": dt.date.today().isoformat(), "guard": load_guard(), **res},
                                        ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        say(f"sanity: rows pass {npass}/{len(rows)}; fail "
            + ", ".join(f"{r['word']}(f_raw={_r(r['f_raw'])},f_cand={_r(r['f_cand'])})"
                        for r in rows if r["verdict"] == "fail")
            + "; cannot-judge " + ", ".join(r["word"] for r in rows if r["verdict"] == "cannot-judge"))
        for r in held:
            say(f"held {r['word']}->{r['spell']}: {r['verdict']} intruder={r['intruder']} fidelity={r['fidelity']} "
                f"f_raw={_r(r['f_raw'])} f_cand={_r(r['f_cand'])} margin={_r(r.get('intruder_margin'))}")
    if not (a.calibrate or a.sanity or a.word):
        ap.print_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
