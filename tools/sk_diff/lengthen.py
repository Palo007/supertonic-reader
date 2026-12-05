"""Lever search for Slovak vowel length: does a respelling make the engine hold a long vowel longer?

    python -m tools.sk_diff.lengthen --plan                # validator check, counts (renders nothing)
    python -m tools.sk_diff.lengthen --dev                 # render + measure the 30 dev words, pick best lever per vowel
    python -m tools.sk_diff.lengthen --held                # score the 20 held-out words ONCE with those levers
    python -m tools.sk_diff.lengthen --report              # write docs/evidence/sk-diff-lengthen.json

Measurement (paired: same word, carrier, voice, take index; only the spelling of one vowel differs)
  alignment  The PHONE listener's CTC log-probs (tools/sk_diff/probe.py found it steadier than the letter
             recognizer).  The sentence is forced-aligned against the ORIGINAL word's phones, the target
             long vowel being ONE symbol (iː ...), whatever was spelled.  Vowel duration = its span
             (duration.spans_from_path: frames on the symbol + half of each adjacent blank run, which is
             the gap to the neighbouring consonants' spikes).  Normalised by the clip's tempo: median
             span of the lone short vowels of the carrier outside the target word.
  envelope   Independent second number: 10 ms RMS envelope of the 1.5 kHz low-passed audio (voicing, no
             fricative noise); inside the window between the centres of the two neighbouring phones, the
             contiguous run around the peak that stays within 10 dB of the peak (fixed a priori).
             Normalised by the same tempo.
Side effects per clip: guard (guard.check, from these clips), the letter recognizer's greedy transcript
of the target, a re-articulation dip (> 6 dB valley between two vowel-level parts) and the hard/soft call
of a d/t/n before the vowel (phone listener and acoustic probe, the same RealEar the tester uses).
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, duration as D, gold, hear, labels  # noqa: E402

ENGINE = "supertonic"
VOICES = ("F1", "M1")
TAKES = (0, 1)
SLOT = (0, 3, 4)
OUT = ROOT / "out" / "sk-diff" / "lengthen"
EVID = ROOT / ".kilo" / "evidence" / "task-lengthen-sk-patterns.txt"
RESULT = ROOT / "docs" / "evidence" / "sk-diff-lengthen.json"
LONG2SHORT = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ý": "y"}
VOWEL_LETTERS = set("aeiouyáäéíóôúý")
TARGET_LO, TARGET_HI, TARGET_MID = 1.6, 2.2, 1.9
ENV_DROP_DB = 10.0
ENV_LOWPASS_HZ = 1500.0
DIP_DB = 6.0
DIP_LEVEL_DB = 12.0       # both parts of a dip must be this close to the span maximum
GATE = {"ratio": 1.5, "gain": 0.25, "words": 0.80, "clean": 0.90, "dip": 0.10, "guard": 0.90}

# 30 dev words: the long vowel is the (only) accented long vowel of the word
DEV = ["pán", "tráva", "krásny", "páči", "dobrá", "zvláštne",
       "téma", "šéf", "dlhé", "nové",
       "víno", "čítam", "podíde", "robím", "hovorí", "nízky", "sníh",
       "dobrý", "býk", "výhoda", "dlhý", "mýliť",
       "múdry", "súd", "dúha", "mladú", "úsmev",
       "tón", "nóta", "ozón"]
HELD = ["máme", "láska", "zelená", "kráľ",
        "dobré", "sféra", "téza", "pekné",
        "líška", "vidím", "malí",
        "sýr", "pekný", "bývam", "zrýchli",
        "dúfam", "skúška", "múka",
        "sóda", "dóza"]


def log(*a) -> None:
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        EVID.parent.mkdir(parents=True, exist_ok=True)
        with open(EVID, "a", encoding="utf-8") as f:
            f.write(s + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- spellings
def long_pos(word: str) -> int:
    """Index of the (first) long vowel of `word`, -1 when there is none."""
    return next((i for i, c in enumerate(word) if c in LONG2SHORT), -1)


def lever_table(V: str) -> dict[str, str]:
    """label -> the string that replaces the long vowel V in the word (label 'plain' keeps V)."""
    v = LONG2SHORT[V]
    return {
        "plain": V, "short": v,
        "VV": V * 2, "VVV": V * 3, "VVVV": V * 4, "Vv": V + v, "vV": v + V,
        "vv": v * 2, "vvv": v * 3,
        "V:": V + ":", "Vː": V + "ː", "V-": V + "-", "V'": V + "'",
        "v:": v + ":", "vː": v + "ː", "v-macron": v + "̄",
    }


# Coordinator cut: letter-only spellings only (no hyphen/apostrophe/colon/length mark/combining mark); anything else
# splits the word for the app highlighter (app.py:1565-1572). No diacritic variant had pilot data, so none is kept.
LEVERS = ("VV", "VVV", "Vv", "vV")


def spell(word: str, label: str) -> str:
    p = long_pos(word)
    return word[:p] + lever_table(word[p])[label] + word[p + 1:]


def clip_text(sp: str, ci: int) -> str:
    """The RAW carrier sentence with the target token `sp` (no softening, no engine fixes)."""
    return gold.CARRIERS[ci].format(W=sp[:1].upper() + sp[1:], w=sp)


def sentence_of(word: str, ci: int) -> str:
    return gold.carrier_sentences(word)[ci]


def combos():
    return [(ci, v, t) for ci in range(3) for v in VOICES for t in TAKES]


# ---------------------------------------------------------------- pure measurement helpers
def lowpass(x: np.ndarray, sr: int, hz: float = ENV_LOWPASS_HZ) -> np.ndarray:
    """Brick-wall low-pass by FFT (no scipy in the venv)."""
    x = np.asarray(x, dtype=np.float64)
    f = np.fft.rfft(x)
    f[int(len(x) * hz / sr) + 1:] = 0.0
    return np.fft.irfft(f, n=len(x))


def voicing_env(wav16: np.ndarray, sr: int = D.RATE) -> np.ndarray:
    """10 ms-hop dB envelope of the low-passed signal."""
    return D.rms_env_db(lowpass(wav16, sr))


HOP_S = D.ENV_HOP / D.RATE


def env_vowel_span(env: np.ndarray, lo_s: float, hi_s: float, drop_db: float = ENV_DROP_DB):
    """(start_s, end_s) of the contiguous run around the envelope peak of [lo_s, hi_s] that stays within
    `drop_db` of the peak; None when the window is empty."""
    a, b = max(0, int(round(lo_s / HOP_S))), min(len(env), int(round(hi_s / HOP_S)) + 1)
    if b - a < 1:
        return None
    pk = a + int(np.argmax(env[a:b]))
    thr = env[pk] - drop_db
    i = pk
    while i - 1 >= a and env[i - 1] >= thr:
        i -= 1
    j = pk
    while j + 1 < b and env[j + 1] >= thr:
        j += 1
    return i * HOP_S, (j + 1) * HOP_S


def reartic_dip(env: np.ndarray, lo_s: float, hi_s: float, level_db: float = DIP_LEVEL_DB) -> float:
    """Deepest valley (dB) between two parts of env[lo_s:hi_s] that are BOTH within `level_db` of the span
    maximum (a re-articulated vowel); 0 for a single hump."""
    a, b = max(0, int(round(lo_s / HOP_S))), min(len(env), int(round(hi_s / HOP_S)) + 1)
    seg = env[a:b]
    if len(seg) < 3:
        return 0.0
    top = float(seg.max())
    lmax = np.maximum.accumulate(seg)
    rmax = np.maximum.accumulate(seg[::-1])[::-1]
    best = 0.0
    for s in range(1, len(seg) - 1):
        m = float(min(lmax[s - 1], rmax[s + 1]))
        if m >= top - level_db:
            best = max(best, m - float(seg[s]))
    return best


def short_tempo_s(flat: list[str], spans, spf: float, lo: int, hi: int) -> float | None:
    """Median span (s) of the lone short vowels of flat outside [lo, hi)."""
    short = {"a", "e", "i", "o", "u"}
    vow = short | {"aː", "eː", "iː", "oː", "uː", "au", "eʊ", "y", "ɨ"}
    ds = []
    for i, p in enumerate(flat):
        if lo <= i < hi or p not in short:
            continue
        if (i > 0 and flat[i - 1] in vow) or (i + 1 < len(flat) and flat[i + 1] in vow):
            continue
        ds.append((spans[i][1] - spans[i][0]) * spf)
    return float(np.median(ds)) if ds else None


def sign_test_p(pos: int, neg: int) -> float:
    """Two-sided exact binomial p of pos vs neg (ties dropped)."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def n_vowels(w: str) -> int:
    return sum(c in VOWEL_LETTERS for c in w)


def transcript_clean(transcript: str, sentence: str, token_index: int) -> bool:
    """True when the target token of `sentence` survives in the greedy transcript as ONE token with the same
    number of letters and of vowels (substitutions allowed; an inserted vowel / consonant / pause is not)."""
    from tools.sk_diff import letters as L
    o = L.normalize(sentence).split()
    t = transcript.split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, o, t, autojunk=False).get_opcodes():
        if i1 <= token_index < i2:
            if tag == "equal":
                return True
            if tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
                a, b = o[token_index], t[j1]
                return len(a) == len(b) and n_vowels(a) == n_vowels(b)
            return False
    return False


def median(xs):
    xs = [x for x in xs if x is not None and x == x]
    return float(statistics.median(xs)) if xs else None


def ratio(num: list, den: list):
    a, b = median(num), median(den)
    return None if a is None or b is None or b <= 0 else a / b


# ---------------------------------------------------------------- one clip
class Rig:
    """Everything that talks to models, built lazily."""

    def __init__(self):
        self._judge = self._lt = self._tr = self._vocab = self._ctx = None

    @property
    def judge(self):
        if self._judge is None:
            from tools.sk_diff.sweep import LazyJudge
            self._judge = LazyJudge()
        return self._judge

    @property
    def lt(self):
        if self._lt is None:
            from tools.sk_diff import letters as L
            self._lt = L.Letters()
        return self._lt

    @property
    def truth(self):
        if self._tr is None:
            self._tr = hear.default_truth()
        return self._tr

    @property
    def vocab(self):
        if self._vocab is None:
            self._vocab = labels.load_vocab()
        return self._vocab

    @property
    def ctx(self):
        if self._ctx is None:
            from tools.sk_diff import verdict as V
            self._ctx = V.Ctx().real()
        return self._ctx


def target_plan(rig: Rig, word: str, ci: int) -> dict | None:
    """flat phones of the ORIGINAL carrier, the flat index of the long vowel (forced to ONE long symbol)."""
    from tools.sk_diff import truth as T
    sentence = sentence_of(word, ci)
    idx = SLOT[ci]
    ws = hear.sentence_words(sentence)
    per = []
    for i, (w, before, after) in enumerate(ws):
        per.append(hear._expected(rig.truth, w, None if before else ws[i - 1][0], None if after else ws[i + 1][0]))
    flat = [p for r in per for p in r["phones"]]
    off = sum(len(r["phones"]) for r in per[:idx])
    ph = per[idx]["phones"]
    units = T.parse_units(word)
    al = T.align(units, ph) if units else None
    if not al:
        return None
    p = long_pos(word)
    k = next((k for k, u in enumerate(units) if u.start == p and u.end == p + 1), None)
    if k is None:
        return None
    j0, j1, _ = al[k]
    if j1 - j0 != 1:
        return None
    a = off + j0
    flat = list(flat)
    if not flat[a].endswith("ː"):
        flat[a] = flat[a] + "ː"
    try:
        labels.strict_ids(flat, rig.vocab)
    except labels.UnknownLabel:
        return None
    return {"flat": flat, "a": a, "off": off, "n": len(ph), "sentence": sentence, "index": idx,
            "prev_cons": (word[p - 1] if p > 0 else ""), "next": (word[p + 1] if p + 1 < len(word) else "")}


def measure_clip(rig: Rig, plan: dict, wav: np.ndarray, sr: int, logp: np.ndarray) -> dict | None:
    flat, a = plan["flat"], plan["a"]
    dur = len(wav) / sr
    ids = labels.strict_ids(flat, rig.vocab)
    try:
        path = D.viterbi_path(np.asarray(logp, dtype=np.float64), ids, rig.vocab.get("<pad>", 0))
        spans = D.spans_from_path(path, len(ids))
    except D.AlignError:
        return None
    spf = dur / len(logp)
    s, e = spans[a]
    v_s, v_e = s * spf, e * spf
    tempo = short_tempo_s(flat, spans, spf, plan["off"], plan["off"] + plan["n"])
    if not tempo:
        return None
    # window for the envelope: centres of the neighbouring phones
    lo = (spans[a - 1][0] + spans[a - 1][1]) / 2 * spf if a > 0 else v_s - 0.08
    hi = (spans[a + 1][0] + spans[a + 1][1]) / 2 * spf if a + 1 < len(flat) else v_e + 0.08
    lo, hi = min(lo, v_s), max(hi, v_e)
    from tools.sk_diff.probe import resample16
    env = voicing_env(resample16(wav, sr))
    es = env_vowel_span(env, lo, hi)
    out = {"dur": v_e - v_s, "tempo": tempo, "norm": (v_e - v_s) / tempo,
           "env_dur": None, "env_norm": None, "dip_db": reartic_dip(env, v_s, v_e)}
    if es:
        out["env_dur"] = es[1] - es[0]
        out["env_norm"] = (es[1] - es[0]) / tempo
    out["dip"] = out["dip_db"] > DIP_DB
    return out


def render_logp(rig: Rig, text: str, voice: str, take: int):
    """-> (wav, sr, logp, key, wav_path) or None."""
    r = cache.render(ENGINE, voice, "sk", text, take, None)
    if r is None:
        return None
    key = cache.key_of(ENGINE, voice, "sk", text, take, None)
    lp = cache.logits(rig.judge, key, r[0], r[1])
    return r[0], r[1], lp, key, cache.clip_path(key)


def measure_spelling(rig: Rig, word: str, label: str, plans: dict, valid) -> list[dict]:
    """12 clip records of one (word, lever)."""
    return measure_spelling_text(rig, spell(word, label), plans, valid)


def measure_spelling_text(rig: Rig, sp: str, plans: dict, valid) -> list[dict]:
    """12 clip records of the target token spelled `sp` (plans: carrier index -> target_plan)."""
    recs = []
    for ci, v, t in combos():
        text = clip_text(sp, ci)
        if not valid(text):
            continue
        got = render_logp(rig, text, v, t)
        if got is None:
            continue
        wav, sr, lp, key, wp = got
        pl = plans[ci]
        m = measure_clip(rig, pl, wav, sr, lp)
        if m is None:
            continue
        tr = rig.lt.greedy(wp)
        m.update({"ci": ci, "voice": v, "take": t, "key": key, "text": text, "transcript": tr,
                  "clean": transcript_clean(tr, pl["sentence"], pl["index"])})
        recs.append(m)
    return recs


# ---------------------------------------------------------------- guard + flip from the same clips
class RawRenders:
    """guard.check's `renders` over the RAW-text clips of this module (not the pipeline text)."""

    def __init__(self, rig: Rig, valid):
        self.rig, self.valid = rig, valid

    def get(self, word, spell_, combos_=None):
        out = []
        for ci, v, t in (combos_ or combos()):
            got = render_logp(self.rig, clip_text(spell_, ci), v, t)
            if got is not None:
                out.append({"ci": ci, "voice": v, "take": t, "logp": got[2]})
        return out


def guard_of(rig: Rig, word: str, sp: str, renders) -> dict:
    from tools.sk_diff import guard as G
    try:
        r = G.check(word, sp, renders=renders, truth=rig.truth, vocab=rig.vocab)
    except Exception as e:  # pragma: no cover
        return {"verdict": f"error:{type(e).__name__}"}
    return {k: r.get(k) for k in ("verdict", "intruder", "fidelity", "f_cand", "f_raw", "d", "reasons")}


def soft_site_heard(rig: Rig, word: str, label: str) -> dict | None:
    """Hard/soft calls of the d/t/n directly before the long vowel, over the 12 clips: {listener: [heard...]}."""
    from tools.sk_diff.verdict import Clip
    p = long_pos(word)
    if p == 0 or word[p - 1] not in "dtn" or word[p] not in "íéý":
        return None
    sp = spell(word, label)
    heard: dict = {"phones": [], "probe": [], "expected": None}
    for ci, v, t in combos():
        text = clip_text(sp, ci)
        sentence = sentence_of(word, ci)
        clip = Clip(sentence, SLOT[ci], v, t, text, cache.key_of(ENGINE, v, "sk", text, t, None))
        res = rig.ctx.ear.hear(clip)
        if not res:
            continue
        # the SOFT site whose letters are the consonant before the vowel: the last d/t/n-site before it
        for (cls, letters, occ), r in res.items():
            if cls == "SOFT" and r.get("start") == p - 1:
                heard["expected"] = r.get("expected")
                heard["phones"].append(r["heard"].get("phones"))
                heard["probe"].append(r["heard"].get("probe"))
    return heard if heard["phones"] else None


def share(xs, val) -> float | None:
    xs = [x for x in xs if x is not None]
    return None if not xs else sum(x == val for x in xs) / len(xs)


# ---------------------------------------------------------------- the experiment
def valid_factory():
    eng = cache._default_engine()
    memo = {}

    def valid(text):
        if text not in memo:
            memo[text] = bool(eng.validate_text(text)[0])
        return memo[text]
    return valid


def run_words(rig: Rig, words: list[str], labels_for, valid, tag: str, with_flip: bool = True) -> dict:
    """{word: {label: {"clips": [...], "guard": {...}, "flip": {...}|None}}} for labels_for(word) (+ plain, short)."""
    res: dict = {}
    renders = RawRenders(rig, valid)
    t0 = time.time()
    for n, w in enumerate(words, 1):
        plans = {ci: target_plan(rig, w, ci) for ci in range(3)}
        if any(p is None for p in plans.values()):
            log(f"[{tag}] {w}: no usable phone plan, skipped")
            continue
        res[w] = {}
        for label in dict.fromkeys(["short", "plain", *labels_for(w)]):
            sp = spell(w, label)
            if not all(valid(clip_text(sp, ci)) for ci in range(3)):
                res[w][label] = {"rejected": True, "spelling": sp}
                log(f"[{tag}] {w} {label} {sp!r}: validate_text refused")
                continue
            clips = measure_spelling(rig, w, label, plans, valid)
            ent = {"spelling": sp, "clips": clips}
            if label not in ("short",):
                ent["guard"] = guard_of(rig, w, sp, renders) if label != "plain" else None
                if with_flip:
                    ent["soft"] = soft_site_heard(rig, w, label)
            res[w][label] = ent
        log(f"[{tag}] {n}/{len(words)} {w} done  {time.time() - t0:.0f}s")
    return res


# ---------------------------------------------------------------- statistics
def word_ratio(res, w, label, key="norm"):
    ent = res.get(w, {}).get(label)
    sh = res.get(w, {}).get("short")
    if not ent or not sh or ent.get("rejected") or sh.get("rejected"):
        return None
    return ratio([c[key] for c in ent["clips"]], [c[key] for c in sh["clips"]])


def lever_stats(res: dict, label: str, words=None, plain_label="plain") -> dict:
    words = [w for w in (words or res) if w in res]
    out = {"label": label, "n_words": 0}
    for key, tag in (("norm", "align"), ("env_norm", "env")):
        rl = {w: word_ratio(res, w, label, key) for w in words}
        rp = {w: word_ratio(res, w, plain_label, key) for w in words}
        ws = [w for w in words if rl[w] is not None and rp[w] is not None]
        delta = [rl[w] - rp[w] for w in ws]
        pos, neg = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
        out[tag] = {"ratio_lever": median([rl[w] for w in ws]), "ratio_plain": median([rp[w] for w in ws]),
                    "share_up": (pos / len(ws)) if ws else None, "median_shift": median(delta),
                    "sign_p": sign_test_p(pos, neg), "pos": pos, "neg": neg,
                    "share_words_ok": (sum(rl[w] >= GATE["ratio"] and rl[w] - rp[w] >= GATE["gain"] for w in ws) / len(ws))
                    if ws else None, "n_words": len(ws)}
    clips = [c for w in words for c in res[w].get(label, {}).get("clips", [])]
    out["n_words"] = out["align"]["n_words"]
    out["n_clips"] = len(clips)
    out["clean"] = (sum(c["clean"] for c in clips) / len(clips)) if clips else None
    out["dip"] = (sum(c["dip"] for c in clips) / len(clips)) if clips else None
    gs = [res[w][label].get("guard") for w in words if res[w].get(label, {}).get("guard")]
    out["guard_pass"] = (sum(g["verdict"] == "pass" for g in gs) / len(gs)) if gs else None
    out["guard_fidelity_ok"] = (sum(g.get("fidelity") == "ok" for g in gs) / len(gs)) if gs else None
    out["guard_intruder_cannot_judge"] = (sum(g.get("intruder") == "cannot-judge" for g in gs) / len(gs)) if gs else None
    out["flip"] = flips(res, label, words)
    return out


def flips(res: dict, label: str, words) -> dict:
    """Words whose d/t/n before the vowel changes pole (majority) vs plain, per listener."""
    out = {"checked": 0, "flipped": [], "detail": {}}
    for w in words:
        a, b = res[w].get("plain", {}).get("soft"), res[w].get(label, {}).get("soft")
        if not a or not b:
            continue
        out["checked"] += 1
        det = {}
        flip = False
        for ln in ("phones", "probe"):
            fa, fb = share(a[ln], "soft"), share(b[ln], "soft")
            det[ln] = [fa, fb]
            if fa is not None and fb is not None and (fa >= 0.5) != (fb >= 0.5) and abs(fa - fb) >= 0.25:
                flip = True
        out["detail"][w] = det
        if flip:
            out["flipped"].append(w)
    return out


def criteria(st: dict) -> dict:
    a = st["align"]
    return {"ratio>=1.5": (a["ratio_lever"] or 0) >= GATE["ratio"],
            "gain>=0.25": (a["ratio_lever"] or 0) - (a["ratio_plain"] or 0) >= GATE["gain"],
            "words>=80%": (a["share_words_ok"] or 0) >= GATE["words"],
            "clean>=90%": (st["clean"] or 0) >= GATE["clean"],
            "dip<=10%": (st["dip"] if st["dip"] is not None else 1) <= GATE["dip"],
            "guard>=90%": (st["guard_pass"] or 0) >= GATE["guard"],
            "no_flip": not st["flip"]["flipped"]}


def pick_best(res: dict, vowel_words: dict[str, list[str]]) -> dict[str, dict]:
    """Per long vowel: the lever with most gate criteria met on the DEV words, then closest to ratio 1.9."""
    best = {}
    for V, ws in vowel_words.items():
        rows = []
        for lv in LEVERS:
            if not all(res[w].get(lv) and not res[w][lv].get("rejected") for w in ws if w in res):
                continue
            st = lever_stats(res, lv, ws)
            if st["align"]["ratio_lever"] is None:
                continue
            cr = criteria(st)
            rows.append((-sum(cr.values()), abs(st["align"]["ratio_lever"] - TARGET_MID), lv, st, cr))
        rows.sort(key=lambda r: (r[0], r[1]))
        if rows:
            best[V] = {"lever": rows[0][2], "criteria": rows[0][4], "stats": rows[0][3],
                       "ranking": [(r[2], -r[0], round(r[1], 3)) for r in rows[:5]]}
    return best


def by_vowel(words: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for w in words:
        out.setdefault(w[long_pos(w)], []).append(w)
    return out


# ---------------------------------------------------------------- CLI
def _save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def cmd_plan() -> None:
    valid = valid_factory()
    for w in DEV[:1] + HELD[:1]:
        for lab in lever_table(w[long_pos(w)]):
            sp = spell(w, lab)
            log(f"plan {w:10s} {lab:9s} {sp!r:14} valid={all(valid(clip_text(sp, c)) for c in range(3))}")
    rig = Rig()
    bad = []
    for w in DEV + HELD:
        for ci in range(3):
            if target_plan(rig, w, ci) is None:
                bad.append((w, ci))
    log("words without usable plan:", bad)
    log(f"clips: dev {len(DEV)} words x {len(lever_table('í'))} spellings x 12 = {len(DEV) * len(lever_table('í')) * 12}")


def cmd_dev() -> None:
    rig, valid = Rig(), valid_factory()
    res = run_words(rig, DEV, lambda w: LEVERS, valid, "dev")
    _save("dev.json", res)
    best = pick_best(res, by_vowel([w for w in DEV if w in res]))
    _save("best.json", {V: {"lever": b["lever"], "ranking": b["ranking"], "criteria": b["criteria"]} for V, b in best.items()})
    for V, b in best.items():
        log(f"best[{V}] = {b['lever']}  ranking {b['ranking']}")


def cmd_held() -> None:
    rig, valid = Rig(), valid_factory()
    best = _load("best.json")
    if (OUT / "held.json").exists():
        raise SystemExit("held-out set already scored once; delete out/sk-diff/lengthen/held.json to repeat deliberately")
    res = run_words(rig, HELD, lambda w: [best[w[long_pos(w)]]["lever"]], valid, "held")
    _save("held.json", res)


def table_rows(res, words):
    return {lv: lever_stats(res, lv, words) for lv in LEVERS if any(res[w].get(lv) and not res[w][lv].get("rejected") for w in words if w in res)}


def cmd_report() -> None:
    dev = _load("dev.json")
    best = _load("best.json")
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "aligner": "phone listener CTC log-probs (probe.py), target = one long symbol",
           "gate": GATE, "dev_words": list(dev), "held_words": HELD,
           "dev_levers": {lv: st for lv, st in table_rows(dev, list(dev)).items()},
           "dev_plain_vs_short": {"align": median([word_ratio(dev, w, "plain") for w in dev]),
                                  "env": median([word_ratio(dev, w, "plain", "env_norm") for w in dev])},
           "dev_by_vowel": {V: {lv: lever_stats(dev, lv, ws)["align"] for lv in LEVERS} for V, ws in by_vowel(list(dev)).items()},
           "best_per_vowel": best}
    if (OUT / "held.json").exists():
        held = _load("held.json")
        hv = {}
        for V, ws in by_vowel(list(held)).items():
            lv = best[V]["lever"]
            hv[V] = lever_stats(held, lv, ws)
        allw = list(held)
        # pooled: each word scored with ITS vowel's lever
        pooled = {"words": len(allw)}
        r_l = [ratio([c["norm"] for c in held[w][best[w[long_pos(w)]]["lever"]]["clips"]], [c["norm"] for c in held[w]["short"]["clips"]])
               for w in allw if held[w].get(best[w[long_pos(w)]]["lever"]) and not held[w][best[w[long_pos(w)]]["lever"]].get("rejected")]
        r_p = [word_ratio(held, w, "plain") for w in allw]
        okw = 0
        clean = dipn = n = 0
        gp = gf = ng = 0
        flip_n, flip_bad = 0, []
        for w in allw:
            V = w[long_pos(w)]
            lv = best[V]["lever"]
            ent = held[w].get(lv)
            if not ent or ent.get("rejected"):
                continue
            rl, rp = word_ratio(held, w, lv), word_ratio(held, w, "plain")
            if rl is not None and rp is not None and rl >= GATE["ratio"] and rl - rp >= GATE["gain"]:
                okw += 1
            for c in ent["clips"]:
                n += 1
                clean += c["clean"]
                dipn += c["dip"]
            g = ent.get("guard")
            if g:
                ng += 1
                gp += g["verdict"] == "pass"
                gf += g.get("fidelity") == "ok"
            if ent.get("soft") and held[w]["plain"].get("soft"):
                fl = flips(held, lv, [w])
                flip_n += fl["checked"]
                flip_bad += fl["flipped"]
        pooled.update({"median_ratio_lever": median(r_l), "median_ratio_plain": median(r_p),
                       "share_words_ok": okw / len(allw), "clean": clean / n if n else None,
                       "dip": dipn / n if n else None, "guard_pass": gp / ng if ng else None,
                       "guard_fidelity_ok": gf / ng if ng else None, "flip_checked": flip_n, "flipped": flip_bad})
        pooled["WORKING"] = bool(pooled["median_ratio_lever"] and pooled["median_ratio_lever"] >= GATE["ratio"]
                                 and pooled["median_ratio_lever"] - (pooled["median_ratio_plain"] or 0) >= GATE["gain"]
                                 and pooled["share_words_ok"] >= GATE["words"] and (pooled["clean"] or 0) >= GATE["clean"]
                                 and (pooled["dip"] if pooled["dip"] is not None else 1) <= GATE["dip"]
                                 and (pooled["guard_pass"] or 0) >= GATE["guard"] and not flip_bad)
        pooled["WORKING_if_guard_is_fidelity_only"] = bool(
            pooled["median_ratio_lever"] and pooled["median_ratio_lever"] >= GATE["ratio"]
            and pooled["median_ratio_lever"] - (pooled["median_ratio_plain"] or 0) >= GATE["gain"]
            and pooled["share_words_ok"] >= GATE["words"] and (pooled["clean"] or 0) >= GATE["clean"]
            and (pooled["dip"] if pooled["dip"] is not None else 1) <= GATE["dip"]
            and (pooled["guard_fidelity_ok"] or 0) >= GATE["guard"] and not flip_bad)
        out["held_pooled"] = pooled
        out["held_by_vowel"] = {V: {"lever": best[V]["lever"], **st} for V, st in hv.items()}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log("wrote", RESULT)
    log("dev levers (align median ratio / plain | env | share_up | sign p | clean | dip | guard pass | fid ok | flips):")
    for lv, st in out["dev_levers"].items():
        a, e = st["align"], st["env"]
        f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
        log(f"  {lv:9s} align {f(a['ratio_lever'])}/{f(a['ratio_plain'])} env {f(e['ratio_lever'])}/{f(e['ratio_plain'])} "
            f"up {f(a['share_up'])} p {a['sign_p']:.3f} clean {f(st['clean'])} dip {f(st['dip'])} "
            f"guard {f(st['guard_pass'])} fid {f(st['guard_fidelity_ok'])} flips {len(st['flip']['flipped'])}/{st['flip']['checked']}")
    if "held_pooled" in out:
        log("held pooled:", json.dumps(out["held_pooled"], ensure_ascii=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--held", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if a.plan:
        cmd_plan()
    if a.dev:
        cmd_dev()
    if a.held:
        cmd_held()
    if a.report:
        cmd_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
