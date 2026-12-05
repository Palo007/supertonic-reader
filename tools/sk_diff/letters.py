"""Second, independent listener: a Slovak letter recognizer (CTC, no language model).

    python -m tools.sk_diff.letters --calibrate     # per-class calibration + agreement with the phone listener
    python -m tools.sk_diff.letters --gold          # greedy transcripts of the 16 gold words (evidence only)

Method (same as the phone listener): forced choice.  The CTC score of the whole carrier sentence is
computed twice, with only the target word's SPELLING varied; margin = score(pole) - score(other pole);
a threshold is fitted on the fit voices and scored once on the held-out voices.  Slovak spelling hides
softness before i/e, so the contrast is defined in letters (see the *_pair builders).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODEL_DIR = ROOT / "out" / "models" / "sk-letters"
CACHE_DIR = ROOT / "out" / "sk-diff"
THRESH_FILE = ROOT / "data" / "sk_diff_thresholds.letters.json"
CAL_FILE = ROOT / "docs" / "evidence" / "sk-diff-letters-calibration.json"
RATE = 16000
SEP = "▁"
LSOFT_PER_POLE = 40
CLASSES = ("HIATUS", "LENGTH", "VOICE", "SOFT", "LSOFT")
LOCKED = {"LSOFT"}          # measure only: locked decision, never act on l/ľ unless a judge proves it

SOFT_LETTER = {"d": "ď", "t": "ť", "n": "ň"}
LONG_OF = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú", "y": "ý"}
SHORT_OF = {v: k for k, v in LONG_OF.items()}
VOICED_TO_LESS = {"b": "p", "d": "t", "ď": "ť", "g": "k", "z": "s", "ž": "š", "h": "ch", "v": "f",
                  "dz": "c", "dž": "č"}
LESS_TO_VOICED = {v: k for k, v in VOICED_TO_LESS.items()}


class LetterError(ValueError):
    """A character the recognizer has no token for."""


# ---------------------------------------------------------------- text -> ids
def normalize(text: str) -> str:
    """Lowercase, punctuation stripped (hyphen = space), whitespace collapsed."""
    out = []
    for ch in unicodedata.normalize("NFC", text).lower():
        if ch.isspace() or ch == "-":
            out.append(" ")
        elif unicodedata.category(ch)[0] in "PS":
            continue
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def load_vocab(path: Path | None = None) -> dict[str, int]:
    vocab = {}
    for line in Path(path or MODEL_DIR / "vocab.txt").read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split(" ")
        if len(parts) == 2 and parts[1].isdigit():
            vocab[parts[0]] = int(parts[1])
    return vocab


def text_ids(text: str, vocab: dict[str, int]) -> list[int]:
    """Strict: a character without a token raises LetterError."""
    ids = []
    for ch in normalize(text):
        tok = SEP if ch == " " else ch
        if len(tok) != 1 or tok not in vocab:
            raise LetterError(f"no token for {ch!r}")
        ids.append(vocab[tok])
    return ids


# ---------------------------------------------------------------- spelling variants
def _join(units: list[str], repl: dict[int, str]) -> str:
    return "".join(repl.get(i, u) for i, u in enumerate(units))


def soft_pair(units: list[str], k: int, contrast: str = "A"):
    """(soft_word, hard_word, sub) for a t/d/n unit followed by a vowel unit, else None.

    sub = 'i' (ti/ty), 'e' (te: contrast A  soft 'ťe' vs hard 'te'; contrast B  soft 'te' vs hard 'tye'),
    'y' (ty -> ti), 'a' (ta -> ťa).  The original spelling is the soft one before i/e, the hard one otherwise."""
    if units[k] not in SOFT_LETTER or k + 1 >= len(units):
        return None
    nxt = units[k + 1]
    c = nxt[0]
    orig = "".join(units)
    if c in "ií":
        return orig, _join(units, {k + 1: ("y" if c == "i" else "ý") + nxt[1:]}), "i"
    if c in "eé":
        if contrast == "A":
            return _join(units, {k: SOFT_LETTER[units[k]]}), orig, "e"
        return orig, _join(units, {k: units[k] + "y"}), "e"
    if c in "yý":
        return _join(units, {k + 1: ("i" if c == "y" else "í") + nxt[1:]}), orig, "y"
    if c in "aáoóuúä":
        return _join(units, {k: SOFT_LETTER[units[k]]}), orig, "a"
    return None


def length_pair(units: list[str], k: int):
    """(long_word, short_word) for a single vowel letter, else None."""
    u = units[k]
    if u in LONG_OF:
        return _join(units, {k: LONG_OF[u]}), "".join(units)
    if u in SHORT_OF:
        return "".join(units), _join(units, {k: SHORT_OF[u]})
    return None


def hiatus_pair(units: list[str], k: int):
    """(hiatus_word, diphthong_word): 'ia' (diphthong spelling) vs 'ija' (i + glide + vowel)."""
    u = units[k]
    if len(u) == 2 and u[0] == "i" and u[1] in "aeuoáéú":
        return _join(units, {k: "ij" + u[1]}), "".join(units)
    return None


def voice_pair(units: list[str], k: int):
    """(voiced_word, voiceless_word) for a consonant letter with a partner, else None."""
    u = units[k]
    if u in VOICED_TO_LESS:
        return "".join(units), _join(units, {k: VOICED_TO_LESS[u]})
    if u in LESS_TO_VOICED:
        return _join(units, {k: LESS_TO_VOICED[u]}), "".join(units)
    return None


def lsoft_pair(word: str, i: int):
    """(ľ-word, l-word) for the character at index i, else None."""
    ch = word[i]
    if ch == "ľ":
        return word, word[:i] + "l" + word[i + 1:]
    if ch == "l":
        return word[:i] + "ľ" + word[i + 1:], word
    return None


def pair_for(cls: str, units: list[str], k: int, contrast: str = "A"):
    """-> (pos_word, neg_word, sub) in the class's POS/NEG orientation, or None."""
    if cls == "SOFT":
        return soft_pair(units, k, contrast)
    fn = {"LENGTH": length_pair, "HIATUS": hiatus_pair, "VOICE": voice_pair}.get(cls)
    if fn:
        r = fn(units, k)
        return (r[0], r[1], "") if r else None
    if cls == "LSOFT":
        r = lsoft_pair("".join(units), sum(len(u) for u in units[:k]))
        return (r[0], r[1], "") if r else None
    return None


def replace_slot(sentence: str, token_index: int, new_word: str) -> str:
    """The sentence with its token_index-th word token replaced."""
    ms = list(re.finditer(r"[^\W\d_]+", sentence))
    m = ms[token_index]
    return sentence[:m.start()] + new_word + sentence[m.end():]


# ---------------------------------------------------------------- status rule
def status_rule(overall, ci_low) -> str:
    """Identical to calibrate.py: held-out overall >= 0.90 and Wilson lower bound >= 0.80."""
    if overall is None or ci_low is None:
        return "cannot-hear"
    return "trusted" if overall >= 0.90 and ci_low >= 0.80 else "cannot-hear"


# ---------------------------------------------------------------- the model
def model_tag(model_dir: Path = MODEL_DIR) -> str:
    h = hashlib.sha1()
    for n in ("model.onnx", "model.onnx.data"):
        p = Path(model_dir) / n
        if p.exists():
            st = p.stat()
            h.update(f"{n}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()[:10]


def model_sha256_prefix(model_dir: Path = MODEL_DIR, n: int = 12) -> str:
    h = hashlib.sha256()
    for name in ("model.onnx", "model.onnx.data"):
        p = Path(model_dir) / name
        if p.exists():
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
    return h.hexdigest()[:n]


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == RATE:
        return x.astype(np.float32)
    try:
        from aligner import _resample_mono
        return np.asarray(_resample_mono(x.astype(np.float32), sr, RATE), dtype=np.float32)
    except Exception:
        n = int(round(len(x) * RATE / sr))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


class Letters:
    def __init__(self, model_dir: Path = MODEL_DIR, cache_dir: Path | None = None, threads: int | None = None):
        self.model_dir = Path(model_dir)
        self.cache_dir = Path(cache_dir or CACHE_DIR) / "logp_letters"
        self.threads = threads
        self.vocab = load_vocab(self.model_dir / "vocab.txt")
        self.inv = {i: t for t, i in self.vocab.items()}
        self.blank = self.vocab.get("<blk>", 0)
        self._sess = None
        self._tag = None

    @property
    def tag(self) -> str:
        if self._tag is None:
            self._tag = model_tag(self.model_dir)
        return self._tag

    @property
    def sess(self):
        if self._sess is None:
            import os
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads or max(1, (os.cpu_count() or 4) // 2)
            self._sess = ort.InferenceSession(str(self.model_dir / "model.onnx"), so,
                                              providers=["CPUExecutionProvider"])
        return self._sess

    def _cache_path(self, wav_path: Path) -> Path:
        p = Path(wav_path)
        stem = p.stem if p.parent.name == "wav" else hashlib.sha1(str(p.resolve()).encode()).hexdigest()
        return self.cache_dir / f"{stem}.{self.tag}.npz"

    def logprobs_array(self, wav: np.ndarray, sr: int) -> np.ndarray:
        x = _resample(np.asarray(wav, dtype=np.float32), sr)
        x = (x - x.mean()) / (x.std() + 1e-7)
        out = self.sess.run(None, {"input_values": x[None, :].astype(np.float32),
                                   "input_lengths": np.array([len(x)], dtype=np.int64)})[0][0]
        m = out.max(axis=-1, keepdims=True)
        return out - m - np.log(np.exp(out - m).sum(axis=-1, keepdims=True))

    def logprobs(self, wav_path) -> np.ndarray:
        cp = self._cache_path(wav_path)
        if cp.exists():
            with np.load(cp) as z:
                return z["logp"].astype(np.float32)
        import soundfile as sf
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        lp = self.logprobs_array(wav, int(sr)).astype(np.float16)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, logp=lp)
        return lp.astype(np.float32)

    def ids(self, text: str) -> list[int]:
        return text_ids(text, self.vocab)

    def ctc(self, logp: np.ndarray, ids: list[int]) -> float:
        from tools.sk_diff.hear import ctc
        return ctc(logp, ids, self.blank)

    def margin(self, wav, sentence_right: str, sentence_wrong: str) -> float:
        """score(right) - score(wrong); `wav` is a path or precomputed log-probs."""
        lp = wav if isinstance(wav, np.ndarray) else self.logprobs(wav)
        return self.ctc(lp, self.ids(sentence_right)) - self.ctc(lp, self.ids(sentence_wrong))

    def greedy_tokens(self, lp: np.ndarray) -> str:
        out, last = [], None
        for i in np.asarray(lp).argmax(axis=-1).tolist():
            if i != last and i != self.blank:
                t = self.inv.get(i, "?")
                out.append(" " if t == SEP else t)
            last = i
        return " ".join("".join(out).split())

    def greedy(self, wav) -> str:
        return self.greedy_tokens(wav if isinstance(wav, np.ndarray) else self.logprobs(wav))


# ================================================================ calibration
def _wav_path(key: str) -> Path:
    from tools.sk_diff import cache as _cache
    return _cache.clip_path(key, CACHE_DIR)


def lsoft_controls(freq, gold_words, loan_mod, vocab, rank_max, per_pole=LSOFT_PER_POLE):
    """{word: {'pole','kind','units'}}: native words with exactly one l-type letter, before a/o/u."""
    from tools.sk_diff import truth as T
    out, got = {}, Counter()
    for w in freq[:rank_max]:
        if got["soft"] >= per_pole and got["hard"] >= per_pole:
            break
        if not (4 <= len(w) <= 10) or not w.isalpha() or w in gold_words:
            continue
        if any(ch not in vocab for ch in w) or loan_mod.loan_score(w) >= loan_mod.THRESHOLD:
            continue
        if sum(w.count(ch) for ch in "lľĺ") != 1:
            continue
        m = re.search(r"([lľ])([aou])", w)
        if not m:
            continue
        pole = "soft" if m.group(1) == "ľ" else "hard"
        if got[pole] >= per_pole:
            continue
        units = T.parse_units(w)
        texts = [u.text for u in units] if units else []
        if "".join(texts) != w or ("ľ" if pole == "soft" else "l") not in texts:
            continue
        got[pole] += 1
        out[w] = {"pole": pole, "kind": m.group(2), "units": texts}
    return out


def build_items(ctrl, lsoft, jobs, keys, lt: Letters, contrasts=("A", "B")):
    """One observation per (word, class site, voice, take, frame) with letter margins; shape as calibrate.score_controls."""
    from tools.sk_diff import calibrate as C
    obs, skipped = [], Counter()
    unit_cache: dict = {}

    def units_of(w, ph):
        if w not in unit_cache:
            from tools.sk_diff import truth as T
            us = T.parse_units(w)
            al = T.align(us, ph) if us else None
            unit_cache[w] = ([u.text for u in us], al) if us and al else (None, None)
        return unit_cache[w]

    for s, v, t, final in jobs:
        key = keys.get((s["sentence"], v, t))
        if key is None or not _wav_path(key).exists():
            skipped["no-clip"] += 1
            continue
        lp = lt.logprobs(_wav_path(key))
        toks = [m.group().lower() for m in re.finditer(r"[^\W\d_]+", s["sentence"])]
        slots = C.SLOTS[s["frame"]]
        for si, w in enumerate(s["words"]):
            ti = slots[si]
            if toks[ti] != w:
                skipped["slot-mismatch"] += 1
                continue
            sites = []
            if w in ctrl["words"]:
                ph = ctrl["words"][w]["phones"]
                texts, al = units_of(w, ph)
                if texts is None:
                    skipped["no-units"] += 1
                    continue
                for st in ctrl["words"][w]["sites"]:
                    k = next((i for i, (a, b, _) in enumerate(al) if a == st["start"] and b == st["end"]
                              and texts[i] == st["letters"]), None)
                    if k is None:
                        skipped["no-unit-for-site"] += 1
                        continue
                    sites.append((st["cls"], st["kind"], st["pole"], st["truth"], texts, k))
            if w in lsoft:
                ls = lsoft[w]
                k = next(i for i, u in enumerate(ls["units"]) if u in ("l", "ľ"))
                sites.append(("LSOFT", ls["kind"], ls["pole"], ls["pole"], ls["units"], k))
            for cls, kind, group, truth, texts, k in sites:
                margins, sub = {}, ""
                try:
                    for c in (contrasts if cls == "SOFT" else ("A",)):
                        pr = pair_for(cls, texts, k, c)
                        if pr is None:
                            raise LetterError("no pair")
                        pos_w, neg_w, sub = pr
                        sp = replace_slot(s["sentence"], ti, pos_w)
                        sn = replace_slot(s["sentence"], ti, neg_w)
                        m = lt.ctc(lp, lt.ids(sp)) - lt.ctc(lp, lt.ids(sn))
                        margins["m_" + c if cls == "SOFT" else "m"] = float(m)
                except LetterError as e:
                    skipped[f"{cls}:{e}"] += 1
                    continue
                if cls == "SOFT" and sub != "e":
                    margins["m"] = margins["m_A"]
                if cls == "HIATUS":
                    margins["syl"] = margins["glide"] = margins["m"]
                obs.append(dict(word=w, cls=cls, kind=kind, group=group, truth=truth, voice=v, take=t,
                                frame=s["frame"], slot=si, sub=sub, margins=margins))
    return obs, dict(skipped)


def with_contrast(obs, c):
    out = []
    for o in obs:
        if o["cls"] == "SOFT":
            mg = dict(o["margins"])
            if o["sub"] == "e":
                mg["m"] = mg["m_" + c]
            o = dict(o, margins=mg)
        out.append(o)
    return out


def word_verdicts(obs, cls, fitted, voices):
    """{word: {'verdict': pole|None, 'truth', 'right': bool, 'sub', 'group'}}: majority of the word's renders."""
    from tools.sk_diff import calibrate as C
    per, meta = defaultdict(list), {}
    for o in obs:
        if o["cls"] != cls or o["voice"] not in voices:
            continue
        ent = fitted["kinds"].get(o["kind"]) or fitted.get("line")
        if not ent:
            continue
        p = C._pred(ent, o["margins"], cls)
        if p is None:
            continue
        per[o["word"]].append(p)
        meta[o["word"]] = (o["truth"], o.get("sub", ""), o["group"])
    out = {}
    for w, ps in per.items():
        pos = C.POS[cls]
        frac = sum(1 for p in ps if p == pos) / len(ps)
        verdict = pos if frac > 0.5 else (C.NEG[cls] if frac < 0.5 else None)
        truth, sub, group = meta[w]
        out[w] = dict(verdict=verdict, truth=truth, right=verdict == truth, sub=sub, group=group)
    return out


def by_sub(verd):
    d = defaultdict(lambda: [0, 0])
    for r in verd.values():
        d[r["sub"] or "-"][1] += 1
        d[r["sub"] or "-"][0] += r["right"]
    return {k: {"right": v[0], "n": v[1]} for k, v in sorted(d.items())}


def agreement(pv, lv):
    """2x2 of phone vs letters verdict vs label, plus the 'answer only when both agree' rule."""
    from tools.sk_diff import calibrate as C
    words = sorted(set(pv) & set(lv))
    n = len(words)
    both = sum(pv[w]["right"] and lv[w]["right"] for w in words)
    only_p = sum(pv[w]["right"] and not lv[w]["right"] for w in words)
    only_l = sum(lv[w]["right"] and not pv[w]["right"] for w in words)
    neither = n - both - only_p - only_l
    ans = [w for w in words if pv[w]["verdict"] is not None and pv[w]["verdict"] == lv[w]["verdict"]]
    k = sum(pv[w]["right"] for w in ans)
    lo, hi = C.wilson(k, len(ans))
    return {"n": n, "both_right": both, "only_phones_right": only_p, "only_letters_right": only_l,
            "both_wrong": neither,
            "phones_acc": round(sum(pv[w]["right"] for w in words) / n, 3) if n else None,
            "letters_acc": round(sum(lv[w]["right"] for w in words) / n, 3) if n else None,
            "agree_rule": {"answered": len(ans), "coverage": round(len(ans) / n, 3) if n else None,
                           "accuracy": round(k / len(ans), 3) if ans else None,
                           "ci95": [round(lo, 3), round(hi, 3)]}}


def calibrate_run(lt: Letters | None = None, render=True) -> list[str]:
    from tools.sk_diff import calibrate as C, cache, gold, labels, loan, truth as T
    C.POS.setdefault("LSOFT", "soft")
    C.NEG.setdefault("LSOFT", "hard")
    lt = lt or Letters()
    vocab = labels.load_vocab()
    wp = T.load_wikipron(T.SRC / "slk_latn_broad.tsv")
    freq = C.load_freq()
    ctrl = C.select_controls(wp, freq, set(gold.GOLD), vocab)
    lsoft = lsoft_controls(freq, set(gold.GOLD), loan, lt.vocab, C.RANK_MAX)
    # existing controls: the very same sentences/clips as calibrate.py
    jobs = C.render_plan(C.triples(sorted(ctrl["words"])), C.FIT_VOICES + C.HELD_VOICES)
    keys = {(s["sentence"], v, t): cache.key_of(C.ENGINE, v, "sk", final, t, None) for s, v, t, final in jobs}
    missing = sum(not _wav_path(k).exists() for k in keys.values())
    ljobs = C.render_plan(C.triples(sorted(lsoft)), C.FIT_VOICES + C.HELD_VOICES)
    lkeys = {(s["sentence"], v, t): cache.key_of(C.ENGINE, v, "sk", final, t, None) for s, v, t, final in ljobs}
    lmissing = sum(not _wav_path(k).exists() for k in lkeys.values())
    print(f"controls: words={len(ctrl['words'])} clips={len(jobs)} missing={missing}; "
          f"LSOFT words={len(lsoft)} clips={len(ljobs)} missing={lmissing}", flush=True)
    if lmissing and render:
        import time
        t0 = time.time()
        for n, (s, v, t, final) in enumerate(ljobs, 1):
            cache.render(C.ENGINE, v, "sk", final, t, None)
            if n % 50 == 0:
                print(f"  render {n}/{len(ljobs)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    obs, sk = build_items(ctrl, {}, jobs, keys, lt)
    lobs, lsk = build_items({"words": {}}, lsoft, ljobs, lkeys, lt)
    print(f"letter obs={len(obs)} skipped={sk}; lsoft obs={len(lobs)} skipped={lsk}", flush=True)
    obs = obs + lobs

    # phone listener, in memory, same procedure as calibrate --fit (cached log-probs only)
    pobs, pskip = C.score_controls(ctrl, jobs, keys, vocab, vocab.get("<pad>", 0))
    print(f"phone obs={len(pobs)} skipped={pskip}", flush=True)

    # SOFT e-contrast chosen on the FIT split only
    soft_cmp = {}
    for c in ("A", "B"):
        o2 = with_contrast(obs, c)
        f = C.fit_class(o2, "SOFT", C.FIT_VOICES)
        soft_cmp[c] = {"fit": C.evaluate(o2, "SOFT", f, C.FIT_VOICES), "heldout": C.evaluate(o2, "SOFT", f, C.HELD_VOICES),
                       "heldout_by_sub": by_sub(word_verdicts(o2, "SOFT", f, C.HELD_VOICES)),
                       "fit_by_sub": by_sub(word_verdicts(o2, "SOFT", f, C.FIT_VOICES)), "fitted": f}
    chosen = "A" if (soft_cmp["A"]["fit"]["overall"] or 0) >= (soft_cmp["B"]["fit"]["overall"] or 0) else "B"
    obs = with_contrast(obs, chosen)

    block, report, agree = {}, {}, {}
    for cls in CLASSES:
        fitted = C.fit_class(obs, cls, C.FIT_VOICES)
        ev_fit = C.evaluate(obs, cls, fitted, C.FIT_VOICES)
        ev_held = C.evaluate(obs, cls, fitted, C.HELD_VOICES)
        st = status_rule(ev_held["overall"], ev_held["ci95"][0]) if (fitted["kinds"] or fitted["line"]) else "cannot-hear"
        block[cls] = {"status": st, "kinds": fitted["kinds"], **({"line": fitted["line"]} if fitted["line"] else {})}
        if cls in LOCKED:
            block[cls]["measure_only"] = True
        lv = word_verdicts(obs, cls, fitted, C.HELD_VOICES)
        report[cls] = {"fit": ev_fit, "heldout": ev_held, "status": st, "heldout_by_sub": by_sub(lv)}
        if cls in C.CLASSES:
            pf = C.fit_class(pobs, cls, C.FIT_VOICES)
            pv = word_verdicts(pobs, cls, pf, C.HELD_VOICES)
            pev = C.evaluate(pobs, cls, pf, C.HELD_VOICES)
            report[cls]["phones_heldout"] = {"overall": pev["overall"], "ci95": pev["ci95"], "n": pev["n"],
                                             "status": C.status_of(pev)}
            agree[cls] = agreement(pv, lv)
    report["SOFT"]["e_contrast"] = {"chosen_on_fit": chosen, "options": soft_cmp}
    for cls in CLASSES:
        r = report[cls]
        h = r["heldout"]
        print(f"{cls}: fit={r['fit']['overall']} held={h['overall']} CI={h['ci95']} n={h['n']} poles={h['agree']} "
              f"-> {r['status']}" + (f" (phones held={r['phones_heldout']['overall']} {r['phones_heldout']['status']})"
                                     if "phones_heldout" in r else ""), flush=True)
    for c in ("A", "B"):
        x = soft_cmp[c]
        print(f"SOFT e-contrast {c}: fit={x['fit']['overall']} held={x['heldout']['overall']} CI={x['heldout']['ci95']} "
              f"by_sub_held={x['heldout_by_sub']}", flush=True)
    print(f"SOFT e-contrast chosen on fit: {chosen}", flush=True)
    for cls, a in agree.items():
        print(f"AGREEMENT {cls}: {json.dumps(a)}", flush=True)

    today = dt.date.today().isoformat()
    from tools.sk_diff.calibrate import sha_of, numeric_block
    digest = sha_of(numeric_block(block))
    n_words = {cls: {pole: len({o['word'] for o in obs if o['cls'] == cls and o['group'] == pole}) for pole in
                     sorted({o['group'] for o in obs if o['cls'] == cls})} for cls in CLASSES}
    THRESH_FILE.write_text(json.dumps({
        "schema": 1, "listener": "letters", "model_sha256_prefix": model_sha256_prefix(lt.model_dir), "date": today,
        "thresholds_sha256_numeric": digest, "status_rule_version": 2, "soft_e_contrast": chosen,
        "voices": {"fit": list(C.FIT_VOICES), "heldout": list(C.HELD_VOICES)}, "takes": C.TAKES,
        "n_words": n_words, "thresholds": block}, ensure_ascii=False, indent=1), encoding="utf-8")
    CAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    CAL_FILE.write_text(json.dumps({
        "listener": "letters", "date": today, "model_sha256_prefix": model_sha256_prefix(lt.model_dir),
        "thresholds_sha256_numeric": digest, "n_words": n_words, "obs": len(obs),
        "skipped": {"controls": sk, "lsoft": lsk, "phones": pskip}, "classes": report, "agreement": agree,
        "variants": {"SOFT": "i: ti/ty; e: A ťe/te, B te/tye; y: ty->ti; a: ta->ťa",
                     "LENGTH": "á/a é/e í/i ó/o ú/u ý/y", "HIATUS": "ia/ija ie/ije iu/iju (hiatus=ij-spelling)",
                     "VOICE": "b/p d/t ď/ť g/k z/s ž/š h/ch v/f dz/c dž/č", "LSOFT": "ľ/l before a o u"},
        "lsoft_words": {w: v["pole"] for w, v in lsoft.items()},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {THRESH_FILE.name} sha={digest[:12]} and {CAL_FILE.name}", flush=True)
    return []


def gold_run(lt: Letters | None = None, voices=("F1", "M1"), takes=5) -> None:
    from tools.sk_diff import cache, gold
    from tools.sk_diff.baseline import SLOT
    from tools.sk_diff import calibrate as C
    lt = lt or Letters()
    for w in gold.GOLD:
        for ci, sent in enumerate(gold.carrier_sentences(w)):
            final = cache.pipeline_text(sent)
            tgt, full, n = Counter(), Counter(), 0
            for v in voices:
                for t in range(takes):
                    p = _wav_path(cache.key_of(C.ENGINE, v, "sk", final, t, None))
                    if not p.exists():
                        continue
                    n += 1
                    g = lt.greedy(p)
                    full[g] += 1
                    ws = g.split()
                    sw = len(normalize(sent).split())
                    tgt[ws[SLOT[ci]] if len(ws) == sw else f"<{len(ws)}w: {g}>"] += 1
            print(f"{w} [{'start mid end'.split()[ci]}] clips={n} word={dict(tgt.most_common(4))}"
                  f" | e.g. {full.most_common(1)[0][0] if full else None!r}", flush=True)


# ================================================================ anchored decision (SOFT)
# The absolute threshold fails on loanwords: the recognizer remembers spelling ("ni" is the usual spelling of a HARD
# n in loanwords), so its margin sits far on the soft side whatever the sound is.  The anchored decision asks instead
# where the clips under test lie BETWEEN two anchors rendered in the same carriers and voices: a SOFT anchor (the
# spelling forces the soft consonant) and HARD anchors (the project's hard levers).  The spelling memory of the word
# is a constant in all three medians and cancels.  Margins here are hard-minus-soft (= minus the listener's own
# soft-minus-hard margin), so m_hard > m_soft when the anchors separate.
ANCHOR_TAKE_OFFSET = 100     # anchor clips are independent samples, never the very same clip as a clip under test
ANCHORED_KEY = "SOFT_anchored"
ANCHORED_EVIDENCE = ROOT / "docs" / "evidence" / "sk-diff-letters-anchored.json"
ANCHOR_DELTAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ANCHOR_BANDS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
ANCHOR_GATE = {"accuracy": 0.90, "ci_low": 0.80, "coverage": 0.70}


def hs_margin(m_soft_minus_hard):
    """The listener's soft-minus-hard margin as hard-minus-soft (None stays None)."""
    if m_soft_minus_hard is None or m_soft_minus_hard != m_soft_minus_hard:
        return None
    return -float(m_soft_minus_hard)


def anchor_spellings(units: list[str], k: int):
    """Engine spellings of the whole word for the site at unit k (a t/d/n unit before a vowel unit), or None.

    {"soft": word with the soft letter (d/t/n with caron; i after it for y), "hard": {label: word}} with the hard
    levers of fixsearch.site_options: y for i, e-grave for e, an inner capital on the consonant; a/o/u and y are
    hard as spelled."""
    if units[k] not in SOFT_LETTER or k + 1 >= len(units):
        return None
    nxt = units[k + 1]
    c = nxt[0]
    if c not in "iíeéyýaáoóuúä":
        return None
    repl = {k: SOFT_LETTER[units[k]]}
    if c in "yý":
        repl[k + 1] = ("i" if c == "y" else "í") + nxt[1:]
    soft = _join(units, repl)
    hard = {}
    if c in "ií":
        hard["y"] = _join(units, {k + 1: ("y" if c == "i" else "ý") + nxt[1:]})
    elif c in "eé":
        hard["è"] = _join(units, {k + 1: "è" + nxt[1:]})
    else:
        hard["raw"] = "".join(units)
    hard["cap"] = _join(units, {k: units[k].upper()})
    return {"soft": soft, "hard": hard}


def engine_with_token(sentence: str, index: int, spell: str, text_fn=None):
    """pipeline_text(sentence) with its index-th word replaced by `spell`, or None when the tokens do not line up."""
    from tools.sk_diff import cache, fixsearch as F
    base = (text_fn or cache.pipeline_text)(sentence)
    parts, orig = base.split(), sentence.split()
    if len(parts) != len(orig) or any(len(re.findall(r"[^\W\d_]+", t)) != 1 for t in orig) \
            or not 0 <= index < len(parts):
        return None
    parts[index] = F.replace_token(parts[index], spell)
    return " ".join(parts)


def _median(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def anchored_decide(m_test, m_soft, m_hard, delta: float, band: float) -> dict:
    """{decision: 'hard'|'soft'|None, p, sep, reason}; margins are hard-minus-soft medians."""
    if m_test is None or m_soft is None or m_hard is None:
        return {"decision": None, "p": None, "sep": None, "reason": "no-clips"}
    sep = m_hard - m_soft
    if sep < delta or sep <= 0:
        return {"decision": None, "p": None, "sep": round(sep, 3), "reason": "no-separation"}
    p = (m_test - m_soft) / sep
    if abs(p - 0.5) < band:
        return {"decision": None, "p": round(p, 3), "sep": round(sep, 3), "reason": "dead-band"}
    return {"decision": "hard" if p >= 0.5 else "soft", "p": round(p, 3), "sep": round(sep, 3), "reason": None}


def anchored(word, site, clips, params, *, margin_of, anchor_clip_of) -> dict:
    """Anchored soft/hard decision for one site of `word` from the clips under test.

    site = {"units": [...], "k": int}; clips = the clips under test (opaque objects);
    margin_of(clip) -> hard-minus-soft margin of that clip for this site's spelling pair, or None;
    anchor_clip_of(clip, spelling) -> the same carrier/voice with the anchor spelling in the word's slot, or None.
    params = {"delta", "band"} or None (None: medians only).  Returns the medians and the decision."""
    sp = anchor_spellings(site["units"], site["k"])
    if sp is None:
        return {"decision": None, "reason": "no-anchor", "m_test": None, "m_soft": None, "m_hard": None, "n": {}}
    m_test = [margin_of(c) for c in clips]
    m_soft, m_hard = [], []
    for c in clips:
        a = anchor_clip_of(c, sp["soft"])
        m_soft.append(margin_of(a) if a is not None else None)
        for spell in sp["hard"].values():
            a = anchor_clip_of(c, spell)
            m_hard.append(margin_of(a) if a is not None else None)
    mt, ms, mh = _median(m_test), _median(m_soft), _median(m_hard)
    out = {"m_test": mt, "m_soft": ms, "m_hard": mh,
           "n": {"test": sum(x is not None for x in m_test), "soft": sum(x is not None for x in m_soft),
                 "hard": sum(x is not None for x in m_hard)}, "anchors": {"soft": sp["soft"], "hard": sp["hard"]}}
    if params is None:
        return {**out, "decision": None, "reason": "medians-only"}
    return {**out, **anchored_decide(mt, ms, mh, float(params["delta"]), float(params["band"]))}


def score_decisions(rows) -> dict:
    """rows: [(truth, decision|None)] -> accuracy among answered, Wilson CI, coverage, per-pole numbers."""
    from tools.sk_diff import calibrate as C
    n = len(rows)
    ans = [(t, d) for t, d in rows if d is not None]
    k = sum(t == d for t, d in ans)
    lo, hi = C.wilson(k, len(ans)) if ans else (0.0, 1.0)
    poles = {}
    for pole in sorted({t for t, _ in rows}):
        pr = [(t, d) for t, d in rows if t == pole]
        pa = [(t, d) for t, d in pr if d is not None]
        poles[pole] = {"n": len(pr), "answered": len(pa), "correct": sum(t == d for t, d in pa),
                       "accuracy": round(sum(t == d for t, d in pa) / len(pa), 3) if pa else None,
                       "coverage": round(len(pa) / len(pr), 3) if pr else None}
    return {"n": n, "answered": len(ans), "correct": k, "accuracy": round(k / len(ans), 3) if ans else None,
            "ci95": [round(lo, 3), round(hi, 3)], "coverage": round(len(ans) / n, 3) if n else None, "poles": poles}


def anchored_gate(sc: dict) -> bool:
    g = ANCHOR_GATE
    return bool(sc["answered"]) and sc["accuracy"] >= g["accuracy"] and sc["ci95"][0] >= g["ci_low"] \
        and sc["coverage"] >= g["coverage"]


def fit_anchored(items, contrasts) -> dict:
    """Pick (contrast, delta, band) on the FIT items only.  items[contrast] = [{truth, m_test, m_soft, m_hard}].
    Objective: fit accuracy >= 0.95 and Wilson lower >= 0.85 with the largest coverage (ties: larger band, larger
    delta, contrast order as given); if nothing reaches it, the best Wilson lower bound."""
    best, fallback = None, None
    for ci, c in enumerate(contrasts):
        for d in ANCHOR_DELTAS:
            for b in ANCHOR_BANDS:
                sc = score_decisions([(it["truth"], anchored_decide(it["m_test"], it["m_soft"], it["m_hard"], d, b)["decision"])
                                      for it in items[c]])
                if not sc["answered"]:
                    continue
                key_fb = (sc["ci95"][0], sc["coverage"], b, d, -ci)
                if fallback is None or key_fb > fallback[0]:
                    fallback = (key_fb, c, d, b, sc)
                if sc["accuracy"] >= 0.95 and sc["ci95"][0] >= 0.85:
                    key = (sc["coverage"], b, d, -ci)
                    if best is None or key > best[0]:
                        best = (key, c, d, b, sc)
    pick = best or fallback
    if pick is None:
        return {"contrast": contrasts[0], "delta": None, "band": None, "fit": None, "reached_fit_objective": False}
    return {"contrast": pick[1], "delta": pick[2], "band": pick[3], "fit": pick[4],
            "reached_fit_objective": best is not None}


def anchored_calibrate(lt: "Letters | None" = None, render=True) -> dict:
    """Calibrate the anchored decision on the SOFT controls: fit (contrast, delta, band) on the FIT voices, score ONCE
    on the held-out voices, write SOFT_anchored into the thresholds file (only when the gate passes) and
    docs/evidence/sk-diff-letters-anchored.json."""
    import time
    from tools.sk_diff import calibrate as C, cache, gold, labels, truth as T
    lt = lt or Letters()
    ctrl = C.select_controls(T.load_wikipron(T.SRC / "slk_latn_broad.tsv"), C.load_freq(), set(gold.GOLD),
                             labels.load_vocab())
    jobs = C.render_plan(C.triples(sorted(ctrl["words"])), C.FIT_VOICES + C.HELD_VOICES)
    unit_cache: dict = {}

    def units_of(w):
        if w not in unit_cache:
            us = T.parse_units(w)
            al = T.align(us, ctrl["words"][w]["phones"]) if us else None
            unit_cache[w] = ([u.text for u in us], al) if us and al else (None, None)
        return unit_cache[w]

    per_item: dict = {}          # (word, k) -> {meta, clips: [clip dict]}
    for s, v, t, final in jobs:
        toks = [m.group().lower() for m in re.finditer(r"[^\W\d_]+", s["sentence"])]
        for si, w in enumerate(s["words"]):
            ti = C.SLOTS[s["frame"]][si]
            if toks[ti] != w:
                continue
            texts, al = units_of(w)
            if texts is None:
                continue
            for st in ctrl["words"][w]["sites"]:
                if st["cls"] != "SOFT":
                    continue
                k = next((i for i, (a, b, _) in enumerate(al) if a == st["start"] and b == st["end"]
                          and texts[i] == st["letters"]), None)
                if k is None or anchor_spellings(texts, k) is None:
                    continue
                it = per_item.setdefault((w, k), {"word": w, "k": k, "units": texts, "truth": st["truth"],
                                                  "kind": st["kind"], "clips": []})
                it["clips"].append({"sentence": s["sentence"], "index": ti, "voice": v, "take": t, "text": final,
                                    "key": cache.key_of(C.ENGINE, v, "sk", final, t, None)})
    n_clips = sum(len(i["clips"]) for i in per_item.values())
    print(f"anchored: items={len(per_item)} test clips={n_clips}", flush=True)
    t0, done = time.time(), [0]
    lp_memo: dict = {}

    def wav_of(clip):
        p = _wav_path(clip["key"])
        if not p.exists() and render:
            cache.render(C.ENGINE, clip["voice"], "sk", clip["text"], clip["take"], None)
        return p if p.exists() else None

    def lp_of(clip):
        if clip["key"] not in lp_memo:
            p = wav_of(clip)
            lp_memo[clip["key"]] = lt.logprobs(p) if p else None
        return lp_memo[clip["key"]]

    def anchor_clip(clip, spell):
        text = engine_with_token(clip["sentence"], clip["index"], spell)
        if text is None:
            return None
        take = clip["take"] + ANCHOR_TAKE_OFFSET
        c = {"sentence": clip["sentence"], "index": clip["index"], "voice": clip["voice"], "take": take, "text": text,
             "key": cache.key_of(C.ENGINE, clip["voice"], "sk", text, take, None)}
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"  anchor clips {done[0]} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        return c if wav_of(c) else None

    result: dict = {}
    for contrast in ("A", "B"):
        rows = {"fit": [], "heldout": []}
        for (w, k), it in sorted(per_item.items()):
            pr = pair_for("SOFT", it["units"], k, contrast)
            if pr is None:
                continue

            def margin_of(clip, pr=pr):
                lp = lp_of(clip)
                if lp is None:
                    return None
                try:
                    a = lt.ctc(lp, lt.ids(replace_slot(clip["sentence"], clip["index"], pr[0])))
                    b = lt.ctc(lp, lt.ids(replace_slot(clip["sentence"], clip["index"], pr[1])))
                except (LetterError, IndexError):
                    return None
                return hs_margin(a - b)

            for split, voices in (("fit", C.FIT_VOICES), ("heldout", C.HELD_VOICES)):
                clips = [c for c in it["clips"] if c["voice"] in voices]
                r = anchored(w, {"units": it["units"], "k": k}, clips, None, margin_of=margin_of,
                             anchor_clip_of=anchor_clip)
                rows[split].append({"word": w, "letters": "".join(it["units"][k:k + 2]), "kind": it["kind"],
                                    "sub": pr[2], "truth": it["truth"], "m_test": r["m_test"], "m_soft": r["m_soft"],
                                    "m_hard": r["m_hard"], "n": r["n"], "anchors": r.get("anchors")})
        result[contrast] = rows
        print(f"contrast {contrast}: margins done {time.time() - t0:.0f}s", flush=True)

    fitted = fit_anchored({c: result[c]["fit"] for c in result}, ("B", "A"))
    c, d, b = fitted["contrast"], fitted["delta"], fitted["band"]
    held_rows = result[c]["heldout"]
    dec = [anchored_decide(r["m_test"], r["m_soft"], r["m_hard"], d, b) for r in held_rows]
    held = score_decisions([(r["truth"], x["decision"]) for r, x in zip(held_rows, dec)])
    held["by_sub"] = {sub: score_decisions([(r["truth"], x["decision"]) for r, x in zip(held_rows, dec)
                                            if r["sub"] == sub]) for sub in sorted({r["sub"] for r in held_rows})}
    held["reasons"] = dict(Counter(x["reason"] or "answered" for x in dec))
    passed = anchored_gate(held)
    block = {"status": "trusted" if passed else "cannot-hear", "contrast": c, "delta": d, "band": b,
             "gate": ANCHOR_GATE, "heldout": {k2: held[k2] for k2 in ("n", "answered", "accuracy", "ci95", "coverage", "poles")},
             "fit": fitted["fit"], "reached_fit_objective": fitted["reached_fit_objective"],
             "anchor_take_offset": ANCHOR_TAKE_OFFSET, "model_sha256_prefix": model_sha256_prefix(lt.model_dir),
             "date": dt.date.today().isoformat()}
    print(f"fit pick: contrast={c} delta={d} band={b} fit={json.dumps(fitted['fit'], ensure_ascii=False)}", flush=True)
    print("HELD-OUT: " + json.dumps({k2: held[k2] for k2 in ("n", "answered", "accuracy", "ci95", "coverage", "poles",
                                                              "reasons")}, ensure_ascii=False), flush=True)
    print(f"gate {'PASS' if passed else 'FAIL'} (acc>=0.90, wilson_lo>=0.80, coverage>=0.70)", flush=True)
    ANCHORED_EVIDENCE.write_text(json.dumps({
        "date": dt.date.today().isoformat(),
        "method": f"anchored letters decision, SOFT; margins hard-minus-soft; anchors rendered in the same "
                  f"carriers/voices, takes offset by {ANCHOR_TAKE_OFFSET}",
        "block": block, "fit_pick": fitted, "heldout_by_sub": held["by_sub"], "heldout_reasons": held["reasons"],
        "items": result, "heldout_decisions": [{**r, **x} for r, x in zip(held_rows, dec)]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    if passed:
        d0 = json.loads(THRESH_FILE.read_text(encoding="utf-8"))
        d0[ANCHORED_KEY] = block
        THRESH_FILE.write_text(json.dumps(d0, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {ANCHORED_KEY} to {THRESH_FILE.name}", flush=True)
    else:
        print("gate failed: thresholds file NOT touched", flush=True)
    return block


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.letters")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--anchored", action="store_true", help="calibrate the anchored SOFT decision (fit, then held-out once)")
    a = ap.parse_args(argv)
    if a.anchored:
        anchored_calibrate()
    if a.calibrate:
        calibrate_run()
    if a.gold:
        gold_run()


if __name__ == "__main__":
    main()
