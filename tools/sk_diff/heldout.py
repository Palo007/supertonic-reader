"""Held-out WORD measurement of the two trusted classes (SOFT, VOICE) with FROZEN thresholds and weights.

    python -m tools.sk_diff.heldout --build-items   # harvest words (UD dev+test, kaikki, frequency list) -> items file
    python -m tools.sk_diff.heldout --run           # render + listen, append one JSON line per (cell, word, condition)
    python -m tools.sk_diff.heldout --report        # aggregate -> docs/evidence/sk-diff-heldout-words.json

Nothing is refitted and no trust/threshold/canary file is written. The listeners and the both-agree decision are the
ones verdict.py uses (RealEar.hear, verdict.fraction, verdict.decide_site, verdict.rule_of). The truth used to label
and to pick words is the truth WITHOUT family L (stored LLM votes), and for the cells that say so also without G.

Cells (SOFT, sites t/d/n + e/é/i/í as truth.sites_of defines them):
  soft_e     native, auto SOFT before e/é          raw text
  hard_e     native, auto HARD before e/é          raw text (G allowed; flagged)
  soft_i     native, auto SOFT before i/í          raw text
  hard_y     native hard t/d/n before y/ý (calibration-level site, not a verdict site)   raw text
  loan_hard  loanwords, auto HARD without L (W/C/U among the families)   live app chain, fixed and unfixed spelling
VOICE: sites of truth class VOICE (auto, no L), poles voiced / voiceless, labels cross-checked with g2p-sk.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import gold, loan, verdict as V  # noqa: E402

ENGINE = "supertonic"
VOICES = ("F3", "M3", "F2")          # F3/M3 = held-out voices of calibrate/probe; F2 = used by no calibration, probe, canary or loop
TAKES = 2
PER_CELL = 30                        # candidates kept per cell
PER_RUN = 27                         # candidates actually rendered per cell (gate needs >= 25 words; spare for failures)
GATE_ACC, GATE_LOW, GATE_COV = 0.90, 0.80, 0.60
MIN_FREE_GB = 1.5
DISK_EVERY = 500
ITEMS = ROOT / "out" / "sk-diff" / "heldout-items.json"
RUN = ROOT / "out" / "sk-diff" / "heldout-run.jsonl"
OUT = ROOT / "docs" / "evidence" / "sk-diff-heldout-words.json"
G2P_DIR = ROOT / "out" / "vendor" / "g2p-sk" / "run"
SRC = ROOT / "data" / "sources"
LIVE = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.json"
SOFT_CELLS = ("soft_e", "hard_e", "soft_i", "hard_y", "loan_hard")
VOICE_CELLS = ("voice_voiced", "voice_voiceless")
LISTENERS = {"SOFT": ("phones", "probe"), "VOICE": ("phones", "letters")}
USED_FILES = ("data/sk_diff_canary.json", "docs/evidence/sk-diff-calibration.json",
              "docs/evidence/sk-diff-probe-calibration.json", "docs/evidence/sk-diff-letters-calibration.json",
              "docs/evidence/sk-diff-duration-calibration.json", "docs/evidence/sk-diff-probe-loans.json",
              "docs/evidence/sk-diff-length-minimal-pairs.json", "docs/evidence/sk-diff-guard-calibration.json",
              "docs/evidence/sk-diff-verdict-gold.json", "docs/evidence/sk-diff-gold.json",
              "out/sk-diff/probe-plan.json", "out/sk-diff/probe.json")
TOKEN = re.compile(r"[^\W\d_]+")


# ------------------------------------------------------------------ statistics (same formula as calibrate.wilson)
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def free_gb(path: str | Path | None = None) -> float:
    return shutil.disk_usage(str(path or ROOT.anchor or "C:\\")).free / 1e9


def gate_ok(acc, low, cov, n_words: int, min_words: int = 25) -> bool:
    return bool(n_words >= min_words and acc is not None and acc >= GATE_ACC and low >= GATE_LOW and cov >= GATE_COV)


# ------------------------------------------------------------------ truth variants (no L, optionally no G)
def make_truths():
    """-> (tr_noL, tr_noLG). Both without the stored LLM votes; the second also without the grammar family G."""
    import copy
    from tools.sk_diff import truth as T
    t = T.Truth.default()
    t.llm = {}
    t2 = copy.copy(t)
    t2._g_site = lambda w, context=None: None
    return t, t2


def used_words() -> set[str]:
    """Every word of the calibration item sets, probe plan/training, canary, letters/duration/loan evidence, gold."""
    from tools.sk_diff import calibrate as C, labels, truth as T
    out = set(gold.GOLD)
    try:
        ctrl = C.select_controls(T.load_wikipron(T.SRC / "slk_latn_broad.tsv"), C.load_freq(), set(gold.GOLD),
                                 labels.load_vocab())
        out |= set(ctrl["words"])
    except Exception:
        pass
    for rel in USED_FILES:
        p = ROOT / rel
        if p.exists():
            out |= {m.group().lower() for m in TOKEN.finditer(p.read_text(encoding="utf-8"))}
    return out


def live_rows() -> dict:
    return json.loads(LIVE.read_text(encoding="utf-8")).get("words", {}) if LIVE.exists() else {}


# ------------------------------------------------------------------ harvest
def ud_counts(paths=None) -> Counter:
    c: Counter = Counter()
    for p in paths or (SRC / "sk_snk-ud-dev.conllu", SRC / "sk_snk-ud-test.conllu"):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line or line[0] == "#":
                continue
            f = line.split("\t")
            if len(f) > 3 and f[3] not in ("PUNCT", "NUM", "SYM", "X", "PROPN") and "-" not in f[0] and "." not in f[0]:
                w = f[1].lower()
                if w.isalpha() and 3 <= len(w) <= 14:
                    c[w] += 1
    return c


def candidate_stream(known: set, ud: Counter | None = None, freq: list[str] | None = None):
    """UD dev+test words by count, then the frequency list (kaikki/WikiPron-known words only). Yields (word, source, rank)."""
    ud = ud if ud is not None else ud_counts()
    seen = set()
    for w, n in sorted(ud.items(), key=lambda kv: (-kv[1], kv[0])):
        seen.add(w)
        yield w, "ud", n
    for i, w in enumerate(freq or []):
        if w not in seen and w.isalpha() and 3 <= len(w) <= 14 and w in known:
            seen.add(w)
            yield w, "freq", i


def classify(tr, w: str) -> dict | None:
    """The cell of a word with exactly ONE SOFT site that truth settles (auto), or None.
    -> {cell, letters, vowel, value, families, loan, derived}"""
    r = tr.expected(w)
    soft = [s for s in r["sites"] if s["class"] == "SOFT"]
    if len(soft) != 1 or soft[0]["status"] != "auto" or soft[0]["agreed"] not in ("soft", "hard"):
        return None
    s = soft[0]
    vowel = s["letters"][-1]
    if vowel not in "eéií":
        return None
    fams = set(s["families"])
    is_loan = bool(r.get("loan")) or loan.loan_score(w) >= loan.THRESHOLD
    base = {"letters": s["letters"], "vowel": vowel, "value": s["agreed"], "families": sorted(fams),
            "loan": is_loan, "has_G": "G" in fams, "loan_score": r.get("loan_score")}
    if not is_loan:
        e = vowel in "eé"
        if len(s["letters"]) != 2:                  # 'nie', 'die': an ie diphthong, not a plain e site
            return None
        if s["agreed"] == "soft" and "G" not in fams:
            return {**base, "cell": "soft_e" if e else "soft_i"}
        if s["agreed"] == "hard" and e:
            return {**base, "cell": "hard_e"}
        return None
    if s["agreed"] == "hard" and fams & {"W", "C", "U"} and "L" not in fams:
        return {**base, "cell": "loan_hard"}
    return None


def voice_sites(tr, w: str) -> list[dict]:
    """The auto VOICE sites (not 'v', not L-dependent) of a word whose letters are unique among its VOICE sites:
    [{letters, value, families, kind}]. A site is judged by its own verdict row, so other sites do not matter."""
    from tools.sk_diff import truth as T
    r = tr.expected(w)
    vs = [s for s in r["sites"] if s["class"] == "VOICE"]
    cnt = Counter(s["letters"] for s in vs)
    out = []
    for s in vs:
        if s["status"] != "auto" or s["agreed"] not in ("voiced", "voiceless") or s["letters"] == "v"                 or "L" in s["families"] or cnt[s["letters"]] != 1:
            continue
        out.append({"letters": s["letters"], "value": s["agreed"], "families": s["families"],
                    "kind": "plain" if T._vclass(s["letters"]) == s["agreed"] else "assim"})
    return out


# g2p-sk (Perl, SAMPA-like output): a labeller for VOICE only
SAMPA_VOICED = {"b", "d", "J\\", "g", "h\\", "z", "Z", "dz", "dZ", "G"}
SAMPA_VOICELESS = {"p", "t", "c", "k", "x", "f", "s", "S", "ts", "tS", "h"}


def g2p_label(tokens: list[str], units: list[str], k: int) -> str | None:
    """voiced / voiceless of unit k when the token list aligns 1:1 with the letter units, else None."""
    if len(tokens) != len(units) or not 0 <= k < len(tokens):
        return None
    t = tokens[k]
    return "voiced" if t in SAMPA_VOICED else "voiceless" if t in SAMPA_VOICELESS else None


def run_g2p(words: list[str], run=subprocess.run) -> dict[str, list[str]]:
    """{word: sampa tokens} through `perl -Ilib g2p-sk -dl 0` (ISO-8859-2 in and out)."""
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fi, fo = Path(td) / "in.txt", Path(td) / "out.txt"
        fi.write_bytes(("\n".join(words) + "\n").encode("iso-8859-2", "replace"))
        run(["perl", "-Ilib", "g2p-sk", "-dl", "0", "-ofile", str(fo), str(fi)], cwd=str(G2P_DIR), check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ})
        lines = fo.read_bytes().decode("iso-8859-2").splitlines()
    out = {}
    for w, line in zip(words, lines):
        out[w] = [t for t in line.replace(";", " ").split() if t]
    return out


# ------------------------------------------------------------------ item building
def build_items(log=print) -> dict:
    from tools.sk_diff import calibrate as C, labels, truth as T
    tr_nol, tr_nolg = make_truths()
    used = used_words()
    rows = live_rows()
    ud = ud_counts()
    freq = C.load_freq()
    known = set(tr_nol.w)
    wp = T.load_wikipron(T.SRC / "slk_latn_broad.tsv")
    vocab = labels.load_vocab()
    cells: dict[str, list] = {c: [] for c in SOFT_CELLS + VOICE_CELLS}
    voice_pool: list = []
    taken: dict = defaultdict(set)
    excluded = Counter()
    n_seen = 0
    for w, src, rank in candidate_stream(known, ud, freq):
        n_seen += 1
        if w in used or w in gold.GOLD:
            excluded["used"] += 1
            continue
        if w in rows:
            continue                                   # live-row words are taken below for loan_hard
        if all(len(cells[c]) >= PER_CELL for c in SOFT_CELLS if c != "hard_y") and all(sum(p["value"] == v for p in voice_pool) >= 100 for v in ("voiced", "voiceless")):
            break
        # cells a-c, e (truth without L; G off, except hard_e which keeps G and flags it)
        cl = classify(tr_nolg, w) or classify(tr_nol, w)
        if cl and cl["cell"] in cells and len(cells[cl["cell"]]) < PER_CELL                 and (cl["letters"], w[:5]) not in taken[cl["cell"]]:
            if cl["cell"] == "hard_e" or not cl["has_G"]:
                taken[cl["cell"]].add((cl["letters"], w[:5]))
                cells[cl["cell"]].append({"word": w, "src": src, "rank": rank, **cl})
        # cell d: native hard t/d/n before y/ý, calibration-level site
        if len(cells["hard_y"]) < PER_CELL:
            d = hard_y_item(w, wp, vocab, loan_flag=loan.loan_score(w) >= loan.THRESHOLD)
            ending = bool(d) and w.rstrip("abcdefghijklmnopqrstuvwxyzáäéíóôúýčďľňšťž")[:0] == "" and                 (len(w) - w.rfind(d["letters"] + d["vowel"])) <= 3 if d else False
            if d and ending and sum(x["ending"] for x in cells["hard_y"]) >= PER_CELL // 2:
                d = None                                  # at most half of the cell are word-final -ný/-ty endings
            if d and (d["letters"], w[:5]) in taken["hard_y"]:
                d = None
            if d:
                taken["hard_y"].add((d["letters"], w[:5]))
                d["ending"] = ending
                cells["hard_y"].append({"word": w, "src": src, "rank": rank, **d})
        for vs in voice_sites(tr_nolg, w):
            if sum(p["value"] == vs["value"] for p in voice_pool) < 300:
                voice_pool.append({"word": w, "src": src, "rank": rank, **vs})
    # loan_hard: live-row words first (fixed + unfixed), then frequency-ordered loans without a row
    live_cells = []
    for w in rows:
        if w in used and False:
            continue
        cl = classify(tr_nolg, w)
        live_cells.append({"word": w, "row": True, "classified": bool(cl and cl["cell"] == "loan_hard"), **(cl or {})})
    in_row = [x for x in live_cells if x["classified"]]
    cells["loan_hard"] = [{**x, "src": "live-row", "rank": 0, "cell": "loan_hard"} for x in in_row] + \
        [dict(x, row=False) for x in cells["loan_hard"]]
    # VOICE: cross-check the label with g2p-sk, keep the agreeing words per pole
    voice_info = voice_with_g2p(voice_pool, log)
    for it in voice_info["kept"]:
        pole = "voice_" + it["value"]
        if len(cells[pole]) < PER_CELL:
            cells[pole].append(it)
    doc = {"date": dt.date.today().isoformat(), "voices": list(VOICES), "takes": TAKES,
           "counts": {k: len(v) for k, v in cells.items()}, "candidates_seen": n_seen, "excluded": dict(excluded),
           "live_rows_not_loan_hard": [x["word"] for x in live_cells if not x["classified"]],
           "voice_g2p": {k: v for k, v in voice_info.items() if k != "kept"}, "cells": cells}
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"items: {doc['counts']} seen={n_seen} not-loan_hard live rows={len(doc['live_rows_not_loan_hard'])}")
    return doc


def hard_y_item(w: str, wp: dict, vocab: dict, loan_flag: bool) -> dict | None:
    """Native word with exactly one hard t/d/n before y/ý as the calibration's word_sites sees it."""
    from tools.sk_diff import calibrate as C, truth as T
    if loan_flag:
        return None
    ph = C.eligible(w, wp, set(gold.GOLD))
    if ph is None:
        return None
    units = T.parse_units(w)
    if not units:
        return None
    cand = [k for k, u in enumerate(units[:-1]) if u.text in ("t", "d", "n") and units[k + 1].text in ("y", "ý")]
    if len(cand) != 1:
        return None
    sites = [s for s in C.word_sites(w, ph, vocab) if s["cls"] == "SOFT" and s["pole"] == "hard"]
    al = T.align(units, ph)
    if not al or len(sites) != 1 or sites[0]["start"] != al[cand[0]][0]:
        return None
    s = sites[0]
    return {"cell": "hard_y", "letters": s["letters"], "vowel": units[cand[0] + 1].text, "value": "hard",
            "phones": ph, "site": [s["start"], s["end"]], "kind": s["kind"], "loan": False}


def voice_with_g2p(pool: list[dict], log=print) -> dict:
    """Keep the VOICE candidates whose g2p-sk label equals the truth value; per pole up to PER_CELL, mixed kinds."""
    from tools.sk_diff import truth as T
    words = [p["word"] for p in pool]
    try:
        g = run_g2p(words) if words else {}
        err = None
    except Exception as e:                                   # perl missing: no cross-check, say so
        g, err = {}, repr(e)
    kept, stats = [], Counter()
    for p in pool:
        units = [u.text for u in T.parse_units(p["word"])]
        k = next((i for i, u in enumerate(T.parse_units(p["word"])) if u.text == p["letters"]), None)
        lab = g2p_label(g.get(p["word"], []), units, k) if k is not None else None
        if lab is None:
            stats["unaligned"] += 1
        elif lab != p["value"]:
            stats["disagree"] += 1
        else:
            stats["agree"] += 1
            kept.append({**p, "g2p": lab, "cell": "voice_" + p["value"]})
    by_pole = Counter(k["value"] for k in kept)
    log(f"voice g2p: {dict(stats)} kept per pole {dict(by_pole)} err={err}")
    # balance the kinds inside a pole: interleave assim/plain
    out = []
    for pole in ("voiced", "voiceless"):
        rows = [k for k in kept if k["value"] == pole]
        seen_k, ded = set(), []
        for k in rows:                                        # one word family per (letters, first five letters)
            if (k["letters"], k["word"][:5]) not in seen_k:
                seen_k.add((k["letters"], k["word"][:5]))
                ded.append(k)
        rows = ded
        a = [k for k in rows if k["kind"] == "assim"]
        b = [k for k in rows if k["kind"] == "plain"]
        mix = []
        while a or b:
            if a:
                mix.append(a.pop(0))
            if b:
                mix.append(b.pop(0))
        out += mix
    return {"kept": out, "g2p": dict(stats), "g2p_error": err, "pool": len(pool),
            "per_pole_kept": dict(by_pole)}


# ------------------------------------------------------------------ the recorder around the real ear
class Rec:
    """Wraps an ear: every clip's per-site answers are kept so the report can score words AND clips."""

    def __init__(self, ear):
        self._ear = ear
        self.clips: list[dict] = []

    def __getattr__(self, name):
        return getattr(self._ear, name)

    def hear(self, clip):
        r = self._ear.hear(clip)
        self.clips.append({"voice": clip.voice, "take": clip.take, "index": clip.index, "sentence": clip.sentence,
                           "res": None if r is None else {f"{k[0]}|{k[1]}|{k[2]}": {"expected": v.get("expected"),
                                                                                     "heard": dict(v["heard"])}
                                                          for k, v in r.items()}})
        return r


def site_clips(rec_clips: list[dict], cls: str, letters: str, occ: int) -> list[dict]:
    key = f"{cls}|{letters}|{occ}"
    out = []
    for c in rec_clips:
        r = (c["res"] or {}).get(key)
        out.append({"voice": c["voice"], "take": c["take"], "ci": c["index"], "rendered": c["res"] is not None,
                    "expected": None if r is None else r["expected"], "heard": {} if r is None else r["heard"]})
    return out


# ------------------------------------------------------------------ scoring of one word (verdict's own functions)
def word_decision(clips: list[dict], listeners: tuple, expected=None) -> dict:
    """Per-listener right fractions over the word's clips, the both-agree decision and the single-listener majorities."""
    exp = expected
    if exp is None:
        vals = [c["expected"] for c in clips if c.get("expected") is not None]
        exp = vals[-1] if vals else None                      # verdict.py keeps the last non-None expected
    exp_set = sorted({c["expected"] for c in clips if c.get("expected") is not None})
    fr, nn, maj = {}, {}, {}
    for ln in listeners:
        heard = [c["heard"].get(ln) for c in clips]
        f, n = V.fraction(heard, exp)
        fr[ln], nn[ln] = f, n
        maj[ln] = None if f is None else (f > 0.5 if f != 0.5 else None)
    v, why = V.decide_site(fr)
    return {"expected": exp, "expected_set": exp_set, "fractions": {k: (None if f is None else round(f, 3)) for k, f in fr.items()},
            "n": nn, "verdict": v, "reason": why, "majority_right": maj}


def clip_decision(c: dict, listeners: tuple) -> str | None:
    """right / wrong when both listeners answered the same thing, 'split' when they differ, None when one is silent."""
    hs = [c["heard"].get(ln) for ln in listeners]
    exp = c.get("expected")
    if exp is None or any(h is None or h in V.NOT_HEARD for h in hs):
        return None
    if len(set(hs)) > 1:
        return "split"
    return "right" if hs[0] == exp else "wrong"


def stat(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "acc": None if n == 0 else round(k / n, 3), "wilson": [round(lo, 3), round(hi, 3)]}


def cell_stats(records: list[dict], listeners: tuple, min_words: int = 25) -> dict:
    """records: {"word", "clips", ...}. Word level = verdict.decide_site over the word's clips; clip level = per clip."""
    wd = [(r, word_decision(r["clips"], listeners)) for r in records if r.get("clips")]
    stable = [(r, d) for r, d in wd if len(d["expected_set"]) <= 1]
    n = len(stable)
    right = sum(d["verdict"] == V.RIGHT for _, d in stable)
    wrong = sum(d["verdict"] == V.WRONG for _, d in stable)
    ct = n - right - wrong
    answered = right + wrong
    acc = None if answered == 0 else right / answered
    lo = wilson(right, answered)[0]
    cov = 0.0 if n == 0 else answered / n
    reasons = Counter(d["reason"] for _, d in stable if d["verdict"] == V.CANNOT_TELL)
    single = {}
    for ln in listeners:
        ans = [(d["majority_right"][ln]) for _, d in stable if d["majority_right"][ln] is not None]
        single[ln] = {**stat(sum(ans), len(ans)), "coverage": 0.0 if n == 0 else round(len(ans) / n, 3)}
    cl = Counter()
    for r, _d in stable:
        for c in r["clips"]:
            if c.get("rendered", True):
                cl[clip_decision(c, listeners) or "silent"] += 1
    agree = cl["right"] + cl["wrong"]
    tot = sum(cl.values())
    per_voice = {}
    for v in sorted({c["voice"] for r, _ in stable for c in r["clips"]}):
        rr = wr = 0
        for r, _d in stable:
            d = word_decision([c for c in r["clips"] if c["voice"] == v], listeners, _d["expected"])
            rr += d["verdict"] == V.RIGHT
            wr += d["verdict"] == V.WRONG
        per_voice[v] = {"right": rr, "wrong": wr, "answered_share": 0.0 if n == 0 else round((rr + wr) / n, 3),
                        "acc": None if rr + wr == 0 else round(rr / (rr + wr), 3)}
    both = {"right": right, "wrong": wrong, "cannot_tell": ct, "answered": answered,
            "accuracy": None if acc is None else round(acc, 3), "wilson": [round(lo, 3), round(wilson(right, answered)[1], 3)],
            "coverage": round(cov, 3), "cannot_tell_reasons": dict(reasons)}
    return {"n_words": n, "n_words_total": len(wd), "excluded_context_varies": len(wd) - n, "both_agree_word": both,
            "gate_pass": gate_ok(acc, lo, cov, n, min_words), "single_listener_word": single,
            "clip_level": {"clips": tot, "both_answered_and_agree": agree, "split": cl["split"], "silent": cl["silent"],
                           "accuracy_of_agreeing": None if agree == 0 else round(cl["right"] / agree, 3),
                           "wilson": [round(x, 3) for x in wilson(cl["right"], agree)], "coverage": 0.0 if tot == 0 else round(agree / tot, 3)},
            "per_voice": per_voice}


# ------------------------------------------------------------------ run
def load_run(path: Path = RUN) -> dict:
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def append_run(rec: dict, path: Path = RUN) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def plan_entries(items: dict) -> list[dict]:
    """(cell, word, condition) in a fixed order; loan_hard live-row words get fixed + unfixed."""
    out = []
    for cell in SOFT_CELLS + VOICE_CELLS:
        for it in items["cells"].get(cell, [])[: (None if cell == "loan_hard" else PER_RUN)]:
            conds = ["raw"] if cell != "loan_hard" else (["fixed", "unfixed"] if it.get("row") else ["live"])
            for cond in conds:
                tag = "#" + it["letters"] if cell.startswith("voice") else ""
                out.append({"id": f"{cell}|{it['word']}{tag}|{cond}", "cell": cell, "cond": cond, "item": it})
    return out


class DiskLow(RuntimeError):
    pass


def disk_guard(done_since: int, free_fn=free_gb) -> int:
    """Raise DiskLow when free space is below MIN_FREE_GB; check every DISK_EVERY renders (or at start with 0)."""
    if done_since == 0 or done_since >= DISK_EVERY:
        g = free_fn()
        if g < MIN_FREE_GB:
            raise DiskLow(f"free disk {g:.2f} GB < {MIN_FREE_GB} GB")
        return 0
    return done_since


def make_ctx(ear, tr, raw: bool):
    from tools.sk_diff import cache
    rec = Rec(ear)
    ear._truth = tr
    ctx = V.Ctx(truth=tr, trust=V.load_trust(), ear=rec, selftest_fn=lambda: {"ok": True},
                text_fn=(lambda s, ci, spell: s) if raw else V.default_text_fn)
    return ctx, rec


def run_verdict_entry(e: dict, ear, tr_nol, tr_nolg, verdict_fn=None, hide_fn=None) -> dict:
    """SOFT/VOICE cell entry through verdict.verdict (the same carriers, plan and listeners)."""
    it, cell, cond = e["item"], e["cell"], e["cond"]
    tr = tr_nol if cell == "hard_e" else tr_nolg
    ctx, rec = make_ctx(ear, tr, raw=(cond == "raw"))
    vf = verdict_fn or V.verdict
    hide = hide_fn or V.without_live_row
    import contextlib
    cm = hide(it["word"]) if cond == "unfixed" else contextlib.nullcontext()
    with cm:
        res = vf(it["word"], takes=TAKES, voices=VOICES, ctx=ctx)
    w = res["words"][0] if res["words"] else {"sites": [], "verdict": V.CANNOT_TELL, "reason": V.R_NO_TRUTH}
    cls = "VOICE" if cell.startswith("voice") else "SOFT"
    site = next((s for s in w["sites"] if s["class"] == cls and s["letters"] == it["letters"]), None)
    if site is None:
        return {"id": e["id"], "cell": cell, "cond": cond, "word": it["word"], "error": "site-not-in-truth",
                "class": cls, "clips": []}
    return {"id": e["id"], "cell": cell, "cond": cond, "word": it["word"], "class": cls, "letters": site["letters"],
            "site_status": site["status"], "verdict_py": {"verdict": site["verdict"], "reason": site["reason"],
                                                          "listeners": site["listeners"]},
            "clips": site_clips(rec.clips, cls, site["letters"], site["occ"])}


def carrier_flat(word: str, ph: list[str], ci: int) -> tuple[str, int, list[str], int]:
    """(sentence, word_index, flat phones of the sentence, offset of the word) for gold carrier `ci`."""
    from tools.sk_diff import calibrate as C, hear
    sent = gold.carrier_sentences(word)[ci]
    idx = V.CARRIER_SLOT[ci]
    toks = [m.group().lower() for m in hear.WORD_RE.finditer(sent)]
    flat, off = [], 0
    for i, t in enumerate(toks):
        if i == idx:
            off = len(flat)
            flat += ph
        else:
            flat += C.espeak_phones(t)
    return sent, idx, flat, off


def run_hard_y_entry(e: dict, ear) -> dict:
    """Calibration-level path (RealEar.decide_item): the site is given, not looked up in truth (it is no verdict site)."""
    from tools.sk_diff import cache
    it = e["item"]
    clips = []
    for ci in range(3):
        sent, idx, flat, off = carrier_flat(it["word"], it["phones"], ci)
        for v in VOICES:
            for t in range(TAKES):
                key = cache.key_of(ENGINE, v, "sk", sent, t, None)
                item = {"key": key, "sentence": sent, "word_index": idx, "word": it["word"], "voice": v, "take": t,
                        "text": sent, "class": "SOFT", "letters": it["letters"], "kind": it["kind"], "label": "hard",
                        "flat": flat, "site": [off + it["site"][0], off + it["site"][1]], "pair": None}
                got = ear.decide_item(item)
                clips.append({"voice": v, "take": t, "ci": ci, "rendered": got is not None, "expected": "hard",
                              "heard": {k: got.get(k) for k in ("phones", "probe")}})
    return {"id": e["id"], "cell": e["cell"], "cond": e["cond"], "word": it["word"], "class": "SOFT",
            "letters": it["letters"], "clips": clips}


def run_all(only=None, limit=None, log=print, free_fn=free_gb, ear=None, entries=None, runner=None) -> dict:
    items = json.loads(ITEMS.read_text(encoding="utf-8")) if entries is None else None
    plan = entries if entries is not None else plan_entries(items)
    if only:
        plan = [p for p in plan if p["cell"] in only]
    done = load_run()
    todo = [p for p in plan if p["id"] not in done]
    if limit:
        todo = todo[:limit]
    log(f"run: {len(plan)} entries, {len(done)} done, {len(todo)} to do; free {free_fn():.2f} GB")
    if runner is None:
        from tools.sk_diff import verdict as VV
        tr_nol, tr_nolg = make_truths()
        ctx0 = V.Ctx(truth=tr_nolg, trust=V.load_trust(), selftest_fn=lambda: {"ok": True}).real()
        ear = ctx0.ear

        def runner(e):
            if e["cell"] == "hard_y":
                return run_hard_y_entry(e, ear)
            return run_verdict_entry(e, ear, tr_nol, tr_nolg)
    since = 0
    t0 = time.time()
    status = "done"
    for i, e in enumerate(todo):
        try:
            since = disk_guard(0, free_fn)             # checked before EVERY entry
        except DiskLow as ex:
            log(f"STOP: {ex}")
            status = "disk-low"
            break
        rec = runner(e)
        append_run(rec)
        since += 18
        log(f"[{i + 1}/{len(todo)}] {e['id']} {rec.get('error') or ''} t={time.time() - t0:.0f}s free={free_fn():.1f}GB")
    return {"status": status, "done": len(load_run()), "planned": len(plan)}


# ------------------------------------------------------------------ report
def aggregate(run: dict, items: dict | None = None) -> dict:
    """Cell statistics from the run records (no listening)."""
    by = defaultdict(list)
    for r in run.values():
        by[(r["cell"], r["cond"])].append(r)
    cells = {}
    for (cell, cond), rows in sorted(by.items()):
        cls = "VOICE" if cell.startswith("voice") else "SOFT"
        good = [r for r in rows if not r.get("error")]
        s = cell_stats(good, LISTENERS[cls], 20 if cls == "VOICE" else 25)
        s["errors"] = len(rows) - len(good)
        cells[f"{cell}/{cond}"] = s
    app = [r for (cell, cond), rows in by.items() if cell == "loan_hard" and cond in ("fixed", "live")
           for r in rows if not r.get("error")]
    if app:
        cells["loan_hard/app_now"] = cell_stats(app, LISTENERS["SOFT"])
    return cells


def verdict_py_mismatch(run: dict) -> dict:
    """Does the recomputed word decision equal verdict.py's own site verdict on the same clips? (consistency check)"""
    n = bad = 0
    ex = []
    for r in run.values():
        vp = r.get("verdict_py")
        if not vp or not r.get("clips"):
            continue
        cls = r["class"]
        d = word_decision(r["clips"], LISTENERS[cls])
        n += 1
        if d["verdict"] != vp["verdict"]:
            bad += 1
            ex.append(r["id"])
    return {"checked": n, "mismatch": bad, "examples": ex[:5]}


def proposal(cells: dict) -> dict:
    """Per class: the held_out block and the rule the numbers support. Nothing is applied."""
    def row(k):
        c = cells.get(k)
        if not c:
            return None
        b = c["both_agree_word"]
        return {"n_words": c["n_words"], "accuracy": b["accuracy"], "wilson_low": b["wilson"][0],
                "coverage": b["coverage"], "gate_pass": c["gate_pass"], "right": b["right"], "wrong": b["wrong"],
                "cannot_tell": b["cannot_tell"]}
    soft = {k: row(f"{k}/raw") for k in ("soft_e", "hard_e", "soft_i", "hard_y")}
    soft["loan_hard_app_now"] = row("loan_hard/app_now")
    soft["loan_hard_fixed_only"] = row("loan_hard/fixed")
    soft["loan_hard_unfixed"] = row("loan_hard/unfixed")
    voice = {k: row(f"{k}/raw") for k in VOICE_CELLS}
    sg = {k: v["gate_pass"] for k, v in soft.items() if v and k not in ("loan_hard_unfixed", "loan_hard_fixed_only")}
    vg = {k: v["gate_pass"] for k, v in voice.items() if v}
    return {
        "SOFT": {"held_out": {"words_per_cell": soft, "voices": list(VOICES), "takes": TAKES,
                              "gate": {"accuracy": GATE_ACC, "wilson_low": GATE_LOW, "coverage": GATE_COV}},
                 "rule": ("both-agree" if sg and all(sg.values()) else
                          "both-agree restricted to cells that pass: " + ", ".join(k for k, v in sg.items() if v) +
                          "; CANNOT_TELL for: " + ", ".join(k for k, v in sg.items() if not v)),
                 "cells_pass": sg},
        "VOICE": {"held_out": {"words_per_pole": voice, "voices": list(VOICES), "takes": TAKES},
                  "rule": ("both-agree" if vg and all(vg.values()) else
                           "both-agree restricted to poles that pass: " + ", ".join(k for k, v in vg.items() if v) +
                           "; CANNOT_TELL for: " + ", ".join(k for k, v in vg.items() if not v)),
                  "cells_pass": vg},
        "applied": False}


def build_report(log=print) -> dict:
    run = load_run()
    items = json.loads(ITEMS.read_text(encoding="utf-8")) if ITEMS.exists() else {}
    cells = aggregate(run, items)
    doc = {"date": dt.date.today().isoformat(), "frozen": "thresholds, probe weights, trust table, canary untouched",
           "voices": list(VOICES), "takes": TAKES, "carriers": list(gold.CARRIERS), "n_records": len(run),
           "items_counts": items.get("counts"), "voice_g2p": items.get("voice_g2p"),
           "live_rows_not_loan_hard": items.get("live_rows_not_loan_hard"),
           "gate": {"accuracy": GATE_ACC, "wilson_low": GATE_LOW, "coverage": GATE_COV, "min_words": 25, "min_words_voice": 20},
           "verdict_py_consistency": verdict_py_mismatch(run), "cells": cells, "proposal": proposal(cells),
           "words": {k: [{"word": r["word"], **{kk: r.get(kk) for kk in ("verdict_py",)},
                          "decision": word_decision(r["clips"], LISTENERS[r["class"]])} for r in run.values()
                         if f"{r['cell']}/{r['cond']}" == k and r.get("clips")] for k in cells}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, c in cells.items():
        b = c["both_agree_word"]
        log(f"{k:24s} n={c['n_words']:3d} acc={b['accuracy']} wilson_low={b['wilson'][0]} cov={b['coverage']} "
            f"R/W/CT={b['right']}/{b['wrong']}/{b['cannot_tell']} gate={c['gate_pass']}")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.heldout")
    ap.add_argument("--build-items", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if a.build_items:
        build_items()
    if a.run:
        r = run_all(only=a.only, limit=a.limit)
        print(r)
        if r["status"] != "done":
            return 4
    if a.report:
        build_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
