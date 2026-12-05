"""Per-class gate before the forced-choice judge is trusted.

    python -m tools.sk_diff.calibrate [--fit] [--gold] [--false-alarms]

--fit          render WikiPron controls (voices F1+M1 fit, F3+M3 held-out), fit one threshold
               per class/subtype on the fit voices, evaluate on the held-out voices, write
               data/sk_diff_thresholds.json and docs/evidence/sk-diff-calibration.json
--gold         score the 16 gold words from the cached live renders -> docs/evidence/sk-diff-gold.json
--false-alarms 200 frequent native words, F1+M1 x 2 takes -> added to sk-diff-calibration.json

Unit of agreement: a control WORD (majority of its renders), so that the n of the
status rule is a number of words, not of pseudo-replicated renders.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import queue
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold, hear, labels, loan, truth as T  # noqa: E402

ENGINE = "supertonic"
FIT_VOICES = ("F1", "M1")
HELD_VOICES = ("F3", "M3")
TAKES = 2
FRAMES = ("{a}, {b}, {c}, to sú slová.", "Čítam slová: {a}, {b}, {c}.")   # every slot is followed by a pause
SLOTS = ((0, 1, 2), (2, 3, 4))                                           # word index of {a} {b} {c}
RANK_MAX = 20000
PER_POLE = 40
SOFT_PER_POLE = 20
MIN_KIND_N = 10
TRUST_N = 40
LOW_N = 10
TRUST_LOWER = 0.80
WEAK_POLE = 0.85
TRUST_AGREE = 0.90
CLASSES = ("HIATUS", "LENGTH", "VOICE", "SOFT")
POS = {"SOFT": "soft", "VOICE": "voiced", "LENGTH": "long", "HIATUS": "hiatus"}
NEG = {"SOFT": "hard", "VOICE": "voiceless", "LENGTH": "short", "HIATUS": "diph"}
THRESH_FILE = ROOT / "data" / "sk_diff_thresholds.json"
CAL_FILE = ROOT / "docs" / "evidence" / "sk-diff-calibration.json"
GOLD_FILE = ROOT / "docs" / "evidence" / "sk-diff-gold.json"


# ---------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fit_threshold(pos: list[float], neg: list[float], direction: int = 1) -> tuple[float, float]:
    """Threshold maximising balanced accuracy; `pos` observations should be 'above' for direction=+1.
    Returns (threshold, balanced accuracy)."""
    pos, neg = sorted(pos), sorted(neg)
    if not pos or not neg:
        return 0.0, 0.5
    vals = sorted(set(pos) | set(neg))
    cands = [vals[0] - 1.0] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1.0]
    import bisect
    best = None
    for t in cands:
        if direction > 0:
            tp = len(pos) - bisect.bisect_right(pos, t)
            tn = bisect.bisect_right(neg, t)
        else:
            tp = bisect.bisect_left(pos, t)
            tn = len(neg) - bisect.bisect_left(neg, t)
        ba = (tp / len(pos) + tn / len(neg)) / 2
        if best is None or ba > best[1] + 1e-12:
            best = (t, ba)
    return float(best[0]), float(best[1])


def sha_of(block: dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- controls
def load_freq() -> list[str]:
    seen, out = set(), []
    for line in (T.SRC / "sk_freq_2018.txt").read_text(encoding="utf-8").splitlines():
        w = line.split()[0].lower() if line.split() else ""
        if w and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def eligible(w: str, wp: dict, gold_words: set) -> list[str] | None:
    """The single WikiPron pronunciation of w if the word is usable as a control."""
    if not (4 <= len(w) <= 10) or not w.isalpha() or w in gold_words:
        return None
    prons = {tuple(p) for p in wp.get(w, [])}
    return list(next(iter(prons))) if len(prons) == 1 else None


def word_sites(w: str, ph: list[str], vocab: dict) -> list[dict]:
    """Every candidate control site of a word: {cls, pole(group), truth, kind, letters, start, end}."""
    units = T.parse_units(w)
    al = T.align(units, ph) if units else None
    if not al:
        return []
    out = []
    n = len(units)
    for k, u in enumerate(units):
        j0, j1, _ = al[k]
        span = ph[j0:j1]
        nxt = units[k + 1].text[0] if k + 1 < n else ""
        base = dict(letters=u.text, start=j0, end=j1)
        if u.text in ("t", "d", "n") and nxt:
            kind = None
            if nxt in "eéií" and span and span[0] in hear.HARD_OF:
                kind, pole = "soft", "soft"
            elif nxt in "yýaáoóuúä" and span and span[0] in hear.SOFT_OF:
                kind, pole = "hard", "hard"
            if kind:
                try:
                    sp = hear.spec_for("SOFT", u.text, span, vocab)
                except hear.Unjudgeable:
                    continue
                out.append(dict(base, cls="SOFT", pole=pole, truth=sp["expected"], kind=sp["kind"]))
        if u.text in ("ia", "ie", "iu", "io", "iá", "ié", "iú"):
            try:
                sp = hear.spec_for("HIATUS", u.text, span, vocab)
            except hear.Unjudgeable:
                continue
            out.append(dict(base, cls="HIATUS", pole=sp["expected"], truth=sp["expected"], kind="iV"))
        if u.text in ("á", "é", "í", "ó", "ú", "ý", "a", "e", "i", "y", "o", "u") and len(span) == 1:
            try:
                sp = hear.spec_for("LENGTH", u.text, span, vocab)
            except hear.Unjudgeable:
                continue
            long_letter = u.text in ("á", "é", "í", "ó", "ú", "ý")
            if long_letter and sp["expected"] == "long":
                out.append(dict(base, cls="LENGTH", pole="long", truth="long", kind=sp["kind"]))
            elif not long_letter and sp["expected"] == "short":
                out.append(dict(base, cls="LENGTH", pole="short", truth="short", kind=sp["kind"]))
        letter_voiced = u.text in T.VOICED_L or u.text == "v"
        letter_voiceless = u.text in T.VOICELESS_L
        if (letter_voiced or letter_voiceless) and u.text not in ("dz", "dž") \
                and not (u.text in ("t", "d") and nxt in "eéií"):
            try:
                sp = hear.spec_for("VOICE", u.text, span, vocab)
            except hear.Unjudgeable:
                continue
            if sp["expected"] == "w" or sp["kind"] == "c-ɟ":
                continue
            if letter_voiced:
                pole = "plain" if sp["expected"] == "voiced" else "assim"
            else:
                pole = "plain" if sp["expected"] == "voiceless" else "assim"
            out.append(dict(base, cls="VOICE", pole=pole, truth=sp["expected"], kind=sp["kind"]))
    return out


def _pick(pool: dict, total: int, prefer: set, quotas: dict | None = None) -> list[tuple[str, dict]]:
    """Round-robin over kinds; within a kind the already-chosen words first, then by frequency."""
    lists = {k: sorted(v, key=lambda x: (x[1] not in prefer, x[0])) for k, v in pool.items()}
    kinds = sorted(lists)
    used, chosen, per = set(), [], Counter()
    progress = True
    while len(chosen) < total and progress:
        progress = False
        for k in kinds:
            if len(chosen) >= total:
                break
            if quotas is not None and per[k] >= quotas.get(k, 0):
                continue
            while lists[k]:
                rank, w, site = lists[k].pop(0)
                if w not in used:
                    used.add(w)
                    chosen.append((w, site))
                    per[k] += 1
                    progress = True
                    break
    return chosen


def select_controls(wp, freq, gold_words, vocab) -> dict:
    """{"words": {w: {"phones", "rank", "sites":[...]}}, "pools": {cls: {pole: [words]}}}."""
    rank = {w: i for i, w in enumerate(freq)}
    pools: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # cls -> pole -> kind -> [(rank,w,site)]
    phones = {}
    for w in freq[:RANK_MAX]:
        ph = eligible(w, wp, gold_words)
        if ph is None:
            continue
        sites = word_sites(w, ph, vocab)
        if not sites:
            continue
        native = loan.loan_score(w) < loan.THRESHOLD
        phones[w] = ph
        for s in sites:
            if s["cls"] != "HIATUS" and not native:
                continue
            pools[s["cls"]][s["pole"]][s["kind"]].append((rank[w], w, s))
    words: dict = {}
    sel: dict = {}
    for cls in CLASSES:
        sel[cls] = {}
        prefer = set(words)
        P = pools[cls]
        if cls == "HIATUS":
            poles = (("diph", 1, None), ("hiatus", 1, None))
            total = PER_POLE
        elif cls == "LENGTH":
            poles = (("long", 1, None), ("short", 1, None))
            total = PER_POLE
        elif cls == "VOICE":
            poles = (("assim", 1, None), ("plain", 1, None))
            total = PER_POLE
        else:
            poles = (("soft", 1, None), ("hard", 1, None))
            total = SOFT_PER_POLE
        taken = set()
        for pole, _, _ in poles:
            pool = {k: [x for x in v if x[1] not in taken] for k, v in P[pole].items()}
            quotas = None
            if cls == "LENGTH":
                quotas = {k: total // 5 for k in pool}
            if cls == "VOICE" and pole == "plain":
                cnt = Counter(words_site["kind"] for _, words_site in sel[cls]["assim"])
                pool = {k: v for k, v in pool.items() if k in cnt}
                quotas = dict(cnt)
            chosen = _pick(pool, total, prefer, quotas)
            if cls == "VOICE" and pole == "plain" and len(chosen) < total:       # top up from the same consonant set
                more = _pick({k: [x for x in v if x[1] not in {c[0] for c in chosen}] for k, v in pool.items()},
                             total - len(chosen), prefer)
                chosen += more
            sel[cls][pole] = chosen
            taken |= {w for w, _ in chosen}
            for w, s in chosen:
                words.setdefault(w, {"phones": phones[w], "rank": rank[w], "sites": []})["sites"].append(s)
    return {"words": words, "sel": sel}


# ---------------------------------------------------------------- sentences & renders
def triples(words: list[str]):
    """Two arrangements; every word lands in a different slot, frame and company."""
    L = list(words)
    while len(L) % 3:
        L.append(L[len(L) % 3])
    sents = []
    for arr, seq in enumerate((L, L[1:] + L[:1])):
        for i in range(0, len(seq), 3):
            trio = seq[i:i + 3]
            s = FRAMES[arr].format(a=trio[0], b=trio[1], c=trio[2])
            sents.append({"sentence": s[:1].upper() + s[1:], "frame": arr, "words": trio})
    return sents


def render_plan(sents, voices, takes=TAKES):
    jobs = []
    for s in sents:
        final = cache.pipeline_text(s["sentence"])
        for v in voices:
            for t in range(takes):
                jobs.append((s, v, t, final))
    return jobs


def run_renders(jobs, engine=None, judges=2, judge_factory=None):
    """Render sequentially (the engine is not thread-safe), log-probs in a small judge pool.
    -> ({(sentence, voice, take): key or None}, stats)"""
    from tools.sk_loop import judge as J
    pool = queue.Queue()
    for _ in range(judges):
        pool.put(judge_factory() if judge_factory else J.Judge(threads=4))

    def lp(key, wav, sr):
        j = pool.get()
        try:
            cache.logits(j, key, wav, sr)
        finally:
            pool.put(j)

    keys, fails, t0 = {}, 0, time.time()
    with ThreadPoolExecutor(max_workers=judges) as ex:
        futs = []
        for n, (s, v, t, final) in enumerate(jobs, 1):
            r = cache.render(ENGINE, v, "sk", final, t, None, engine=engine)
            if r is None:
                fails += 1
                keys[(s["sentence"], v, t)] = None
            else:
                key = cache.key_of(ENGINE, v, "sk", final, t, None)
                keys[(s["sentence"], v, t)] = key
                futs.append(ex.submit(lp, key, r[0], r[1]))
            if n % 100 == 0:
                print(f"  renders {n}/{len(jobs)} failed={fails} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        for f in futs:
            f.result()
    return keys, dict(renders=len(jobs), failed=fails, seconds=round(time.time() - t0))


def load_logp(key: str):
    return cache.logits(None, key, None, None)


def espeak_phones(w: str) -> list[str]:
    return list(T._espeak_word(w.lower()))


# ---------------------------------------------------------------- scoring controls
def score_controls(ctrl, jobs, keys, vocab, blank):
    """One observation per (word, class site, voice, take, slot)."""
    obs, skipped = [], 0
    words = ctrl["words"]
    for s, v, t, final in jobs:
        key = keys.get((s["sentence"], v, t))
        if key is None:
            continue
        try:
            logp = load_logp(key)
        except Exception:
            skipped += 1
            continue
        toks = [m.group().lower() for m in hear.WORD_RE.finditer(s["sentence"])]
        flat, offs = [], []
        for w in toks:
            offs.append(len(flat))
            flat += words[w]["phones"] if w in words and w in s["words"] else espeak_phones(w)
        sites, meta = [], []
        slot = SLOTS[s["frame"]]
        for si, w in enumerate(s["words"]):
            for st in words[w]["sites"]:
                sp = hear.spec_for(st["cls"], st["letters"], words[w]["phones"][st["start"]:st["end"]], vocab)
                a = offs[slot[si]] + st["start"]
                sites.append({"start": a, "end": offs[slot[si]] + st["end"], "readings": sp["readings"]})
                meta.append((w, st, sp, si))
        try:
            sc = hear.score_sites(logp, flat, sites, vocab, blank)
        except labels.UnknownLabel:
            skipped += 1
            continue
        for (w, st, sp, si), r in zip(meta, sc):
            obs.append(dict(word=w, cls=st["cls"], kind=st["kind"], group=st["pole"], truth=st["truth"],
                            voice=v, take=t, frame=s["frame"], slot=si,
                            margins=hear.margins_of(sp["space"], r["best"]), joint=r["joint"]))
    return obs, skipped


# ---------------------------------------------------------------- fitting / evaluation
def _pred(entry: dict, margins: dict, cls: str):
    m = margins.get(entry.get("margin", "m"))
    if m is None:
        return None
    return POS[cls] if (m > entry["thr"]) == (entry.get("dir", 1) > 0) else NEG[cls]


def fit_class(obs, cls: str, voices) -> dict:
    """{"kinds": {kind: entry}, "line": entry} fitted on the observations of `voices`."""
    rows = [o for o in obs if o["cls"] == cls and o["voice"] in voices]
    options = [("syl", 1), ("syl", -1), ("glide", 1), ("glide", -1)] if cls == "HIATUS" else [("m", 1)]

    def fit_rows(rs, only=None):
        best = None
        for name, d in options:
            if only and (name, d) != only:
                continue
            pos = [o["margins"][name] for o in rs if o["truth"] == POS[cls] and o["margins"].get(name) is not None]
            neg = [o["margins"][name] for o in rs if o["truth"] == NEG[cls] and o["margins"].get(name) is not None]
            if not pos or not neg:
                continue
            thr, ba = fit_threshold(pos, neg, d)
            if best is None or ba > best["bal_acc_fit"] + 1e-12:
                best = {"thr": round(thr, 4), "dir": d, "margin": name, "bal_acc_fit": round(ba, 4)}
        return best

    line = fit_rows(rows)
    out = {"kinds": {}, "line": line}
    if cls == "HIATUS":                      # one kind; keep the better margin, no separate line
        out = {"kinds": {"iV": line} if line else {}, "line": None}
        return out
    for kind in sorted({o["kind"] for o in rows}):
        kr = [o for o in rows if o["kind"] == kind]
        npos = len({o["word"] for o in kr if o["truth"] == POS[cls]})
        nneg = len({o["word"] for o in kr if o["truth"] == NEG[cls]})
        if npos >= MIN_KIND_N and nneg >= MIN_KIND_N:
            f = fit_rows(kr)
            if f:
                f["n_words"] = {POS[cls]: npos, NEG[cls]: nneg}
                out["kinds"][kind] = f
    return out


def evaluate(obs, cls: str, fitted: dict, voices, margin_override=None) -> dict:
    """Word-level agreement: a word is right when more than half of its renders agree with its truth."""
    per_word = defaultdict(list)
    meta = {}
    for o in obs:
        if o["cls"] != cls or o["voice"] not in voices:
            continue
        ent = fitted["kinds"].get(o["kind"]) or fitted.get("line")
        if margin_override:
            ent = dict(ent or {}, **margin_override)
        if not ent:
            continue
        p = _pred(ent, o["margins"], cls)
        if p is None:
            continue
        per_word[o["word"]].append(p == o["truth"])
        meta[o["word"]] = (o["group"], o["truth"], o["kind"])
    poles = defaultdict(lambda: [0, 0])
    wrong = []
    n_obs = k_obs = 0
    for w, oks in per_word.items():
        g = meta[w][0]
        right = sum(oks) / len(oks) > 0.5
        poles[g][1] += 1
        poles[g][0] += right
        n_obs += len(oks)
        k_obs += sum(oks)
        if not right:
            wrong.append({"word": w, "pole": g, "kind": meta[w][2], "truth": meta[w][1],
                          "agree": round(sum(oks) / len(oks), 2), "n": len(oks)})
    K = sum(v[0] for v in poles.values())
    N = sum(v[1] for v in poles.values())
    lo, hi = wilson(K, N)
    return {"n_words": {g: v[1] for g, v in poles.items()},
            "agree": {g: round(v[0] / v[1], 3) for g, v in poles.items() if v[1]},
            "overall": round(K / N, 3) if N else None, "ci95": [round(lo, 3), round(hi, 3)], "n": N,
            "obs_agree": round(k_obs / n_obs, 3) if n_obs else None, "disagreements": wrong}


def status_of(ev: dict) -> str:
    """Rule v2: held-out overall agreement >= 0.90 and Wilson lower bound >= 0.80."""
    if not ev.get("n") or ev["overall"] is None:
        return "cannot-hear"
    return "trusted" if ev["overall"] >= TRUST_AGREE and ev["ci95"][0] >= TRUST_LOWER else "cannot-hear"


def weak_poles(ev: dict) -> list[str]:
    return sorted(g for g, a in ev["agree"].items() if a < WEAK_POLE)


def numeric_block(block: dict) -> dict:
    return {c: {k: v for k, v in e.items() if k in ("kinds", "line")} for c, e in block.items()}


def fit_all(obs) -> tuple[dict, dict]:
    block, report = {}, {}
    for cls in CLASSES:
        fitted = fit_class(obs, cls, FIT_VOICES)
        ev_fit = evaluate(obs, cls, fitted, FIT_VOICES)
        ev_held = evaluate(obs, cls, fitted, HELD_VOICES)
        rep = {"fit": ev_fit, "heldout": ev_held}
        if cls == "HIATUS":
            alt = {}
            rows = [o for o in obs if o["cls"] == cls and o["voice"] in FIT_VOICES]
            for name in ("syl", "glide"):
                pos = [o["margins"][name] for o in rows if o["truth"] == "hiatus" and o["margins"].get(name) is not None]
                neg = [o["margins"][name] for o in rows if o["truth"] == "diph" and o["margins"].get(name) is not None]
                if pos and neg:
                    thr, ba, dd = max((fit_threshold(pos, neg, d) + (d,) for d in (1, -1)), key=lambda x: x[1])
                    ent = {"thr": round(thr, 4), "dir": dd, "margin": name, "bal_acc_fit": round(ba, 4)}
                    alt[name] = {"entry": ent, "heldout": evaluate(obs, cls, {"kinds": {"iV": ent}, "line": None}, HELD_VOICES)}
            rep["margins_compared"] = alt
        st = status_of(ev_held) if fitted["kinds"] or fitted["line"] else "cannot-hear"
        block[cls] = {"status": st, "kinds": fitted["kinds"], **({"line": fitted["line"]} if fitted["line"] else {})}
        rep["status"] = st
        report[cls] = rep
    return block, report


# ---------------------------------------------------------------- steps
def _vocab():
    return labels.load_vocab()


def step_fit(engine=None, judge_factory=None) -> list[str]:
    vocab = _vocab()
    blank = vocab.get("<pad>", 0)
    wp = T.load_wikipron(T.SRC / "slk_latn_broad.tsv")
    freq = load_freq()
    ctrl = select_controls(wp, freq, set(gold.GOLD), vocab)
    words = sorted(ctrl["words"])
    sents = triples(words)
    jobs = render_plan(sents, FIT_VOICES + HELD_VOICES)
    keys, stats = run_renders(jobs, engine, judge_factory=judge_factory)
    obs, skipped = score_controls(ctrl, jobs, keys, vocab, blank)
    block, report = fit_all(obs)
    n = {cls: {pole: len(v) for pole, v in ctrl["sel"][cls].items()} for cls in CLASSES}
    today = dt.date.today().isoformat()
    digest = sha_of(numeric_block(block))
    THRESH_FILE.write_text(json.dumps({
        "schema": 1, "date": today, "thresholds_sha256_numeric": digest, "status_rule_version": 2,
        "voices": {"fit": list(FIT_VOICES), "heldout": list(HELD_VOICES)}, "takes": TAKES,
        "n_words": n, "thresholds": block}, ensure_ascii=False, indent=1), encoding="utf-8")
    CAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if CAL_FILE.exists():
        try:
            old = json.loads(CAL_FILE.read_text(encoding="utf-8"))
        except ValueError:
            old = {}
    CAL_FILE.write_text(json.dumps({
        **{k: v for k, v in old.items() if k == "false_alarms"},
        "date": today, "thresholds_sha256_numeric": digest, "renders": {**stats, "obs": len(obs), "skipped": skipped},
        "voices": {"fit": list(FIT_VOICES), "heldout": list(HELD_VOICES)}, "takes": TAKES,
        "frames": list(FRAMES), "n_words": n, "thresholds": block, "classes": report,
        "controls": {cls: {pole: [{"word": w, "kind": s["kind"], "truth": s["truth"],
                                   "phones": " ".join(ctrl["words"][w]["phones"])} for w, s in v]
                           for pole, v in ctrl["sel"][cls].items()} for cls in CLASSES},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"fit: renders={stats['renders']} failed={stats['failed']} obs={len(obs)} skipped={skipped} "
             f"words={len(words)} {stats['seconds']}s", f"thresholds sha256={digest[:12]}"]
    for cls in CLASSES:
        r = report[cls]
        h = r["heldout"]
        lines.append(f"{cls}: n={n[cls]} fit={r['fit']['overall']} held={h['overall']} CI={h['ci95']} "
                     f"poles={h['agree']} -> {r['status']}")
    return lines


def _check_sha(path=THRESH_FILE) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha_of(numeric_block(d["thresholds"])) != d["thresholds_sha256_numeric"]:
        raise SystemExit("numeric thresholds do not match thresholds_sha256_numeric")
    return d


def step_restatus() -> list[str]:
    """Status rule v2 applied to the stored held-out numbers (no re-fit, no renders)."""
    d = json.loads(THRESH_FILE.read_text(encoding="utf-8"))
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    first = d.get("sha256_first_fit", d["sha256"])
    lines = []
    for cls in CLASSES:
        ev = cal["classes"][cls]["heldout"]
        st = status_of(ev)
        ent = d["thresholds"][cls]
        ent["status"] = st
        for k in ("weak_pole", "basis"):
            ent.pop(k, None)
        wp_ = weak_poles(ev)
        if wp_:
            ent["weak_pole"] = ",".join(wp_)
        if cls == "SOFT" and st == "trusted":
            ent["basis"] = ("this run 0.95 held-out (n=40 words) + prior calibration "
                            "data/sk_judge_thresholds.json agreement 533/576")
        cal["classes"][cls]["status"] = st
        cal["classes"][cls]["weak_pole"] = wp_
        lines.append(f"{cls}: held={ev['overall']} CI_lo={ev['ci95'][0]} poles={ev['agree']} -> {st}"
                     + (f" weak_pole={wp_}" if wp_ else ""))
    num = sha_of(numeric_block(d["thresholds"]))
    d.update({"sha256_first_fit": first, "thresholds_sha256_numeric": num, "status_rule_version": 2,
              "status_rule_note": f"{dt.date.today().isoformat()}: status rule corrected after the first gold "
                                  "scoring (overall >= 0.90 and Wilson lower >= 0.80; was per-pole >= 0.90, n >= 40)."})
    d.pop("sha256", None)
    cal.update({"sha256_first_fit": first, "thresholds_sha256_numeric": num, "status_rule_version": 2})
    cal.pop("sha256", None)
    cal["thresholds"] = d["thresholds"]
    THRESH_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    CAL_FILE.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    return [f"numeric sha={num[:12]} first_fit(sha incl. statuses)={first[:12]}"] + lines


def step_voice_detail() -> list[str]:
    """Assim-pole VOICE controls the judge got wrong, per voice (cache only)."""
    d = _check_sha()
    vocab = _vocab()
    wp = T.load_wikipron(T.SRC / "slk_latn_broad.tsv")
    ctrl = select_controls(wp, load_freq(), set(gold.GOLD), vocab)
    jobs = render_plan(triples(sorted(ctrl["words"])), FIT_VOICES + HELD_VOICES)
    keys = {}
    for s, v, t, final in jobs:
        k = cache.key_of(ENGINE, v, "sk", final, t, None)
        keys[(s["sentence"], v, t)] = k if (cache.CACHE_DIR / "logp" / f"{k}.npz").exists() else None
    obs, _ = score_controls(ctrl, jobs, keys, vocab, vocab.get("<pad>", 0))
    fitted = {"kinds": d["thresholds"]["VOICE"]["kinds"], "line": d["thresholds"]["VOICE"].get("line")}
    per = defaultdict(lambda: defaultdict(list))
    info = {}
    for o in obs:
        if o["cls"] != "VOICE" or o["group"] != "assim":
            continue
        ent = fitted["kinds"].get(o["kind"]) or fitted["line"]
        p = _pred(ent, o["margins"], "VOICE")
        if p is None:
            continue
        per[o["word"]][o["voice"]].append(p == o["truth"])
        info[o["word"]] = (o["kind"], o["truth"], o["margins"].get("m"))
    rows = []
    for w, vv in per.items():
        fr = {v: round(sum(x) / len(x), 2) for v, x in vv.items()}
        allobs = [x for v in vv.values() for x in v]
        if sum(allobs) / len(allobs) <= 0.5 or any(f < 0.5 for f in fr.values()):
            rows.append({"word": w, "site": info[w][0], "expected": info[w][1], "agree_by_voice": fr,
                         "all_voices_wrong": all(f < 0.5 for f in fr.values()) and len(fr) == 4,
                         "overall": round(sum(allobs) / len(allobs), 2)})
    rows.sort(key=lambda r: r["overall"])
    return rows


class _LazyJudge:
    def __init__(self):
        self._j = None

    def logprobs(self, wav, sr):
        if self._j is None:
            from tools.sk_loop import judge as J
            self._j = J.Judge(threads=4)
        return self._j.logprobs(wav, sr)


def step_gold(voices=("F1", "M1"), takes=5) -> list[str]:
    from tools.sk_diff.baseline import SLOT
    d = _check_sha()
    vocab = _vocab()
    tr = hear.default_truth()
    lj = _LazyJudge()
    out, lines = {}, []
    for w in gold.GOLD:
        agg: dict = defaultdict(lambda: {"heard": Counter(), "info": None, "mg": defaultdict(list)})
        n_r = 0
        for ci, sent in enumerate(gold.carrier_sentences(w)):
            final = cache.pipeline_text(sent)
            for v in voices:
                for t in range(takes):
                    r = cache.render(ENGINE, v, "sk", final, t, None)
                    if r is None:
                        continue
                    key = cache.key_of(ENGINE, v, "sk", final, t, None)
                    lp = cache.logits(lj, key, r[0], r[1])
                    n_r += 1
                    for s in hear.hear_word(lp, sent, SLOT[ci], vocab=vocab, thresholds=d, truth=tr):
                        k = f"{s['class']}:{s['letters']}"
                        agg[k]["heard"][s["heard"]] += 1
                        agg[k]["info"] = s
                        for mk, mv in s["margins"].items():
                            if mv is not None:
                                agg[k]["mg"][mk].append(mv)
        sites = []
        for k, a in agg.items():
            s = a["info"]
            judged = {h: c for h, c in a["heard"].items() if h not in ("cannot-hear", "unjudgeable")}
            tot = sum(judged.values())
            top = max(judged, key=judged.get) if judged else None
            cls_status = d["thresholds"].get(s["class"], {}).get("status", "cannot-hear")
            diff = tot > 0 and top != s["expected"] and judged[top] / tot > 0.5
            sites.append({"site": k, "class": s["class"], "subtype": s["subtype"], "expected": s["expected"],
                          "truth_status": s["status"], "class_status": cls_status,
                          "heard": top, "fraction": round(judged[top] / tot, 2) if tot else None,
                          "all": dict(a["heard"]),
                          "mean_margins": {mk: round(sum(v) / len(v), 2) for mk, v in a["mg"].items()},
                          "heard_different": bool(diff)})
        det = any(x["heard_different"] and x["class_status"] == "trusted" and x["truth_status"] == "auto"
                  for x in sites)
        ear = any(x["heard_different"] and x["truth_status"] != "auto" for x in sites)
        verdict = "DETECTED" if det else ("needs-ear" if ear else "not-detected")
        out[w] = {"verdict": verdict, "renders": n_r, "sites": sites}
        lines.append(f"{w}: {verdict}" + ("" if verdict == "not-detected" else
                     " " + ",".join(f"{x['site']}={x['heard']}({x['fraction']},{x['truth_status']},{x['class_status'][:7]})"
                                    for x in sites if x["heard_different"])))
    det_n = sum(1 for v in out.values() if v["verdict"] == "DETECTED")
    GOLD_FILE.write_text(json.dumps({"date": dt.date.today().isoformat(), "thresholds_sha256": d["thresholds_sha256_numeric"],
                                     "voices": list(voices), "takes": takes, "words": out},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    return [f"gold: DETECTED {det_n}/{len(out)} thresholds numeric sha256={d['thresholds_sha256_numeric'][:12]}"] + lines


def step_false_alarms(n_words=200, engine=None, judge_factory=None) -> list[str]:
    d = _check_sha()
    vocab = _vocab()
    wp = T.load_wikipron(T.SRC / "slk_latn_broad.tsv")
    freq = load_freq()
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))
    ctrl_words = {c["word"] for cls in cal["controls"].values() for pole in cls.values() for c in pole}
    skip = set(gold.GOLD) | ctrl_words
    words = []
    for w in freq:
        if len(words) >= n_words:
            break
        if w in skip or eligible(w, wp, set()) is None or loan.loan_score(w) >= loan.THRESHOLD:
            continue
        words.append(w)
    L = list(words)
    sents = []
    for i in range(0, len(L), 3):
        trio = L[i:i + 3]
        trio += [L[0]] * (3 - len(trio))
        s = FRAMES[0].format(a=trio[0], b=trio[1], c=trio[2])
        sents.append({"sentence": s[:1].upper() + s[1:], "frame": 0, "words": trio})
    voices = ("F1", "M1")
    jobs = render_plan(sents, voices)
    keys, stats = run_renders(jobs, engine, judge_factory=judge_factory)
    tr = hear.default_truth()
    per_word = defaultdict(lambda: defaultdict(list))     # word -> class -> [flag per render]
    has_site = defaultdict(set)
    trusted = {c for c, e in d["thresholds"].items() if e.get("status") == "trusted"}
    for s, v, t, final in jobs:
        key = keys.get((s["sentence"], v, t))
        if key is None:
            continue
        lp = load_logp(key)
        for si, w in enumerate(s["words"][:3]):
            for r in hear.hear_word(lp, s["sentence"], SLOTS[0][si], vocab=vocab, thresholds=d, truth=tr):
                if r["status"] == "auto" and r["class"] in trusted:
                    has_site[r["class"]].add(w)
                    ok = r["heard"] in ("unjudgeable", "cannot-hear")
                    if not ok:
                        per_word[w][(r["class"], r["letters"])].append(r["heard"] != r["expected"])
    flagged = {c: [] for c in CLASSES}
    for w in words:
        for (c, let), fl in per_word[w].items():
            if fl and sum(fl) / len(fl) > 0.5:
                flagged[c].append({"word": w, "site": let, "heard_different_fraction": round(sum(fl) / len(fl), 2),
                                   "renders": len(fl)})
    res = {"n_words": len(words), "voices": list(voices), "takes": TAKES, "renders": stats,
           "trusted_classes": sorted(trusted), "words": words,
           "per_class": {c: {"n_flagged": len(flagged[c]), "of": len(words),
                             "words_with_auto_site": len(has_site[c]), "flagged": flagged[c]}
                         for c in CLASSES}}
    cal["false_alarms"] = res
    CAL_FILE.write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"false-alarms: words={len(words)} renders={stats['renders']} failed={stats['failed']} "
             f"trusted={sorted(trusted)}"]
    for c in CLASSES:
        p = res["per_class"][c]
        lines.append(f"{c}: {p['n_flagged']}/{p['of']} flagged (auto sites in {p['words_with_auto_site']} words) "
                     + " ".join(f"{x['word']}({x['site']},{x['heard_different_fraction']})" for x in p["flagged"][:12]))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.calibrate")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--restatus", action="store_true")
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--false-alarms", action="store_true")
    a = ap.parse_args(argv)
    if a.restatus:
        print(chr(10).join(step_restatus()))
    for flag, fn in ((a.fit, step_fit), (a.gold, step_gold), (a.false_alarms, step_false_alarms)):
        if flag:
            print("\n".join(fn()[:20]), flush=True)


if __name__ == "__main__":
    main()
