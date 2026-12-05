"""Sweep the frequent loanwords for soft-for-hard readings and stage the fixes that measure well.

    python -m tools.sk_diff.sweep [--limit 200] [--search-cap 40] [--detect-only]

1. candidates  frequent lower-case words (top 30,000, 4-12 letters) that are loans (loan_score)
               and have a SOFT t/d/n site whose truth status is `auto` with value hard because the
               Czech table AND the loan rule agree (no user-report votes); not already a fix key.
2. detect      the live pipeline text, 3 words per carrier sentence (as calibrate.py does),
               voices F1 + M1, 2 takes; a word is FLAGGED when an auto-hard site is heard soft in
               the majority of its judged renders.
3. fix search  flagged words, most frequent first, at most --search-cap: only the proven letter
               levers at the flagged sites (y/ý before i/í, è before e) and an inner capital
               consonant; 12 renders each, the best one >= 0.8 goes to 30 renders. `pass` = >= 0.80
               of 30 renders with every flagged site hard AND no other site worse than raw.
4. stage       passes are ADDED to data/sk_fixes.supertonic.diff.staged.json (existing rows are
               kept); nothing else under data/ is written.

Engine, judge, truth and hearing are injectable; renders are sequential; both caches are reused.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold, loan  # noqa: E402

ENGINE = "supertonic"
VOICES = ("F1", "M1")
DETECT_TAKES = 2
FRAME = "{a}, {b}, {c}, to sú slová."          # as calibrate.FRAMES[0]; every slot is followed by a pause
DET_SLOTS = (0, 1, 2)
TOP_RANK = 30000
MIN_LEN, MAX_LEN = 4, 12
LIMIT, SEARCH_CAP = 200, 40
STAGE1_TAKES, STAGE2_TAKES = 2, 5             # x 3 carriers x 2 voices = 12 / 30 renders
PASS_FRAC = 0.80
MIN_N1, MIN_N2 = 8, 24                         # fewest successful renders that still count
TOL = 0.15                                     # unflagged sites may not get worse than raw by more
DATE = "2026-11-16"
SOURCE = "sk_diff.sweep"
FREQ = ROOT / "data" / "sources" / "sk_freq_2018.txt"
MAIN_FILE = ROOT / "data" / f"sk_fixes.{ENGINE}.json"
DIFF_FILE = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.json"
STAGED = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.staged.json"
OUT = ROOT / "docs" / "evidence" / "sk-diff-sweep.json"
VOWEL_LEVER = {"i": "y", "í": "ý", "e": "è"}


# --------------------------------------------------------------------------
# 1. candidates
# --------------------------------------------------------------------------
def load_freq_rows(path: Path | None = None, top: int = TOP_RANK) -> list[dict]:
    """[{word, count, rank}] for the first `top` lines of the frequency file (rank = line number)."""
    rows, seen = [], set()
    lines = Path(path or FREQ).read_text(encoding="utf-8").splitlines()
    for rank, line in enumerate(lines[:top], 1):
        p = line.split()
        if len(p) != 2 or p[0] in seen:
            continue
        seen.add(p[0])
        try:
            n = int(p[1])
        except ValueError:
            n = 0
        rows.append({"word": p[0], "count": n, "rank": rank})
    return rows


def fix_keys(*paths: Path) -> set[str]:
    out: set[str] = set()
    for p in paths:
        p = Path(p)
        if p.exists():
            out |= set(json.loads(p.read_text(encoding="utf-8")).get("words", {}))
    return out


def soft_sites(word: str, truth) -> list[dict]:
    """The SOFT t/d/n sites of a word from truth, in order; `auto_hard` = auto + hard by the Czech
    table AND the loan rule (families C and R)."""
    exp = truth.expected(word)
    out = []
    for s in exp["sites"]:
        if s["class"] != "SOFT":
            continue
        start = s["span"][0]
        fams = set(s.get("families") or [])
        out.append({"ordinal": len(out), "start": start, "letters": s["letters"],
                    "consonant": word[start], "vowel": word[start + 1:start + 2],
                    "status": s["status"], "agreed": s["agreed"], "families": sorted(fams),
                    "auto_hard": s["status"] == "auto" and s["agreed"] == "hard"
                    and {"C", "R"} <= fams})
    return out


def find_candidates(freq_rows, truth, *, fixed=frozenset(), gold_words=frozenset(), skip=frozenset(),
                    loan_fn=None, threshold: float = loan.THRESHOLD, limit: int = LIMIT,
                    min_len: int = MIN_LEN, max_len: int = MAX_LEN):
    """-> (first `limit` candidates by frequency, {qualified, skipped_*})."""
    loan_fn = loan_fn or loan.loan_score
    qualified, st = [], {"fixed": 0, "gold": 0, "staged": 0, "not_loan": 0, "no_auto_hard": 0}
    for r in freq_rows:
        w = r["word"]
        if not (min_len <= len(w) <= max_len) or not w.isalpha() or w != w.lower():
            continue
        if w in fixed:
            st["fixed"] += 1
            continue
        if w in gold_words:
            st["gold"] += 1
            continue
        if w in skip:
            st["staged"] += 1
            continue
        sc = loan_fn(w)
        if sc < threshold:
            st["not_loan"] += 1
            continue
        sites = soft_sites(w, truth)
        if not any(s["auto_hard"] for s in sites):
            st["no_auto_hard"] += 1
            continue
        qualified.append({**r, "loan_score": round(sc, 3), "sites": sites})
    st["qualified"] = len(qualified)
    return qualified[:limit], st


# --------------------------------------------------------------------------
# 2. detection
# --------------------------------------------------------------------------
def pack_sentences(words: list[str]) -> list[dict]:
    """3 words per carrier sentence; the last one is padded (pad slots are not scored)."""
    out = []
    for i in range(0, len(words), 3):
        trio = words[i:i + 3]
        real = len(trio)
        trio = trio + [words[0]] * (3 - real)
        s = FRAME.format(a=trio[0], b=trio[1], c=trio[2])
        out.append({"sentence": s[:1].upper() + s[1:], "words": trio, "real": real})
    return out


class LazyJudge:
    """The phoneme judge is loaded only when a render is not in the logits cache."""

    def __init__(self):
        self._j = None

    def logprobs(self, wav, sr):
        if self._j is None:
            from tools.sk_loop import judge as J
            self._j = J.Judge(threads=4)
        return self._j.logprobs(wav, sr)


def default_hear_fn():
    from tools.sk_diff import hear, labels
    vocab, th, tr = labels.load_vocab(), hear.load_thresholds(), hear.default_truth()

    def fn(logp, sentence, index):
        return hear.hear_word(logp, sentence, index, vocab=vocab, thresholds=th, truth=tr)
    return fn


def detect(cands: list[dict], *, engine=None, judge=None, hear_fn=None, cache_dir=None,
           voices=VOICES, takes: int = DETECT_TAKES, text_fn=None) -> tuple[dict, dict]:
    """-> ({word: {flagged, sites:[...], renders}}, {renders, failed})."""
    hear_fn = hear_fn or default_hear_fn()
    judge = judge or LazyJudge()
    text_fn = text_fn or cache.pipeline_text
    by_word = {c["word"]: c for c in cands}
    heard: dict[str, dict] = {w: {} for w in by_word}       # word -> ordinal -> {soft, hard}
    nrend = {w: 0 for w in by_word}
    renders = failed = 0
    for s in pack_sentences([c["word"] for c in cands]):
        final = text_fn(s["sentence"])
        for v in voices:
            for t in range(takes):
                renders += 1
                r = cache.render(ENGINE, v, "sk", final, t, None, engine=engine, cache_dir=cache_dir)
                if r is None:
                    failed += 1
                    continue
                key = cache.key_of(ENGINE, v, "sk", final, t, None)
                lp = cache.logits(judge, key, r[0], r[1], cache_dir=cache_dir)
                for slot, w in zip(DET_SLOTS[:s["real"]], s["words"][:s["real"]]):
                    res = sorted((x for x in hear_fn(lp, s["sentence"], slot) if x["class"] == "SOFT"),
                                 key=lambda x: x.get("index", 0))
                    nrend[w] += 1
                    for j, x in enumerate(res):
                        if x["heard"] in ("soft", "hard"):
                            heard[w].setdefault(j, {"soft": 0, "hard": 0})[x["heard"]] += 1
    out = {}
    for w, c in by_word.items():
        sites, flagged = [], []
        for s in c["sites"]:
            if not s["auto_hard"]:
                continue
            h = heard[w].get(s["ordinal"], {"soft": 0, "hard": 0})
            n = h["soft"] + h["hard"]
            frac = h["soft"] / n if n else None
            is_flag = n >= 2 and h["soft"] * 2 > n
            sites.append({"ordinal": s["ordinal"], "start": s["start"], "letters": s["letters"],
                          "soft": h["soft"], "hard": h["hard"], "soft_frac": frac, "flagged": is_flag})
            if is_flag:
                flagged.append(s["start"])
        out[w] = {"flagged": bool(flagged), "flagged_starts": flagged, "sites": sites,
                  "renders": nrend[w]}
    return out, {"renders": renders, "failed": failed}


# --------------------------------------------------------------------------
# 3. fix search
# --------------------------------------------------------------------------
def lever_spelling(word: str, starts: list[int]) -> str | None:
    """y/ý where the vowel after the flagged consonant is i/í, è where it is e; None if any site
    has another vowel (é)."""
    chars = list(word)
    for i in starts:
        rep = VOWEL_LEVER.get(word[i + 1:i + 2])
        if rep is None:
            return None
        chars[i + 1] = rep
    return "".join(chars)


def cap_spelling(word: str, starts: list[int]) -> str | None:
    """Inner capital at every flagged consonant; None when a site is the first letter."""
    if any(i == 0 for i in starts):
        return None
    chars = list(word)
    for i in starts:
        chars[i] = chars[i].upper()
    return "".join(chars)


def make_candidates(word: str, starts: list[int]) -> list[dict]:
    """Candidate 1 = the letter lever at every flagged site, candidate 2 = capitals; nothing more."""
    out, seen = [], {word}
    for label, fn in (("lever", lever_spelling), ("cap", cap_spelling)):
        sp = fn(word, starts)
        if sp and sp not in seen:
            seen.add(sp)
            out.append({"label": label, "spell": sp})
    return out


@contextlib.contextmanager
def registered_expect(F, word: str, expect):
    old = (F.EXPECT.get(word), F.ALL_EXPECT.get(word))
    F.EXPECT[word] = F.ALL_EXPECT[word] = tuple(expect)
    try:
        yield
    finally:
        for table, o in ((F.EXPECT, old[0]), (F.ALL_EXPECT, old[1])):
            if o is None:
                table.pop(word, None)
            else:
                table[word] = o


def expectation(F, cand: dict, flagged: list[int]) -> list[tuple[str, str]]:
    """(consonant, H|S) per fixsearch letter site: flagged -> H; others by truth when auto, else H."""
    by_start = {s["start"]: s for s in cand["sites"]}
    out = []
    for i, c, _v in F.sites(cand["word"]):
        s = by_start.get(i)
        want = "H"
        if i not in flagged and s and s["status"] == "auto" and s["agreed"] == "soft":
            want = "S"
        out.append((c, want))
    return out


def site_stats(rows: list[dict], flagged_pos: list[int], n_sites: int) -> dict:
    n = len(rows)
    right = sum(1 for r in rows if len(r["soft"]) >= n_sites and not any(r["soft"][p] for p in flagged_pos))
    soft = [(sum(1 for r in rows if len(r["soft"]) > i and r["soft"][i]) / n) if n else None
            for i in range(n_sites)]
    margin = [(sum(r["margins"][i] for r in rows if len(r["margins"]) > i) / n) if n else None
              for i in range(n_sites)]
    return {"n": n, "right": right, "right_frac": (right / n if n else None),
            "soft_frac": soft, "mean_margin": margin}


def not_worse(stat: dict, raw: dict | None, unflagged: list[dict], tol: float = TOL) -> tuple[bool, list]:
    """Unflagged sites against raw: [(position, want, raw soft, cand soft)] for those that got worse."""
    if not unflagged:
        return True, []
    if raw is None or not raw["n"]:
        return False, [{"error": "no raw measurement"}]
    bad = []
    for u in unflagged:
        a, b = raw["soft_frac"][u["pos"]], stat["soft_frac"][u["pos"]]
        if a is None or b is None:
            bad.append({**u, "raw": a, "cand": b})
            continue
        w = u["want"]
        worse = (b - a > tol) if w == "H" else (a - b > tol) if w == "S" else abs(b - a) > tol
        if worse:
            bad.append({**u, "raw": a, "cand": b})
    return not bad, bad


def search_word(word_cand: dict, flagged: list[int], search, F, *, check=None) -> dict:
    """Measure one flagged word. -> {candidates:[{label, spell, stage1, stage2?, ...}], best, status}."""
    word = word_cand["word"]
    sts = F.sites(word)
    starts = [i for i, _c, _v in sts]
    flagged_pos = [starts.index(i) for i in flagged]
    expect = expectation(F, word_cand, flagged)
    by_start = {s["start"]: s for s in word_cand["sites"]}
    def want_of(i):
        t = by_start.get(i)
        if t is None:
            return "H"                       # t/d/n before y: always hard
        return None if t["status"] != "auto" else "H" if t["agreed"] == "hard" else "S"
    unflagged = [{"pos": k, "start": i, "want": want_of(i)}
                 for k, i in enumerate(starts) if i not in flagged]
    cands = make_candidates(word, flagged)
    rec: dict = {"word": word, "flagged_starts": flagged, "unflagged": unflagged, "candidates": [],
                 "raw": None, "best": None, "status": "failed"}
    if not cands:
        rec["status"] = "no-candidates"
        return rec
    with registered_expect(F, word, expect):
        if check:
            check([word])
        valid = []
        s1 = gold.carrier_sentences(word)[1]
        for c in cands:
            ok, bad = search._validate(s1, c["spell"])
            if ok:
                valid.append(c)
            else:
                rec["candidates"].append({**c, "invalid": bad})
        if not valid:
            rec["status"] = "invalid"
            return rec
        res: dict = {}
        search._run_jobs(search._jobs(word, valid, STAGE1_TAKES), res)
        for c in valid:
            c["stage1"] = site_stats(res.get((word, c["label"]), []), flagged_pos, len(sts))
        valid.sort(key=lambda c: -(c["stage1"]["right_frac"] or 0))
        rec["candidates"] += valid
        best = valid[0]
        s1f = best["stage1"]["right_frac"]
        need_raw = bool(unflagged)
        if s1f is not None and s1f >= PASS_FRAC and best["stage1"]["n"] >= MIN_N1:
            res2: dict = {}
            search._run_jobs(search._jobs(word, [best], STAGE2_TAKES), res2)
            best["stage2"] = site_stats(res2.get((word, best["label"]), []), flagged_pos, len(sts))
            if need_raw:
                rr: dict = {}
                search._run_jobs(search._jobs(word, [{"label": "raw", "spell": word}], STAGE1_TAKES), rr)
                rec["raw"] = site_stats(rr.get((word, "raw"), []), flagged_pos, len(sts))
            st2 = best["stage2"]
            ok_w, worse = not_worse(st2, rec["raw"], unflagged)
            best["unflagged_worse"] = worse
            best["pass"] = bool(st2["right_frac"] is not None and st2["right_frac"] >= PASS_FRAC
                                and st2["n"] >= MIN_N2 and ok_w)
            rec["best"] = {"label": best["label"], "spell": best["spell"], "right_frac": st2["right_frac"],
                           "n": st2["n"], "pass": best["pass"]}
            rec["status"] = "pass" if best["pass"] else "failed"
        else:
            rec["best"] = {"label": best["label"], "spell": best["spell"], "right_frac": s1f,
                           "n": best["stage1"]["n"], "pass": False}
    return rec


# --------------------------------------------------------------------------
# 4. staging
# --------------------------------------------------------------------------
def read_rows(path: Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")).get("words", {}) if path.exists() else {}


def build_row(word: str, frm: str, rec: dict, A) -> dict:
    b = rec["best"]
    return {"from": frm, "say": b["spell"], "class": "SOFT_OVER", "lemma": word,
            "lever": A.lever_type(word, b["spell"]), "renders": b["n"],
            "right_frac": b["right_frac"], "source": SOURCE, "date": DATE}


def add_rows(path: Path, new: dict, gate_fn=None) -> int:
    """Add rows to the staged file, keeping every existing row (and the other top-level fields).
    The real staged file takes only rows the verdict gate lets through."""
    path = Path(path)
    from tools.sk_diff import verdict as V
    new, _refused = V.filter_rows(new, path, gate_fn)
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "version": 1, "engine": ENGINE, "words": {}}
    doc.setdefault("words", {})
    for k, r in new.items():
        doc["words"][k] = r
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(doc["words"])


def precheck_from(word: str, soften_from, others: dict) -> tuple[str | None, str]:
    """`from` = soften(word), identical across the three carriers; not used by another key."""
    frm, why = soften_from(word)
    if frm is None:
        return None, why
    owners = others.get(frm.lower(), set()) - {word}
    if owners:
        return None, f"`from` {frm!r} already used by {sorted(owners)}"
    return frm, ""


def run(*, freq_rows=None, truth=None, engine=None, judge=None, hear_fn=None, scorer_factory=None,
        check_positions=None, soften_from=None, cache_dir=None, voices=VOICES, limit=LIMIT,
        search_cap=SEARCH_CAP, detect_only=False, loan_fn=None, gold_words=None,
        main_path=MAIN_FILE, diff_path=DIFF_FILE, staged_path=STAGED, out_path=OUT, log=None,
        text_fn=None, guard_fn=None, gate_fn=None) -> dict:
    from tools.sk_diff import apply as A
    from tools.sk_diff import fixsearch as F
    t0 = time.time()
    log = log or (lambda m: None)
    if truth is None:
        from tools.sk_diff import hear
        truth = hear.default_truth()
    freq_rows = load_freq_rows() if freq_rows is None else freq_rows
    gold_words = set(gold.GOLD) if gold_words is None else set(gold_words)
    main_rows, diff_rows, staged_rows = read_rows(main_path), read_rows(diff_path), read_rows(staged_path)
    fixed = set(main_rows) | set(diff_rows)
    cands, cst = find_candidates(freq_rows, truth, fixed=fixed, gold_words=gold_words,
                                 skip=set(staged_rows) - fixed, loan_fn=loan_fn, limit=limit)
    log(f"candidates {len(cands)} of {cst['qualified']} qualified")
    det, dtot = detect(cands, engine=engine, judge=judge, hear_fn=hear_fn, cache_dir=cache_dir,
                       voices=voices, text_fn=text_fn)
    flagged = sorted((c for c in cands if det[c["word"]]["flagged"]), key=lambda c: c["rank"])
    log(f"flagged {len(flagged)}/{len(cands)}")
    out: dict = {"date": DATE, "limit": limit, "search_cap": search_cap, "voices": list(voices),
                 "candidate_stats": cst, "detect_only": detect_only,
                 "candidates": [{"word": c["word"], "rank": c["rank"], "count": c["count"],
                                 "loan_score": c["loan_score"], "sites": c["sites"],
                                 "detection": det[c["word"]]} for c in cands],
                 "detect_totals": dtot, "measurements": {}, "staged": [], "failed": [],
                 "not_searched": [], "rejected": []}
    rows_before = len(staged_rows)
    stats = {"renders": dtot["renders"], "failed": dtot["failed"]}
    if not detect_only and flagged:
        others: dict = {}
        for src in (main_rows, diff_rows, staged_rows):
            for k, r in src.items():
                others.setdefault(r["from"].lower(), set()).add(k)
        search = F.Search(voices=voices, engine=engine, scorer_factory=scorer_factory,
                          cache_dir=cache_dir, log=lambda m: None)
        if check_positions is None:
            def check_positions(words):
                F.check_positions(words, search.pool.queue[0])
        todo, froms = [], {}
        for c in flagged:
            frm, why = precheck_from(c["word"], soften_from or A.soften_from, others)
            if frm is None:
                out["rejected"].append({"word": c["word"], "reason": why})
            elif len(todo) >= search_cap:
                out["not_searched"].append(c["word"])
            else:
                todo.append(c)
                froms[c["word"]] = frm
        passed: dict[str, dict] = {}
        for c in todo:
            w = c["word"]
            try:
                rec = search_word(c, det[w]["flagged_starts"], search, F, check=check_positions)
            except F.PositionMismatch as e:
                out["rejected"].append({"word": w, "reason": f"position mismatch: {e}"})
                continue
            out["measurements"][w] = rec
            log(f"{w}: {rec['status']} {rec['best']}")
            if rec["status"] == "pass":
                passed[w] = build_row(w, froms[w], rec, A)
            else:
                out["failed"].append({"word": w, "status": rec["status"],
                                      "best": rec["best"]})
        if guard_fn is None:                     # a row is staged only if the side-effect guard passes it
            from tools.sk_diff import guard as G
            _renders = G.CacheRenders(engine=engine, cache_dir=cache_dir)
            guard_fn = lambda w, s: G.check(w, s, renders=_renders)           # noqa: E731
        for k in list(passed):
            g = guard_fn(k, passed[k]["say"])
            if g.get("verdict") != "pass":
                out["rejected"].append({"word": k, "reason": f"guard {g.get('verdict')}: {passed[k]['say']}"})
                del passed[k]
        ok, bad = A.split_collisions([{"key": k, "from": r["from"]} for k, r in passed.items()],
                                     main_rows, {**diff_rows, **staged_rows})
        out["rejected"] += [{"word": b["key"], "reason": b["reason"]} for b in bad]
        keep = {r["key"] for r in ok}
        new = {k: r for k, r in passed.items() if k in keep}
        from tools.sk_diff import verdict as V
        new, gated = V.filter_rows(new, staged_path, gate_fn)      # verdict gate (real gate unless injected)
        out["rejected"] += [{"word": g["word"], "reason": "verdict gate: " + "; ".join(g["reasons"])} for g in gated]
        out["staged"] = [{"word": k, "say": r["say"], "right_frac": r["right_frac"],
                          "lever": r["lever"], "rank": next(c["rank"] for c in cands if c["word"] == k)}
                         for k, r in new.items()]
        out["staged"].sort(key=lambda x: x["rank"])
        stats["renders"] += search.renders
        stats["failed"] += search.failed
        rows_after = add_rows(staged_path, new, gate_fn=lambda w, s: (True, [])) if new else rows_before   # already gated above
    else:
        rows_after = rows_before
        out["not_searched"] = [] if detect_only else [c["word"] for c in flagged]
    out.update(staged_rows_before=rows_before, staged_rows_after=rows_after, renders=stats,
               seconds=round(time.time() - t0))
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def summary(out: dict) -> list[str]:
    cst, ncand = out["candidate_stats"], len(out["candidates"])
    flagged = sum(1 for c in out["candidates"] if c["detection"]["flagged"])
    searched = len(out["measurements"])
    lines = [f"qualified {cst['qualified']} (cap {out['limit']}) -> candidates {ncand}; "
             f"flagged {flagged}/{ncand}",
             f"searched {searched}; staged {len(out['staged'])}; failed {len(out['failed'])}; "
             f"not searched {len(out['not_searched'])}; rejected {len(out['rejected'])}"
             + (" (detect-only)" if out["detect_only"] else ""),
             f"renders {out['renders']['renders']} failed {out['renders']['failed']}; "
             f"staged file rows {out['staged_rows_before']} -> {out['staged_rows_after']}; "
             f"{out['seconds']}s"]
    top = out["staged"][:10]
    if top:
        lines.append("most frequent staged (word->say fraction):")
        for i in range(0, len(top), 2):
            lines.append("  " + "; ".join(f"{x['word']}->{x['say']} {x['right_frac']:.2f}"
                                          for x in top[i:i + 2]))
    if out["failed"]:
        lines.append("failed: " + ", ".join(
            f"{f['word']}({'-' if not f['best'] or f['best']['right_frac'] is None else format(f['best']['right_frac'], '.2f')})"
            for f in out["failed"][:12]) + (" ..." if len(out["failed"]) > 12 else ""))
    return lines[:20]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.sweep")
    ap.add_argument("--limit", type=int, default=LIMIT)
    ap.add_argument("--search-cap", type=int, default=SEARCH_CAP)
    ap.add_argument("--detect-only", action="store_true")
    a = ap.parse_args(argv)
    factory = None
    if not a.detect_only:
        from tools.sk_diff import fixsearch as F
        factory = F.JudgeScorer
    out = run(limit=a.limit, search_cap=a.search_cap, detect_only=a.detect_only,
              scorer_factory=factory, log=lambda m: print(m, file=sys.stderr, flush=True))
    print("\n".join(summary(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
