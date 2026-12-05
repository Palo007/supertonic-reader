"""Respelling search for the SOFT-for-HARD loanwords, scored by a pluggable judge.

    python -m tools.sk_diff.fixsearch [--words ...] [--out docs/evidence/sk-diff-fixsearch-soft.json]

For every reported word the search tries spellings that ask for a HARD n/t/d
before e/i (and keeps a wanted SOFT one soft). Phones and positions always come
from the ORIGINAL sentence (espeak); the audio comes from the candidate
sentence, so a respelling is judged against the original word's slots.

Stage 1 screens all candidates (2 takes x voices x 3 carriers); stage 2 gives the
best 3 (plus raw and live) 5 takes. Renders are sequential (the engine is not
thread-safe); scoring runs in a small pool, like baseline.py.
"""
from __future__ import annotations

import argparse
import itertools
import json
import queue
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold  # noqa: E402

ENGINE = "supertonic"
SLOT = (0, 3, 4)          # word index of the target in each carrier
VOICES = ("F1", "M1")
CAP = 12                  # candidates per word, raw first
PASS_FRAC = 0.80
MAX_E_DROP = 3.0          # nats the e-score may fall below raw (as verify_vowels.MAX_DROP)
STAGE1_TAKES, STAGE2_TAKES, TOP_N = 2, 5, 3

# wanted value (H hard / S soft) per judged t/d/n front position, in order
EXPECT: dict[str, tuple[tuple[str, str], ...]] = {
    "tunika": (("n", "H"),), "tunike": (("n", "H"),), "tunel": (("n", "H"),),
    "tunela": (("n", "H"),), "paniky": (("n", "H"),), "panike": (("n", "H"),),
    "nekropoly": (("n", "H"),), "kredencov": (("d", "H"),), "teurg": (("t", "H"),),
    "vtedy": (("t", "H"), ("d", "H")), "odvtedy": (("t", "H"), ("d", "H")),
    "podíde": (("d", "H"), ("d", "S")), "audienciu": (("d", "H"),),
}
GUARDS: dict[str, tuple[tuple[str, str], ...]] = {
    "beštie": (("t", "S"),), "zvláštne": (("n", "S"),), "diaľnicu": (("d", "S"), ("n", "S")),
}
ALL_EXPECT = {**EXPECT, **GUARDS}

SOFT_OF = {"t": "ť", "d": "ď", "n": "ň"}
FRONT_LETTERS = "eéiíyý"
BREAKS = ("'", "-", "·", "​")


class PositionMismatch(Exception):
    pass


# --------------------------------------------------------------------------
# candidate generators
# --------------------------------------------------------------------------
def sites(word: str) -> list[tuple[int, str, str]]:
    """(index, consonant, vowel) for every t/d/n followed by e/i/y, in order."""
    return [(i, c, word[i + 1]) for i, c in enumerate(word[:-1])
            if c in "tdn" and word[i + 1] in FRONT_LETTERS]


def site_options(c: str, v: str, want: str) -> list[tuple[str, str]]:
    """(label, two-character-or-longer replacement for c+v); raw first."""
    raw = [("raw", c + v)]
    if want == "S":
        return raw + [("soft", SOFT_OF[c] + v)]
    if v in "ií":
        return raw + [("y", c + {"i": "y", "í": "ý"}[v])]
    if v in "yý":
        return raw + [("D", c.upper() + v), ("h", c + "h" + v), ("'", c + "'" + v)]
    out = raw + [("è", c + "è"), ("ä", c + "ä"), ("h", c + "h" + v),
                 ("cap", c.upper() + v), ("dbl", c + c + v)]
    out += [(f"brk{ord(b):04x}", c + b + v) for b in BREAKS]
    return out


def candidates(word: str, cap: int = CAP) -> list[dict]:
    """[{label, spell}] raw first, at most `cap`; combines the per-site levers."""
    expect = EXPECT[word]
    st = sites(word)
    if len(st) != len(expect):
        raise PositionMismatch(f"{word}: {len(st)} letter sites vs {len(expect)} expected")
    dims = [site_options(c, v, e[1]) for (_, c, v), e in zip(st, expect)]
    fvar = any(c == "t" and i > 0 and word[i - 1] == "v" for i, c, _ in st)
    variants = [("", False), ("f", True)] if fvar else [("", False)]
    combos = []
    for vi, var in enumerate(variants):
        for choice in itertools.product(*[range(len(d)) for d in dims]):
            ranks = (vi,) + choice
            combos.append((sum(ranks), max(ranks), ranks, var, choice))
    combos.sort(key=lambda t: (t[0], t[1], t[2]))
    out, seen = [], set()
    for _, _, _, var, choice in combos:
        chars = list(word)
        if var[1]:
            for i, c, _ in st:
                if c == "t" and i > 0 and word[i - 1] == "v":
                    chars[i - 1] = "f"
        labs = []
        for (i, c, v), d, k in sorted(zip(st, dims, choice), key=lambda x: -x[0][0]):
            lab, rep = d[k]
            chars[i:i + 2] = list(rep)
            labs.append(lab)
        parts = ([var[0]] if var[1] else []) + [l for l in reversed(labs) if l != "raw"]
        spell = "".join(chars)
        if spell in seen:
            continue
        seen.add(spell)
        out.append({"label": "+".join(parts) if parts else "raw", "spell": spell})
        if len(out) >= cap:
            break
    return out


def replace_token(token: str, spell: str) -> str:
    """Swap the word inside `token`, keeping surrounding punctuation and capitalisation."""
    m = re.match(r"^(\W*)(.*?)(\W*)$", token, re.S)
    lead, mid, trail = m.groups()
    if mid[:1].isupper() and spell[:1].islower():
        spell = spell[:1].upper() + spell[1:]
    return lead + spell + trail


def engine_string(sentence: str, ci: int, spell: str | None) -> str:
    """pipeline_text(sentence) with the target token replaced; spell None = live."""
    base = cache.pipeline_text(sentence)
    if spell is None:
        return base
    parts = base.split()
    if len(parts) != len(sentence.split()):
        raise ValueError(f"word count changed: {sentence!r} -> {base!r}")
    parts[SLOT[ci]] = replace_token(parts[SLOT[ci]], spell)
    return " ".join(parts)


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def right(verdicts, expect) -> bool:
    return len(verdicts) == len(expect) and all(
        bool(s) == (e[1] == "S") for (s, _m), e in zip(verdicts, expect))


def is_pass(frac: float | None, e_mean, e_raw, max_drop: float = MAX_E_DROP) -> bool:
    vowel_ok = e_mean is None or e_raw is None or e_mean >= e_raw - max_drop
    return frac is not None and frac >= PASS_FRAC and vowel_ok


class JudgeScorer:
    """Default scorer: the old phoneme judge. Callable (logp, sentence, word, slot)."""

    def __init__(self, judge=None):
        from tools.sk_loop import judge as J
        self.J = J
        self.judge = judge or J.Judge(threads=4)
        self.th = J.thresholds()
        self._plan: dict = {}

    def _groups(self, sentence, word, slot):
        k = (sentence, word)
        if k not in self._plan:
            groups, pos = self.J.word_positions(sentence, word)
            pos = [p for p in pos if p.base in "tdn"]
            self._plan[k] = (groups, pos)
        return self._plan[k]

    def __call__(self, logp, sentence, word, slot):
        groups, pos = self._groups(sentence, word, slot)
        ms = [float(self.judge.margin(logp, groups, p)) for p in pos]
        return [(m > self.th[p.base], m) for m, p in zip(ms, pos)]

    def vowel(self, logp, sentence, word, slot):
        """e-score of the first e that follows a judged consonant (None if none)."""
        from tools.sk_loop import verify_vowels as V
        groups, pos = self._groups(sentence, word, slot)
        for p in pos:
            ph = groups[p.word]
            if p.phone + 1 < len(ph) and ph[p.phone + 1] in ("e", "eː", "ɛ"):
                nth = sum(x in ("e", "eː", "ɛ") for x in ph[:p.phone + 1])
                return V.e_score(self.judge, logp, groups, p.word, nth)
        return None


def check_positions(words, scorer: JudgeScorer) -> None:
    """The judged positions of the ORIGINAL word must equal the EXPECT table."""
    for w in words:
        for ci, sent in enumerate(gold.carrier_sentences(w)):
            groups, pos = scorer._groups(sent, w, SLOT[ci])
            got = [p.base for p in pos]
            want = [b for b, _ in ALL_EXPECT[w]]
            if got != want:
                raise PositionMismatch(f"{w} carrier {ci}: word_positions {got} vs EXPECT {want}")


# --------------------------------------------------------------------------
# the search
# --------------------------------------------------------------------------
def _stats(rows, expect):
    n = len(rows)
    nr = sum(r["right"] for r in rows)
    k = len(expect)
    softs = [sum(1 for r in rows if len(r["soft"]) > i and r["soft"][i]) / n if n else None
             for i in range(k)]
    mm = [sum(r["margins"][i] for r in rows if len(r["margins"]) > i) / n if n else None
          for i in range(k)]
    es = [r["e"] for r in rows if r.get("e") is not None]
    # distance past the wanted side: lower is better for H, higher for S
    dist = 0.0
    for i, (_b, w) in enumerate(expect):
        if mm[i] is not None:
            dist += mm[i] if w == "H" else -mm[i]
    by_voice = {}
    for v in sorted({r["voice"] for r in rows}):
        vr = [r for r in rows if r["voice"] == v]
        by_voice[v] = dict(
            n=len(vr),
            soft_frac=[sum(1 for r in vr if len(r["soft"]) > i and r["soft"][i]) / len(vr)
                       for i in range(k)],
            mean_margin=[sum(r["margins"][i] for r in vr if len(r["margins"]) > i) / len(vr)
                         for i in range(k)])
    return dict(n=n, right=nr, right_frac=(nr / n if n else None), soft_frac=softs,
                mean_margin=mm, e_mean=(sum(es) / len(es) if es else None),
                dist=dist, by_voice=by_voice)


def _order(c):
    s = c["stats"]
    return (-(s["right_frac"] if s["right_frac"] is not None else -1), s["dist"])


class Search:
    def __init__(self, voices=VOICES, engine=None, scorer_factory=None, judges=2,
                 cache_dir=None, log=None):
        self.voices, self.engine, self.cache_dir = list(voices), engine, cache_dir
        self.log = log or (lambda m: None)
        self.pool = queue.Queue()
        for _ in range(judges):
            self.pool.put(scorer_factory() if scorer_factory else JudgeScorer())
        self.judges = judges
        self.renders = 0
        self.failed = 0

    def _validate(self, sentence_ci1, spell):
        eng = self.engine or cache._default_engine()
        text = engine_string(sentence_ci1, 1, spell)
        ok, bad = eng.validate_text(text)
        return ok, list(bad)

    def _run_jobs(self, jobs, results):
        """jobs: (word, label, spell, ci, sentence, voice, take); results[(word,label)] -> rows."""
        def score(job, key, wav, sr):
            w, label, spell, ci, sent, voice, take = job
            sc = self.pool.get()
            try:
                lp = cache.logits(sc.judge, key, wav, sr, cache_dir=self.cache_dir)
                ver = sc(lp, sent, w, SLOT[ci])
                e = sc.vowel(lp, sent, w, SLOT[ci]) if hasattr(sc, "vowel") else None
            finally:
                self.pool.put(sc)
            return job, ver, e

        with ThreadPoolExecutor(max_workers=self.judges) as ex:
            futs = []
            for job in jobs:
                w, label, spell, ci, sent, voice, take = job
                text = engine_string(sent, ci, spell)
                r = cache.render(ENGINE, voice, "sk", text, take, None, engine=self.engine,
                                 cache_dir=self.cache_dir)
                self.renders += 1
                if r is None:
                    self.failed += 1
                    continue
                key = cache.key_of(ENGINE, voice, "sk", text, take, None)
                futs.append(ex.submit(score, job, key, r[0], r[1]))
            for f in futs:
                job, ver, e = f.result()
                w, label = job[0], job[1]
                results.setdefault((w, label), []).append(dict(
                    ci=job[3], voice=job[5], take=job[6], right=right(ver, ALL_EXPECT[w]),
                    soft=[bool(s) for s, _ in ver], margins=[m for _, m in ver], e=e))

    def _jobs(self, word, cands, takes):
        return [(word, c["label"], c["spell"], ci, sent, v, t)
                for c in cands
                for ci, sent in enumerate(gold.carrier_sentences(word))
                for v in self.voices for t in range(takes)]

    def run(self, words, extra=None, top_n=TOP_N):
        """extra: {word: [spelling, ...]} measures exactly those (plus raw, live)."""
        extra = extra or {}
        t0 = time.time()
        data = {}
        for w in words:
            expect = ALL_EXPECT[w]
            guard = w in GUARDS
            base = [{"label": "raw", "spell": w}, {"label": "live", "spell": None}]
            gen, invalid = [], []
            if w in extra:
                gen = [{"label": sp, "spell": sp} for sp in dict.fromkeys(extra[w])
                       if sp != w]
            elif not guard:
                gen = [c for c in candidates(w) if c["label"] != "raw"]
            s1 = gold.carrier_sentences(w)[1]
            valid = []
            for c in base + gen:
                ok, bad = self._validate(s1, c["spell"])
                if ok:
                    valid.append(c)
                else:
                    invalid.append({"label": c["label"], "spell": c["spell"], "bad": bad})
            res1 = {}
            if not guard or w in extra:
                self._run_jobs(self._jobs(w, valid, STAGE1_TAKES), res1)
            for c in valid:
                c["stage1"] = _stats(res1.get((w, c["label"]), []), expect)
            screened = sorted((c for c in valid if c["label"] not in ("raw", "live")),
                              key=lambda c: (-(c["stage1"]["right_frac"] or 0), c["stage1"]["dist"]))
            top = [c for c in screened][:top_n]
            final = [c for c in valid if c["label"] in ("raw", "live")] + top
            res2 = {}
            self._run_jobs(self._jobs(w, final, STAGE2_TAKES), res2)
            for c in final:
                c["stats"] = _stats(res2.get((w, c["label"]), []), expect)
            raw_e = next((c["stats"]["e_mean"] for c in final if c["label"] == "raw"), None)
            for c in final:
                c["pass"] = is_pass(c["stats"]["right_frac"], c["stats"]["e_mean"], raw_e)
            data[w] = dict(expect=[list(e) for e in expect], guard=guard, invalid=invalid,
                           screened=[{k: c[k] for k in ("label", "spell", "stage1")} for c in valid],
                           final=[{k: c[k] for k in ("label", "spell", "stats", "pass")} for c in final],
                           raw_e=raw_e)
            self.log(f"{w}: {len(valid)} valid, {len(invalid)} invalid, renders so far {self.renders}")
        return data, dict(renders=self.renders, failed=self.failed, seconds=time.time() - t0)


def summary(data, tot) -> list[str]:
    lines = []
    npass = 0
    for w, d in data.items():
        fin = d["final"]
        by = {c["label"]: c for c in fin}

        def f(c):
            s = c["stats"]
            return f"{s['right_frac']:.2f}" if s["right_frac"] is not None else "-"
        if d["guard"]:
            lines.append(f"{w} | guard | raw {f(by['raw'])} live {f(by['live'])}" if "raw" in by and "live" in by
                         else f"{w} | guard | n/a")
            continue
        rank = sorted(fin, key=_order)
        best = rank[0]
        run = next((c for c in rank[1:]), None)
        npass += bool(best["pass"])
        lines.append(f"{w} | {best['spell'] if best['spell'] else best['label']} ({best['label']}) | "
                     f"{f(best)} (n={best['stats']['n']}) | {'pass' if best['pass'] else 'fail'} | "
                     f"{(run['spell'] or run['label']) + ' ' + f(run) if run else '-'}")
    lines.append(f"passed {npass}/{sum(1 for d in data.values() if not d['guard'])} words; "
                 f"renders={tot['renders']} failed={tot['failed']} total={tot['seconds']:.0f}s")
    return lines


EXTRA_OUT = "docs/evidence/sk-diff-fixsearch-extra.json"
EXTRA_TOP = 6


def parse_candidates(items) -> dict[str, list[str]]:
    """['word=a,b,c', ...] -> {word: [a, b, c]}; repeats of a word are merged."""
    out: dict[str, list[str]] = {}
    for it in items or []:
        word, sep, rest = it.partition("=")
        word = word.strip()
        spells = [x.strip() for x in rest.split(",") if x.strip()]
        if not sep or not word or not spells:
            raise SystemExit(f"bad --candidates {it!r}: want word=spell1,spell2,...")
        if word not in ALL_EXPECT:
            raise SystemExit(f"unknown word in --candidates: {word}")
        out.setdefault(word, []).extend(spells)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", nargs="+", default=None)
    ap.add_argument("--candidates", action="append", default=[], metavar="WORD=S1,S2,...",
                    help="measure exactly these spellings (plus raw/live); repeatable")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    extra = parse_candidates(a.candidates)
    if a.words is None:
        a.words = list(extra) if extra else list(EXPECT) + list(GUARDS)
    if a.out is None:
        a.out = EXTRA_OUT if extra else "docs/evidence/sk-diff-fixsearch-soft.json"
    if extra and Path(a.out).name == "sk-diff-fixsearch-soft.json":
        raise SystemExit("--candidates never writes sk-diff-fixsearch-soft.json")
    bad = [w for w in a.words if w not in ALL_EXPECT]
    if bad:
        raise SystemExit(f"unknown words: {bad}")
    scorer = JudgeScorer()
    try:
        check_positions(a.words, scorer)
    except PositionMismatch as e:
        print(f"STOP position mismatch: {e}")
        raise SystemExit(2)
    s = Search(scorer_factory=lambda: JudgeScorer(), log=lambda m: print(m, file=sys.stderr, flush=True))
    data, tot = s.run(a.words, extra=extra, top_n=EXTRA_TOP if extra else TOP_N)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"voices": list(VOICES), "totals": tot, "words": data},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(summary(data, tot)))


if __name__ == "__main__":
    main()
