"""Benchmark non-LLM extractive summarizers on tech news.

Score = share of "must-keep facts" (tests/fixtures/tech_news/*.facts.json) that
survive in a summary cut to a fixed WORD budget, so every method is judged at
the same length.  Tuned weights are cross-validated: fit on one half of the
articles, scored on the other half (and swapped), to expose overfitting.

    .venv/Scripts/python.exe scripts/bench_extractive.py [--budget 0.25]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sumy.nlp.stemmers import Stemmer
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.utils import get_stop_words

ROOT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
# Mirrors summarize.py: Slovak is tokenized as Czech, stemmed and stop-worded as Slovak.
LANGS = {"en": ("tech_news", "english", "english"), "sk": ("tech_news_sk", "czech", "slovak")}
STEM = Stemmer("english")
STOP = get_stop_words("english")
TOK = Tokenizer("english")
WORD = re.compile(r"[\w$%][\w.,'$%-]*")


LEMMA = False  # --lemma: simplemma lemmas in place of the Snowball stemmer


def set_lang(lang):
    global STEM, STOP, TOK
    folder, tok, nat = LANGS[lang]
    TOK, STEM, STOP = Tokenizer(tok), Stemmer(nat), get_stop_words(nat)
    if LEMMA:
        import simplemma
        code = {"en": "en", "sk": "sk"}[lang]
        STEM = lambda w, c=code: simplemma.lemmatize(w, lang=c)
    return ROOT / folder


class Article:
    def __init__(self, path: Path):
        raw = path.read_text(encoding="utf-8").strip()
        head, _, body = raw.partition("\n")
        self.name, self.title, self.body = path.stem, head.strip(), body.strip()
        self.facts = json.loads(path.with_suffix(".facts.json").read_text("utf-8"))["facts"]
        doc = PlaintextParser.from_string(self.body, TOK).document
        self.doc = doc
        self.sents = [str(s) for s in doc.sentences]
        self.nwords = sum(len(s.split()) for s in self.sents)
        self.terms = [self._terms(s) for s in self.sents]
        self.title_terms = self._terms(self.title)
        self.idf = self._idf()
        self.vec = [self._tfidf(t) for t in self.terms]
        self.tvec = self._tfidf(self.title_terms)
        self.numd = [len(re.findall(r"\d", s)) / max(1, len(s.split())) for s in self.sents]
        self.wc = [len(s.split()) for s in self.sents]

    @staticmethod
    def _terms(text):
        out = []
        for w in WORD.findall(text.lower()):
            w = w.strip(".,'-")
            if w and w not in STOP:
                out.append(STEM(w))
        return out

    def _idf(self):
        df = Counter(t for ts in self.terms for t in set(ts))
        n = len(self.terms)
        return {t: math.log((n + 1) / (c + 0.5)) + 1 for t, c in df.items()}

    def _tfidf(self, ts):
        c = Counter(ts)
        return {t: (1 + math.log(v)) * self.idf.get(t, 1.0) for t, v in c.items()}

    def score(self, summary):
        hit = lambda f: any(re.search(p, summary, re.I) for p in f["any"])
        allf = [hit(f) for f in self.facts]
        core = [hit(f) for f in self.facts if f.get("core")]
        late = [hit(f) for f in self.facts if f.get("pos") in ("mid", "late")]
        nodigit = [hit(f) for f in self.facts if not any(re.search(r"\d|\[0-9", p) for p in f["any"])]
        r = lambda x: sum(x) / len(x) if x else 0.0
        return r(allf), r(core), r(late), r(nodigit)


def cos(a, b):
    if not a or not b:
        return 0.0
    d = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return d / (na * nb) if na and nb else 0.0


def pick(art, ranked, budget):
    """Take sentences in rank order until the word budget is used; keep text order."""
    cap, used, chosen = budget * art.nwords, 0, []
    for i in ranked:
        if used >= cap:
            break
        if used + art.wc[i] > cap * 1.25 and chosen:
            continue
        chosen.append(i)
        used += art.wc[i]
    return " ".join(art.sents[i] for i in sorted(chosen))


# ---- methods: each returns a ranking (list of sentence indexes, best first) ----
def m_lead(art, **_):
    return list(range(len(art.sents)))


def m_edmundson():
    """Edmundson as summarize.py wires it: content words bonus, stop words stigma/null."""
    from sumy.summarizers.edmundson import EdmundsonSummarizer

    def run(art, **_):
        s = EdmundsonSummarizer(STEM)
        s.stop_words = STOP
        words = art.doc.words
        s.bonus_words = [w for w in words if w.lower() not in STOP] or words
        s.stigma_words, s.null_words = STOP, STOP
        ranked = []
        for k in range(1, len(art.sents) + 1):
            for x in s(art.doc, k):
                i = art.sents.index(str(x))
                if i not in ranked:
                    ranked.append(i)
            if sum(art.wc[i] for i in ranked) >= 0.6 * art.nwords:
                break
        return ranked

    return run


def m_sumy(cls_path, stem=True, stops=True, **kw):
    mod, name = cls_path.rsplit(".", 1)
    cls = getattr(__import__(mod, fromlist=[name]), name)

    def run(art, **_):
        s = cls(STEM) if stem else cls()
        if stops:
            s.stop_words = STOP
        saved = {k: getattr(cls, k) for k in kw}
        for k, v in kw.items():
            setattr(cls, k, v)  # sumy LSA reads these from the class, not the instance
        try:
            return _rank_sumy(s, art)
        finally:
            for k, v in saved.items():  # never leak a tuned class attribute into later rows
                setattr(cls, k, v)

    def _rank_sumy(s, art):
        n = len(art.sents)
        cap, ranked = 0.6 * art.nwords, []
        for k in range(1, n + 1):  # sumy returns top-k in text order: grow k, record new arrivals
            sel = [str(x) for x in s(art.doc, k)]
            new = [art.sents.index(x) for x in sel if art.sents.index(x) not in ranked]
            ranked += new
            if sum(art.wc[i] for i in ranked) >= cap:
                break
        return ranked

    return run


def m_centroid(wc=1.0, wp=0.5, wt=0.3, wn=0.2, mmr=0.0, decay=0.15, topk=0, minlen=0, **_):
    def run(art, **_):
        cen = Counter()
        for v in art.vec:
            cen.update(v)
        if topk:
            cen = dict(cen.most_common(topk))
        sc = []
        for i, v in enumerate(art.vec):
            s = wc * cos(v, cen) + wp * math.exp(-decay * i) + wt * cos(v, art.tvec) + wn * min(1, art.numd[i] * 8)
            if art.wc[i] < minlen:
                s -= 10
            sc.append(s)
        return greedy(art, sc, mmr)

    return run


def m_posrank(l1=-2.0, l2=1.0, beta=0.6, wp=0.0, mmr=0.0, **_):
    def run(art, **_):
        n = len(art.vec)
        e = np.array([[cos(art.vec[i], art.vec[j]) if i != j else 0 for j in range(n)] for i in range(n)])
        lo, hi = e.min(), e.max()
        e = np.clip((e - (lo + beta * (hi - lo))) / (hi - lo + 1e-9), 0, None)
        sc = [l1 * e[i, :i].sum() + l2 * e[i, i + 1:].sum() + wp * math.exp(-0.15 * i) for i in range(n)]
        return greedy(art, sc, mmr)

    return run


def greedy(art, sc, mmr):
    left, out = set(range(len(sc))), []
    while left:
        def val(i):
            pen = max((cos(art.vec[i], art.vec[j]) for j in out), default=0.0)
            return sc[i] - mmr * pen
        b = max(left, key=val)
        out.append(b)
        left.discard(b)
    return out


def evaluate(arts, method, budget):
    res = np.array([arts[k].score(pick(arts[k], method(arts[k]), budget)) for k in range(len(arts))])
    return res.mean(axis=0)  # all, core, mid/late


def tune(arts, budget, grid, builder, label):
    best = []
    for combo in itertools.product(*grid.values()):
        kw = dict(zip(grid, combo))
        r = evaluate(arts, builder(**kw), budget)
        best.append(((r[0] + r[3]) / 2, kw))  # mean of all facts and no-digit facts
    best.sort(key=lambda x: -x[0])
    return best


BUDGETS = (0.15, 0.25, 0.35, 0.5)


def prod_mode(arts, method, ratio):
    """How the app picks: the top max(3, int(ratio*n)) sentences, whatever their length."""
    got, words = [], []
    for a in arts:
        k = min(len(a.sents), max(3, int(len(a.sents) * ratio)))
        chosen = sorted(method(a)[:k])
        got.append(a.score(" ".join(a.sents[i] for i in chosen))[0])
        words.append(sum(a.wc[i] for i in chosen) / a.nwords)
    return np.array([np.mean(got), np.mean(words)])
EXTRA = None
EMB = None


def avg(arts, m):
    return np.array([evaluate(arts, m, b) for b in BUDGETS]).mean(axis=0)


def run_lang(lang, quick):
    folder = set_lang(lang)
    arts = [Article(p) for p in sorted(folder.glob("*.txt")) if p.name != "README.txt"]
    nf = sum(len(x.facts) for x in arts)
    print(f"\n===== {lang}: {len(arts)} articles, {nf} facts; mean of budgets 15/25/35/50 % of words =====")
    LSA = "sumy.summarizers.lsa.LsaSummarizer"
    parts = {
        "sumbasic": m_sumy("sumy.summarizers.sum_basic.SumBasicSummarizer"),
        "lexrank": m_sumy("sumy.summarizers.lex_rank.LexRankSummarizer"),
        "luhn": m_sumy("sumy.summarizers.luhn.LuhnSummarizer"),
        "posrank": m_posrank(mmr=0.5),
    }

    def fuse(names):
        def run(art, **_):
            sc = np.zeros(len(art.sents))
            for n in names:
                for pos, i in enumerate(parts[n](art)):
                    sc[i] += 1.0 / (10 + pos)
            return list(np.argsort(-sc, kind="stable"))
        return run

    methods = {
        "lead (first sentences)": m_lead,
        "sumy LSA (old default)": m_sumy(LSA),
        "sumy LSA, no stemmer": m_sumy(LSA, stem=False),
        "sumy LSA, 5% dims": m_sumy(LSA, REDUCTION_RATIO=0.05, MIN_DIMENSIONS=1),
        "sumy LexRank": parts["lexrank"],
        "sumy TextRank": m_sumy("sumy.summarizers.text_rank.TextRankSummarizer"),
        "sumy Luhn": parts["luhn"],
        "sumy Edmundson": m_edmundson(),
        "sumy SumBasic (new default)": parts["sumbasic"],
        "sumy KL-Sum": m_sumy("sumy.summarizers.kl.KLSummarizer"),
        "sumy Reduction": m_sumy("sumy.summarizers.reduction.ReductionSummarizer"),
        "own: centroid (default wts)": m_centroid(),
        "own: centroid (shipped wts)": m_centroid(wc=0.5, wp=0.1, wt=0, wn=0.05, mmr=1.0, decay=0.1),
        "own: position-biased rank": parts["posrank"],
        "own: fuse sumbasic+posrank": fuse(["sumbasic", "posrank"]),
        "own: fuse all 4": fuse(list(parts)),
    }
    if lang == "en" and EXTRA:  # rankings from pytextrank, computed in a separate venv
        ex = json.loads(Path(EXTRA).read_text(encoding="utf-8"))
        for kind, label in (("textrank", "pytextrank (spaCy)"), ("positionrank", "pytextrank PositionRank")):
            methods[label] = (lambda k: lambda art, **_: ex[k][art.name])(kind)
    if EMB:  # sentence-embedding rankings computed in a separate venv: {lang: {label: {article: ranking}}}
        for label, per_art in json.loads(Path(EMB).read_text(encoding="utf-8")).get(lang, {}).items():
            methods["emb: " + label] = (lambda d: lambda art, **_: d[art.name])(per_art)
    rows = {}
    rng0 = np.random.default_rng(1)

    def m_random(art, **_):
        return list(rng0.permutation(len(art.sents)))

    methods["RANDOM (mean of 25 draws)"] = m_random
    print(f"{'method':30s} {'all':>7s} {'core':>7s} {'mid/late':>9s} {'no-digit':>9s} | production mode: facts kept / words kept")
    for name, m in methods.items():
        reps = 25 if name.startswith("RANDOM") else 1
        r = np.mean([avg(arts, m) for _ in range(reps)], axis=0)
        rows[name] = r
        pm = np.mean([prod_mode(arts, m, ratio) for _ in range(reps) for ratio in (0.2, 0.3)], axis=0)
        print(f"{name:30s} {r[0]:7.1%} {r[1]:7.1%} {r[2]:9.1%} {r[3]:9.1%} | {pm[0]:6.1%} / {pm[1]:5.1%}")
    # noise estimate: bootstrap over articles for SumBasic minus old LSA
    rng = np.random.default_rng(0)
    per = {k: np.array([[arts[i].score(pick(arts[i], methods[k](arts[i]), b))[0] for b in BUDGETS] for i in range(len(arts))]).mean(axis=1)
           for k in ("sumy SumBasic (new default)", "sumy LSA (old default)")}
    d = per["sumy SumBasic (new default)"] - per["sumy LSA (old default)"]
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"SumBasic - LSA, all-facts: {d.mean():+.1%}  95% CI [{np.percentile(boots, 2.5):+.1%}, {np.percentile(boots, 97.5):+.1%}]")
    if quick:
        return
    g_cent = dict(wc=(0.5, 1.0), wp=(0, 0.5, 1.0, 2.0), wt=(0, 0.5, 1.0), wn=(0, 0.1, 0.3), mmr=(0, 0.5, 1.0), decay=(0.1, 0.25))
    g_pos = dict(l1=(-2, -1, 0, 1), l2=(1,), beta=(0.2, 0.6), wp=(0, 0.5, 1.0), mmr=(0, 0.5))
    even, odd = arts[0::2], arts[1::2]
    print("cross-validated tuning (fit on one half, score on the other, budget 25%):")
    for label, grid, builder in (("centroid", g_cent, m_centroid), ("posrank", g_pos, m_posrank)):
        for fit, test in ((even, odd), (odd, even)):
            top = tune(fit, 0.25, grid, builder, label)[0]
            r = evaluate(test, builder(**top[1]), 0.25)
            print(f"  {label}: fit {top[0]:.1%} -> held-out {r[0]:.1%} {top[1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "sk", "both"], default="both")
    ap.add_argument("--extra", help="JSON of pytextrank rankings (English only)")
    ap.add_argument("--emb", help="JSON of sentence-embedding rankings, from the separate embedding venv")
    ap.add_argument("--lemma", action="store_true", help="simplemma lemmas instead of Snowball stems")
    ap.add_argument("--quick", action="store_true", help="skip the weight-tuning grids")
    a = ap.parse_args()
    global EXTRA, EMB, LEMMA
    EXTRA, EMB, LEMMA = a.extra, a.emb, a.lemma
    for lang in (("en", "sk") if a.lang == "both" else (a.lang,)):
        run_lang(lang, a.quick)


if __name__ == "__main__":
    main()
