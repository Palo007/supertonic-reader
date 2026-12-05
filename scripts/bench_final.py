"""Confirmation + fine-tuning protocol for the free extractive lane.

1. CONFIRM: candidates are frozen BEFORE looking at the held-out set (tech_news_v2,
   tech_news_sk_v2); each is scored once on it, with paired bootstrap CIs.
2. TUNE: only then are weights fit on the pooled old + new articles with k-fold CV;
   the CV held-out score is what counts, never the fit score.

Objective = mean(all facts kept, facts without digits kept), mean over word budgets
15/25/35/50 %.  Run with PYTHONHASHSEED=0: sumy's LSA output depends on it.

    PYTHONHASHSEED=0 .venv/Scripts/python.exe scripts/bench_final.py --lang en
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

import bench_extractive as b

SETS = {"en": ("tech_news", "tech_news_v2"), "sk": ("tech_news_sk", "tech_news_sk_v2")}
LSA = "sumy.summarizers.lsa.LsaSummarizer"


def load(lang):
    b.set_lang(lang)
    out = {}
    for tag, folder in zip(("old", "new"), SETS[lang]):
        d = b.ROOT / folder
        out[tag] = [b.Article(p) for p in sorted(d.glob("*.txt")) if not p.name.startswith("README")] if d.exists() else []
    return out


def fuse(ms, k=10):
    def run(art, **_):
        sc = np.zeros(len(art.sents))
        for m in ms:
            for pos, i in enumerate(m(art)):
                sc[i] += 1.0 / (k + pos)
        return list(np.argsort(-sc, kind="stable"))
    return run


def per_article(arts, method):
    """array [article, metric(all, core, late, nodigit)] averaged over budgets, plus rankings."""
    rows = []
    for a in arts:
        rk = method(a)
        rows.append(np.mean([a.score(b.pick(a, rk, x)) for x in b.BUDGETS], axis=0))
    return np.array(rows)


def objective(rows):
    return (rows[:, 0] + rows[:, 3]) / 2


def ci(d, rng, n=4000):
    bt = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return np.percentile(bt, 2.5), np.percentile(bt, 97.5)


def confirm(lang, arts):
    print(f"\n=== CONFIRMATION on {len(arts)} held-out {lang} articles ({sum(len(a.facts) for a in arts)} facts) ===")
    cent = b.m_centroid(wc=0.5, wp=0, wt=0, wn=0.1, mmr=1.0)
    lsa = b.m_sumy(LSA)
    cands = {
        "RANDOM": None,
        "lead": b.m_lead,
        "LSA": lsa,
        "SumBasic": b.m_sumy("sumy.summarizers.sum_basic.SumBasicSummarizer"),
        "centroid (shipped)": cent,
        "fusion centroid+LSA": fuse([cent, lsa]),
    }
    rng = np.random.default_rng(7)
    res = {}
    for name, m in cands.items():
        if m is None:
            rr = np.random.default_rng(11)
            runs = [per_article(arts, lambda a: list(rr.permutation(len(a.sents)))) for _ in range(25)]
            res[name] = np.mean(runs, axis=0)
        else:
            res[name] = per_article(arts, m)
    print(f"{'method':24s} {'all':>6s} {'core':>6s} {'late':>6s} {'nodig':>6s} {'objective':>9s}")
    for n, r in res.items():
        print(f"{n:24s} {r[:,0].mean():6.1%} {r[:,1].mean():6.1%} {r[:,2].mean():6.1%} {r[:,3].mean():6.1%} {objective(r).mean():9.1%}")
    print("paired differences on the objective (95% bootstrap CI over articles):")
    for a_, b_ in (("centroid (shipped)", "LSA"), ("fusion centroid+LSA", "LSA"), ("fusion centroid+LSA", "centroid (shipped)"),
                   ("centroid (shipped)", "RANDOM"), ("LSA", "RANDOM")):
        d = objective(res[a_]) - objective(res[b_])
        lo, hi = ci(d, rng)
        print(f"  {a_} - {b_}: {d.mean():+.1%}  [{lo:+.1%}, {hi:+.1%}]  wins {int((d > 0).sum())}/{len(d)}")
    return res


def cv_tune(lang, pool, folds=5):
    print(f"\n=== TUNING on {len(pool)} pooled {lang} articles, {folds}-fold CV (objective = mean(all, no-digit)) ===")
    grid = dict(wc=(0.5,), wp=(0, 0.2), wt=(0,), wn=(0, 0.05, 0.1, 0.2), mmr=(0.5, 0.75, 1.0, 1.5), decay=(0.1,))
    combos = [dict(zip(grid, c)) for c in itertools.product(*grid.values())]
    # rank once per (combo, article); budgets are cheap
    cache = {i: per_article(pool, b.m_centroid(**kw)) for i, kw in enumerate(combos)}
    idx = np.arange(len(pool))
    rng = np.random.default_rng(5)
    rng.shuffle(idx)
    parts = np.array_split(idx, folds)
    held = []
    for f in range(folds):
        test = parts[f]
        train = np.concatenate([parts[g] for g in range(folds) if g != f])
        best = max(range(len(combos)), key=lambda i: objective(cache[i][train]).mean())
        held.append(objective(cache[best][test]))
        print(f"  fold {f}: picked {combos[best]}  fit {objective(cache[best][train]).mean():.1%} -> held-out {objective(cache[best][test]).mean():.1%}")
    allheld = np.concatenate(held)
    ship = next(i for i, kw in enumerate(combos) if kw["wn"] == 0.1 and kw["mmr"] == 1.0 and kw["wp"] == 0)
    print(f"  CV held-out (tuned per fold): {allheld.mean():.1%}   frozen shipped weights on same articles: {objective(cache[ship]).mean():.1%}")
    order = sorted(range(len(combos)), key=lambda i: -objective(cache[i]).mean())
    print("  top-5 on all pooled articles (optimistic):")
    for i in order[:5]:
        print(f"    {objective(cache[i]).mean():.1%} {combos[i]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "sk"], required=True)
    ap.add_argument("--skip-tune", action="store_true")
    a = ap.parse_args()
    sets = load(a.lang)
    if sets["new"]:
        confirm(a.lang, sets["new"])
    if not a.skip_tune:
        cv_tune(a.lang, sets["old"] + sets["new"])


if __name__ == "__main__":
    main()
