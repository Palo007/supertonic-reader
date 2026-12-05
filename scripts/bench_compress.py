"""Does deletion-only compression of the picked sentences keep more facts per word?

Ranking comes from the shipped centroid scorer. Compression only DELETES words
(rules below), so it cannot invent a fact. Under the same word budget, shorter
sentences let more sentences in. Each rule is ablated on its own.

    .venv/Scripts/python.exe scripts/bench_compress.py --lang en
"""
from __future__ import annotations

import argparse
import re

import numpy as np

import bench_extractive as b

VERBS = r"(?:said|says|told [A-Za-z ]{1,25}|added|noted|wrote|explained|stated|announced|argued|claimed|confirmed)"
NAME = r"(?:[A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*){0,4}|he|she|they|a spokesperson|the company|the spokesperson)"
MARK = r"(?:However|Meanwhile|Additionally|Moreover|Notably|Still|Indeed|Furthermore|In addition|That said|For its part|Of course)"

RULES = {
    "parentheses": [(re.compile(r"\s*\([^()]{0,120}\)"), "")],
    # ,"said Smith.  /  ," Smith said.  ->  ."
    "trailing attribution": [
        (re.compile(rf"([,.!?]?)(\s*[\"”])\s*(?:,\s*)?(?:{VERBS}\s+{NAME}|{NAME}\s+{VERBS})(?:\s+(?:in|on|during|at) [^.\"”]{{1,40}})?\s*\.$"), r".\2"),
        (re.compile(rf",\s*(?:{VERBS}\s+{NAME}|{NAME}\s+{VERBS})\s*\.$"), "."),
        (re.compile(r",\s*according to [^.,]{1,50}\.$"), "."),
    ],
    "discourse markers": [(re.compile(rf"^{MARK},\s+([a-z])"), lambda m: m.group(1).upper())],
    "leading according-to": [(re.compile(r"^According to [^,]{1,60},\s+([a-zA-Z])"), lambda m: m.group(1).upper())],
}


def compress(text: str, names) -> str:
    for n in names:
        for rx, rep in RULES[n]:
            text = rx.sub(rep, text)
    return re.sub(r"\s{2,}", " ", text).strip()


def pick_compressed(art, ranked, budget, names):
    """Fill the word budget (of the ORIGINAL article) with compressed sentences."""
    comp = {i: compress(art.sents[i], names) for i in ranked}
    cap, used, chosen = budget * art.nwords, 0, []
    for i in ranked:
        if used >= cap:
            break
        w = len(comp[i].split())
        if used + w > cap * 1.25 and chosen:
            continue
        chosen.append(i)
        used += w
    return " ".join(comp[i] for i in sorted(chosen)), sum(art.wc[i] for i in chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "sk"], default="en")
    a = ap.parse_args()
    folder = b.set_lang(a.lang)
    arts = [b.Article(p) for p in sorted(folder.glob("*.txt")) if p.name != "README.txt"]
    method = b.m_centroid(wc=0.5, wp=0, wt=0, wn=0.1, mmr=1.0)
    ranks = [method(x) for x in arts]
    configs = {"no compression": []}
    for n in RULES:
        configs[n] = [n]
    configs["all rules"] = list(RULES)
    configs["safe: parentheses + trailing attribution + markers"] = ["parentheses", "trailing attribution", "discourse markers"]
    print(f"{a.lang}: {len(arts)} articles, mean of budgets {b.BUDGETS}")
    print(f"{'config':58s} {'all':>6s} {'core':>6s} {'late':>6s} {'nodig':>6s} | words cut | facts lost")
    for name, names in configs.items():
        res, cut, lost = [], [], 0
        for x, rk in zip(arts, ranks):
            for bud in b.BUDGETS:
                summ, orig_words = pick_compressed(x, rk, bud, names)
                res.append(x.score(summ))
                cut.append(1 - len(summ.split()) / max(1, orig_words))
                # a fact is "lost" if the uncompressed text of the same sentences had it and the compressed one does not
                chosen = [i for i in range(len(x.sents)) if compress(x.sents[i], names) in summ]
                raw = " ".join(x.sents[i] for i in chosen)
                lost += sum(1 for f in x.facts if any(re.search(p, raw, re.I) for p in f["any"]) and not any(re.search(p, summ, re.I) for p in f["any"]))
        r = np.mean(res, axis=0)
        print(f"{name:58s} {r[0]:6.1%} {r[1]:6.1%} {r[2]:6.1%} {r[3]:6.1%} | {np.mean(cut):8.1%} | {lost}")


if __name__ == "__main__":
    main()
