"""Baseline: what the OLD judge says about the 16 gold words, per voice/take/carrier.

    python -m tools.sk_diff.baseline [--voices F1 M1] [--takes 5] [--words ...] [--out ...]
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold  # noqa: E402
from tools.sk_loop import judge as J  # noqa: E402

ENGINE = "supertonic"
SLOT = (0, 3, 4)   # word index of the target in each carrier


def plan(words, voices, takes, condition="live"):
    jobs = []
    for w in words:
        for ci, sent in enumerate(gold.carrier_sentences(w)):
            final = cache.CONDITIONS[condition](sent)
            same = condition == "dict" and final == cache.pipeline_text(sent)
            ws = J.words(final)
            if len(ws) != len(J.words(sent)):
                continue   # a rewrite that changes the word count breaks the slot index
            sent_as = ws[SLOT[ci]].lower()
            groups = J.phones(final)
            pos = [p for p in J.positions(groups) if p.word == SLOT[ci] and p.base in "tdn"]
            jobs.append(dict(word=w, ci=ci, final=final, sent_as=sent_as, same=same,
                             phones=groups[SLOT[ci]], pos=pos, groups=groups))
    return jobs


def run(words, voices, takes, judges=2, engine=None, judge_factory=None, condition="live"):
    jobs = plan(words, voices, takes, condition)
    th = J.thresholds()
    pool_j = queue.Queue()
    for _ in range(judges):
        pool_j.put(judge_factory() if judge_factory else J.Judge(threads=4))

    rows, fails = [], 0
    lock = threading.Lock()

    def score(job, voice, take, key, wav, sr):
        j = pool_j.get()
        try:
            lp = cache.logits(j, key, wav, sr)
            ms = [j.margin(lp, job["groups"], p) for p in job["pos"]]
        finally:
            pool_j.put(j)
        with lock:
            rows.append(dict(word=job["word"], ci=job["ci"], voice=voice, take=take, margins=ms))

    t0 = time.time()
    renders = 0
    with ThreadPoolExecutor(max_workers=judges) as ex:
        futs = []
        for job in jobs:
            if job["same"]:
                continue
            for voice in voices:
                for take in range(takes):
                    r = cache.render(ENGINE, voice, "sk", job["final"], take, None, engine=engine)
                    renders += 1
                    if r is None:
                        fails += 1
                        continue
                    key = cache.key_of(ENGINE, voice, "sk", job["final"], take, None)
                    futs.append(ex.submit(score, job, voice, take, key, r[0], r[1]))
        for f in futs:
            f.result()
    elapsed = time.time() - t0

    agg = {}
    for w in words:
        allj = [j for j in jobs if j["word"] == w]
        wj = [j for j in allj if not j["same"]]
        if allj and not wj:
            agg[w] = {"hypotheses": list(gold.GOLD.get(w, ())), "same_as_live": True}
            continue
        byci = {j["ci"]: j for j in wj}
        entry = {"hypotheses": list(gold.GOLD.get(w, ())),
                 "sent_as": sorted({j["sent_as"] for j in wj}),
                 "espeak_phones": [" ".join(j["phones"]) for j in wj][:1],
                 "positions": []}
        base_job = max(wj, key=lambda j: len(j["pos"])) if wj else None
        if not base_job or not base_job["pos"]:
            entry["no_position"] = True
            agg[w] = entry
            continue
        for k, p in enumerate(base_job["pos"]):
            ms = [r["margins"][k] for r in rows
                  if r["word"] == w and len(r["margins"]) > k and len(byci[r["ci"]]["pos"]) == len(base_job["pos"])]
            soft = [m > th[p.base] for m in ms]
            frac = sum(soft) / len(soft) if soft else None
            entry["positions"].append(dict(
                base=p.base, n=len(ms), frac_soft=frac,
                mean_margin=(sum(ms) / len(ms)) if ms else None,
                threshold=th[p.base], espeak_soft=p.espeak_soft,
                old_judge_flags=(frac is not None and (frac > 0.5) != p.espeak_soft)))
        agg[w] = entry
    return agg, dict(renders=renders, failed=fails, seconds=elapsed,
                     sec_per_render=elapsed / max(1, renders)), rows


def summary(agg, tot):
    lines = []
    for w, e in agg.items():
        if e.get("same_as_live"):
            lines.append(f"{w} same_as_live")
            continue
        sa = "/".join(e["sent_as"])
        if e.get("no_position"):
            lines.append(f"{w} sent={sa} no_position")
            continue
        ps = " ".join(f"{p['base']}:{p['frac_soft']:.2f}/{'S' if p['espeak_soft'] else 'H'}"
                      for p in e["positions"] if p["frac_soft"] is not None)
        flag = "FLAG" if any(p["old_judge_flags"] for p in e["positions"]) else "ok"
        lines.append(f"{w} sent={sa} {ps} {flag}")
    lines.append(f"renders={tot['renders']} failed={tot['failed']} "
                 f"s/render={tot['sec_per_render']:.2f} total={tot['seconds']:.0f}s")
    return lines


def _fmt(e, with_sent=True):
    if e is None:
        return "-"
    if e.get("same_as_live"):
        return "=live"
    if e.get("no_position"):
        return "nopos"
    ps = " ".join(f"{p['base']}:{p['frac_soft']:.2f}" for p in e["positions"] if p["frac_soft"] is not None)
    return (("/".join(e["sent_as"]) + " ") if with_sent else "") + ps


def compare(base="docs/evidence/sk-diff-baseline"):
    d = {}
    for c, suffix in (("live", ""), ("raw", "-raw"), ("dict", "-dict")):
        try:
            d[c] = json.loads((ROOT / f"{base}{suffix}.json").read_text(encoding="utf-8"))["words"]
        except OSError:
            d[c] = {}
    out = []
    for w in d["live"]:
        out.append(f"{w} | live {_fmt(d['live'].get(w))} | raw {_fmt(d['raw'].get(w), False)} "
                   f"| dict {_fmt(d['dict'].get(w))}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", nargs="+", default=["F1", "M1"])
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--words", nargs="+", default=list(gold.GOLD))
    ap.add_argument("--condition", choices=list(cache.CONDITIONS), default="live")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.compare:
        print(chr(10).join(compare()))
        return
    suffix = "" if a.condition == "live" else f"-{a.condition}"
    a.out = a.out or f"docs/evidence/sk-diff-baseline{suffix}.json"
    agg, tot, rows = run(a.words, a.voices, a.takes, condition=a.condition)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"condition": a.condition, "voices": a.voices, "takes": a.takes, "totals": tot,
                               "words": agg, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("\n".join(summary(agg, tot)))


if __name__ == "__main__":
    main()
