"""Several words, several spellings each: judge them in parallel, then put them to the ear.

    .venv\\Scripts\\python -m tools.sk_loop.probe_many            # judge + render + serve
    .venv\\Scripts\\python -m tools.sk_loop.probe_many --apply    # after the sitting

For words the user heard as still too soft after an ear sitting. Each
spelling is heard in the word's sitting sentence and one loop frame, on F1
and M1, through `pipe.run` (the GPU renders while two judges score). The
judge reports, per t/d/n slot that should be hard, the share of renders that
came out hard. The page then has one clip per spelling, in the sitting
sentence, one-sided: mark it correct only when the word sounds right.

`--apply` adds, per word, the correct spelling with the best judge share as a
fix (source "ear"). A word with no correct clip is left alone.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import ear_sitting as E  # noqa: E402
from tools.sk_loop import judge as J  # noqa: E402
from tools.sk_loop import loop as L  # noqa: E402
from tools.sk_loop import pipe  # noqa: E402

OUT = ROOT / "out" / "sk-ab-probe-many"
SITTING = ROOT / "out" / "sk-ab-loop-held-2" / "trials.json"
# word -> spellings to try. The first is the user's own suggestion (2026-09-25).
TRIES = {
    "radek": ["radèk", "radhek"],
    "diplomatický": ["dyplomatický", "dyplomatycký"],
    "katéter": ["katèter", "katétèr"],
    "temer": ["tèmer", "themer"],
    "erotický": ["erotycký"],
    "drasticky": ["drastycky"],
    "nika": ["nika", "nhika", "nýka"],
    "egoistický": ["egoistycký"],
}


def sentences() -> dict[str, tuple[str, str]]:
    """{word: (sitting sentence with XQX where the word goes, the app's spelling)}."""
    rows = {t["word"]: t for t in json.loads(SITTING.read_text(encoding="utf-8"))}
    out = {}
    for w in TRIES:
        t = rows[w]
        out[w] = (E.swap(t["a"], t["spoken"], "XQX"), t["spoken"])
    return out


def judge_all(ctx: dict) -> dict[str, float]:
    """{spelling: share of renders where every slot came out hard}."""
    import slovak
    ear = L.Ear(["F1", "M1"], threads=4, judges=2)
    frame = E.cap(L.FRAMES[0].format(a="XQX", b="XQX", c="XQX"))
    plan, jobs = {}, []
    for w, spells in TRIES.items():
        for s in spells:
            for fi, base in enumerate((ctx[w][0], frame)):
                text = E.cap(base.replace("XQX", s))
                ref = E.cap(base.replace("XQX", w))
                for x in re.findall(r"\w+", text):
                    slovak._cache[x] = x
                groups = J.phones(ref)
                wis = [i for i, x in enumerate(J.words(ref)) if x.lower() == w.lower()]
                plan[(s, fi)] = (groups, wis)
                jobs += [((s, fi), text, v) for v in ear.voices]

    def consume(n, key, syn):
        groups, wis = plan[key]
        judge = ear.judges[n]
        lp = judge.logprobs(syn.wav, syn.sample_rate)
        ps = [p for p in J.positions(groups) if p.word in wis and p.base in "tdn"]
        return all(judge.margin(lp, groups, p) <= ear.th[p.base] for p in ps) if ps else None

    res = pipe.run(jobs, lambda text, v: ear.eng.synthesize(text, v, "sk"), consume, consumers=2)
    share = {}
    for (s, _fi), got in res.items():
        share.setdefault(s, []).extend(g for g in got if g is not None)
    return {s: round(sum(v) / len(v), 2) if v else 0.0 for s, v in share.items()}


def render(rows: list[dict]) -> None:
    """One-sided rows: only the A clip exists. Two render threads, like the sittings."""
    import slovak
    from concurrent.futures import ThreadPoolExecutor
    from tools import ab_render as AB
    AB.name_clips(rows)
    jobs = []
    for t in rows:
        for x in re.findall(r"\w+", t["a"]):
            slovak._cache[x] = x
        if not (OUT / t["a_file"]).exists():
            jobs.append((t["a"], t["voice"], OUT / t["a_file"]))
    with ThreadPoolExecutor(E.RENDER_THREADS) as pool:
        list(pool.map(lambda j: AB.render(*j), jobs))
    AB.sweep(OUT, rows)
    (OUT / "index.html").write_text(AB.PAGE.replace("__TRIALS__", json.dumps(rows, ensure_ascii=False)),
                                    encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if a.apply:
        return apply()
    from tools import ab_render as AB
    ctx = sentences()
    share = judge_all(ctx)
    rows = []
    for w, spells in TRIES.items():
        for s in [ctx[w][1]] + spells:          # the app's own spelling first, as the baseline
            text = E.cap(ctx[w][0].replace("XQX", s))
            j = share.get(s)
            label = f"{w} - {s}" + (f"  (judge: hard in {j:.0%})" if j is not None else "  (as the app says it now)")
            rows.append({"id": f"many-{len(rows):03d}", "word": label, "target": s, "kind": "probe",
                         "a": text, "b": None, "voice": E.VOICE, "expect": None,
                         "plain": w, "spelling": s, "judge": j, "app": s == ctx[w][1]})
            print(f"{w:13s} {s:14s} judge={j}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    render(rows)
    (OUT / "trials.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("open http://127.0.0.1:7862/", flush=True)
    AB.serve(OUT, AB.SERVE_PORT)
    return 0


def apply() -> int:
    rows = json.loads((OUT / "verdicts.json").read_text(encoding="utf-8"))
    state = L.load(L.STATE, {})
    fixes = L.load(L.FIXES, {"version": 1, "engine": "supertonic", "words": {}})
    added = {}
    for t in rows:
        if t.get("app") or t.get("a_verdict") != "ok":
            continue
        best = added.get(t["plain"])
        if best is None or (t["judge"] or 0) > (best["judge"] or 0):
            added[t["plain"]] = t
    for w, t in added.items():
        spoken = state.get(w, {}).get("spoken", w)
        fixes["words"][w] = {"from": __import__("slovak").soften(w), "say": t["spelling"], "source": "ear",
                             "judge_hard": t["judge"], "date": dt.date.today().isoformat()}
    L.save(L.FIXES, fixes)
    print(f"added {len(added)}: {[t['spelling'] for t in added.values()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
