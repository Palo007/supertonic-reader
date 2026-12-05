"""Part B of the lengthening experiment: the hard d before i-acute (podíde ...) and two loan words,
every candidate through the tester's OWN gate (verdict.verdict / verdict.gate_detail).

    python -m tools.sk_diff.lengthen_b --run [--only podíde] [--ratio]

Per candidate: the verdict of the SOFT sites (fraction of clips that the phone listener / the acoustic probe
heard as the HARD pole), the guard verdict, the word verdict, the gate result.  `--ratio` adds the Part A
length ratio of the i-acute of each candidate (raw carriers, tools/sk_diff/lengthen.py measurement).
Nothing is written to data/; evidence goes to docs/evidence/sk-diff-lengthen-b.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, lengthen as Lg, verdict as V  # noqa: E402

RESULT = ROOT / "docs" / "evidence" / "sk-diff-lengthen-b.json"
PREFIX_WORDS = ["podíde", "odísť", "predísť", "nadísť", "podídem", "odídeš"]
LOANS = {"panikou": {"raw": "panikou", "paNikou": "paNikou", "panykou": "panykou", "panìkou": "panìkou",
                     "paňikou": "paňikou"},
         "techniky": {"raw": "techniky", "technyky": "technyky"}}


def best_lever_for(V_: str) -> str | None:
    try:
        return json.loads((Lg.OUT / "best.json").read_text(encoding="utf-8"))[V_]["lever"]
    except (OSError, KeyError, ValueError):
        return None


def prefix_candidates(word: str) -> dict[str, str]:
    """label -> spelling; the site is the d of the first 'dí' (the prefix-final d)."""
    i = word.index("dí")
    a, b = word[:i], word[i + 2:]          # before d, after dí
    lv = best_lever_for("ý") or best_lever_for("í") or "VV"
    ytab = Lg.lever_table("ý")
    out = {
        "live": None,
        "raw": word,
        "capD": a + "D" + "í" + b,
        "ý": a + "dý" + b,
        "ýý": a + "dýý" + b,
        "ýý-mixed(yý)": a + "dyý" + b,
        "yí": a + "dyí" + b,
        "hyphen": a + "d-í" + b,
        "apostrophe": a + "d'í" + b,
        "dd": a + "ddí" + b,
        "ì": a + "dì" + b,
        "î": a + "dî" + b,
        "ī": a + "dī" + b,
        "ǐ": a + "dǐ" + b,
        "h(control)": a + "dhí" + b,
    }
    out[f"y+{lv}"] = a + "d" + ytab[lv] + b
    seen, uniq = set(), {}
    for k, v in out.items():
        if v in seen and v is not None:
            continue
        seen.add(v)
        uniq[k] = v
    return uniq


def run_word(ctx, word: str, cands: dict[str, str | None], log=print) -> dict:
    memo: dict = {}

    def vf(w, spell=None):
        if (w, spell) not in memo:
            memo[(w, spell)] = V.verdict(w, spell=spell, ctx=ctx)
        return memo[(w, spell)]

    eng = cache._default_engine()
    rows = []
    for lab, sp in cands.items():
        if sp is not None:
            ok, bad = eng.validate_text(sp)
            if not ok:
                rows.append({"label": lab, "spell": sp, "rejected": list(bad)})
                continue
        t0 = time.time()
        d = V.gate_detail(word, sp, ctx=ctx, verdict_fn=vf) if sp is not None else None
        res = vf(word, sp)
        w0 = res["words"][0] if res["words"] else {"sites": [], "verdict": None}
        sites = []
        for s in w0["sites"]:
            if s["class"] != "SOFT":
                continue
            fr = {}
            for ln, v in s["listeners"].items():
                rf = v.get("right_fraction")
                if rf is None:
                    fr[ln] = None
                elif s["expected"] == "hard":
                    fr[ln] = rf
                elif s["expected"] == "soft":
                    fr[ln] = round(1 - rf, 3)
                else:
                    fr[ln] = None
            sites.append({"letters": s["letters"], "occ": s["occ"], "expected": s["expected"], "verdict": s["verdict"],
                          "hard_fraction": fr, "right_fraction": {k: v.get("right_fraction") for k, v in s["listeners"].items()}})
        row = {"label": lab, "spell": sp, "word_verdict": w0["verdict"], "sites": sites,
               "guard": d["guard"] if d else None, "gate_ok": d["ok"] if d else None,
               "gate_reasons": d["reasons"] if d else ["live spelling (no candidate)"]}
        rows.append(row)
        log(f"  {word:9s} {lab:14s} {str(sp):12s} verdict={row['word_verdict']} guard={row['guard']} gate={row['gate_ok']} "
            + " ".join(f"{s['letters']}{s['occ']}:{s['hard_fraction']}" for s in sites) + f" ({time.time() - t0:.0f}s)")
    return {"word": word, "rows": rows}


def add_ratio(rig: Lg.Rig, valid, word: str, rows: list[dict]) -> None:
    """Part A ratio of the stressed-or-not i-acute of each candidate, raw carriers (12 clips each)."""
    plans = {ci: Lg.target_plan(rig, word, ci) for ci in range(3)}
    if any(p is None for p in plans.values()):
        return
    p = Lg.long_pos(word)
    short_sp = word[:p] + "i" + word[p + 1:]
    sh = Lg.measure_spelling_text(rig, short_sp, plans, valid)
    for r in rows:
        sp = r.get("spell") or word
        if r.get("rejected") or "-" in sp or "'" in sp:
            pass
        cl = Lg.measure_spelling_text(rig, sp, plans, valid)
        r["i_ratio"] = Lg.ratio([c["norm"] for c in cl], [c["norm"] for c in sh]) if cl and sh else None
        r["i_ratio_env"] = Lg.ratio([c["env_norm"] for c in cl], [c["env_norm"] for c in sh]) if cl and sh else None
        r["clean"] = (sum(c["clean"] for c in cl) / len(cl)) if cl else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--ratio", action="store_true")
    a = ap.parse_args(argv)
    if not a.run:
        return 0
    ctx = V.Ctx().real()
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "words": []}
    todo = []
    for w in PREFIX_WORDS:
        todo.append((w, prefix_candidates(w)))
    for w, c in LOANS.items():
        todo.append((w, {"live": None, **c}))
    rig = Lg.Rig()
    valid = Lg.valid_factory()
    for w, cands in todo:
        if a.only and w != a.only:
            continue
        Lg.log(f"== {w}")
        r = run_word(ctx, w, cands, Lg.log)
        if a.ratio and w in PREFIX_WORDS:
            add_ratio(rig, valid, w, r["rows"])
            for row in r["rows"]:
                Lg.log(f"  ratio {w} {row['label']:14s} {row.get('i_ratio')} env {row.get('i_ratio_env')} clean {row.get('clean')}")
        out["words"].append(r)
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        prev = {}
        if a.only and RESULT.exists():
            prev = json.loads(RESULT.read_text(encoding="utf-8"))
            prev["words"] = [x for x in prev.get("words", []) if x["word"] != w] + [r]
            RESULT.write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
