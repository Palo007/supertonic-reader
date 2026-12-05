"""Prove the ear before trusting it.

Renders sentences whose hard/soft answer the spelling settles (ť ď ň ľ are
soft; t d n l before a o u y are hard) and checks the judge hears it so.
Plain t d n l before e/i are reported apart: there the engine itself may be
wrong, so they measure the engine, not the judge.

    .venv\\Scripts\\python -m tools.sk_loop.calibrate --renders 3 --voices F1 M1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import judge as J  # noqa: E402

SENTENCES = [
    "Ďakujem, ťava ide na lúku.",
    "Ty si dobrý syn a tvoja dcéra tiež.",
    "Ľad na rieke je tenký.",
    "Dnes je teplo a ticho.",
    "Dym stúpa nad horou.",
    "Deti nosia ďalšie knihy.",
    "Mám dve deti a jedného psa.",
    "Nie, to nie je pravda.",
    "Tak teda poďme domov.",
    "Telefón zvoní a tenis sa hrá vonku.",
    "Ten model je nový a drahý.",
    "Dyňa leží na stole.",
    "Ťahá ťažký vozík do dediny.",
    "Náš otec má rád divadlo.",
    "Ňou sa ťažko hovorí o tom.",
    "Toto dieťa nemá hračky.",
    "Ľudia majú radi ľahké jedlo.",
    "Kráľ má ľavú ruku v ľade.",
    "Ľalia rastie na lúke.",
    "Dali mu do ruky ľadový nápoj.",
]

VOWEL_LETTERS = "aáäeéiíoóôuúyý"
SOFT_LETTERS = {"ť": "t", "ď": "d", "ň": "n", "ľ": "l"}


def letter_slots(word: str) -> list[tuple[str, str, str]]:
    """(base, category, truth) for each t/d/n/l letter before a vowel letter."""
    out = []
    low = word.lower()
    for i, ch in enumerate(low[:-1]):
        nxt = low[i + 1]
        if nxt not in VOWEL_LETTERS:
            continue
        if ch in SOFT_LETTERS:
            out.append((SOFT_LETTERS[ch], "hacek", "soft"))
        elif ch in "tdnl":
            if nxt in "yý":
                out.append((ch, "hard-y", "hard"))
            elif nxt in "eéií":
                out.append((ch, "plain-front", "?"))
            else:
                out.append((ch, "hard-back", "hard"))
    return out


def fit(rows: list[dict]) -> dict[str, float]:
    """Per consonant, the line halfway between the hard and the soft cloud."""
    out = {}
    for b in "tdnl":
        hard = sorted(r["margin"] for r in rows if r["base"] == b and r["truth"] == "hard")
        soft = sorted(r["margin"] for r in rows if r["base"] == b and r["truth"] == "soft")
        if not hard or not soft:
            continue
        lo, hi = hard[-1], soft[0]
        if lo < hi:                          # clean gap: its middle
            out[b] = (lo + hi) / 2
        else:                                # overlap: the error-minimising cut
            cuts = sorted(set(hard + soft))
            out[b] = min(cuts, key=lambda c: sum(m > c for m in hard) + sum(m <= c for m in soft))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", type=int, default=3)
    ap.add_argument("--voices", nargs="+", default=["F1", "M1"])
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "sk-judge-calibration.json"))
    a = ap.parse_args()

    import slovak
    from engines.supertonic import SupertonicEngine

    judge = J.Judge()
    eng = SupertonicEngine()
    rows = []
    t0 = time.time()
    for s in SENTENCES:
        spoken = slovak.soften(s)
        groups = J.phones(spoken)
        words = J.words(spoken)
        pos = J.positions(groups, front_only=False)
        if len(words) != len(groups):
            print("skip (word count)", s)
            continue
        slots = []
        for wi, w in enumerate(words):
            ls = letter_slots(w)
            ps = [p for p in pos if p.word == wi]
            if len(ls) != len(ps):
                continue
            slots += [(p, *l) for p, l in zip(ps, ls)]
        for v in a.voices:
            for r in range(a.renders):
                syn = eng.synthesize(spoken, v, "sk")
                lp = judge.logprobs(syn.wav, syn.sample_rate)
                for p, base, cat, truth in slots:
                    m = judge.margin(lp, groups, p)
                    rows.append({"sentence": s, "spoken": spoken, "voice": v, "render": r,
                                 "word": words[p.word], "base": base, "cat": cat,
                                 "truth": truth, "espeak_soft": p.espeak_soft,
                                 "margin": round(m, 3)})
        print(f"{time.time() - t0:6.1f}s  {s}", flush=True)

    known = [r for r in rows if r["truth"] != "?"]
    th = fit(known)
    print("\nthresholds (all voices):", {b: round(t, 2) for b, t in th.items()})
    # Honest score: fit on the other voices, test on this one.
    by = defaultdict(lambda: [0, 0])
    for v in a.voices:
        train = fit([r for r in known if r["voice"] != v]) if len(a.voices) > 1 else th
        for r in known:
            if r["voice"] != v or r["base"] not in train:
                continue
            ok = (r["margin"] > train[r["base"]]) == (r["truth"] == "soft")
            by[(r["cat"], r["base"])][0] += ok
            by[(r["cat"], r["base"])][1] += 1
    total = [sum(x[0] for x in by.values()), sum(x[1] for x in by.values())]
    print("\ncategory base  agree (held-out voice)")
    for k in sorted(by):
        print(f"{k[0]:10s} {k[1]}  {by[k][0]}/{by[k][1]}")
    print(f"TOTAL {total[0]}/{total[1]} = {total[0] / max(1, total[1]):.1%}")
    J.THRESHOLDS_PATH.write_text(json.dumps(
        {"thresholds": th, "agreement": total, "voices": a.voices, "renders": a.renders,
         "note": "written by tools/sk_loop/calibrate.py - do not hand-edit"}, indent=1),
        encoding="utf-8")

    pf = [r for r in rows if r["cat"] == "plain-front"]
    heard = defaultdict(list)
    for r in pf:
        heard[(r["word"], r["base"])].append(r["margin"])
    print("\nplain-front (engine behaviour, espeak truth):")
    for (w, b), ms in sorted(heard.items()):
        soft = sum(m > th.get(b, 0) for m in ms)
        print(f"  {w:10s} {b}  soft {soft}/{len(ms)}  mean {sum(ms) / len(ms):+.1f}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"total": total, "rows": rows}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
