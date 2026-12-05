"""Step 4a: the probe on the loanwords, unfixed vs fixed (gold) and unfixed vs staged.

    python -m tools.sk_diff.probe_loans

Prints `word | site | phones unfixed->fixed | probe unfixed->fixed (fraction hard, n)` and writes
docs/evidence/sk-diff-probe-loans.json.  Clips: the three gold.py carriers x voices F1, M1 x 3 takes (as verdict.py).
unfixed = slovak.soften(sentence) (what the app sends before any sk_fixes row); fixed = the live chain; staged = the
live chain with the staged `say` spelling put in the target slot (fixsearch.engine_string).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold, hear, verdict as V  # noqa: E402
from tools.sk_diff import probe as P  # noqa: E402

GOLD10 = ("tunika", "tunike", "tunel", "tunela", "paniky", "panike", "nekropoly", "kredencov", "teurg", "audienciu")
STAGED7 = ("odvtedy", "beštie", "teroristov", "teroristami", "teroristu", "techniky", "manikúru")
STAGED = ROOT / "data" / "sk_fixes.supertonic.diff.staged.json"
OUT = ROOT / "docs" / "evidence" / "sk-diff-probe-loans.json"


def unfixed_text(sentence: str) -> str:
    import slovak
    return slovak.soften(sentence)


def fixed_text(sentence: str, ci: int, say: str | None) -> str:
    from tools.sk_diff import fixsearch as F
    return F.engine_string(sentence, ci, say)


def hard_fraction(vals: list):
    judged = [v for v in vals if v in ("soft", "hard")]
    return (sum(v == "hard" for v in judged) / len(judged) if judged else None), len(judged), len(vals)


def run_word(ear, word: str, text_fn, voices=V.VOICES, takes=V.TAKES) -> dict:
    """{site key: {"phones": [...], "probe": [...], "start": char}} over the carriers x voices x takes."""
    out: dict = {}
    for ci, (sentence, idx) in enumerate(zip(gold.carrier_sentences(word), V.CARRIER_SLOT)):
        text = text_fn(sentence, ci)
        for v in voices:
            for t in range(takes):
                clip = V.Clip(sentence, idx, v, t, text, cache.key_of(V.ENGINE, v, "sk", text, t, None))
                for k, r in (ear.hear(clip) or {}).items():
                    if r.get("expected") not in ("soft", "hard"):
                        continue
                    d = out.setdefault(k, {"phones": [], "probe": [], "expected": r["expected"]})
                    d["phones"].append(r["heard"].get("phones"))
                    d["probe"].append(r["heard"].get("probe"))
    return out


def fmt(f) -> str:
    return "  -  " if f[0] is None else f"{f[0]:.2f}"


def run() -> dict:
    staged = json.loads(STAGED.read_text(encoding="utf-8"))["words"]
    tr = hear.default_truth()
    ear = V.RealEar(truth=tr, letter_classes=(), probe_classes=("SOFT",))
    rows = []
    jobs = [(w, "gold", lambda s, ci: unfixed_text(s), lambda s, ci, w=w: fixed_text(s, ci, None)) for w in GOLD10]
    jobs += [(w, "staged", lambda s, ci: fixed_text(s, ci, None),
              lambda s, ci, w=w: fixed_text(s, ci, staged[w]["say"])) for w in STAGED7]
    P.log("word | site | phones unfixed->fixed (fraction hard, n) | probe unfixed->fixed (fraction hard, n)")
    for w, kind, ufn, ffn in jobs:
        a, b = run_word(ear, w, ufn), run_word(ear, w, ffn)
        for k in sorted(set(a) | set(b)):
            pa, pb = hard_fraction(a.get(k, {}).get("phones", [])), hard_fraction(b.get(k, {}).get("phones", []))
            qa, qb = hard_fraction(a.get(k, {}).get("probe", [])), hard_fraction(b.get(k, {}).get("probe", []))
            site = f"{k[0]}:{k[1]}#{k[2]}"
            exp = (a.get(k) or b.get(k))["expected"]
            P.log(f"{w:12s} | {site:9s} exp={exp} | phones {fmt(pa)}->{fmt(pb)} (n={pa[1]}->{pb[1]}) | "
                  f"probe {fmt(qa)}->{fmt(qb)} (n={qa[1]}->{qb[1]} of {qa[2]}->{qb[2]})")
            rows.append({"word": w, "set": kind, "site": site, "expected": exp,
                         "phones": {"unfixed": pa, "fixed": pb}, "probe": {"unfixed": qa, "fixed": qb}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"rows": rows}


if __name__ == "__main__":
    run()
