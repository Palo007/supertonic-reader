"""Second look at fixes that bend a vowel letter (è ë) or add one (h).

The loop's judge asks only about the consonant. `žiadèn` may win that
question and still say a vowel no Slovak word has. This script renders the
old and the new spelling and asks the phoneme model a vowel question too:
how much better does "e" explain the vowel than the best other vowel?
A fix is kept only if its vowel is still clearly an e (score > 0) and not
much worse than in the old spelling. Rejected rows leave the fix file.

    .venv\\Scripts\\python -m tools.sk_loop.verify_vowels
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import judge as J  # noqa: E402
from tools.sk_loop import loop as L  # noqa: E402

OTHER_VOWELS = ("a", "o", "u", "i", "ə", "ø", "y", "æ")
BENT = set("èëh")
MAX_DROP = 3.0     # nats the e-score may fall below the old spelling's


def target_e(old: str, new: str) -> int:
    """Which e of the word the fix bent: the first e at or after the first change."""
    d = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    return sum(ch in "eé" for ch in old.lower()[:d])


def e_score(judge, lp, groups, wi: int, nth: int) -> float | None:
    """logP(e) - max logP(other vowel) for the nth e/ɛ of word `wi`.

    `groups` are the OLD spelling's phones for both clips, so the two scores
    answer the same question about the same slot.
    """
    ph = groups[wi]
    es = [i for i, p in enumerate(ph) if p in ("e", "eː", "ɛ")]
    if nth >= len(es) or nth < 0:
        return None
    k = es[nth]

    def seq(v: str) -> list[int]:
        flat = [p for g in groups[:wi] for p in g] + ph[:k] + [v] + ph[k + 1:] \
            + [p for g in groups[wi + 1:] for p in g]
        return judge.ids(flat)
    e = judge.ctc(lp, seq("e"))
    return e - max(judge.ctc(lp, seq(v)) for v in OTHER_VOWELS)


def main() -> int:
    fixes = json.loads(L.FIXES.read_text(encoding="utf-8"))
    # Only fixes that ADD a bent letter: "rutherfordium" -> "rutherfordyum" has an h
    # in both spellings and no e to score, so it must not be judged (or dropped) here.
    rows = {w: r for w, r in fixes["words"].items()
            if any(r["say"].count(c) > r["from"].count(c) for c in BENT)}
    print(f"{len(rows)} fixes bend a vowel")
    if not rows:
        return 0
    ear = L.Ear(["F1", "M1"])
    report = {}
    for w, r in rows.items():
        scores = {}
        for spelled in (r["from"], r["say"]):
            vals = []
            for frame in L.FRAMES:
                text = frame.format(a=spelled, b=spelled, c=spelled)
                text = text[0].upper() + text[1:]
                ref = frame.format(a=r["from"], b=r["from"], c=r["from"])
                groups = J.phones(ref[0].upper() + ref[1:])
                wi = L.slot_index(frame)[0]
                for v in ear.voices:
                    syn = ear.eng.synthesize(text, v, "sk")
                    lp = ear.judge.logprobs(syn.wav, syn.sample_rate)
                    s = e_score(ear.judge, lp, groups, wi, target_e(r["from"], r["say"]))
                    if s is not None:
                        vals.append(s)
            scores[spelled] = sum(vals) / len(vals) if vals else None
        old, new = scores[r["from"]], scores[r["say"]]
        keep = new is not None and new > 0 and (old is None or new >= old - MAX_DROP)
        keep = keep or r.get("source") == "ear"             # the user's ear outranks the judge
        report[w] = {"from": r["from"], "say": r["say"], "e_old": old, "e_new": new, "keep": keep}
        print(f"{w:12s} {r['say']:12s} e_old={old}  e_new={new}  {'keep' if keep else 'DROP'}",
              flush=True)
        if not keep:
            del fixes["words"][w]
    L.save(L.FIXES, fixes)
    L.save(ROOT / "docs" / "evidence" / "sk-loop-vowel-check.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
