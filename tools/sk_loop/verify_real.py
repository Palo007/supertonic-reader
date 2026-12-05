"""Last check for each fix: does it still win in real Slovak sentences?

The loop proves a spelling in four made-up frames. A word can behave
differently next to real neighbours, so every kept fix is also heard in up to
three sentences from the UD Slovak treebank (S5) that contain the word -
once as the app says it without the fix, once with it. A fix that does not
beat the old spelling there is removed from the fix file.

    .venv\\Scripts\\python -m tools.sk_loop.verify_real
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import judge as J  # noqa: E402
from tools.sk_loop import loop as L  # noqa: E402
from tools.sk_loop import truth as T  # noqa: E402

UD = sorted((ROOT / "data" / "sources").glob("sk_snk-ud-*.conllu"))
PER_WORD = 3


def ud_sentences() -> list[str]:
    out = []
    for f in UD:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("# text = "):
                out.append(line[9:].strip())
    return out


def pick(sentences: list[str], word: str) -> list[str]:
    """Up to PER_WORD sentences of 5-16 words that hold `word` exactly once."""
    pat = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
    hits = [s for s in sentences if len(pat.findall(s)) == 1 and 5 <= len(J.words(s)) <= 16]
    hits.sort(key=lambda s: abs(len(J.words(s)) - 9))
    return hits[:PER_WORD]


def right_share(ear: L.Ear, text: str, target: str, word: str, want: list[bool]) -> float | None:
    ws = [w.lower() for w in J.words(text)]
    if target.lower() not in ws:
        return None
    wi = ws.index(target.lower())
    groups = J.phones(text)
    ps = [p for p in J.positions(groups) if p.word == wi and p.base in "tdn"]
    if len(ps) != len(T.slots(word)):
        return None
    ok = []
    for v in ear.voices:
        syn = ear.eng.synthesize(text, v, "sk")
        lp = ear.judge.logprobs(syn.wav, syn.sample_rate)
        ok.append([ear.judge.margin(lp, groups, p) > ear.th[p.base] for p in ps] == want)
    return sum(ok) / len(ok)


def main() -> int:
    import slovak
    fixes = L.load(L.FIXES, {"words": {}})
    if not fixes["words"]:
        print("no fixes to check")
        return 0
    sents = ud_sentences()
    ear = L.Ear(["F1", "M1"])
    report = {}
    for w, r in list(fixes["words"].items()):
        want = T.truth(w)
        old, new = [], []
        for s in pick(sents, w):
            base = slovak.soften(s)                       # the app without this fix
            pat = re.compile(rf"(?<!\w){re.escape(r['from'])}(?!\w)", re.IGNORECASE)
            if not pat.search(base):
                continue
            fixed = pat.sub(lambda m: r["say"][:1].upper() + r["say"][1:]
                            if m.group(0)[:1].isupper() else r["say"], base)
            a = right_share(ear, base, r["from"], w, want)
            b = right_share(ear, fixed, r["say"], w, want)
            if a is not None and b is not None:
                old.append(a)
                new.append(b)
        o = sum(old) / len(old) if old else None
        n = sum(new) / len(new) if new else None
        keep = n is None or (n >= 0.5 and n >= (o or 0))   # no real sentence: frames decide
        keep = keep or r.get("source") == "ear"             # the user's ear outranks the judge
        report[w] = {"say": r["say"], "sentences": len(old), "old": o, "new": n, "keep": keep}
        print(f"{w:14s} -> {r['say']:14s} sentences={len(old)} old={o} new={n} "
              f"{'keep' if keep else 'DROP'}", flush=True)
        if not keep:
            del fixes["words"][w]
    L.save(L.FIXES, fixes)
    L.save(ROOT / "docs" / "evidence" / "sk-loop-real-sentences.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
