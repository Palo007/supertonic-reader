"""Plain `-tej` against `-tèj`, word by word, for the ear and the judge.

    .venv\\Scripts\\python -m tools.sk_loop.probe_ending tej istej tretej ...
    .venv\\Scripts\\python -m tools.sk_loop.probe_ending --apply

`piatèj` came out harder than `piatej` to both the judge (-2.0 against -1.3)
and the ear. This asks the same of other words with the ending: A is the word
as the app says it, B the same with `è`. The page shows one clip each; the
judge's number in the row title is the mean of four renders (two sentences,
two rolls), below 0 = hard, lower = harder.

Mark a clip "correct" only when its t sounds clearly hard. `--apply` adds a
fix for every word whose B is correct and A is not.
"""
from __future__ import annotations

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

OUT = ROOT / "out" / "sk-ab-ending"
SHOWN = "Bolo to v {w} miestnosti."
EXTRA = "Stretneme sa pri {w} bráne."


def with_e(word: str) -> str:
    return word[:-2] + "èj"


def judge_mean(judge, th, eng, text: str, word_as_said: str, word: str) -> float:
    import slovak
    for w in re.findall(r"\w+", text):
        slovak._cache[w] = w
    ref = text.replace(word_as_said, word)
    groups = J.phones(ref)
    wi = [x.lower() for x in J.words(ref)].index(word.lower())
    ps = [p for p in J.positions(groups) if p.word == wi and p.base in "tdn"]
    p = ps[-1]                                    # the ending's t is the last slot
    vals = []
    for _ in range(2):
        syn = eng.synthesize(text, "F1", "sk")
        vals.append(judge.margin(judge.logprobs(syn.wav, syn.sample_rate), groups, p) - th[p.base])
    return sum(vals) / len(vals)


def build(words: list[str]) -> list[dict]:
    import slovak
    from engines.supertonic import SupertonicEngine
    from tools import ab_render as AB
    judge, th, eng = J.Judge(), J.thresholds(), SupertonicEngine()
    rows = []
    for w in words:
        texts = {}
        for frame in (SHOWN, EXTRA):
            base = slovak.engine_fixes(slovak.soften(frame.format(w="XQX")), "supertonic")
            texts[frame] = (base.replace("XQX", w), base.replace("XQX", with_e(w)))
        ja = sum(judge_mean(judge, th, eng, texts[f][0], w, w) for f in texts) / 2
        jb = sum(judge_mean(judge, th, eng, texts[f][1], with_e(w), w) for f in texts) / 2
        rows.append({"id": f"end-{len(rows):03d}",
                     "word": f"{w}   judge A {ja:+.1f} / B {jb:+.1f}  (lower = harder)",
                     "target": w, "kind": "probe", "a": texts[SHOWN][0], "b": texts[SHOWN][1],
                     "voice": E.VOICE, "expect": None, "plain": w, "with_e": with_e(w),
                     "judge_a": round(ja, 2), "judge_b": round(jb, 2)})
        print(f"{w:12s} A {ja:+.2f}  B {jb:+.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    AB.name_clips(rows)
    for t in rows:
        for side in ("a", "b"):
            for x in re.findall(r"\w+", t[side]):
                slovak._cache[x] = x
            path = OUT / t[f"{side}_file"]
            if not path.exists():
                AB.render(t[side], t["voice"], path)
    AB.sweep(OUT, rows)
    (OUT / "index.html").write_text(AB.PAGE.replace("__TRIALS__", json.dumps(rows, ensure_ascii=False)),
                                    encoding="utf-8")
    (OUT / "trials.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def apply() -> int:
    rows = json.loads((OUT / "verdicts.json").read_text(encoding="utf-8"))
    fixes = L.load(L.FIXES, {"version": 1, "engine": "supertonic", "words": {}})
    added = []
    for t in rows:
        if t.get("b_verdict") == "ok" and t.get("a_verdict") != "ok":
            fixes["words"][t["plain"]] = {"from": t["plain"], "say": t["with_e"], "source": "ear",
                                          "judge": [t["judge_a"], t["judge_b"]],
                                          "date": dt.date.today().isoformat()}
            added.append(t["with_e"])
    L.save(L.FIXES, fixes)
    print(f"added {len(added)}: {added}")
    return 0


def main() -> int:
    if sys.argv[1:] == ["--apply"]:
        return apply()
    build(sys.argv[1:])
    from tools import ab_render as AB
    print("open http://127.0.0.1:7862/", flush=True)
    AB.serve(OUT, AB.SERVE_PORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
