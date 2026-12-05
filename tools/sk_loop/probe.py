"""Put a few spellings of ONE word to the ear, with the judge's score beside each.

    .venv\\Scripts\\python -m tools.sk_loop.probe piatej piatej piatèj piatëj

The first argument is the word, the rest are spellings to try. Each spelling
is heard in two sentences, twice (Supertonic is stochastic, so one roll
proves nothing). Every clip is a one-sided row on `tools/ab_render.py`'s
page: mark it correct or wrong on its own. The judge's hard/soft margin for
the word's first t/d/n slot is printed per clip (below the line = hard).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import ear_sitting as E  # noqa: E402
from tools.sk_loop import judge as J  # noqa: E402

OUT = ROOT / "out" / "sk-ab-probe"
SENTENCES = ("Stretneme sa na {w} ulici pri parku.", "Bolo to v {w} kapitole knihy.")
ROLLS = 2


def main() -> int:
    import slovak
    import soundfile as sf
    from tools import ab_render as AB
    word, spells = sys.argv[1], sys.argv[2:]
    rows = []
    for spelled in spells:
        for si, frame in enumerate(SENTENCES):
            text = slovak.engine_fixes(slovak.soften(frame.format(w="XQX")), "supertonic")
            text = text.replace("XQX", spelled)
            for roll in range(ROLLS):
                rows.append({"id": f"probe-{len(rows):03d}", "word": f"{word} - {spelled}",
                             "target": spelled, "roll": roll, "kind": "probe",
                             "a": text, "b": None, "voice": E.VOICE, "expect": None,
                             "spelling": spelled})
    OUT.mkdir(parents=True, exist_ok=True)
    AB.name_clips(rows)
    judge, th = J.Judge(), J.thresholds()
    for t in rows:
        for w in re.findall(r"\w+", t["a"]):
            slovak._cache[w] = w
        path = OUT / t["a_file"]
        if not path.exists():
            AB.render(t["a"], t["voice"], path)
        wav, sr = sf.read(str(path), dtype="float32")
        lp = judge.logprobs(wav, sr)
        ref = t["a"].replace(t["target"], word)          # score against the real word's phones
        groups = J.phones(ref)
        wi = [x.lower() for x in J.words(ref)].index(word.lower())
        ps = [p for p in J.positions(groups) if p.word == wi and p.base in "tdn"]
        if ps:
            m = judge.margin(lp, groups, ps[0])
            t["judge"] = round(m - th[ps[0].base], 2)
            t["word"] += f"  (judge {t['judge']:+.1f}, below 0 = hard)"
        print(f"{t['spelling']:10s} roll{t['roll']}  {t.get('judge')}  {t['a']}", flush=True)
    AB.sweep(OUT, rows)
    (OUT / "index.html").write_text(AB.PAGE.replace("__TRIALS__", json.dumps(rows, ensure_ascii=False)),
                                    encoding="utf-8")
    print("open http://127.0.0.1:7862/")
    AB.serve(OUT, AB.SERVE_PORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
