"""Third listening page: user-reported misreads of hard t/d/n before e (2026-11-17).

    python -m tools.sk_diff.ear3 --build                 # render + write out/sk-diff/ear3/{index.html,key.json,clips/}
    python -m tools.sk_diff.ear3 --read verdicts.json    # decode the downloaded verdicts

Each item is the user's own sentence as the app sends it today ("live"), and the same text with only the target
word respelled by a lever: grave e (tè, already in live rows: tunèl) or a capital consonant (Te: otfTedy).
The question per item: which one has the hard consonant. Answers decide whether a general supertonic rule
"hard [dtn]e -> lever" ships (plan sk-patterns E3/E4).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, ear2  # noqa: E402

EAR3_DIR = ROOT / "out" / "sk-diff" / "ear3"
VERDICTS_OUT = ROOT / "docs" / "evidence" / "sk-diff-ear3-verdicts.json"

# (id, sentence, word as the app writes it, {label: respelled word}, question)
CASES = [
    ("01", "V pondelok šestnásteho novembra.", "šestnaásteho",
     {"grave": "šestnaástèho", "cap": "šestnaásTeho"}, "Which says šestnásteho with a hard t (not -ťeho)?"),
    ("02", "Prvé satelity konštelácie boli na orbitu vynesené.", "satelyty",
     {"grave": "satèlyty", "cap": "saTelyty"}, "Which says satelity with a hard t (not saťelity)?"),
    ("03", "Prvé satelity konštelácie boli na orbitu vynesené.", "konšťelaácie",
     {"raw": "konštelaácie", "grave": "konštèlaácie", "cap": "konšTelaácie"},
     "Which says konštelácie with a hard t (not konšťelácie)?"),
    ("04", "Kúpili sme nové notebooky.", "noťebooky",
     {"raw": "notebooky", "grave": "notèbooky", "cap": "noTebooky"}, "Which says notebooky with a hard t?"),
    ("05", "Do piateho poschodia.", "piateho",
     {"grave": "piatèho", "cap": "piaTeho"}, "Which says piateho with a hard t (not -ťeho)?"),
    ("06", "Bolo krásneho počasia dosť.", "kraásneho",
     {"grave": "kraásnèho", "cap": "kraásNeho"}, "Which says krásneho with a hard n (not -ňeho)?"),
    ("07", "Bežným domácim používateľom pri trénovaní umelej inteligencie.", None, {},
     "Does trénovaní sound soft (trénovaňí), as it should after pri?"),
]


def build_items() -> list[dict]:
    items = []
    for iid, sentence, word, levers, q in CASES:
        live = cache.pipeline_text(sentence)
        if word is None:
            items.append({"id": iid, "title": sentence.split()[0] + " ...", "question": q, "sentence": sentence,
                          "options": [{"label": "live", "spell": "@live", "text": live}], "choices": ear2.CH_YN})
            continue
        if word not in live:
            raise SystemExit(f"{iid}: '{word}' not in live text {live!r} - update CASES")
        opts = [{"label": "live", "spell": word, "text": live}]
        opts += [{"label": k, "spell": v, "text": live.replace(word, v, 1)} for k, v in levers.items()]
        items.append({"id": iid, "title": word, "question": q, "sentence": sentence, "options": opts,
                      "choices": ear2.CH_AB})
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print the texts, render nothing")
    ap.add_argument("--read")
    a = ap.parse_args(argv)
    if a.dry:
        for it in build_items():
            for o in it["options"]:
                print(it["id"], o["label"], o["text"])
        return 0
    if a.build:
        s = ear2.build(build_items(), out_dir=EAR3_DIR)
        print(f"items={s['items']} clips={s['clips']} dropped={len(s['dropped'])}")
        return 0
    if a.read:
        ear2.read(Path(a.read), key_path=EAR3_DIR / "key.json", out_path=VERDICTS_OUT)
        print(Path(VERDICTS_OUT).read_text(encoding="utf-8")[:2000])
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
