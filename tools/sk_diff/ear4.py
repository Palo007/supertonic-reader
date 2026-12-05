"""Fourth listening page: what the machine may no longer judge (t/d/n before e, held-out 2026-11-17).

    python -m tools.sk_diff.ear4 --dry | --build | --read verdicts.json

Items: lemma siblings of the ear-confirmed rows (satelit, konštelácia, notebook), panikou (panykou failed the
guard, so a capital-N candidate is added), the 'vzdelaní ľudia' twin, and live e-class rows nobody has heard yet.
Same machinery as ear3 (user's own sentence as the app sends it, target word respelled per option).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import ear3  # noqa: E402

EAR4_DIR = ROOT / "out" / "sk-diff" / "ear4"
VERDICTS_OUT = ROOT / "docs" / "evidence" / "sk-diff-ear4-verdicts.json"
HARD_T = "Which says it with a hard {c} (not soft)?"

CASES = [
    ("01", "Nebol to satelit.", "satelyt", {"grave": "satèlyt", "cap": "saTelyt"}, HARD_T.format(c="t")),
    ("02", "Bolo tam veľa satelitov.", "satelytov", {"grave": "satèlytov", "cap": "saTelytov"}, HARD_T.format(c="t")),
    ("03", "Celá konštelácia svieti.", "konšťelaácia",
     {"grave": "konštèlaácia", "cap": "konšTelaácia"}, HARD_T.format(c="t")),
    ("04", "Môj notebook je pomalý.", "noťebook", {"grave": "notèbook", "cap": "noTebook"}, HARD_T.format(c="t")),
    ("05", "Pri notebooku sedím.", "noťebooku", {"grave": "notèbooku", "cap": "noTebooku"}, HARD_T.format(c="t")),
    ("06", "Zachvátila ich panika aj s panikou.", "paňikou", {"cap": "paNikou", "y": "panykou"},
     "Which says panikou with a hard n (pa-ni-kou)?"),
    ("07", "Vzdelaní ľudia čítajú.", "Vzďelaňííí", {"hard": "Vzdelanýý"},
     "Which says vzdelaní (educated) right: hard n (vzdelaní ľudia)?"),
    ("08", "Prešli sme tunelom.", "tunèlom", {"cap": "tuNelom"}, HARD_T.format(c="n")),
    ("09", "Máme starý kredenc.", "kredènc", {"cap": "kreDenc"}, HARD_T.format(c="d")),
    ("10", "Navštívili sme nekropoly.", "nèkropoly", {"cap": "Nekropoly"}, HARD_T.format(c="n")),
    ("11", "Odvtedy sa nevrátil.", "OtfTedy", {"grave": "Otftèdy", "plain": "Odvtedy"}, HARD_T.format(c="t")),
    ("12", "Polícia zadržala teroristov.", "teroristov", {"grave": "tèroristov", "cap": "Teroristov"},
     HARD_T.format(c="t")),
]


def main(argv=None) -> int:
    ear3.CASES = CASES
    ear3.EAR3_DIR = EAR4_DIR
    ear3.VERDICTS_OUT = VERDICTS_OUT
    return ear3.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
