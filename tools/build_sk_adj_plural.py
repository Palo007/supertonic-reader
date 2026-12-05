"""Write `data/sk_adj_plural.json`: which `-ní -tí -dí -lí` words are adjectives.

    .venv/Scripts/python.exe tools/build_sk_adj_plural.py --dry-run
    .venv/Scripts/python.exe tools/build_sk_adj_plural.py

The fault. A hard adjective's masculine animate plural - `arogantní ľudia`,
`nezvyčajní hostia`, `pekní`, `zlatí`, `krásni` - is said with a HARD
consonant: the ending is an adjective ending, like `-nej` and `-ného`, which
`hard_suffixes` already covers. espeak-ng softens most of them (`arogantňí`,
`zlaťí`) and Supertonic softens every plain `ní tí dí lí` by itself, so the
whole class came out soft. `pekní -> pekný` in the listening loop's fix file
was one word of it, fixed by hand.

The class is open - every new `-ný` adjective has one - so it cannot be a hand
list, and the published lexicons are too small for it: kaikki has 329 hard
`-ný/-tý/-dý/-lý` lemmas. What decides it here is the frequency list instead.
A word is an adjective plural when its own adjective family is in use: for
`arogantní` that is `arogantného`, `arogantnej`, `arogantných` and the rest.
Typos and Czech forms in the list (`boly`, `maly`) have no family, so they
never pass.

The same string can be something else, and that is soft:
  * a verb - `tvrdí` (claims), `vlastní` (owns), `plní`;
  * a noun - `vedení` (genitive plural of `vedenie`), `častí` (of `časť`).
A word with an adjective family and a verb or noun family is a TWIN. Its
default is the likelier reading - each family's size times the slice of it
that is the `-í` form, measured on the words with one reading (`share`) - and
`slovak.py` lets the words around it overrule that (`sú tvrdí` is the
adjective, `z oddelení` the noun, `rozhodnutí sme` the adjective).

A short `-i` is an adjective plural only after a long syllable - the rhythmic
law: `krásni`, `bieli`, `žiadni`. After a short one it is a past tense or an
imperative (`minuli`, `jedli`, `pusti`) and is skipped.

What the list has never seen is left to one rule in `slovak.py`: a consonant
followed by `ní` is an adjective plural (`nezvičajní`, a typo no list holds).
`soft` lists the words in the corpus that look like that and are not, so the
rule never reaches them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREQ = ROOT / "data" / "sources" / "sk_freq_2018.txt"
OUT = ROOT / "data" / "sk_adj_plural.json"

#: a form must be seen this often to count as evidence
MIN_SEEN = 2
#: and a family needs this many different endings in use
MIN_ENDINGS = 3

LONG = "áéíóúýô"
VOWELS = "aeiouyáéíóúýôä"
SOFT_OF = {"n": "ň", "t": "ť", "d": "ď", "l": "ľ"}
#: Adjective endings that no noun or verb shares. The short `-a -u -om -y -e`
#: are left out on purpose: `pána`, `pánom` and `kanály` made nouns look like
#: adjectives. The long `-á -é -ú` stay - participles (`rozhodnutá`) live
#: almost only in them.
ADJ_LONG = ("ého", "ej", "ých", "ým", "ými", "ému", "á", "é", "ú")
ADJ_SHORT = ("eho", "ej", "ych", "ym", "ymi", "emu")
VERB = ("iť", "ieť", "ím", "íme", "íte", "il", "ila", "ili", "el", "ela", "eli")
NOUN_IE = ("ie", "ia", "iam", "iach", "iami", "ím")

#: the shape `slovak.py` treats as an adjective plural when it has no list;
#: six letters at least, or `dní` and `sní` would be caught
FALLBACK = re.compile(r"^.{3,}[^" + VOWELS + r"]ní$")


#: nouns the fallback would catch that no family test can see
EXTRA_SOFT = ("kiahní", "lasagní")


def weak_verb(word: str, freq: dict[str, int]) -> bool:
    """A rarer verb the family test misses: `zvlní`, `nedoplní`, `zabudní`.

    Only asked of a word the fallback would catch, so the bar can be one
    sighting of the infinitive - an adjective never has one.
    """
    stem = word[:-1]
    if any(freq.get(stem + e, 0) for e in ("iť", "ieť", "ia", "ím")):
        return True
    return word.startswith("ne") and weak_verb(word[2:], freq)


def load_freq() -> dict[str, int]:
    freq: dict[str, int] = {}
    for line in FREQ.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isalpha():
            w = parts[0].lower()
            freq[w] = freq.get(w, 0) + int(parts[1])
    return freq


def long_before(stem: str) -> bool:
    """True when the syllable before the ending is long (rhythmic law)."""
    vowels = [i for i, ch in enumerate(stem) if ch in VOWELS]
    if not vowels:
        return False
    last = vowels[-1]
    if stem[last] in LONG:
        return True
    # ia ie iu ô are long too
    return stem[last] in "aeu" and last > 0 and stem[last - 1] == "i"


def family(freq: dict[str, int], stem: str, ends: tuple[str, ...]) -> tuple[int, int]:
    """(how many endings are in use, how often the whole family is seen)."""
    seen = [freq.get(stem + e, 0) for e in ends]
    return sum(n >= MIN_SEEN for n in seen), sum(seen)


def readings(word: str, freq: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Each family the word could belong to: {kind: (endings in use, total)}.

    Only families with enough endings in use are returned, so an empty dict
    means the word is none of these.
    """
    stem, last = word[:-1], word[-1]
    out: dict[str, tuple[int, int]] = {}
    lemma = stem + ("ý" if last == "í" else "y")
    a_n, a_sum = family(freq, stem, ADJ_LONG if last == "í" else ADJ_SHORT)
    if freq.get(lemma, 0) >= MIN_SEEN and a_n >= MIN_ENDINGS:
        out["adj"] = (a_n, a_sum + freq[lemma])
    v_n, v_sum = family(freq, stem, VERB)
    if last == "i" and stem.endswith("l"):
        # a past tense plural: stáli <- stál, stála, stálo, stáť
        p_n, p_sum = family(freq, stem, ("", "a", "o"))
        inf = freq.get(stem[:-1] + "ť", 0) + freq.get(stem[:-1] + "ieť", 0)
        if inf >= MIN_SEEN:
            v_n, v_sum = max(v_n, p_n + 1), v_sum + p_sum + inf
    if v_n >= MIN_ENDINGS:
        out["verb"] = (v_n, v_sum)
    n_n, n_sum = family(freq, stem, NOUN_IE)
    soft = stem[:-1] + SOFT_OF[stem[-1]]
    # a soft feminine noun: časť -> častí, chvíľa -> chvíli, vôľa -> vôli
    fem = freq.get(soft, 0) + freq.get(soft + "a", 0)
    # ... and one with a moving `e`: báseň -> básní, úroveň -> úrovní
    fem += freq.get(stem[:-1] + "e" + SOFT_OF[stem[-1]], 0)
    # a masculine noun's plural: pán -> páni, pirát -> piráti (`-ov` is no adjective's)
    masc = freq.get(stem + "ov", 0)
    if fem >= MIN_SEEN or masc >= MIN_SEEN:
        n_n, n_sum = max(n_n, MIN_ENDINGS), n_sum + fem + masc
    if n_n >= MIN_ENDINGS:
        out["noun"] = (n_n, n_sum)
    return out


def share(freq: dict[str, int], groups: dict[str, dict]) -> dict[str, float]:
    """How much of a family one `-í` form usually is, measured per kind.

    Family sizes alone mislead: `tvrdý` is used far more than `tvrdiť`, yet
    `tvrdí` is nearly always the verb, because the plural is a small slice of
    an adjective's twelve forms and `-í` a large slice of a verb's. So the
    slice is measured on the words that have only one reading.
    """
    out = {}
    for kind, rows in groups.items():
        num = sum(freq[w] for w, _ in rows)
        den = sum(total for _, total in rows)
        out[kind] = num / den if den else 0.0
    return out


def build(freq: dict[str, int]) -> dict:
    words = [w for w, n in freq.items()
             if n >= MIN_SEEN and len(w) >= 4 and re.search(r"[ntdl][ií]$", w)
             and not (w[-1] == "i" and not long_before(w[:-2]))]
    read = {w: readings(w, freq) for w in words}
    single: dict[str, list] = {"adj": [], "verb": [], "noun": []}
    for w, r in read.items():
        if len(r) == 1:
            (kind, (_n, total)), = r.items()
            single[kind].append((w, total))
    slice_of = share(freq, single)

    hard: list[str] = []
    twins: dict[str, dict[str, str]] = {}
    soft: list[str] = []
    for w, r in read.items():
        if "adj" in r and len(r) == 1:
            hard.append(w)
        elif "adj" in r:
            guess = {k: total * slice_of[k] for k, (_n, total) in r.items()}
            other = max((k for k in r if k != "adj"), key=guess.get)
            twins[w] = {"default": max(guess, key=guess.get), "other": other}
        elif FALLBACK.search(w) and (r or weak_verb(w, freq)):
            soft.append(w)
    print("slice of family that is the -i form: "
          + "  ".join(f"{k} {v:.3f}" for k, v in slice_of.items()))
    return {
        "version": 1,
        "comment": ("Hard adjective plurals (arogantní, zlatí, krásni). Built by "
                    "tools/build_sk_adj_plural.py from the frequency list - do "
                    "not hand-edit, rebuild instead. hard: always an adjective. "
                    "twins: also a verb or noun form; 'default' is the likelier "
                    "reading and slovak.py lets the word before overrule it. "
                    "soft: words the consonant+ni rule would wrongly catch."),
        "hard": sorted(hard),
        "twins": dict(sorted(twins.items())),
        "soft": sorted(set(soft) | set(EXTRA_SOFT)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="print the counts, write nothing")
    args = ap.parse_args(argv)
    freq = load_freq()
    data = build(freq)
    print(f"hard {len(data['hard'])}  twins {len(data['twins'])}  "
          f"soft {len(data['soft'])}")
    if not args.dry_run:
        OUT.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n",
                       encoding="utf-8")
        print(f"wrote {OUT.relative_to(ROOT)}  {OUT.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
