"""Turn S5/S6 into `data/sk_nouns_a.json`.

    .venv/Scripts/python.exe tools/build_sk_nouns.py

`normalize.py`'s ordinal rule 2 says a nominative noun's gender off its last
letter, and `-a` is the one ending that lies: feminine (`osoba`), a small
masculine class (`hrdina`), and every oblique case of a masculine consonant
noun (`chlapa`, genitive of `chlap`) all end in `-a`. This file is the fix -
a real classification of `-a` words into `m` (masculine nominative), `n`
(neuter - only `dievča`-type nouns, whose accusative equals their nominative),
and `x` (an oblique form; the ordinal must stay digits). Feminine is not a key
here: it is the module's existing default, so a word this file never mentions
behaves exactly as it does today.

Classification is per word FORM, not per lemma, because that is what the
ordinal rule actually sees. S5 (the UD_Slovak-SNK treebank) supplies real
`(lemma, case, gender)` observations; S6 (kaikki.org's Wiktionary extraction)
supplies a lemma's gender directly, since a dictionary headword already is the
nominative singular. `derive()`'s two rules only ever synthesize class `x` -
over-generating is safe there, because `x` never asserts a gender, it only
refuses to guess, which is what an unclassified `-a` word already keeps as its
digits-only fallback.

Three refusals decide the close calls, in order: a real or lexicon nominative
observation beats a merely-derived oblique guess for the same spelling; a form
S5 and S6 disagree about is dropped rather than guessed; and a feminine
observation is used only to keep that spelling out of `x` - it is never itself
shipped, because feminine is what an unlisted word already does.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "data" / "sources"
OUT = ROOT / "data" / "sk_nouns_a.json"

S5_FILES = ("sk_snk-ud-train.conllu", "sk_snk-ud-dev.conllu", "sk_snk-ud-test.conllu")
S6_FILE = "kaikki.org-dictionary-Slovak.jsonl"

_S5_GENDER = {"Masc": "m", "Fem": "f", "Neut": "n"}
_S6_GENDER = {"m": "m", "m-an": "m", "m-in": "m", "f": "f", "n": "n"}
_OBLIQUE_CASES = frozenset(("Gen", "Dat", "Acc", "Loc", "Ins"))
#: A masculine lemma ending in one of these is already a vowel stem (`hrdina`,
#: `kolega`) and is handled by its own nominative observation, not derived.
_VOWELS = frozenset("aáäeéiíoóôuúyý")


def _feats(field: str) -> dict[str, str]:
    if field == "_":
        return {}
    out = {}
    for part in field.split("|"):
        k, _, v = part.partition("=")
        out[k] = v
    return out


def _s5_tokens():
    """Yield (form, lemma, case, gender) for every NOUN, Number=Sing token."""
    for name in S5_FILES:
        path = SOURCES / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 6 or "-" in cols[0] or "." in cols[0]:
                    continue
                if cols[3] != "NOUN":
                    continue
                feats = _feats(cols[5])
                if feats.get("Number") != "Sing":
                    continue
                gender = _S5_GENDER.get(feats.get("Gender"))
                case = feats.get("Case")
                if not gender or not case:
                    continue
                yield cols[1].lower(), cols[2].lower(), case, gender


def load_s5():
    """lemma -> genders seen anywhere; and, for `-a` forms only, nom/obl
    observations for that exact spelling."""
    lemma_genders: dict[str, set[str]] = {}
    by_form: dict[str, dict[str, list]] = {}
    for form, lemma, case, gender in _s5_tokens():
        lemma_genders.setdefault(lemma, set()).add(gender)
        if not form.endswith("a"):
            continue
        d = by_form.setdefault(form, {"nom": [], "obl": []})
        if case == "Nom":
            d["nom"].append((lemma, gender))
        elif case in _OBLIQUE_CASES:
            d["obl"].append((lemma, gender, case))
    return lemma_genders, by_form


def classify_s5_form(obs: dict) -> str | None:
    """A single form's nom/obl observations -> 'm'/'f'/'n'/'x'/None.

    A neuter accusative is not evidence of an oblique form: Slovak neuters
    have nominative == accusative, so `dievča` is observed as both Nom and
    Acc of the same lemma. Dropping that Acc observation is what lets it
    classify as neuter instead of falling through to "anything else".
    """
    nom, obl = obs["nom"], obs["obl"]
    nom_set = set(nom)
    obl = [(lemma, gender, case) for lemma, gender, case in obl
           if not (case == "Acc" and gender == "n" and (lemma, gender) in nom_set)]
    if nom and len({g for _, g in nom}) == 1 and not obl:
        return nom[0][1]
    if obl and not nom:
        return "x"
    return None


def load_s6():
    """word -> class (only where every entry for that spelling agrees); and
    word -> genders seen, for the derivation step below (every noun, not just
    `-a` ones - most masculine and neuter lemmas do not end in `a`)."""
    path = SOURCES / S6_FILE
    per_word: dict[str, set[str]] = {}
    if not path.exists():
        return {}, {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("pos") != "noun":
                continue
            word = entry.get("word", "")
            if not word or " " in word:
                continue
            word = word.lower()
            cls = None
            for ht in entry.get("head_templates", []):
                if not str(ht.get("name", "")).startswith("sk-noun"):
                    continue
                cls = _S6_GENDER.get(ht.get("args", {}).get("1"))
                if cls:
                    break
            if cls:
                per_word.setdefault(word, set()).add(cls)
    # Two lemmas spelled the same that disagree on gender are unusable -
    # dropped here rather than guessed, same as the S5/S6 disagreement rule.
    s6_class = {w: next(iter(cs)) for w, cs in per_word.items() if len(cs) == 1}
    return s6_class, per_word


def derive_x(lemma_genders: dict[str, set[str]]) -> set[str]:
    """Synthetic oblique `-a` forms of masculine and neuter lemmas.

    Only ever produces class `x`, so a lemma that is ambiguous elsewhere is
    still safe to use here - the worst it can do is leave a real word's
    ordinal as digits, which is also what an unclassified word already does.
    """
    out = set()
    for lemma, genders in lemma_genders.items():
        if "m" in genders and lemma and lemma[-1] not in _VOWELS:
            out.add(lemma + "a")
        if "n" in genders and lemma.endswith("o"):
            out.add(lemma[:-1] + "a")
    return out


def classify() -> tuple[set[str], set[str], set[str]]:
    lemma_genders_s5, by_form_s5 = load_s5()
    s6_class, lemma_genders_s6 = load_s6()

    lemma_genders_all: dict[str, set[str]] = {}
    for lemma, genders in lemma_genders_s5.items():
        lemma_genders_all.setdefault(lemma, set()).update(genders)
    for lemma, genders in lemma_genders_s6.items():
        lemma_genders_all.setdefault(lemma, set()).update(genders)
    derived = derive_x(lemma_genders_all)

    sig_a = {form: cls for form, obs in by_form_s5.items()
             if (cls := classify_s5_form(obs))}
    sig_b = {form: cls for form, cls in s6_class.items() if form.endswith("a")}

    m_out, n_out, x_out = set(), set(), set()
    for form in set(sig_a) | set(sig_b) | derived:
        a, b = sig_a.get(form), sig_b.get(form)
        if a is not None and b is not None and a != b:
            continue                          # the two sources disagree
        # Rule 1: a real or lexicon NOMINATIVE beats a derived oblique for
        # the same spelling, so it is checked before the `derived` set below.
        nominal = a if a in ("m", "f", "n") else b
        if nominal == "m":
            m_out.add(form)
        elif nominal == "n":
            n_out.add(form)
        elif nominal == "f":
            continue                          # today's default; not shipped
        elif a == "x" or form in derived:
            x_out.add(form)
    return m_out, n_out, x_out


def main() -> int:
    m_out, n_out, x_out = classify()
    OUT.write_text(json.dumps(
        {"m": sorted(m_out), "n": sorted(n_out), "x": sorted(x_out)},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"m: {len(m_out)}   n: {len(n_out)}   x: {len(x_out)}")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
