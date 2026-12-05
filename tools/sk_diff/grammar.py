"""Slovak grammar rules for the text sent to a letter-reading engine. Pure text: no audio, no engine imports.

Rule 1 - the rhythmic law, in its "do no harm" form. After a long syllable the adjective ending shortens
(krasny -> krasne, krasneho ...) and d/t/n before e stay HARD. The engine reads these hard by itself, but the
chain's soften() writes some -e forms soft (zvlastne -> zvlastňe). So the ONE action is: an -e token that is a
lexicon-confirmed adjective (lemma stem + y/acute y in data/sk_adjectives.json) AND that
tools.sk_diff.pos.decide() calls ADJ in the original sentence, and that the chain rewrote, has the consonant before the final e made
hard again (the rest of the chain's spelling is kept). -eho/-emu/-ej get no action (the tester's truth vote G / D12 still judges them). A token with
the grave e (an ear-proven fix) is never touched. ADV or abstain: the chain's output stays.

    grammar_fixes(text, engine, original) -> str

* A no-op unless engine == "supertonic", `original` (the sentence before the chain) is given, and the switch is on
  (environment SK_GRAMMAR, default DEFAULT_ON).
* A token is a candidate when it ends in d/t/n + eho/emu/ej/e and the syllable before that consonant is long
  (acute a e i o u y, acute l r, ia, ie, iu, o with circumflex), with at most two consonants in between.
* Idempotent.

The lexicon data/sk_adjectives.json is a sorted list of adjective lemmas, built once by `python grammar.py --build`
from the kaikki dump and the ADJ lemmas of the UD treebank TRAIN file (dev and test stay held out).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEXICON_PATH = ROOT / "data" / "sk_adjectives.json"
KAIKKI_PATH = ROOT / "data" / "sources" / "kaikki.org-dictionary-Slovak.jsonl"
TRAIN_GLOB = "sk_snk-ud-*train*.conllu"

# Environment switch. SK_GRAMMAR=0 turns the rule off, SK_GRAMMAR=1 on; unset = DEFAULT_ON.
DEFAULT_ON = "0"

_VOWELS = "aeiouyáäéíóôúý"
_CAND = re.compile(
    "^(?P<head>.*(?:[áéíóúýĺŕô]|ia|ie|iu)[^" + _VOWELS + "ĺŕ]{0,2})(?P<c>[dtn])(?P<end>eho|emu|ej|e)$"
)
_WORD = re.compile(r"\w+", re.UNICODE)
_SOFT_TO_HARD = {"ň": "n", "Ň": "N", "ť": "t", "Ť": "T", "ď": "d", "Ď": "D"}

# Non-adjective tokens in -eho / -emu after a long syllable in the treebank (derived with
# `python grammar.py --stoplist`; train gave "dielneho", the determiner "ziadneho" was added after the negative
# control found it in dev, "ziadnemu" is its sibling): they get no spelling even without a lexicon hit.
STOPLIST = frozenset({"dielneho", "žiadneho", "žiadnemu"})

_state: dict = {}


def enabled() -> bool:
    return os.environ.get("SK_GRAMMAR", DEFAULT_ON).strip() not in ("0", "", "false", "off", "no")


def candidate(token: str):
    """(stem incl. the consonant, ending) when the token is a candidate, else None."""
    m = _CAND.match(token.lower())
    if not m:
        return None
    end = m.group("end")
    return token.lower()[: len(token) - len(end)], end


def _lexicon() -> frozenset:
    if "lex" not in _state:
        try:
            _state["lex"] = frozenset(json.loads(LEXICON_PATH.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            _state["lex"] = frozenset()
    return _state["lex"]


def _classify(tokens: list[str], i: int):
    from tools.sk_diff import pos          # lazy: numpy + the model only when an -e form shows up
    return pos.decide(tokens, i)[0]


def has_lemma(stem: str, lexicon) -> bool:
    # D12: only a lemma stem + SHORT "y" (krásny) shortens after a long syllable. A lemma in -ý (úplný) keeps its
    # long ending (úplné), so a -ne/-te/-de form of it is the adverb (soft) and never triggers G.
    return (stem + "y") in lexicon


def is_adjective_site(word: str, tokens: list[str], i: int, lexicon, classify, *, strict: bool = False):
    """(candidate stem, ending) when the rule applies to `word` (tokens[i] of the original sentence), else None.

    strict=True demands the lexicon hit also for -eho / -emu (the tester's truth vote uses it)."""
    c = candidate(word)
    if c is None or "è" in word.lower():
        return None
    stem, end = c
    hit = has_lemma(stem, lexicon)
    if end in ("eho", "emu"):
        if not hit and (strict or word.lower() in STOPLIST):
            return None
    elif not hit:
        return None
    if end == "e" and classify(tokens, i) != "ADJ":
        return None
    return stem, end


def grammar_fixes(text: str, engine: str, original: str | None = None, *, lexicon=None, classify=None) -> str:
    """Do-no-harm rule: an -e adjective form (lexicon hit, pos.decide ADJ) that the chain rewrote - soften() writes
    n/t/d soft, so zvlastne became zvlastňe - gets its consonant made hard again (n, t, d). Nothing else is ever changed:
    -eho/-emu/-ej forms and tokens already carrying the grave e (an ear-proven fix) are left alone."""
    if engine != "supertonic" or not text or original is None or not enabled():
        return text
    lex = _lexicon() if lexicon is None else lexicon
    if not lex:
        return text
    clf = classify or _classify
    out_words = list(_WORD.finditer(text))
    src_words = [m.group() for m in _WORD.finditer(original)]
    if len(src_words) != len(out_words):          # the chain split or joined words: no safe alignment
        return text
    toks = _tokens(original)
    where = [k for k, t in enumerate(toks) if t[0].isalnum() or t[0] == "_"]
    pieces, last = [], 0
    for j, m in enumerate(out_words):
        o = src_words[j]
        w = m.group()
        if len(w) < 2 or w[-1] != "e" or w[-2] not in _SOFT_TO_HARD or "è" in w or j >= len(where):
            continue
        c = candidate(o)
        if c is None or c[1] != "e":
            continue
        if is_adjective_site(o, toks, where[j], lex, clf) is None:
            continue
        pieces.append(text[last:m.start()])
        pieces.append(w[:-2] + _SOFT_TO_HARD[w[-2]] + "e")     # only the consonant before the final e
        last = m.end()
    if not pieces:
        return text
    pieces.append(text[last:])
    return "".join(pieces)


def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", s, flags=re.UNICODE)


# ------------------------------------------------------------------ building the data
def build_lexicon(kaikki: Path = KAIKKI_PATH, root: Path | None = None) -> list[str]:
    out: set[str] = set()
    for line in open(kaikki, encoding="utf-8"):
        d = json.loads(line)
        if d.get("pos") != "adj" or not d.get("word", "").isalpha():
            continue
        if any("form_of" in s or "alt_of" in s for s in d.get("senses", [])):
            continue
        out.add(d["word"].lower())
    for p in sorted((root or ROOT / "data" / "sources").glob(TRAIN_GLOB)):
        for line in open(p, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) > 3 and c[0].isdigit() and c[3] == "ADJ" and c[2].isalpha():
                out.add(c[2].lower())
    return sorted(out)


def derive_stoplist(root: Path | None = None) -> list[str]:
    """Train tokens in -eho/-emu after a long syllable that the treebank never tags ADJ."""
    adj, non = set(), set()
    for p in sorted((root or ROOT / "data" / "sources").glob(TRAIN_GLOB)):
        for line in open(p, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) > 3 and c[0].isdigit():
                cd = candidate(c[1])
                if cd and cd[1] in ("eho", "emu"):
                    (adj if c[3] == "ADJ" else non).add(c[1].lower())
    return sorted(non - adj)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--build" in argv:
        lex = build_lexicon()
        LEXICON_PATH.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
        print(f"{len(lex)} adjective lemmas -> {LEXICON_PATH}")
        return 0
    if "--stoplist" in argv:
        print(derive_stoplist())
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
