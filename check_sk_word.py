"""Why is this Slovak word read wrong?  ->  .venv/Scripts/python.exe check_sk_word.py satelitoch

A word can go soft in two different places, and the two need opposite fixes:

  1. espeak-ng says soft, so `slovak.py` writes the soft letter itself. The
     word arrives at the engine already spelled `saťelitoch`. One line in
     `data/sk_hard_words.json` stops it.

  2. espeak-ng says hard, so the app passes the word through unchanged - and
     Supertonic still softens it, because plain `ti` and `ni` are soft in
     Slovak and it has no way to know this word is a loan word. No list can
     reach that. The only lever is the spelling, so it needs a Dictionary
     entry.

This script says which one you are looking at, and suggests the respelling
when there is one to suggest.

`y` is the whole trick for case 2: Slovak reads `ny ty dy ly` hard and
`ni ti di li` soft, while `y` and `i` sound the same. So `kognytývny` is the
correct spelling of the sounds `kognitívny` is supposed to make. There is no
matching trick before `e` - Slovak has no hard-e letter - so a word softened
on `ne te de le` gets no suggestion here, and may not be fixable this way.
"""

from __future__ import annotations

import sys

import slovak

#: the IPA espeak-ng writes when it has decided a consonant is soft
SOFT_IPA = ("tʲ", "dʲ", "ɲ", "ʎ")

#: soft pair -> the hard spelling of the same sounds. Only `i` has one.
HARD_SWAP = {"ni": "ny", "ti": "ty", "di": "dy", "li": "ly",
             "ní": "ný", "tí": "tý", "dí": "dý", "lí": "lý"}


def hard_respelling(word: str) -> str | None:
    """The `y` spelling of `word`, or None when nothing can be swapped."""
    out = word
    for soft, hard in HARD_SWAP.items():
        out = out.replace(soft, hard).replace(soft.title(), hard.title())
    return out if out != word else None


def classify(word: str) -> dict:
    """The whole verdict on one word, as data rather than as printed lines.

    `report()` below is nothing but this dictionary read out loud. It is split
    that way so a batch tool can classify thousands of words without parsing
    console text - `tools/measure_sk.py` is the caller that needed it.

    `case` is one of:

        no_espeak   espeak-ng is not installed, so there is no verdict
        handled     a `hard_stems` entry already fixes the word both ways
        case1       the app writes the soft letter itself; a stem stops it
        case2       the app already sends hard letters and Supertonic softens
                    them anyway; only a Dictionary respelling can reach it

    `respell` is that suggestion, and `unfixable_e` marks the words where none
    exists because the soft sound sits before `e`.
    """
    ipa = slovak._phonemize([word])
    if ipa is None:
        return {"word": word, "case": "no_espeak", "espeak_ipa": None,
                "written": None, "espeak_soft": False, "stem": None,
                "respell": None, "unfixable_e": False}

    ipa = ipa[0].strip()
    written = slovak.soften(word)
    is_hard, boundary = slovak._hard_match(word)
    out = {"word": word, "espeak_ipa": ipa, "written": written,
           "espeak_soft": any(s in ipa for s in SOFT_IPA),
           "stem": None, "respell": None, "unfixable_e": False}

    # A `hard_stems` match is not CASE 1 or CASE 2 - it is already handled,
    # both ways at once. The list keeps espeak-ng's verdict from mattering
    # at all, and `soften()` also rewrites the word's own `i`/`í` to `y`/`ý`
    # (`slovak._harden_word`) so Supertonic's own default softening of
    # plain `ti ni di li` cannot touch it either. There is nothing left to
    # add to the Dictionary for this word.
    if is_hard and boundary is None:
        return out | {"case": "handled"}

    if written != word:
        return out | {"case": "case1", "stem": word[: max(4, len(word) - 3)]}

    swap = hard_respelling(word)
    return out | {"case": "case2", "respell": swap, "unfixable_e": swap is None}


def report(word: str) -> None:
    v = classify(word)
    if v["case"] == "no_espeak":
        print(f"{word}: espeak-ng is not available, so nothing can be said.")
        return

    print(f"word            {word}")
    print(f"espeak-ng says  {v['espeak_ipa']}")
    print(f"app writes      {v['written']}")
    print()

    if v["case"] == "handled":
        print("Already handled - this word matches a hard_stems entry in")
        print("data/sk_hard_words.json, which keeps the consonant hard AND")
        print("rewrites soft-looking i/í to y/ý so Supertonic reads it hard.")
        print(f"Resulting spelling: {v['written']}")
        return

    if v["case"] == "case1":
        print("CASE 1 - the app is adding the softness itself.")
        print("Fix: add a stem to data/sk_hard_words.json, then restart the app.")
        print(f'Suggested stem: "{v["stem"]}"   (it also covers the other forms)')
        return

    # espeak may well have said soft here - an exception in
    # data/sk_hard_words.json has already neutralised it. Either way the
    # engine receives the hard spelling, so the list has nothing left to give.
    if v["espeak_soft"]:
        print("(espeak said soft; an exception in data/sk_hard_words.json"
              " already stops it)")
    print("CASE 2 - the app already sends the hard spelling.")
    print("Anything still soft is Supertonic reading the plain letters.")
    if v["respell"]:
        print(f"Fix: add a Dictionary entry   {word} -> {v['respell']}")
        print("Preview it in the Dictionary tab before you trust it.")
    else:
        print("No letter fix exists: the soft sound is before 'e', and Slovak")
        print("has no hard-e letter. On Piper this word is already correct -")
        print("it reads raw IPA, so slovak.to_ipa() spells the sounds out.")
        print("Supertonic takes letters only, so there it stays wrong.")
        print("See README, 'Before e: fixed on Piper, still broken on")
        print("Supertonic'.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__.splitlines()[0])
    for w in sys.argv[1:]:
        report(w)
        print("-" * 60)
