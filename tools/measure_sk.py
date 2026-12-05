"""Measure Slovak words against espeak-ng and the pronunciation lexicons.

    .venv/Scripts/python.exe tools/measure_sk.py            # S1 + S2 words
    .venv/Scripts/python.exe tools/measure_sk.py --mine 5000

The question this answers, word by word: **where does espeak-ng soften a
consonant that a published source says is hard?** Those words, and only those,
are what the layer is allowed to ship - the seed file's own rule.

Four sources, and each is trusted for a different thing:

    espeak-ng   the incumbent. What the app believes today.
    S1          WikiPron Slovak. Tokenised IPA that writes `c ɟ ɲ ʎ` where a
                consonant is soft, so hard and soft are recorded, not guessed.
    S2          Wiktionary's hand-marked respellings (`hoTel`, `TeLefón`) and
                its `t=loan` flag. A human said so, which is the best evidence
                there is.
    S3          WikiPron Czech, reached through a small suffix map. Czech is
                evidence about `di ti ni li` **only**, never about `de te ne
                le`: Czech spells the soft-e case `dě tě ně`, so a hard Czech
                `te` is a fact about Czech orthography and says nothing at all
                about the Slovak word.

Counting, not position-matching, decides - the same bargain `slovak.py`
already strikes. A word whose soft marks cannot be lined up with its plain
letters is reported as `mixed` and left for the ear rather than guessed at.
`desaťboj` is the honest example: its written `ť` voices to `dʲ` before the
`b`, so the transcription holds two soft `d` phones where the spelling offers
one softenable `d`. Guessing which is which would mean shipping a coin-flip,
so `mixed` words are simply never shipped.

Writes `data/sk_measure_report.json`. Reads nothing the user owns.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import check_sk_word                                       # noqa: E402
import slovak                                              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "data" / "sources"
REPORT = ROOT / "data" / "sk_measure_report.json"
#: WORDS is the A-Z vocabulary; FREQ is the S4 frequency list, ordering only.
#: --mine draws from FREQ, never from WORDS (see ab_render for why).
WORDS = ROOT / "data" / "words" / "sk.txt"
FREQ = ROOT / "data" / "sources" / "sk_freq_2018.txt"

#: base letter -> the phone each source writes when that letter went soft.
#: espeak-ng uses a palatalisation diacritic, WikiPron a true palatal letter.
SOFT_ESPEAK = {k: v[1] for k, v in slovak.SOFT.items()}
SOFT_LEX = {"t": "c", "d": "ɟ", "n": "ɲ", "l": "ʎ"}

#: Slovak -> Czech, suffix pairs only. No fuzzy matching: a cognate that needs
#: more than a vowel length and one ending swap is not a cognate we can trust.
CS_SUFFIX = (
    ("cia", "ce"),          # tendencia -> tendence
    ("ny", "ni"),           # kognitivny -> kognitivni
    ("ny", "ny"),
    ("ia", "ie"),
    ("ier", "yr"),          # inzinier -> inzenyr
    ("", ""),               # satelit, delta, motel, integrita
)


def _flat(word: str) -> str:
    """Lower case with the vowel lengths dropped.

    Slovak and Czech mark length differently on the same loan word
    (`nikotín` / `nikotin`), and length is not what is being asked about.
    """
    low = unicodedata.normalize("NFD", word.lower())
    return "".join(c for c in low if unicodedata.category(c) != "Mn")


def flat_fallback(exact: dict, word: str):
    """Look a word up, then try again without its vowel lengths.

    Slovak is often typed without diacritics, and a source keyed on the
    correctly spelled word would otherwise have nothing to say about
    `kognitivny`. The exact spelling always wins.
    """
    if word in exact:
        return exact[word]
    flat = _flat(word)
    for key, value in exact.items():
        if _flat(key) == flat:
            return value
    return None


def load_tsv(path: Path) -> dict[str, list[str]]:
    """word -> IPA tokens. The first transcription of a word wins."""
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            word, _, ipa = line.rstrip("\n").partition("\t")
            if word and ipa:
                out.setdefault(word.lower(), ipa.split())
    return out


def soft_counts_tokens(tokens: list[str]) -> dict[str, int]:
    """Soft phones per base letter, from space-separated IPA.

    Compares whole tokens on purpose. `tisíc` is `c i s iː t͡s`, and a
    substring search for `c` would find the affricate too and call the word
    twice as soft as it is.
    """
    return {base: sum(1 for t in tokens if t == mark)
            for base, mark in SOFT_LEX.items()}


def soft_counts_espeak(ipa: str) -> dict[str, int]:
    """Soft phones per base letter, from espeak's unspaced IPA."""
    return {base: ipa.count(mark) for base, mark in SOFT_ESPEAK.items()}


def already_soft(word: str) -> dict[str, int]:
    """How many soft letters the spelling already carries.

    `atraktívnosť` ends in a written `ť`. Every transcription of it holds two
    soft `t` phones, but only one of them is a decision - the other is spelled
    out. Counting it as a claim about the `tí` made the word unexplainable, so
    both sides of the comparison drop it first.
    """
    low = word.lower()
    return {base: low.count(soft) for base, (soft, _m) in slovak.SOFT.items()}


def targets(word: str, vowels: str = slovak.FRONT) -> dict[str, list[int]]:
    """Where each base letter sits before a front vowel - the softenable spots."""
    low = word.lower()
    return {base: [i for i in slovak._positions(low, base)
                   if low[i + 1] in vowels]
            for base in slovak.SOFT}


def cs_index(cs: dict[str, list[str]]) -> dict[str, tuple[str, list[str]]]:
    """Czech words keyed by their length-stripped spelling, built once.

    Once, because the alternative is 63 000 comparisons per Slovak word.
    """
    out: dict[str, tuple[str, list[str]]] = {}
    for word, tokens in cs.items():
        out.setdefault(_flat(word), (word, tokens))
    return out


def cs_cognate(word: str,
               index: dict[str, tuple[str, list[str]]]
               ) -> tuple[str, list[str]] | None:
    """The Czech spelling of a Slovak loan word, or None."""
    flat = _flat(word)
    for sk_end, cs_end in CS_SUFFIX:
        if sk_end and not flat.endswith(sk_end):
            continue
        want = flat[: len(flat) - len(sk_end)] + cs_end if sk_end else flat
        hit = index.get(want)
        if hit:
            return hit
    return None


def judge(word: str, espeak: str, s1: list[str] | None,
          s3: tuple[str, list[str]] | None, s2: dict | None) -> dict:
    """What each source says about each softenable letter of one word.

    Returns the per-letter tallies plus a word-level verdict:

        lex_harder  a source says hard where espeak said soft - the words the
                    layer exists for
        agree       every source that covers the word agrees with espeak
        lex_softer  a source says soft where espeak said hard; espeak is being
                    generous and the layer must not touch the word
        conflict    two sources disagree with each other
        mixed       the soft marks outnumber the plain letters, so nothing can
                    be lined up - a transcription we do not understand
        unknown     no source covers the word
    """
    tg = targets(word)
    spelled = already_soft(word)
    esp = {b: max(0, n - spelled[b])
           for b, n in soft_counts_espeak(espeak).items()}
    claims: dict[str, dict[str, int]] = {}

    if s1:
        got = {b: max(0, n - spelled[b])
               for b, n in soft_counts_tokens(s1).items() if tg[b]}
        if got:
            claims["S1"] = got
    if s3:
        # Czech only speaks about the `i` positions - see the module docstring.
        # A Czech word that covers none of them is silence, not agreement, so
        # the empty claim is dropped rather than recorded: `delta` has only a
        # `de`, and calling Czech a witness there would make espeak look
        # confirmed by a source that never spoke.
        #
        # The letter must also line up. `kognitívny` has one softenable `n`
        # (in `kogni-`) while Czech `kognitivní` has two, the second being its
        # soft `-ní` ending, which Slovak spells `-ny` and reads hard. One soft
        # mark against one target would then "agree" about the wrong `n`. So a
        # letter whose count of softenable spots differs between the two words
        # is dropped: the words are cognates, but that letter is not.
        i_only = targets(word, "ií")
        cs_target = targets(s3[0], "ií" + "ě")
        cs_spelled = already_soft(s3[0])
        cs_soft = soft_counts_tokens(s3[1])
        got = {b: max(0, cs_soft[b] - cs_spelled[b]) for b in cs_soft
               if i_only[b] and len(cs_target[b]) == len(i_only[b])}
        if got:
            claims["S3"] = got
    if s2 and s2.get("respell"):
        # An uppercase letter in the respelling is an editor saying "hard
        # here", so the soft count for that letter is its targets minus the
        # marks. `hoTel` -> t has one target and one mark, so zero soft.
        marks = {b: s2["respell"].count(b.upper()) for b in slovak.SOFT}
        got = {b: max(0, len(tg[b]) - marks[b])
               for b in slovak.SOFT if marks[b] and tg[b]}
        if got:
            claims["S2"] = got

    harder = softer = False
    for name, got in claims.items():
        for base, n_soft in got.items():
            if n_soft > len(tg[base]):
                return {"targets": {k: v for k, v in tg.items() if v},
                        "espeak_soft": {k: v for k, v in esp.items() if v},
                        "claims": claims, "verdict": "mixed"}
            if n_soft < esp[base]:
                harder = True
            elif n_soft > esp[base]:
                softer = True

    if not claims:
        verdict = "unknown"
    elif harder and softer:
        verdict = "conflict"
    elif harder:
        verdict = "lex_harder"
    elif softer:
        verdict = "lex_softer"
    else:
        verdict = "agree"

    # Two sources disagreeing with each other outranks either of them agreeing
    # with espeak: it means the evidence itself is unsettled, and an unsettled
    # word is a question for the ear rather than a word to ship.
    for base in slovak.SOFT:
        said = {got[base] for got in claims.values() if base in got}
        if len(said) > 1:
            verdict = "conflict"
            break

    return {"targets": {k: v for k, v in tg.items() if v},
            "espeak_soft": {k: v for k, v in esp.items() if v},
            "claims": claims, "verdict": verdict}


#: how much of a word has to match before two words are treated as forms of
#: the same one. Six characters is a guess, and it is allowed to be: a wrong
#: group only ever *withholds* a word from shipping, never ships one.
PARADIGM_KEY = 6


def paradigm_conflicts(rows: dict[str, dict]) -> int:
    """Flag words whose own paradigm contradicts them.

    S1 is scraped from Wiktionary, so it carries the odd human slip. The one
    found by hand is `jedenásť` transcribed with a hard `d` and `jedenásty`
    with a soft one - the same word, two answers. Neither reads as a conflict
    on its own, because each has only one source and that source agrees with
    itself.

    So the words are grouped by their first few letters and a group that
    disagrees about a letter marks every member `conflict`. That is what sends
    both spellings to the ear instead of shipping the coin-flip.
    """
    groups: dict[str, list[str]] = {}
    for word in rows:
        flat = _flat(word)
        groups.setdefault(flat[:PARADIGM_KEY], []).append(word)

    flagged = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        for base in slovak.SOFT:
            said = set()
            for word in members:
                row = rows[word]
                if not row["targets"].get(base):
                    continue
                for got in row["claims"].values():
                    if base in got:
                        # Soft or not, rather than how many: two forms of one
                        # word differ in length, so the counts legitimately do.
                        said.add(got[base] > 0)
            if len(said) > 1:
                for word in members:
                    if rows[word]["verdict"] != "conflict":
                        rows[word]["verdict"] = "conflict"
                        rows[word]["conflict_with"] = sorted(
                            m for m in members if m != word)
                        flagged += 1
                break
    return flagged


def candidates(s1: dict, s2: dict, mine: int) -> list[str]:
    """Every word worth asking about, in one deduplicated list."""
    words = {w for w in s1 if slovak._candidate(w)}
    words |= {w for w in s2 if slovak._candidate(w)}
    if mine:
        if not FREQ.exists():
            raise SystemExit(
                f"{FREQ.name} is missing - run tools/fetch_sk_sources.py"
                " first (source S4), then re-run with --mine.")
        with FREQ.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= mine:
                    break
                # S4 lines are `word count`; the count stays behind.
                w, _, _ = line.strip().partition(" ")
                if w.isalpha():
                    words.add(w.lower())
    return sorted(words)


def phonemize_all(words: list[str], chunk: int = 1000) -> dict[str, str]:
    """espeak for every word, in batches - one call per word is far slower."""
    out: dict[str, str] = {}
    for i in range(0, len(words), chunk):
        batch = words[i:i + chunk]
        got = slovak._phonemize(batch)
        if got is None:
            return {}
        out.update(zip(batch, (g.strip() for g in got)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mine", type=int, default=0, metavar="N",
                    help="also mine the first N words of the frequency list"
                    " (source S4)")
    ap.add_argument("--words", nargs="*", help="measure just these words")
    args = ap.parse_args(argv)

    s1 = load_tsv(SOURCES / "slk_latn_broad.tsv")
    s3 = cs_index(load_tsv(SOURCES / "ces_latn_narrow.tsv"))
    s2 = {k.lower(): v for k, v in
          json.loads((SOURCES / "sk_ipa_marks.json").read_text("utf-8")).items()}
    print(f"sources: S1 {len(s1)}  S2 {len(s2)}  S3 {len(s3)}")

    words = [w.lower() for w in args.words] if args.words \
        else candidates(s1, s2, args.mine)
    print(f"candidates: {len(words)}")

    espeak = phonemize_all(words)
    if not espeak:
        print("espeak-ng is not available, so nothing can be measured.",
              file=sys.stderr)
        return 2

    rows: dict[str, dict] = {}
    tally: dict[str, int] = {}
    for w in words:
        v = judge(w, espeak[w], s1.get(w) or flat_fallback(s1, w),
                  cs_cognate(w, s3), s2.get(w) or flat_fallback(s2, w))
        tally[v["verdict"]] = tally.get(v["verdict"], 0) + 1
        # An unknown word is still worth a line when espeak softens it. No
        # source contradicts espeak there, so espeak's answer stands - and a
        # stem built for another word must not be allowed to capture it.
        # `nikam` is the case: a 4-letter loan stem `nika` would have reached
        # it, and nothing in the sources would have objected.
        if v["verdict"] == "unknown" and not v["espeak_soft"]:
            continue
        v["espeak"] = espeak[w]
        rows[w] = v

    flagged = paradigm_conflicts(rows)
    if flagged:
        print(f"paradigm conflicts: {flagged} words contradicted by their own"
              " other forms")
    # Counted again rather than adjusted: the pass moves words between
    # verdicts, so a tally kept by hand would say `agree` about a word that
    # has just become a conflict.
    tally = {"unknown": tally.get("unknown", 0)}
    for row in rows.values():
        tally[row["verdict"]] = tally.get(row["verdict"], 0) + 1

    # The full CASE-1/CASE-2 verdict costs an espeak call and a `soften()` per
    # word, so it is spent only where a source actually disagreed with espeak.
    interesting = [w for w, v in rows.items()
                   if v["verdict"] in ("lex_harder", "conflict")]
    for w in interesting:
        c = check_sk_word.classify(w)
        rows[w] |= {k: c[k] for k in
                    ("case", "stem", "respell", "unfixable_e")}

    REPORT.write_text(json.dumps(
        {"meta": {"candidates": len(words), "recorded": len(rows),
                  "tally": tally, "sources": {"S1": len(s1), "S2": len(s2),
                                              "S3": len(s3)}},
         "words": rows}, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")

    print(f"verdicts: {tally}")
    cases: dict[str, int] = {}
    for w in interesting:
        k = rows[w].get("case", "?")
        if rows[w].get("unfixable_e"):
            k += "/e"
        cases[k] = cases.get(k, 0) + 1
    print(f"of the {len(interesting)} espeak disagreements: {cases}")
    print(f"wrote {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
