"""Turn the measurement report into `data/sk_hard_words.json`.

    .venv/Scripts/python.exe tools/build_sk_data.py --dry-run
    .venv/Scripts/python.exe tools/build_sk_data.py

Only words that `tools/measure_sk.py` marked `lex_harder` can get here - espeak
softens them and a published source says they are hard. Of those, a word ships
when **two** independent sources agree; one source alone is held back for the
ear. The rule is the seed file's own, only now it can be applied to thousands
of words instead of twelve.

Two things this has to get right, because `hard_stems` is matched as a prefix
and a prefix is a blunt instrument.

**How short a stem may be.** A stem exists to cover every inflected form, so
it must stop before the ending - but `delta` cut back to its hard consonant is
`de`, and a `de` prefix would harden a third of the language. So the cut keeps
everything up to and including the vowel after the last softenable consonant,
and never goes below `MIN_STEM` characters. A word shorter than that ships
whole, which costs coverage of its other forms and is the right trade: the
hand-written seed made exactly this choice for `delta` and `motel`.

**What a stem must not capture.** Every candidate is checked against every
measured word that is genuinely soft. `kognitiv` may not also match a word the
lexicons say softens. A stem that collides is rejected and recorded with the
word that rejected it, never silently dropped - a later session has to be able
to see what was refused and why.

**Exact forms beat a prefix, so they are preferred.** S6 - the kaikki.org
extraction of English Wiktionary - carries a real inflection table for 11,490
Slovak lemmas, 25.7 forms each. Where a shipping word has one, its forms are
written to `hard_words` and matched **whole**.

**The prefix stays unless it is shown to be wrong**, and that was measured
rather than assumed. Replacing every stem with its dictionary forms was tried
first and it is a net loss: over the 46,040 candidate words in the first
120,000 of the frequency list, the stems harden 465 and the forms 314. A
table lists a lemma's own inflections and not the words derived from it, so
`abdik` covers `abdikovať` and a form list does not.

So a stem is dropped only when it reaches a word that is not part of its
family - `strays` below - and then the family is enumerated instead of
guessed. Nine stems went that way, and one of them is the fault this was
written for: `neuro`, built for `neuróza`, also fired on `neurobil` (`ne` +
`urobil`, "did not do"), which is native and properly soft. Measured on the
same 46,040 words, the rebuild stops hardening 38 words it was getting wrong
and 16 it was getting right, and starts hardening 10 it could never reach.

`hard_words` also takes the words `MIN_STEM` has to refuse. `tím` cuts back to
`tim`, three characters, so no prefix of it could ever be safe - and matched
whole it cannot reach `Timotej`. `yeti`, `nika` and `diva` were refused for
the same reason and come back the same way.

**S6 is used for spelling, never for a vote.** Measured: 99.9% of S1 is inside
S6, and only ten S1 words are missing from it. They are two scrapes of the
same English Wiktionary, so counting S6 as a second opinion on hard-vs-soft
would be one source confirming itself - the exact trade `NEEDED = 2` exists to
prevent. What S6 supplies here is morphology: which strings are forms of this
word. That question is independent of how the word is pronounced, and the
verdict still comes from the two-source rule on the lemma.

The audit trail lives in `data/sk_hard_words.audit.json` rather than in the
runtime file, which the app reads at every start and should stay small.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import slovak                                              # noqa: E402
from detect_lang import _strip_diacritics                  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "data" / "sk_measure_report.json"
SOURCES = ROOT / "data" / "sources"
LIVE = ROOT / "data" / "sk_hard_words.json"
AUDIT = ROOT / "data" / "sk_hard_words.audit.json"
EAR = ROOT / "data" / "sk_ear_verdicts.json"
KAIKKI = SOURCES / "kaikki.org-dictionary-Slovak.jsonl"

#: No stem shorter than this, whatever the cut says. Five is not a magic
#: number - it is the shortest prefix in the language that reliably belongs to
#: one word family rather than to a syllable.
MIN_STEM = 5

#: How much commoner than its own lemma a form may be before it is read as a
#: different word that merely shares the spelling.
#:
#: S6 lists `nikam` as a form of `nika`, a niche - and `nikam` is also the
#: everyday adverb "nowhere", which is native and properly soft. Nothing in
#: the table says so, because the adverb has no inflection table of its own
#: to be found under. The frequency list does say so: `nikam` is rank 1247
#: and `nika` is rank 60047, so the "oblique case" is 48 times commoner than
#: its own nominative. Real morphology does not do that.
#:
#: Measured over the 63,896 form/lemma pairs S4 ranks both halves of: half
#: of all forms are RARER than their lemma, 99% sit under 14.8x, and the
#: tail past that is where the homographs are. Twenty is above the 99th
#: percentile with margin and well below `nikam`. A real form lost here
#: costs nothing - the word is simply left alone, as it was before any of
#: this - and a homograph kept costs a wrong sound in a common word.
FORM_FREQ_RATIO = 20

#: The grammatical endings Slovak reads hard however the plain rule would read
#: them: the adjective and pronoun paradigm (`mladého`, `mladému`, `tej`). The
#: consonant is part of the entry because a suffix match returns the index it
#: starts at, and that index has to land ON the consonant to protect it.
#:
#: Neither espeak-ng nor WikiPron models this rule - WikiPron transcribes
#: `tej` as `c e j` and `neho` as `ɲ e ɦ ɔ`, softening every one of these
#: endings. So the sources cannot prove the class; the published rule states
#: it and the ear settles it. What the sources CAN do is name the words that
#: merely end this way without being an ending, and that is the check below.
ENDING_RULE = tuple(f"{c}{e}" for e in ("eho", "emu", "ej") for c in "dtnl")
NEEDED = 2

#: The numeral inventory. Closed, because Slovak numerals are: there is no
#: mining to do and no source to consult. Prefixes are the blocks a compound
#: numeral can start with; `hard_words` are the numerals that are hard in
#: themselves and are matched whole, never as a prefix - `jeden` as a prefix
#: would harden `jedenie`, which is native and soft.
NUMERAL_PREFIXES = (
    "tisíc", "dvetisíc", "tritisíc", "štyritisíc", "päťtisíc", "šesťtisíc",
    "sedemtisíc", "osemtisíc", "deväťtisíc", "desaťtisíc",
    "sto", "dvesto", "tristo", "štyristo", "päťsto", "šesťsto", "sedemsto",
    "osemsto", "deväťsto",
    "dvadsať", "tridsať", "štyridsať", "päťdesiat", "šesťdesiat",
    "sedemdesiat", "osemdesiat", "deväťdesiat",
    "dva", "dve", "tri", "štyri", "päť", "šesť", "sedem", "osem", "deväť",
    "desať",
)
NUMERAL_HARD_WORDS = ("jeden",)

#: Endings confirmed by ear, in a sentence. `nej` came first, before any
#: lexicon existed; `tej` was settled by the follow-up sitting, where
#: `v tej veci` came back hard alongside three loan words whose hardness
#: nobody disputes - which is what proved the voice and the ear could both
#: hear the difference at all.
#:
#: `lej` is closed rather than held, and measurement is why. Across the first
#: 200 000 words of the frequency list there are 8 `-lej` adjective forms and
#: 16 `-tej` ones, and espeak-ng reads every one of them hard already. An
#: ending with nothing to fix is dead weight by this file's own rule, and
#: shipping it would only put `olej` and `alej` at risk for no gain.
#:
#: `dej` shipped last, and the same measurement shrank it to one word first:
#: `hnedej` is the only `-dej` adjective form in that sample espeak softens.
#: `v hnedej košeli` came back hard, against two controls pulling in opposite
#: directions, so the ending is settled and its roots - `zlodej`, `beznádej`,
#: `nádej` - are exempted by the soft list like any other.
SEED_ENDINGS = ("nej", "tej", "dej")

#: The twelve stems the user confirmed by ear before any lexicon existed. They
#: are named here rather than read back out of the file being written, so a
#: rebuild is idempotent and a bad generated stem can still be removed by
#: rebuilding. An ear verdict outranks every source in this tool.
SEED_BY_EAR = (
    "delta", "demokra", "integrit", "inzinier", "jedenast", "kandidat",
    "kognitiv", "meteor", "motel", "nikotin", "satelit", "tendenc",
)

COMMENT = (
    "Slovak words espeak-ng softens and a published source says are hard. "
    "Built by tools/build_sk_data.py from data/sk_measure_report.json - do "
    "not hand-edit, rebuild instead. A stem here means the whole word is read "
    "hard and its own i/i-acute are rewritten to y/y-acute as well (see "
    "slovak._harden_word), so it fixes both faults at once. hard_words says "
    "the same thing but is matched as a WHOLE word, never as a prefix: it "
    "holds a word's real inflected forms where a dictionary lists them, and "
    "the short words no safe prefix could ever cover. Every stem is "
    "backed by at least two independent sources and is checked not to be a "
    "prefix of any word the sources say is genuinely soft; the words held "
    "back for the ear, and the stems refused for a collision, are recorded in "
    "sk_hard_words.audit.json. The user Dictionary still overrides all of it."
)


#: Lemmas that look like a counter-example but are the rule itself: pronoun
#: and adjective forms that Wiktionary happens to list as their own pages.
GRAMMATICAL_LEMMAS = frozenset((
    "neho", "nemu", "piatemu", "ľúteho", "ľútemu", "tej", "nej",
))


def flat(word: str) -> str:
    return _strip_diacritics(word.lower())


#: How much of the lemma an inflected form has to repeat before it is
#: believed. Slovak inflects by suffix, so three characters is generous.
FORM_SHARED = 3


def _is_a_form_of(form: str, lemma: str) -> bool:
    """Whether a row of S6's table is really a form of the word it sits under.

    It has to be asked, because the tables are scraped and the header cells
    come through looking exactly like the data. `turistika` lists
    `nominative`, `singular`, `sk-ndecl` and `no-table-tags` beside its real
    forms, with the same `source` and no tag to tell them apart - 8,556
    entries carry `nominative` this way.

    Counting how many lemmas claim a string nearly works and then does not:
    `žena`, `dub`, `mesto`, `chlap`, `ulica` and `stroj` are the names of the
    declension patterns, so they appear hundreds of times each - and they are
    also ordinary Slovak words that a count would either drop or, worse, hand
    to whichever lemma listed them.

    Slovak inflects by suffix, so a real form repeats the front of its lemma.
    That separates them with nothing to keep up to date: `turistiky` keeps
    `tur`, `nominative` and `žena` keep nothing. The negated verb forms this
    module generates are added after this runs, because `neurobil` is a form
    of `urobiť` and shares no prefix with it at all.
    """
    return flat(form)[:FORM_SHARED] == flat(lemma)[:FORM_SHARED]


def inflections() -> dict[str, set[str]]:
    """lemma -> its own inflected forms, from S6's tables.

    Streamed, because the file is 53 MB and only two of its fields are
    wanted. Missing or unreadable degrades to `{}`, which simply puts every
    word back on the prefix path - the behaviour before this existed.

    Three things are dropped, and each for a reason a wrong entry would
    cause. `-` and `—` are how the tables spell "this cell has no form".
    A form with a space in it is a phrase, and `slovak.py` matches one word
    at a time, so a phrase could never fire. And the lemma itself is added
    to its own set: a table lists what the word inflects to, not the word.
    """
    out: dict[str, set[str]] = {}
    if not KAIKKI.exists():
        return out
    with KAIKKI.open(encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except ValueError:                    # pragma: no cover - bad line
                continue
            word = (entry.get("word") or "").lower()
            if not word:
                continue
            forms = {
                item["form"].lower()
                for item in (entry.get("forms") or [])
                if item.get("form")
                and item["form"] not in ("-", "—")
                and " " not in item["form"]
                and _is_a_form_of(item["form"].lower(), word)
            }
            if not forms:
                continue
            forms.add(word)
            # Slovak negates a verb by writing `ne` on the front of it, with
            # no other change, so the tables list `urobil` and never
            # `neurobil` - and `neurobil` is the word the `neuro` prefix
            # gets wrong. They are generated rather than looked up because
            # the rule has no exceptions.
            #
            # They stay filed under the POSITIVE lemma on purpose. That is
            # what `neurobil` is a form of, and it is also what makes the
            # check work: a stray is a form whose lemma the prefix does not
            # reach, and `neurobit` would start with `neuro` while `urobit`
            # does not.
            if entry.get("pos") == "verb":
                forms |= {"ne" + f for f in tuple(forms)}
            out.setdefault(word, set()).update(forms)
    return out


def stem_for(word: str) -> str:
    """The shortest prefix that still carries the word's hard consonants."""
    low = word.lower()
    last = -1
    for base in slovak.SOFT:
        for i in slovak._positions(low, base):
            last = max(last, i + 1)          # keep the vowel that follows
    cut = max(MIN_STEM, last + 1)
    return flat(word[:cut])


def endings(lemmas: set[str], seed: tuple[str, ...]) -> tuple[dict, dict]:
    """Split the ending rule into what can ship and what waits for the ear.

    The test is whether a **lemma** ends this way. WikiPron is a headword
    list, so an adjective's `-ej` form is not in it - anything that is must
    therefore be a root that merely looks like an ending. `-eho` and `-emu`
    come back clean: their only lemmas are `neho`, `nemu`, `piatemu`,
    `ľúteho`, `ľútemu`, every one of them a grammatical form that the rule
    already covers. `-ej` does not: `olej`, `zlodej`, `Matej`, `beznádej` and
    a dozen more are roots, and no spelling test separates them from `bielej`.

    So the `-ej` endings are held. A wrong ending sounds worse than a word
    left alone, and `nádej` read with a hard `d` would be exactly that.
    """
    ship: dict[str, dict] = {}
    held: dict[str, dict] = {}
    for suffix in ENDING_RULE:
        roots = sorted(w for w in lemmas if w.endswith(suffix))
        # A lemma that IS one of these endings applied to a pronoun is not a
        # counter-example - it is the rule. Those are enumerated rather than
        # detected, because there are five of them in the whole language. An
        # inflected adjective is not a counter-example either, and there are
        # far too many of those to list, so they are detected.
        roots = [r for r in roots if r not in GRAMMATICAL_LEMMAS
                 and not is_adjective_form(r, lemmas)]
        if not roots:
            ship[suffix] = {"why": "no root lemma ends this way"}
        elif suffix in seed:
            ship[suffix] = {"why": "confirmed by ear before the lexicons",
                            "counter_examples": roots[:12]}
        else:
            held[suffix] = {"why": "lemmas that are roots, not endings",
                            "counter_examples": roots[:12]}
    return ship, held


def strays(stem: str, owners: dict[str, set[str]]) -> list[str]:
    """Words the prefix reaches that belong to a different word entirely.

    A stem exists to cover one word's own forms. The check it already
    survives asks whether it reaches a word the lexicons call soft, and that
    can only be as good as the lexicons: they are headword lists of a few
    thousand words, and a prefix that collides outside them ships.

    One did. `neuro`, built for `neuróza`, also matches `neurobil`: `ne` +
    `urobil`, "did not do", native and properly soft. No pronunciation
    lexicon has a page for an inflected verb form, so nothing ever asked.

    So this asks morphology instead of sound, which is the question a prefix
    is actually getting wrong. S6 lists 306,862 forms against the lemma each
    one belongs to. A form the prefix reaches whose **own lemma** the prefix
    does not also reach is not part of this word family - it is a different
    word that happens to start the same way, and hardening it is a guess
    with nothing behind it.

    Deliberately no pronunciation judgement here. Asking espeak which of
    these are soft was tried and is worse than useless: espeak softens the
    genuinely hard loan words this whole layer exists to fix, so its answer
    withheld 164 of 165 stems. Whether the stray word is hard or soft is not
    the point - that the prefix has no business deciding for it is.
    """
    out = []
    for form, lemmas in owners.items():
        if not form.startswith(stem):
            continue
        if any(lemma.startswith(stem) for lemma in lemmas):
            continue                      # a form of this family - fine
        out.append(form)
    return sorted(out)


def ranks() -> dict[str, int]:
    """word -> its 1-based place in the S4 frequency list, first hit wins."""
    out: dict[str, int] = {}
    path = SOURCES / "sk_freq_2018.txt"
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.split()
            if parts:
                out.setdefault(flat(parts[0]), i + 1)
    return out


def own_forms(word: str, tables: dict[str, set[str]],
              owners: dict[str, set[str]], rank: dict[str, int]) -> list[str]:
    """The forms of `word` that are safe to match as whole words.

    Three ways a listed form is not really this word's, and each one was
    found by a word that got through:

    - another lemma claims it too, so which word it is cannot be decided;
    - it is `FORM_FREQ_RATIO` times commoner than the lemma itself, which
      real morphology does not do - see that constant for `nikam`;
    - the word itself is not in the table, which happens to no entry here
      but would leave a word shipping under someone else's forms.

    The word's own spelling always ships. That is the one string nothing can
    dispute, and it is the whole of what a word with no table gets.
    """
    mine = flat(word)
    out = {mine}
    my_rank = rank.get(mine)
    for form in tables.get(word.lower(), ()):
        low = flat(form)
        if low == mine:
            continue
        if owners.get(low, {mine}) - {mine}:
            continue
        their_rank = rank.get(low)
        if my_rank and their_rank and my_rank / their_rank > FORM_FREQ_RATIO:
            continue
        out.add(low)
    return sorted(out)


#: The regular endings of a masculine inanimate noun on a hard consonant (vzor dub: tím, tímu, tíme, tímom, tímy,
#: tímov, tímoch, tímami), and of the -ový adjective made from it (tímový, tímová, ...). Only these: `tímto` and
#: `tímito` (Czech) or `tími` end in none of them, so they can never be generated.
NOUN_DUB_ENDINGS = ("u", "e", "om", "y", "ov", "och", "ami")
OVY_ENDINGS = ("ový", "ová", "ové", "ového", "ovej", "ovému", "ovom", "ovým", "ovou", "ovú", "oví", "ových",
               "ovými", "ovo")
#: Feminine nouns in -ia (vzor ulica after i: kondícia, kondície, kondícii, kondíciu, kondíciou, kondícií,
#: kondíciám, kondíciách, kondíciami), appended to the word minus its final a.
FEM_IA_ENDINGS = ("a", "e", "i", "u", "ou", "í", "ám", "ách", "ami")


def regular_paradigm(word: str, owners: dict[str, set[str]]) -> list[str]:
    """The forms of an ear-hard noun that no inflection table lists, generated from its regular paradigm (D20).

    Used only for a word the ear called hard that has no S6 table (`tím`, `kondícia`). The forms are not required
    to occur in the frequency list: that list is too small for the rarer cases (`kondíciou` 3 times, `kondíciami`
    never), and an exact entry for a form nobody writes costs nothing. What would cost is a generated string that
    is some other word, so a form another lemma's table claims is skipped, and the caller drops anything on the
    soft list. Returned flat (no accents), as hard_words are matched.
    """
    low = word.lower()
    if low.endswith("ia") and len(low) > 3:          # feminine -ia (kondícia, kondície, ... kondíciami)
        base, ends = low[:-1], FEM_IA_ENDINGS
    elif low and low[-1] not in "aeiouyáéíóúýäô":     # masculine on a hard consonant (tím) + its -ový adjective
        base, ends = low, NOUN_DUB_ENDINGS + OVY_ENDINGS
    else:
        return []
    me = flat(low)
    out = {flat(base + e) for e in ends} - {me}
    return sorted(f for f in out if not (owners.get(f, {me}) - {me}))


def family(stem: str, tables: dict[str, set[str]],
           owners: dict[str, set[str]], rank: dict[str, int]) -> list[str]:
    """Every known Slovak word the prefix was reaching for, enumerated.

    A stem's intent is "every word that starts with this", and dropping the
    stem because one stray word also starts with it throws away the rest.
    `dizaj` was refused over `dizajnovať` and took `dizajnér` with it;
    `turisti` took `turistický`, `radia` took `radiácia`. All three are loan
    words this layer exists to harden.

    So the prefix is replaced by the list it meant: every form S6 files
    under a lemma that itself starts with the stem. A stray cannot get in,
    because a stray is precisely a form whose lemma does not - and these are
    matched whole, so nothing unlisted can get in either.

    The loss against the prefix is real and is the point: a word no
    dictionary lists is no longer hardened on the strength of its first five
    letters.
    """
    mine = {flat(lemma) for lemma in tables if flat(lemma).startswith(stem)}
    out: set[str] = set(mine)
    for lemma in tables:
        if flat(lemma) not in mine:
            continue
        for form in tables[lemma] | {lemma}:
            low = flat(form)
            if not low.startswith(stem):
                continue
            # Two lemmas claiming a form is only ambiguous when one of them
            # is outside the family. `turistický` is filed under both
            # `turista` and `turistika`, which are the same word twice over
            # and both hard; that is not a reason to drop it.
            if owners.get(low, mine) - mine:
                continue
            lemma_rank = rank.get(flat(lemma))
            form_rank = rank.get(low)
            if (lemma_rank and form_rank
                    and lemma_rank / form_rank > FORM_FREQ_RATIO):
                continue
            out.add(low)
    return sorted(out)


def form_owners(tables: dict[str, set[str]]) -> dict[str, set[str]]:
    """form -> the lemmas that list it, both diacritic-free.

    Built once: `strays` is called per stem and would otherwise walk 306,862
    forms 174 times.
    """
    out: dict[str, set[str]] = {}
    for lemma, forms in tables.items():
        flat_lemma = flat(lemma)
        for form in forms:
            out.setdefault(flat(form), set()).add(flat_lemma)
    return out


def soft_words(rows: dict[str, dict]) -> list[str]:
    """The words a stem is forbidden to capture.

    A word counts as genuinely soft when espeak softens something in it and
    nothing says espeak is being too soft. `lex_softer` belongs here - espeak
    is already harder than the lexicon says, so the layer has no business
    making it harder still - and so does `unknown`, where no source spoke and
    espeak's answer therefore stands unchallenged.
    """
    out = []
    for word, row in rows.items():
        if row["verdict"] in ("agree", "lex_softer", "unknown", "mixed")                 and row["espeak_soft"]:
            out.append(flat(word))
    return sorted(out)


def ear() -> dict[str, str]:
    """What a listening sitting decided, word -> "hard" or "soft"."""
    if not EAR.exists():
        return {}
    return json.loads(EAR.read_text(encoding="utf-8")).get("words", {})


def said_as() -> dict[str, str]:
    """Words a sitting gave an outright spelling for, word -> spelling.

    The escape hatch for words `hard`/`soft` cannot describe. `lítium` is
    soft on a `t` that `_harden_word` will not touch - the `i` before `um`
    looks like the start of a diphthong - so no combination of the lists
    here can reach it, and "hard" is not an answer anybody can act on.
    """
    if not EAR.exists():
        return {}
    return json.loads(EAR.read_text(encoding="utf-8")).get("say_as", {})


#: The nominative endings an adjective's `-ej` form must have a partner in.
#: Masculine only: `mená` is the plural of `meno` and would have called
#: `menej` an adjective, and the feminine `-á` invites that mistake on every
#: neuter plural in the language.
NOMINATIVE = ("ý", "y")


def is_adjective_form(word: str, lemmas: set[str]) -> bool:
    """Whether `word` is an inflected adjective rather than a root.

    "Is it a lemma?" was the first test and it was wrong: Wiktionary lists
    plenty of inflected forms as pages of their own, so `bohatej`, `istej` and
    `peknej` all looked like roots and would have been exempted from the very
    rule that exists for them.

    The real test is whether the word has a nominative partner. `bohatej` ->
    `bohatý` is in the lemma list; `Matej` -> `matý` is not, and never will
    be. Measured on 27 hand-checked words it gets 26 right; the one it misses,
    `menej`, is caught by the ear instead.
    """
    stem = word[:-2]
    return any(stem + e in lemmas for e in NOMINATIVE)


def soft_list(ship_end: dict, lemmas: set[str], heard: dict[str, str]) -> list[str]:
    """Words that no stem and no ending may harden, whatever the rules say.

    Two sources, and both are needed. The lemma list gives the roots that end
    like a grammatical ending without being one - `Matej` and `pištej` against
    `bohatej` - which is what makes shipping an ending safe at all. The ear
    gives the rest: `nádej` is a root too and is in no lemma list, and only a
    listener caught it. The ear is added last and unconditionally, so a word
    it called soft stays soft even where the test above disagrees.
    """
    roots = {w for suffix in ship_end for w in lemmas
             if w.endswith(suffix) and w not in GRAMMATICAL_LEMMAS
             and not is_adjective_form(w, lemmas)}
    roots |= {w for w, v in heard.items() if v == "soft"}
    return sorted(flat(w) for w in roots)


def build(rows: dict[str, dict], tables: dict[str, set[str]] | None = None) -> dict:
    tables = {} if tables is None else tables
    forbidden = soft_words(rows)
    owners = form_owners(tables)
    rank = ranks()
    heard = ear()
    # An ear verdict outranks every source, in both directions. A word called
    # soft is added to the forbidden set, so no stem built for another word
    # may reach it either.
    # A verdict about a word is a verdict about the word, so its inflections
    # go with it. `nika` came back soft from the ear while `niky`, `nike` and
    # four more of its own declension stayed on the hard list - the same word
    # read two ways depending on its case, which is not a thing Slovak does.
    soft_heard = {flat(w) for w, v in heard.items() if v == "soft"}
    for word, verdict in heard.items():
        if verdict == "soft":
            soft_heard |= {flat(f) for f in tables.get(word.lower(), ())}
    forbidden = sorted(set(forbidden) | soft_heard)
    hard = {w: r for w, r in rows.items() if r["verdict"] == "lex_harder"}
    # A word the ear called hard ships even if the report never reached it -
    # the sitting is the evidence, and it is better evidence than the sources.
    for word in heard:
        if heard[word] == "hard" and word not in hard:
            hard[word] = rows.get(word, {"claims": {}}) | {"claims": {}}

    stems: dict[str, dict] = {}
    exact: dict[str, dict] = {}
    rejected: dict[str, dict] = {}
    dropped_forms: dict[str, dict] = {}
    held: dict[str, dict] = {}
    refused: dict[str, str] = {w: "the ear said soft"
                               for w, v in heard.items() if v == "soft"}
    forbid = set(forbidden)

    for word, row in sorted(hard.items()):
        srcs = sorted(row["claims"]) + (["ear"] if heard.get(word) == "hard"
                                        else [])
        if len(srcs) < NEEDED and "ear" not in srcs:
            held[word] = {"src": srcs, "why": "one source only; needs the ear",
                          "case": row.get("case")}
            continue
        stem = stem_for(word)
        # A word shorter than the floor cannot supply a safe prefix at all:
        # `nika` as a prefix would harden `nikam` - "nowhere", native, and
        # properly soft. It ships as exact words instead, which is the one
        # shape a prefix could never reach safely, and its own inflection
        # table comes with it where S6 has one. `tím` is the word this was
        # written for; matched whole it cannot touch `Timotej`.
        #
        # Each form is checked on its own. A table can hold a form that is
        # genuinely soft, and dropping that one form must not cost the word
        # its other twenty.
        if len(stem) < MIN_STEM:
            table = set(own_forms(word, tables, owners, rank))
            # A short word the ear called hard and no table knows (`tím`) shipped as that one spelling, so
            # tímu/tíme/tímom stayed soft. Its regular, attested forms go with it (2026-11-19, D20).
            if "ear" in srcs and table == {flat(word)}:
                table |= set(regular_paradigm(word, owners))
            good = sorted(f for f in table if f not in forbid)
            bad = sorted(f for f in table if f in forbid)
            if bad:
                dropped_forms[word] = {"src": srcs, "collides_with": bad[:6]}
            if not good:
                rejected[stem] = {"word": word, "src": srcs,
                                  "collides_with": bad[:6]}
                continue
            for form in good:
                entry = exact.setdefault(form, {"src": [], "from": []})
                if word not in entry["from"]:
                    entry["from"].append(word)
                entry["src"] = sorted(set(entry["src"]) | set(srcs))
                entry["why"] = (f"stem under {MIN_STEM} characters; "
                                "matched whole")
            continue
        clash = [s for s in forbidden if s.startswith(stem)]
        if clash:
            rejected[stem] = {"word": word, "src": srcs,
                              "collides_with": clash[:6]}
            # The ear outranks the sources, so a word it called hard still ships - as its own table's forms,
            # matched whole, which cannot reach the soft word the stem collided with (`kondícia`: stem `kondi`
            # would reach `kondis`; 2026-11-19).
            if "ear" in srcs:
                table = set(own_forms(word, tables, owners, rank))
                if table == {flat(word)}:
                    table |= set(regular_paradigm(word, owners))
                good = sorted(f for f in table if f not in forbid)
                rejected[stem]["shipped_as"] = f"{len(good)} exact forms (ear)"
                for form in good:
                    entry = exact.setdefault(form, {"src": [], "from": []})
                    if word not in entry["from"]:
                        entry["from"].append(word)
                    entry["src"] = sorted(set(entry["src"]) | set(srcs))
                    entry["why"] = "ear-hard word whose stem collides with a soft word; matched whole"
            continue
        # The prefix must not reach another word's forms. Where it does, the
        # word still ships - as its own exact forms, which cannot stray.
        stray = strays(stem, owners)
        if stray:
            table = set(family(stem, tables, owners, rank))
            table.update(own_forms(word, tables, owners, rank))
            good = sorted(f for f in table if f not in forbid)
            rejected[stem] = {"word": word, "src": srcs,
                              "reaches_another_word": stray[:6],
                              "shipped_as": f"{len(good)} exact forms"}
            for form in good:
                entry = exact.setdefault(form, {"src": [], "from": []})
                if word not in entry["from"]:
                    entry["from"].append(word)
                entry["src"] = sorted(set(entry["src"]) | set(srcs))
                entry["why"] = "prefix reached another word; matched whole"
            continue
        entry = stems.setdefault(stem, {"src": [], "from": []})
        entry["from"].append(word)
        entry["src"] = sorted(set(entry["src"]) | set(srcs))

    # A stem that another stem already covers is dead weight, and two stems
    # where one is the prefix of the other would both fire on the same word.
    keep = {s for s in stems
            if not any(other != s and s.startswith(other) for other in stems)}
    for s in set(stems) - keep:
        rejected[s] = {"word": stems[s]["from"][0], "src": stems[s]["src"],
                       "covered_by": next(o for o in keep if s.startswith(o))}
    stems = {s: v for s, v in stems.items() if s in keep}

    # An exact word a surviving stem already covers is dead weight - the
    # stem fires first and says the same thing. This is the same rule the
    # block above applies between two stems.
    exact = {w: v for w, v in exact.items()
             if not any(w.startswith(s) for s in stems)}

    return {"stems": stems, "exact": exact, "rejected": rejected,
            "dropped_forms": dropped_forms, "held": held,
            "refused_by_ear": refused, "forbidden": len(forbidden)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="print the diff and write nothing")
    args = ap.parse_args(argv)

    rows = json.loads(REPORT.read_text(encoding="utf-8"))["words"]
    tables = inflections()
    got = build(rows, tables)
    lemmas = {w.split("	")[0].lower() for w in
              (SOURCES / "slk_latn_broad.tsv").read_text("utf-8").splitlines()}
    heard_words = ear()
    heard_end = json.loads(EAR.read_text(encoding="utf-8")).get("endings", {})         if EAR.exists() else {}
    ship_end, held_end = endings(
        lemmas, SEED_ENDINGS + tuple(s for s, v in heard_end.items()
                                     if v == "hard"))
    old = json.loads(LIVE.read_text(encoding="utf-8"))
    before = set(SEED_BY_EAR)
    after = set(got["stems"])
    stale = set(old.get("hard_stems", [])) - before - after

    print(f"forbidden (must stay soft): {got['forbidden']}")
    print(f"endings shipped: {sorted(ship_end)}")
    print(f"soft words:      {len(soft_list(ship_end, lemmas, heard_words))}")
    print(f"endings held:    {sorted(held_end)}")
    print(f"inflection tables (S6): {len(tables)}")
    print(f"exact words:     {len(got['exact'])}"
          f"   forms dropped for a collision: {len(got['dropped_forms'])}")
    print(f"stems: {len(after)}   held for the ear: {len(got['held'])}"
          f"   rejected: {len(got['rejected'])}")
    print(f"kept from the old list: {sorted(before & after)}")
    dropped = sorted(before - after)
    print(f"ear seeds not rebuilt:   {dropped}")
    if stale:
        print(f"dropped by this rebuild: {sorted(stale)[:12]}")
    print(f"new: {sorted(after - before)[:12]} ...")

    if args.dry_run:
        return 0

    # The hand-written seed stems stay in. They were confirmed by ear, which
    # outranks every source here, and a rebuild that silently dropped them
    # would undo work the user already did. Where a rebuilt stem is a shorter
    # prefix of a seed one, the shorter wins: it covers everything the longer
    # did and more, and it has already survived the collision check.
    union = after | before
    final = sorted(s for s in union
                   if not any(o != s and s.startswith(o) for o in union))
    LIVE.write_text(json.dumps(
        {"version": 3, "comment": COMMENT,
         # Copied straight from the ear file. Nothing here decides it: it is
         # the spelling a listener gave for a word every rule below gets
         # wrong, and a rule that could revise it would defeat the point.
         "say_as": dict(sorted(said_as().items())),
         "hard_stems": final,
         "hard_words": sorted(w for w in got["exact"]
                              if not any(w.startswith(s) for s in final)),
         "hard_suffixes": sorted(set(ship_end) | set(SEED_ENDINGS)),
         "soft_words": soft_list(ship_end, lemmas, heard_words),
         "numeral_blocks": {"prefixes": sorted(NUMERAL_PREFIXES),
                            "hard_words": sorted(NUMERAL_HARD_WORDS)}},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    AUDIT.write_text(json.dumps(
        {"built_from": REPORT.name, "needed_sources": NEEDED,
         "min_stem": MIN_STEM, "kept_by_ear": dropped,
         "stems": got["stems"], "exact_words": got["exact"],
         "forms_dropped_for_a_collision": got["dropped_forms"],
         "held_for_the_ear": got["held"],
         "refused_by_ear": got["refused_by_ear"],
         "endings_shipped": ship_end, "endings_held_for_the_ear": held_end,
         "rejected": got["rejected"]},
        ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {LIVE.name} ({len(final)} stems) and {AUDIT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
