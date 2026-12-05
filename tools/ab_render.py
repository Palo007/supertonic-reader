"""Render the A/B clips for the Slovak words only the ear can settle.

    .venv/Scripts/python.exe tools/ab_render.py
    then open out/sk-ab/index.html

The measurement got as far as it can. What is left are the words where the
sources are thin or disagree, and there is no reading of a text file that
settles those - only a Slovak speaker listening to two clips and saying which
one is the word.

Three kinds of trial, and the counts are deliberate:

    held      words a single source calls hard. Shipping them on one opinion
              would break the file's own rule, so the ear is the second
              source. Frequency-ordered, so the sitting starts where it
              matters.
    endings   `-dej`, `-tej` and `-lej`. The rule says these endings are hard
              and the language is full of roots that merely end that way, so
              both kinds are in the list and the ear draws the line.
    controls  words already settled. If a control comes back wrong, something
              in the pipeline moved and the whole sitting is suspect.

`--probe hardy` is a fourth kind and the only one on the letters lane: it
asks whether Supertonic is softening a `ti di ni li` that espeak-ng already
reads hard, which is a question about the engine rather than about Slovak.
See `LETTER_PROBES`.

Each clip is judged on its own - correct or wrong - and the row's verdict is
derived from the two. It was an A-vs-B choice, and that shape cannot say
"both right" or "both wrong": the sitting of 2026-09-19 came back with six
rows where the two clips were indistinguishable and one where both were
wrong, and none of that fitted in the answer.

`--serve` puts the page on 127.0.0.1 and takes the verdicts straight back,
so nobody downloads a file and pastes it anywhere. Without it the page still
works off the disk and the Download button is the fallback; `serve()` says
what it may and may not touch. Nothing here writes anything the user owns.

**Piper is not deterministic.** The same text twice comes back with different
audio and a different length - 15 104 samples against 14 336, measured. Two
things follow, and the first one cost a trial before it was noticed:

- Comparing two clips and finding they differ proves nothing at all. Every
  pair differs. It is not a check that the contrast rendered.
- One unlucky roll can mangle a clip on its own. `to bol zlodej` came back
  sounding like "to bol hlode" on both sides, and the plain sentence with no
  block in it does the same, so it was the voice and not the phonemes.

Until a fixed noise is wired through the adapter, render a doubted row again
rather than trusting one roll of it, and keep a control pointing each way so
a mangled clip shows up as a wrong control instead of a strange finding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app                                                 # noqa: E402
import slovak                                              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "sk-ab"
AUDIT = ROOT / "data" / "sk_hard_words.audit.json"
#: Two lists that must never be conflated again. WORDS is the A-Z vocabulary
#: (mining candidates, the diphthong sweep); FREQ is the S4 frequency list
#: (ordering only). Mining FREQ's order out of WORDS's alphabet is the bug
#: this split fixes.
WORDS = ROOT / "data" / "words" / "sk.txt"
FREQ = ROOT / "data" / "sources" / "sk_freq_2018.txt"

#: Two voices, because the two questions live in different places. A word
#: whose soft letter is `ti ni di li` is fixed by respelling, and respelling
#: is Supertonic's world. A word whose soft letter is before `e` cannot be
#: respelled at all - Slovak has no hard-e letter - so that question can only
#: be asked of an engine that takes phonemes.
LETTER_VOICE = "supertonic:F1"
PHONEME_VOICE = "piper:sk_SK-lili-medium"

#: The one port a sitting is ever served on, and it is a constant because a
#: browser keeps page storage PER ORIGIN and an origin includes the port.
#:
#: Moving a live sitting from 7864 to 7865 on 2026-09-19 put a finished set
#: of answers in a box the new page could not open: it loaded empty and saved
#: empty over the file. 21 words of listening were recovered from screenshots
#: and nothing else. The page now seeds itself from the saved file so even a
#: moved port recovers - but the port should not move, so it does not.
#:
#: Never the app's 7860: two servers on one port is the one thing `run.bat`
#: already goes out of its way to prevent.
SERVE_PORT = 7862

#: The ending words, hand-picked to put both sides of the question in the same
#: sitting: adjective forms that the rule says are hard, and roots that end
#: the same way and are not.
ENDING_WORDS = (
    "bielej", "celej", "malej", "holej",           # -lej, adjective forms
    "olej", "bazilej",                             # -lej, roots
    "bohatej", "istej", "piatej",                  # -tej, adjective forms
    "Matej", "pištej",                             # -tej, roots
    "mladej", "chudej",                            # -dej
    "zlodej", "nádej",                             # -dej, roots
    "menej", "panej",                              # the shipped -nej, doubted
)

#: A second, tiny sitting that exists to answer one question the first one
#: raised: are the `-ej` endings really soft, or does this Piper voice simply
#: render a forced hard consonant before `e` badly?
#:
#: The polarity is the same in every row - A is the soft version, B the hard
#: one - and the first three have an answer that is not in doubt. `telefón`,
#: `hotel` and `meter` are hard, and everyone knows it. If those come back B
#: then the voice can say a hard consonant before `e` perfectly well and the
#: ear can hear it, so a soft answer on the rows below is a real verdict about
#: Slovak. If they come back A, the whole comparison is an artefact of the
#: voice and nothing in it can be believed.
#:
#: The doubted rows are in sentences, because one bare word is the weakest
#: test there is.
PROBES = {
    # The first sitting asked whether the `-ej` endings are hard. This asked
    # whether the answer could be believed at all.
    "voice": (
        ("telefón", "ťeľefón", "telefón"),
        ("hotel", "hoťeľ", "hotel"),
        ("meter", "meťer", "meter"),
        ("v danej veci", "v danej veci", "v danej veci"),
        ("je to menej", "je to menej", "je to menej"),
        ("v tej veci", "v ťej veci", "v tej veci"),
        ("mladého muža", "mlaďého muža", "mladého muža"),
    ),
    # `-dej` and `-lej` were held for want of evidence. Measuring first shrank
    # the question to almost nothing: across 200 000 words of the frequency
    # list, espeak-ng reads every `-lej` and every `-tej` adjective form hard
    # already - 8 and 16 of them - so neither ending has anything to fix. Only
    # `-dej` has a real error, and it is one word: `hnedej`.
    #
    # So this batch is four rows. Two are controls, one in each direction so a
    # listener who clicks the same button every time is caught. One is the
    # question. One is a root that has to stay soft.
    "dej": (
        ("mám telefón", "mám ťeľefón", "mám telefón"),
        ("mám dve deti", "mám dve deti", "mám dve dety"),
        ("v hnedej košeli", "v hnedej košeli", "v hnedej košeli", "dej"),
        ("to bol zlodej", "to bol zlodej", "to bol zlodej"),
    ),
}

#: Words whose answer is not in question. A wrong one here invalidates the run.
#: `definitívnemu` (ear verdict 2026-09-05) is the seated must-harden
#: Supertonic control: as_letters contrast, no before-e at stake, expects b
#: per apply_ab_verdicts.CONTROLS. Appended last so existing trial ids keep
#: their clips.
CONTROLS = ("deti", "hotel", "kognitívny", "satelitoch", "danej", "nikam",
            "telefón", "divadlo", "definitívnemu")


def ranks(limit: int = 800_000) -> dict[str, int]:
    """Word -> position in the S4 frequency list, for ordering the sitting.

    Reads FREQ (`word count` per line, most frequent first) - never WORDS,
    the A-Z vocabulary, which has no ordering in it. The default covers the
    whole 750 446-row file; pass a smaller limit for a cheaper probe.
    """
    if not FREQ.exists():
        raise SystemExit(
            f"{FREQ.name} is missing - run tools/fetch_sk_sources.py first"
            " (source S4), then re-run.")
    out: dict[str, int] = {}
    with FREQ.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            word, _, _ = line.strip().lower().partition(" ")
            if word:
                out.setdefault(word, i)
    return out


def as_letters(word: str) -> tuple[str, str] | None:
    """The two spellings, when a spelling can express the difference at all.

    Only when the `y` swap actually fires. Writing `chudej` instead of
    `chuďej` looks like a difference and is not one: Supertonic softens plain
    `de` by itself, so both spellings come out soft and the trial would ask
    the ear to hear something that is not there. Those words go to the
    phoneme lane below, where the difference is real.
    """
    forced = slovak._harden_word(word)
    if forced == word:
        return None
    today = slovak.soften(word)
    return (today, forced) if today != forced else None


def as_phonemes(word: str) -> tuple[str, str] | None:
    """The two phoneme blocks, for a word no spelling can tell apart.

    This is the `e` case. `menej` and `mladej` are written the same however
    they are said, so the only way to put the question is to say it - and only
    an engine that reads phonemes can be told which.
    """
    backend = slovak._get_ipa_backend()
    if backend is None:
        return None
    plain = backend.phonemize([word])[0].strip()
    hard = slovak._harden_phones(word, plain, None)
    return (f"[[ {plain} ]]", f"[[ {hard} ]]") if hard != plain else None


#: Before-`e` softening at stake, decided live by the triage rule (todo 1):
#: a `[t d n l]` before `[e é]` is present AND espeak-ng's soft marks strictly
#: exceed what `[t d n l]`-before-`[i í]` positions explain. A word like
#: `disneyovka` has an `ne` in it but its one soft mark is already explained
#: by its `di`, so it is letters-fixable, not mixed.
_E_BEFORE_E_RE = re.compile(r"[tdnl][eé]", re.IGNORECASE)
_I_POS_RE = re.compile(r"[tdnl][ií]", re.IGNORECASE)
_SOFT_MARKS = ("ʲ", "ɲ", "ʎ", "c", "ɟ")


def _e_at_stake(word: str) -> bool:
    """Whether the word's question involves softening before `e`/`é`.

    Supertonic takes letters and Slovak has no hard-e letter, so such a
    trial is unreachable on Supertonic and `--supertonic-only` excludes it.
    """
    if not _E_BEFORE_E_RE.search(word):
        return False
    backend = slovak._get_ipa_backend()
    if backend is None:
        # No espeak to consult, so exclude rather than risk an e-case trial.
        return True
    plain = backend.phonemize([word])[0]
    marks = sum(plain.count(m) for m in _SOFT_MARKS)
    return marks > len(_I_POS_RE.findall(word))


def harden_text(text: str, suffix: str | None = None) -> str:
    """`text` said hard, either throughout or only from `suffix` onwards.

    The probe has to ask about words the layer does not ship, so it forces the
    question instead of consulting `_hard_match`. Safe only for hand-picked
    text, which is what the probe is.

    `suffix` matters more than it looks. `hnedej` is soft at the front and
    hard at the back - "hňedej" - so hardening the whole word produces a third
    thing that is not the question. With the suffix given, only the ending is
    hardened and the two clips differ in exactly the one place under test.
    """
    backend = slovak._get_ipa_backend()
    groups = backend.phonemize([text])[0].split()
    words = slovak._WORD_RE.findall(text)
    if len(groups) != len(words):
        raise SystemExit(f"cannot line up {text!r}")
    out = []
    for word, group in zip(words, groups):
        at = len(word) - len(suffix) if suffix and word.endswith(suffix)             else None
        if suffix and at is None:
            out.append(group)        # a word the question is not about
        else:
            out.append(slovak._harden_phones(word, group, at))
    return " ".join(out)


#: The letters lane asks a different question from the phoneme probes above.
#: Those ask a listener which pronunciation is right. This asks whether
#: Supertonic is already saying the wrong one.
#:
#: espeak-ng reads a `ti di ni li` hard in 2,278 of the 15,368 commonest
#: Slovak words - `boli`, `mali`, `mohli`, `myslím` - and `_soften_word` only
#: ever writes the letters it was told are SOFT, so those words leave the
#: layer spelled exactly as they arrived. Supertonic then reads plain `li` by
#: itself. If that is what happens, the fix is already written: `_harden_word`
#: turns `boli` into `boly`, and nothing new has to be measured.
#:
#: Side A is what the app really sends today (`soften()` output), side B is
#: that with the one word under test hardened. Every target is checked for a
#: `[tdnl][eé]` of its own, because a before-e softening cannot be spelled
#: away and would drown the question - that is exactly what `hoteli` did in
#: the sitting of 2026-09-19, where both sides came back "hoťeli" and the
#: pair could answer nothing.
LETTER_PROBES = {
    "hardy": (
        # the question
        ("boli", "Všetci boli doma.", None),
        ("mali", "Mali sme málo času.", None),
        ("myslím", "Myslím že to stačí.", None),
        ("polícia", "Prišla polícia.", None),
        ("univerzitu", "Skončil univerzitu.", None),
        ("politika", "Taká je politika.", None),
        # Controls, one pulling each way. A sitting that gets a control wrong
        # cannot be trusted at all - it is how a mangled clip, or a listener
        # pressing the same key every time, shows up as a wrong control
        # instead of a finding.
        #
        # `ticho` and `nikam` are native and properly soft, so A must win.
        # `nikotín` is one of the twelve stems the user confirmed by ear
        # before any lexicon existed, and the app already sends `nykotýn` -
        # so there is no contrast to hear unless side A is built from the
        # plain spelling instead of from `soften()`. That is what the fourth
        # field does, and it is the one row here that is not what the app
        # really sends. It is a hearing check, not a question. (`satelit`
        # was the first choice and the `[tdnl][eé]` guard below refused it,
        # which is the guard doing its job.)
        ("ticho", "Bolo tam ticho.", "a", False),
        ("nikam", "Dnes nikam nejdem.", "a", False),
        ("nikotín", "Cigarety obsahujú nikotín.", "b", True),
    ),
    # The sitting of 2026-09-19 answered `hardy` and raised a sharper
    # question. All six `t`/`l` rows came back INDISTINGUISHABLE - Supertonic
    # already reads `boli`, `mali`, `myslím`, `polícia`, `univerzitu` and
    # `politika` hard by itself, so there are no 2,278 words to fix and the
    # `y` rewrite would buy nothing there.
    #
    # The controls said something else. `ticho` behaved - B was wrong, so the
    # `t` swap really does force a hard sound and the listener could hear it.
    # But `nikam` came back indistinguishable, and `nikotín` was heard as
    # "ňikotýn" on BOTH sides: the `tí` went hard and the `ny` did not. Twice
    # over, a `y` after `n` failed to harden.
    #
    # That contradicts the rule this project has relied on since the first
    # sitting - "respell ni/ti/di/li as ny/ty/dy/ly" - for one of the four
    # letters. So this batch asks about `n` on its own, against `t` and `d`
    # and `l` as the comparison, in the one shape where the answer is not in
    # doubt: words this app already ships hardened and reads correctly.
    # One word per letter, so a failure names the letter rather than the word.
    # Side A is the plain spelling and side B the `y` one; for the four
    # shipped words that means A is what the app sent before this question
    # existed and B is what it sends now.
    "nswap": (
        ("nikotín", "Cigarety obsahujú nikotín.", None, True),     # n and t
        ("univerzitu", "Skončil univerzitu.", None, True),         # n alone
        ("kognitívny", "Je to kognitívny proces.", None, True),    # n and t
        ("kandidát", "Prišiel nový kandidát.", None, True),        # d alone
        ("polícia", "Prišla polícia.", None, True),                # l alone
        # `ticho` is the hearing check: `t` is the one letter the last
        # sitting proved the swap works on, so B must be heard as wrong. If
        # it is not, nothing else in this batch can be believed.
        ("ticho", "Bolo tam ticho.", "a", False),
    ),
    # `nswap` found one word wrong and could not explain it. `nikotín` came
    # back wrong in BOTH spellings while `univerzitu` - also an `n` before
    # `i` - came back right in both, so "the letter `n` is broken" does not
    # survive its own evidence. This batch asks whether `nikotín` is alone.
    #
    # Every question row is `n` before `i` and NOTHING else: no `t`, no `d`,
    # no `l` in a softenable spot, so a wrong answer names the letter. That
    # is the one thing `nikotín` could not do - it carries a `tí` as well,
    # which is why it was a poor first witness.
    #
    # All six are loan words at least two sources call hard, except `nikel`,
    # which one source calls hard and which is held for the ear - so a
    # verdict here also releases a held word, at no extra cost.
    "nbefore_i": (
        ("munícia", "Došla im munícia.", None, True),
        ("biznismen", "Je to úspešný biznismen.", None, True),
        ("nigéria", "Nigéria je veľká krajina.", None, True),
        ("nitroglycerín", "Vyrobili nitroglycerín.", None, True),
        ("nikel", "Tá zliatina obsahuje nikel.", None, True),
        # the word that started this, repeated to see whether it fails twice
        ("nikotín", "Cigarety obsahujú nikotín.", None, True),
        # `pani` is the soft control and is deliberately not `nikto`: Slovak
        # negates with `ne`, so almost every natural sentence holding `nikto`
        # drags a before-e softening in beside it and muddies the row.
        ("pani", "Tá pani je veľmi milá.", "a", False),
        ("ticho", "Bolo tam ticho.", "a", False),
    ),
}


#: A sitting with one clip per row. The question is not "which of these two"
#: but "is this right?", and there is nothing to compare a finished sentence
#: against - inventing a B side would invent a question.
#:
#: `read` is the acceptance check for the coverage work of 2026-09-19: the
#: words that layer newly hardens, in sentences, read exactly as the app
#: reads them, plus controls that must not have moved. The whole point is
#: that these go through `soften()` like any other text, so what is heard is
#: what a reader hears.
#:
#: `hoteli` was in the first cut and is not here: its `ťe` cannot be spelled
#: away, the ear already called it wrong, and it is recorded as the
#: structural limit it is. Asking again would waste a row on a known answer.
SENTENCE_PROBES = {
    "read": (
        ("tím", "Náš tím vyhral zápas.", "hard t - like English 'team'"),
        ("nika", "V stene bola malá nika.", "hard n"),
        ("diva", "Operná diva prišla neskoro.", "hard d"),
        ("yeti", "V Himalájach vraj žije yeti.", "hard t"),
        ("idey", "Nové idey menia svet.", "hard d"),
        ("nikel", "Tá zliatina obsahuje nikel.", "hard n - your own verdict"),
        ("nikam", "Dnes nikam nejdem.", "CONTROL - must stay soft"),
        ("neurobil", "Nič som neurobil.", "CONTROL - must stay soft"),
        ("deti", "Malé deti sa hrajú vonku.", "CONTROL - must stay soft"),
        ("teplote", "Pri vysokej teplote voda vrie.", "CONTROL - soft twice"),
    ),
}


#: Candidate spellings for the words recorded as wrong in every spelling the
#: rules can produce, so the ear can pick one and `say_as` can carry it.
#:
#: Two of the five are explained, and the explanation is worth more than the
#: two words. espeak reads `lítium` as `liːtʲium` and `nihónium` as
#: `ɲihoːɲium` - soft on a consonant `_harden_word` refuses to touch, because
#: the `i` before a vowel looks like the start of a diphthong (`inžinier`,
#: `jedenie`). In a Latin `-ium` ending it is not a diphthong, it is its own
#: syllable, and **115 of the commonest 200,000 Slovak words end that way**:
#: `štúdium`, `pódium`, `médium`, `plutónium`. If `lítyum` is right, the
#: guard has a hole in it far bigger than these five words.
#:
#: The other three are unexplained: one swappable letter each, tried both
#: ways, both wrong. So those candidates change something else - a `j` in the
#: hiatus - and if none lands, the honest answer is that a reader who needs
#: the word wants a Dictionary row.
#:
#: The text is spoken VERBATIM: `render()` seeds the cache so `soften()` is a
#: no-op, which is the whole point - these spellings are the answer, not an
#: input to a rule.
SPELLING_PROBES = {
    # `nikotín` survived the `fix` sitting as the one word wrong in every
    # spelling - and by then EVERY combination of hard and soft on its two
    # consonants had been heard wrong: `nikotín`, `nykotýn`, `nykotín`,
    # `nikotýn`. So the fault is neither the `n` nor the `t`, and two
    # hypotheses are left that no sitting has touched:
    #
    # - **vowel length.** espeak says `nikotʲiːn`; nothing has asked whether
    #   the long `í` is what Supertonic gets wrong.
    # - **an unlucky roll.** Supertonic is stochastic, and this repo already
    #   records a clip mangled badly enough on one roll to look like a
    #   finding. A spelling heard wrong ONCE has not been heard wrong.
    #
    # So the two shipped spellings are here twice each, with different rolls,
    # and the short-vowel forms are here for the first time. If a repeat of a
    # spelling already called wrong comes back right, the word was never
    # broken and no Dictionary row is needed at all.
    # Seven spellings and two rolls all came back wrong, and then the
    # sittings were looked at together: every one of them had used the SAME
    # carrier, "Cigarety obsahujú ...". So the sentence has never been a
    # variable, and it is the obvious remaining one - a word can be spoken
    # badly because of what sits beside it.
    #
    # That is a fault in how the question was asked, not in the word. The
    # rule it leaves behind: vary the carrier before concluding a word is
    # unsayable, the same way a doubted clip gets a second roll.
    "carrier": (
        ("nikotín", "V tabaku je nikotín.", "plain, new sentence"),
        ("nikotín", "V tabaku je nykotýn.", "hardened, new sentence"),
        ("nikotín", "Je to jed, nikotín.", "plain, another sentence"),
        ("nikotín", "Je to jed, nykotýn.", "hardened, another sentence"),
        ("nikotín", "Nikotín.", "plain, on its own"),
        ("nikotín", "Nykotýn.", "hardened, on its own"),
        ("deti", "Malé ďeťi sa hrajú vonku.", "CONTROL - must sound right"),
    ),
    "nikotin": (
        ("nikotín", "Cigarety obsahujú nykotýn.", "today's spelling, roll 1"),
        ("nikotín", "Cigarety obsahujú nykotýn.", "today's spelling, roll 2"),
        ("nikotín", "Cigarety obsahujú nikotín.", "as written, roll 1"),
        ("nikotín", "Cigarety obsahujú nikotín.", "as written, roll 2"),
        ("nikotín", "Cigarety obsahujú nykotyn.", "both hard, both SHORT"),
        ("nikotín", "Cigarety obsahujú nikotin.", "as written, both SHORT"),
        ("nikotín", "Cigarety obsahujú nykotin.", "hard n, short i"),
        ("deti", "Malé ďeťi sa hrajú vonku.", "CONTROL - must sound right"),
    ),
    "fix": (
        ("lítium", "Batéria obsahuje lítium.", "as it is written"),
        ("lítium", "Batéria obsahuje lýtium.", "what the app says today"),
        ("lítium", "Batéria obsahuje lítyum.", "hard t - the -ium guard"),
        ("lítium", "Batéria obsahuje lýtyum.", "both hard"),
        ("nihónium", "Objavili prvok nihónium.", "as it is written"),
        ("nihónium", "Objavili prvok nyhónium.", "what the app says today"),
        ("nihónium", "Objavili prvok nyhónyum.", "both n hard - the -ium guard"),
        ("nikotín", "Cigarety obsahujú nykotýn.", "what the app says today"),
        ("nikotín", "Cigarety obsahujú nykotín.", "hard n, soft t - as espeak reads it"),
        ("nikotín", "Cigarety obsahujú nikotýn.", "soft n, hard t"),
        ("nigéria", "Krajina Nygéria leží v Afrike.", "what the app says today"),
        ("nigéria", "Krajina Nygérija leží v Afrike.", "a j in the hiatus"),
        ("nigéria", "Krajina Nigérija leží v Afrike.", "soft n, j in the hiatus"),
        ("nikózia", "Mesto Nykózia leží na Cypre.", "what the app says today"),
        ("nikózia", "Mesto Nykózija leží na Cypre.", "a j in the hiatus"),
        ("nikózia", "Mesto Nikózija leží na Cypre.", "soft n, j in the hiatus"),
        ("deti", "Malé ďeťi sa hrajú vonku.", "CONTROL - must sound right"),
        ("nikel", "Tá zliatina obsahuje nykel.", "CONTROL - must sound right"),
    ),
}


def spelling_trials(name: str) -> list[dict]:
    """One clip per candidate spelling, spoken exactly as written."""
    rows = []
    for i, (word, text, listen) in enumerate(SPELLING_PROBES[name]):
        rows.append({"id": f"fix-{i:03d}", "word": f"{word} - {listen}",
                     "target": word, "roll": i,
                     "kind": "control" if "CONTROL" in listen else "probe",
                     "a": text, "b": None, "voice": LETTER_VOICE,
                     "expect": None, "spelling": text})
    return rows


def sentence_trials(name: str) -> list[dict]:
    """One clip per row, read exactly as `/api/speak` would read it."""
    rows = []
    for i, (word, sentence, listen) in enumerate(SENTENCE_PROBES[name]):
        said = slovak.soften(sentence)
        rows.append({"id": f"read-{i:03d}", "word": f"{word} - {listen}",
                     # `word` is a label for the listener and carries the
                     # hint; `target` is the word itself, which is what
                     # `apply_ab_verdicts` has to act on.
                     "target": word,
                     "kind": "control" if "CONTROL" in listen else "probe",
                     "a": said, "b": None, "voice": LETTER_VOICE,
                     "expect": None})
    return rows


def letters_probe_trials(name: str) -> list[dict]:
    """A/B on the plain letters, for the lane Supertonic actually reads.

    A is `soften()` on the whole sentence - byte for byte what `/api/speak`
    hands the engine today. B is that sentence with `_harden_word` applied to
    the one target word and nothing else, so the two clips differ in exactly
    one place.
    """
    rows = []
    for i, row in enumerate(LETTER_PROBES[name]):
        target, sentence, expect = row[:3]
        plain_a = len(row) > 3 and row[3]
        if _E_BEFORE_E_RE.search(target):
            raise SystemExit(
                f"{target!r} has a consonant before `e`, which no spelling "
                "can harden - the pair would ask about something that cannot "
                "change. Pick a target whose only question is `ti di ni li`.")
        a = sentence if plain_a else slovak.soften(sentence)
        # The hard side is built from the word as WRITTEN in the sentence,
        # never from the softened one and never from the row's lower-case
        # label. `_harden_word` looks for a plain `[tdnl]` before an `i`, and
        # `soften()` may already have put a `ť` there - `ticho` comes back
        # `ťicho` and the swap would never fire. It is also case-preserving,
        # so it has to be handed `Mali` to give back `Maly`.
        written = _find_word(sentence, target)
        if written is None:
            raise SystemExit(f"{target!r} is not in {sentence!r}")
        hard = slovak._harden_word(written)
        if hard == written:
            raise SystemExit(
                f"{target}: the `y` swap does not fire on it, so the two "
                "sides would be identical and there is no question to ask")
        in_a = _find_word(a, target)
        b = a.replace(in_a, hard, 1) if in_a else a
        if a == b:
            raise SystemExit(f"{target!r} is not in {a!r}")
        rows.append({"id": f"probe-{i:03d}", "word": target, "kind":
                     "control" if expect else "probe", "a": a, "b": b,
                     "voice": LETTER_VOICE, "expect": expect})
    return rows


def _find_word(text: str, target: str) -> str | None:
    """The word in `text` that `target` names, exactly as `text` spells it.

    Matched with diacritics stripped and case folded, because the caller asks
    about `ticho` while side A may hold `ťicho` and the sentence may hold
    `Ticho`. The caller needs the real spelling back, to keep the case
    through `_harden_word` and to replace the right characters.
    """
    want = slovak._strip_diacritics(target.lower())
    for word in slovak._WORD_RE.findall(text):
        if slovak._strip_diacritics(word.lower()) == want:
            return word
    return None


def probe_trials(name: str) -> list[dict]:
    backend = slovak._get_ipa_backend()
    rows = []
    for i, row in enumerate(PROBES[name]):
        label, soft, hard = row[:3]
        a = backend.phonemize([soft])[0].strip()
        b = harden_text(hard, row[3] if len(row) > 3 else None)
        if a == b:
            raise SystemExit(f"{label}: the two sides are identical")
        rows.append({"id": f"probe-{i:03d}", "word": label, "kind": "probe",
                     "a": f"[[ {a} ]]", "b": f"[[ {b} ]]",
                     "voice": PHONEME_VOICE})
    return rows


def trials(count: int, supertonic_only: bool = False,
           ) -> tuple[list[dict], dict[str, int]]:
    """The sitting's trials, plus held-word skip counts by triage bucket.

    With `supertonic_only` off (the default) this is the legacy mixed
    sitting, byte-identical to before: letters pairs on Supertonic, the rest
    as phoneme blocks on Piper, words neither lane can tell apart skipped
    silently. With it on, trials come only from `as_letters` pairs on
    `supertonic:*` voices - words with before-`e` softening at stake
    (`_e_at_stake`) are excluded by design, and so is anything without a
    letters contrast. `skipped` counts the held slice only, by the todo 1
    buckets: e-only (no letters pair, e at stake), no-question (no letters
    pair, nothing at stake), mixed (letters pair but e at stake too).
    """
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    rank = ranks()
    # Ordering rule: a word absent from FREQ sorts AFTER every ranked word,
    # then alphabetically among themselves.
    held = sorted(audit["held_for_the_ear"],
                  key=lambda w: (w.lower() not in rank,
                                 rank.get(w.lower(), w.lower())))

    skipped = {"e-only": 0, "no-question": 0, "mixed": 0}
    rows: list[dict] = []
    for kind, words in (("held", held[:count]),
                        ("ending", ENDING_WORDS),
                        ("control", CONTROLS)):
        for word in words:
            if supertonic_only:
                pair = as_letters(word)
                e = _e_at_stake(word)
                # A multi-word entry cannot put one question. `as_letters`
                # hardens the whole string, so `list títovi` becomes `lyst
                # týtovi` and asks about `list` - an ordinary Slovak word
                # that has no business being hardened - at the same time as
                # the word actually held. A row the listener cannot answer
                # with one judgement is the mistake `hoteli` already cost a
                # sitting for, so these are skipped rather than muddied.
                if pair is not None and " " in word:
                    if kind == "held":
                        skipped["no-question"] += 1
                    continue
                if pair is None or e:
                    if kind == "held":
                        skipped["mixed" if pair is not None
                                else ("e-only" if e else "no-question")] += 1
                    continue
                voice = LETTER_VOICE
            else:
                pair, voice = as_letters(word), LETTER_VOICE
                if pair is None:
                    pair, voice = as_phonemes(word), PHONEME_VOICE
                if pair is None:
                    # Neither letters nor phonemes differ, so there is no
                    # question to put: espeak already reads this word the
                    # way we would.
                    continue
            # The expected answer rides along for controls, so the page can
            # say a control has been contradicted while the sitting is still
            # running. It is read from `apply_ab_verdicts.CONTROLS`, which is
            # the gate that will check it afterwards - a second copy here
            # could disagree with the thing doing the checking.
            from tools import apply_ab_verdicts
            rows.append({"id": f"{kind}-{len(rows):03d}", "word": word,
                         "kind": kind, "a": pair[0], "b": pair[1],
                         "voice": voice,
                         "expect": apply_ab_verdicts.CONTROLS.get(word)
                         if kind == "control" else None})
    return rows, skipped


def check_supertonic_controls(rows: list[dict]) -> list[str]:
    """Control polarities missing from a Supertonic-only sitting.

    An empty list means go ahead: at least one must-harden (expects `b`)
    and one must-soften (expects `a`) control survived the filter. The
    expected answer per word is read LIVE from `apply_ab_verdicts.CONTROLS`
    on every call - a pinned copy here would drift silently when the data
    changes. A sitting without opposite controls cannot catch a mangled
    clip, which is the handover opposite-controls rule.
    """
    from tools import apply_ab_verdicts
    want = apply_ab_verdicts.CONTROLS
    have = {want[r["word"]] for r in rows
            if r.get("kind") == "control" and r["word"] in want}
    missing = []
    if "b" not in have:
        missing.append("must-harden")
    if "a" not in have:
        missing.append("must-soften")
    return missing


def clip_name(trial: dict, side: str) -> str:
    """The file a trial's clip goes in, named after what is IN it.

    It used to be `{id}-{side}.wav`, and the id is a **position** -
    `held-001` is whichever word sorted second. `render()` skips a file that
    already exists, so a sitting whose list had changed served the clips of
    the old one: on 2026-09-19 `lítium` played the word `nikel`, rendered
    two weeks earlier when that position held a different word. Nothing
    anywhere said so - the page looked perfect and the audio was simply the
    wrong word.

    So the name carries a hash of the text and the voice. Different content
    is a different file by construction, the skip stays safe, and a stale
    clip can only ever be an unused file rather than a wrong answer.
    """
    # `roll` is in the key so the SAME text can be rendered twice and get two
    # files. Supertonic is stochastic, and the repo has a recorded case of one
    # unlucky roll mangling a clip badly enough to look like a finding. A
    # spelling called wrong once has not been called wrong.
    key = f"{trial[side]}\x00{trial['voice']}\x00{trial.get('roll', 0)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"{trial['id']}-{side}-{digest}.wav"


def name_clips(rows: list[dict]) -> None:
    """Give every trial its two filenames, in place."""
    for trial in rows:
        for side in ("a", "b"):
            # A one-sided row carries `b: None`. It gets no file name, and
            # the page skips the clip rather than asking for a missing wav.
            trial[f"{side}_file"] = (clip_name(trial, side)
                                     if trial.get(side) else None)


def sweep(out: Path, rows: list[dict]) -> int:
    """Delete clips in `out` that no trial in this sitting refers to.

    Not tidiness: a folder holding the audio of three different sittings is
    how the wrong-clip bug stayed invisible. What is on disk should be what
    the page can play, and nothing else.
    """
    keep = {t[f"{s}_file"] for t in rows for s in ("a", "b")
            if t.get(f"{s}_file")}
    gone = 0
    for path in out.glob("*.wav"):
        if path.name not in keep:
            path.unlink()
            gone += 1
    return gone


def render(text: str, voice: str, path: Path) -> None:
    # The exact text has to reach the engine untouched. `soften()` looks in
    # its cache first, so seeding the word to itself makes the whole step a
    # no-op without any flag or detour; a phoneme block is already past it.
    slovak._cache[text] = text
    eng, chosen = app.engines.resolve(voice)
    # Supertonic refuses a step count of zero and Piper ignores the number
    # entirely, so the engine's own default is the only value that suits both.
    steps = eng.capabilities.default_steps or 1
    audio, _dur, _t, _src = app.synthesize(text, voice, "sk", steps, 1.0)
    a = np.asarray(audio).squeeze()
    rate = chosen.sample_rate or eng.sample_rate
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())


PAGE = '''<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slovak A/B</title>
<style>
  :root {
    --bg: #121212; --card: #1e1e1e; --ink: #e8e6e3; --dim: #9aa0a6;
    --line: #2f2f2f; --accent: #7cc4ff; --ok: #6ee7a8; --bad: #ff8b7a;
    --warn: #ffd479;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 15px/1.5 "Segoe UI", system-ui, sans-serif;
  }
  header {
    position: sticky; top: 0; z-index: 5; background: var(--bg);
    border-bottom: 1px solid var(--line); padding: 14px 20px 10px;
  }
  h1 { font-size: 17px; margin: 0 0 8px; font-weight: 600; }
  #bar { height: 4px; background: var(--line); border-radius: 2px; }
  #bar > i { display: block; height: 100%; width: 0;
             background: var(--accent); border-radius: 2px;
             transition: width .2s; }
  .meta { display: flex; gap: 16px; flex-wrap: wrap; align-items: center;
          color: var(--dim); font-size: 13px; margin-top: 8px; }
  #saved { color: var(--ok); }
  #saved.pending { color: var(--warn); }
  #saved.fail { color: var(--bad); }
  main { padding: 16px 20px 40px; max-width: 900px; margin: 0 auto; }
  .trial {
    background: var(--card); border: 1px solid var(--line);
    border-radius: 10px; padding: 12px 14px; margin-bottom: 10px;
  }
  .trial.here { border-color: var(--accent); }
  .head { display: flex; gap: 10px; align-items: baseline;
          margin-bottom: 10px; }
  .word { font-size: 16px; font-weight: 600; }
  .tag { font-size: 11px; letter-spacing: .06em; text-transform: uppercase;
         color: var(--dim); border: 1px solid var(--line);
         border-radius: 999px; padding: 1px 8px; }
  .tag.control { color: var(--warn); border-color: var(--warn); }
  .tag.verdict-ok { color: var(--ok); border-color: var(--ok); }
  .tag.verdict-bad { color: var(--bad); border-color: var(--bad); }
  .clip {
    display: grid; grid-template-columns: 26px 1fr auto; gap: 12px;
    align-items: center; padding: 9px 10px; border-radius: 8px;
    border: 1px solid transparent; cursor: pointer;
  }
  .clip:hover { background: #262626; }
  .clip.here { border: 2px solid #7cc4ff; background: #23303a; }
  .clip:focus { outline: 2px solid #7cc4ff; outline-offset: 2px; }
  .side { color: var(--dim); font-weight: 600; }
  .say { font-size: 16px; }
  .say b { color: var(--accent); font-weight: 700; }
  .mark { display: flex; gap: 6px; }
  .mark button {
    font: inherit; font-size: 13px; padding: 3px 10px; cursor: pointer;
    border-radius: 6px; border: 1px solid var(--line);
    background: #252525; color: var(--dim);
  }
  .mark button.on.ok { background: #14532d; border-color: var(--ok);
                       color: var(--ok); }
  .mark button.on.bad { background: #4a1d17; border-color: var(--bad);
                        color: var(--bad); }
  kbd { background: #262626; border: 1px solid var(--line);
        border-bottom-width: 2px; border-radius: 4px; padding: 0 5px;
        font: inherit; font-size: 12px; }
  #keys { color: var(--dim); font-size: 13px; margin: 0 0 14px;
          line-height: 2; }
  #alarm { display: none; margin: 0 0 14px; padding: 10px 12px;
           border-radius: 8px; border: 1px solid var(--bad);
           background: #2a1512; color: var(--bad); }
  #alarm.on { display: block; }
  footer { color: var(--dim); font-size: 13px; padding: 0 20px 40px;
           max-width: 900px; margin: 0 auto; }
</style>
<header>
  <h1>Slovak A/B &mdash; is each clip correct?</h1>
  <div id="bar"><i></i></div>
  <div class="meta">
    <span id="progress"></span>
    <span id="rate"></span>
    <span id="autoplay"></span>
    <span id="saved"></span>
  </div>
</header>
<main>
<p id="keys">
  <kbd>Space</kbd> play again &middot;
  <kbd>Enter</kbd> correct &middot;
  <kbd>Backspace</kbd> wrong &middot;
  <kbd>&uarr;</kbd><kbd>&darr;</kbd><kbd>&larr;</kbd><kbd>&rarr;</kbd>
  or <kbd>Tab</kbd> move &middot;
  <kbd>P</kbd> autoplay on/off &middot;
  <kbd>-</kbd><kbd>=</kbd> slower/faster &middot;
  <kbd>0</kbd> reset to 0.8x
</p>
<div id="alarm"></div>
<div id="rows"></div>
</main>
<footer id="summary"></footer>
<footer><button id="download" hidden>Download verdicts</button></footer>
<script>
const TRIALS = __TRIALS__;
const RATE_DEFAULT = 0.8, RATE_STEP = 0.1, RATE_MIN = 0.5, RATE_MAX = 1.0;
const KEY = "sk-ab-verdicts";

// One entry per CLIP, not per trial. "Both right" and "both wrong" are
// then ordinary answers rather than extra buttons: each clip is judged on
// its own and the row's summary is derived. The A-vs-B question could not
// express either, which is what sent a whole sitting back.
// The key is the FILE, not the position. `held-001` is whichever word sorted
// second, and a sitting rendered from a changed list once served the clips of
// the old one under those names - `lítium` played `nikel`. The file name now
// carries a hash of its own audio's text, so it cannot happen, and a mark
// keyed the same way cannot follow a position onto a different word either.
// The key is the FILE NAME, exactly - never a tidied version of it. `mark()`
// writes `marks[CLIPS[i].key]` and `payload()` reads `marks[t.a_file]`, so
// the moment those two spellings differ every answer is written to one key
// and read back from another. They did differ, by a stripped `.wav`, and the
// result was a page that lit its buttons, counted its progress and saved a
// file of nulls - 21 words of listening lost with nothing on screen wrong.
//
// A row may also have one clip: "is this sentence read correctly?" has
// nothing to compare against, and inventing a B side would invent a question.
const CLIPS = [];
TRIALS.forEach((t, row) => {
  CLIPS.push({key: t.a_file, file: t.a_file, row: row, side: "a", trial: t});
  if (t.b_file) {
    CLIPS.push({key: t.b_file, file: t.b_file, row: row, side: "b", trial: t});
  }
});

// The saved file is the truth; browser storage is only a local cache of it.
//
// It was the other way round, and a port number destroyed a finished sitting.
// A browser keeps storage PER ORIGIN, and an origin includes the port - so
// moving the same sitting from 7864 to 7865 put the answers in a box the new
// page could not open. It loaded empty, saved empty over a full file, and 21
// words of listening were gone.
//
// So the page now asks the server what is already answered and starts from
// that. A different port, a different browser, a cleared cache: all recover.
// Local marks are overlaid on top, because a mark made here is newer than
// whatever was fetched a moment ago.
let marks = {};
try { marks = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}

function adopt(rows) {
  const fetched = {};
  rows.forEach(r => {
    if (r.a_verdict) fetched[r.a_file] = r.a_verdict;
    if (r.b_verdict) fetched[r.b_file] = r.b_verdict;
  });
  marks = {...fetched, ...marks};
  try { localStorage.setItem(KEY, JSON.stringify(marks)); } catch (e) {}
  render();
}
let cur = 0, rate = RATE_DEFAULT, autoplay = true, audio = null;

// The listener has to know WHICH letters changed, or they are hunting for a
// difference they were never told about. A and B differ in one word, so the
// common head and tail are stripped and what is left is marked.
function diff(a, b) {
  let h = 0;
  while (h < a.length && h < b.length && a[h] === b[h]) h++;
  let t = 0;
  while (t < a.length - h && t < b.length - h &&
         a[a.length - 1 - t] === b[b.length - 1 - t]) t++;
  return [h, a.length - t];
}

function esc(s) {
  return s.replace(/[&<>]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]));
}

function marked(text, from, to) {
  if (to <= from) return esc(text);
  return esc(text.slice(0, from)) + "<b>" + esc(text.slice(from, to)) +
         "</b>" + esc(text.slice(to));
}

function rowVerdict(t) {
  const a = marks[t.a_file];
  if (!t.b_file) return a ? (a === "ok" ? "correct" : "wrong") : null;
  const b = marks[t.b_file];
  if (!a || !b) return null;
  if (a === "ok" && b === "ok") return "both right";
  if (a === "bad" && b === "bad") return "both wrong";
  return a === "ok" ? "A right, B wrong" : "B right, A wrong";
}

// A control names the side that must be right. Saying so the moment it is
// contradicted is the whole point: a sitting whose controls failed cannot be
// trusted, and finding that out at the end wastes the sitting.
function controlBroken() {
  return TRIALS.filter(t => {
    if (!t.expect) return false;
    const good = marks[t.expect === "a" ? t.a_file : t.b_file];
    const other = marks[t.expect === "a" ? t.b_file : t.a_file];
    return (good && good !== "ok") || (other && other === "ok");
  });
}

function play(i) {
  const c = CLIPS[i];
  if (audio) { audio.pause(); audio = null; }
  audio = new Audio(c.file);
  audio.preservesPitch = false;
  audio.mozPreservesPitch = false;
  audio.webkitPreservesPitch = false;
  audio.addEventListener("loadedmetadata", () => { audio.playbackRate = rate; });
  audio.playbackRate = rate;
  audio.play().catch(() => {});
}

function focusClip(i, doPlay) {
  if (i < 0 || i >= CLIPS.length) return;
  cur = i;
  render();
  const el = document.getElementById("clip-" + CLIPS[i].key);
  if (el) { el.focus(); el.scrollIntoView({block: "center"}); }
  if (doPlay && autoplay) play(i);
}

function mark(i, v) {
  marks[CLIPS[i].key] = v;
  try { localStorage.setItem(KEY, JSON.stringify(marks)); } catch (e) {}
  save();
  if (i + 1 < CLIPS.length) focusClip(i + 1, true); else render();
}

// Saving is not the listener's job. Every mark is posted to the little
// server `--serve` starts, which writes the file beside the clips; with no
// server (the page opened straight off disk) the POST fails, the badge says
// so, and the Download button is still there.
let saveT = null, saveState = "";
function save() {
  setSaved("pending");
  clearTimeout(saveT);
  saveT = setTimeout(() => {
    fetch("verdicts", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload(), null, 1),
    }).then(r => setSaved(r.ok ? "ok" : r.status === 409 ? "stale" : "fail"))
      .catch(() => setSaved("fail"));
  }, 250);
}

// The Download button is hidden until a save actually fails. Offering it
// beside a working auto-save reads as a step the listener still has to
// take, and they took it - downloading a second copy of a file that was
// already on disk, into a folder nothing here reads.
function setSaved(s) {
  saveState = s;
  const el = document.getElementById("saved");
  el.className = s === "ok" ? "" : s;
  el.textContent = s === "ok" ? "saved automatically - nothing to do" :
                   s === "pending" ? "saving..." :
                   s === "stale" ? "not saved - another page has more answers"
                                   + " than this one; close this tab" :
                   s === "fail" ? "could not save - use the button below" : "";
  document.getElementById("download").hidden = s !== "fail";
}

// `verdict` keeps the old a/b/same vocabulary because
// `tools/apply_ab_verdicts.py` reads it and nothing there needed changing.
// The per-clip marks are the new information and ride beside it; `summary`
// is the sentence a human reads.
function payload() {
  return TRIALS.map(t => {
    const a = marks[t.a_file] || null, b = marks[t.b_file] || null;
    let v = null;
    if (a && b) v = a === b ? "same" : (a === "ok" ? "a" : "b");
    return {...t, a_verdict: a, b_verdict: b, verdict: v,
            summary: rowVerdict(t)};
  });
}

function render() {
  const rows = document.getElementById("rows");
  rows.replaceChildren();
  TRIALS.forEach((t, r) => {
    // A one-sided row has nothing to diff against, and nothing to mark: the
    // question is whether the sentence is right, not which half changed.
    const [from, to] = t.b ? diff(t.a, t.b) : [0, 0];
    const [bFrom, bTo] = t.b ? diff(t.b, t.a) : [0, 0];
    const div = document.createElement("div");
    div.className = "trial" + (CLIPS[cur].row === r ? " here" : "");
    const v = rowVerdict(t);
    div.innerHTML =
      '<div class="head"><span class="word"></span>' +
      '<span class="tag ' + (t.kind === "control" ? "control" : "") + '"></span>' +
      (v ? '<span class="tag ' +
           (v === "both right" || v === "both wrong" ? "" : "verdict-ok") +
           '">' + esc(v) + "</span>" : "") +
      "</div>";
    div.querySelector(".word").textContent = t.word;
    div.querySelector(".tag").textContent =
      t.kind + (t.expect ? " - " + t.expect.toUpperCase() + " must be right" : "");
    const sides = t.b ? [["a", t.a, from, to], ["b", t.b, bFrom, bTo]]
                      : [["a", t.a, 0, 0]];
    sides.forEach(([side, text, f, e]) => {
      const i = CLIPS.findIndex(c => c.row === r && c.side === side);
      const c = document.createElement("div");
      c.className = "clip" + (i === cur ? " here" : "");
      c.id = "clip-" + CLIPS[i].key;
      c.tabIndex = 0;
      c.innerHTML =
        '<span class="side">' + side.toUpperCase() + "</span>" +
        '<span class="say">' + marked(text, f, e) + "</span>" +
        '<span class="mark">' +
        '<button class="ok' + (marks[CLIPS[i].key] === "ok" ? " on" : "") +
        '" data-v="ok">correct</button>' +
        '<button class="bad' + (marks[CLIPS[i].key] === "bad" ? " on" : "") +
        '" data-v="bad">wrong</button></span>';
      c.querySelectorAll("button").forEach(b => {
        b.onclick = ev => { ev.stopPropagation(); mark(i, b.dataset.v); };
      });
      c.onclick = () => focusClip(i, true);
      div.appendChild(c);
    });
    rows.appendChild(div);
  });

  const done = CLIPS.filter(c => marks[c.key]).length;
  document.getElementById("progress").textContent =
    done + " / " + CLIPS.length + " clips judged";
  document.querySelector("#bar > i").style.width =
    (100 * done / CLIPS.length) + "%";
  document.getElementById("rate").textContent = "speed " + rate.toFixed(1) + "x";
  document.getElementById("autoplay").textContent =
    "autoplay " + (autoplay ? "on" : "off");

  const broken = controlBroken();
  const alarm = document.getElementById("alarm");
  alarm.className = broken.length ? "on" : "";
  alarm.textContent = broken.length
    ? "A control disagrees: " + broken.map(t => t.word).join(", ") +
      ". Either the clip is mangled or the sitting cannot be trusted - say so"
    : "";

  document.getElementById("summary").textContent = done === CLIPS.length
    ? "All judged. The file is saved beside the clips; nothing else to do."
    : "";
}

document.addEventListener("keydown", e => {
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  const k = e.key;
  if (k === " " || k === "Spacebar") { e.preventDefault(); play(cur); }
  else if (k === "Enter") { e.preventDefault(); mark(cur, "ok"); }
  else if (k === "Backspace" || k === "Delete") {
    e.preventDefault(); mark(cur, "bad");
  }
  else if (k === "ArrowDown" || k === "ArrowRight") {
    e.preventDefault(); focusClip(cur + 1, true);
  }
  else if (k === "ArrowUp" || k === "ArrowLeft") {
    e.preventDefault(); focusClip(cur - 1, true);
  }
  else if (k === "Tab") {
    e.preventDefault(); focusClip(cur + (e.shiftKey ? -1 : 1), true);
  }
  else if (k === "p" || k === "P") { autoplay = !autoplay; render(); }
  else if (k === "-") setRate(rate - RATE_STEP);
  else if (k === "=" || k === "+") setRate(rate + RATE_STEP);
  else if (k === "0") setRate(RATE_DEFAULT);
  else return;
});

function setRate(v) {
  rate = Math.min(RATE_MAX, Math.max(RATE_MIN, Math.round(v * 10) / 10));
  if (audio) audio.playbackRate = rate;
  render();
}

document.getElementById("download").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(payload(), null, 1)],
                                        {type: "application/json"}));
  a.download = "ab_verdicts.json";
  a.click();
};

render();
focusClip(0, false);

// Fetch first, save second, and never the other way round: an empty page
// that saved before it had asked is exactly what wiped the sitting.
fetch("verdicts.json", {cache: "no-store"})
  .then(r => r.ok ? r.json() : [])
  .then(rows => { adopt(rows); setSaved("ok"); })
  .catch(() => setSaved(""));
</script>
'''


def _answered(rows: list) -> int:
    """How many clips a payload actually carries a verdict for."""
    return sum(bool(r.get(f"{s}_verdict"))
               for r in rows if isinstance(r, dict) for s in ("a", "b"))


def _current(out: Path) -> list:
    """What is already saved, or an empty sitting if there is nothing."""
    path = out / "verdicts.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:                           # pragma: no cover - corrupt
        return []


def serve(out: Path, port: int) -> None:
    """Serve the sitting and take its verdicts back, so nobody saves a file.

    A verdict the listener has to download, find and paste is a step that can
    be got wrong and a sitting that can be lost. The page POSTs after every
    mark instead, and this writes `verdicts.json` beside the clips.

    It is deliberately the smallest server that can do that. It binds
    **127.0.0.1 only**, it serves exactly one directory, and the single POST
    path writes exactly one filename inside it - it can reach nothing the
    user owns, which is the rule the module docstring has always stated. It
    is also not the app: a different port, started by hand, gone when this
    process ends.
    """
    import http.server
    import socketserver

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(out), **kw)

        def do_POST(self):                       # noqa: N802 - stdlib name
            if self.path.rstrip("/").rsplit("/", 1)[-1] != "verdicts":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n).decode("utf-8")
            try:
                rows = json.loads(body)          # never write a broken file
            except ValueError:
                self.send_error(400, "not JSON")
                return
            if _answered(rows) < _answered(_current(out)):
                # A save never shrinks a sitting. Every page posts its WHOLE
                # payload from its own browser storage, so a second page open
                # on the same sitting overwrites the first - and a page that
                # has answered nothing posts an empty one the moment it
                # loads. That is not hypothetical: on 2026-09-19 a forgotten
                # tab wiped a finished sitting seconds after it was finished,
                # and the listener had to be told to reload to get it back.
                #
                # The same stance `PATCH /api/history` takes for playback,
                # for the same reason: reports arrive out of order and from
                # more than one place, so the bigger one wins and a stale or
                # empty one is harmless by construction.
                self.send_response(409)
                self.end_headers()
                return
            (out / "verdicts.json").write_text(body, encoding="utf-8")
            self.send_response(204)
            self.end_headers()

        def end_headers(self):                   # noqa: D102
            # A sitting is re-rendered under the same URL every time, and a
            # browser that serves the last one from its cache shows the
            # listener the wrong questions with nothing on screen saying so.
            self.send_header("Cache-Control", "no-store, must-revalidate")
            super().end_headers()

        def log_message(self, *a):               # noqa: D102 - quiet
            pass

    # Binding is checked before anything is printed, because the failure this
    # guards is silent: a second sitting started while the first still held
    # the port died on the bind, and the listener went on answering the OLD
    # sitting at the same address for a full round. `--serve` must either
    # serve THIS sitting or say why it cannot.
    try:
        probe = socketserver.TCPServer(("127.0.0.1", port), None,
                                       bind_and_activate=False)
        probe.server_bind()
        probe.server_close()
    except OSError as exc:
        raise SystemExit(
            f"port {port} is already in use ({exc}).\n"
            "Something is already serving a sitting there - almost certainly\n"
            "an earlier one. Stop it and run this again. The port is a\n"
            "constant on purpose (see SERVE_PORT), so two sittings can never\n"
            "be open at once and a listener can never answer the wrong one.")

    with socketserver.ThreadingTCPServer(("127.0.0.1", port), Handler) as srv:
        srv.allow_reuse_address = True
        print(f"open http://127.0.0.1:{port}/index.html")
        print(f"verdicts land in {(out / 'verdicts.json')}")
        print("Ctrl+C when you are done")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--held", type=int, default=25,
                    help="how many single-source words to include")
    ap.add_argument("--page-only", action="store_true",
                    help="rewrite the page, render no audio")
    ap.add_argument("--probe",
                    choices=sorted(set(PROBES) | set(LETTER_PROBES)
                                   | set(SENTENCE_PROBES)
                                   | set(SPELLING_PROBES)),
                    help="render a small follow-up sitting instead")
    ap.add_argument("--supertonic-only", action="store_true",
                    help="letters lane only: trials only from as_letters pairs"
                    " on supertonic:* voices, e-only/mixed/no-question held"
                    " words skipped and counted; asserts opposite controls"
                    " survived. Applies to the main sitting, not --probe.")
    ap.add_argument("--serve", nargs="?", type=int, const=SERVE_PORT,
                    default=None, metavar="PORT",
                    help=f"after rendering, serve the page on"
                         f" 127.0.0.1:{SERVE_PORT} and write verdicts.json"
                         f" beside the clips as they are marked. Do not pass"
                         f" a different port - see SERVE_PORT")
    args = ap.parse_args(argv)

    out = OUT.parent / f"sk-ab-{args.probe}" if args.probe else OUT
    out.mkdir(parents=True, exist_ok=True)
    if args.probe:
        rows = (spelling_trials(args.probe)
                if args.probe in SPELLING_PROBES
                else sentence_trials(args.probe)
                if args.probe in SENTENCE_PROBES
                else letters_probe_trials(args.probe)
                if args.probe in LETTER_PROBES else probe_trials(args.probe))
    else:
        rows, skipped = trials(args.held,
                               supertonic_only=args.supertonic_only)
    if args.probe or not args.supertonic_only:
        print(f"{len(rows)} trials, {len(rows) * 2} clips")
    else:
        n_skipped = sum(skipped.values())
        print(f"{len(rows)} trials, {len(rows) * 2} clips, "
              f"{n_skipped} skipped (e-only: {skipped['e-only']}, "
              f"no-question: {skipped['no-question']}, "
              f"mixed: {skipped['mixed']})")

    if args.supertonic_only and not args.probe:
        missing = check_supertonic_controls(rows)
        if missing:
            raise SystemExit(
                f"no {' and no '.join(missing)} control survived the"
                " Supertonic-only filter - a sitting without opposite"
                " controls cannot catch a mangled clip, so nothing was"
                " rendered; re-triage the data rather than trusting this"
                " sitting")

    name_clips(rows)
    if not args.page_only:
        for i, t in enumerate(rows, 1):
            for side in ("a", "b"):
                if not t[f"{side}_file"]:
                    continue
                path = out / t[f"{side}_file"]
                if not path.exists():
                    render(t[side], t["voice"], path)
            print(f"  {i}/{len(rows)} {t['word']}", flush=True)
        gone = sweep(out, rows)
        if gone:
            print(f"  removed {gone} clip(s) no trial here refers to")

    (out / "index.html").write_text(
        PAGE.replace("__TRIALS__", json.dumps(rows, ensure_ascii=False)),
        encoding="utf-8")
    print(f"open {(out / 'index.html').relative_to(ROOT)}")
    if args.serve:
        serve(out, args.serve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
