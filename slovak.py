"""Slovak softening and hardening for words Supertonic reads wrong.

This module does two jobs, for two different faults:

1. Slovak softens `t d n l` before `i í e é`: `deti` is said "ďeťi", `tím` is
   said "ťím". The rule has real exceptions, nearly all loan words — `hotel`,
   `telefón` and `technika` keep the hard consonant — so it cannot be applied
   blindly with a regex.
2. Even a loan word's plain, correct spelling is still read soft, because
   Supertonic softens `ti ni di li` by itself — that is the Slovak default,
   and it has no way to know the word is a loan word. A `hard_stems` match
   in `data/sk_hard_words.json` fixes this too, by rewriting the word's own
   `i`/`í` to `y`/`ý` (see `_harden_word`) — Slovak reads `ny ty dy ly` hard
   and `ni ti di li` soft, and `y` sounds identical to `i`.

Supertonic takes letters and nothing else (`capabilities.phonemes` is False),
so the only way to change what it says is to change how the word is written.
`soften()` does that, and it asks **espeak-ng** which words to change rather
than carrying a hand-written exception list. espeak-ng already ships Slovak
letter-to-sound rules plus the loan-word exceptions, and it is already in this
venv because Piper phonemises through it.

Engines that phonemise through espeak-ng themselves — Piper, Kokoro — must not
be sent that text. They would apply the rule a second time. That is what
`Capabilities.native_g2p` is for; `app.synthesize()` reads it.

`to_ipa()` is the other half, for an engine that reads phonemes rather than
letters (`Capabilities.accepts_ipa`; Piper takes `[[ ... ]]` blocks). It is
the same knowledge said in a notation that can hold a hard consonant before
`e` — which is why `danej` is fixable there and nowhere else. Both functions
read the same seed file and the same espeak-ng verdicts; only the notation
differs.

The seed file has grown from a hand-probed list into a measured one. The tools
under `tools/` fetch three published pronunciation sources, compare them
against espeak-ng, and write `data/sk_hard_words.json`; a stem enters it only
when espeak softens the word and two sources independently say it is hard.
What the sources cannot settle is held, inert, in the audit file beside it.

How a word is decided
---------------------
Alignment between letters and IPA is fiddly, so this counts instead. For each
base letter it counts the plain ones sitting before a front vowel (`ti`, `te`,
...) and the soft consonants espeak-ng actually produced. The rewrite happens
**only when those two match**. When they disagree the word is left exactly as
it was — a word we cannot explain is a word for the Dictionary, not for a guess.

The Dictionary wins outright. Slovak never writes `ťi` or `ďe` itself, because
softness before a front vowel is implied by the spelling — so a word that does
was spelled out by hand in `pronunciation.json`, and that letter is left alone.
`matemaťika` is the case: espeak-ng reads the plain word with a hard `te`, and
without this the entry would come back as `maťemaťika`.

Precedence, in order: **user Dictionary > this module's built-in exceptions >
espeak-ng.** The Dictionary wins as above, by never being re-touched. Of the
built-in exceptions, a `hard_stems` match wins outright and skips the espeak
call entirely - a loan word is hard the whole way through, and its `i`/`í`
letters are also rewritten to `y`/`ý` where fault 2 applies (`_harden_word`).
A `hard_words` match says exactly the same thing and takes the same path; it
is matched as a **whole word** rather than as a prefix, which is what lets a
short word like `tím` ship at all and what stops a prefix reaching a word it
never meant. A `hard_suffixes` match only knows about the ending, so it still asks
espeak-ng and only overrules it for the characters inside the matched
suffix; see `_hard_match` and `_soften_word`'s `protect_from`. `hard_suffixes`
never gets the `y` rewrite — `-nej` is an `e` case with no `i` pair in it, so
keeping that path purely positional avoids a second thing to reason about.

Everything is cached per word, so a paragraph costs one espeak call for the
words it has not seen before and a dict lookup for the rest.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

from detect_lang import _strip_diacritics

LANG = "sk"

#: base letter -> (soft letter, the IPA espeak-ng writes for the soft one)
SOFT = {
    "t": ("ť", "tʲ"),
    "d": ("ď", "dʲ"),
    "n": ("ň", "ɲ"),
    "l": ("ľ", "ʎ"),
}

#: the vowels that trigger softening
FRONT = "iíeé"

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_lock = threading.Lock()
_backend = None                      # the espeak-ng backend, built once
_backend_failed = False              # asked once, could not have it
_cache: dict[str, str] = {}          # word -> word, softened or not
_CACHE_MAX = 20000

_HARD_WORDS_PATH = Path(__file__).with_name("data") / "sk_hard_words.json"
_hard_loaded = False                 # the exceptions file, read once
_hard_stems: tuple[str, ...] = ()
_hard_suffixes: tuple[str, ...] = ()
_numerals_loaded = False             # the numeral inventory, read once
_numeral_prefixes: tuple[str, ...] = ()
_numeral_words: frozenset[str] = frozenset()
_soft_words: frozenset[str] = frozenset()   # words no rule here may harden
_hard_exact: frozenset[str] = frozenset()   # whole words, never a prefix
_say_as: dict[str, str] = {}                # word -> the spelling to speak

_ADJ_PLURAL_PATH = Path(__file__).with_name("data") / "sk_adj_plural.json"
_adj_loaded = False                  # the adjective plural list, read once
_adj_hard: frozenset[str] = frozenset()
_adj_twins: dict[str, tuple[str, str]] = {}  # word -> (default, other)
_adj_soft: frozenset[str] = frozenset()
_twin_cache: dict[str, tuple[str, str]] = {}  # twin -> (as other, as adj)


# --------------------------------------------------------------------------
# espeak-ng
# --------------------------------------------------------------------------

def _get_backend():
    """The Slovak espeak-ng backend, or None when it is not installed.

    Built on first use and never rebuilt. A missing espeak-ng is not an error:
    the caller simply gets the text back unchanged, which is what the app did
    before this module existed.
    """
    global _backend, _backend_failed
    if _backend is not None or _backend_failed:
        return _backend
    try:
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        _backend = EspeakBackend(LANG)
    except Exception:                # pragma: no cover - install skew
        _backend_failed = True
        _backend = None
    return _backend


def _phonemize(words: list[str]) -> list[str] | None:
    """IPA for each word, in one espeak call. None when espeak is unavailable."""
    backend = _get_backend()
    if backend is None:
        return None
    try:
        return backend.phonemize(words)
    except Exception:                # pragma: no cover - espeak hiccup
        return None


# --------------------------------------------------------------------------
# the built-in "keep this hard" list
# --------------------------------------------------------------------------

def _load_hard_words() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The seed exceptions: (stems, suffixes), lowercased and diacritic-free.

    Read once and cached for the process. This file is a seed, not user
    state, so anything wrong with it — missing, unreadable, bad JSON, the
    wrong shape — degrades to "no exceptions" and never raises. espeak-ng's
    Slovak lexicon carries the common loan words but not the rarer ones, and
    it does not model the adjective and pronoun endings that are always
    hard, so this list is the third source of truth after espeak-ng and the
    Dictionary (see the module docstring for the precedence).
    """
    global _hard_loaded, _hard_stems, _hard_suffixes, _soft_words
    global _hard_exact, _say_as
    with _lock:
        if _hard_loaded:
            return _hard_stems, _hard_suffixes
        stems: tuple[str, ...] = ()
        suffixes: tuple[str, ...] = ()
        try:
            data = json.loads(_HARD_WORDS_PATH.read_text(encoding="utf-8"))
            stems = tuple(_strip_diacritics(s.lower())
                          for s in data.get("hard_stems", []))
            suffixes = tuple(_strip_diacritics(s.lower())
                             for s in data.get("hard_suffixes", []))
        except Exception:             # pragma: no cover - missing/bad seed
            stems, suffixes = (), ()
        else:
            # A malformed soft_words entry must cost only soft_words - stems
            # and suffixes above already parsed fine and must not be blanked
            # along with it.
            try:
                _soft_words = frozenset(_strip_diacritics(w.lower())
                                        for w in data.get("soft_words", []))
            except Exception:         # pragma: no cover - bad seed entry
                pass
            # Same stance for `hard_words`: its own try, so a bad entry
            # costs only the exact list. A v2 file has no such key and
            # simply gets an empty one, which changes nothing.
            try:
                _hard_exact = frozenset(_strip_diacritics(w.lower())
                                        for w in data.get("hard_words", []))
            except Exception:         # pragma: no cover - bad seed entry
                pass
            try:
                _say_as = {_strip_diacritics(k.lower()): v
                           for k, v in (data.get("say_as") or {}).items()}
            except Exception:         # pragma: no cover - bad seed entry
                pass
        _hard_stems, _hard_suffixes = stems, suffixes
        _hard_loaded = True
        return _hard_stems, _hard_suffixes


def _load_numerals() -> tuple[tuple[str, ...], frozenset[str]]:
    """The numeral inventory: (strippable prefixes, hard numeral words).

    Read from the same seed file, cached the same way, and degrading to
    nothing the same way - a v1 file has no `numeral_blocks` and simply gets
    no compound handling. Prefixes come back longest first so `dvesto` is
    tried before `sto`.
    """
    global _numerals_loaded, _numeral_prefixes, _numeral_words
    with _lock:
        if _numerals_loaded:
            return _numeral_prefixes, _numeral_words
        prefixes: tuple[str, ...] = ()
        words: frozenset[str] = frozenset()
        try:
            data = json.loads(_HARD_WORDS_PATH.read_text(encoding="utf-8"))
            block = data.get("numeral_blocks") or {}
            prefixes = tuple(sorted(
                (_strip_diacritics(p.lower()) for p in block.get("prefixes", [])),
                key=len, reverse=True))
            words = frozenset(_strip_diacritics(w.lower())
                              for w in block.get("hard_words", []))
        except Exception:             # pragma: no cover - missing/bad seed
            prefixes, words = (), frozenset()
        _numeral_prefixes, _numeral_words = prefixes, words
        _numerals_loaded = True
        return _numeral_prefixes, _numeral_words


def _said_as(word: str) -> str | None:
    """The spelling this word is to be spoken as, or None.

    The last resort, for the words no rule can reach. `hard_stems`,
    `hard_words` and `hard_suffixes` can only ever swap an `i` for a `y`,
    and some words are not wrong in a way that swap can fix: `lítium` is
    soft on a `t` that `_harden_word` refuses to touch, because the `i`
    before `um` looks like the start of a diphthong. A sitting heard the
    word wrong in every spelling the rules can produce, and there was
    nowhere to put the answer.

    So this is a built-in Dictionary, for words where a listener has said
    what the right spelling is. It is deliberately NOT the user's
    `pronunciation.json`: this is the app's own list of words it knows it
    gets wrong, and a reader should not have to keep those rows themselves
    or find them scrolling past their own.

    **The user's Dictionary still wins**, and by construction rather than
    by a check: respelling runs in `app.synthesize()` BEFORE `soften()`, so
    a word a reader has a row for has already been rewritten and no longer
    matches the key here.

    Case is kept the way `_harden_word` keeps it: a replacement is written
    lower case and takes the shape of the word it replaces.
    """
    if not _say_as:
        return None
    said = _say_as.get(_strip_diacritics(word.lower()))
    if said is None:
        return None
    if word.isupper():
        return said.upper()
    if word[:1].isupper():
        return said[:1].upper() + said[1:]
    return said


def _hard_match(word: str) -> tuple[bool, int | None]:
    """Whether the seed list marks `word` hard, and from where.

    A `hard_stems` hit returns `(True, None)`: a loan word's borrowed
    consonant is hard for the *whole* word, not just one ending, so there is
    nothing positional to compute and `soften` never even calls espeak-ng
    for it - matching is on the word with diacritics stripped and
    lowercased, so one stem covers every inflected form.

    A `hard_words` hit returns the same `(True, None)` and means the same
    thing; it is reached by an exact match rather than a prefix. See the
    comment in the body for the two jobs a prefix cannot do.

    A `hard_suffixes` hit returns `(True, protect_from)`, the index into
    `word` where the matched suffix begins (`len(word) - len(suffix)`).
    Only the suffix's own letters are known to be hard - espeak-ng's verdict
    still decides everything before that index, in `_soften_word`. That
    index is safe to use on the original, accented `word` even though the
    match itself runs on `norm` (stripped and lowercased): `_strip_diacritics`
    NFD-decomposes and drops only the combining marks, so `á`->`a`, `ľ`->`l`
    and friends each stay one character - `norm` and `word` are always the
    same length, position for position. Do not "optimise" that away.

    When a word matches both, the stem wins - `(True, None)` - a loan word
    is read hard end to end regardless of what a suffix rule would say
    about its tail.

    Returns `(False, None)` when nothing matches.
    """
    stems, suffixes = _load_hard_words()
    # `_load_hard_words` fills `_hard_exact` as a side effect, so it has to
    # run before this bail - and the bail has to count it, or a file that
    # shipped only exact words would be read as no file at all.
    if not stems and not suffixes and not _hard_exact:
        return False, None
    norm = _strip_diacritics(word.lower())
    # A word on the soft list is never hardened by anything here, whatever a
    # stem or an ending would otherwise say. It is how a root that merely ends
    # like a grammatical ending survives the ending rule: `menej` and `panej`
    # end in `-nej` and are not adjective forms, and the ear said so twice.
    if norm in _soft_words:
        return False, None
    # `hard_words` is the same verdict as a stem - the whole word is read
    # hard - reached by an exact match instead of a prefix. It exists for
    # the two things a prefix cannot do.
    #
    # A prefix is a guess about morphology, and it guesses wrong: `neuro`,
    # built for `neuróza`, also fires on `neurobil` (`ne` + `urobil`, "did
    # not do"), which is native and properly soft. An exact form cannot
    # collide with anything, so where a dictionary lists a word's real
    # inflected forms they are shipped instead of a prefix guess.
    #
    # And a short word has no safe prefix at all. `tím` cuts back to `tim`,
    # under `MIN_STEM`, so it could never ship - `yeti`, `nika` and `diva`
    # were refused for the same reason. Matched whole they are safe:
    # `tím` here cannot reach `Timotej`.
    if norm in _hard_exact:
        return True, None
    if any(norm.startswith(s) for s in stems):
        return True, None
    hits = [s for s in suffixes if norm.endswith(s)]
    if hits:
        return True, len(word) - len(max(hits, key=len))
    at = _numeral_match(norm)
    if at is not None:
        return True, at
    return False, None


def _numeral_match(norm: str) -> int | None:
    """Where a compound numeral's hard block starts, or None.

    Slovak writes a compound numeral solid, so the part a stem would have
    caught at the front of a word ends up buried in the middle:
    `stojedenásty`, `dvestojedenásty`, `tisícjeden`. A stem is a prefix
    match, so none of them was reached.

    The answer is not a substring search. Only a prefix from the closed
    numeral inventory may be taken off, and it is taken off at its own
    boundary; what is left has to match a stem or be a listed hard numeral in
    its own right. `jedenie` therefore never gets asked - it starts with the
    numeral `jeden` but with no numeral *prefix*, so there is nothing to
    strip and it stays soft, which is correct.

    Prefixes may be stripped more than once, because Slovak stacks them:
    `stodvadsaťjeden` needs both `sto` and `dvadsat` gone before `jeden` is
    visible. Each step still has to land on a listed boundary, so this is no
    looser than one step - only longer.

    The answer is an index, not a yes: the blocks in front of the hard one are
    not necessarily hard themselves. `tisícjeden` is the proof - `tisíc` is
    genuinely soft, `ťisíc`, and only `jeden` is hard. So the index goes back
    as `protect_from` and espeak-ng keeps deciding everything before it,
    exactly as it does for a suffix match.
    """
    prefixes, hard_words = _load_numerals()
    if not prefixes:
        return None
    stems, _suffixes = _load_hard_words()
    rest = norm
    for _ in range(4):               # four blocks is longer than any numeral
        cut = next((p for p in prefixes if rest.startswith(p)
                    and len(rest) > len(p)), None)
        if cut is None:
            return None
        rest = rest[len(cut):]
        if rest in hard_words or any(rest.startswith(s) for s in stems):
            return len(norm) - len(rest)
    return None


#: vowels that make a following `i`/`í` part of a diphthong (`ie ia iu`)
#: rather than a softening marker - swapping there would destroy the word.
_VOWELS_AFTER_I = "aeiouyáéíóúýôäAEIOUYÁÉÍÓÚÝÔÄ"

#: `ni ti di li` / `ní tí dí lí` -> `ny ty dy ly` / `ný tý dý lý`. Only the
#: vowel letter changes; the consonant is left exactly as written.
_HARD_SWAP_RE = re.compile(
    r"([tdnlTDNL])([iíIÍ])(?![" + _VOWELS_AFTER_I + "])")

#: The one place an `i` before a vowel is NOT a diphthong: a word ending in
#: the Latin `-ium` or `-ius`. There the `i` is its own syllable - `lí-ti-um`
#: - and the consonant in front of it is a softening target like any other.
#:
#: The guard was blind to this and the ear found it. `lítium` came back wrong
#: in every spelling the rules could produce, because espeak reads it
#: `liːtʲium` - soft on a `t` that `_harden_word` refused to touch - and
#: `lýtium` only hardened the `l`, which was already hard. `lítyum` and
#: `nyhónyum` were both heard correct on 2026-09-19, and that is this rule.
#:
#: Scoped to `-ium`/`-ius` at the END of a word and nothing else, because
#: `-iu` on its own is the accusative of every `-ia` noun in the language -
#: `amnestiu`, `bibliu`, `agóniu`, 518 of them in the commonest 200 000 - and
#: not one of those was in the sitting. 75 words are covered; widening it
#: past what was heard would be guessing on a scale the ear never sanctioned.
_LATIN_IUM_RE = re.compile(
    r"([tdnlTDNL])([iíIÍ])(?=(?:um|US|Um|uS|us)\b)", re.IGNORECASE)


def _swap_soft_i(m: "re.Match[str]") -> str:
    cons, vow = m.group(1), m.group(2)
    hard = "ý" if vow in ("í", "Í") else "y"
    return cons + (hard.upper() if vow.isupper() else hard)


def _harden_word(word: str) -> str:
    """A `hard_stems` word with its soft-looking `i` pairs written `y`.

    Fixes the fault a `hard_stems` match alone cannot: even the plain,
    correct spelling of a loan word is still read soft, because Supertonic
    softens `ti ni di li` on its own - that is the Slovak default, and it
    has no way to know this particular word is borrowed. `y` sounds
    identical to `i`, but Slovak reads `ty ny dy ly` hard, so rewriting the
    vowel letter (never the consonant) fixes it without an IPA in sight.

    Skipped when the `i`/`í` is followed by another vowel: `ie ia iu` are
    Slovak diphthongs, where the `i` is part of the vowel rather than a
    softening marker (`inžinier` must come back unchanged).

    Only called from `soften`'s `hard_stems` branch - a stem match means
    the whole word is hard, so its whole spelling is fair game. The audio
    cache key is computed after `soften()` runs (`app.synthesize()`), so a
    changed spelling here gets a fresh clip automatically; nothing else
    needs to know about it.
    """
    # The Latin ending goes first: `_HARD_SWAP_RE` would refuse its `i`
    # for looking like a diphthong, and after this pass there is no `i`
    # there for it to refuse. See `_LATIN_IUM_RE`.
    return _HARD_SWAP_RE.sub(_swap_soft_i,
                             _LATIN_IUM_RE.sub(_swap_soft_i, word))


def _is_hard_exception(word: str) -> bool:
    """True when the seed list matches `word` at all (stem, word or suffix).

    A thin yes/no over `_hard_match`, for callers - and tests - that only
    need to know whether the list applies. `soften` itself needs the fuller
    `_hard_match` result, to know where a suffix match's protection starts.
    """
    return _hard_match(word)[0]


# --------------------------------------------------------------------------
# adjective plurals: arogantní, zlatí, krásni
# --------------------------------------------------------------------------

#: What is left to the rule when the list has never seen a word: a consonant,
#: then `ní` - `nezvičajní`, `tolerantní`. A verb or noun of that shape is in
#: the list's `soft`, and six letters keep `dní` and `sní` out.
_ADJ_FALLBACK = re.compile(r"^.{3,}[^aeiouyáéíóúýôä]ní$")

#: A word in front of a twin that settles it. A genitive plural follows a
#: preposition, a quantity or another genitive plural (`z oddelení`, `veľa
#: riešení`, `rôznych riešení`); an adjective plural follows a plural verb
#: of being (`sú tvrdí`, `boli pripravení`); a verb follows its subject
#: (`on tvrdí`).
_NOUN_CUE = frozenset("""z zo do od odo bez u okolo počas podľa vrátane
    okrem miesto namiesto zoči kvôli pomocou ohľadom veľa viac menej
    mnoho množstvo niekoľko pár zopár počet desiatky stovky tisíce
    dva dve tri štyri päť šesť sedem osem deväť desať tých týchto""".split())
_ADJ_CUE = frozenset("""sú boli sme ste budú budeme budete nie neboli
    nebudú zostali ostali zostávajú stali zdajú všetci""".split())
_VERB_CUE = frozenset("on ona ono to kto čo ktorý ktorá ktoré ten tá".split())
#: Prepositions: a word right after one is never an adjective's nominative
#: plural (user report 2026-11-17: `pri trénovaní` read as `trénovaný`).
_PREP = frozenset("""v vo na o po pri z zo do od odo bez u k ku s so za pred
    pred pod podo nad nado medzi cez pre proti voči okolo počas podľa vrátane
    okrem miesto namiesto kvôli pomocou ohľadom vďaka popri spred spod""".split())
#: last consonant of a twin's noun reading (`-ní`, `-tí`, `-dí`); l is left alone
_NOUN_SOFT = {"n": "ň", "t": "ť", "d": "ď", "N": "Ň", "T": "Ť", "D": "Ď"}
#: the same verbs of being, AFTER the word: `rozhodnutí sme`, `pripravení sú`
_ADJ_NEXT = frozenset("sme ste sú boli budú budeme budete neboli nebudú".split())


def _load_adj_plural() -> None:
    """`data/sk_adj_plural.json`, read once. Missing or bad = no rule."""
    global _adj_loaded, _adj_hard, _adj_twins, _adj_soft
    with _lock:
        if _adj_loaded:
            return
        try:
            data = json.loads(_ADJ_PLURAL_PATH.read_text(encoding="utf-8"))
            _adj_hard = frozenset(data.get("hard", []))
            _adj_twins = {w: (t["default"], t["other"])
                          for w, t in data.get("twins", {}).items()}
            _adj_soft = frozenset(data.get("soft", []))
        except Exception:             # pragma: no cover - missing/bad file
            _adj_hard, _adj_twins, _adj_soft = frozenset(), {}, frozenset()
        _adj_loaded = True


def _adj_plural(word: str, prev: str | None = None,
                nxt: str | None = None) -> bool:
    """True when `word` is a hard adjective's masculine animate plural.

    `arogantní ľudia`, `zlatí`, `krásni`: the ending is an adjective ending,
    like `-nej` in `hard_suffixes`, so its `n t d l` is hard. espeak-ng and
    Supertonic both soften it. Which words qualify is measured, not listed by
    hand - see `tools/build_sk_adj_plural.py`.

    A twin (`tvrdí` claims / hard ones, `vedení` of leadership / led ones)
    takes its likelier reading, and `prev` and `nxt`, the words around it,
    may overrule it. Without them the default stands.
    """
    low = word.lower()
    if len(low) < 4 or low[-2] not in "ntdl" or low[-1] not in "ií":
        return False
    _load_adj_plural()
    # An adjective's masculine animate plural (`-ní`, `-tí`) is a nominative:
    # it never stands right after a preposition. There the same spelling is a
    # verbal noun's locative or genitive (`pri trénovaní`, `o pripravení`,
    # `z oddelení`), whose consonant is soft.
    if (prev or "").lower() in _PREP:
        return False
    if low in _adj_hard:
        return True
    twin = _adj_twins.get(low)
    if twin is not None:
        default, other = twin
        p = (prev or "").lower()
        if p in _ADJ_CUE:
            return True
        if other == "noun" and (p in _NOUN_CUE or p.endswith(("ých", "ych", "ich"))):
            return False
        if other == "verb" and p in _VERB_CUE:
            return False
        if (nxt or "").lower() in _ADJ_NEXT:
            return True
        return default == "adj"
    if low in _adj_soft:
        return False
    return bool(_ADJ_FALLBACK.search(low))


def _hard_tail(word: str, ipa: str) -> str:
    """espeak's answer with the ending's soft mark taken back out.

    The count in `_soften_word` cannot tell which soft mark is whose, so an
    ending espeak softened would be counted against the rest of the word:
    `nervózni` is `nervoːzɲi`, one `ɲ` for one plain `n` in front, and the
    loan word's `ne` came out `ňe`. Writing the ending hard first leaves only
    the marks that belong to the letters in front.
    """
    base = word[-2].lower()
    mark = SOFT[base][1]
    body = ipa.rstrip()
    for vowel in ("iː", "i"):
        if body.endswith(mark + vowel):
            return body[:-len(mark + vowel)] + base + vowel
    return ipa


def _harden_last(word: str) -> str:
    """`arogantní` -> `arogantný`: Supertonic reads `ný` hard, `ní` soft."""
    hard = {"í": "ý", "i": "y", "Í": "Ý", "I": "Y"}[word[-1]]
    return word[:-1] + hard


# --------------------------------------------------------------------------
# one word
# --------------------------------------------------------------------------

def _positions(low: str, letter: str) -> list[int]:
    """Where `letter` sits directly before a front vowel."""
    return [i for i, ch in enumerate(low)
            if ch == letter and i + 1 < len(low) and low[i + 1] in FRONT]


def _soften_word(word: str, ipa: str, protect_from: int | None = None) -> str:
    """Rewrite the letters espeak-ng says are soft. Case is kept.

    `protect_from`, when not None, is the index (into `word`) where a
    `hard_suffixes` match begins (see `_hard_match`). Positions at or past
    it are dropped from a letter's candidate list *before* the plain-vs-ipa
    count check below, not only when writing the result - so the suffix's
    own soft mark (real, or one espeak-ng gets wrong, as in `danej`) never
    corrupts the aggregate count for a genuinely soft occurrence of the same
    letter earlier in the word (as in `nedeľnej`, whose leading `n` must
    still soften even though its trailing, suffix `n` must not). Everything
    before `protect_from` is judged exactly as a stand-alone word would be.
    """
    low = word.lower()
    out = list(word)
    for base, (soft, mark) in SOFT.items():
        plain = _positions(low, base)
        protected = 0
        if protect_from is not None:
            kept = [i for i in plain if i < protect_from]
            protected, plain = len(plain) - len(kept), kept
        if not plain:
            continue                 # nothing here to change
        # Slovak never writes `ťi` or `ďe` itself - softness before a front
        # vowel is implied by the spelling. So one of those can only be a
        # Dictionary entry spelling the word out by hand, and the user's
        # spelling is final: this letter is not ours to touch.
        if _positions(low, soft):
            continue
        # espeak may have softened the protected tail too - `nezvyčajní` is
        # `ɲezvitʃajɲiː` - and then every soft mark is one of ours or one of
        # the tail's. Either way all the kept letters are soft.
        if ipa.count(mark) not in (len(plain), len(plain) + protected):
            continue                 # cannot explain it - leave the word alone
        for i in plain:
            out[i] = soft.upper() if word[i].isupper() else soft
    return "".join(out)


def _candidate(word: str) -> bool:
    """True when the word has at least one letter that could soften."""
    low = word.lower()
    return any(_positions(low, base) for base in SOFT)


# --------------------------------------------------------------------------
# the whole text
# --------------------------------------------------------------------------

def soften(text: str) -> str:
    """Slovak text with `ti` written `ťi` wherever espeak-ng says it is soft.

    Words with nothing to soften never reach espeak. Words seen before come
    from the cache. Punctuation, digits and spacing are untouched.
    """
    if not text:
        return text

    words = _WORD_RE.findall(text)
    with _lock:
        unknown = sorted({w for w in words
                          if w not in _cache and _candidate(w)})

    if unknown:
        # A `hard_stems` match wins outright and never reaches espeak-ng - a
        # loan word is hard the whole way through, and `_harden_word` also
        # rewrites its soft-looking `i` pairs to `y` so Supertonic (which
        # softens plain `ti ni di li` on its own) reads it hard too. A
        # `hard_suffixes` match only knows about the ending, so it still goes
        # to `to_ask`; it just carries the index its protection starts at,
        # for `_soften_word`.
        fresh: dict[str, str] = {}
        protect_from: dict[str, int] = {}
        tails: dict[str, int] = {}   # adjective plurals: where the hard tail starts
        twins: dict[str, tuple[str, str]] = {}
        to_ask: list[str] = []
        for w in unknown:
            # `say_as` is asked first and answers outright: it exists for
            # words every rule below gets wrong, so letting a rule see them
            # again could only undo it.
            said = _said_as(w)
            if said is not None:
                fresh[w] = said
                continue
            is_hard, boundary = _hard_match(w)
            if is_hard and boundary is None:
                fresh[w] = _harden_word(w)
            else:
                if is_hard:
                    protect_from[w] = boundary
                # An adjective plural's last consonant is hard, and so is a
                # twin's when the word in front says so - both spellings are
                # made here and the substitution below picks one.
                if _adj_plural(w) or w.lower() in _adj_twins:
                    tails[w] = len(w) - 2
                to_ask.append(w)
        if to_ask:
            ipas = _phonemize(to_ask)
            if ipas is None:
                if not fresh:
                    return text       # no espeak-ng: change nothing
            else:
                for w, ipa in zip(to_ask, ipas):
                    plain = _soften_word(w, ipa, protect_from.get(w))
                    if w not in tails:
                        fresh[w] = plain
                        continue
                    at = min(tails[w], protect_from.get(w, tails[w]))
                    hard = _harden_last(_soften_word(w, _hard_tail(w, ipa), at))
                    fresh[w] = hard if _adj_plural(w) else plain
                    # every adjective plural keeps both spellings: a
                    # preposition in front makes it a noun (`pri trénovaní`)
                    # the noun reading's last n/t/d is soft even where
                    # espeak-ng read the adjective (`o pripravení`)
                    noun = plain
                    if len(noun) >= 2 and noun[-2] in _NOUN_SOFT:
                        noun = noun[:-2] + _NOUN_SOFT[noun[-2]] + noun[-1]
                    twins[w] = (noun, hard)
        with _lock:
            if len(_cache) > _CACHE_MAX:
                _cache.clear()
                _twin_cache.clear()
            _cache.update(fresh)
            _twin_cache.update(twins)

    with _lock:
        table = {w: _cache.get(w, w) for w in words}
        pairs = {w: _twin_cache[w] for w in words if w in _twin_cache}

    if not pairs:
        return _WORD_RE.sub(lambda m: table.get(m.group(0), m.group(0)), text)

    seen = [m.group(0) for m in _WORD_RE.finditer(text)]
    at = iter(range(len(seen)))

    def pick(m: "re.Match[str]") -> str:
        i = next(at)
        w = m.group(0)
        pair = pairs.get(w)
        if pair is None:
            return table.get(w, w)
        prev = seen[i - 1] if i else None
        nxt = seen[i + 1] if i + 1 < len(seen) else None
        return pair[_adj_plural(w, prev, nxt)]
    return _WORD_RE.sub(pick, text)


# --------------------------------------------------------------------------
# the raw-phoneme lane
# --------------------------------------------------------------------------

#: the soft phone espeak-ng writes -> the hard one we want instead
_HARD_PHONE = {mark: base for base, (_soft, mark) in SOFT.items()}

_ipa_backend = None                  # a second backend, punctuation and all
_ipa_failed = False


def _get_ipa_backend():
    """The espeak-ng backend for the phoneme lane, or None.

    A second backend rather than a flag on the first, because the two want
    opposite things. `soften()` reads espeak's answer to decide a letter and
    would only have to strip punctuation and stress again. This lane hands the
    answer to another engine to say out loud, so it needs the commas - they are
    where Piper breathes - and the stress marks, which a raw block does not
    get for free.
    """
    global _ipa_backend, _ipa_failed
    if _ipa_backend is not None or _ipa_failed:
        return _ipa_backend
    if _get_backend() is None:       # sets the library paths, or fails
        _ipa_failed = True
        return None
    try:
        from phonemizer.backend import EspeakBackend
        _ipa_backend = EspeakBackend(LANG, preserve_punctuation=True,
                                     with_stress=True)
    except Exception:                # pragma: no cover - install skew
        _ipa_failed = True
        _ipa_backend = None
    return _ipa_backend


def _harden_phones(word: str, group: str, protect_from: int | None) -> str:
    """Write the hard phone where the seed list says the word is hard.

    Counting decides, exactly as in `_soften_word`: the soft phones espeak
    wrote have to number the same as the letters that could have softened,
    or nothing about this letter can be located and it is left alone. The
    hard ones are then the last few, because letters and phones run in the
    same order and `protect_from` marks a word's tail.
    """
    low = word.lower()
    for base, (_soft, mark) in SOFT.items():
        plain = _positions(low, base)
        if not plain:
            continue
        hits = []
        at = group.find(mark)
        while at != -1:
            hits.append(at)
            at = group.find(mark, at + len(mark))
        if len(hits) != len(plain):
            continue                 # cannot line them up - leave it
        n = len([i for i in plain
                 if protect_from is None or i >= protect_from])
        for at in reversed(hits[len(hits) - n:]):
            group = group[:at] + base + group[at + len(mark):]
    return group


def to_ipa(text: str) -> str | None:
    """The text as one `[[ ... ]]` phoneme block, or None to keep the letters.

    For engines that read phonemes. It is the same knowledge `soften()` uses,
    said in the one notation that can express a hard consonant before `e` -
    which is why `danej` is fixable here and nowhere else.

    None means "nothing to do": no word needed correcting, espeak-ng is
    missing, or its answer could not be lined up with the words. A block
    costs the sentence the punctuation Piper breathes at, so it is only worth
    writing when something in it was actually wrong.

    The whole text goes to espeak in one call, never word by word. Phonemising
    a fragment changes the answer - a lone `v` comes back as the letter's name,
    "vé" - so the sentence has to stay whole and the words are matched to
    espeak's groups afterwards, one for one.
    """
    if not text or not text.strip():
        return None
    backend = _get_ipa_backend()
    if backend is None:
        return None
    try:
        spoken = backend.phonemize([text])[0]
    except Exception:                # pragma: no cover - espeak hiccup
        return None

    words = _WORD_RE.findall(text)
    groups = spoken.split()
    if not groups or len(groups) != len(words):
        return None

    changed = False
    out = []
    for i, (word, group) in enumerate(zip(words, groups)):
        is_hard, boundary = _hard_match(word)
        prev = words[i - 1] if i else None
        nxt = words[i + 1] if i + 1 < len(words) else None
        if _adj_plural(word, prev, nxt) and not (is_hard and boundary is None):
            tail = len(word) - 2
            is_hard, boundary = True, tail if boundary is None else min(boundary, tail)
        if is_hard and _candidate(word):
            fixed = _harden_phones(word, group, boundary)
            changed = changed or fixed != group
            group = fixed
        out.append(group)
    if not changed:
        return None
    return "[[ " + " ".join(out) + " ]]"


# -- per-engine fixes the listening loop measured ---------------------------

_FIXES_DIR = Path(__file__).with_name("data")
_fixes: dict[str, tuple[dict[str, str], "re.Pattern[str] | None", tuple]] = {}


def _read_rows(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")).get("words", {})


def _mtime(path: Path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _merge_diff(main: dict, diff: dict) -> dict:
    """Add the sk_diff rows to the main rows.

    A diff row that meets a main row with the same key or the same `from` loses
    to it when the main row's source says "ear" (a human listened), unless the
    diff row carries "overrides_ear"; against any other main row the diff wins.
    """
    merged = dict(main)
    for key, row in diff.items():
        frm = row["from"].lower()
        row["say"]  # a row without `say` makes the whole diff file malformed
        hits = [k for k, r in merged.items()
                if k in main and (k == key or r["from"].lower() == frm)]
        if not row.get("overrides_ear") and any(
                "ear" in str(merged[k].get("source", "")) for k in hits):
            continue
        for k in hits:
            del merged[k]
        merged[key] = row
    return merged


def fix_paths(engine: str) -> tuple[Path, Path]:
    """The two files `_load_fixes` opens for an engine: (main, diff)."""
    return (_FIXES_DIR / f"sk_fixes.{engine}.json",
            _FIXES_DIR / f"sk_fixes.{engine}.diff.json")


def _load_fixes(engine: str) -> tuple[dict[str, str], "re.Pattern[str] | None"]:
    """`data/sk_fixes.<engine>.json` plus `sk_fixes.<engine>.diff.json`, re-read
    when either file changes. A missing or broken diff file adds nothing."""
    path, dpath = fix_paths(engine)
    stamp = (_mtime(path), _mtime(dpath))
    if stamp == (None, None):
        return {}, None
    cached = _fixes.get(engine)
    if cached and cached[2] == stamp:
        return cached[0], cached[1]
    try:
        rows = _read_rows(path) if stamp[0] is not None else {}
        table = {r["from"].lower(): r["say"] for r in rows.values()}
    except (OSError, ValueError, KeyError, AttributeError):
        rows, table = {}, {}
    if stamp[1] is not None:
        try:
            diff = _read_rows(dpath)
            rows = _merge_diff(rows, diff)
            table = {r["from"].lower(): r["say"] for r in rows.values()}
        except (OSError, ValueError, KeyError, AttributeError, TypeError) as e:
            logging.getLogger(__name__).warning(
                "sk_diff fix file %s ignored: %s: %s", dpath.name, type(e).__name__, e)
    pattern = (re.compile(r"(?<!\w)(" + "|".join(
        re.escape(k) for k in sorted(table, key=len, reverse=True)) + r")(?!\w)",
        re.IGNORECASE) if table else None)
    _fixes[engine] = (table, pattern, stamp)
    return table, pattern


def engine_fixes(text: str, engine: str) -> str:
    """Swap in the spellings `tools/sk_loop/loop.py` proved this engine says right.

    Runs after `soften()`, on its output: the loop measured what the engine
    does with the softened letters, and each row says which softened form to
    replace. A word's capital first letter is kept.
    """
    if not text:
        return text
    table, pattern = _load_fixes(engine)

    def swap(m: "re.Match[str]") -> str:
        said = table[m.group(0).lower()]
        return said[:1].upper() + said[1:] if m.group(0)[:1].isupper() else said
    if pattern is not None:
        text = pattern.sub(swap, text)
    if engine == "supertonic":
        # D16 rules run after the fix rows, so rows still match their words.
        if SUPERTONIC_PREFIX_D:
            text = _supertonic_prefix_d(text)
        if SUPERTONIC_ADJ_HARD_E:
            text = _supertonic_adj_hard_e(text)
        if SUPERTONIC_LENGTHEN:
            text = _supertonic_lengthen(text)
        text = text.replace("ÿ", "ý").replace("Ÿ", "Ý")
    return text


#: D16 (.kilo/plans/sk-phoneme-diff-loop.review-ledger.md), ear-confirmed by a
#: blind A/B (docs/evidence/sk-diff-ear2-verdicts.json). Display text is never
#: changed: these only rewrite what the Supertonic engine is fed.
SUPERTONIC_LENGTHEN = True
SUPERTONIC_PREFIX_D = True
#: D17: the engine reads a hard t/d/n before the short e of an adjective ending
#: as soft (`šestnásteho` heard -ťeho, user report 2026-11-17). Grave è keeps it
#: hard (ear page 3, docs/evidence/sk-diff-ear3-verdicts.json: šestnásteho and
#: piateho fixed, krásneho unharmed). UD treebank: 539 of 573 words of this
#: shape are ADJ/NUM/DET; the nouns among the rest decline as adjectives
#: (princeznej) except the soft ones listed in `_ADJ_HARD_E_SKIP`.
SUPERTONIC_ADJ_HARD_E = True
_ADJ_HARD_E_RE = re.compile(r"\b(\w{2,}[dtnDTN])([eE])(ho|mu|j|HO|MU|J)\b")
_ADJ_HARD_E_SKIP = ("nádej", "zlodej", "dobrodej", "menej", "matej")

#: Per-vowel long-vowel lever, hard-coded from out/sk-diff/lengthen/best.json
#: (evidence: docs/evidence/sk-diff-lengthen.json, D16): the engine renders a
#: long vowel barely longer than a short one; writing it doubled sounds right.
#: o and the rest (ô, ä, ia/ie/iu) are left alone.
_LENGTHEN = {"á": "á", "é": "éé", "í": "ií", "ý": "yý", "ú": "uú", "ó": "óó"}
_LENGTHEN_RE = re.compile("[áéíýúóÁÉÍÝÚÓ]")


def _supertonic_adj_hard_e(text: str) -> str:
    """`šestnásteho` -> `šestnástèho`: hard t/d/n + e + ho/mu/j at a word's end."""
    def grave(m: "re.Match[str]") -> str:
        word = m.group(0)
        if len(word) < 5 or word.lower().endswith(_ADJ_HARD_E_SKIP):
            return word
        return m.group(1) + ("È" if m.group(2) == "E" else "è") + m.group(3)
    return _ADJ_HARD_E_RE.sub(grave, text)


def _supertonic_lengthen(text: str) -> str:
    def dbl(m: "re.Match[str]") -> str:
        ch = m.group(0)
        out = _LENGTHEN[ch.lower()]
        return out[:1].upper() + out[1:] if ch.isupper() else out
    return _LENGTHEN_RE.sub(dbl, text)


#: Prefix d before a form of ísť stays HARD (the engine softens it). soften()
#: is lexicon-driven and may already have written ď / ňe, so those are matched
#: and the prefix ď is restored to d. The rewritten í/i becomes the placeholder
#: ÿ (not ý) so the lengthen rule cannot re-double it: podýde, not podýýde.
#: Already-hard spellings (ý/y, e.g. from a fix row) are protected the same way.
_PREFIX_D_FULL = re.compile(
    r"(?<!\w)(?:(?:n|ň)e)?(?:o|po|na|pre)[dď]"
    r"(?:[íý](?:sť|[dď](?:em|eš|e|eme|ete|u|úc)|ď(?:me|te)?)|[iy](?:šiel|šla|šlo|šli))(?!\w)",
    re.IGNORECASE)
_PREFIX_D_SPLIT = re.compile(r"^((?:[nň]e)?(?:o|po|na|pre))[dď]([iíyý])", re.IGNORECASE)


def _supertonic_prefix_d(text: str) -> str:
    def fix(m: "re.Match[str]") -> str:
        w = m.group(0)
        pre = _PREFIX_D_SPLIT.match(w)
        head, v = pre.group(1), pre.group(2)
        dd = w[len(head)]
        d = "D" if dd in "DĎ" else "d"
        y = {"í": "ÿ", "Í": "Ÿ", "i": "y", "I": "Y",
             "ý": "ÿ", "Ý": "Ÿ", "y": "y", "Y": "Y"}[v]
        return head + d + y + w[len(head) + 2:]
    return _PREFIX_D_FULL.sub(fix, text)
