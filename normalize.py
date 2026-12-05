"""Number/date/currency/abbreviation normaliser — pure module, TTS pre-cleanup.

Public API:
    normalize_text(text: str, lang: str, enabled: bool = True) -> str
    split_sentences(...)  -- lives in jobs.py, but its abbreviation facts
                             live here: ``NON_TERMINAL_ABBREV`` and
                             ``ends_sentence``.

Pure module: no side effects on import, no app-state imports, stdlib ``re``,
``json`` and ``pathlib`` only (the last two for a lazy, once-only read of
``data/sk_nouns_a.json`` — see ``_load_nouns_a``). Runs AFTER
``preprocess_text`` (so it sees clean prose with markdown and
URLs already gone) and BEFORE caps/clean/respell — before caps so an expanded
word is never mistaken for shouting, before respell so a user dictionary entry
can still override anything produced here.

Guiding rule, chosen deliberately: **digits stay digits unless the spoken form
is decidable from the digits alone.** Slovak nouns agree with their numeral
(1 euro / 2 eurá / 5 eur), and that agreement depends only on the numeral, not
on the sentence — so a fixed unit noun (euro, percento, milión) can be given
its correct form. A bare number's own ending cannot be decided that way, so
bare numbers are left as digits. A digit read as a digit is understandable; a
wrong ending sounds broken.

Rules, in order (do not merge or reorder):
    a. ISO dates ``2026-09-04`` and the dotted year-first form
       ``2026.09.04`` -> short spoken form. Slovak ``4. 9. 2026``;
       English ``September 4, 2026`` (English month names carry no ending
       risk, and ``4 9 2026`` would be read as three separate numbers).
    b. Compact numeric dates ``4.9.2026`` -> ``4. 9. 2026``, so the dots are
       not taken for decimal points.
    b2. Slovak ordinals, but only the two shapes whose ending is certain:
       a month name after the number (``3. januára`` -> "tretieho januára",
       always the genitive) and a nominative noun with no preposition before
       the number (``3. osoba`` -> "tretia osoba", gender off the noun's own
       ending). Everything else keeps its digits — see LIMITS.
    c. Times ``14:30`` -> ``14 30``. Two plain numbers are exactly the spoken
       form in both languages ("štrnásť tridsať", "fourteen thirty") and need
       no case ending.
    d. Thousands separators removed: space/no-break-space groups in both
       languages, ``1,234,567`` in English, ``1.234.567`` in Slovak. Only
       groups of exactly three digits count.
    e. Currency: ``€``/``$``/``£``/``Kč`` and the codes EUR/USD/GBP/CZK, on
       either side of the amount, become ``<amount> <unit word>`` in the
       numeral-correct form. Exactly two decimal places are cents and are
       said after the unit, the way both languages actually say a price:
       ``12,50 €`` -> ``12 eur 50``, ``$12.50`` -> ``12 dollars 50``.
    f. Percent: ``50 %`` / ``50%`` -> ``50 percent`` (Slovak picks
       percento/percentá/percent/percenta from the numeral).
    g. Magnitude words after a number: ``5 mil.`` -> ``5 miliónov``,
       ``2 mld.`` -> ``2 miliardy``. Same numeral-driven agreement.
    h. Decimal separator becomes a word: Slovak ``12,5`` -> ``12 celá 5``,
       English ``12.5`` -> ``12 point 5``. The digits are kept.
    i. Abbreviations expanded, but only the invariable ones that the seeded
       pronunciation dictionary does not already own — Slovak ``atď.`` ->
       ``a tak ďalej``, English ``e.g.`` -> ``for example``.
    j. Every plain number left over is spelled out in words, via
       ``num2words``: ``1234`` -> ``tisícdvestotridsaťštyri`` /
       ``one thousand, two hundred and thirty-four``.
    k. Space runs collapsed (substitutions above can leave doubles). Line
       breaks are preserved.

LIMITS, stated on purpose:
    - An ordinal is only said out loud when its ending is not a guess. The
      ending changes with gender and case — ``3. osoba`` is "tretia" but
      ``v 3. rade`` is "treťom" and ``od 3. miesta`` is "tretieho" — and this
      module cannot read a case off the sentence. So a preposition before the
      number, or a noun ending that is not a nominative one (``3. osobu``),
      leaves the digits alone for the Dictionary tab to map by hand.
      Dates are never in doubt: a date is genitive whatever surrounds it. The
      words are hand-written tables below rule (a), because `num2words` raises
      NotImplementedError for Slovak ordinals.
    - Only the numeral is spelled out. The noun after it is left alone unless
      it is one of the fixed unit words in the tables below, whose gender and
      agreement are therefore known.
    - Digit runs longer than nine are left alone: an account or phone number
      read as one word helps nobody.
    - `num2words` is a soft dependency. Without it every number simply stays
      as digits and nothing else changes.
    - Slovak decimals are only recognised on a comma. ``3.14`` in Slovak text
      is left alone, because a dot between digits is far more often a version
      number or a list marker than a decimal.
    - In Slovak, ``1,2`` inside a list of numbers is read as a decimal. A
      comma between digits with no spaces is overwhelmingly a decimal in
      Slovak prose, so this is accepted.
    - Space-grouped thousands can misfire on two adjacent numbers that happen
      to look like a group ("kapitola 2 100 rokov" -> "2100"). Rare enough to
      accept.
    - Only ``sk`` gets Slovak rules. Every other language code, including
      ``auto`` and ``na``, gets the English rule set.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

try:                                          # optional; see _spell_int
    from num2words import num2words as _n2w
except ImportError:                           # pragma: no cover - install skew
    _n2w = None

# --------------------------------------------------------------------------
# numeral-driven agreement
# --------------------------------------------------------------------------
# Slovak unit nouns take four forms, and which one is correct depends only on
# the numeral in front of them:
#   1        -> nominative singular   (1 euro)
#   2, 3, 4  -> nominative plural     (2 eurá)
#   0, 5+    -> genitive plural       (5 eur)
#   decimal  -> genitive singular     (12,5 eura)
# That is a pure function of the digits, so it is safe to apply. English needs
# only singular/plural, so it uses the same table with the last two ignored.

_SK_ONE, _SK_FEW, _SK_MANY, _SK_DEC = 0, 1, 2, 3


def _sk_form(amount: str, forms: tuple[str, str, str, str]) -> str:
    """Pick the Slovak form of a unit noun for the numeral `amount`."""
    if "," in amount or "." in amount:
        return forms[_SK_DEC]
    try:
        n = int(amount)
    except ValueError:
        return forms[_SK_MANY]
    if n == 1:
        return forms[_SK_ONE]
    if 2 <= n <= 4:
        return forms[_SK_FEW]
    return forms[_SK_MANY]


def _en_form(amount: str, forms: tuple[str, str]) -> str:
    """Pick the English singular/plural of a unit noun for `amount`."""
    if "," in amount or "." in amount:
        return forms[1]
    return forms[0] if amount.strip() == "1" else forms[1]


# Slovak `jeden` and `dva` agree with the gender of the noun they count, and
# nothing else in a numeral does. Every unit word here is fixed, so its gender
# is known and the right form can always be picked. `m` masculine inanimate,
# `f` feminine, `n` neuter.
_SK_GENDERED = {
    "m": ("jeden", "dva"),
    "f": ("jedna", "dve"),
    "n": ("jedno", "dve"),
}

# Past this many digits a run is an id, a phone number or an account, not a
# quantity. Reading those out as one giant word helps nobody.
_MAX_SPELLED_DIGITS = 9


def _spell_int(digits: str, slovak: bool, gender: str = "m") -> str:
    """Digit run -> words. Falls back to the digits when it cannot be done.

    `num2words` is a soft dependency: if it is missing the app still runs and
    numbers simply stay as digits, which is what happened before this rule.
    """
    if _n2w is None or not digits.isdigit() or len(digits) > _MAX_SPELLED_DIGITS:
        return digits
    if len(digits) > 1 and digits[0] == "0":
        # a leading zero is read out digit by digit ("05" -> "nula päť")
        return " ".join(_spell_int(d, slovak, gender) for d in digits)
    value = int(digits)
    if slovak and value in (1, 2):
        return _SK_GENDERED[gender][value - 1]
    try:
        return _n2w(value, lang="sk" if slovak else "en")
    except Exception:                         # pragma: no cover - lang gap
        return digits


def _spell_amount(amount: str, slovak: bool, gender: str) -> str:
    """Spell `amount` unless it is a decimal — those wait for rule h."""
    if "," in amount or "." in amount:
        return amount
    return _spell_int(amount, slovak, gender)


def _spell_fraction(digits: str, slovak: bool) -> str:
    """The part after a decimal separator.

    One or two digits are read as a number ("12,5" -> "päť"); more are read
    one by one, the way a person reads out 3,14159.
    """
    if len(digits) <= 2:
        return _spell_int(digits, slovak, "f")
    return " ".join(_spell_int(d, slovak, "f") for d in digits)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

_SK_CURRENCY = {
    "EUR": ("euro", "eurá", "eur", "eura"),
    "USD": ("dolár", "doláre", "dolárov", "dolára"),
    "GBP": ("libra", "libry", "libier", "libry"),
    "CZK": ("koruna", "koruny", "korún", "koruny"),
}

_EN_CURRENCY = {
    "EUR": ("euro", "euros"),
    "USD": ("dollar", "dollars"),
    "GBP": ("pound", "pounds"),
    "CZK": ("koruna", "korunas"),
}

_SYMBOL_TO_CODE = {"€": "EUR", "$": "USD", "£": "GBP", "Kč": "CZK"}

_SK_GENDER = {"EUR": "n", "USD": "m", "GBP": "f", "CZK": "f",
              "percento": "n", "mil": "m", "mld": "f"}

_SK_PERCENT = ("percento", "percentá", "percent", "percenta")
_EN_PERCENT = ("percent", "percent")

_SK_MAGNITUDE = {
    "mil": ("milión", "milióny", "miliónov", "milióna"),
    "mld": ("miliarda", "miliardy", "miliárd", "miliardy"),
}
_EN_MAGNITUDE = {
    "mil": ("million", "million"),
    "mld": ("billion", "billion"),
}

_EN_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

# Expanded only where the expansion has one invariable form. `tzv.`, `str.`
# and `č.` are deliberately absent: they decline with a noun a regex cannot
# see. They still appear in NON_TERMINAL_ABBREV so they do not break a split.
#
# So are `napr.`, `atd.`, `tj.` and `tzn.`: pronunciation.default.json already
# ships them, and the Dictionary tab is where a user edits or deletes them.
# Expanding them here would silently win over that choice, because respelling
# runs later and can no longer see the abbreviation it was meant to replace.
_SK_ABBREV = {
    "atď.": "a tak ďalej",
    "apod.": "a podobne",
    "resp.": "respektíve",
    "t.j.": "to jest",
}

_EN_ABBREV = {
    "e.g.": "for example",
    "i.e.": "that is",
    "etc.": "et cetera",
    "vs.": "versus",
    "approx.": "approximately",
}

# Tokens that end in a dot but do not end a sentence. One combined set for
# both languages on purpose: `split_sentences` has no language argument, and
# a missed split is far less damaging than a split in the wrong place.
NON_TERMINAL_ABBREV = frozenset({
    # Slovak
    "napr.", "atď.", "atd.", "apod.", "tzn.", "tzv.", "resp.", "t.j.", "tj.",
    "str.", "č.", "mil.", "mld.", "tis.", "hod.", "min.", "sek.", "cca.",
    "roč.", "obr.", "tab.", "odst.", "písm.", "zb.", "s.r.o.", "a.s.",
    "prof.", "doc.", "ing.", "mgr.", "bc.", "phdr.", "mudr.", "judr.", "rndr.",
    # English
    "e.g.", "i.e.", "etc.", "vs.", "approx.", "cf.", "al.", "fig.", "no.",
    "inc.", "ltd.", "co.", "corp.", "dept.", "est.", "dr.", "mr.", "mrs.",
    "ms.", "st.", "jr.", "sr.", "sen.", "gen.", "gov.", "rev.", "ave.",
    "vol.", "pp.", "ed.", "eds.", "trans.", "approx.", "a.m.", "p.m.",
})

# --------------------------------------------------------------------------
# compiled patterns
# --------------------------------------------------------------------------

_SPACES = "    "       # normal, no-break, narrow no-break, thin

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
# The same date with dots instead of hyphens: `2026.08.25`. It has to be caught
# HERE, in rule a, or rule f reads the first dot as a decimal point and says
# "two thousand and twenty-six point zero eight" with a stray ".25" left over.
# The four-digit lead is what tells a date from a version number: `1.2.3` has
# none, so it is never matched. (?<!\w) rejects `v2024.1.5` for the same
# reason - a letter glued to the front means somebody is naming a release.
_DOT_ISO_DATE_RE = re.compile(r"(?<!\w)(\d{4})\.(\d{1,2})\.(\d{1,2})(?!\d)")
_COMPACT_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")

_THOUSANDS_SPACE_RE = re.compile(
    rf"(?<!\d)(\d{{1,3}})((?:[{_SPACES}]\d{{3}})+)(?!\d)"
)
_THOUSANDS_COMMA_RE = re.compile(r"(?<!\d)(\d{1,3})((?:,\d{3})+)(?!\d)")
_THOUSANDS_DOT_RE = re.compile(r"(?<!\d)(\d{1,3})((?:\.\d{3})+)(?!\d)")
_GROUP_SPLIT_RE = re.compile(rf"[{_SPACES},.]")

_AMOUNT = r"\d+(?:[.,]\d+)?"
_SYMBOLS = "€$£"

_SYMBOL_BEFORE_RE = re.compile(rf"([{_SYMBOLS}])\s?({_AMOUNT})")
_SYMBOL_AFTER_RE = re.compile(rf"({_AMOUNT})[{_SPACES}]?([{_SYMBOLS}])")
_KC_AFTER_RE = re.compile(rf"({_AMOUNT})[{_SPACES}]?Kč")
_CODE_AFTER_RE = re.compile(rf"({_AMOUNT})[{_SPACES}]?(EUR|USD|GBP|CZK)\b")
_CODE_BEFORE_RE = re.compile(rf"\b(EUR|USD|GBP|CZK)[{_SPACES}]?({_AMOUNT})")

_PERCENT_RE = re.compile(rf"({_AMOUNT})[{_SPACES}]?%")
_MAGNITUDE_RE = re.compile(rf"({_AMOUNT})[{_SPACES}]?(mil|mld)\.", re.IGNORECASE)

_SK_DECIMAL_RE = re.compile(r"(?<!\d)(\d+),(\d+)(?!\d)")
# `(?!\.\d)` keeps a dotted chain out: in `1.2.3` the `1.2` is not a decimal,
# it is the head of a version number, and reading it gave "one point two.three".
# `(?<!\d\.)` is the same guard on the other side, or the `2.3` inside `1.2.3`
# would match on its own and leave `1.two point three`.
# A real decimal at the end of a sentence still matches - `costs 1.2. Then` has
# a space after the full stop, so neither guard fires.
_EN_DECIMAL_RE = re.compile(r"(?<!\d)(?<!\d\.)(\d+)\.(\d+)(?!\d)(?!\.\d)")

_SPACE_RUN_RE = re.compile(rf"[{_SPACES}\t]{{2,}}")


def _abbrev_re(table: dict[str, str]) -> re.Pattern[str]:
    """One alternation over `table`, longest key first so `t.j.` beats `tj.`."""
    keys = sorted(table, key=len, reverse=True)
    body = "|".join(re.escape(k) for k in keys)
    # A trailing (?!\w) stops `vs.` matching inside a longer token; the dot in
    # each key already anchors the right-hand side well enough otherwise.
    return re.compile(rf"(?<!\w)({body})(?!\w)", re.IGNORECASE)


_SK_ABBREV_RE = _abbrev_re(_SK_ABBREV)
_EN_ABBREV_RE = _abbrev_re(_EN_ABBREV)


# --------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------

def _strip_groups(m: re.Match[str]) -> str:
    """Join a grouped number: `1 234 567` / `1,234,567` -> `1234567`."""
    return m.group(1) + "".join(_GROUP_SPLIT_RE.split(m.group(2)))


def _dates(text: str, slovak: bool) -> str:
    def iso(m: re.Match[str]) -> str:
        year, month, day = m.group(1), int(m.group(2)), int(m.group(3))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            return m.group(0)                # not a date; leave it alone
        if slovak:
            return f"{day}. {month}. {year}"
        return f"{_EN_MONTHS[month - 1]} {day}, {year}"

    text = _ISO_DATE_RE.sub(iso, text)
    text = _DOT_ISO_DATE_RE.sub(iso, text)   # same groups, same month/day guard

    def compact(m: re.Match[str]) -> str:
        day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= month <= 12 and 1 <= day <= 31):
            return m.group(0)
        if slovak:
            return f"{day}. {month}. {year}"
        return f"{_EN_MONTHS[month - 1]} {day}, {year}"

    text = _COMPACT_DATE_RE.sub(compact, text)

    # Both rules above leave Slovak as `4. 9. 2026`, and a user can type that
    # form directly. Only now, with every shape spelled the same way, is it
    # safe to say it out loud.
    return _SPOKEN_DATE_RE.sub(_sk_spoken_date, text) if slovak else text


# --------------------------------------------------------------------------
# Slovak dates, said out loud
# --------------------------------------------------------------------------
# A dot after a number makes it an ordinal, and Slovak reads a date in the
# genitive: `4. 9.` is "štvrtého septembra", not "štyri deväť". Nothing else
# does this - `num2words` raises NotImplementedError for Slovak ordinals, and
# espeak-ng reads the digits as cardinals - so the words are written by hand.
#
# Only dates. A bare `3. osoba` still keeps its digits, because its case ending
# depends on the noun after it and this module cannot know that. A date is the
# one ordinal whose ending is fixed no matter what surrounds it.

_SK_DAY_UNITS = (
    "prvého", "druhého", "tretieho", "štvrtého", "piateho", "šiesteho",
    "siedmeho", "ôsmeho", "deviateho", "desiateho", "jedenásteho",
    "dvanásteho", "trinásteho", "štrnásteho", "pätnásteho", "šestnásteho",
    "sedemnásteho", "osemnásteho", "devätnásteho",
)
_SK_DAY_TENS = {20: "dvadsiateho", 30: "tridsiateho"}

_SK_MONTHS_GEN = (
    "januára", "februára", "marca", "apríla", "mája", "júna",
    "júla", "augusta", "septembra", "októbra", "novembra", "decembra",
)

# `4. 9.` and `4. 9. 2026`. The space after the first dot is what keeps a
# version number out: `1.2.3` has none, so it is never read as a date.
_SPOKEN_DATE_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})\.[{_SPACES}]+(\d{{1,2}})\.(?:[{_SPACES}]+(\d{{4}})(?!\d))?"
)


def _sk_day_ordinal(day: int) -> str:
    """Day of the month in the genitive: 4 -> "štvrtého", 21 -> "dvadsiateho prvého"."""
    if day <= 19:
        return _SK_DAY_UNITS[day - 1]
    tens, unit = divmod(day, 10)
    head = _SK_DAY_TENS[tens * 10]
    return head if unit == 0 else f"{head} {_SK_DAY_UNITS[unit - 1]}"


def _sk_spoken_date(m: re.Match[str]) -> str:
    day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m.group(0)                    # not a date; leave it alone
    said = f"{_sk_day_ordinal(day)} {_SK_MONTHS_GEN[month - 1]}"
    return f"{said} {_spell_int(year, True)}" if year else said


# --------------------------------------------------------------------------
# Slovak ordinals, but only the two shapes whose ending is not a guess
# --------------------------------------------------------------------------
# `_is_ordinal` below already knows *which* digit runs are ordinals - a dot
# then a lowercase word, the same signal `ends_sentence` uses. Knowing that is
# not enough to say one, because the ending changes with gender and case:
# `3. osoba` is "tretia", `3. muž` is "tretí", `v 3. rade` is "treťom" and
# `od 3. miesta` is "tretieho". A wrong ending sounds broken, so only two
# shapes are said out loud and everything else keeps its digits:
#
#   1. a month name follows (`3. januára`) - always the genitive, never in
#      doubt, and the numeric form of the same date is already handled above;
#   2. a plain nominative noun follows and no preposition precedes the number
#      (`3. osoba`) - the gender comes off the noun's own ending.
#
# A preposition is what governs the case, so one before the number blocks
# rule 2 outright. So does a noun ending that is not a clear nominative: an
# accusative `3. osobu` ends in `-u`, which is not in `_SK_GENDER_ENDINGS`,
# so it is left alone rather than guessed at.

#: nominative ordinals as (masculine, feminine, neuter). Written out rather
#: than built from a stem because Slovak shortens the ending after a long
#: syllable - `prvý` but `piaty`, `prvá` but `piata`.
_SK_ORD_NOM = {
    1: ("prvý", "prvá", "prvé"),
    2: ("druhý", "druhá", "druhé"),
    3: ("tretí", "tretia", "tretie"),
    4: ("štvrtý", "štvrtá", "štvrté"),
    5: ("piaty", "piata", "piate"),
    6: ("šiesty", "šiesta", "šieste"),
    7: ("siedmy", "siedma", "siedme"),
    8: ("ôsmy", "ôsma", "ôsme"),
    9: ("deviaty", "deviata", "deviate"),
    10: ("desiaty", "desiata", "desiate"),
    11: ("jedenásty", "jedenásta", "jedenáste"),
    12: ("dvanásty", "dvanásta", "dvanáste"),
    13: ("trinásty", "trinásta", "trináste"),
    14: ("štrnásty", "štrnásta", "štrnáste"),
    15: ("pätnásty", "pätnásta", "pätnáste"),
    16: ("šestnásty", "šestnásta", "šestnáste"),
    17: ("sedemnásty", "sedemnásta", "sedemnáste"),
    18: ("osemnásty", "osemnásta", "osemnáste"),
    19: ("devätnásty", "devätnásta", "devätnáste"),
    20: ("dvadsiaty", "dvadsiata", "dvadsiate"),
    30: ("tridsiaty", "tridsiata", "tridsiate"),
}

#: the noun's last letter -> which of the three forms to use, for every
#: ending except `-a`. A consonant is masculine (`muž`), `-o`/`-e` neuter
#: (`miesto`). Every other vowel means the noun is *not* in the nominative -
#: `osobu` is an accusative - so the ordinal is left as digits rather than
#: guessed at.
#:
#: `-a` used to be a blanket feminine guess here, which is wrong for a small
#: masculine class (`3. hrdina` -> "tretia hrdina", should be "tretí hrdina")
#: and for every oblique case of a masculine consonant noun (`3. chlapa` ->
#: "tretia chlapa", a genitive of `chlap` and not a nominative at all) - both
#: spelled exactly like a feminine nominative, so no letter-ending table can
#: tell them apart. `_sk_noun_a_gender` below replaces the guess with a real
#: classification, `data/sk_nouns_a.json`, built by `tools/build_sk_nouns.py`
#: from a treebank and a dictionary. Feminine stays the default for any `-a`
#: word the file does not mention, including every one of them when the file
#: is missing - the same "wrong guess either way" trade the old comment named,
#: just with far fewer words wrong now.
_SK_GENDER_ENDINGS = {"o": 2, "e": 2}
_SK_VOWELS = set("aáäeéiíoóôuúyýaeiou")

_SK_NOUNS_A_PATH = Path(__file__).with_name("data") / "sk_nouns_a.json"
_nouns_a_loaded = False               # the -a noun classification, read once
_nouns_a_m: frozenset[str] = frozenset()
_nouns_a_n: frozenset[str] = frozenset()
_nouns_a_x: frozenset[str] = frozenset()


def _load_nouns_a() -> None:
    """Read `data/sk_nouns_a.json` once. Missing or malformed degrades to
    "classify nothing", the same stance `slovak._load_hard_words` takes for
    its own seed file - every `-a` word then keeps today's feminine default.
    """
    global _nouns_a_loaded, _nouns_a_m, _nouns_a_n, _nouns_a_x
    if _nouns_a_loaded:
        return
    try:
        data = json.loads(_SK_NOUNS_A_PATH.read_text(encoding="utf-8"))
        _nouns_a_m = frozenset(data.get("m", []))
        _nouns_a_n = frozenset(data.get("n", []))
        _nouns_a_x = frozenset(data.get("x", []))
    except Exception:                 # pragma: no cover - missing/bad seed
        _nouns_a_m = _nouns_a_n = _nouns_a_x = frozenset()
    _nouns_a_loaded = True


def _sk_noun_a_gender(word: str) -> int | None:
    """The gender index for a nominative-looking `-a` word, or None to leave
    the ordinal as digits (an oblique form, same as a preposition guard)."""
    _load_nouns_a()
    low = word.lower()
    if low in _nouns_a_x:
        return None
    if low in _nouns_a_m:
        return 0
    if low in _nouns_a_n:
        return 2
    return 1                          # unclassified; today's default


#: A preposition decides the case of everything after it, and this module
#: cannot tell which case. One directly before the number blocks rule 2.
_SK_PREPOSITIONS = frozenset("""
    v vo na o po pri za do od z zo k ku s so u bez pre cez nad pod pred
    medzi okolo podľa počas oproti voči vďaka kvôli popri mimo okrem
    namiesto pomocou prostredníctvom ponad popod spod spoza spomedzi dňa
""".split())

def _strip_accents(word: str) -> str:
    """`januára` -> `januara`, so a month typed without diacritics still matches."""
    decomposed = unicodedata.normalize("NFD", word.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


_SK_MONTHS_BY_PLAIN = {_strip_accents(m): m for m in _SK_MONTHS_GEN}

# Same _SPACES the thousands/currency rules use, so a date or ordinal
# typed with a narrow no-break or thin space still matches.
_SK_ORDINAL_RE = re.compile(rf"(?<!\d)(\d{{1,2}})\.[{_SPACES}]+([^\W\d_]+)", re.UNICODE)

_WORD_BEFORE_RE = re.compile(rf"([^\W\d_]+)[{_SPACES}]*$", re.UNICODE)


def _sk_ordinal_nom(value: int, gender: int) -> str | None:
    """Nominative ordinal, or None when the number is outside the table."""
    if value in _SK_ORD_NOM:
        return _SK_ORD_NOM[value][gender]
    tens, unit = divmod(value, 10)
    if tens not in (2, 3) or unit == 0:
        return None
    return f"{_SK_ORD_NOM[tens * 10][gender]} {_SK_ORD_NOM[unit][gender]}"


def _sk_ordinals(text: str, slovak: bool) -> str:
    """Say the two ordinal shapes whose ending is certain. See the note above."""
    if not slovak:
        return text

    def one(m: re.Match[str]) -> str:
        value, word = int(m.group(1)), m.group(2)
        if not 1 <= value <= 31 or not word[:1].islower():
            return m.group(0)

        # 1. a month name: always the genitive, whatever comes before it.
        # Matched without diacritics, because Slovak is often typed without
        # them - and answered *with* them, since this is what gets spoken.
        month = _SK_MONTHS_BY_PLAIN.get(_strip_accents(word))
        if month:
            return f"{_sk_day_ordinal(value)} {month}"

        # 2. a nominative noun, with no preposition governing the case
        before = _WORD_BEFORE_RE.search(text, 0, m.start())
        if before and before.group(1).lower() in _SK_PREPOSITIONS:
            return m.group(0)
        last = word[-1].lower()
        if last == "a":
            gender = _sk_noun_a_gender(word)
        else:
            gender = _SK_GENDER_ENDINGS.get(last, 0 if last not in _SK_VOWELS else None)
        if gender is None:
            return m.group(0)                # not a nominative ending; leave it
        said = _sk_ordinal_nom(value, gender)
        return f"{said} {word}" if said else m.group(0)

    return _SK_ORDINAL_RE.sub(one, text)


def _times(text: str) -> str:
    def sub(m: re.Match[str]) -> str:
        hour, minute, second = m.group(1), m.group(2), m.group(3)
        if int(hour) > 23 or int(minute) > 59:
            return m.group(0)                # a ratio or a score, not a time
        out = f"{hour} {minute}"
        if second is not None:
            out += f" {second}"
        return out

    return _TIME_RE.sub(sub, text)


def _thousands(text: str, slovak: bool) -> str:
    text = _THOUSANDS_SPACE_RE.sub(_strip_groups, text)
    if slovak:
        return _THOUSANDS_DOT_RE.sub(_strip_groups, text)
    return _THOUSANDS_COMMA_RE.sub(_strip_groups, text)


_CENTS_RE = re.compile(r"^(\d+)[.,](\d{2})$")


def _money(amount: str, code: str, slovak: bool) -> str:
    """Spoken form of `amount` in currency `code`, unit word included.

    Exactly two decimal places means cents, and both languages say those as a
    second bare number after the unit ("12 eur 50", "12 dollars 50") rather
    than as a decimal. Any other shape falls back to the plain unit form.
    """
    cents = _CENTS_RE.match(amount)
    stem = cents.group(1) if cents else amount
    word = (_sk_form(stem, _SK_CURRENCY[code]) if slovak
            else _en_form(stem, _EN_CURRENCY[code]))
    gender = _SK_GENDER[code]
    if cents:
        return (f"{_spell_int(stem, slovak, gender)} {word} "
                f"{_spell_int(cents.group(2), slovak, 'm')}")
    return f"{_spell_amount(amount, slovak, gender)} {word}"


def _currency(text: str, slovak: bool) -> str:
    def before(m: re.Match[str]) -> str:
        return _money(m.group(2), _SYMBOL_TO_CODE[m.group(1)], slovak)

    def after(m: re.Match[str]) -> str:
        return _money(m.group(1), _SYMBOL_TO_CODE[m.group(2)], slovak)

    def kc(m: re.Match[str]) -> str:
        return _money(m.group(1), "CZK", slovak)

    def code_after(m: re.Match[str]) -> str:
        return _money(m.group(1), m.group(2), slovak)

    def code_before(m: re.Match[str]) -> str:
        return _money(m.group(2), m.group(1), slovak)

    text = _SYMBOL_BEFORE_RE.sub(before, text)
    text = _SYMBOL_AFTER_RE.sub(after, text)
    text = _KC_AFTER_RE.sub(kc, text)
    text = _CODE_AFTER_RE.sub(code_after, text)
    return _CODE_BEFORE_RE.sub(code_before, text)


def _percent(text: str, slovak: bool) -> str:
    def sub(m: re.Match[str]) -> str:
        amount = m.group(1)
        word = (_sk_form(amount, _SK_PERCENT) if slovak
                else _en_form(amount, _EN_PERCENT))
        return f"{_spell_amount(amount, slovak, _SK_GENDER['percento'])} {word}"

    return _PERCENT_RE.sub(sub, text)


def _magnitude(text: str, slovak: bool) -> str:
    def sub(m: re.Match[str]) -> str:
        amount, key = m.group(1), m.group(2).lower()
        word = (_sk_form(amount, _SK_MAGNITUDE[key]) if slovak
                else _en_form(amount, _EN_MAGNITUDE[key]))
        return f"{_spell_amount(amount, slovak, _SK_GENDER[key])} {word}"

    return _MAGNITUDE_RE.sub(sub, text)


def _decimals(text: str, slovak: bool) -> str:
    def slovak_sub(m: re.Match[str]) -> str:
        """`12,5` -> `dvanásť celých päť`.

        A decimal counts `desatiny`, which is feminine, so the whole part
        takes the feminine numeral and the joiner agrees with it the way any
        Slovak noun does: 1 celá, 2-4 celé, 0 and 5+ celých.
        """
        whole, frac = m.group(1), m.group(2)
        joiner = _sk_form(whole, ("celá", "celé", "celých", "celej"))
        return (f"{_spell_int(whole, True, 'f')} {joiner} "
                f"{_spell_fraction(frac, True)}")

    def english_sub(m: re.Match[str]) -> str:
        return (f"{_spell_int(m.group(1), False)} point "
                f"{_spell_fraction(m.group(2), False)}")

    if slovak:
        return _SK_DECIMAL_RE.sub(slovak_sub, text)
    return _EN_DECIMAL_RE.sub(english_sub, text)


_DIGITS_RE = re.compile(r"\d+")

# A digit run touching one of these with another digit on the far side is
# part of one longer thing -- a version, a ratio, a code, a date that no
# rule above recognised -- and reading its pieces as numbers is wrong.
_JOINERS = ".,:/-"


def _is_ordinal(text: str, end: int) -> bool:
    """Is the digit run ending at `end` an ordinal like `3.`, or a date part?

    An ordinal needs a case ending that the digits cannot decide, so those
    runs keep their digits. The signal is the one the sentence splitter uses
    too: a dot, then a digit or a lowercase word.
    """
    if end >= len(text) or text[end] != ".":
        return False
    nxt = end + 1
    while nxt < len(text) and text[nxt].isspace():
        nxt += 1
    return nxt < len(text) and (text[nxt].isdigit() or text[nxt].islower())


def _bare_numbers(text: str, slovak: bool) -> str:
    """Spell out every plain number the rules above left behind.

    A run is skipped when it is glued to a letter (`COVID19`, `A4`), when it
    sits inside a longer number or code (`3.14`, `1/2`, `12:34`, `2026-19-04`),
    and when it is an ordinal.
    """
    out: list[str] = []
    last = 0
    for m in _DIGITS_RE.finditer(text):
        i, j = m.start(), m.end()
        before = text[i - 1] if i else ""
        after = text[j] if j < len(text) else ""
        glued = (
            before.isalnum()
            or (before in _JOINERS and i >= 2 and text[i - 2].isdigit())
            or after.isalnum()
            or (after in _JOINERS and j + 1 < len(text) and text[j + 1].isdigit())
        )
        if glued or _is_ordinal(text, j):
            continue
        out.append(text[last:i])
        out.append(_spell_int(m.group(0), slovak))
        last = j
    out.append(text[last:])
    return "".join(out)


def _abbreviations(text: str, slovak: bool) -> str:
    table = _SK_ABBREV if slovak else _EN_ABBREV
    pattern = _SK_ABBREV_RE if slovak else _EN_ABBREV_RE

    def sub(m: re.Match[str]) -> str:
        hit = m.group(1)
        out = table[hit.lower()]
        if hit[0].isupper():                 # keep a sentence-initial capital
            out = out[0].upper() + out[1:]
        return out

    return pattern.sub(sub, text)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------

# Languages read raw: the model gets the digits and abbreviations exactly as
# written. Czech is picked by hand to hear the model's own reading, and the
# English rules would turn "25" into "twenty-five" mid-sentence.
RAW_LANGS = frozenset({"cs"})


def normalize_text(text: str, lang: str, enabled: bool = True) -> str:
    """Rewrite numbers, dates, currency and abbreviations for speech.

    `lang` picks the rule set: ``"sk"`` gets the Slovak rules, a language in
    `RAW_LANGS` gets none, anything else (including ``"auto"`` and ``"na"``)
    gets the English ones. `enabled=False` returns the text untouched, so the
    settings toggle is a single branch.
    """
    if not enabled or not text or lang in RAW_LANGS:
        return text

    slovak = lang == "sk"

    text = _dates(text, slovak)              # a
    text = _sk_ordinals(text, slovak)        # b2
    text = _times(text)                      # c
    text = _thousands(text, slovak)          # d
    text = _currency(text, slovak)           # e
    text = _percent(text, slovak)            # f
    text = _magnitude(text, slovak)          # g
    text = _decimals(text, slovak)           # h
    text = _abbreviations(text, slovak)      # i
    text = _bare_numbers(text, slovak)       # j
    return _SPACE_RUN_RE.sub(" ", text)      # k


def ends_sentence(text: str, index: int) -> bool:
    """Is the punctuation at `index - 1` a real sentence end?

    `index` is the offset just past the punctuation mark, i.e. the start of
    the whitespace that follows it. Only `.` is ever in doubt; `!`, `?` and
    `…` always end a sentence.

    A dot does NOT end a sentence when:
      - the token it closes is a known abbreviation (`napr.`, `e.g.`), or
      - a digit sits on both sides of it (`4. 9. 2026`), or
      - the next word starts with a lowercase letter (`3. osoba`).
    """
    if index <= 0 or text[index - 1] != ".":
        return True

    # what follows the whitespace
    nxt = index
    while nxt < len(text) and text[nxt].isspace():
        nxt += 1
    if nxt >= len(text):
        return True
    after = text[nxt]

    # a digit each side: a date, an ordinal list, or a split decimal
    if after.isdigit() and index >= 2 and text[index - 2].isdigit():
        return False

    if after.islower():
        return False

    # walk back over the token, dots included, so `t.j.` is seen whole
    start = index - 1
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "."):
        start -= 1
    return text[start:index].lower() not in NON_TERMINAL_ABBREV
