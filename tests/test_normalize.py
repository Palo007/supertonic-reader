# -*- coding: utf-8 -*-
"""Unit tests for normalize.py — one case per rule, both languages.

Rule letters match the ordered list in the normalize.py docstring.
"""

from __future__ import annotations

import pytest

import normalize as nz
from normalize import NON_TERMINAL_ABBREV, ends_sentence, normalize_text


def sk(text: str) -> str:
    return normalize_text(text, "sk")


def en(text: str) -> str:
    return normalize_text(text, "en")


# --- a. ISO dates ---------------------------------------------------------

def test_iso_date_slovak_short_form():
    # the day and month are said in the genitive, the ending a date always has
    assert sk("Stalo sa to 2026-09-04 vecer.") == \
        "Stalo sa to štvrtého septembra dvetisícdvadsaťšesť vecer."


def test_iso_date_english_month_name():
    assert en("It was 2026-09-04.") == \
        "It was September four, two thousand and twenty-six."


def test_iso_like_code_with_impossible_month_is_left_alone():
    assert sk("Kod 2026-19-04 je iny.") == "Kod 2026-19-04 je iny."


# --- a2. the dotted year-first date `2026.08.25` --------------------------
# It used to fall through rule (a) into the English decimal rule and come out
# as "two thousand and twenty-six point zero eight" with a stray ".25".

def test_dotted_iso_date_slovak():
    assert sk("Bolo to [2026.08.25] vecer.") ==         "Bolo to [dvadsiateho piateho augusta dvetisícdvadsaťšesť] vecer."


def test_dotted_iso_date_english():
    assert en("It was [2026.08.25].") ==         "It was [August twenty-five, two thousand and twenty-six]."


def test_dotted_iso_date_accepts_one_digit_parts():
    assert en("2026.8.5") == "August five, two thousand and twenty-six"


def test_dotted_iso_date_with_impossible_month_is_left_alone():
    assert en("2026.13.05") == "2026.13.05"
    assert sk("2026.13.05") == "2026.13.05"


def test_a_release_name_is_not_a_dotted_date():
    """A letter glued to the year means somebody is naming a release."""
    assert en("v2024.1.5") == "v2024.1.5"
    assert sk("v2024.1.5") == "v2024.1.5"


# --- f. a decimal point is never part of a dotted chain -------------------

def test_a_version_number_is_not_an_english_decimal():
    # `1.2` used to be read as "one point two", leaving "one point two.three"
    assert en("Version 10.15.7 shipped.") == "Version 10.15.7 shipped."
    assert en("1.2.3") == "1.2.3"


def test_a_real_english_decimal_still_speaks():
    assert en("Pi is 3.14.") == "Pi is three point fourteen."
    assert en("It costs 1.2. Then stop.") == "It costs one point two. Then stop."


# --- b. compact numeric dates --------------------------------------------

def test_compact_date_gets_spaces_slovak():
    assert sk("Bolo to 4.9.2026.") == \
        "Bolo to štvrtého septembra dvetisícdvadsaťšesť."


def test_compact_date_english_month_name():
    assert en("Signed 4.9.2026 here.") == \
        "Signed September four, two thousand and twenty-six here."


# --- c. times -------------------------------------------------------------

def test_time_colon_becomes_two_numbers():
    assert sk("Zacina o 14:30 dnes.") == "Zacina o štrnásť tridsať dnes."
    assert en("Starts at 14:30 today.") == "Starts at fourteen thirty today."


def test_leading_zero_is_read_out_digit_by_digit():
    assert sk("Cas 01:02:03 presne.") == "Cas nula jeden nula dva nula tri presne."


def test_impossible_time_is_left_alone():
    assert sk("Skore 45:99 padlo.") == "Skore 45:99 padlo."


# --- d. thousands separators ---------------------------------------------

def test_space_grouped_thousands_joined_then_spelled():
    assert sk("Je to 1 234 567 kusov.") == \
        "Je to milión dvestotridsaťštyritisícpäťstošesťdesiatsedem kusov."
    assert en("It is 1 234 567 items.") == (
        "It is one million, two hundred and thirty-four thousand, "
        "five hundred and sixty-seven items."
    )


def test_no_break_space_group_joined():
    assert sk("Je to 12 345 kusov.") == "Je to dvanásťtisíctristoštyridsaťpäť kusov."


def test_english_comma_thousands_joined():
    assert en("Paid 1,234,567 today.") == (
        "Paid one million, two hundred and thirty-four thousand, "
        "five hundred and sixty-seven today."
    )


def test_slovak_dot_thousands_joined():
    assert sk("Zaplatil 1.234.567 korun.") == \
        "Zaplatil milión dvestotridsaťštyritisícpäťstošesťdesiatsedem korun."


def test_four_digit_year_is_not_a_group():
    assert sk("V roku 2020 to bolo tak.") == "V roku dvetisícdvadsať to bolo tak."


# --- e. currency ----------------------------------------------------------

@pytest.mark.parametrize("amount, spoken", [
    ("1", "jedno euro"), ("2", "dve eurá"), ("4", "štyri eurá"),
    ("5", "päť eur"), ("21", "dvadsaťjeden eur"), ("0", "nula eur"),
])
def test_slovak_euro_agrees_with_the_numeral(amount, spoken):
    """`jeden`/`dva` take the gender of the noun; euro is neuter."""
    assert sk(f"Mal {amount} €.") == f"Mal {spoken}."


def test_slovak_decimal_amount_takes_genitive_singular():
    assert sk("Cena je 12,5 €.") == "Cena je dvanásť celých päť eura."


def test_symbol_before_the_amount():
    assert en("Cost $5 flat.") == "Cost five dollars flat."
    assert sk("Cena $1 presne.") == "Cena jeden dolár presne."


def test_currency_code_on_either_side():
    assert en("Paid 5 EUR and EUR 1 more.") == \
        "Paid five euros and one euro more."


def test_czech_crown_symbol():
    assert sk("Stoji 200 Kč.") == "Stoji dvesto korún."


def test_english_singular_plural():
    assert en("Just 1 GBP.") == "Just one pound."
    assert en("Just 3 GBP.") == "Just three pounds."


def test_slovak_cents_are_said_after_the_unit():
    assert sk("Stoji 12,50 €.") == "Stoji dvanásť eur päťdesiat."
    assert sk("Stoji 2,50 €.") == "Stoji dve eurá päťdesiat."
    assert sk("Stoji 1,50 €.") == "Stoji jedno euro päťdesiat."


def test_english_cents_are_said_after_the_unit():
    assert en("Costs $12.50 flat.") == "Costs twelve dollars fifty flat."
    assert en("Costs $1.50 flat.") == "Costs one dollar fifty flat."


def test_cents_use_the_whole_part_for_agreement():
    assert sk("Suma 1234,50 €.") == "Suma tisícdvestotridsaťštyri eur päťdesiat."


def test_a_single_decimal_place_is_not_cents():
    assert sk("Cena 12,5 €.") == "Cena dvanásť celých päť eura."


# --- f. percent -----------------------------------------------------------

@pytest.mark.parametrize("amount, spoken", [
    ("1", "jedno percento"), ("3", "tri percentá"), ("50", "päťdesiat percent"),
])
def test_slovak_percent_agrees_with_the_numeral(amount, spoken):
    assert sk(f"Rast {amount} %.") == f"Rast {spoken}."


def test_percent_without_a_space():
    assert en("Growth 50% here.") == "Growth fifty percent here."


def test_slovak_decimal_percent():
    assert sk("Rast 12,5 %.") == "Rast dvanásť celých päť percenta."


# --- g. magnitude words ---------------------------------------------------

def test_slovak_million_agrees_with_the_numeral():
    assert sk("Ma 1 mil. korun.") == "Ma jeden milión korun."
    assert sk("Ma 3 mil. korun.") == "Ma tri milióny korun."
    assert sk("Ma 9 mil. korun.") == "Ma deväť miliónov korun."


def test_slovak_milliard_is_feminine():
    assert sk("Dlh 2 mld. eur.") == "Dlh dve miliardy eur."


def test_english_magnitude_is_invariant():
    assert en("About 5 mil. sold.") == "About five million sold."


# --- h. decimal separator -------------------------------------------------

def test_slovak_decimal_comma_becomes_a_word():
    assert sk("Vaha 12,5 kg.") == "Vaha dvanásť celých päť kg."


def test_slovak_decimal_joiner_agrees_with_the_whole_part():
    assert sk("Vaha 1,5 kg.") == "Vaha jedna celá päť kg."
    assert sk("Vaha 3,5 kg.") == "Vaha tri celé päť kg."


def test_long_fraction_is_read_digit_by_digit():
    assert sk("Pi je 3,14159 pribli.") == \
        "Pi je tri celé jedna štyri jedna päť deväť pribli."


def test_english_decimal_point_becomes_a_word():
    assert en("Weight 12.5 kg.") == "Weight twelve point five kg."


def test_slovak_leaves_a_dot_between_digits_alone():
    # LIMIT: in Slovak a dot between digits is usually a version, not a decimal
    assert sk("Verzia 3.14 vysla.") == "Verzia 3.14 vysla."


# --- i. abbreviations -----------------------------------------------------

@pytest.mark.parametrize("short, full", [
    ("atď.", "a tak ďalej"),
    ("apod.", "a podobne"),
    ("resp.", "respektíve"),
    ("t.j.", "to jest"),
])
def test_slovak_abbreviations_expand(short, full):
    assert sk(f"Slovo {short} dalsie.") == f"Slovo {full} dalsie."


@pytest.mark.parametrize("short, full", [
    ("e.g.", "for example"),
    ("i.e.", "that is"),
    ("etc.", "et cetera"),
    ("vs.", "versus"),
    ("approx.", "approximately"),
])
def test_english_abbreviations_expand(short, full):
    assert en(f"Word {short} next.") == f"Word {full} next."


def test_sentence_initial_capital_is_kept():
    assert sk("Atď. takto.") == "A tak ďalej takto."


def test_declining_abbreviations_are_left_alone():
    # tzv./str./č. decline with a noun a regex cannot see - see the docstring
    assert sk("Ide o tzv. str. č. 5.") == "Ide o tzv. str. č. päť."


def test_dictionary_owned_abbreviations_are_not_touched_here():
    """The seeded pronunciation.json owns these; respelling runs later.

    Expanding them here would win over a user who edited or deleted the
    Dictionary entry, because respelling would no longer see the word.
    """
    for word in ("napr.", "atd.", "tj.", "tzn."):
        assert word not in nz._SK_ABBREV
        assert word in NON_TERMINAL_ABBREV      # still safe for the splitter


# --- j. bare numbers ------------------------------------------------------

def test_thousands_are_spelled_out():
    assert sk("Bolo ich 1234.") == "Bolo ich tisícdvestotridsaťštyri."
    assert sk("Bolo ich 995566 spolu.") == \
        "Bolo ich deväťstodeväťdesiatpäťtisícpäťstošesťdesiatšesť spolu."


def test_english_thousands_are_spelled_out():
    assert en("There were 1234 of them.") == \
        "There were one thousand, two hundred and thirty-four of them."


def test_an_ordinal_is_said_when_its_ending_is_certain():
    """Both shapes at once, and `januara` matches even without its diacritics."""
    assert sk("3. osoba a 1. januara.") == "tretia osoba a prvého januára."


def test_a_number_glued_to_letters_is_left_alone():
    assert sk("Verzia COVID19 a format A4 a 3D.") == \
        "Verzia COVID19 a format A4 a 3D."


def test_a_long_digit_run_is_left_alone():
    # an account or phone number read as one word helps nobody
    assert sk("Ucet 1234567890123 zostava.") == "Ucet 1234567890123 zostava."


def test_a_number_range_is_left_alone():
    assert sk("Trva 5-10 rokov.") == "Trva 5-10 rokov."


def test_spelling_falls_back_to_digits_without_num2words(monkeypatch):
    """num2words is a soft dependency; without it nothing else changes."""
    monkeypatch.setattr(nz, "_n2w", None)
    assert nz.normalize_text("Bolo ich 1234 a 12,5 %.", "sk") == \
        "Bolo ich 1234 a 12 celých 5 percenta."


# --- rule set selection ---------------------------------------------------

def test_unknown_language_gets_the_english_rules():
    assert normalize_text("Cost 12.5 EUR.", "auto") == \
        "Cost twelve point five euros."


def test_disabled_returns_the_text_untouched():
    raw = "Cena je 12,5 € dna 2026-09-04."
    assert normalize_text(raw, "sk", enabled=False) == raw


def test_empty_text_survives():
    assert normalize_text("", "sk") == ""


def test_plain_prose_is_unchanged():
    raw = "Toto je uplne obycajna veta bez cisel."
    assert sk(raw) == raw


# --- ends_sentence (the split_sentences half) -----------------------------

def _boundary(text: str, needle: str) -> int:
    """Offset just past the dot that closes `needle`."""
    return text.index(needle) + len(needle)


def test_abbreviation_is_not_a_sentence_end():
    t = "Napr. takto"
    assert ends_sentence(t, _boundary(t, "Napr.")) is False


def test_digit_on_both_sides_is_not_a_sentence_end():
    t = "4. 9. 2026"
    assert ends_sentence(t, _boundary(t, "4.")) is False


def test_lowercase_after_the_dot_is_not_a_sentence_end():
    t = "3. osoba"
    assert ends_sentence(t, _boundary(t, "3.")) is False


def test_a_real_sentence_end_still_counts():
    t = "Prva veta. Druha veta"
    assert ends_sentence(t, _boundary(t, "veta.")) is True


def test_bang_and_question_always_end_a_sentence():
    t = "Naozaj! Ano"
    assert ends_sentence(t, t.index("!") + 1) is True


def test_abbreviation_set_is_lowercase_and_dotted():
    assert all(a == a.lower() and a.endswith(".") for a in NON_TERMINAL_ABBREV)


# --------------------------------------------------------------------------
# Slovak dates are said out loud (the dot makes an ordinal)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, want", [
    ("4. 9. 2026", "štvrtého septembra dvetisícdvadsaťšesť"),
    ("4.9.2026", "štvrtého septembra dvetisícdvadsaťšesť"),
    ("2026-09-04", "štvrtého septembra dvetisícdvadsaťšesť"),
    ("Stretneme sa 4. 9.", "Stretneme sa štvrtého septembra"),
    ("21. 12. 1998", "dvadsiateho prvého decembra tisícdeväťstodeväťdesiatosem"),
    ("31. 1.", "tridsiateho prvého januára"),
])
def test_slovak_dates_are_spelled_out(text, want):
    assert normalize_text(text, "sk") == want


def test_an_ordinal_is_not_read_as_a_date():
    """`3. osoba` is an ordinal, so rule (b) says it - but never as a date."""
    assert normalize_text("3. osoba v poradi", "sk") == "tretia osoba v poradi"


def test_a_version_is_not_a_date():
    # no space after the dot, so the date rule never sees it
    assert normalize_text("verzia 1.2.3", "sk") == "verzia 1.2.3"


def test_an_impossible_day_is_not_a_date():
    # the `9` is spelled as a plain number, as any bare number is; what matters
    # is that `32.` was never taken for a day and never became an ordinal.
    assert normalize_text("32. 9.", "sk").startswith("32. ")


def test_english_dates_are_untouched_by_the_slovak_rule():
    assert normalize_text("2026-09-04", "en").startswith("September")


@pytest.mark.parametrize("space", [" ", " "])
def test_a_narrow_or_thin_space_date_is_still_a_date(space):
    """The date regex must accept the same _SPACES the thousands/currency
    rules do, not just plain space and \xa0 - otherwise the day and month
    fall through to bare-number spelling and the year is split off alone."""
    text = f"Bolo to 4.{space}9.{space}2026 vecer."
    assert normalize_text(text, "sk") == \
        "Bolo to štvrtého septembra dvetisícdvadsaťšesť vecer."


# --------------------------------------------------------------------------
# Slovak ordinals: the two shapes whose ending is certain
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, want", [
    # gender comes off the noun's own nominative ending
    ("3. osoba", "tretia osoba"),            # -a  feminine
    ("3. miesto", "tretie miesto"),          # -o  neuter
    ("3. muž", "tretí muž"),                 # consonant, masculine
    ("21. ročník", "dvadsiaty prvý ročník"),
    ("31. deň", "tridsiaty prvý deň"),
    # a month name is always the genitive, wherever it sits
    ("3. januára", "tretieho januára"),
    ("Dňa 3. septembra", "Dňa tretieho septembra"),
])
def test_slovak_ordinals_that_are_safe_to_say(text, want):
    assert normalize_text(text, "sk") == want


@pytest.mark.parametrize("text", [
    "v 3. rade",          # a preposition governs the case; it would be treťom
    "od 3. miesta",       # genitive after "od", not the nominative -a
    "na 5. mieste",
    "vidím 3. osobu",     # accusative: the -u ending is not a nominative one
])
def test_an_ordinal_whose_ending_is_a_guess_keeps_its_digits(text):
    assert normalize_text(text, "sk") == text


def test_a_narrow_space_ordinal_is_still_said():
    """Same _SPACES gap as the date regex, in `_SK_ORDINAL_RE`/`_WORD_BEFORE_RE`."""
    assert normalize_text("3. januára", "sk") == "tretieho januára"
    assert normalize_text("Dňa 3. septembra", "sk") == "Dňa tretieho septembra"


def test_a_capital_after_the_dot_means_the_number_is_just_a_number():
    """`ends_sentence`'s rule: a following capital makes the dot a full stop."""
    assert normalize_text("Bolo to 1998. Potom.", "sk") == \
        "Bolo to tisícdeväťstodeväťdesiatosem. Potom."
    assert normalize_text("1. Prvý bod", "sk") == "jeden. Prvý bod"


def test_the_ordinal_rule_is_slovak_only():
    assert normalize_text("3. osoba", "en") == "3. osoba"


def test_a_version_is_still_not_an_ordinal():
    assert normalize_text("verzia 1.2.3", "sk") == "verzia 1.2.3"


# --------------------------------------------------------------------------
# `-a` ordinals: a real classification, `data/sk_nouns_a.json`, instead of a
# blanket feminine guess. Only the `-a` branch changes - see _SK_GENDER_ENDINGS.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, want", [
    ("3. osoba", "tretia osoba"),          # feminine nominative - unchanged
    ("3. hrdina", "tretí hrdina"),         # masculine animate -a noun
    ("3. dievča", "tretie dievča"),        # neuter; nominative == accusative
])
def test_a_classified_noun_gets_its_real_gender(text, want):
    assert sk(text) == want


def test_an_oblique_a_form_stays_digits():
    """`chlapa` is a genitive/accusative of `chlap`, never a nominative -
    the fault this file exists to fix (see _SK_GENDER_ENDINGS)."""
    assert sk("3. chlapa") == "3. chlapa"


def test_an_unclassified_a_word_still_defaults_to_feminine():
    """A word `sk_nouns_a.json` never mentions must behave exactly as before
    - the file can only improve a case, never regress one."""
    assert sk("3. zorbina") == "tretia zorbina"


def test_a_missing_nouns_file_falls_back_to_the_old_feminine_guess(monkeypatch, tmp_path):
    """No file means no classification at all, so `-a` reverts to exactly
    what it said before this feature existed - the same stance
    `slovak._load_hard_words` takes for its own missing seed file."""
    monkeypatch.setattr(nz, "_SK_NOUNS_A_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(nz, "_nouns_a_loaded", False)
    monkeypatch.setattr(nz, "_nouns_a_m", frozenset())
    monkeypatch.setattr(nz, "_nouns_a_n", frozenset())
    monkeypatch.setattr(nz, "_nouns_a_x", frozenset())
    assert sk("3. chlapa") == "tretia chlapa"


# --- Czech is read raw (manual pick, no rules) ------------------------------

@pytest.mark.parametrize("text", [
    "Mám 25 korun.",
    "Schůzka je 4. 9. 2026 v 14:30.",
    "Cena 1 250,50 Kč, tj. 15 % slevy.",
])
def test_czech_text_is_left_untouched(text):
    assert normalize_text(text, "cs") == text


def test_czech_is_raw_while_english_still_expands():
    # control row: the same digits DO change under the English rules
    assert normalize_text("Mám 25 korun.", "en") != "Mám 25 korun."
