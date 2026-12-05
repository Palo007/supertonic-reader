"""D16 ear-confirmed supertonic text rules (long-vowel doubling, prefix d + ísť)."""
import re

import pytest

import slovak

ST = "supertonic"


def run(w, engine=ST):
    return slovak.engine_fixes(slovak.soften(w), engine)


@pytest.mark.parametrize("src,out", [
    ("podíde", "podýde"), ("odísť", "odýsť"), ("podídem", "podýdem"),
    ("odišiel", "odyšiel"), ("nadíde", "nadýde"), ("predísť", "predýsť"),
    ("neodíde", "neodýde"), ("Podíde", "Podýde"), ("PODÍDE", "PODÝDE"),
    ("odídu", "odýdu"), ("odíďte", "odýďte"), ("podišla", "podyšla"),
])
def test_prefix_d_hard_before_ist(src, out):
    got = slovak.engine_fixes(src, ST)          # raw, as soften leaves it
    assert got.replace("ď", "d").replace("ň", "n") == out.replace("ď", "d")
    # and after soften() (which may have written ď / ňe itself)
    soft = run(src)
    assert soft.replace("ď", "d").replace("ň", "n").lower() == out.lower().replace("ď", "d")
    assert "ýý" not in got and "ýý" not in soft   # rule A never re-doubles B's ý


@pytest.mark.parametrize("w", [
    "podiel", "podiv", "odiaľ", "podivný", "nadiktovať", "predikcia",
    "podisť", "odísťa", "podíl", "podiela", "nadišiel5", "dísť",
])
def test_prefix_d_non_matches(w, monkeypatch):
    on = slovak.engine_fixes(slovak.soften(w), ST)
    monkeypatch.setattr(slovak, "SUPERTONIC_PREFIX_D", False)
    assert on == slovak.engine_fixes(slovak.soften(w), ST)


def test_other_engine_untouched():
    for w in ("podíde", "káva", "ťím"):
        assert slovak.engine_fixes(w, "other") == w


@pytest.mark.parametrize("src,out", [
    ("káva", "kaáva"), ("dom", "dom"), ("mám", "maám"), ("pól", "póól"),
    ("míľ", "míííľ"), ("rýľ", "rýýľ"), ("múka", "múúka"), ("vlék", "vléék"),
    ("Ďakujem", "Ďakujem"), ("Áno", "Aáno"), ("ô", "ô"), ("ä", "ä"),
    ("ia", "ia"),
])
def test_lengthen(src, out):
    assert slovak.engine_fixes(src, ST) == out


def test_lengthen_keeps_one_token_and_flags_work(monkeypatch):
    for w in ("káva", "Pól", "podíde", "ÚŽASNÝ"):
        assert len(re.findall(r"\w+", slovak.engine_fixes(w, ST))) == 1
    monkeypatch.setattr(slovak, "SUPERTONIC_LENGTHEN", False)
    assert slovak.engine_fixes("káva", ST) == "káva"
    assert slovak.engine_fixes("podíde", ST) == "podýde"
    monkeypatch.setattr(slovak, "SUPERTONIC_PREFIX_D", False)
    assert slovak.engine_fixes("podíde", ST) == "podíde"


def test_word_count_preserved():
    s = "Ráno podíde k nám a odíde; neodišiel."
    assert len(re.findall(r"\w+", slovak.engine_fixes(s, ST))) == len(re.findall(r"\w+", s))
