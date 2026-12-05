"""D17: hard t/d/n before the short e of an adjective ending gets a grave e for Supertonic."""
import pytest

import slovak


@pytest.mark.parametrize("src, out", [
    ("šestnásteho", "šestnástèho"), ("piateho", "piatèho"), ("mladej", "mladèj"),
    ("vodnej", "vodnèj"), ("krásnemu", "krásnèmu"), ("ŠESTNÁSTEHO", "ŠESTNÁSTÈHO"),
])
def test_adjective_endings_get_grave(src, out):
    assert slovak._supertonic_adj_hard_e(src) == out


@pytest.mark.parametrize("word", ["nádej", "beznádej", "zlodej", "menej", "najmenej", "Matej",
                                  "tej", "nej", "neho", "nemu", "šesťeho", "náďej", "umelej", "deti"])
def test_left_alone(word):
    assert slovak._supertonic_adj_hard_e(word) == word


def test_flag_off(monkeypatch):
    monkeypatch.setattr(slovak, "SUPERTONIC_ADJ_HARD_E", False)
    assert "è" not in slovak.engine_fixes("piateho", "supertonic")


def test_other_engines_untouched():
    assert slovak.engine_fixes("piateho", "piper") == "piateho"
