"""A word right after a preposition is never an adjective's nominative plural."""
import pytest

import slovak


@pytest.mark.parametrize("prev", ["pri", "o", "po", "v", "na", "z", "Pri"])
def test_preposition_makes_noun_reading(prev):
    assert slovak._adj_plural("trénovaní", prev, "umelej") is False


def test_verb_of_being_still_adjective():
    assert slovak._adj_plural("trénovaní", "sú", None) is True


def test_noun_soft_map_leaves_l_alone():
    assert "l" not in slovak._NOUN_SOFT and "L" not in slovak._NOUN_SOFT
