"""The regular paradigm of an ear-hard word with no inflection table (tools/build_sk_data.regular_paradigm, D20)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_sk_data as B  # noqa: E402


def test_masculine_paradigm_and_its_ovy_adjective():
    got = set(B.regular_paradigm("tím", {}))
    assert {"timu", "time", "timom", "timy", "timov", "timoch", "timami", "timovy", "timovej", "timovych"} <= got
    assert not {"tim", "tima", "timto", "timito", "timi"} & got      # the word itself, gen -a, Czech forms


def test_a_form_another_lemma_owns_is_skipped():
    assert "timu" not in B.regular_paradigm("tím", {"timu": {"tim", "timu"}})
    assert "timu" in B.regular_paradigm("tím", {"timu": {"tim"}})   # owned only by the word itself


def test_feminine_ia_paradigm():
    got = B.regular_paradigm("kondícia", {})
    assert got == sorted({"kondicie", "kondicii", "kondiciu", "kondiciou", "kondiciam", "kondiciach",
                          "kondiciami"})


def test_no_paradigm_for_other_endings():
    assert B.regular_paradigm("yeti", {}) == [] and B.regular_paradigm("diva", {}) == []
