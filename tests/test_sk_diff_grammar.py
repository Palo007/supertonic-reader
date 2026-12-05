"""grammar.grammar_fixes: the rhythmic law for shortened adjective endings (pure text, fake lexicon/classifier)."""
import json

import pytest

from tools.sk_diff import grammar

LEX = frozenset({"krásny", "zvláštny", "vážny", "pekný", "čierny"})


def adj(tokens, i):
    return "ADJ"


def adv(tokens, i):
    return "ADV"


def abstain(tokens, i):
    return None


def fx(text, clf=adj, engine="supertonic", original=None, lex=LEX):
    return grammar.grammar_fixes(text, engine, original, lexicon=lex, classify=clf)


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("SK_GRAMMAR", "1")


def test_candidates():
    assert grammar.candidate("krásneho") == ("krásn", "eho")
    assert grammar.candidate("Zvláštne") == ("zvláštn", "e")
    assert grammar.candidate("čiernej") == ("čiern", "ej")
    assert grammar.candidate("pekného") is None
    assert grammar.candidate("pekne") is None          # short syllable before the consonant
    assert grammar.candidate("jedného") is None


def test_eho_emu_ej_never_acted_on():
    for s in ("bez krásneho dňa", "k krásnemu dňu", "v krásnej záhrade"):
        assert fx(s, original=s) == s
    assert fx("v krásnej záhrade", original="v krásnej záhrade") == "v krásnej záhrade"


def test_e_adjective_soft_consonant_made_hard():
    assert fx("To je zvláštňe mesto.", adj, original="To je zvláštne mesto.") == "To je zvláštne mesto."
    assert fx("Mal vážne zraňeňie.", adj, original="Mal vážne zranenie.") == "Mal vážne zraňeňie."  # rest kept


def test_e_branches_adv_abstain_lexicon():
    o = "Správa sa zvláštne."
    assert fx("Správa sa zvláštňe.", adv, original=o) == "Správa sa zvláštňe."
    assert fx("Správa sa zvláštňe.", abstain, original=o) == "Správa sa zvláštňe."
    o = "To je oficiálne mesto."                                  # no lexicon hit
    assert fx("To je oficiálňe mesto.", adj, original=o) == "To je oficiálňe mesto."


def test_requires_original_and_other_engine_and_switch(monkeypatch):
    o = "To je zvláštne mesto."
    assert fx("To je zvláštňe mesto.", original=None) == "To je zvláštňe mesto."
    assert fx("To je zvláštňe mesto.", engine="other", original=o) == "To je zvláštňe mesto."
    monkeypatch.setenv("SK_GRAMMAR", "0")
    assert fx("To je zvláštňe mesto.", original=o) == "To je zvláštňe mesto."


def test_idempotent_and_grave_untouched():
    o = "To je zvláštne mesto."
    once = fx("To je zvláštňe mesto.", original=o)
    assert fx(once, original=o) == once
    assert fx("To je zvláštnè mesto.", original=o) == "To je zvláštnè mesto."


def test_empty_lexicon_noop():
    o = "To je zvláštne mesto."
    assert fx("To je zvláštňe mesto.", lex=frozenset(), original=o) == "To je zvláštňe mesto."


def test_build_lexicon(tmp_path):
    k = tmp_path / "k.jsonl"
    k.write_text("\n".join(json.dumps(d) for d in [
        {"pos": "adj", "word": "Krásny", "senses": [{}]},
        {"pos": "adj", "word": "krásneho", "senses": [{"form_of": [{}]}]},
        {"pos": "noun", "word": "dom", "senses": [{}]}]), encoding="utf-8")
    (tmp_path / "sk_snk-ud-train.conllu").write_text(
        "1\tvážneho\tvážny\tADJ\t_\t_\t0\tdep\t_\t_\n\n1\tdom\tdom\tNOUN\t_\t_\t0\tdep\t_\t_\n", encoding="utf-8")
    assert grammar.build_lexicon(k, tmp_path) == ["krásny", "vážny"]


def _soft(t, w, ctx=None):
    return [x for x in t.expected(w, context=ctx)["sites"] if x["class"] == "SOFT"][0]


def test_truth_vote_g_eho_needs_one_more_family_d12():
    from tools.sk_diff import truth
    t = truth.Truth(e_fn=lambda w: ["k", "r", "aː", "s", "ɲ", "e", "h", "o"])
    t.g_lexicon, t.g_classify = LEX, adj
    s = _soft(t, "krásneho")
    assert "G" in s["families"] and s["status"] != "auto"             # E soft vs G hard; G alone never settles
    t2 = truth.Truth(e_fn=lambda w: ["x"], w={"krásneho": [["k", "r", "aː", "s", "n", "e", "h", "o"]]})
    t2.g_lexicon, t2.g_classify = LEX, adj
    s = _soft(t2, "krásneho")                                         # W agrees: auto
    assert s["status"] == "auto" and s["agreed"] == "hard" and {"G", "W"} <= set(s["families"])
    t3 = truth.Truth(e_fn=lambda w: ["x"])
    t3.g_lexicon, t3.g_classify = LEX, adj
    s = _soft(t3, "krásneho")                                         # G alone: hold-ear
    assert s["families"] == ["G"] and s["status"] == "hold-ear"
    t3.g_lexicon = frozenset()
    assert "G" not in _soft(t3, "krásneho")["families"]               # lexicon must confirm


def test_truth_vote_g_never_for_long_y_lemma_d12():
    from tools.sk_diff import truth
    lex = frozenset({"úplný", "krásny"})
    t = truth.Truth(e_fn=lambda w: ["x"])
    t.g_lexicon, t.g_classify = lex, adj
    ctx = (["Posledné", "slovo", "dnes", "je", "úplne"], 4)
    assert "G" not in _soft(t, "úplne", ctx)["families"]
    assert grammar.is_adjective_site("úplne", ctx[0], 4, lex, adj) is None
    assert grammar.is_adjective_site("úplneho", ctx[0], 4, lex, adj, strict=True) is None


def test_truth_vote_g_e_homograph_is_never_auto_d12():
    from tools.sk_diff import truth
    ctx = (["To", "je", "zvláštne", "mesto"], 2)
    t = truth.Truth(e_fn=lambda w: ["x"])
    t.g_lexicon, t.g_classify = LEX, adj
    s = _soft(t, "zvláštne", ctx)
    assert s["families"] == ["G"] and s["status"] == "hold-ear"
    soft_e = lambda w: ["z", "v", "l", "aː", "ʃ", "c", "ɲ", "e"]    # noqa: E731  E soft vs G hard
    t = truth.Truth(e_fn=soft_e)
    t.g_lexicon, t.g_classify = LEX, adj
    assert _soft(t, "zvláštne", ctx)["status"] == "hold-ear"             # a conflict becomes hold-ear
    t = truth.Truth(e_fn=soft_e, w={"zvláštne": [["z", "v", "l", "aː", "ʃ", "t", "n", "e"]]})
    t.g_lexicon, t.g_classify = LEX, adj
    assert _soft(t, "zvláštne", ctx)["status"] != "auto"                 # even with W agreeing with G
