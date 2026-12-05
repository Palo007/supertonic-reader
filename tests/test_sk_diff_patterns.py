"""tools/sk_diff/patterns: matchers + census on a tiny synthetic CoNLL-U (no real data, no engine)."""
from tools.sk_diff import patterns as P

CONLLU = """# sent_id = 1
# text = Je to zvláštne a podíde k domu.
1\tJe\tbyť\tAUX\tx\t_
2\tto\tto\tPRON\tx\t_
3\tzvláštne\tzvláštny\tADJ\tx\t_
4\ta\ta\tCCONJ\tx\t_
5\tpodíde\tpodísť\tVERB\tx\t_
6\tk\tk\tADP\tx\t_
7\tdomu\tdom\tNOUN\tx\t_
8\t.\t.\tPUNCT\tx\t_

# sent_id = 2
# text = Ísť krásneho muža hrad.
1\tÍsť\tísť\tVERB\tx\t_
2\tkrásneho\tkrásny\tADJ\tx\t_
3\tmuža\tmuž\tNOUN\tx\t_
4\thrad\thrad\tNOUN\tx\t_
5\t.\t.\tPUNCT\tx\t_

"""


def sents(tmp_path):
    p = tmp_path / "t.conllu"
    p.write_text(CONLLU, encoding="utf-8")
    return P.parse_conllu([p])


def test_parse_and_matchers(tmp_path):
    s = sents(tmp_path)
    assert len(s) == 2 and s[0]["toks"][2]["lemma"] == "zvláštny"
    m = P.mine(s)
    assert any(k[0] == "krásneho" for k in m["P1"])
    assert any(k[0] == "zvláštne" and k[2] == "ADJ" and k[1] == "hard" for k in m["P2"])
    assert any(k[0] == "podíde" for k in m["P3"])
    assert any(k[0] == "hrad" and k[1] == "voiceless" for k in m["P7"])
    assert any(k[0] == "k" and k[1] == "voiced" and k[2] == "domu" for k in m["P9"])


def test_classify():
    assert P.classify("SOFT", "hard", 6, "zvláštne", "zvláštňe")[0] == "chain-contradicts"
    assert P.classify("SOFT", "soft", 6, "zvláštne", "zvláštňe")[0] == "chain-agrees"
    assert P.classify("SOFT", "hard", 2, "ten", "ten")[0] == "chain-silent"
    assert P.classify("SOFT", "hard", 2, "krásneho", "krásnèho")[0] in ("chain-agrees", "chain-silent")
    assert P.classify("VOICE", "voiceless", 3, "hrad", "hrat")[0] == "chain-agrees"


def test_census_with_fake_chain(tmp_path):
    s = sents(tmp_path)
    cards = [c for c in P.load_cards() if c["id"] in ("P2", "P7")]
    res = P.census(s, cards, chain=lambda t: t.replace("zvláštne", "zvláštňe"))
    row = {r["card"]: r for r in res["summary"]}
    assert row["P2"]["contradicts_pct"] == 100.0
    assert row["P7"]["silent_pct"] == 100.0
