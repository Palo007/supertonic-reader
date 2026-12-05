from tools.sk_diff import pos

def _sent(sid, rows):
    out = [f"# sent_id = {sid}"]
    for n, (f, u, feats) in enumerate(rows, 1):
        out.append("\t".join([str(n), f, f.lower(), u, "_", feats, "0", "dep", "_", "_"]))
    return "\n".join(out) + "\n\n"

def _corpus(tmp_path, n=400):
    txt = ""
    for k in range(n):
        txt += _sent(f"s{k}a", [("To", "PRON", "_"), ("je", "AUX", "_"), ("krásne", "ADJ", "Case=Nom"), ("mesto", "NOUN", "Case=Nom|Gender=Neut|Number=Sing"), (".", "PUNCT", "_")])
        txt += _sent(f"s{k}b", [("Spieva", "VERB", "_"), ("krásne", "ADV", "_"), (".", "PUNCT", "_")])
    p = tmp_path / "t.conllu"
    p.write_text(txt, encoding="utf-8")
    return p

def test_is_ambiguous():
    assert pos.is_ambiguous("zvláštne") and pos.is_ambiguous("správne") and pos.is_ambiguous("krásne")
    assert not pos.is_ambiguous("rýchlo") and not pos.is_ambiguous("nové")

def test_read_and_label(tmp_path):
    s = pos.read_conllu(_corpus(tmp_path, 2))
    assert len(s) == 4
    assert [pos.label_of(t) for t in s[0][1]] == [None, None, "ADJ", None, None]
    assert pos.label_of(s[1][1][1]) == "ADV"

def test_fit_decide_abstain(tmp_path):
    sents = pos.read_conllu(_corpus(tmp_path))
    m = pos.fit(sents, min_feat=1, prune=0.0)
    assert m["hi"] is not None and m["lo"] is not None
    assert pos.decide(["To", "je", "krásne", "mesto", "."], 2, m)[0] == "ADJ"
    assert pos.decide(["Spieva", "krásne", "."], 1, m)[0] == "ADV"
    # form never a feature: unseen form gets the same p
    a = pos.prob_adj(["Spieva", "krásne", "."], 1, m)
    b = pos.prob_adj(["Spieva", "xyzzne", "."], 1, m)
    assert abs(a - b) < 1e-12

def test_deterministic(tmp_path):
    sents = pos.read_conllu(_corpus(tmp_path))
    assert pos.fit(sents, min_feat=1) == pos.fit(sents, min_feat=1)
