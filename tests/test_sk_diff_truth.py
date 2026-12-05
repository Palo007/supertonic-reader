"""tools/sk_diff truth/labels/loan: no model, no audio, tiny fixture tables."""
import pytest

from tools.sk_diff import labels, loan, postrules, truth

VOCAB = {"<pad>": 0, "a": 1, "j": 2, "w": 3, "ts": 4, "t": 5, "u": 6, "n": 7, "e": 8, "l": 9, "c": 10}


def T(**kw):
    kw.setdefault("e_fn", lambda w: ["x"])        # an E answer that cannot align = E does not vote
    return truth.Truth(**kw)


def site(r, cls):
    return next(s for s in r["sites"] if s["class"] == cls)


def test_strict_ids_raises_before_normalize_and_passes_after():
    with pytest.raises(labels.UnknownLabel) as e:
        labels.strict_ids(["a", "i̯"], VOCAB)
    assert "i̯" in str(e.value)
    assert labels.strict_ids(labels.normalize(["a", "i̯"]), VOCAB) == [1, 2]
    assert labels.normalize(["u̯", "ˈ", "."]) == ["w"]


def test_tie_bar_affricate_is_one_label():
    assert labels.normalize(["t͡s"]) == ["ts"]
    assert labels.normalize(labels.tokenize_ipa("ˈt͡sa")) == ["ts", "a"]
    assert labels.normalize(["d͡z"]) == ["d", "z"]


def test_wikipron_plus_kaikki_is_one_family():
    wikipron = {"tunel": [["t", "u", "n", "e", "l"]]}
    kaikki = {"tunel": [["t", "u", "n", "e", "l"]]}
    r = T(w=truth.merge_w(wikipron, kaikki)).expected("tunel")
    s = site(r, "SOFT")
    assert s["families"] == ["W"] and s["status"] == "hold-ear"


def test_r_alone_is_hold_ear_and_r_plus_c_is_auto():
    r = T(user_reported=()).expected("tunika")
    assert r["loan"] and site(r, "SOFT")["families"] == ["R"] and site(r, "SOFT")["status"] == "hold-ear"
    r = T(cz={"tunika": [["t", "u", "n", "i", "k", "a"]]}, user_reported=()).expected("tunika")
    s = site(r, "SOFT")
    assert s["families"] == ["C", "R"] and s["status"] == "auto" and s["agreed"] == "hard"


def test_post_rule_sites_are_tagged_r_and_vtedy_starts_with_f():
    r = T(e_fn=lambda w: ["v", "t", "e", "d", "i"]).expected("vtedy")
    assert r["phones"][0] == "f"
    s = site(r, "VOICE")
    assert "R" in s["families"] and s["values"]["R"] == "f"
    ph, ch = postrules.apply(["o", "d", "f"], None, None)
    assert ch and ch[0].rule == "voice-assim"


def test_form_to_lemma_transfer_is_derived():
    lemma_phones = {"tunel": [["t", "u", "n", "e", "l"]]}
    r = T(w=lemma_phones, lemma={"tunela": "tunel"}, e_fn=lambda w: ["t", "u", "ɲ", "e", "l", "a"]).expected("tunela")
    s = site(r, "SOFT")
    assert s["values"]["W"] == "hard" and "W" in s["derived"]
    # a site outside the common prefix of form and lemma is not transferred
    r = T(w={"tuni": [["t", "u", "n", "i"]]}, lemma={"tune": "tuni"}).expected("tune")
    assert "W" not in site(r, "SOFT")["values"]


def test_loan_score_ordering():
    assert loan.loan_score("tunel", czech_hard=True) > loan.loan_score("deti")
    assert loan.loan_score("tunika") >= loan.THRESHOLD > loan.loan_score("deti")


def test_loan_soft_site_e_abstains_and_consensus_is_hard():
    cz = {"tunika": [["t", "u", "n", "i", "k", "a"]]}
    r = T(e_fn=lambda w: ["t", "u", "ɲ", "i", "k", "a"], cz=cz, user_reported=()).expected("tunika")
    s = site(r, "SOFT")
    assert s["status"] == "auto" and s["agreed"] == "hard" and s["families"] == ["C", "R"]
    assert s["abstained"] == {"E": "soft", "abstained": "loan"} and "E" not in s["values"]
    assert r["phones"] == ["t", "u", "n", "i", "k", "a"]


def test_czech_does_not_vote_before_e():
    # Czech writes de/te/ne hard in native words too, so it cannot tell a loan
    # there: the loan rule alone must wait for the ear (zneužívania is native).
    cz = {"tunel": [["t", "u", "n", "e", "l"]]}
    r = T(e_fn=lambda w: ["t", "u", "ɲ", "e", "l"], cz=cz, user_reported=()).expected("tunel")
    s = site(r, "SOFT")
    assert s["status"] == "hold-ear" and "C" not in s["values"]
    assert s["abstained"]["C"] == "hard"


def test_loan_soft_without_c_stays_hold_ear_and_keeps_e_with_alt():
    r = T(e_fn=lambda w: ["t", "u", "ɲ", "i", "k", "a"], user_reported=()).expected("tunika")
    s = site(r, "SOFT")
    assert s["status"] == "hold-ear" and s["alt"] == ["hard"] and r["phones"][2] == "ɲ"


def test_native_word_e_soft_r_hard_is_conflict():
    r = T(e_fn=lambda w: ["p", "o", "ɟ", "i", "d", "e"]).expected("podide")
    s = next(x for x in r["sites"] if x["class"] == "SOFT" and x["letters"] == "di")
    assert not r["loan"] and s["status"] == "conflict" and s["values"] == {"E": "soft", "R": "hard"}
    assert s["alt"] == ["hard"] and r["phones"][2] == "ɟ"


def test_user_reported_loan_votes_hard_native_does_not():
    r = T(e_fn=lambda w: ["t", "u", "ɲ", "i", "k", "a"], user_reported={"tunika"}).expected("tunika")
    s = site(r, "SOFT")
    assert s["status"] == "auto" and s["families"] == ["R", "U"] and s["agreed"] == "hard"
    r = T(e_fn=lambda w: ["d", "e", "t", "i"], user_reported={"deti"}).expected("deti")
    assert all("U" not in x["values"] for x in r["sites"])


def test_prefix_lemma_fallback_marked_and_not_for_exact_entries():
    w = {"podísť": [["p", "o", "d", "iː", "s", "c"]]}
    r = T(w=w, e_fn=lambda x: ["p", "o", "d", "iː", "d", "e"]).expected("podíde")
    s = next(x for x in r["sites"] if x["class"] == "SOFT" and x["letters"] == "dí")
    assert s["values"]["W"] == "hard" and s["derived_kind"]["W"] == "derived-prefix"
    w["podíde"] = [["p", "o", "d", "iː", "d", "e"]]
    r = T(w=w, e_fn=lambda x: ["p", "o", "d", "iː", "d", "e"]).expected("podíde")
    assert all(k != "derived-prefix" for x in r["sites"] for k in x["derived_kind"].values())


# ---------------------------------------------------------------- family L
def L(phones, loan=False):
    return {"phones": phones, "loan": loan, "notes": "", "annotator": "test", "date": "2026-01-01"}


def test_l_alone_is_hold_ear():
    r = T(llm={"tunel": L("t u n e l")}, user_reported=()).expected("tunel")
    s = site(r, "SOFT")
    assert s["families"] == ["L"] and s["status"] == "hold-ear" and s["agreed"] == "hard"
    assert r["l"]["vote"] is True and s["dissent"] == []


def test_l_plus_w_is_auto_against_e_dissent_and_consensus_uses_it():
    w = {"tunel": [["t", "u", "n", "e", "l"]]}
    r = T(w=w, llm={"tunel": L("t u n e l")}, e_fn=lambda x: ["t", "u", "ɲ", "e", "l"],
          user_reported=()).expected("tunel")
    s = site(r, "SOFT")
    assert s["status"] == "auto" and s["agreed"] == "hard" and s["dissent"] == ["E"]
    assert s["families"] == ["E", "L", "W"] and r["phones"] == ["t", "u", "n", "e", "l"]


def test_l_plus_r_is_not_auto_d13():
    # D13: R + L never make a site auto (podide: E soft vs L/R hard stays a conflict, no loan decision from L)
    r = T(llm={"podide": L("p o d i d e")}, e_fn=lambda x: ["p", "o", "ɟ", "i", "d", "e"]).expected("podide")
    s = next(x for x in r["sites"] if x["class"] == "SOFT" and x["letters"] == "di")
    assert s["status"] != "auto" and set(s["families"]) >= {"L", "R"}
    # L + R with no E at all: still hold-ear, not auto
    r = T(llm={"podide": L("p o d i d e")}).expected("podide")
    s = next(x for x in r["sites"] if x["class"] == "SOFT" and x["letters"] == "di")
    assert set(s["families"]) == {"L", "R"} and s["status"] == "hold-ear"


def test_l_plus_w_with_r_is_auto_d13():
    w = {"teroristov": [["t", "e", "r", "o", "r", "i", "s", "t", "o", "w"]]}
    r = T(w=w, llm={"teroristov": L("t e r o r i s t o w", loan=True)}).expected("teroristov")
    s = next(x for x in r["sites"] if x["class"] == "SOFT" and x["letters"] == "te")
    assert "W" in s["families"] and "L" in s["families"] and s["status"] == "auto" and s["agreed"] == "hard"


def test_l_loan_flag_makes_e_abstain_but_creates_no_loan_decision():
    r = T(e_fn=lambda x: ["d", "e", "t", "i"], user_reported=(), llm={"deti": L("d e t i", loan=True)}).expected("deti")
    assert r["loan"] is False and not any("R" in s["values"] for s in r["sites"])
    s = site(r, "SOFT")
    assert "abstained" in s and "E" not in s["values"] and s["status"] == "hold-ear"


def test_l_against_w_is_conflict():
    w = {"tunel": [["t", "u", "n", "e", "l"]]}
    r = T(w=w, llm={"tunel": L("t u ɲ e l")}, user_reported=()).expected("tunel")
    s = site(r, "SOFT")
    assert s["status"] == "conflict" and s["agreed"] is None and s["values"] == {"W": "hard", "L": "soft"}


def test_l_never_takes_back_an_auto_site():
    cz = {"tunika": [["t", "u", "n", "i", "k", "a"]]}
    r = T(e_fn=lambda x: ["t", "u", "ɲ", "i", "k", "a"], cz=cz, user_reported=(),
          llm={"tunika": L("t u ɲ i k a", loan=True)}).expected("tunika")
    s = site(r, "SOFT")
    assert s["status"] == "auto" and s["agreed"] == "hard" and s["dissent"] == ["L"]


def test_l_loan_false_does_not_override_the_detector():
    r = T(e_fn=lambda x: ["t", "u", "n", "i", "k", "a"], user_reported=(),
          llm={"tunika": L("t u ɲ i k a", loan=False)}).expected("tunika")
    s = site(r, "SOFT")
    assert s["values"]["L"] == "soft" and s["status"] != "auto"


def test_l_with_unusable_phones_casts_no_vote_and_records_why():
    r = T(llm={"tunel": L("t u x")}, user_reported=()).expected("tunel")     # does not align with the letters
    assert r["l"]["vote"] is False and r["l"]["reason"] == "no-align" and "L" not in site(r, "SOFT")["values"]
    r = T(llm={"tunel": L("t u n ɬ l")}, vocab=VOCAB, user_reported=()).expected("tunel")   # label outside the alphabet
    assert r["l"]["vote"] is False and r["l"]["reason"].startswith("unknown-label")
    r = T(llm={"tunel": {"loan": False}}, user_reported=()).expected("tunel")
    assert r["l"]["vote"] is False and r["l"]["reason"] == "no-phones"


def test_annotate_pending_lists_open_words_without_a_vote(tmp_path):
    from tools.sk_diff import annotate
    tr = T(e_fn=lambda x: ["t", "u", "ɲ", "i", "k", "a"], user_reported=())
    votes = {"words": {}, "skipped": {}}
    items = annotate.pending(["tunika"], tr, votes)
    assert [i["word"] for i in items] == ["tunika"]
    assert "tunika" in annotate.render_request(items) and '"phones"' in annotate.render_request(items)
    assert annotate.pending(["tunika"], tr, {"words": {}, "skipped": {"tunika": "ambiguous"}}) == []
    tr = T(e_fn=lambda x: ["t", "u", "ɲ", "i", "k", "a"], user_reported=(), llm={"tunika": L("t u n i k a", True)})
    assert annotate.pending(["tunika"], tr, {"words": {"tunika": L("t u n i k a", True)}, "skipped": {}}) == []


def test_annotate_add_validates_and_merges_on_a_copy(tmp_path):
    import json
    from tools.sk_diff import annotate
    votes = tmp_path / "votes.json"
    votes.write_text(json.dumps({"version": 1, "note": "n", "words": {}, "skipped": {"x": "y"}}), encoding="utf-8")
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps(VOCAB), encoding="utf-8")
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"words": {"tunel": L("t u n e l")}}), encoding="utf-8")
    assert annotate.main(["--add", str(good), "--votes", str(votes), "--vocab", str(vocab)]) == 0
    doc = json.loads(votes.read_text(encoding="utf-8"))
    assert doc["words"]["tunel"]["phones"] == "t u n e l" and doc["skipped"] == {"x": "y"}
    # an unknown label rejects the file and writes nothing
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"words": {"tunel": L("t u n ɬ l"), "ule": L("u l e")}}), encoding="utf-8")
    before = votes.read_text(encoding="utf-8")
    assert annotate.main(["--add", str(bad), "--votes", str(votes), "--vocab", str(vocab), "--replace"]) == 2
    assert votes.read_text(encoding="utf-8") == before
    # letters that do not align are rejected too; an existing vote is kept without --replace
    bad.write_text(json.dumps({"words": {"tunel": L("t u e")}}), encoding="utf-8")
    assert annotate.main(["--add", str(bad), "--votes", str(votes), "--vocab", str(vocab)]) == 2
    again = tmp_path / "again.json"
    again.write_text(json.dumps({"tunel": L("t u n e l")}), encoding="utf-8")
    assert annotate.main(["--add", str(again), "--votes", str(votes), "--vocab", str(vocab)]) == 0
    assert json.loads(votes.read_text(encoding="utf-8"))["words"] == doc["words"]


def test_gold_statuses_never_leave_auto_with_family_l():
    """Regression on the real gold words: every site that was auto before L is still auto."""
    import json
    from pathlib import Path
    gold_file = Path(truth.ROOT) / "docs" / "evidence" / "sk-diff-truth-gold.json"
    kaikki = (truth.SRC / "kaikki.org-dictionary-Slovak.jsonl").exists() or (truth.CACHE / "kaikki_ipa.json").exists()
    if not gold_file.exists() or not (truth.SRC / "slk_latn_broad.tsv").exists() or not kaikki:
        pytest.skip("real truth data not available")
    from tools.sk_diff.gold import GOLD
    before = {(r["word"], s["class"], s["span"][0]): s["status"]
              for r in json.loads(gold_file.read_text(encoding="utf-8")) for s in r["sites"]}
    t = truth.Truth.default()
    after = {(w, s["class"], s["span"][0]): s["status"] for w in GOLD for s in t.expected(w)["sites"]}
    lost = [k for k, v in before.items() if v == "auto" and after.get(k) != "auto"]
    assert not lost, lost


def test_derived_suffix_w_vote_lets_l_settle_a_prefixed_word():
    w = {"vtedy": [["f", "t", "e", "d", "i"]]}
    e = lambda x: ["o", "t", "f", "c", "e", "d", "i"]       # noqa: E731  espeak softens the t
    r = T(w=w, e_fn=e, user_reported=(), llm={"odvtedy": L("o t f t e d i")}).expected("odvtedy")
    s = next(x for x in r["sites"] if x["class"] == "SOFT" and x["letters"] == "te")
    assert s["values"]["W"] == "hard" and s["derived_kind"]["W"] == "derived-suffix"
    assert s["status"] == "auto" and s["agreed"] == "hard" and s["dissent"] == ["E"]
    r = T(w=w, e_fn=e, user_reported=()).expected("odvtedy")          # without L: W alone, E dissents
    assert next(x for x in r["sites"] if x["letters"] == "te")["status"] == "conflict"
    # an exact entry is never overridden, and a short rest is not derived
    r = T(w={**w, "odvtedy": [["o", "t", "f", "c", "e", "d", "i"]]}, e_fn=e, user_reported=()).expected("odvtedy")
    assert "derived-suffix" not in [k for x in r["sites"] for k in x["derived_kind"].values()]


def test_annotator_allow_list_ignores_foreign_votes_with_a_warning(tmp_path):
    import json
    f = tmp_path / "votes.json"
    good = {**L("t e x n i k i", loan=True), "annotator": "orch"}
    bad = {**L("t e x n i k i", loan=True), "annotator": "implementer"}
    f.write_text(json.dumps({"accepted_annotators": ["orch"], "words": {"techniky": bad, "tunel": good}}),
                 encoding="utf-8")
    with pytest.warns(UserWarning, match="techniky"):
        got = truth.load_llm_votes(f)
    assert list(got) == ["tunel"]
    f.write_text(json.dumps({"words": {"tunel": good}}), encoding="utf-8")        # no list: nothing accepted
    with pytest.warns(UserWarning):
        assert truth.load_llm_votes(f) == {}


def test_real_votes_file_has_allow_list_and_rejects_techniky():
    import json
    d = json.loads(truth.LLM_VOTES.read_text(encoding="utf-8"))
    assert d["accepted_annotators"] == ["claude-fable-5-2"] and "techniky" not in d["words"]
    assert "D13" in d["rejected"]["techniky"]["reason"]
    assert all(e["annotator"] in d["accepted_annotators"] for e in d["words"].values())


# ---------------------------------------------------------------- D15 lemma inheritance
def _tunel_truth(**kw):
    w = {"tunel": [["t", "u", "n", "e", "l"]]}
    return T(w=w, llm={"tunel": L("t u n e l", loan=True)}, lemma={"tunely": "tunel"}, user_reported=(),
             e_fn=lambda x: ["t", "u", "ɲ", "e", "l", "i"] if x == "tuneli" else (
                 ["t", "u", "ɲ", "e", "l"] if x == "tunel" else ["x"]), **kw)


def test_inheritance_stem_internal_site_is_inherited_by_form():
    t = _tunel_truth(forms={"tuneli": ["tunel"]})
    assert site(t.expected("tunel"), "SOFT")["status"] == "auto"
    r = t.expected("tuneli")
    s = site(r, "SOFT")
    assert s["letters"] == "ne" and s["status"] == "auto" and s["agreed"] == "hard" and "I" in s["families"]
    assert s["derived_kind"]["I"] == "lemma-D15:tunel"
    # not inherited when the form's own families contradict it (a W soft vote)
    t = _tunel_truth(forms={"tuneli": ["tunel"]})
    t.w["tuneli"] = [["t", "u", "ɲ", "e", "l", "i"]]
    s = site(t.expected("tuneli"), "SOFT")
    assert s["agreed"] != "hard" and "I" not in s["families"]   # E+W soft settle it themselves


def test_inheritance_never_for_stem_final_consonant_plus_ending_vowel():
    w = {"student": [["s", "t", "u", "d", "e", "n", "t"]]}
    t = T(w=w, lemma={"studenti": "student"}, user_reported=(), forms={"studenti": ["student"]},
          llm={"student": L("s t u d e n t", loan=True)},
          e_fn=lambda x: ["s", "t", "u", "d", "e", "n", "c", "i"] if x == "studenti" else ["x"])
    r = t.expected("studenti")
    last = next(s for s in r["sites"] if s["class"] == "SOFT" and s["letters"] == "ti")
    assert "I" not in last["families"] and last["status"] != "auto"
