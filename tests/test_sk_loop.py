"""The listening loop's pure parts: truth, spellings, the CTC score, the fix file.

No model and no engine here - those need the 318 MB judge and a GPU/CPU render.
Every file the tests write lives in tmp_path; the real data/ is never touched.
"""
import json

import numpy as np
import pytest

import slovak
from tools.sk_loop import judge as J
from tools.sk_loop import loop as L
from tools.sk_loop import truth as T


def test_slots_find_consonants_before_front_vowels():
    assert T.slots("deti") == [(0, "d"), (2, "t")]
    assert T.slots("tým") == [(0, "t")]
    assert T.slots("hrad") == []
    assert T.slots("ďakujem") == []          # before a, not a slot


def test_truth_reads_wikipron():
    assert T.truth("deti") == [True, True]
    assert T.truth("teraz") == [False]      # pronoun stem: hard
    assert T.truth("ešte") == [True]


def test_spellings_ask_for_the_wanted_sound():
    # hard wanted before i -> y
    assert "ty" in L.spellings("ti", "ti", [False], [0])
    # soft wanted -> the hacek letter
    assert L.spellings("teraz", "teraz", [True], [0])[0] == "ťeraz"
    # hard wanted before e -> several tries, never the unchanged word
    tries = L.spellings("ťen", "ťen", [False], [0])
    assert "ten" in tries and "ťen" not in tries


def test_spellings_keep_indices_with_two_wrong_slots():
    out = L.spellings("dedi", "dedi", [False, False], [0, 1])
    assert all(len(s) >= 4 for s in out)
    assert any(s.endswith("dy") for s in out)


class _Fake(J.Judge):
    def __init__(self):                      # no model: only ctc() is used
        self.blank = 0


def test_ctc_prefers_the_sequence_the_frames_show():
    # frames: blank, token1, token1, blank, token2
    lp = np.full((5, 3), np.log(0.01))
    for t, k in enumerate([0, 1, 1, 0, 2]):
        lp[t, k] = np.log(0.98)
    j = _Fake()
    assert j.ctc(lp, [1, 2]) > j.ctc(lp, [2, 1])
    assert j.ctc(lp, [1, 2]) > j.ctc(lp, [1, 1])


def test_engine_fixes_swap_whole_words_and_keep_capitals(tmp_path, monkeypatch):
    monkeypatch.setattr(slovak, "_FIXES_DIR", tmp_path)
    monkeypatch.setattr(slovak, "_fixes", {})
    (tmp_path / "sk_fixes.test.json").write_text(json.dumps(
        {"words": {"tím": {"from": "ťím", "say": "tým"}}}), encoding="utf-8")
    assert slovak.engine_fixes("Ťím a ťímy, ťím.", "test") == "Tým a ťímy, tým."
    assert slovak.engine_fixes("ťím", "other") == "ťím"   # other engine: no file


@pytest.mark.parametrize("bad", ["", "{", '{"words": [1]}'])
def test_engine_fixes_survive_a_bad_file(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(slovak, "_FIXES_DIR", tmp_path)
    monkeypatch.setattr(slovak, "_fixes", {})
    (tmp_path / "sk_fixes.test.json").write_text(bad, encoding="utf-8")
    assert slovak.engine_fixes("ťím", "test") == "ťím"


def test_every_fix_matches_what_soften_writes():
    """engine_fixes looks up soften()'s output; a row keyed on an older fix never fires
    (temer was keyed on "tèmer" and desiatej on the unsoftened "desiatej")."""
    import json
    from pathlib import Path
    import slovak
    path = Path(__file__).resolve().parents[1] / "data" / "sk_fixes.supertonic.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["words"]
    stale = {w: r["from"] for w, r in rows.items() if r["from"].lower() != slovak.soften(w).lower()}
    assert not stale
