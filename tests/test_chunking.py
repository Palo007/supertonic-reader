"""Clause-aware chunking: no mid-sentence / mid-word cuts.

Covers the shared `_cut_point` helper, the jobs giant-sentence path in
`split_segments`, and the player path in `split_for_playback`.
"""

import re

from jobs import MAX_SEGMENT_CHARS, _cut_point, split_segments
from app import PLAY_SEGMENT_MAX, split_for_playback


def test_comma_near_limit_cuts_after_the_comma():
    head = "slovo " * 40          # 240 chars, no punctuation
    text = head + "presne tu, " + "dalsie slovo " * 30
    parts = split_for_playback(text)
    assert parts[0].endswith("tu,")
    assert len(parts[0]) <= PLAY_SEGMENT_MAX
    assert not parts[1].startswith((",", ";", ":"))


def test_comma_less_sentence_cuts_on_word_boundary():
    text = " ".join(f"slovo{i}" for i in range(120))
    parts = split_for_playback(text)
    words = text.split()
    assert all(p == p.strip() and p for p in parts)
    for p in parts:                          # no word is ever divided
        assert all(w in words for w in p.split())
    rejoined = " ".join(" ".join(parts).split())
    assert rejoined == " ".join(text.split())


def test_jobs_giant_sentence_has_no_word_fragments():
    text = " ".join(f"slovo{i}," if i % 7 == 0 else f"slovo{i}"
                     for i in range(400))
    parts = split_segments("x\n\n" + "y " * (MAX_SEGMENT_CHARS) + "\n\n" + text)
    giant = " ".join(text.split())
    words = set(giant.split())
    for p in parts:
        assert p and p == p.strip()
        assert p[0] not in ",;:–—"
        for w in p.split():                # every token is a whole input word
            assert w in words or w in {"x"} or w == "y"


def test_cut_point_prefers_clause_boundary_over_space():
    s = "aa bb cc, dd ee ff " * 20
    cut = _cut_point(s, 80)
    assert s[cut - 1] == "," or s[cut] == " " or s[cut - 1] == " "
    # a comma inside the last two thirds of the budget wins over a later space
    s2 = "xx " * 30 + ", " + "yy " * 30
    cut2 = _cut_point(s2, 100)
    assert s2[cut2 - 1] == ","


def test_short_text_segments_unchanged_snapshot():
    text = ("Prva veta je tu. Druha veta sleduje.\n\n"
            "Treti odsek zacina. A konci tu.")
    # short pieces glue forward (min-glue), but never across a paragraph break
    assert split_for_playback(text) == [
        "Prva veta je tu. Druha veta sleduje.",
        "Treti odsek zacina. A konci tu.",
    ]
    assert split_segments(text) == [text.strip()]


# The naive splitter cut on every ".", so `napr. takto` and `3. osoba` became
# two segments and a date lost its middle. No assertion above encoded that
# behaviour, so nothing needed changing here -- these guard the fix instead.

def test_abbreviation_does_not_end_a_playback_segment():
    text = ("Prva veta je napr. takto napisana a je dost dlha na to, aby sa "
            "neprilepila dopredu. Druha veta uz zacina inde a tiez je dlha.")
    parts = split_for_playback(text)
    assert not any(p.endswith("napr.") for p in parts)
    assert any("napr. takto" in p for p in parts)


def test_date_and_ordinal_stay_in_one_job_segment():
    text = "Bolo to 4. 9. 2026 a bola to 3. osoba v poradi."
    assert split_segments(text) == [text]
