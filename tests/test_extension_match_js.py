"""The text matching behind the in-page highlight, run under node.

`extension/match.js` is pure string code, so it runs here with no browser.
Each case is a fault that made the highlight miss a sentence or a word:
a short word found inside a longer one, a sentence dragged to a later copy of
its first word, and a number the speech spells differently from the page.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
MATCH = HERE / "extension" / "match.js"

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")

HARNESS = r"""
const M = require(process.argv[1]);
const c = JSON.parse(process.argv[2]);
let out;
if (c.op === "findWord") out = M.findWord(c.text, c.word, c.from || 0);
else if (c.op === "segments") {
  let cursor = 0; out = [];
  c.spoken.forEach((s, i) => {
    const f = M.locateSegment(c.text, s, (c.display || [])[i], cursor);
    out.push(f ? c.text.slice(f.start, f.end) : null);
    if (f) cursor = f.end;
  });
} else if (c.op === "align") {
  const spans = M.alignWords(c.text, c.start, c.end, c.words);
  out = spans.map(s => s ? c.text.slice(s.start, s.end) : null);
}
process.stdout.write(JSON.stringify(out));
"""


def run(case: dict):
    done = subprocess.run(["node", "-e", HARNESS, str(MATCH), json.dumps(case)],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@requires_node
def test_a_short_word_is_not_found_inside_a_longer_one():
    assert run({"op": "findWord", "text": "banana band a", "word": "a"}) == 12
    assert run({"op": "findWord", "text": "banana", "word": "a"}) == -1


@requires_node
def test_a_punctuated_word_still_matches_on_its_own_edges():
    assert run({"op": "findWord", "text": "say hello, world", "word": "hello,"}) == 4


@requires_node
def test_a_sentence_is_not_dragged_to_a_later_copy_of_its_first_word():
    text = "The cat sat. " + "x " * 400 + "The dog ran."
    got = run({"op": "segments", "text": text,
               "spoken": ["The cat sat.", "The dog ran."]})
    assert got == ["The cat sat.", "The dog ran."]


@requires_node
def test_a_missing_sentence_does_not_break_the_ones_after_it():
    text = "One is here. Three is here too."
    got = run({"op": "segments", "text": text,
               "spoken": ["One is here.", "Two is not on the page at all.",
                          "Three is here too."]})
    assert got == ["One is here.", None, "Three is here too."]


@requires_node
def test_a_number_read_as_words_still_lands_on_the_sentence():
    text = "Stalo sa to 24. marca v Bratislave. Potom odisli."
    got = run({"op": "segments", "text": text,
               "spoken": ["Stalo sa to dvadsiateho štvrtého marca v Bratislave.",
                          "Potom odisli."],
               "display": ["Stalo sa to 24. marca v Bratislave.", "Potom odisli."]})
    assert got == ["Stalo sa to 24. marca v Bratislave.", "Potom odisli."]


@requires_node
def test_every_spoken_word_gets_a_place_even_when_the_page_spells_it_differently():
    text = "Stalo sa to 24. marca v Bratislave."
    words = "Stalo sa to dvadsiateho štvrtého marca v Bratislave.".split()
    got = run({"op": "align", "text": text, "start": 0, "end": len(text),
               "words": words})
    assert None not in got
    assert got[0] == "Stalo" and got[-1] == "Bratislave."
    assert got[3] == "24." and got[4] == "24."      # both spoken words sit on the digit
    assert got[5] == "marca"


@requires_node
def test_aligned_words_never_run_backwards():
    text = "It was the best of times, it was the worst of times."
    words = text.split()
    got = run({"op": "align", "text": text, "start": 0, "end": len(text),
               "words": words})
    assert got == words


@requires_node
def test_a_number_filler_word_does_not_pin_to_a_later_page_twin():
    text = "Begun July 1, 2026, spiked on July 24 and 25 to 16,000 requests."
    words = ("July one two thousand and twenty-six spiked on July "
             "twenty-four and twenty-five to sixteen thousand requests").split()
    got = run({"op": "align", "text": text, "start": 0, "end": len(text),
               "words": words})
    assert got[0] == "July"
    assert got[1] == "1,"
    assert got[4] in ("1,", "2026,")           # the filler "and" stays near 2026
    assert got[5] in ("2026,", "spiked")
    assert got[6] == "spiked" and got[7] == "on" and got[8] == "July"
    assert got[9] == "24"                      # twenty-four
    assert got[10] == "and"                    # the real "and"
    assert got[-1] == "requests."


def _align(text, spoken):
    words = spoken.split()
    got = run({"op": "align", "text": text, "start": 0, "end": len(text),
               "words": words})
    return words, got


@requires_node
def test_dropped_citations_do_not_stop_later_words_from_pinning():
    text = "The study [1] [2] [3] found that cats sleep a lot."
    words, got = _align(text, "The study found that cats sleep a lot")
    assert got == ["The", "study", "found", "that", "cats", "sleep", "a", "lot."]


@requires_node
def test_three_dropped_urls_still_repin_immediately():
    text = "See a.com b.com c.com then go home now."
    words, got = _align(text, "See then go home now")
    assert got == ["See", "then", "go", "home", "now."]


@requires_node
def test_a_filler_and_inside_a_year_stays_near_the_year():
    text = "Up from July 24 and 25, 2026, to 16,000 requests and more."
    words, got = _align(text, "Up from July twenty-four and twenty-five, two thousand "
                              "and twenty-six, to sixteen thousand requests and more")
    assert got[4] == "and"                      # the real "and" after 24
    assert got[8] in ("25,", "2026,")           # the filler "and" inside the year
    assert got[9] in ("2026,", "to")
    assert got[-3:] == ["requests", "and", "more."]


@requires_node
def test_a_number_without_filler_still_maps_normally():
    text = "She bought 3 apples today."
    words, got = _align(text, "She bought three apples today")
    assert got == ["She", "bought", "3", "apples", "today."]
