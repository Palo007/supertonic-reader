"""Row index is not span index: the display/spoken word-map, run by node.

Follows tests/test_rich_text_view_js.py: the REAL `segWordMap` / `setWordMark`
are sliced out of static/index.html and driven with stubbed DOM.

Why this file exists. `P.timings[i][k].w` is a WHITESPACE token of the SPOKEN
text ("Dr.", "twenty-five"); `data-k` numbers the `\\p{L}\\p{N}_` runs of the
DISPLAY text. The two disagree on hyphens, on trailing dots, and on
display-only markdown chrome such as the "1" of an ordered-list marker — one
probe sentence gave 14 display spans against 12 rows. Passing k straight to
data-k lit the wrong word and then parked on the last one, because the old
`Math.min(k, marks.length - 1)` clamp pinned every overflowing k there.

Also pinned here: a FUSED group lights as one. espeak-ng writes clitics as a
single phoneme word ("for the" -> one space-free run), so
`engines/kokoro.py::_phoneme_word_groups` hands those words ONE measured span
and tags them with the additive `g` key — see tests/test_kokoro_word_groups.py
for the producer side. Without the group union the second word of the pair
could never light, because the interval scan in onGlobalTime returns the first
matching row and stops.

The degrade rule is the point of the last two cases: an alignment the walk
cannot reconcile returns null and the caller falls back to the old identity
mapping. It never invents a position (D3: no guessed word times).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
PAGE = HERE / "static" / "index.html"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node is not installed")

_START = "const DISPLAY_WORD_RE"
_END = "function on_word("


def _extract_word_map() -> str:
    html = PAGE.read_text(encoding="utf-8")
    a = html.index(_START)
    b = html.index(_END, a)
    return html[a:b]


_HARNESS = r"""
const lit = new Set();
let MARKS = [];
const marksFor = (n) => Array.from({ length: n }, (_, k) => ({
  dataset: { k: String(k) },
  classList: { toggle: (c, on) => { if (on) lit.add(k); else lit.delete(k); } },
}));
global.document = {
  querySelector: () => ({ querySelectorAll: () => MARKS }),
  querySelectorAll: () => [],
};
const P = { timings: [], displays: [], segs: [] };
global.P = P;

__BLOCK__

const out = {};
const lightsOf = (seg, k, nSpans) => {
  MARKS = marksFor(nSpans); lit.clear(); setWordMark(seg, k);
  return [...lit].sort((x, y) => x - y);
};

// 1. a real Kokoro sentence: rows 7 and 8 are the fused "for the"
P.timings[0] = [
  { w: "A", start: 0.069, end: 0.119 }, { w: "plain", start: 0.169, end: 0.444 },
  { w: "sentence", start: 0.494, end: 1.119 }, { w: "with", start: 1.194, end: 1.344 },
  { w: "several", start: 1.419, end: 1.744 }, { w: "spoken", start: 1.794, end: 2.144 },
  { w: "words", start: 2.194, end: 2.519 },
  { w: "for", start: 2.569, end: 2.719, g: 7 },
  { w: "the", start: 2.569, end: 2.719, g: 7 },
  { w: "reader.", start: 2.769, end: 3.179 },
];
P.displays[0] = "A plain sentence with several spoken words for the reader.";
out.plain_map = segWordMap(0);
out.fused_lights = lightsOf(0, 7, 10);
out.fused_lights_other_row = lightsOf(0, 8, 10);
out.plain_lights = lightsOf(0, 2, 10);

// 2. the drift case: the display splits "twenty-five", the row keeps it whole
P.timings[1] = [
  { w: "Dr.", start: 0, end: 0.3 }, { w: "Smith", start: 0.3, end: 0.6 },
  { w: "paid", start: 0.6, end: 0.9 }, { w: "twenty-five", start: 0.9, end: 1.6 },
  { w: "dollars.", start: 1.6, end: 2.0 },
];
P.displays[1] = "Dr. Smith paid twenty-five dollars.";
out.hyphen_map = segWordMap(1);
out.hyphen_lights = lightsOf(1, 3, 6);
out.after_hyphen_lights = lightsOf(1, 4, 6);

// 3. markdown chrome the spoken text never carried
P.timings[2] = [{ w: "First", start: 0, end: 0.4 },
                { w: "item", start: 0.4, end: 0.8 }];
P.displays[2] = "1. First item";
out.marker_map = segWordMap(2);
out.marker_lights = lightsOf(2, 0, 3);

// 4. unreconcilable -> null, and the caller degrades to the old identity map
P.timings[3] = [{ w: "zzz", start: 0, end: 1 }];
P.displays[3] = "completely different text";
out.unmappable_map = segWordMap(3);
out.unmappable_lights = lightsOf(3, 0, 3);

// 5. seg-only segment (supertonic and every SK segment): no rows, no map
P.timings[4] = [];
P.displays[4] = "anything";
out.segonly_map = segWordMap(4);

// 6. the cache keys on the rows array identity, so a splice rebuilds it
P.timings[5] = [{ w: "one", start: 0, end: 1 }];
P.displays[5] = "one two";
out.cache_before = segWordMap(5);
P.timings[5] = [{ w: "two", start: 0, end: 1 }];   // pipeSplice assigns a NEW array
out.cache_after = segWordMap(5);

// 7. D5 Slovak: the server aligns the SOFTENED form ("deti" heard as "ďeťi")
// but serves the PLAIN token as w, so rows reconcile 1:1 against the plain
// display. A row carrying "ďeťi" would not match and the walk returns null.
P.timings[6] = [
  { w: "deti", start: 0, end: 0.4 }, { w: "sa", start: 0.4, end: 0.6 },
  { w: "hrajú", start: 0.6, end: 1.0 },
];
P.displays[6] = "deti sa hrajú";
out.slovak_map = segWordMap(6);
out.slovak_lights = lightsOf(6, 0, 3);

console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def result(tmp_path_factory) -> dict:
    harness = tmp_path_factory.mktemp("wmap") / "word_map_harness.js"
    harness.write_text(_HARNESS.replace("__BLOCK__", _extract_word_map()),
                       encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness)],
        capture_output=True, text=True, timeout=30, cwd=HERE,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_one_to_one_sentence_maps_straight_through(result):
    assert result["plain_map"] == [[i] for i in range(10)]
    assert result["plain_lights"] == [2]


def test_fused_group_lights_both_words_from_either_row(result):
    # espeak said "for the" as one run, so one measured span covers both and
    # BOTH spans light — whichever of the two rows the interval scan hit.
    assert result["fused_lights"] == [7, 8]
    assert result["fused_lights_other_row"] == [7, 8]


def test_hyphenated_row_covers_both_display_spans(result):
    # 5 rows, 6 display spans: the old k -> data-k path went wrong here and
    # then clamped onto the last span for the rest of the sentence.
    assert result["hyphen_map"] == [[0], [1], [2], [3, 4], [5]]
    assert result["hyphen_lights"] == [3, 4]
    assert result["after_hyphen_lights"] == [5]


def test_display_only_list_marker_is_skipped_never_lit(result):
    assert result["marker_map"] == [[1], [2]]
    assert result["marker_lights"] == [1]


def test_unreconcilable_alignment_degrades_never_guesses(result):
    assert result["unmappable_map"] is None
    assert result["unmappable_lights"] == [0]   # the pre-fix identity mapping


def test_segment_only_has_no_map(result):
    assert result["segonly_map"] is None


def test_cache_follows_the_rows_array_identity(result):
    # pipeSplice writes a NEW array per segment, which is what invalidates it.
    assert result["cache_before"] == [[0]]
    assert result["cache_after"] == [[1]]


def test_slovak_plain_w_maps_one_to_one(result):
    # D5: rows carry the PLAIN token ("deti" — the softened "ďeťi" is
    # aligned server-side, never served) so the walk reconciles 1:1 and a
    # Slovak segment lights the right word instead of degrading to null.
    assert result["slovak_map"] == [[0], [1], [2]]
    assert result["slovak_lights"] == [0]


def test_d5_aligner_hears_soft_page_is_served_plain(monkeypatch):
    """D5 trap pin: align on softened tokens, serve the plain token as `w`.

    RED before the fix: `_supertonic_word_timings` built rows from the
    softened list, so `w` came back "ďeťi" and `segWordMap` returned null.
    """
    np = pytest.importorskip("numpy")
    import app

    monkeypatch.setattr(app.slovak, "soften",
                        lambda t: t.replace("deti", "ďeťi"))
    seen = {}

    def fake_backend(wav, rate, toks, role="job"):
        seen["tokens"] = list(toks)
        return [(0.0, 0.5), (0.5, 1.0)]  # covers the 1 s silence anchor

    monkeypatch.setattr(app, "_run_supertonic_aligner_backend", fake_backend)
    wav = np.zeros(16000, dtype=np.float32)
    rows = app._supertonic_word_timings("deti sa", "F1", "sk",
                                        wav=wav, sample_rate=16000)
    assert seen["tokens"] == ["ďeťi", "sa"]  # the ear's form went to aligner
    assert [r["w"] for r in rows] == ["deti", "sa"]  # the page got plain w


def test_d5_soft_plain_length_mismatch_degrades_to_empty(monkeypatch):
    """D5 QA-failure: forced length mismatch -> [], never a partial map."""
    np = pytest.importorskip("numpy")
    import app

    monkeypatch.setattr(app.slovak, "soften", lambda t: "slovo")
    monkeypatch.setattr(app, "_run_supertonic_aligner_backend",
                        lambda wav, rate, toks: [(0.0, 0.05)])
    wav = np.zeros(16000, dtype=np.float32)
    assert app._supertonic_word_timings("deti sa", "F1", "sk",
                                        wav=wav, sample_rate=16000) == []
