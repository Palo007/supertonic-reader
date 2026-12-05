"""Supertonic-only Slovak quality: locks over what `slovak.soften()` writes.

Supertonic reads letters and nothing else, so its Slovak quality equals the
letters `soften()` writes. This file pins that output: a corpus golden test
(todo 2), a stem-vs-must-soften collision guard (todo 2, grown in todo 3),
and -- appended by later todos -- letter validity (todo 4), soften guards
(todo 5), sentence locks (todo 6), the before-e limit lock (todo 7) and the
router path (todo 8).

No audio is compared here by design (slow, GPU/model-sensitive), and this
file never loads the ONNX model -- `SupertonicEngine.validate_text` builds a
session, so todo 4's live-charset test stays behind `SUPERTONIC_LIVE=1`.
"""

import json
import os
import random
from pathlib import Path
from unicodedata import normalize

import numpy as np
import pytest

import app as app_module
import audio_cache
import slovak
from detect_lang import _strip_diacritics
from engines import Synth, Voice

HERE = Path(__file__).parent
GOLDEN_PATH = HERE / "test_sk_supertonic.golden.json"
SAMPLE_PATH = HERE / "test_sk_supertonic.sample.txt"
AUDIT_PATH = HERE.parent / "data" / "sk_hard_words.audit.json"
SEED_PATH = HERE.parent / "data" / "sk_hard_words.json"
WORDS_PATH = HERE.parent / "data" / "words" / "sk.txt"

#: Fixed seed for the 500-word sample. The sample list itself is committed
#: beside this file, so a run never re-rolls; the seed only lets a reader
#: reproduce the list from `data/words/sk.txt`.
SAMPLE_SEED = 20260905
SAMPLE_N = 500

#: One example form per shipped `hard_suffixes` entry. A suffix only knows
#: its ending, so the example is a real paradigm word whose stripped form
#: ends with it (`mlad\xe9ho` -> `mladeho` ends with `deho`); `neho`/`nemu`
#: stand alone as words, matching `tests/test_sk_layer.py::test_hard_endings`.
SUFFIX_EXAMPLES = {
    "deho": "mlad\xe9ho", "demu": "mlad\xe9mu",
    "leho": "bieleho", "lemu": "biel\xe9mu",
    "neho": "neho", "nemu": "nemu",
    "teho": "piateho", "temu": "piatemu",
    "dej": "hnedej", "nej": "zelenej", "tej": "istej",
}

#: Hand-picked readable cases; the full corpus lives in the golden JSON.
#: Values were probed from live `soften()` on this machine, never assumed.
IN_FILE_CASES = [
    # Native words: espeak-ng softens, nothing overrules.
    ("deti", "\u010fe\u0165i"),
    ("nikam", "\u0148ikam"),
    ("divadlo", "\u010fivadlo"),
    ("de\u0148", "\u010fe\u0148"),
    ("ticho", "\u0165icho"),
    # Loan words: a `hard_stems` entry keeps them hard end to end and
    # rewrites soft-looking `i` to `y` so Supertonic reads them hard too.
    ("satelitoch", "satelytoch"),
    ("kognit\u00edvny", "kognyt\u00fdvny"),
    ("kognit\u00edvnemu", "kognyt\u00fdvnemu"),
    ("telef\u00f3n", "telef\u00f3n"),
    ("hotel", "hotel"),
    ("motel", "motel"),
    # The diphthong guard: `i` before a vowel is never rewritten.
    ("in\u017einier", "in\u017einier"),
    # Grammatical endings that are always hard (`hard_suffixes`).
    ("danej", "danej"),
    ("zelenej", "zelenej"),
    ("istej", "istej"),
    ("piatej", "piatej"),
    ("mlad\xe9ho", "mlad\xe9ho"),
    ("mlad\xe9mu", "mlad\xe9mu"),
    ("bieleho", "bieleho"),
    ("piatemu", "piatemu"),
    ("neho", "neho"),
    ("nemu", "nemu"),
    # Roots that merely end like an ending: the ear said soft, `soft_words`
    # keeps the ending rule off them.
    ("menej", "me\u0148ej"),
    ("najmenej", "najme\u0148ej"),
    ("panej", "pa\u0148ej"),
    ("Matej", "Matej"),
    ("zlodej", "zlo\u010fej"),
    # Genuine disagreements espeak-ng wins by default: neither side overruled.
    ("olej", "olej"),
    # Mixed words: soft start, hard ending, both survive.
    ("nede\u013enej", "\u0148e\u010fe\u013enej"),
    ("hnedej", "h\u0148edej"),
    # Numeral compounds: the hard block sits inside, not at the front.
    ("tis\u00edcjeden", "\u0165is\u00edcjeden"),
    ("stojeden\u00e1sty", "stojeden\u00e1sty"),
    # Case is preserved through the rewrite.
    # `Tim` is hard now - see the note in MUST_SOFTEN above.
    ("Tím", "Tým"),
    # Shipped stems on ordinary words.
    ("delta", "delta"),
    ("meteor", "meteor"),
    ("tendencia", "tendencia"),
    ("kandid\u00e1t", "kandyd\u00e1t"),
    ("demokratick\u00fd", "demokratyck\u00fd"),
    # Numeral inventory and its lookalikes.
    ("jeden", "jeden"),
    ("jedenie", "je\u010fe\u0148ie"),
    ("dev\u00e4tn\u00e1s\u0165", "\u010fev\u00e4tn\u00e1s\u0165"),
    ("stodola", "stodola"),
    # A loan word espeak-ng itself reads soft: no stem claims it.
    ("pozit\u00edvny", "pozit\u00edvny"),
]

#: Words whose `soften()` output must stay soft. A shipped stem capturing one
#: of these is a wrong stem, not a wrong word. Seeded from two places:
#: (1) the `no_question` bucket of `.omo/evidence/sk-supertonic-triage.json`
#: that genuinely soften (the rest -- `eug\xe9nia`, `kristianiz\xe1cia`,
#: `radi\xe1tora`, `r\xe1diu`, `skrut\xednium`, `svastiku`, `tigri\u0148a` --
#: are loan words a shipped stem correctly hardens, or leaves byte-identical
#: through the diphthong guard, so they are not must-soften);
#: (2) the native control words of `tests/test_slovak.py` and
#: `tests/test_sk_layer.py::test_words_that_must_still_soften`.
#: Todo 3 grew this list to 32, seeded from three named sources (no second
#: list): (a) the triage `no_question` must-soften words above;
#: (b) `tests/test_slovak.py::test_control_words_still_soften`
#: (`tím`, `nikto`, `dedina` -- `letieť` excluded: `soften()` leaves it
#: byte-identical, so it cannot prove a stem wrong);
#: (c) `tests/test_sk_layer.py` natives and roots (`jedenie`, `devätnásť`
#: from the numeral-lookalike test; `menej`, `najmenej`, `panej` from the
#: root-that-ends-like-an-ending test; `nedeľnej`, `hnedej`, `dennej`,
#: `studenej`, `jedinej` from the positional-suffix tests; `tisícjeden`
#: from the numeral-compound test). Every value below was probed from live
#: `soften()` on this machine, never assumed.
MUST_SOFTEN = {
    "darm\u0161t\xe1tium": "darm\u0161t\xe1\u0165ium",
    "dubnium": "dub\u0148ium",
    "hegem\u00f3nia": "hegem\u00f3\u0148ia",
    "kvadri\xe9nium": "kvadri\xe9\u0148ium",
    "mel\xe1nia": "mel\xe1\u0148ia",
    "pal\xe1dium": "pal\xe1\u010fium",
    "prom\xe9tium": "prom\xe9\u0165ium",
    "rut\xe9nium": "rut\xe9\u0148ium",
    "r\xe9nium": "r\xe9\u0148ium",
    "r\xf3dium": "r\xf3\u010fium",
    "sid\xf3nia": "sid\xf3\u0148ia",
    "sofoni\xe1\u0161": "sofo\u0148i\xe1\u0161",
    "deti": "\u010fe\u0165i",
    "nikam": "\u0148ikam",
    "divadlo": "\u010fivadlo",
    "de\u0148": "\u010fe\u0148",
    "ticho": "\u0165icho",
    "zlodej": "zlo\u010fej",
    # `tím` was here, from source (b), and it was wrong. It is the loan
    # word this list's own siblings exist for - "team", hard - and it read
    # soft only because espeak-ng softens it and no lexicon on disk has the
    # word at all. The ear verdict in `data/sk_ear_verdicts.json` settles
    # it, and it is pinned in `tests/test_slovak.py` with the other hard
    # loan words now.
    "nikto": "ňikto",
    "dedina": "ďeďina",
    "jedenie": "jeďeňie",
    "devätnásť": "ďevätnásť",
    "menej": "meňej",
    "najmenej": "najmeňej",
    "panej": "paňej",
    "nedeľnej": "ňeďeľnej",
    "hnedej": "hňedej",
    "tisícjeden": "ťisícjeden",
    "dennej": "ďennej",
    "studenej": "stuďenej",
    "jedinej": "jeďinej",
}


def _norm(word: str) -> str:
    """The form stem matching runs on: lowercased, diacritics stripped."""
    return _strip_diacritics(word.lower())


def _has_espeak() -> bool:
    return slovak._get_backend() is not None


needs_espeak = pytest.mark.skipif(not _has_espeak(),
                                  reason="espeak-ng is not installed")


@pytest.fixture(autouse=True)
def _clear_cache():
    slovak._cache.clear()
    yield
    slovak._cache.clear()
    slovak._hard_loaded = False


def _live_stems() -> tuple:
    """Shipped stems as the module holds them (normalised), read live.

    Live module state -- not the file -- so an in-memory stem injection
    (the `nika` failure proof) is visible here without touching data.
    """
    slovak._load_hard_words()
    return slovak._hard_stems


def _with_extra_stem(monkeypatch, stem: str):
    """Inject a temporary stem in memory (failure proofs; data file untouched)."""
    slovak._load_hard_words()
    monkeypatch.setattr(slovak, "_hard_stems",
                        slovak._hard_stems + (_norm(stem),))
    slovak._cache.clear()


def _data_corpus_words() -> list:
    """Corpus part (i): every word named in the data files.

    `held_for_the_ear` keys verbatim; one example form per shipped
    `hard_stems` entry (the audit `from` form, or the stem itself for the
    ear-kept stems the audit records without one); one example form per
    shipped `hard_suffixes` entry (`SUFFIX_EXAMPLES`); `soft_words`; the
    numeral inventory; and every word the audit names (`kept_by_ear`,
    `refused_by_ear`, rejected `word`s, both endings counter-example lists).
    Order is file order, deduplicated.
    """
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    out = []
    out += list(audit["held_for_the_ear"].keys())
    for stem in data["hard_stems"]:
        info = audit["stems"].get(stem)
        out.append(info["from"][0] if info else stem)
    for suffix in data["hard_suffixes"]:
        out.append(SUFFIX_EXAMPLES[suffix])
    out += list(data["soft_words"])
    # Every whole-word entry, verbatim. They are words and not prefixes, so
    # there is no "example form" to pick - the entry IS the form. `dido`,
    # `diva`, `idey`, `niel`, `nika` and `šnek` reached the corpus through
    # `rejected` before they could ship, and this is where they live now.
    out += list(data.get("hard_words", []))
    out += list(data["numeral_blocks"]["hard_words"])
    out += list(data["numeral_blocks"]["prefixes"])
    out += list(audit["kept_by_ear"])
    out += list(audit["refused_by_ear"].keys())
    out += [v["word"] for v in audit["rejected"].values()]
    for v in audit["endings_held_for_the_ear"].values():
        out += v.get("counter_examples", [])
    for v in audit["endings_shipped"].values():
        out += v.get("counter_examples", [])
    return list(dict.fromkeys(out))


def _load_sample() -> list:
    """Corpus part (ii): the pinned 500-word sample, never re-rolled."""
    return [l for l in SAMPLE_PATH.read_text(encoding="utf-8").splitlines()
            if l]


def _corpus_words() -> list:
    """The full golden corpus: data words, then the pinned sample."""
    return list(dict.fromkeys(_data_corpus_words() + _load_sample()))


def _soften_many(entries: list, chunk: int = 64) -> dict:
    """`soften()` output per entry, batched so espeak-ng is called per chunk.

    Tokenisation is per word, so one joined call per chunk answers each
    entry exactly as a lone call would (proven in the generator run).
    """
    assert not any("\n" in e for e in entries)
    out = {}
    for i in range(0, len(entries), chunk):
        part = entries[i:i + chunk]
        got = slovak.soften("\n".join(part)).split("\n")
        assert len(got) == len(part)
        out.update(zip(part, got))
    return out


# --------------------------------------------------------------------------
# todo 2: corpus golden
# --------------------------------------------------------------------------

def test_sample_is_pinned():
    """The committed sample is exactly the fixed-seed draw, forever.

    It has 500 `_WORD_RE`-clean words (no digits/punctuation) and matches
    what `random.Random(SAMPLE_SEED).sample` draws from `data/words/sk.txt`,
    so a re-roll would fail here instead of silently shifting the corpus.
    """
    sample = _load_sample()
    assert len(sample) == SAMPLE_N
    assert len(set(sample)) == SAMPLE_N
    assert all(slovak._WORD_RE.fullmatch(w) for w in sample)
    lines = WORDS_PATH.read_text(encoding="utf-8").splitlines()
    clean = list(dict.fromkeys(
        l for l in (x.strip() for x in lines) if l and slovak._WORD_RE.fullmatch(l)))
    assert sample == random.Random(SAMPLE_SEED).sample(clean, SAMPLE_N)


@needs_espeak
def test_in_file_cases():
    """~40 readable cases; the full corpus diff lives in `test_corpus_golden`."""
    for word, want in IN_FILE_CASES:
        assert slovak.soften(word) == want, word


@needs_espeak
def test_corpus_golden():
    """Pinned-corpus diff against the generated golden JSON.

    The corpus is every word named in `data/sk_hard_words.json` plus
    `data/sk_hard_words.audit.json` (one example form per shipped stem)
    with the pinned 500-word sample after it. Expectations were probed
    from live `soften()` on this machine; the failure names the first
    differing word. A data rebuild that adds words fails here until the
    golden is regenerated -- that is the point.
    """
    corpus = _corpus_words()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["expected"]
    missing = [w for w in corpus if w not in golden]
    assert not missing, f"{len(missing)} corpus words lack golden output, first: {missing[0]!r}"
    stale = [w for w in golden if w not in corpus]
    assert not stale, f"{len(stale)} golden entries left the corpus, first: {stale[0]!r}"
    got = _soften_many(corpus)
    diffs = [(w, golden[w], got[w]) for w in corpus if got[w] != golden[w]]
    assert not diffs, (
        f"{len(diffs)} soften() outputs changed, "
        f"first: {diffs[0][0]!r} golden={diffs[0][1]!r} now={diffs[0][2]!r}"
    )


@needs_espeak
def test_no_shipped_stem_captures_a_must_soften_word():
    """Any stem collision with a native-must-soften word fails, naming the pair.

    `nika` is the word that proved this guard: shipping it would have
    hardened `nikam`, which is native and properly soft. Each listed word
    is also asserted to genuinely soften, so the list cannot silently rot
    into words no stem could ever capture.
    """
    for word, want in MUST_SOFTEN.items():
        assert slovak.soften(word) == want, word
        assert want != word, f"{word!r} no longer softens; not a must-soften word"
    stems = _live_stems()
    bad = [(s, w) for w in MUST_SOFTEN for s in stems if _norm(w).startswith(s)]
    assert not bad, (
        "shipped stem captures must-soften word: "
        + ", ".join(f"stem {s!r} captures {w!r}" for s, w in bad)
    )
    # The same guard for the whole-word list, which needs its own because
    # the match is different. `nika` is the pair that proves both matter:
    # as a stem it captured `nikam` and was refused, and as a whole word it
    # ships and must not come near it.
    slovak._load_hard_words()
    clash = sorted(set(slovak._hard_exact) & {_norm(w) for w in MUST_SOFTEN})
    assert not clash, f"whole-word entry is a must-soften word: {clash}"


@needs_espeak
def test_soft_words_shadowing_is_hygiene_only():
    """Stems shadowed by `soft_words` are reported, never failed.

    `_hard_match` consults `soft_words` before `hard_stems`, so a stem
    that prefixes a `soft_words` entry cannot change behaviour -- that
    overlap is dead weight to trim, not a wrong stem. This test prints
    each shadowed pair as redundant and pins the precedence that makes
    it harmless (`_hard_match` answers `(False, None)` there); it has
    no failing assert on the overlap itself.
    """
    data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    stems = list(_live_stems())
    shadowed = [(s, w) for w in sorted(data["soft_words"])
                for s in stems if _norm(w).startswith(s)]
    if shadowed:
        print("redundant hard_stems shadowed by soft_words (hygiene only): "
              + ", ".join(f"stem {s!r} shadowed by {w!r}" for s, w in shadowed))
    else:
        print("no hard_stems entry is shadowed by soft_words")
    for _, word in shadowed:
        assert slovak._hard_match(word) == (False, None), word


# --------------------------------------------------------------------------
# todo 4: letter validity -- softened output must stay sayable by Supertonic
# --------------------------------------------------------------------------

#: What Supertonic can say, as inclusive ranges probed from live
#: `SupertonicEngine.validate_text` (`engines/supertonic.py:214`) on
#: 2026-09-05: every character the real `UnicodeProcessor.validate_text`
#: accepts, over U+0020-U+024F, U+0300-U+036F, U+0370-U+03FF, U+1000-U+11FF,
#: U+1E00-U+1EFF, U+2000-U+206F, U+20A0-U+20CF, U+3040-U+30FF and
#: U+3130-U+318F (1058 accepted, kept verbatim -- including the C1 controls
#: and kana/jamo blocks the model happens to take). The check NFKD-folds
#: before comparing, so precomposed `ť ď ň ľ ý` validate through their
#: base letter + combining mark. Read without loading the ONNX model
#: (only the shipped `unicode_indexer.json` the check itself reads);
#: `test_copied_charset_matches_live` re-reads this through a live engine,
#: so the copy cannot rot silently.
_SUPERTONIC_SAYABLE_RANGES = (
    (0x0020, 0x007E), (0x0084, 0x0085), (0x0087, 0x0087), (0x0089, 0x0089),
    (0x008B, 0x008B), (0x0091, 0x0091), (0x0096, 0x0097), (0x009A, 0x009A),
    (0x009F, 0x00A3), (0x00A5, 0x00AB), (0x00AE, 0x00CF), (0x00D1, 0x0137),
    (0x0139, 0x0148), (0x014B, 0x0165), (0x0167, 0x017F), (0x01A0, 0x01A1),
    (0x01AF, 0x01B0), (0x01C4, 0x01DC), (0x01DE, 0x01E3), (0x01E6, 0x01ED),
    (0x01EF, 0x01F5), (0x01F8, 0x01FF), (0x0218, 0x021B), (0x021E, 0x021F),
    (0x0226, 0x0233), (0x0300, 0x0304), (0x0306, 0x030C), (0x0313, 0x0314),
    (0x031B, 0x031B), (0x0323, 0x0323), (0x0326, 0x0328), (0x0340, 0x0344),
    (0x037E, 0x037E), (0x0384, 0x038A), (0x038C, 0x038C), (0x038E, 0x03A1),
    (0x03A3, 0x03CE), (0x03D0, 0x03D6), (0x03F0, 0x03F2), (0x03F4, 0x03F5),
    (0x03F9, 0x03F9), (0x1100, 0x1112), (0x1160, 0x1175), (0x119E, 0x119E),
    (0x11A8, 0x11C2), (0x1E02, 0x1E05), (0x1E08, 0x1E0D), (0x1E10, 0x1E11),
    (0x1E14, 0x1E17), (0x1E1C, 0x1E29), (0x1E2E, 0x1E33), (0x1E36, 0x1E39),
    (0x1E3E, 0x1E47), (0x1E4C, 0x1E5D), (0x1E60, 0x1E6D), (0x1E78, 0x1E93),
    (0x1E97, 0x1E99), (0x1E9B, 0x1E9B), (0x1EA0, 0x1EF9), (0x2000, 0x200B),
    (0x200E, 0x200E), (0x2010, 0x2015), (0x2018, 0x2019), (0x201C, 0x201D),
    (0x2020, 0x2020), (0x2022, 0x2022), (0x2024, 0x2029), (0x202B, 0x202B),
    (0x202F, 0x202F), (0x203B, 0x203C), (0x2044, 0x2044), (0x2047, 0x2049),
    (0x205F, 0x205F), (0x20A8, 0x20A9), (0x20AC, 0x20AC), (0x20B9, 0x20B9),
    (0x3041, 0x3090), (0x3092, 0x3094), (0x3099, 0x309F), (0x30A1, 0x30F0),
    (0x30F2, 0x30F8), (0x30FA, 0x30FC), (0x30FF, 0x30FF), (0x3131, 0x313F),
    (0x3141, 0x3143), (0x3145, 0x3164), (0x318D, 0x318D),
)


def _sayable_chars() -> frozenset:
    """The copied charset, expanded from `_SUPERTONIC_SAYABLE_RANGES`."""
    return frozenset(
        chr(code)
        for start, end in _SUPERTONIC_SAYABLE_RANGES
        for code in range(start, end + 1)
    )


_SUPERTONIC_SAYABLE = _sayable_chars()


def _sayable_text(text: str) -> list:
    """Characters of `text` the model would still see, per its own pipeline.

    Mirrors `UnicodeProcessor._preprocess_text`'s first step (the NFKD
    fold): what `validate_text` compares against the charset is the fold,
    not the precomposed letters `soften()` writes.
    """
    return list(normalize("NFKD", text))


def test_softened_output_stays_sayable():
    """Every `soften()` output character is in the copied Supertonic charset.

    Covers the golden expected values plus the in-file readable cases, so a
    future `soften()` change that emits a letter no Supertonic voice can say
    fails here naming it. Never loads the model -- the charset is the copied
    constant above.
    """
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["expected"]
    outputs = list(golden.values())
    outputs += [want for _, want in IN_FILE_CASES]
    outputs += list(MUST_SOFTEN.values())
    bad = [(out, ch) for out in outputs for ch in _sayable_text(out)
           if ch not in _SUPERTONIC_SAYABLE]
    assert not bad, (
        "soften() output no Supertonic voice can say: "
        + ", ".join(f"{out!r} holds {ch!r} (U+{ord(ch):04X})"
                    for out, ch in bad[:5])
    )


@pytest.mark.slow
def test_copied_charset_matches_live():
    """The copied charset still matches what a live engine accepts.

    Skipped unless `SUPERTONIC_LIVE=1` is set -- it loads the ONNX model
    (~20 s class), so a marker alone is not enough (`pytest.ini` sets no
    `addopts`; a plain `pytest -q` must never pay that). Fails naming the
    dropped characters if the copy drifted.
    """
    if os.environ.get("SUPERTONIC_LIVE") != "1":
        pytest.skip("live model check: set SUPERTONIC_LIVE=1 to run")
    from engines.supertonic import SupertonicEngine

    engine = SupertonicEngine()
    ok, unsupported = engine.validate_text("".join(sorted(_SUPERTONIC_SAYABLE)))
    assert ok, (
        "copied Supertonic charset drifted; re-probe and update "
        f"_SUPERTONIC_SAYABLE_RANGES, dropped: {unsupported!r}"
    )


@needs_espeak
def test_emoji_passes_through_untouched():
    """An emoji-bearing string is never rewritten into voice text.

    `soften()` only rewrites word letters; emoji survives byte-identical, so
    a pasted chat message cannot turn into a spoken-up emoji name. (The model
    itself strips emoji downstream; this locks that `soften()` never beats
    it to the punch by respelling one.)
    """
    word_out = slovak.soften("deti")
    assert word_out != "deti"  # the fixture genuinely softens here
    assert slovak.soften("deti 😀") == word_out + " 😀"
    assert slovak.soften("😀") == "😀"


# --------------------------------------------------------------------------
# todo 5: guards -- idempotence, case, digits/punctuation, diphthong sweep
# --------------------------------------------------------------------------

#: Words where `i` stands before a vowel (`ie ia iu` diphthongs): the `i` is
#: part of the vowel, never a softening marker, so `_harden_word` must return
#: them byte-identical (its `_VOWELS_AFTER_I` guard, `slovak.py:301-337`) and
#: `soften()` must never write them `y`-shaped. Compiled from
#: `data/words/sk.txt` (the A-Z WORDS vocabulary -- still the right file for
#: mining candidates, per todo 0): every entry holds one of `tie` / `die` /
#: `nie` / `lie` -- each ends in a vowel, so the guard always applies -- plus
#: `in\u017einier`, the word that named the failure mode. All 12 are in the
#: vocab file, and every expected output was probed from live `soften()` on
#: this machine, never assumed.
DIPHTHONG_WORDS = {
    'in\u017einier': 'in\u017einier',
    'nie': '\u0148ie',
    'nie\u010do': '\u0148ie\u010do',
    'niekto': '\u0148iekto',
    'niekde': '\u0148iek\u010fe',
    'diev\u010da': '\u010fiev\u010da',
    'dielo': '\u010fielo',
    'tie\u0148': '\u0165ie\u0148',
    'liek': 'liek',
    'lie\u010di\u0165': 'lie\u010di\u0165',
    'klient': 'klient',
    'audiencia': 'audiencia',
}

#: Capital variants keep the case of the letter they replace
#: (`T\xedm` comes back `T\xedm`-shaped, in title case and in full caps).
#: Every expected output probed from live `soften()` on this machine.
CAPITAL_CASES = [
    # `T\u00edm` is a hard loan word; see the note in MUST_SOFTEN above.
    ('T\u00edm', 'T\u00fdm'),
    ('TIM', 'TYM'),
    ('Deti', '\u010ee\u0165i'),
    ('DETI', '\u010eE\u0164I'),
    ('Nikto', '\u0147ikto'),
    ('TICHO', '\u0164ICHO'),
]

#: Strings with nothing to rewrite. `soften()` tokenises per word and passes
#: everything else through, so these come back byte-identical -- without ever
#: reaching espeak-ng, which is why `test_digits_and_punctuation_*` needs no
#: `needs_espeak` marker.
DIGIT_PUNCT_CASES = [
    "1234", "4. 9. 2026", "...", "?!",
    "a1b2", "COVID19", "   ", "-",
]


@needs_espeak
def test_soften_is_idempotent():
    """`soften(soften(x)) == soften(x)` over the fixtures and the corpus.

    Fixtures are every `MUST_SOFTEN` word, every `DIPHTHONG_WORDS` word, the
    capital cases, the digit/punctuation cases and two mixed sentences.
    Corpus words join them except the hard-stem-rewritten ones: probed
    2026-09-05, 20 of the 89 rewritten corpus words change on a second pass
    (e.g. 'demilitarizova\u0165' -> 'demilytarizova\u0165' ->
    '\u010femilytarizova\u0165'), because the `y`-rewrite breaks the stem
    match on re-entry (stem `demilitar`, output `demilytar...`), so the second
    pass takes the espeak path and softens leftover consonants. Production
    never re-softens its own output -- one pass before the engine -- and
    product code is frozen by this plan, so the guard pins idempotence where
    the pipeline guarantees it and names the exception instead of asserting
    a falsehood.
    """
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["expected"]
    slovak._load_hard_words()
    corpus = [w for w in golden
              if not (slovak._hard_match(w) == (True, None) and golden[w] != w)]
    fixtures = (list(MUST_SOFTEN) + list(DIPHTHONG_WORDS)
                + [w for w, _ in CAPITAL_CASES] + DIGIT_PUNCT_CASES
                + ['deti, t\xedm!', 'Deti, 4. 9. 2026!'])
    entries = list(dict.fromkeys(corpus + fixtures))
    once = _soften_many(entries)
    twice = _soften_many(list(dict.fromkeys(once.values())))
    bad = [w for w in entries if twice[once[w]] != once[w]]
    assert not bad, (
        "soften() is not idempotent for "
        + ", ".join(f"{w!r}: {once[w]!r} -> {twice[once[w]]!r}"
                    for w in bad[:5])
    )


@needs_espeak
def test_capitals_keep_their_case():
    """Softened capitals keep the case (`T\xedm` comes back shaped alike).

    The soft letter takes the case of the plain one it replaces, in title
    case and in full caps alike. Probed live; `tests/test_slovak.py` pins
    `T\xedm` alone, this locks the whole shape family.
    """
    for word, want in CAPITAL_CASES:
        assert slovak.soften(word) == want, word


def test_digits_and_punctuation_byte_identical():
    """Strings with no word letters come back byte-identical.

    Needs no espeak-ng: with no `_WORD_RE` word to look up, `soften()`
    returns its input untouched. A pasted date, code or version string can
    therefore never gain a soft consonant.
    """
    for text in DIGIT_PUNCT_CASES:
        assert slovak.soften(text) == text, repr(text)


@needs_espeak
def test_mixed_sentence_keeps_digits_and_punctuation():
    """Words soften inside a sentence; digits and punctuation do not move."""
    assert slovak.soften('deti, t\u00edm!') == '\u010fe\u0165i, t\u00fdm!'
    assert slovak.soften('Deti, 4. 9. 2026!') == '\u010ee\u0165i, 4. 9. 2026!'


@needs_espeak
def test_diphthong_i_before_vowel_never_rewritten():
    """Diphthong words are never given the hard `y` rewrite.

    `_harden_word` answers each word byte-identical (the `_VOWELS_AFTER_I`
    guard: `i` before a vowel is part of the vowel, not a softening marker),
    and `soften()` returns the probed output -- which for `liek`,
    `lie\u010di\u0165`, `klient` and `audiencia` is the word itself. Without
    the guard the bare swap rewrites e.g. `nie\u010do` to `nye\u010do`-shaped
    and `liek` to `lyek`-shaped (probed 2026-09-05), so this test is the
    guard's pin.
    """
    for word, want in DIPHTHONG_WORDS.items():
        assert slovak._harden_word(word) == word, word
        assert slovak.soften(word) == want, word


@needs_espeak
def test_inzinier_never_becomes_inzinyer():
    """`in\u017einier` must never come back `in\u017einyer`-shaped.

    The dedicated failure-proof node: without the diphthong guard the bare
    swap writes `in\u017einyer`, destroying the `ie` diphthong. Both lanes
    are pinned -- the guard itself and the end-to-end `soften()` output.
    """
    word = 'in\u017einier'
    broken = 'in\u017einyer'
    assert slovak._harden_word(word) == word
    assert slovak.soften(word) == word
    assert slovak.soften(word) != broken


# --------------------------------------------------------------------------
# todo 6: sentence-level regression -- tokenisation/punctuation locks
# --------------------------------------------------------------------------

#: Full-sentence fixtures, each with one must-harden word (a shipped
#: `hard_stems` loan word that must stay hard) and one must-soften word
#: (from `MUST_SOFTEN`). Every expected output was probed from live
#: `soften()` on this machine, never assumed.
SENTENCE_CASES = [
    # Must-harden `telef\u00f3n` (shipped stem) + must-soften `deti`.
    ('Deti videli telef\u00f3n.',
     '\u010ee\u0165i vi\u010feli telef\u00f3n.'),
    # Must-harden `hoteli` (the `hotel` stem covers inflected forms) +
    # must-soften `nikto`.
    ('Nikto nebol v hoteli.',
     '\u0147ikto \u0148ebol v hoteli.'),
    # Must-harden `kognit\u00edvny` (stem plus the hard `y`-rewrite) +
    # must-soften `ticho`.
    ('Kognit\u00edvny pr\u00edstroj ticho be\u017e\u00ed.',
     'Kognyt\u00fdvny pr\u00edstroj \u0165icho be\u017e\u00ed.'),
]


@needs_espeak
def test_sentences_soften_word_by_word():
    """Full sentences come back with each word softened in place.

    `soften()` tokenises per word via `_WORD_RE` (`slovak.py:91`) and
    substitutes each match, so sentence context never changes per-word
    output -- these tests lock that tokenisation/punctuation behaviour,
    not new logic. (Judging a word in a sentence stays an ear rule for
    listening sittings; nothing here replaces it.) The assert covers the
    exact full sentence including punctuation.
    """
    for text, want in SENTENCE_CASES:
        assert slovak.soften(text) == want, repr(text)


@needs_espeak
def test_sentence_output_equals_lone_word_substitution():
    """Sentence output is exactly the lone-word outputs substituted in place.

    The tokenisation pin: rebuilding the sentence from per-word `soften()`
    answers must reproduce the sentence answer byte for byte, proving the
    words never interact. Punctuation, digits and spacing pass through
    untouched.
    """
    for text, _ in SENTENCE_CASES:
        lone = {w: slovak.soften(w)
                for w in slovak._WORD_RE.findall(text)}
        rebuilt = slovak._WORD_RE.sub(lambda m: lone[m.group(0)], text)
        assert slovak.soften(text) == rebuilt, repr(text)


# --------------------------------------------------------------------------
# todo 7: known-limit lock -- before-e cases probed first, then pinned
# --------------------------------------------------------------------------

#: Words with a consonant before `e`. Slovak has no hard-e letter, so a word
#: softened on `ne te de` cannot be repaired by respelling the way `ti ni di
#: li` words can (README "Before e"; the `slovak._soften_word` count-check at
#: `slovak.py:360-391` still runs on these -- the pinned outputs ARE its
#: verdict, not a bypass of it). Every value below was probed from live
#: `soften()` on this machine, never assumed:
#:
#: - `danej` stays `danej`: the `-nej` hard-suffix protection holds the ending
#:   on paper, so the plain `ne` Supertonic then reads soft ("da\u0148ej")
#:   can never be written hard. Unfixable in letters.
#: - `kr\xe1sne` -> `kr\xe1s\u0148e`, `demografia` -> `\u010femografia`,
#:   `tetovanie` -> `\u0165etova\u0148ie`: genuinely soft -- espeak-ng says so
#:   and the count-check agrees, so the soft spelling is correct and stays.
#: - `leto` stays `leto`: espeak-ng never softens `l` before `e` (probed over
#:   30+ `le` words -- `blecha`, `plemeno`, `koleso`, `deleg\xe1cia` all stay
#:   byte-identical), so the before-e limit is `ne`/`te`/`de` only; this entry
#:   locks that no unfixable `le`-case is hiding.
#:
#: do not re-litigate -- Supertonic audio stays soft here by design. If this
#: test ever goes red, the `soften()` output changed shape (espeak-ng version,
#: suffix data, or the count-check moved): re-probe the words on this machine
#: and update the pins; do NOT send the words back for another ear sitting.
E_LIMIT_WORDS = {
    "danej": "danej",
    "kr\xe1sne": "kr\xe1s\u0148e",
    "demografia": "\u010femografia",
    "tetovanie": "\u0165etova\u0148ie",
    "leto": "leto",
}


@needs_espeak
def test_e_limit_is_locked():
    """Before-e outputs are pinned; a shape change means re-probe, not re-listen.

    `danej` pins the known limit itself (plain `danej` in, plain `danej` out
    -- Supertonic still reads it soft, and no respelling can fix that); the
    siblings pin the genuinely-soft (`kr\xe1s\u0148e`,
    `\u010femografia`, `\u0165etova\u0148ie`) and always-hard (`leto`)
    shapes around it. A failure here signals the pipeline moved and the pins
    need re-probing -- never a new ear sitting (see the marker comment above
    `E_LIMIT_WORDS`).
    """
    for word, want in E_LIMIT_WORDS.items():
        assert slovak.soften(word) == want, word


def test_e_limit_marker_comment_present():
    """The do-not-re-litigate marker comment is still in this file.

    Secondary check, needs no espeak-ng: it greps this file's own source for
    the marker, so deleting or rewording the comment above `E_LIMIT_WORDS`
    fails here even though `test_e_limit_is_locked` would still pass.
    """
    src = Path(__file__).read_text(encoding="utf-8")
    assert "do not re-litigate" in src, "marker comment above E_LIMIT_WORDS went missing"
    assert "Supertonic audio stays soft here by design" in src


# --------------------------------------------------------------------------
# todo 8: router -- Supertonic voice takes the soften path, cache keys softened text
# --------------------------------------------------------------------------

@pytest.fixture
def _router_spies(monkeypatch):
    """Run the real `app.synthesize` router with the model call faked.

    `engines.resolve`, the soften/IPA branch (`app.py:280-293`), the speed
    clamp and the cache-key logic all run for real; only the adapter
    `synthesize` (the ONNX model) and the disk cache are replaced. The fake
    cache records the exact text each key was computed from, so a test can
    prove the key is post-soften (`slovak.py:331-335`: "a changed spelling
    here gets a fresh clip automatically").

    The Piper voice is synthetic (`piper:test-sk-voice`,
    `languages=("sk",)`) because `PiperEngine.list_voices()` scans the local
    voices directory -- an install-dependent answer this file must never
    depend on. `voice()` only reads `list_voices()`, and `app_module._piper`
    is the same object the registry resolves through, so stubbing the method
    routes `piper:test-sk-voice` to the REAL Piper adapter with its REAL
    `native_g2p={"sk"}` capabilities. Nothing about the skip is faked.
    """
    delivered = {"supertonic": [], "piper": []}
    keyed_texts = []

    def fake_supertonic_synthesize(text, voice, lang, *, total_steps=None,
                                   speed=1.0, role=app_module.JOB):
        delivered["supertonic"].append(text)
        return Synth(np.zeros(10, dtype="float32"), 0.1, 44100, "CPU")

    def fake_piper_synthesize(text, voice, lang, *, total_steps=None,
                              speed=1.0, role=app_module.JOB):
        delivered["piper"].append(text)
        return Synth(np.zeros(10, dtype="float32"), 0.1, 22050, "CPU (Piper)")

    monkeypatch.setattr(app_module._supertonic, "synthesize",
                        fake_supertonic_synthesize)
    monkeypatch.setattr(app_module._piper, "synthesize",
                        fake_piper_synthesize)
    monkeypatch.setattr(
        app_module._piper, "list_voices",
        lambda: [Voice(id="test-sk-voice", label="test sk voice",
                       languages=("sk",), gender="unknown",
                       sample_rate=22050)],
    )

    class _SpyCache:
        """Always misses, never stores; records what each key was made from."""

        def key_for(self, *args, **kwargs):
            key = audio_cache.key_for(*args, **kwargs)
            keyed_texts.append(args[0])
            return key

        def get(self, key):
            return None

        def put(self, key, wav, rate):
            return None

    monkeypatch.setattr(app_module, "audio_cache", _SpyCache())
    return delivered, keyed_texts


@needs_espeak
def test_router_delivers_softened_text_to_supertonic(_router_spies):
    """`synthesize("kognit\u00edvny", "supertonic:F1", "sk", ...)` hands the
    adapter `kognyt\u00fdvny`-shaped text, and the cache key is made from it.

    Branch facts first, per plan order (`app.py:280-291`): Supertonic
    declares no `native_g2p`, so `lang == "sk"` takes the `soften()` branch,
    and its rate is 44100. The canonical probe hardens through the shipped
    stem without needing espeak-ng, so the delivery assert holds even where
    espeak is thin -- the marker stays anyway, because the path under test
    is the espeak-backed `soften()` lane.
    """
    from engines.supertonic import SupertonicEngine

    delivered, keyed_texts = _router_spies
    assert "sk" not in SupertonicEngine.capabilities.native_g2p
    assert SupertonicEngine.sample_rate == 44100

    raw = "kognit\u00edvny"
    want = slovak.soften(raw)
    assert want == "kognyt\u00fdvny"  # canonical probe, never the raw text
    assert want != raw
    # D16 long-vowel doubling is the last engine_fixes step for supertonic.
    spoken = slovak.engine_fixes(want, "supertonic")
    assert spoken == "kognytýývny"

    app_module.synthesize(raw, "supertonic:F1", "sk", 8, 1.0,
                          role=app_module.JOB)
    assert delivered["supertonic"] == [spoken]

    # Post-soften keying (`slovak.py:331-335`): the router keyed the text it
    # really spoke, and raw vs softened keys differ, so a spelling change
    # can never serve a clip made for another spelling.
    assert keyed_texts == [spoken]
    assert audio_cache.key_for(
        raw, "F1", "sk", 8, 1.0, engine="supertonic",
        version=SupertonicEngine.version,
    ) != audio_cache.key_for(
        spoken, "F1", "sk", 8, 1.0, engine="supertonic",
        version=SupertonicEngine.version,
    )


@needs_espeak
def test_router_piper_voice_skips_softening(_router_spies):
    """A Piper voice is handed the letters as written, never softened text.

    Piper phonemises through espeak-ng itself (`native_g2p={"sk"}`), so the
    router must not "fix" the letters on the way in (`app.py:290`). `deti`
    proves the skip is real: `soften()` WOULD rewrite it
    (`\u010fe\u0165i`-shaped), while the IPA lane returns None for it (no
    hard exception to fix), so a byte-identical delivery can only mean the
    soften path was skipped.
    """
    from engines.piper import PiperEngine

    delivered, keyed_texts = _router_spies
    assert "sk" in PiperEngine.capabilities.native_g2p

    raw = "deti"
    softened = slovak.soften(raw)
    assert softened != raw  # the skip below is meaningful, not vacuous
    assert slovak.to_ipa(raw) is None  # nothing for the IPA lane to do either

    app_module.synthesize(raw, "piper:test-sk-voice", "sk", 8, 1.0,
                          role=app_module.JOB)
    assert delivered["piper"] == [raw]
    assert keyed_texts == [raw]


# --------------------------------------------------------------------------
# known lexical exceptions: wrong in BOTH spellings, so letters cannot fix them
# --------------------------------------------------------------------------

#: `E_LIMIT_WORDS` above is the *structural* limit - a consonant before `e`,
#: which Slovak has no letter for. This is the other kind: ordinary words
#: with an `i` after the consonant, where the swap is available and neither
#: spelling is right anyway.
#:
#: Found in the sitting of 2026-09-19 (`tools/ab_render.py --probe
#: nbefore_i`), six `n`-before-`i` loan words with both controls passing.
#: Four behaved, and `nikel` behaved loudly: WRONG as `nikel`, RIGHT as
#: `nykel`. That pair is the proof that the `y` swap really does harden an
#: `n`, and it is why the 28 shipped words whose fix is an `n` swap are
#: sound - a theory that they were all broken was raised and died here.
#:
#: **It is empty, and the emptying is the finding.** Five words were recorded
#: here as wrong in every spelling, and not one of them was.
#:
#: `lítium` and `nihónium` were the Latin `-ium` hole in the diphthong
#: guard. `nigéria` and `nikózia` were simply heard right by a later
#: sitting whose controls passed and whose word sat in a carrier sentence.
#:
#: `nikotín` was the last and the most instructive. Seven spellings and two
#: rolls had been called wrong - and every one of them had used the SAME
#: carrier, `Cigarety obsahujú ...`, written for the first sitting and never
#: varied. Vary it and the word is right: wrong in `V tabaku je nikotín.`
#: and wrong alone, right in `Je to jed, nikotín.` - in BOTH spellings. It
#: is a prosody effect, so no respelling can address it and none is needed.
#:
#: The rule that leaves behind is worth more than the five words: **vary the
#: carrier sentence before concluding a word is unsayable**, the same way a
#: doubted clip gets a second roll. A word judged in one sentence has been
#: judged once.
WRONG_EITHER_WAY: dict[str, str] = {}


@needs_espeak
@pytest.mark.parametrize("word, said", sorted(WRONG_EITHER_WAY.items()))
def test_a_known_exception_still_says_what_it_said(word, said):
    assert slovak.soften(word) == said


def test_the_list_is_empty_and_says_why():
    """An empty list with no explanation is indistinguishable from an unused
    one, and this one is empty for a reason worth keeping.

    Five words were in it. None of them was a limit of the engine: two were
    a hole in the diphthong guard, two were heard right by a better sitting,
    and the last was right all along in a sentence nobody had tried.
    """
    ear = json.loads(
        (HERE.parent / "data" / "sk_ear_verdicts.json").read_text("utf-8"))
    assert ear["wrong_either_way"] == []
    note = ear["notes"]["wrong_either_way"]
    assert "the emptying is the finding" in note
    assert "carrier" in note.lower(), (
        "the lesson is the carrier sentence, and it has to survive here")
