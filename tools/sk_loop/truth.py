"""What each t/d/n before e/i/y *should* sound like, per word.

Truth comes from WikiPron's broad Slovak transcriptions (data/sources/
slk_latn_broad.tsv, source S1), which a human wrote from Wiktionary - not
from espeak, which is the thing under suspicion. Letters and phones are
lined up by counting, the same discipline `slovak.py` uses: the t/d letters
of a word (voicing merges them - final `d` is said `t`) against its t/d/c/ɟ
phones, and n/ň against n/ɲ/ŋ. When the counts differ nothing is guessed and
the word has no truth.

A "slot" is one consonant letter that stands before e é i í y ý. It is the
only place Slovak spelling leaves hard/soft open, and the only place the
judge is asked about.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIKIPRON = ROOT / "data" / "sources" / "slk_latn_broad.tsv"
FREQ = ROOT / "data" / "sources" / "sk_freq_2018.txt"
S2 = ROOT / "data" / "sources" / "sk_ipa_marks.json"   # capital T/D/N = said hard

FRONT_LETTERS = set("eéiíyý")
CLASS = {  # letter -> (class, base)
    "t": ("td", "t"), "ť": ("td", "t"), "d": ("td", "d"), "ď": ("td", "d"),
    "n": ("n", "n"), "ň": ("n", "n"),
}
CLASS_PHONES = {"td": {"t", "d", "c", "ɟ"}, "n": {"n", "ɲ", "ŋ"}}
SOFT_PHONES = {"c", "ɟ", "ɲ"}


def slots(word: str) -> list[tuple[int, str]]:
    """(letter index, base) for every t/ť/d/ď/n/ň before a front vowel letter."""
    low = word.lower()
    return [(i, CLASS[ch][1]) for i, ch in enumerate(low[:-1])
            if ch in CLASS and low[i + 1] in FRONT_LETTERS]


@lru_cache(maxsize=1)
def lexicon() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in WIKIPRON.read_text(encoding="utf-8").splitlines():
        w, _, ipa = line.partition("\t")
        if ipa:
            out.setdefault(w.lower(), ipa.split())
    return out


def truth(word: str) -> list[bool] | None:
    """Soft (True) / hard (False) for each slot of `word`, or None when unknown."""
    ipa = lexicon().get(word.lower())
    if ipa is None:
        return None
    low = word.lower()
    answer = {}
    for cls, phones in CLASS_PHONES.items():
        letters = [i for i, ch in enumerate(low) if CLASS.get(ch, ("",))[0] == cls]
        said = [p for p in ipa if p in phones]
        if len(letters) != len(said):
            if any(CLASS[low[i]][0] == cls for i, _ in slots(word)):
                return None                     # a slot we cannot line up
            continue
        answer.update({i: p in SOFT_PHONES for i, p in zip(letters, said)})
    return [answer[i] for i, _ in slots(word)]


@lru_cache(maxsize=1)
def frequency() -> dict[str, int]:
    out = {}
    with FREQ.open(encoding="utf-8") as f:
        for line in f:
            w, _, n = line.rstrip().rpartition(" ")
            if w and n.isdigit():
                out.setdefault(w.lower(), int(n))
    return out


def candidates(limit: int | None = None) -> list[str]:
    """WikiPron words with at least one slot and a known truth, most frequent first."""
    freq = frequency()
    words = [w for w in lexicon() if w.isalpha() and slots(w) and truth(w) is not None]
    words.sort(key=lambda w: -freq.get(w, 0))
    return words[:limit] if limit else words


@lru_cache(maxsize=1)
def _s2() -> dict[str, str]:
    import json
    try:
        rows = json.loads(S2.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {w.lower(): r["respell"] for w, r in rows.items()
            if isinstance(r, dict) and isinstance(r.get("respell"), str)}


def s2_hard(word: str) -> list[bool] | None:
    """Per slot: does S2 (Wiktionary respell marks) write it hard? None = word absent.

    S2 marks only the hard letters, with a capital, so it can confirm a hard
    slot and says nothing about a soft one.
    """
    r = _s2().get(word.lower())
    if r is None or len(r) != len(word):
        return None
    return [r[i] in "TDN" for i, _ in slots(word)]


def intended(spoken: str, word: str) -> list[bool]:
    """What the app's own letters ask for at each slot: a hacek means soft.

    Plain t/d/n before e/i is what `soften()` leaves when espeak or the hard
    lists say hard, so it counts as hard; y/ý is hard by spelling.
    """
    return [spoken[i] in "ťďňŤĎŇ" for i, _ in slots(word)]


def vote(word: str, spoken: str, want: list[bool]) -> str:
    """May the loop act on `want`? "agree" / "s2" = yes, "held" = a human decides.

    Two independent sources have to say the same, as in build_sk_data.py:
    WikiPron plus either the app's own rules (espeak + hard lists) or, for a
    hard slot, S2. One source alone is how `krásne` would have been broken -
    WikiPron writes it hard, every Slovak speaker says krásňe.
    """
    if intended(spoken, word) == want:
        return "agree"
    s2 = s2_hard(word)
    if s2 is not None and all(s2[k] for k, w in enumerate(want) if not w) \
            and all(not s2[k] for k, w in enumerate(want) if w):
        return "s2"
    return "held"
