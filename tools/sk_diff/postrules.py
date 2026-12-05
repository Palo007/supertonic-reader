"""Sentence-level phone rules (family R). Pure functions on judge labels.

apply(word, prev, nxt, loan) -> (phones, changes). `prev` / `nxt` are the
neighbouring words' phone lists (None = pause). Each change records the index
of the phone in the INPUT list it concerns, so sites can be tagged R.
"""
from __future__ import annotations

from dataclasses import dataclass

VOICED = {"b": "p", "d": "t", "ɟ": "c", "ɡ": "k", "z": "s", "ʒ": "ʃ", "h": "x", "dʒ": "tʃ"}
VOICELESS = {v: k for k, v in VOICED.items()}
OBSTRUENT = set(VOICED) | set(VOICELESS) | {"ts", "f"}
VOWELS = {"a", "e", "i", "o", "u", "aː", "eː", "iː", "oː", "uː", "au", "eʊ", "ie", "ia", "iu", "uo"}


@dataclass(frozen=True)
class Change:
    index: int          # phone index in the input word list
    rule: str
    before: str
    after: str


def _voiceless(p: str) -> bool:
    return p in VOICELESS or p in ("ts", "f")


def _voiced_obs(p: str) -> bool:
    return p in VOICED


def apply(word: list[str], prev: list[str] | None = None, nxt: list[str] | None = None,
          loan: bool = False) -> tuple[list[str], list[Change]]:
    ph = list(word)
    ch: list[Change] = []

    def setp(i, new, rule):
        if ph[i] != new:
            ch.append(Change(i, rule, ph[i], new))
            ph[i] = new

    n = len(ph)
    after_all = nxt[0] if nxt else None
    # 1. regressive voicing assimilation (clusters + across the boundary), right to left
    for i in range(n - 1, -1, -1):
        p = ph[i]
        follow = ph[i + 1] if i + 1 < n else after_all
        if follow is None or p not in OBSTRUENT or p in ("ts", "f"):
            continue
        if _voiced_obs(follow) and _voiceless(p):
            setp(i, VOICELESS[p], "voice-assim")
        elif _voiceless(follow) and _voiced_obs(p):
            setp(i, VOICED[p], "voice-assim")
    # 2. final devoicing before a pause (before a voiceless onset rule 1 did it)
    if n and nxt is None and _voiced_obs(ph[-1]):
        setp(n - 1, VOICED[ph[-1]], "final-devoicing")
    # 3. v -> f before voiceless; v -> w after a vowel word-finally / before a consonant
    for i, p in enumerate(ph):
        if p != "v":
            continue
        follow = ph[i + 1] if i + 1 < n else after_all
        before = ph[i - 1] if i > 0 else None
        if follow is not None and _voiceless(follow):
            setp(i, "f", "v-to-f")
        elif before in VOWELS and (follow is None or follow not in VOWELS):
            setp(i, "w", "v-to-w")
    # 4. hiatus glide i + V -> i j V in loans
    if loan:
        out: list[str] = []
        for i, p in enumerate(ph):
            out.append(p)
            if p in ("i", "iː") and i + 1 < n and ph[i + 1] in VOWELS - {"ie", "ia", "iu"}:
                out.append("j")
                ch.append(Change(i, "hiatus-glide", p, p + " j"))
        ph = out
    return ph, ch
