"""Symbols of any pronunciation source -> labels of the phone recognizer.

The recognizer's alphabet is espeak IPA (392 labels, vocab.json). The sources
write the same sounds differently (tie bars, i̯, ɦ ...). `normalize` is one
explicit table; `strict_ids` never drops or splits anything: an unknown label
raises `UnknownLabel` (unlike Judge.ids, which silently drops it).

Conventions followed (judge.py HARD/SOFT maps and what espeak-sk emits):
soft stops are c, ɟ (tʲ, dʲ are espeak's spelling of them); vowels are plain
e i o u (espeak-sk never writes ɛ ɪ ɔ ʊ); v stays v (ʋ -> v).
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

VOCAB_PATH = Path.home() / ".cache" / "supertonic3" / "sk_judge" / "vocab.json"


class UnknownLabel(ValueError):
    def __init__(self, token: str):
        super().__init__(f"no judge label for {token!r} (U+{' U+'.join(f'{ord(c):04X}' for c in token)})")
        self.token = token


def load_vocab(path: Path = VOCAB_PATH) -> dict[str, int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# token (as written by a source, tie bars removed) -> judge labels
TABLE: dict[str, tuple[str, ...]] = {
    "ɦ": ("h",), "g": ("ɡ",),
    "dz": ("d", "z"), "dʑ": ("dʒ",), "tɕ": ("tʃ",), "ʐ": ("ʒ",), "ʂ": ("ʃ",),
    "i̯": ("j",), "ɪ̯": ("j",), "u̯": ("w",), "ʊ̯": ("w",), "e̯": ("j",), "o̯": ("w",),
    "ɔ": ("o",), "ɛ": ("e",), "ɪ": ("i",), "ʊ": ("u",), "æ": ("e",), "ɑ": ("a",),
    "ɐ": ("a",), "ʋ": ("v",), "ɫ": ("l",),
    "ɔː": ("oː",), "ɛː": ("eː",), "ɪː": ("iː",), "ʊː": ("uː",), "æː": ("eː",), "ɑː": ("aː",),
    "tʲ": ("c",), "dʲ": ("ɟ",), "nʲ": ("ɲ",), "lʲ": ("ʎ",),
    "aʊ": ("au",), "ɛʊ": ("eʊ",), "ɔʊ": ("o", "w"),
    ":": ("ː",),
}
_DROP = set("ˈˌ.‿|/[]() \t")
_COMBINING_DROP = {"̩", "̍", "̥", "̪", "̺", "̟", "͡", "͜"}
_MODS = {"ː", "ʲ", "ʰ", "ʷ", "ˑ", "ˈ"}


def tokenize_ipa(s: str) -> list[str]:
    """Split a running IPA string (kaikki) into symbols; tie bars kept on the token."""
    s = unicodedata.normalize("NFC", s)
    toks: list[str] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c in _DROP:
            i += 1
            continue
        tok = c
        i += 1
        while i < len(s):
            d = s[i]
            if unicodedata.combining(d) and d not in ("͡", "͜"):
                tok += d; i += 1
            elif d in ("͡", "͜") and i + 1 < len(s):
                tok += d + s[i + 1]; i += 2
            elif d in _MODS:
                tok += d; i += 1
            else:
                break
        toks.append(tok)
    out: list[str] = []
    for t in toks:                                     # untied affricates
        if out and (out[-1], t) in (("t", "s"), ("t", "ʃ"), ("d", "ʒ")):
            out[-1] += t
        else:
            out.append(t)
    return out


def _one(tok: str) -> tuple[str, ...]:
    tok = tok.replace("͡", "").replace("͜", "")
    if tok in TABLE:
        return TABLE[tok]
    base = "".join(ch for ch in tok if ch not in _COMBINING_DROP)
    if base in TABLE:
        return TABLE[base]
    # a consonant plus ː/ʲ not in the alphabet: handled by the caller (strict_ids raises)
    return (base,)


def normalize(tokens: list[str]) -> list[str]:
    """Source symbols -> judge labels. Stress marks and syllable dots vanish."""
    out: list[str] = []
    for t in tokens:
        t = "".join(ch for ch in t if ch not in _DROP)
        if not t:
            continue
        out.extend(_one(t))
    return out


def strict_ids(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    """Ids of labels that are all in the vocab; raises UnknownLabel otherwise.

    Call as strict_ids(normalize(tokens), vocab): this function does not map."""
    ids = []
    for t in tokens:
        if t not in vocab:
            raise UnknownLabel(t)
        ids.append(vocab[t])
    return ids
