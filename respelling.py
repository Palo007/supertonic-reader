"""Pronunciation respelling - fix words before the model ever sees them.

Supertonic has no SSML and no phoneme input, so the only way to change how
a word sounds is to write it differently. This module holds the word list
(`pronunciation.json`) and swaps whole words in one regex pass, just before
`synthesize()` is called.

One pass matters: a replacement is never scanned again, so a rule like
`Dr -> Doctor` cannot loop, and applying it twice gives the same text.
"""

from __future__ import annotations

import json
import os
import re
import threading
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
DICT_PATH = HERE / "pronunciation.json"

MAX_ENTRIES = 2000

DEFAULTS: dict = {"enabled": True, "version": 1, "entries": []}

_lock = threading.Lock()
_cache: dict = {}          # (stamp, lang) -> (pattern, exact, fold)


def nfc(text: str | None) -> str:
    """Same letters every time - `c` + caron and `c` must compare equal."""
    if not text:
        return ""
    return unicodedata.normalize("NFC", str(text))


# --------------------------------------------------------------------------
# the word list on disk
# --------------------------------------------------------------------------

def normalize_entry(raw: dict, index: int = 0) -> dict:
    """One row, with every field present and the text in NFC."""
    return {
        "id": str(raw.get("id") or f"e{index}"),
        "word": nfc(raw.get("word")),
        "replacement": nfc(raw.get("replacement")),
        "case_sensitive": bool(raw.get("case_sensitive", False)),
        "lang": str(raw.get("lang") or "sk"),
        "enabled": bool(raw.get("enabled", True)),
    }


def load_dictionary(path: Path | None = None) -> dict:
    """Read the word list. A missing or half-written file gives defaults."""
    p = path or DICT_PATH
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"enabled": True, "version": 1, "entries": []}
    if not isinstance(raw, dict):
        return {"enabled": True, "version": 1, "entries": []}

    rows = raw.get("entries")
    rows = rows if isinstance(rows, list) else []
    entries = [normalize_entry(r, i) for i, r in enumerate(rows)
               if isinstance(r, dict)]
    return {
        "enabled": bool(raw.get("enabled", True)),
        "version": int(raw.get("version", 1) or 1),
        "entries": entries,
    }


def save_dictionary(data: dict, path: Path | None = None) -> dict:
    """Write beside the real file and swap it in, so a reader never sees half.

    The outgoing file is copied to `<name>.bak.json` first. Every save here
    replaces the whole list, so one replace-import or one bad bulk edit can
    drop rows you meant to keep — the backup is the undo. It holds the state
    from before the most recent save only.
    """
    p = path or DICT_PATH
    rows = data.get("entries") or []
    clean = {
        "enabled": bool(data.get("enabled", True)),
        "version": int(data.get("version", 1) or 1),
        "entries": [normalize_entry(r, i) for i, r in enumerate(rows)],
    }
    with _lock:
        if p.exists():
            try:
                p.with_name(p.stem + ".bak.json").write_bytes(p.read_bytes())
            except OSError:
                pass          # a backup that cannot be written must not block the save
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, p)
        _cache.clear()
    return clean


# --------------------------------------------------------------------------
# building the one big pattern
# --------------------------------------------------------------------------

def _is_word_char(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch == "_")


def _boundary_prefix(word: str) -> str:
    """Block a match that starts in the middle of a word."""
    return r"(?<!\w)" if _is_word_char(word[:1]) else ""


def _boundary_suffix(word: str) -> str:
    """Block a match that ends in the middle of a word.

    `atd.` ends in a dot, which is already a boundary - asking for `\\b`
    there would only match when a letter follows, so we leave it off.
    """
    return r"(?!\w)" if _is_word_char(word[-1:]) else ""


def compile_pattern(entries: list[dict], lang: str = "sk"):
    """Turn the rows into one pattern plus the two lookup tables.

    Longest word first, so `Dr. Smith` wins over `Dr.`.

    Every row belongs to exactly one language. A Slovak row must never fire
    on English text - `atd.` is not an English word, and the same letters can
    mean different things in another language.
    """
    usable = [e for e in entries
              if e.get("enabled", True) and e.get("word")
              and e.get("replacement")
              and e.get("lang") == lang]
    usable.sort(key=lambda e: len(e["word"]), reverse=True)

    exact: dict[str, str] = {}      # case-sensitive rows, keyed as written
    fold: dict[str, str] = {}       # the rest, keyed casefolded
    parts: list[str] = []
    for e in usable:
        word = e["word"]
        if e["case_sensitive"]:
            if word in exact:
                continue
            exact[word] = e["replacement"]
            body = re.escape(word)
        else:
            key = word.casefold()
            if key in fold:
                continue
            fold[key] = e["replacement"]
            body = f"(?i:{re.escape(word)})"
        parts.append(f"{_boundary_prefix(word)}{body}{_boundary_suffix(word)}")

    if not parts:
        return None, exact, fold
    return re.compile("|".join(parts)), exact, fold


def _compiled(lang: str, data: dict | None = None):
    """Cached pattern for this language, rebuilt when the file changes."""
    if data is not None:
        return compile_pattern(data.get("entries") or [], lang)
    try:
        stamp = DICT_PATH.stat().st_mtime_ns
    except OSError:
        stamp = 0
    key = (stamp, lang)
    hit = _cache.get(key)
    if hit is None:
        hit = compile_pattern(load_dictionary().get("entries") or [], lang)
        _cache.clear()                 # only ever keep the current file
        _cache[key] = hit
    return hit


# --------------------------------------------------------------------------
# the actual swap
# --------------------------------------------------------------------------

def apply_respelling_detailed(text: str | None, lang: str = "sk",
                              data: dict | None = None) -> tuple[str, int]:
    """Respelled text plus how many words were swapped."""
    text = nfc(text)
    if not text:
        return "", 0

    book = data if data is not None else load_dictionary()
    if not book.get("enabled", True):
        return text, 0

    pattern, exact, fold = _compiled(lang, data)
    if pattern is None:
        return text, 0

    hits = 0

    def swap(m: re.Match) -> str:
        nonlocal hits
        found = m.group(0)
        out = exact.get(found)
        if out is None:
            out = fold.get(found.casefold())
        if out is None:
            return found                       # should not happen; keep as is
        hits += 1
        return out

    return pattern.sub(swap, text), hits


def apply_respelling(text: str | None, lang: str = "sk",
                     data: dict | None = None) -> str:
    """Respelled text. Empty or None input gives an empty string."""
    return apply_respelling_detailed(text, lang, data)[0]
