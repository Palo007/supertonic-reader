# -*- coding: utf-8 -*-
"""Saved voice mixes - the list, not the recipe.

`engines/base.py` owns what a mix *is*: `Mix`, `parse_mix()` and the rule that
`F1+M2@40` is both a voice name and the whole recipe for making it. This file
owns only the user's saved list of them, `mixes.json`.

The split is the feature. Because the name is the recipe, a mix does not need
to be in this file to be speakable - `engines.resolve("supertonic:F1+M2@40")`
answers whether the file mentions it or not. So this list decides exactly two
things: which mixes get a card in the voice grid, and what each one is called.

That is what makes **delete** safe. Removing a row takes away a card and a
label; it cannot strand a setting, a queued job or a hotkey that still names
the mix, because the name still works on its own. `clipboard.json` is never
opened here - the same stance `packs.remove()` takes, and for the same reason.

`mixes.json` is untracked user state. The app writes it; nothing else should.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from engines.base import Mix, parse_mix, pitch_tail

HERE = Path(__file__).resolve().parent
PATH = HERE / "mixes.json"


class MixesFull(RuntimeError):
    """`add()` refuses rather than silently dropping the mix it was asked
    to save - the same stance `packs.py`'s own exceptions take for its
    refusals. Today's only caller, `/api/mixes`, already checks the cap
    itself before calling `add()`, so this is the net for anything that
    does not: a caller must never read a 200 as "saved" when the row it
    asked for was quietly the one that got truncated.
    """


#: A mix per engine per weight is already a lot of cards. The cap is here so a
#: scripted caller cannot grow the voice grid without bound.
MAX_MIXES = 64
MAX_LABEL = 60


def key(engine: str, mix: Mix) -> str:
    """The identity of a saved mix, which is its qualified voice name.

    There is no separate id, and that is deliberate: two rows with the same
    recipe are the same voice, would key the audio cache identically, and
    would give the reader two cards that do the same thing.
    """
    return f"{engine}:{mix.id}"


def _clean_row(row) -> dict | None:
    """One stored row, or None if it is not a mix at all.

    Anything unreadable is dropped rather than repaired. A row here is four
    values the user can retype in seconds, so guessing at a broken one buys
    nothing and risks inventing a voice they never picked.
    """
    if not isinstance(row, dict):
        return None
    engine = str(row.get("engine") or "").strip()
    if not engine:
        return None
    mix = parse_mix(_recipe(row))
    if mix is None:
        return None
    label = str(row.get("label") or "").strip()[:MAX_LABEL]
    try:
        created = int(row.get("created") or 0)
    except (TypeError, ValueError):
        created = 0
    return {"engine": engine, "a": mix.a, "b": mix.b, "pct": mix.pct,
            "pitch": mix.pitch, "label": label, "created": created}


def _recipe(row: dict) -> str:
    """A stored row's voice id. A row with no `pitch` (every file written
    before it existed) is the plain blend, so old lists read unchanged. An
    unreadable pitch makes a recipe `parse_mix` refuses, so the row is
    dropped like any other broken one rather than read as plain. A row with
    no `b` is a solo recipe (`M2~-3`); without a pitch it parses as nothing
    and is dropped too."""
    try:
        tail = pitch_tail(float(row.get("pitch") or 0))
    except (TypeError, ValueError):
        tail = "~?"
    if not row.get("b"):
        return f"{row.get('a', '')}{tail}"
    return f"{row.get('a', '')}+{row.get('b', '')}@{row.get('pct', '')}{tail}"


def _ident(row: dict) -> str:
    return f"{row['engine']}:{_recipe(row)}"


def clean(rows) -> list[dict]:
    """Every readable row, newest last, with duplicates dropped."""
    out: list[dict] = []
    seen: set[str] = set()
    for row in rows if isinstance(rows, list) else []:
        cleaned = _clean_row(row)
        if cleaned is None:
            continue
        ident = _ident(cleaned)
        if ident in seen:
            continue
        seen.add(ident)
        out.append(cleaned)
        if len(out) >= MAX_MIXES:
            break
    return out


def read(path: Path | None = None) -> list[dict]:
    """The saved list. A missing or broken file is an empty list, never an error.

    A mix list nobody can read is not worth stopping the app for: every voice
    the user has ever picked still works without it.
    """
    target = Path(path) if path else PATH
    try:
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    if isinstance(data, dict):
        data = data.get("mixes")
    return clean(data)


def write(rows, path: Path | None = None) -> list[dict]:
    """Save the list, and return what was actually saved.

    Written to a temporary file and moved into place, so an interrupted write
    leaves the previous list whole rather than half a file.
    """
    target = Path(path) if path else PATH
    cleaned = clean(rows)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"mixes": cleaned}, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, target)
    return cleaned


def add(rows, engine: str, mix: Mix) -> list[dict]:
    """Add or update one mix. Re-adding the same recipe renames it in place.

    Renaming rather than appending is the point: the recipe is the identity,
    so a second row for the same blend would be the same voice twice.

    Raises `MixesFull` instead of adding when the list is already at
    `MAX_MIXES` and this is a genuinely new recipe - `clean()`'s cap is
    order-preserving and drops whatever does not fit, and the new row is
    always last, so silently calling `clean()` here would drop exactly the
    mix the caller just asked to save while still returning 64 rows that
    look like success. A rename never raises: it removes one row before
    appending, so the count does not grow.
    """
    ident = key(engine, mix)
    out = [r for r in clean(rows) if _ident(r) != ident]
    if len(out) >= MAX_MIXES:
        raise MixesFull(f"at most {MAX_MIXES} saved mixes")
    out.append({"engine": engine, "a": mix.a, "b": mix.b, "pct": mix.pct,
                "pitch": mix.pitch, "label": mix.label,
                "created": int(time.time())})
    return clean(out)


def remove(rows, name: str) -> tuple[list[dict], bool]:
    """Drop the row whose qualified name is `name`. Returns (rows, removed?).

    Nothing else is touched - not the settings, not the audio cache, not the
    history. See this module's docstring for why that is enough.
    """
    wanted = (name or "").strip()
    out = [r for r in clean(rows) if _ident(r) != wanted]
    return out, len(out) != len(clean(rows))


def by_engine(rows) -> dict[str, list[Mix]]:
    """`{engine_id: [Mix, ...]}`, the shape `engines.set_mixes()` wants."""
    out: dict[str, list[Mix]] = {}
    for row in clean(rows):
        out.setdefault(row["engine"], []).append(
            Mix(row["a"], row["b"], row["pct"], row["label"], row["pitch"]))
    return out
