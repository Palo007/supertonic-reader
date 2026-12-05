# -*- coding: utf-8 -*-
"""The engine registry - which engines exist, and which one owns a voice name.

Roadmap item 7. `base.py` says what an engine is; this says how the app finds
one.

Registration is by factory, not by instance, so importing `engines` costs
nothing. Building an adapter is cheap by contract (see `TTSEngine`), and only
`load()` or the first `synthesize()` touches a model file - which is what lets
`/api/config` list every voice of every engine without loading any of them.

Voice names follow the shape frozen at Gate 0 by `/v1/audio/speech`:

    supertonic:F1              explicit, and the canonical form
    F1                         bare - resolved against the default engine first
    piper:sk_SK-lili-medium    the same shape, once item 8 lands

A bare name is a convenience for the settings file, the clipboard hotkey and
every client written before there was more than one engine. It is resolved
default-engine-first so those callers keep the voice they have always had,
even if a later engine happens to ship a voice with the same id.
"""

from __future__ import annotations

import re
import threading
from typing import Callable, Iterator

from .base import (PITCH_MAX, Capabilities, Licence, Licences, Mix, Synth,
                   pitch_tail,
                   TTSEngine, Voice, parse_mix)

__all__ = [
    "Capabilities", "Licence", "Licences", "Mix", "Synth", "TTSEngine", "Voice",
    "UnknownEngine", "UnknownVoice",
    "register", "get", "ids", "all_engines", "all_voices",
    "resolve", "qualify", "default_id", "set_default",
    "parse_mix", "set_mixes", "PITCH_MAX", "pitch_tail",
]


class UnknownEngine(LookupError):
    """No engine has that id. Its message lists the ones that do."""


class UnknownVoice(LookupError):
    """No engine claims that voice name."""


_factories: dict[str, Callable[[], TTSEngine]] = {}
_built: dict[str, TTSEngine] = {}
_order: list[str] = []
_default = "supertonic"
_lock = threading.Lock()


def register(engine_id: str, factory: Callable[[], TTSEngine]) -> None:
    """Add an engine. Registration order is the order the UI shows them in."""
    engine_id = engine_id.strip().lower()
    with _lock:
        if engine_id not in _factories:
            _order.append(engine_id)
        _factories[engine_id] = factory
        _built.pop(engine_id, None)


def ids() -> list[str]:
    return list(_order)


def default_id() -> str:
    return _default


def set_default(engine_id: str) -> None:
    global _default
    engine_id = engine_id.strip().lower()
    if engine_id not in _factories:
        raise UnknownEngine(f"unknown engine: {engine_id} (known: {', '.join(_order)})")
    _default = engine_id


def get(engine_id: str) -> TTSEngine:
    """The adapter for that id, built once and kept."""
    engine_id = engine_id.strip().lower()
    if engine_id not in _factories:
        raise UnknownEngine(f"unknown engine: {engine_id} (known: {', '.join(_order)})")
    eng = _built.get(engine_id)
    if eng is None:
        with _lock:
            eng = _built.get(engine_id)
            if eng is None:
                eng = _factories[engine_id]()
                # Registering under a name the engine does not answer to is
                # legal Python and a quiet disaster: `resolve("zeta:F1")` would
                # hand back an engine whose `.id` is "fake", and the router
                # puts `eng.id` in the cache key - so two names for one engine
                # would share clips while `qualify()` produced a name that
                # does not round-trip. Catch it the first time it is built.
                if eng.id != engine_id:
                    raise UnknownEngine(
                        f"engine registered as {engine_id!r} calls itself "
                        f"{eng.id!r}; the two must match")
                _built[engine_id] = eng
    return eng


def all_engines() -> Iterator[TTSEngine]:
    """Every engine, default first - the order a bare voice name is searched."""
    seen = [_default] + [i for i in _order if i != _default]
    for engine_id in seen:
        if engine_id in _factories:
            yield get(engine_id)


def known_tags() -> tuple[str, ...]:
    """Every inline sound tag any engine performs, as written (`<laugh>`).

    Read from the engines' own capabilities, so the list lives in one place
    (an adapter's model config) and the stripper below can never drift.
    """
    seen: dict[str, None] = {}
    for eng in all_engines():
        for t in eng.capabilities.tags:
            seen.setdefault(t)
    return tuple(seen)


_tag_res: dict = {}


def strip_tags(text: str) -> str:
    """`text` without the known inline sound tags, for an engine that cannot perform them.

    Exactly the known set goes: an unknown `<...>` keeps today's behaviour.
    The space a tag leaves behind is closed (`ok <sigh> go` -> `ok go`, and
    `ok <sigh>, go` -> `ok, go`).
    """
    tags = known_tags()
    if not tags or "<" not in text:
        return text
    pair = _tag_res.get(tags)
    if pair is None:
        alt = "|".join(re.escape(t) for t in sorted(tags, key=len, reverse=True))
        pair = _tag_res[tags] = (re.compile(rf"(?<=\w)(?:{alt})(?=\w)"),
                                 re.compile(rf"[ \t]*(?:{alt})"))
        # (glued both sides, any)
    glued, anyone = pair
    out = anyone.sub("", glued.sub(" ", text))
    return out.strip() if out != text else text


def all_voices() -> list[tuple[TTSEngine, Voice]]:
    """Every voice a chooser should offer, paired with its engine.

    `voices_with_mixes()` and not `list_voices()`: saved mixes belong in a
    voice box, and they come last within each engine so a stand-in still
    prefers a plain voice.
    """
    return [(eng, v) for eng in all_engines() for v in eng.voices_with_mixes()]


def set_mixes(rows) -> None:
    """Hand every engine the saved mixes that belong to it.

    `rows` is `{engine_id: [Mix, ...]}`. The app owns `mixes.json`; adapters
    do no I/O, so the file is read once here and pushed down. An engine that
    cannot mix is handed nothing, whatever the file says.
    """
    for eng in all_engines():
        eng.set_mixes(rows.get(eng.id, ()))


def qualify(engine_id: str, voice_id: str) -> str:
    return f"{engine_id}:{voice_id}"


def resolve(name: str) -> tuple[TTSEngine, Voice]:
    """Turn a public voice name into the engine that owns it and its voice.

    Raises `UnknownEngine` for a bad prefix and `UnknownVoice` for a name no
    engine claims - two different mistakes that deserve two different
    messages, because the first one is answerable ("here are the engines")
    and the second one is not.
    """
    raw = (name or "").strip()
    if not raw:
        raise UnknownVoice("voice is empty")

    if ":" in raw:
        engine_id, _, voice_id = raw.partition(":")
        eng = get(engine_id)                     # raises UnknownEngine
        voice = eng.voice(voice_id.strip())
        if voice is None:
            raise UnknownVoice(f"unknown voice: {name}")
        return eng, voice

    for eng in all_engines():
        voice = eng.voice(raw)
        if voice is not None:
            return eng, voice
    raise UnknownVoice(f"unknown voice: {name}")
