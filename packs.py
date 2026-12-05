# -*- coding: utf-8 -*-
"""Packs: the unit a user installs, keeps, or removes.

Roadmap item 18, session A. See `docs/voice-library-concept.md`.

This is a **view over** `downloads.py`, never a replacement. `Downloads.assets()`
stays the single source of truth for every file, its URL, its checksum and its
target path. A pack is a grouping of those assets plus the four questions a
user actually asks: what does it give me, how big is it, may I redistribute it,
and when did I last use it.

The unit is not the same for every engine, and that is the point - it follows
what the files really are:

    supertonic   one pack, and it ships with the app, so nothing to remove
    kokoro       one pack: 54 voices live inside one `voices-v1.0.bin`
    piper        one pack per voice, each about 63 MB
    aligner      one pack: word timing, no voices

Calling Kokoro one pack rather than pretending each of its 54 voices is
separately removable is honest, and it is the only shape that does not lie.

Three rules this module exists to keep:

- **Never open `clipboard.json`.** A removal must not touch `voice` or
  `voices`, so installing Kokoro again in three months leaves the user's
  English pick exactly where it was. `voice_for_lang()` step 3 already covers
  the gap, and the existing rule that a stand-in is never written back is
  precisely what is wanted.
- **Never delete outside `downloads.CACHE_ROOT`.** `remove()` resolves every
  path and asserts it before unlinking. No `rmtree`, no glob, no directory.
- **Never do I/O outside the cache directory.** `build()` is `stat()` calls
  and nothing else; it must be cheap enough to run on a page load, so it does
  not checksum anything. `/api/models` is still the place that says
  "verified", and it is still the only place that hashes.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import downloads

__all__ = [
    "Pack", "PackError", "UnknownPack", "PackBusy", "NeedsConfirm", "UnsafePath",
    "USAGE_FILE", "usage_path", "usage", "touch", "touch_voice",
    "build", "get", "pack_for_voice", "missing_asset_names", "remove",
]

#: `{pack_id: iso8601}`, beside the cache it describes. A missing file means
#: "never used", which is a normal state and not an error - a brand new
#: install has no history and must not look broken.
USAGE_FILE = "usage.json"

#: `touch()` is called from `synthesize()`, so it runs once per *sentence*.
#: Rewriting a json file that often for a timestamp nobody reads more than
#: once a day would be silly, so a pack is only written again after this long.
TOUCH_MIN_INTERVAL = 60.0

#: State names, most installed first. `partial` means some of it is here, or a
#: `.part` is waiting to resume - either way "Repair" is the honest button.
INSTALLED, PARTIAL, MISSING = "installed", "partial", "missing"


# --------------------------------------------------------------------------
# display facts a *missing* pack cannot discover for itself
# --------------------------------------------------------------------------
#
# An installed pack answers "which voices, which languages, which licence"
# from its own files - `list_voices()` reads the model directory. A pack that
# is not installed has no files to read, and the Quick dropdown still has to
# say "+ Kokoro - 54 voices, 337 MB" or the row tells the user nothing.
#
# So these are the few static facts, and they are display only: nothing here
# decides what is downloaded, where it goes, or whether it verifies. That all
# stays in each adapter's `assets()`, which remains the source of truth.

PACK_META: dict[str, dict] = {
    "supertonic": {
        "label": "Supertonic",
        "languages": (),          # 31; filled from the engine, which is installed
        "licence": "unknown",
        "notes": "ships with the app",
    },
    "kokoro": {
        "label": "Kokoro",
        "voice_count": 54,
        "languages": ("en", "de", "es", "fr", "hi", "it", "ja", "pt", "zh"),
        "licence": "Apache-2.0",
        "notes": "54 voices in one bank; they arrive and leave together",
    },
    "libra": {
        "label": "Libra TTS",
        "voice_count": 8,
        "languages": ("en", "zh", "ja", "ko", "de", "fr", "es", "it", "pt", "ru",
                      "ar", "hi", "pa", "bn", "ur", "id"),
        "licence": "Apache-2.0",
        "notes": "no hosted download yet: run python tools/libra/build_model.py "
                 "~/.cache/supertonic3/libra",
    },
    "aligner": {
        "label": "Word timing",
        "voice_count": 0,
        "languages": (),
        "licence": "CC-BY-NC-4.0",
        "notes": "accurate word highlighting; not a voice",
    },
    "piper": {
        "label": "Piper",
        "voice_count": 1,
        "licence": "unknown",     # per voice, read from its MODEL_CARD
        "notes": "one voice, one language",
    },
}

#: Engines whose files are not downloaded at all, so there is nothing to
#: remove. They still get a pack, because a library that silently omits the
#: voice you are listening to right now is not a library.
BUILTIN_ENGINES = ("supertonic",)


# --------------------------------------------------------------------------
# errors - one per thing the caller can do about it
# --------------------------------------------------------------------------

class PackError(RuntimeError):
    """Something about a pack could not be done. The message says what."""


class UnknownPack(PackError, LookupError):
    """No pack has that id."""


class PackBusy(PackError):
    """A download is running, or that engine is speaking. Try again after."""


class NeedsConfirm(PackError):
    """Removal was asked for without `confirm: true`."""


class UnsafePath(PackError):
    """A pack asset resolved outside the cache root. Nothing was deleted.

    This should be impossible - every `assets()` builds its target under
    `CACHE_ROOT` - which is exactly why it is checked. The cost of the check
    is one `resolve()`; the cost of not checking it is somebody's home
    directory.
    """


# --------------------------------------------------------------------------
# the record
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Pack:
    """One installable thing, and everything a card needs to draw it."""

    id: str
    engine: str
    kind: str                       # "engine" | "voice"
    label: str
    asset_names: tuple[str, ...] = ()
    voice_ids: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    licence: str = "unknown"
    bytes_total: int = 0            # what a full install weighs, from the pins
    bytes_on_disk: int = 0          # what is really here now, `.part` included
    state: str = MISSING
    last_used: str = ""             # iso8601, "" means never
    removable: bool = True
    voice_count: int = 0
    notes: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id, "engine": self.engine, "kind": self.kind,
            "label": self.label, "assets": list(self.asset_names),
            "voices": list(self.voice_ids), "languages": list(self.languages),
            "licence": self.licence, "bytes_total": self.bytes_total,
            "bytes_on_disk": self.bytes_on_disk, "state": self.state,
            "last_used": self.last_used, "removable": self.removable,
            "voice_count": self.voice_count, "notes": self.notes,
        }


# --------------------------------------------------------------------------
# last used - one line of json, and the cheapest useful thing on the page
# --------------------------------------------------------------------------
#
# "Last used: never" turns "which of these 1.1 GB can I safely delete" from a
# guess into a fact.

_touch_lock = threading.Lock()
_touched_at: dict[str, float] = {}       # pack id -> monotonic, for the throttle


def usage_path(cache_root: Path | None = None) -> Path:
    root = Path(cache_root) if cache_root else downloads.CACHE_ROOT
    return root / USAGE_FILE


def usage(cache_root: Path | None = None) -> dict[str, str]:
    """`{pack_id: iso8601}`. A missing or broken file is "nothing used yet"."""
    try:
        data = json.loads(usage_path(cache_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(v, str)}


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def touch(pack_id: str, cache_root: Path | None = None,
          force: bool = False) -> bool:
    """Record that this pack spoke just now. Never raises, never blocks speech.

    Called from `app.synthesize()`, which means once per *sentence*, so the
    write is throttled to `TOUCH_MIN_INTERVAL`. A timestamp nobody reads more
    than once a day does not deserve a json rewrite per sentence.

    Returns True when a file was written.
    """
    if not pack_id:
        return False
    import time as _time

    with _touch_lock:
        last = _touched_at.get(pack_id, 0.0)
        if not force and (_time.monotonic() - last) < TOUCH_MIN_INTERVAL:
            return False
        _touched_at[pack_id] = _time.monotonic()

        path = usage_path(cache_root)
        try:
            data = usage(cache_root)
            data[pack_id] = _now_iso()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True),
                           encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError:
            # A read-only cache dir must not stop the app speaking. The
            # timestamp is a convenience; the audio is the product.
            return False


def pack_id_for(engine_id: str, voice_id: str) -> str:
    """The pack id an installed voice belongs to, without building anything.

    `build()` does `stat()` on every asset, and `synthesize()` runs once per
    sentence - so the hot path needs the grouping rule itself, not the list it
    produces. The rule is one line and it is the same one `build()` applies:
    Piper is a pack per voice, everything else is a pack per engine.
    """
    return f"piper:{voice_id}" if engine_id == "piper" else engine_id


def touch_voice(name: str, packs: Iterable[Pack] | None = None,
                registry=None, cache_root: Path | None = None) -> bool:
    """Record the pack that owns this `engine:voice` name."""
    pack = pack_for_voice(name, packs if packs is not None
                          else (build(registry, cache_root=cache_root)
                                if registry is not None else ()))
    return touch(pack.id, cache_root) if pack is not None else False


# --------------------------------------------------------------------------
# grouping
# --------------------------------------------------------------------------

#: Piper names one voice across three files. Longest suffix first, or
#: `.onnx.json` would be cut to `sk_SK-lili-medium.json`.
_PIPER_SUFFIXES = (".onnx.json", ".onnx", ".MODEL_CARD")


def _piper_voice_of(asset_name: str) -> str:
    for suffix in _PIPER_SUFFIXES:
        if asset_name.endswith(suffix):
            return asset_name[: -len(suffix)]
    return asset_name


def _lang_of_piper_voice(voice_id: str) -> str:
    """`sk_SK-lili-medium` -> `sk`, the same rule the adapter's scan falls back to."""
    return voice_id.split("_")[0].split("-")[0]


def _piper_catalogue(voice_id: str) -> dict:
    """What the shipped catalogue says about a Piper voice, or `{}`.

    Item 17 session C: a pack for a voice that is **not** installed has no
    `Voice` record to read a label or a language off, because `list_voices()`
    only ever sees the directory. The catalogue is where "ar_JO-kareem-low"
    becomes "kareem (Arabic, low)". Guarded, because a pack must still be
    describable when the adapter cannot be imported at all.
    """
    try:
        from engines import piper
        return piper.catalogue_entry(voice_id)
    except Exception:
        return {}


def _piper_label(voice_id: str, voices: list) -> str:
    """The card's title. The installed voice's own label wins; else the catalogue."""
    for v in voices:
        label = getattr(v, "label", "")
        if label:
            return f"Piper - {label}"
    spec = _piper_catalogue(voice_id)
    name = spec.get("name") or voice_id
    bits = [b for b in (spec.get("lang_name"), spec.get("quality")) if b]
    return f"Piper - {name}" + (f" ({', '.join(bits)})" if bits else "")


def _state_of(assets: list) -> str:
    if not assets:
        return INSTALLED                    # nothing to fetch is not "missing"
    present = [a for a in assets if a.present()]
    if len(present) == len(assets):
        return INSTALLED
    if present or any(a.part.exists() for a in assets):
        return PARTIAL
    return MISSING


def _size_on_disk(assets: list) -> int:
    total = 0
    for a in assets:
        for p in (a.target, a.part):
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _engine_voices(engine_id: str) -> list:
    """`list_voices()` for an engine that exists, else nothing.

    Wrapped because a pack must be describable even when its engine is not
    registered - `aligner` never is - and because building an adapter must
    never be the reason a page fails to load.
    """
    try:
        import engines
        return list(engines.get(engine_id).list_voices())
    except Exception:
        return []


def _licence_of(voices: list, fallback: str) -> str:
    """The voice licence of the first voice, which is what a card shows.

    A pack's four licences are recorded per voice (`Licences`); the one that
    differs between packs, and the one a user has to read, is `voice`.
    """
    for v in voices:
        code = getattr(getattr(v, "licences", None), "voice", None)
        code = getattr(code, "code", "")
        if code and code != "unknown":
            return code
    return fallback


def build(registry=None, cache_root: Path | None = None) -> list[Pack]:
    """Every pack, installed or not, grouped out of the download registry.

    `registry` is a `downloads.Downloads`; None means "no downloadable assets",
    which still yields the built-in packs. Cheap by contract: `stat()` only,
    no hashing, no network, nothing outside the cache directory.
    """
    assets = list(registry.assets()) if registry is not None else []
    used = usage(cache_root)

    groups: dict[str, list] = {}
    order: list[str] = []
    for a in assets:
        engine = a.engine or "other"
        key = (f"piper:{_piper_voice_of(a.name)}" if engine == "piper" else engine)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(a)

    out: list[Pack] = []

    # built-ins first: they are the ones already speaking
    for engine_id in BUILTIN_ENGINES:
        meta = PACK_META.get(engine_id, {})
        voices = _engine_voices(engine_id)
        langs = sorted({l for v in voices for l in getattr(v, "languages", ())})
        out.append(Pack(
            id=engine_id, engine=engine_id, kind="engine",
            label=meta.get("label", engine_id.title()),
            voice_ids=tuple(v.id for v in voices),
            languages=tuple(langs or meta.get("languages", ())),
            licence=_licence_of(voices, meta.get("licence", "unknown")),
            state=INSTALLED, last_used=used.get(engine_id, ""),
            removable=False, voice_count=len(voices),
            notes=meta.get("notes", ""),
        ))

    for key in order:
        group = groups[key]
        engine = group[0].engine or "other"
        meta = dict(PACK_META.get(engine, {}))
        state = _state_of(group)
        installed = state == INSTALLED

        if engine == "piper":
            voice_id = key.partition(":")[2]
            voices = [v for v in _engine_voices("piper") if v.id == voice_id]
            langs = tuple(sorted({l for v in voices
                                  for l in getattr(v, "languages", ())})) \
                or (_piper_catalogue(voice_id).get("lang")
                    or _lang_of_piper_voice(voice_id),)
            label = _piper_label(voice_id, voices)
            voice_ids = (voice_id,)
            count = 1
        else:
            voices = _engine_voices(engine) if installed else []
            langs = tuple(sorted({l for v in voices
                                  for l in getattr(v, "languages", ())})) \
                or tuple(meta.get("languages", ()))
            label = meta.get("label", engine.title())
            voice_ids = tuple(v.id for v in voices)
            count = len(voices) or int(meta.get("voice_count", 0))

        out.append(Pack(
            id=key, engine=engine,
            kind="voice" if engine == "piper" else "engine",
            label=label,
            asset_names=tuple(a.name for a in group),
            voice_ids=voice_ids,
            languages=langs,
            licence=_licence_of(voices, meta.get("licence", "unknown")),
            bytes_total=sum(a.size or 0 for a in group),
            bytes_on_disk=_size_on_disk(group),
            state=state,
            last_used=used.get(key, ""),
            removable=True,
            voice_count=count,
            notes=meta.get("notes", ""),
        ))

    return out


def get(pack_id: str, registry=None, packs: Iterable[Pack] | None = None,
        cache_root: Path | None = None) -> Pack:
    """One pack by id. Raises `UnknownPack`, which the router turns into a 404."""
    known = list(packs) if packs is not None else build(registry, cache_root)
    for p in known:
        if p.id == pack_id:
            return p
    raise UnknownPack(f"unknown pack: {pack_id}")


def pack_for_voice(name: str, packs: Iterable[Pack]) -> Pack | None:
    """Which pack would give you this voice - even when it is not installed.

    This is what turns "unknown voice" into "that pack is gone, here is its
    size". Three steps, narrowest first:

    1. a pack that names the voice outright. Piper knows its voice ids from
       the asset names, so this answers even for a pack with no files on disk;
    2. failing that, the engine prefix. Kokoro's 54 names live *inside* the
       file, so a removed Kokoro cannot list them - but `kokoro:af_heart` is
       still unmistakably the Kokoro pack;
    3. otherwise nobody claims it, and the caller should say 400, not 409.
    """
    raw = (name or "").strip()
    if not raw:
        return None
    engine, _, voice_id = raw.partition(":")
    if not voice_id:
        engine, voice_id = "", raw
    known = list(packs)

    for p in known:
        if voice_id in p.voice_ids and (not engine or p.engine == engine):
            return p
    if engine:
        mine = [p for p in known if p.engine == engine and p.asset_names]
        if len(mine) == 1:
            return mine[0]
    return None


def missing_asset_names(pack: Pack, registry) -> list[str]:
    """The pack's files that are not here yet, in registry order."""
    by_name = {a.name: a for a in registry.assets()}
    return [n for n in pack.asset_names
            if n in by_name and not by_name[n].present()]


# --------------------------------------------------------------------------
# remove - boring on purpose
# --------------------------------------------------------------------------

def remove(pack_id: str, registry, *, confirm: bool = False,
           in_use: Callable[[str], bool] | None = None,
           rescan: Callable[[str], None] | None = None,
           cache_root: Path | None = None) -> dict:
    """Delete exactly this pack's files. Nothing else, ever.

    In order, and the order is the safety:

    1. refuse while a download runs, or while that engine is speaking;
    2. resolve every path and **assert it is under `CACHE_ROOT`**;
    3. `unlink()` each file and its `.part` - never `rmtree`, never a glob;
    4. let the engine rescan, so the voice box rebuilds itself;
    5. report what went and what it freed.

    `clipboard.json` is not opened at any point, so the user's voice and their
    per-language map survive a removal untouched. That is what makes "remove
    now, re-add in three months" pleasant instead of destructive.
    """
    root = Path(cache_root) if cache_root else downloads.CACHE_ROOT
    pack = get(pack_id, registry, cache_root=cache_root)

    if not pack.removable:
        raise PackError(f"{pack.label} ships with the app; there is nothing to remove")
    if not confirm:
        raise NeedsConfirm(f"removing {pack.label} needs confirm: true")
    if registry.busy():
        raise PackBusy("a download is running; stop it first")
    if in_use is not None and in_use(pack.engine):
        raise PackBusy(f"{pack.label} is in use right now; try again when it stops")

    by_name = {a.name: a for a in registry.assets()}
    root_resolved = root.resolve()
    targets: list[Path] = []
    for name in pack.asset_names:
        asset = by_name.get(name)
        if asset is None:
            continue
        for path in (asset.target, asset.part):
            resolved = Path(path).resolve()
            if not resolved.is_relative_to(root_resolved):
                raise UnsafePath(
                    f"{name} resolves to {resolved}, which is outside "
                    f"{root_resolved}; nothing was deleted")
            targets.append(resolved)

    removed: list[str] = []
    freed = 0
    for path in targets:
        try:
            freed += path.stat().st_size
        except OSError:
            continue                        # not here; removing is a no-op
        try:
            path.unlink()
        except OSError as exc:
            raise PackError(f"could not delete {path.name}: {exc}") from exc
        removed.append(path.name)

    if rescan is not None:
        try:
            rescan(pack.engine)
        except Exception as exc:            # a bad hook must not undo the work
            print(f"[packs] rescan after removing {pack.id} failed: {exc}",
                  flush=True)

    return {"pack": pack.id, "removed": removed, "freed_bytes": freed}
