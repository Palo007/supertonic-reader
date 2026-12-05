# Voice library: packs you can add and take away

Concept note. Nothing here is built yet.

## What exists today

| Piece | State |
|---|---|
| `/api/models` | lists every file each engine needs, and whether it is on disk |
| `/api/models/download` | fetches a whole engine's missing files |
| `/api/models/cancel` | stops it; the `.part` stays, so resume is cheap |
| Voices tab | one row per **file**, a Download button per engine |
| Quick voice box | built from `list_voices()`, which only returns voices whose files are **already on disk** |

So half the job is done. What is missing:

1. **No way to remove anything.** The only delete is by hand, in
   `~/.cache/supertonic3`.
2. **The tab talks about files, not voices.** "kokoro-v1.0.onnx, 325 MB,
   present, pinned" does not tell a user that this is 54 voices in 9
   languages.
3. **Nothing that is not installed can be discovered.** `KNOWN_VOICES` in
   `engines/piper.py` holds exactly two voices. Piper publishes about 150.
4. **A removed voice would break the saved settings.** `resolve()` raises
   `UnknownVoice`, and `/api/speak` would hand the user a raw 400.

## The idea: a pack is the unit

Everything downloadable becomes a **pack**: one thing a user installs, keeps,
or removes. A pack knows its engine, its size, the languages and voices it
gives you, its licence, and its state.

The unit is not the same for every engine, and that is the point — it follows
what the files really are:

| Engine | Pack | Gives |
|---|---|---|
| `supertonic` | one core pack | F1, M1, … |
| `kokoro` | one pack (model + voice bank, 337 MB) | 54 voices, 9 languages |
| `piper` | **one pack per voice** (~63 MB each) | 1 voice, 1 language |
| `aligner` | one pack | word timing |

Kokoro's 54 voices live inside a single `voices-v1.0.bin`. You cannot remove
one of them and you never could. Calling the pack "Kokoro" rather than
pretending each voice is separately removable is honest, and it is the only
shape that does not lie to the user.

### API

```
GET    /api/packs                 every pack, installed or not
POST   /api/packs/{id}/install    -> the existing download machinery
POST   /api/packs/{id}/remove     { confirm: true }
POST   /api/packs/cancel          unchanged
```

`/api/models` stays, unchanged, as the file-level view. Packs are a layer on
top of it, not a replacement — the file rows are still the place to see
"unpinned, trusted by size only".

### Remove has to be boring and safe

- It deletes **only** the exact paths in that pack's `assets()`, plus their
  `.part` files. Never a recursive delete of a directory, never a path
  outside `downloads.CACHE_ROOT`.
- It refuses while a download is running or while that engine is speaking.
- It asks first, and says what it frees: "Remove Kokoro? Frees 337 MB. 54
  voices go away. You can install it again later."
- Then `rescan()`, and the voice box rebuilds itself. That part already works.

### Settings are never rewritten by a removal

This is the rule that makes "remove now, re-add later" actually pleasant.

`clipboard.json` keeps `voice` and `voices: {lang: name}`. Removing a pack
must **not** touch either. Install Kokoro again in three months and your
English pick is still your English pick.

That means `voice_for_lang()` gains one word in steps 1 and 2: the remembered
voice must still speak the language **and still be installed**. Step 3, the
stand-in, already covers the gap, and the existing rule that a stand-in is
never written back is exactly what is needed here.

`/api/speak` with a voice whose pack is gone answers **409** with the pack id
and size, not a bare 400. The page can then offer the download instead of
showing an error.

## The Quick dropdown

The rule: **everything above the line works right now.**

```
  Auto
  ── Supertonic ──
  F1 · Female
  M1 · Male
  ── Piper ──
  sk_SK-lili · Slovak
  ─────────────────────
  + Kokoro — 54 voices, 337 MB          (not installed)
  + Browse more voices…
```

Installed voices are listed one by one. Everything **not** installed is one
row per **pack**, below a separator, never one row per voice — 54 greyed
Kokoro entries in the Quick box is noise, one honest line is information.

Picking a `+` row does not change the voice. It opens a small confirm:

> **Kokoro** — 54 voices, 9 languages, 337 MB. Apache-2.0.
> Free space: 210 GB.
> [ Download ]  [ Not now ]

"Not now" snaps the box back to the previous pick, or, if that pick is gone
too, to whatever `voice_for_lang()` answers. The box never shows a voice that
cannot speak.

In offline mode (`SUPERTONIC_OFFLINE=1`) the `+` rows are still listed but
say "offline", because knowing a voice exists is useful even when fetching it
is not allowed.

## The Voices tab becomes a library

One card per pack instead of one row per file:

```
┌ Kokoro ───────────────────────── installed · 337 MB ─┐
│ 54 voices · en de es fr it ja pt zh hi · Apache-2.0  │
│ Last used: never                          [ Remove ] │
└──────────────────────────────────────────────────────┘

┌ Piper — sk_SK-lili-medium ────── installed · 63 MB ──┐
│ 1 voice · Slovak · CC0                               │
│ Last used: today                          [ Remove ] │
└──────────────────────────────────────────────────────┘

┌ Piper — de_DE-thorsten-medium ── not installed 63 MB ┐
│ 1 voice · German · CC0                   [ Install ] │
└──────────────────────────────────────────────────────┘
```

Header: `3 packs · 1.1 GB on disk · 210 GB free`.

**"Last used: never" is the feature.** One timestamp per pack, written when
`synthesize()` picks a voice from it, kept in a small json beside the cache.
It turns "which of these can I safely delete" from a guess into a fact. It is
the single cheapest thing on this page and probably the most useful.

A file inside an installed pack that fails its checksum shows **Repair**,
which re-fetches that file only.

## Growing the catalogue

`KNOWN_VOICES` holds two Piper voices. Moving it to a shipped, version-pinned
`piper_voices.json` with the sha256 and size of each file turns the tab into
a proper picker: filter by language, install, remove.

Two rules this must not break:

- checksums stay **pinned in the repo**, never fetched at run time;
- `list_voices()` still does no I/O outside its own directory, so a big
  catalogue costs a page load nothing.

This is the part that makes "I will re-download it if I need it" real rather
than a promise. It is also the largest piece of work, and it can land after
the rest.

## Order of work

1. `packs.py` — group `assets()` into packs, per engine. Read-only. Plus
   `/api/packs`.
2. Remove: `POST /api/packs/{id}/remove`, path-guarded, confirm-gated.
3. Voices tab redraws as cards. Install, Remove, Repair, last-used.
4. `voice_for_lang()` gains the "still installed" check; `/api/speak`
   answers 409 with the pack.
5. Quick dropdown: separator, `+` pack rows, the confirm sheet, the snap-back.
6. The Piper catalogue.

Steps 1–5 are the thing the user asked for. Step 6 is the one that makes it
worth having.

## What this must not do

- Rewrite `clipboard.json` on a removal.
- Delete anything outside `downloads.CACHE_ROOT`.
- Offer to remove the last pack that serves a language, without saying so.
- Show a voice in the Quick box that cannot speak when picked.
