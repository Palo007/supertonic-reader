# Voice library — build plan (option B)

The design is in [voice-library-concept.md](voice-library-concept.md). This is
the scope, split into three sessions, with the prompt to start each one.

The roadmap already has an item 18 (the uroman table), so this ships as
**item 18** in `docs/roadmap.html`. The session names below are unchanged.

## What the research settled

Two facts that were unknown when the concept was written, now checked against
the live sources:

1. **`rhasspy/piper-voices` ships a manifest.** `voices.json` at the repo root
   lists **176 voices across 52 languages**, each with every file's
   `size_bytes` and `md5_digest`. 14 x_low, 26 low, 122 medium, 14 high.
2. **sha256 is reachable without downloading the models.** The HuggingFace
   tree API returns `lfs.oid` for LFS files, and that oid **is** the sha256:

   ```
   GET /api/models/rhasspy/piper-voices/tree/main/sk/sk_SK/lili/medium
   -> sk_SK-lili-medium.onnx  lfs.oid = d8e21603…015526   (63 201 294 bytes)
   ```

   That is byte for byte the sha already hardcoded in `engines/piper.py`.

   The `.onnx.json` is **not** an LFS file, so its `oid` is a git sha1, not a
   sha256. Those are ~5 KB each, so the generator fetches all 176 of them and
   hashes them locally. `MODEL_CARD` keeps no checksum, as it does today.

   **Total network cost to build the whole catalogue: about 1 MB.** Not 11 GB.

3. **The Voices tab already has the store shell.** `paneVoices` carries a
   search box, a language filter, an engine filter, a card grid and one shared
   `<audio>` for samples. Uninstalled voices go into that same grid. There is
   no new page to design.

## Session A — packs and remove (backend)

New file `packs.py`. It is a **view over** `downloads.py`, not a replacement:
`_downloads.assets()` stays the source of truth for every file.

- `Pack`: `id`, `engine`, `kind` (`"engine"` or `"voice"`), `label`,
  `asset_names`, `voice_ids`, `languages`, `licence`, `bytes_total`,
  `bytes_on_disk`, `state`, `last_used`.
- `state` is `installed` (every asset present), `partial` (some present, or a
  `.part` on disk), or `missing`.
- Grouping: supertonic, kokoro and aligner are **one pack each**. Piper splits
  **one pack per voice**, keyed on the asset-name prefix before `.onnx`.
- `last_used`: `CACHE_ROOT/usage.json`, `{pack_id: iso8601}`, written by
  `packs.touch(pack_id)` from `app.synthesize()`. A missing file means
  "never", which is a normal state, not an error.

Endpoints:

```
GET  /api/packs                  {offline, busy, free_bytes, cache_root, packs:[…]}
POST /api/packs/{id}/install     -> existing _downloads.start()
POST /api/packs/{id}/remove      {confirm: true}
```

`/api/models` and `/api/models/download` stay exactly as they are. Nothing
that works today changes.

`packs.remove()` rules, in order:

1. 409 while `_downloads.busy()`, or while a job holds that engine.
2. Resolve every path from the pack's assets. **Assert each resolved path is
   under `downloads.CACHE_ROOT.resolve()`** and raise if not.
3. `unlink()` each file and its `.part`. Never `rmtree`, never a glob.
4. `engines.get(...).rescan()`.
5. Return `{removed: [...], freed_bytes: N}`.
6. **Never open `clipboard.json`.**

Also in this session, because it is the same blast radius:

- `voice_for_lang()` steps 1 and 2 gain "…and the voice is still installed".
  Step 3, the stand-in, already covers the gap, and the existing rule that a
  stand-in is never written back is exactly what is wanted.
- `/api/speak`, the jobs path and `speak_clipboard` answer **409** — not 400 —
  for a voice whose pack is gone, with `{pack, pack_label, bytes}` in the body
  so the page can offer the download.

Tests: `tests/test_packs.py` (grouping, state, no I/O outside the cache dir),
`tests/test_pack_remove.py` (path guard, `.part` removal, idempotent, busy
409, **`clipboard.json` byte-identical after a remove**), and new cases in
`tests/test_voice_per_language.py` for the uninstalled-voice fallback.

## Session B — the tab and the dropdown (UI)

**Voices tab.** `renderModels()` becomes `renderPacks()`. One card per pack:
name, size, voice count, languages, licence, `Last used: …`, and an Install /
Remove / Repair button. Remove asks first and names what it frees. The
existing per-file rows move under a `Details` toggle — they are still the only
place that shows "unpinned, trusted by size only". Header line:
`3 packs · 1.1 GB on disk · 210 GB free`.

**Quick dropdown.** Installed voices as now. Then a separator, then one row
per **missing pack** — never one row per missing voice, or Kokoro alone adds
54 greyed lines:

```
  ─────────────────────────────
  + Kokoro — 54 voices, 337 MB
  + Browse more voices…
```

A `+` row does not change the voice. It opens a confirm sheet. Decline snaps
the box back to `LAST_PICK` if that is still installed, else to whatever
`voice_for_lang()` answers. **The box must never show a voice that cannot
speak when picked.** Offline mode still lists the `+` rows, marked "offline",
with no download offer — knowing a voice exists is useful even when fetching
it is not allowed.

Tests: `tests/test_pack_ui_wiring.py`, following the existing
`*_ui_wiring.py` pattern; the snap-back logic extracted and run under **node**,
the way `tests/test_speed_ramp.py` already does it.

## Session C — the catalogue (this is what makes it option B)

`scripts/gen_piper_catalogue.py`, a one-shot generator:

1. read `voices.json` from the piper-voices repo (176 entries);
2. per voice, `GET /api/models/rhasspy/piper-voices/tree/main/<dir>` and take
   `lfs.oid` as the `.onnx` sha256;
3. fetch each ~5 KB `.onnx.json` and sha256 it locally;
4. write `piper_voices.json` — about 60 KB, **committed to the repo**.

Then `engines/piper.py` loads `KNOWN_VOICES` from that file instead of the
two hardcoded entries. `assets()` keeps its exact signature.

Hard rules, both already the project's own:

- checksums are **pinned in the repo**, never fetched at run time;
- `list_voices()` still does no I/O outside its own directory, so a 176-entry
  catalogue costs a page load nothing.

The tab gains an `Installed only / All` switch, and the language filter now
covers 52 languages instead of the 2 on disk.

Tests: `tests/test_piper_catalogue.py` — the json parses, every entry carries
sha256 and size for `.onnx` and `.onnx.json`, no duplicate keys, `assets()`
builds valid `Asset` records for a sample, and — the regression that matters —
**the two voices hardcoded today still come out byte-identical.**

## The four things this must never do

- Rewrite `clipboard.json` on a removal.
- Delete anything outside `downloads.CACHE_ROOT`.
- Let `list_voices()` touch the network.
- Show a voice in the Quick box that cannot speak when picked.

---

# Session prompts

Copy one into a fresh session.

## Prompt for session A

> Read `docs/voice-library-concept.md` and `docs/voice-library-plan.md`, then
> build **session A** of that plan: `packs.py`, the three `/api/packs`
> endpoints, the `last_used` record, the "still installed" check in
> `voice_for_lang()`, and the 409 answer for a voice whose pack is gone.
>
> Do not change `/api/models` or `/api/models/download` — packs are a layer on
> top of `downloads.py`, not a replacement. `packs.remove()` must assert every
> resolved path is under `downloads.CACHE_ROOT` before unlinking, must never
> `rmtree`, and must never open `clipboard.json`.
>
> Write `tests/test_packs.py` and `tests/test_pack_remove.py`, including a test
> that `clipboard.json` is byte-identical after a remove, and add the
> uninstalled-voice fallback cases to `tests/test_voice_per_language.py`.
>
> Run `.venv/Scripts/python.exe -m pytest -q` and show me the real output.
> No UI work in this session.

## Prompt for session B

> Session A of `docs/voice-library-plan.md` is done. Build **session B**: the
> Voices tab redrawn as pack cards, and the Quick dropdown's `+` rows.
>
> `renderModels()` becomes `renderPacks()`; the old per-file rows move under a
> `Details` toggle rather than being deleted. Remove asks first and says what
> it frees.
>
> The dropdown gets a separator and one row per **missing pack**, never one per
> missing voice. A `+` row opens a confirm sheet and does not change the voice;
> declining snaps back to `LAST_PICK` if installed, else to the
> `voice_for_lang()` answer. Offline mode lists the rows marked "offline" with
> no download offer.
>
> Write `tests/test_pack_ui_wiring.py` following the existing `*_ui_wiring.py`
> pattern, and run the snap-back logic under node the way
> `tests/test_speed_ramp.py` does.
>
> Run `.venv/Scripts/python.exe -m pytest -q` with the app open on
> `127.0.0.1:7860` and show me the real output.

## Prompt for session C

> Sessions A and B of `docs/voice-library-plan.md` are done. Build **session
> C**, the Piper catalogue.
>
> Write `scripts/gen_piper_catalogue.py`. It reads `voices.json` from
> `rhasspy/piper-voices` (176 voices, 52 languages), takes each `.onnx` sha256
> from the HuggingFace tree API's `lfs.oid`, downloads and hashes each ~5 KB
> `.onnx.json`, and leaves `MODEL_CARD` unchecksummed as today. Total network
> cost is about 1 MB. Output `piper_voices.json`, committed to the repo.
>
> Point `engines/piper.py`'s `KNOWN_VOICES` at that file, keeping `assets()`'s
> signature. `list_voices()` must still do no I/O outside its own directory.
> Add an `Installed only / All` switch to the Voices tab.
>
> Write `tests/test_piper_catalogue.py`, and make sure it asserts the two
> voices hardcoded today still come out byte-identical.
>
> Run `.venv/Scripts/python.exe -m pytest -q` and show me the real output.
> Then mark item 18 shipped in `docs/roadmap.html`.
