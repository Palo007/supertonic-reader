# History: listen on demand + full text

**Status: shipped.** All four steps below are built and tested. This note is
kept as the reasoning behind them; the rules that must hold from now on live
in `CLAUDE.md` under "History: a small index, the texts beside it".

## What exists today

`history.jsonl` — one JSON object per line, appended under `_history_lock`.
Every record already holds the **full** original (`text`) and the **full**
result (`result_text`), untruncated, capped at 100 000 chars each by
`HistoryIn`.

So the data is already there. Three things are missing:

1. `/api/history` (the list) cuts both fields to 500 chars
   (`_HISTORY_TRUNCATE`), and the card shows that cut text with no sign that
   it was cut.
2. There is no way to play a history entry.
3. `read_history()` loads and parses **the whole file** for every list call,
   including every byte of text it is about to throw away.

---

## Part 1 — Listen on demand

### The rule

One player, one pipeline. Do not build a second audio lane.

`speakAll()` today does: read the editor -> POST `/api/segments` -> fill `P` ->
play. Split it in two:

```
speakText(text, { history: false })   <- new, takes the text as an argument
speakAll()  =  speakText(getEditorMarkdown(), { history: true })
```

Everything downstream (`P.segs`, `P.segText`, window re-POSTs, rich reading
view, voice-per-language) is untouched, because it never knew where the text
came from.

### The card

Each card gets one or two play buttons:

| Button | Plays | Shown when |
|---|---|---|
| Listen to original | `text` | always |
| Listen to result | `result_text` | result differs from original |

Click does:

1. `GET /api/history/{id}` — the full text (the card only holds a preview).
2. `speakText(fullText, { history: false })`.

### Four rules that keep it safe

- **Replay never writes history.** `history: false` is not optional. Without
  it, listening to an entry creates a new entry, and the list grows every
  time you use it.
- **The editor is never touched.** The user's draft stays. A play from
  History only fills the player.
- **One player, so starting a replay stops whatever played.** `resetPlayer()`
  already does this. No new stop logic.
- **The language comes from the text, not the record.** Old records may have
  `lang: null`. `/api/segments` detects on the real text anyway, and
  `applyVoiceForLang()` then swaps the voice. Pass the stored `lang` only when
  it is a real code.

### Where the sound appears — DECIDED: A1

The player UI (`#out`, the rich reading view) lives in the Quick tab.

- **A1 — switch to Quick and play there.** Zero new UI. Risk: the editor above
  still shows the user's own draft while the player reads something else. Fix
  with a strip above the player: "Playing from History — <time>".
- **A2 — a small player inside the History tab.** No confusion, but the rich
  reading view, the progress bar and the word highlight all have to be either
  duplicated or moved.

**Decided: A1** — switch to the Quick tab, plus the strip.

A second, smaller button can offer "Load into editor" for people who want to
edit it — that one does replace the draft, so it asks first.

---

## Part 2 — Full text in the card

`<details>` starts collapsed. Expanding it is the moment to fetch:

- collapsed: show the 500-char preview the list already sent;
- on first expand: `GET /api/history/{id}`, swap in the full text, cache it on
  the card so a second expand costs nothing.

The list item gains `text_len` and `result_len` (plain integers) so the card
can say **"preview — 500 of 4 812 characters"**. Without the length the user
cannot tell a short entry from a cut one.

---

## Part 3 — Is JSON still the right store?

### The honest verdict

JSONL is fine. The payload inside it is not.

The problem is not the format, it is that the big text sits **in the index**.
Every list call pays for it:

| What | Cost today |
|---|---|
| List 20 rows | parse every record in the file, then throw 99 % away |
| Delete one row | rewrite the whole file |
| Prune | rewrite the whole file |

With 13 rows and 84 KB that is invisible. At 30 days of real use — say 1 500
rows averaging 3 KB — the file is ~9 MB and every History tab open parses all
of it.

### Option B1 — split the body out (recommended)

Keep `history.jsonl` as a small **index**. Move the two big fields to sidecar
files, exactly like `jobs/<id>/` already does in this repo.

```
history.jsonl              one small line per entry
history/<id>.txt           the full original
history/<id>.result.txt    the full result (only when it differs)
```

The index line keeps: `id`, `ts`, `origin`, `action`, `algorithm`, `model`,
`prompt_slot`, `lang`, `text_preview` (500), `result_preview` (500),
`text_len`, `result_len`.

Effects:

- a line is now ~700 bytes, so the whole index stays under 1 MB for years;
- `GET /api/history/{id}` opens exactly two small files;
- `delete` removes one line and unlinks two files;
- write order matters: **sidecars first, index line last**. A crash then
  leaves an orphan file, which is harmless. The other order leaves an index
  line pointing at nothing, which is a broken card.
- a startup sweep deletes sidecars with no index line.

Cost: one migration pass that reads the old file, writes the sidecars, and
rewrites the index. Run once, keep `history.jsonl.pre-split` as the undo.

**One regression to name:** search today filters in the browser over the
truncated text. After the split the browser only ever sees the preview, so
search gets worse. Fix by moving search to the server: `/api/history?q=...`
scans the sidecars **only when `q` is present**, so an ordinary list call still
costs nothing.

### Option B2 — SQLite

A real answer to all of it: atomic writes, an index on `ts`, and FTS5 for
search that actually searches the full text.

Against it: the repo has no database code at all, it adds a schema and a
migration and a new class of failure, and the win over B1 only shows up at a
scale a one-person desktop app will not reach. `pronunciation.json` and
`clipboard.json` set the house style, and that style is files.

### Decision

**B1.** Keep JSON. Take the weight out of it. The split is in scope now.

Steps 1-3 do not depend on it, so they land first and the split follows on a
store that is already proven by the new tests.

---

## Suggested order

1. `text_len` / `result_len` in the list item, and the "500 of N" note.
2. Lazy full-text fetch on expand.
3. `speakText()` split, replay buttons, `history: false`.
4. The storage split + server-side search.

Steps 1-3 are self-contained and change no stored data. Step 4 is the only one
that touches the file on disk. Before it runs, copy `history.jsonl` to
`history.jsonl.pre-split` and keep it.
