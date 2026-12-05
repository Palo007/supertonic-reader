# Prompt templates — rework plan

Mockup: `docs/prompt-templates-mockup.html` (open it in a browser).

## What is there now

One textarea plus three unnamed slots.

| Piece | Where |
|---|---|
| `nim_prompt` — the live text, the one that is sent | `clipboard.json`, `app.py:1651` |
| `nim_prompt_templates` — exactly 3 strings | `clipboard.json`, `app.py:1652` |
| `#nimPrompt` textarea + `#nimTemplatePick` select + 2 buttons | `static/index.html:750-767` |
| `→ Prompt` / `Save prompt → slot` handlers | `static/index.html:1318-1334` |
| `DEFAULT_PROMPT` — the built-in text | `summarize_nim.py:42` |
| `build_prompt()` — fills `{sentences}` / `{lang}` | `summarize_nim.py:61` |
| `_history_slot_and_model()` — guesses the slot by string match | `app.py:3460` |

Shared by all three AI lanes (NIM, Google, local) — one pool, decision D3.

## Why it is clumsy — eight faults

1. **Two homes for one thing.** The textarea is the prompt. The slots are a
   separate copy buffer. Nothing says which slot the textarea came from.
2. **Loading destroys your work.** `→ Prompt` overwrites the textarea. No
   confirm, no undo. Unsaved edits are gone.
3. **Saving destroys a slot.** `Save prompt → slot` overwrites silently.
4. **Slots have no names.** "Slot 1 / 2 / 3". To find out what is in one you
   must load it — which is fault 2.
5. **Three, forever.** No add, no delete. A slot can only be overwritten.
6. **The built-in is invisible.** An empty box means "use the built-in", and
   that rule lives only in the placeholder text. You cannot read the default,
   and you cannot start a new prompt from it.
7. **Two clicks for one act.** Pick in the dropdown, then press a button.
8. **History guesses.** `_history_slot_and_model()` compares the sent prompt
   against the current 3 slot strings. Edit a slot and every old row silently
   relabels. Two identical slots always resolve to the lower number.

## The new shape

A named list, one active item, and the built-in is row zero.

```json
"prompt_templates": [
  { "id": "t_7f3a", "name": "Bullet brief", "text": "...", "created": 1757600000 }
],
"prompt_active": "t_7f3a",
"nim_prompt": "...",
"nim_prompt_templates": ["...", "", ""]
```

`nim_prompt` and `nim_prompt_templates` stay, **written as a mirror** of the
new list — exactly the pattern `voice` / `voices` already uses in this repo.
That is what keeps the change cheap:

- `app.py:3696`, `:3726`, `:3757` (the three summarize lanes) read
  `settings["nim_prompt"]` and need **no change at all**;
- `speak_clipboard` and the jobs lane need no change;
- an older `clipboard.json` still loads.

`prompt_active: ""` means the built-in. The built-in is never in the list and
can never be edited or deleted.

## The new UI

One dropdown, one textarea, four small buttons.

```
Prompt template   [ Built-in (default)      v ]  [+ New] [Copy] [Rename] [Delete]
                  ┌──────────────────────────────────────────────────────────┐
                  │ Summarize the text contained within the <source_text>     │
                  │ tags in approximately {sentences} sentences ...           │
                  └──────────────────────────────────────────────────────────┘
                  Built-in prompt. Read-only — type to make your own copy.
```

Rules:

- **Picking a template makes it active.** One act, not two. The old
  `→ Prompt` button is gone.
- **Typing saves.** Edits go to the active template after a short debounce,
  the same way every other field on this page already saves. The old
  `Save prompt → slot` button is gone, and so is fault 3.
- **The built-in is shown, in full, read-only.** Typing into it creates
  `Built-in (copy)` and switches to it. That is the only way to lose the
  default view, and it cannot lose the default itself.
- **Delete asks once**, then falls back to the built-in.
- **Rename is inline**, in the dropdown row. A name is 1–40 characters.
- **Cap 20 templates.** Enough that nobody meets it; small enough that the
  dropdown stays a dropdown.
- Hints go in their own `#promptHint`, not `#nimHint` — today the template
  messages clobber the provider hint.

## History stops guessing

`/api/history` gains `prompt_id` and `prompt_name`, stamped at write time by
whoever is sending the prompt. The badge shows the name.

`_history_slot_and_model()` keeps its string matcher **only** for rows that
carry no `prompt_id` — old rows still read back with their old label, the same
way `_read_history_body()` handles pre-split rows.

## Migration, one pass at load

`_normalize_settings()` (`app.py:1714`) does it:

1. `prompt_templates` present → nothing to do.
2. Absent → build it from `nim_prompt_templates`, skipping blanks, named
   `Slot 1` … `Slot 3` (the user's own words for them).
3. If `nim_prompt` equals one of those, that one becomes active.
4. Else if `nim_prompt` is non-empty, add it as `My prompt` and make it active.
5. Else active is `""` — the built-in.

Nothing is thrown away, and the file is only rewritten on the next save.

## Work items

| # | What | Files | Size |
|---|---|---|---|
| 1 | New settings keys, validation, migration | `app.py:1629,1651,1714,1913` | M |
| 2 | Mirror write — keep `nim_prompt` correct | `app.py` `_normalize_settings` | S |
| 3 | Expose `DEFAULT_PROMPT` on `/api/config` so the page can show it | `app.py`, `summarize_nim.py` | S |
| 4 | Replace the UI block | `static/index.html:750-767` | M |
| 5 | Replace the handlers; debounced save; no load/save buttons | `static/index.html:1318-1334` | M |
| 6 | Stamp `prompt_id`/`prompt_name`; keep the old matcher as fallback | `app.py:3460,3446` | M |
| 7 | Tests | see below | M |

### Tests to change

`tests/test_nim_api.py:51-67` and `tests/test_nim_ui_wiring.py` pin the old
three-slot shape. `tests/test_google_ui_wiring.py:61-63` counts
`nim_prompt_templates:` twice in the HTML — that count changes.

New tests: migration from a 3-slot file; the mirror keeps `nim_prompt` equal
to the active template's text; delete falls back to the built-in; a history
row with `prompt_id` uses the name and one without still string-matches.

## Not in scope

- Per-provider prompts. D3 said one shared pool; this keeps it.
- Prompt variables beyond `{sentences}` and `{lang}`.
- Sharing or importing templates.
