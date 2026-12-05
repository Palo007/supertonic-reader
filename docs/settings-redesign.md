# Settings redesign — research and two proposals

Status: **proposal only.** Nothing is implemented. Three doors into one
list: a **page** (mouse), a **drawer** (`Ctrl+,`) and a **palette** (`Ctrl+K`). Mock-up:
`docs/settings-redesign-mockup.html` (open it in a browser).

Scope agreed with the user on 2026-09-18:

- the web page stays the only place settings are edited, but it must be
  **fully usable from the keyboard** — no mouse needed;
- **new ideas are allowed**, not only a re-layout.

---

## 1. What is actually there today

Counted, not guessed: **47 settings controls**, over five tabs plus the header.

| Tab | Lines in `static/index.html` | Settings controls |
|---|---|---|
| Quick | 712–957 | 27 |
| Long text | 958–1013 | 4 |
| Dictionary | 1014–1067 | 2 |
| Voices | 1068–1186 | 8 |
| History | 1188–1249 | 5 |
| header | 692 | 1 (theme) |

`clipboard.json` holds **35 keys**. Three more preferences live in
`localStorage` (`tts.dictSort`, `tts.histRich`, `tts.summarizeCardOpen`), and
four hotkeys live in `clipboard.json` with **no UI at all**.

## 2. Seven faults, each measured

1. **Three folds deep.** `optsCard` (closed) → `summarizeCard` → `aiCard`
   (closed). The prompt box and the API keys sit inside all three. A reader
   must open two folds to find the thing that decides what the summary says.
2. **Four settings exist twice.** Quick and Long text each have their own
   Language, Voice, Speed and Quality (`lang`/`llang`, `voice`/`lvoice`,
   `speed`/`lspeed`, `steps`/`lsteps`). Two screens can show two answers for
   one question, and nothing on either screen says which one is in force.
3. **Settings sit inside a work screen.** The Quick tab holds the text
   editor, the Speak button *and* 27 settings. The thing you use every read
   and the thing you set once a month share one column.
4. **The hotkey lane's own settings hide in the Quick tab.** The reading card
   (`overlay_*`) only ever appears over another window, yet it is set under
   "More options" beside the summarizer.
5. **No search.** 47 controls, no box to type "overlay rows" into.
6. **No default line.** Nothing says which values you changed, and nothing
   puts one back. `clipboard.default.json` exists but the page never shows it.
   It is also **stale** — it is missing 12 keys the app now writes.
7. **Two stores, one idea.** Server settings and browser view preferences are
   never shown together, so "my settings" is not a thing a reader can see.

## 3. What both proposals share

- **One home for settings.** Work screens keep only what you touch *during* a
  read: Language, Voice, Speed. Everything else moves out.
- **Groups by lane, not by file.** Reading · Ease-in · Word highlight ·
  Reading card · Text handling · Summarize · AI providers · Hotkeys ·
  History & view.
- **A changed dot and a Reset on every row**, and a "3 changed" count with
  "Reset all". The default comes from the server, so it is always true.
- **Profiles** — save the current set under a name (Work, Article, Night) and
  switch with one key. This is a new file, `profiles.json`, untracked user
  state, and it goes in `conftest.USER_STATE`.
- **Hotkeys become editable** for the first time.
- **The duplicate is removed.** Long text says "Use my reading settings" and
  offers per-job overrides only when you ask for them.
- **Browser view preferences are shown in the same list**, marked
  "this browser only", so one screen is the whole truth.

## 4. Option A — the settings drawer

`Ctrl+,` slides a panel in over whatever you are doing. A rail of groups on
the left, rows on the right, a search box focused the moment it opens.

- You navigate by **place**. The rail is always the same shape, so the reading
  card setting is always in the same spot.
- Keyboard: type to filter · `↑ ↓` row · `← →` slider or choice ·
  `Space` toggle · `Tab` rail ↔ rows · `Esc` close.
- It opens **over** the read, so you can change a setting without leaving the
  sentence you are on.

Best when you half-remember where a thing lives.

## 5. Option B — the command palette, and one flat page

`Ctrl+K` opens a palette. You type `rows`, and the control for
"Reading card rows" appears **inside the palette**. You set it and press
`Esc`. You never go anywhere.

Behind it, a **Settings tab that is one flat scroll with no folds at all** —
sticky group headers, a mini-map down the left, and an "Only changed" switch.

- You navigate by **name**. Nothing is hidden, so nothing has to be found.
- The palette also runs actions (Speak, Stop, Open Dictionary), so it is one
  key for the whole app.

Best when you know what the thing is called. Worse the first week.

## 6. Which one I would build

**Option A, with the `Ctrl+K` palette built in the same go.** Section 6b
describes that shape; the mock-up opens on it.

The drawer is the safer base: it gives a fixed place for 47 things, it is what
a reader expects, and it can be built without touching any read path. The
palette is a *shortcut into that same list*, so it costs almost nothing once
the list exists — and it is what makes the daily trip four keys instead of a
hunt.

Option B's flat page is the part of B I would keep from day one: no nested
`<details>`, ever. That fault is the biggest one on the list.

## 6b. A + K — what the two doors look like together

This is the shape the mock-up now opens on (`A + K · both`).

**One room, two doors.**

| Door | Key | For |
|---|---|---|
| The drawer | `Ctrl+,` | browsing — you half-remember where a thing is |
| The palette | `Ctrl+K` | jumping — you know what a thing is called |

**One index.** Both draw from the same list and the same row component. A
setting cannot be findable in one and missing from the other, and a row
cannot look different in the two places. That is the only reason having two
doors is safe rather than a second mess.

**The palette hands over to the drawer.** This is the decision that makes the
pair worth more than either half:

- `← → Space` edit the value **inside the palette**. You never leave.
- `Enter` **closes the palette and opens the drawer on that row**, in its
  group, with a ring drawn round it for a moment.

So the fast door teaches the slow one. Every jump shows you where the thing
lives, and after a week you know the map without ever having been shown it.
Each palette row already prints its home — `Settings › Reading card (hotkey)`
— so the lesson starts before you press anything.

**The palette opens on Recent.** Empty query lists the last five settings you
changed, then the three commonest actions. In practice you change the same
four or five things, so the usual trip is `Ctrl+K` `↓` `→` `Esc` — four keys,
no typing, no reading.

**The palette also runs actions**, not only settings: Speak, Stop, Open
Dictionary, Reset all, switch profile. One key for the whole app.

**Only one is open at a time.** `Ctrl+K` inside the drawer closes the drawer.
There is never a search box floating over a search box.

Cost on top of plain Option A: the palette is **one small surface** — an
overlay, a text box, and a list that reuses the row already built for the
drawer. It is the cheapest thing on the list below, which is exactly why it
is worth doing in the same go rather than later.

## 6c. Does the drawer earn its place next to the palette?

Yes, and the reason is one sentence: **a palette answers a question, a drawer
answers a situation.** A palette needs you to already know the word. Three of
the four things a reader does with settings do not start with a word.

### Workflow 1 — the drawer wins: you know the symptom, not the name

> "When a read starts it feels like it is rushing. I want it gentler."

In the palette you must type something. `rush`? nothing. `start`? nothing.
`gentle`, `slow`, `beginning` — nothing. The setting is called **Ease into
fast speech**, and it is stored as `ramp_*`. You cannot search for a word you
do not have.

In the drawer you read ten group names down the rail. One of them says
**Ease into fast speech**. You are there in one glance, no typing.

This is the common case, not the rare one. You feel a symptom; the app has a
name. The rail is the translation table between the two.

### Workflow 2 — the drawer wins: several settings are really one setting

> "Turn on summarizing with Gemini."

That is **four** rows, and they only make sense together:

1. Summarizer → `google`
2. Google key → paste it
3. Google model → `gemini-3.6-flash`
4. Prompt template → pick one

In the palette that is four separate trips: open, type, set, close — times
four. And nothing tells you the other three exist. Set only the algorithm and
the read fails with an empty key, and the failure is a *fallback* — you get an
LSA summary and a warning you may not read.

In the drawer they are one card, in order, on one screen. You do the job once.

The same shape repeats all over this app: ease-in is three rows where the
threshold is **also** the opening speed; the reading card is on + rich + rows;
word highlight is an outer gate plus a timing mode.

### Workflow 3 — the drawer wins: a setting that is switched off by another

> "I turned on Accurate word timing and nothing changed."

`word_timing_accurate` does nothing while `word_highlight` is off. In a
palette you see one row with no parent in sight, you flip it, and the app
ignores you — silently.

The drawer shows the parent **on the line above**, and the child greyed with
`off — Highlight each word as it is read`. The mock-up now draws this, so you
can see it: open the drawer on **Ease into fast speech**.

A palette cannot do this honestly. The explanation *is* the neighbouring row.

### Workflow 4 — the drawer wins: "what have I changed?"

The rail carries a count per group — `● 2` — and each row carries a dot. You
sweep ten groups in one look and press Reset where you want. A palette can
only answer one question at a time, so "what did I change" is not a question
you can ask it at all.

### Workflow 5 — the palette wins, clearly

> Mid-read: "a touch slower."

`Ctrl+K`, `↓`, `←`, `Esc`. Four keys, no screen change, the sentence keeps
playing. Opening a drawer for this would be a whole panel over your text for
one notch of a slider.

This is the trip you make twenty times a day — which is exactly why the
palette is worth building, and exactly why it cannot be the only door.

**If I could build only one, I would build the drawer** — the palette with no
drawer behind it has no home to point at, and `Settings › Reading card` would
be a label for a place that does not exist.

The full split is at the end of section 6d, once the palette has had the same
five workflows.

## 6d. And does the palette earn its place next to the drawer?

Yes, and for the mirror reason: **the drawer costs you your place.** Opening it
replaces what you were looking at, and for most trips what you were looking at
*is the thing you are adjusting*.

### Workflow 1 — the palette wins: change it without losing the read

> Three minutes into a 20-minute article at 1.8x. This paragraph is dense.
> A touch slower, just for now.

The thing on your screen is the reading view — the sentence lighting up word
by word. That is what you are working with.

Open the drawer and it covers it. You are now tuning a slider while blind to
the one thing that tells you whether the slider is right.

The palette is a small box in the middle. The read never stops, the text stays
visible around it, and the trip is `Ctrl+K` `↓` `←` `Esc`. You hear the change
while you are still making it.

This is the trip you make twenty times a day. Everything else in this section
is rarer than this one.

### Workflow 2 — the palette wins: you know the name, not the group

This is the exact mirror of the drawer's workflow 1.

> "Where is the 5000-character limit?"

You know what it is called. You do not know where it lives. Is it **Reading**?
**Text handling**? **Long text jobs**? In the drawer you open two or three
groups and read them.

In the palette you type `max`. It is there, and the row **tells you the group**
— `Settings › Reading`. You got the answer *and* the map, in five keystrokes.

So the two doors fail in opposite directions, which is why neither one alone
is enough:

| you have | you lack | use |
|---|---|---|
| the feeling | the name | the **drawer** — read the rail |
| the name | the place | the **palette** — type it |

### Workflow 3 — the palette wins: the same change, again

You do not touch 39 settings. You touch four or five, over and over.

The palette opens on **Recent** — the last five you changed, before you type
anything. So the usual trip is `Ctrl+K` `↓` `→` `Esc`: **no typing and no
reading at all.**

The drawer cannot do this. It is a map, and a map is the same shape every
time — which is its strength for finding things, and its cost for repeating
things. It makes you walk the rail again for the setting you changed thirty
seconds ago.

### Workflow 4 — the palette wins: the thing is not a setting

> "Stop." · "Read this." · "Switch me to my Night profile." · "Open the
> Dictionary."

A drawer is a place where **values** live. "Stop" is not a value, so it has no
row to sit in. The drawer cannot hold any of these, in principle, not just in
this design.

The palette can, because a palette is a list of *things you can do*, and a
setting is only one kind of those. That makes it **one key for the whole app**
rather than one key for the settings.

This is real in the mock-up now: `Ctrl+K`, type `night`, `Enter` — the profile
chip moves to Night and the palette closes. One trip.

### Workflow 5 — the palette wins: you only want to look

> "Did I ever put the Google key in?"

Type `google`. Read `•••• set`. `Esc`. Two seconds, nothing on screen moved,
you never left the page you were on.

The drawer would slide a full panel over your work, blur it, and put it back —
to show you one word. That is a bad trade, and you will make it often: half of
all settings trips are a *check*, not a change.

### Workflow 6 — the palette wins: the window is small

`run.bat` opens the app in a `neutralino-win_x64.exe` window, and people keep
that window narrow beside whatever they are reading. The drawer is 760 px, so
in a narrow window it is not a drawer at all — it is the whole screen, and its
group rail is the first thing that has to be dropped.

The palette is a centred box that leaves the page visible around it. It is the
same size in every window.

### What the palette is honestly bad at

Worth writing down, because it is the whole argument for the hand-over:

- **It has no shape.** An empty palette teaches nothing. A reader who only
  ever uses `Ctrl+K` never learns what the app has.
- **It cannot show a neighbour.** The reason a setting is greyed out is the row
  above it, and a palette has no row above it.
- **New settings stay invisible.** Nobody searches for a thing they do not
  know exists.

All three are fixed by the same thing: `Enter` hands you to the drawer, and
every palette row prints the group it lives in. The palette is the fast door
*into a place*, not a replacement for the place.

### The full split

Every scenario from both sections, plus the ones each side made me think of.

| the situation | drawer | palette |
|---|---|---|
| you know the name, not the place | slower — you hunt groups | **five keystrokes, and it names the group** |
| you know the feeling, not the name | **read ten group names** | fails — you cannot type a word you lack |
| one setting, quickly | slower | **faster** |
| the same setting, again | walk the rail again | **Recent: no typing at all** |
| a job made of 4 settings (add Gemini) | **one card, in order** | four separate trips |
| a setting a parent switched off | **greys it and names the parent** | silent — you flip it and nothing happens |
| mid-read, while the words are on screen | covers the thing you are judging | **small box, read keeps going** |
| just checking a value | a whole panel for one word | **two seconds, nothing moves** |
| "what did I change?" | **a dot per row, a count per group** | cannot ask it at all |
| learning what the app has | **a map of ten groups** | nothing |
| a setting added in a new version | **appears in its group, badged** | invisible — nobody searches for it |
| an action (Stop, Speak, open a tab) | **cannot hold one** | **the only door that can** |
| switching profile | open, find chips, click | **one trip** |
| a narrow window | takes the whole screen, rail drops | **same size in every window** |
| a mouse in your hand | **fine** | fine, but typing is the point |

**The rule of thumb.** Know the *name* → `Ctrl+K`. Know only the *feeling*, or
have a *job* rather than a value → `Ctrl+,`.

Neither list is a subset of the other, and that is the finding. Every row here
is a real trip a reader makes in this app — the two doors are not the same door
at two speeds.

## 6e. Templates in the palette, and one keyboard rule for everything

Two things, and the second is the one that makes the whole design feel like
one thing rather than three.

### Values are searchable, not only setting names

You do not think "Prompt template". You think **"Bullet brief"** — because you
named it.

So the palette indexes **three kinds of row**, and a named thing you asked for
by name ranks first, because it is the most specific answer there is:

| kind | example | `Enter` does |
|---|---|---|
| a **value** | `Bullet brief` · `Night` · `piper:en_US-lessac-medium` | **uses it**, closes |
| an **action** | `Stop` · `Reset every setting` | runs it, closes |
| a **setting** | `Prompt template` · `Speed` | takes you to its control |

A value row prints what it belongs to (`PROMPT TEMPLATE`) and whether it is
already `in use`. `Alt+Enter` on a value opens the **parent setting** in the
drawer instead — that is how you go from "use Bullet brief" to "edit the text
of Bullet brief".

So the two template trips are:

- **switch template** → `Ctrl+K`, `bullet`, `Enter`. Done, three keys of
  typing.
- **edit template** → `Ctrl+K`, `prompt`, `Enter` → the drawer opens on
  **Summarize**, with `Prompt template` selected and `Prompt text` on the very
  next row. The second row is the reason this lands you in the drawer and not
  in a box: editing a template is a *job*, and its neighbours are part of it.

The same shape serves voices, mixes and profiles with no new code — they are
all "a setting whose value is a name you chose".

### One rule: **Enter goes in, Esc comes out**

```
  palette row  --Enter-->  drawer row  --Enter-->  the control itself
  palette      <--Esc----  drawer      <--Esc----  the control
```

Nothing else has to be remembered. Esc is never a key you have to be brave
about: it always steps back exactly one level, and **Esc inside a control does
not close the drawer**.

**Level 1 — browsing.** The row is selected and has real focus.

| key | does |
|---|---|
| `↑` `↓` | move row |
| `←` `→` | nudge the value **without entering** — one slider step, next choice |
| `Space` | flip a switch |
| `Enter` | **open the control** (level 2) |
| `Esc` | close the drawer |
| any letter | jumps to the search box and starts filtering — you never aim at it |

`← →` matters: for a slider, a switch or a short dropdown you never need
level 2 at all. That is the twenty-times-a-day trip, and it stays two keys.

**Level 2 — editing.** The control has **real DOM focus**. And here is the
design decision: **we define almost nothing.**

| control | what happens, and who decides it |
|---|---|
| dropdown | the list drops open; `↑↓` walk it, `Enter` picks, `Esc` reverts — **the browser** |
| text / key | caret in the box, `Ctrl+A`, `Home`, selection — **the browser** |
| slider | `←→` fine step, `Home`/`End` min and max, `PageUp`/`PageDown` — **the browser** |
| switch | `Space` — **the browser** |
| hotkey | starts listening for a combination — ours, because nothing standard exists |

We claim exactly **two** keys back: `Enter` commits and returns to level 1,
`Esc` returns to level 1 keeping the value. Everything else is left alone on
purpose. A settings screen that invents its own text-editing keys is a
settings screen you have to learn; this one borrows the keys you already know.

A pill in the drawer footer reads `browsing` or `editing`, and the hint line
beside it changes with the level — so the mode is never something you have to
infer from a cursor.

### Why the hand-over stops at level 1, not level 2

The palette could drop you straight inside the control. It does not, and the
reason is workflow 2 of section 6c: **you were shown the row so you could see
its neighbours.** Landing inside the dropdown hides them.

So `Ctrl+K` `template` `Enter` `Enter` is four presses to a live control, and
the third one is the one that shows you where you are.

### Three real bugs this shook out, all of them keyboard-only

Written down because each one is invisible on screen and fatal to a
keyboard user, and all three will exist in the real page too:

1. **`requestAnimationFrame` never fires in a hidden window.** The hand-over
   moved focus inside an rAF. The app runs in a WebView2 window that is
   hidden whenever it is not in front, so the focus move silently never
   happened — everything *looked* right and no key answered. `setTimeout`.
   The speed ramp already learned this; it is now bitten twice.
2. **Re-rendering the list destroys the focused row.** Pressing `↓` rebuilt
   the rows, the focused element stopped existing, and focus fell to
   `<body>` — so the *next* key went nowhere. Focus has to be put back on the
   replacement after every render.
3. **A focus set on a timer must be cancellable.** The palette focuses its
   input 60 ms after opening. Hand over to the drawer inside that window and
   the late timer steals focus back to a box that is no longer on screen. One
   shared timer handle, cleared by whoever opens next.

These are the kind of fault that a click-through test never sees. Whatever is
built, the keyboard path needs its own test — a node-run block over the key
map, the same arrangement as the speed-ramp mirror.

## 6f. A long list is not a dropdown

Caught by the user looking at the mock-up: the Voice row offered four choices.
That was fake data in the mock-up and **not** a limit anywhere in the app — but
it hid a real gap, so the mock-up now carries a realistic list and a control
that can face it.

### First, the fact: there is no cap, and the real list is 68 long

Measured on this machine, 2026-09-18, with
`.venv/Scripts/python.exe -c "import app, engines; ..."`:

| engine | voices offered today |
|---|---|
| `supertonic` | 12 (10 built in + saved mixes) |
| `piper` | 2 |
| `kokoro` | 54 |
| **total in `#voice`** | **68** |

Nothing slices or caps that list. `buildVoiceSelectors()` in
`static/index.html` builds one `<optgroup>` per engine and one `<option>` per
voice, with no filter and no count limit, and `/api/config` returns
`eng.voices_with_mixes()` in full for every engine.

The one real filter is **"installed on disk"**, and it lives in each adapter's
`list_voices()` — the contract in `engines/base.py` says it must not hit the
network. `engines/piper.py` globs `voices_dir` for `*.onnx`, which is why Piper
shows **2** and not the **176** in `engines/piper_voices.json`. So the list is
not small by policy; it is small because you have not downloaded the rest. Do,
and this row becomes 242 long.

`#voice` also appends rows for *missing* downloadable packs, so it is already
longer than 68 on screen. `#lvoice` in the Long-text tab stays install-only —
another quiet way the two duplicate controls disagree (fault 2 in section 2).

### Why a `<select>` is the wrong control here

A native dropdown is fine for three choices and useless for twenty:

- **it cannot be searched.** On Windows a long `<select>` is a scrolling strip
  with first-letter jumping and nothing else;
- **it cannot be grouped or tagged.** `piper:sk_SK-lili-medium` and
  `kokoro:af_heart` read as noise in one flat column; the engine and the
  language are the two things you actually choose by;
- **it cannot say "this one is in use now"** beyond a highlight you lose the
  moment you scroll;
- **it only grows.** 68 today, 242 once the Piper catalogue is installed, plus
  every mix you name yourself.

### The picker: the palette, scoped to one setting

So for a long list, level 2 does **not** open a dropdown. It opens a picker —
a search box, a filtered list, a count, and one row per choice with its engine
as a tag and `in use now` on the current one.

It is deliberately the **same component and the same keys** as the palette:
`↑↓` move, `Enter` chooses, `Esc` keeps what it was, typing filters. So it is
not a fourth thing to learn — it is `Ctrl+K` pointed at one row.

The trip becomes: `Ctrl+K` `voice` `Enter` `Enter` `sk` `Enter` — from
anywhere in the app to a Slovak Piper voice, without touching the mouse and
without ever seeing the other 21.

`PICK_AT = 8` is the rule: a list longer than eight gets a picker whether it
asked for one or not, so a setting that grows past the line is upgraded by
arithmetic rather than by somebody remembering.

### What this does not change

`Enter` goes in, `Esc` comes out — unchanged. The picker *is* level 2 for
these rows. `← →` at level 1 still steps through the list in place without
opening anything, so a two-key nudge to the next voice still works.

The real Voices tab stays where it is. It does more than pick — it installs,
deletes, shows licences and builds mixes. The picker is for **choosing**; the
tab is for **managing**. The picker's footer should link to it.

## 6g. The third door: a full Settings page for a mouse

The drawer and the palette are both opened by a key. A mouse has neither, and
a reader with one hand on a mug has neither either. So **Settings is also a
tab**, reached by a gear that is on screen at all times.

Three doors, one room:

| door | opened by | for |
|---|---|---|
| the page | the **⚙ Settings** tab | a mouse, a long sit, reading it all |
| the drawer | `Ctrl+,` | keyboard, over your work, without leaving it |
| the palette | `Ctrl+K` | you already know the name |

### It is the same list, not a second one

The page renders from the same index and the same row component as the other
two. So there is no second place a setting could be missing from, no second
place a value could be shown differently, and no second thing to keep in step
when a setting is added. This is the same rule that made two doors safe in
6b; it is the only reason a third is safe too.

### What the page does differently, and why

- **Nothing is behind a hover.** The drawer reveals `Reset` on hover, because
  it is a dense list you fly through. On the page every action is visible —
  a hover is not a thing a touch screen has, and a `Reset` you cannot see is
  a `Reset` you do not know exists.
- **Nothing is behind a fold.** One scroll, every group, sticky headers, and a
  clickable mini-map down the left. That is fault 1 of section 2 answered
  literally: there is nowhere left for a setting to hide.
- **Bigger rows.** Click targets, not keyboard targets.
- **The whole toolbar is visible**: search, `Only changed`, the changed count,
  `Reset all`, and the profile chips — all reachable with one click each.
- **Each group has an anchor** (`#f_reading`), so a link can point at one.

### The doors lead to each other

- the drawer's footer has **Open the full page ↗**, and it lands on the group
  you were already reading — three views of one list is only an idea if they
  put you in the same place;
- the palette has **Open the settings page** as an action;
- the page is a tab, so the browser's own Back works on it.

### One control for a long list, in all three

A long list (`Voice`, `Language`) is drawn the same way everywhere: **a button
showing what is chosen**, which opens the picker from 6f. Click it with a
mouse, or press `Enter` on it with the keyboard — the same searchable list
comes up either way.

That replaced a native `<select>`, which was the wrong control twice over: no
search for the keyboard, and a 68-row scrolling strip for the mouse.

## 7. What it would cost

| Piece | Where | Risk |
|---|---|---|
| Move 27 controls out of the Quick tab | `static/index.html` | low — ids unchanged, so every existing JS read still works |
| Drawer, rail, search, keyboard map | `static/index.html` | medium — new, but display only |
| `Ctrl+K` palette + the Enter hand-over | `static/index.html` | low — reuses the drawer's row and index |
| Value rows (templates, voices, mixes, profiles) in the palette | `static/index.html` | low — one more index over lists already in `/api/config` |
| The two-level key map + a node test over it | `static/index.html`, `tests/` | medium — keyboard-only faults are invisible on screen (6e) |
| The picker for long lists (Voice, Language) | `static/index.html` | low — one component, used by all three doors (6f) |
| The full Settings page + the ⚙ tab | `static/index.html` | low — same index and row, laid out flat (6g) |
| Changed dot + Reset per row | `GET /api/config` gains `setting_defaults` | low |
| Profiles | new `profiles.json`, `/api/profiles`, `conftest.USER_STATE` | medium — it is user state, so the first rule in `CLAUDE.md` applies |
| Hotkey editor | `/api/settings` gains `hotkeys` | medium — a bad key can only be caught when `speak_clipboard` restarts |
| Remove the Long-text duplicate | `static/index.html` | low |
| Refresh `clipboard.default.json` | repo | low |

Tests to add: a node-run block for the keyboard map (same arrangement as the
speed-ramp mirror), and a server test that `setting_defaults` matches the
`Settings` model field for field — so the default line can never drift.
