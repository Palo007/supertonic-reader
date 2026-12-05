# Supertonic TTS

**Hear any text in a natural voice. On your own PC. Free. Offline.**

Select text in any program. Press `Ctrl`+`Alt`+`S`. You hear it in about a second.

No account. No subscription. Your text never leaves your computer.

## Why you will like it

- **One key reads anything.** Select text in a web page, an e-mail or a PDF.
  Press `Ctrl`+`Alt`+`S`. That is all.
- **It starts talking at once.** It reads sentence by sentence. You hear the
  first sentence in about a second, even when the text is very long.
- **Slovak that sounds right.** Soft consonants, long vowels and hard words are
  fixed by a built-in Slovak dictionary. Each fix was checked by ear and by an
  automatic pronunciation tester.
- **Two languages in one text? No problem.** It finds the language of each
  sentence and changes the voice for you. English and Slovak, mixed freely.
- **Too long to listen to? Hear the short version.** `Ctrl`+`Alt`+`A` makes a
  summary and reads it to you. It works offline. AI summaries (Google Gemini,
  OpenRouter, NVIDIA) are optional.
- **Follow along with your eyes.** A small reading card shows the word you hear.
  The browser extension lights up the words right on the web page.
- **Whole books become one MP3.** Drop a `.txt` file into **Long text**. It
  works in the background and survives a restart. Up to about 1,100 pages.
- **You decide how words sound.** Add a word and how to say it in the
  **Dictionary** tab. "napr." becomes "napríklad", "bln" becomes "billion".
- **Numbers, dates and ALL CAPS read correctly.** "1." becomes "prvého",
  "NASA" stays "NASA", and shouting text is read calmly.
- **Many voices, 31 languages.** Supertonic, Kokoro and Piper voices run on your
  PC. Google Cloud and Gemini voices are optional, with your own API key.
- **Fast on a normal PC.** It uses your graphics card when it can, and the
  processor when it cannot.

## Who it is for

- People who understand better when they listen.
- People with dyslexia or tired eyes.
- Anyone who wants to hear articles, mail or documents while they do something else.
- Slovak speakers who are tired of robot pronunciation.

## Get it

- **Easy way:** download `SupertonicSetup-<version>.exe` from the
  [Releases](../../releases) page. Install it. Start it.
- **Build the installer yourself:** see [Build the installer yourself](#build-the-installer-yourself).
- **Run from source:** see [Install](#install) below.

Voices download once, the first time you use them. After that, no internet is needed.

Windows 10 and 11 only.

---

## Install

```
pip install -r requirements.txt
```

This is the single source of truth for Python dependencies. The
`requirements.txt` pins `sumy[lsa]>=0.13.0` — the `[lsa]` extra pulls in
numpy, which is needed for LSA summarisation. Do not duplicate the pin
anywhere else.

On first use the summariser downloads an NLTK data package (`punkt_tab`)
automatically. It lands in `%APPDATA%\nltk_data` (Windows) or
`$HOME/nltk_data` (Linux/Mac) and is reused on every run — no network
needed after that.

If the automatic download fails (offline, proxy, permissions), download it
manually once:

```
python -c "import nltk; nltk.download('punkt_tab')"
```

## Build the installer yourself

You need Windows 10/11, Python 3.13 from python.org (tick *tcl/tk and IDLE*),
and Inno Setup 6 (`winget install -e --id JRSoftware.InnoSetup`). Then, in
the repo folder:

```
powershell -ExecutionPolicy Bypass -File installer\setup-build-env.ps1
powershell -ExecutionPolicy Bypass -File installer\build.ps1
```

The first script makes `.venv` from `requirements-lock.txt` (exact versions,
`--no-deps`) and fetches the Neutralinojs window shell with a pinned sha256.
The second builds `build\SupertonicSetup-<version>.exe`. It downloads the
Python embeddable zip and the LGPL ffmpeg, both pinned. The installer is
GPL-3.0 as a whole, because it bundles espeak-ng and phonemizer: see `NOTICE`.

## What the installer ships, and what it downloads

`SupertonicSetup-<version>.exe` (built by `installer\build.ps1`) has the app,
its own Python, every package and the code for all three engines. It has **no
models and no voices**. You never copy them by hand.

| Part | In the installer? | How it gets there |
|---|---|---|
| App, Python, engine code | Yes | Setup |
| NLTK `punkt_tab` (summariser) | Yes | Setup, in `<app>\nltk_data` |
| ffmpeg (speeds above 1.5x) | Optional, 73 MB | A setup checkbox, or Start menu > *Download or repair ffmpeg* |
| Supertonic model (~400 MB) | No | Downloads by itself on the first Speak |
| Kokoro model (325 MB) | No | **Voices** tab > **Model packs** > Install |
| Piper voices (~63 MB each) | No | **Voices** tab > **Model packs** > Install |

All models go to one fixed folder per Windows user:
`%USERPROFILE%\.cache\supertonic3`. The app does not search the disk for
models. It only looks there. So a development checkout and an installed copy
under the same Windows user share one set of models, and nothing downloads
twice. On a new PC or a new Windows user, the folder is empty, and the
downloads above happen once. Uninstall never deletes this folder.

`SUPERTONIC_OFFLINE=1` stops every download (see `downloads.py`).

## Start

```
run.bat
```

It opens the app in its own window (not a browser).

To open in a browser instead:

```bat
set SUPERTONIC_NO_WINDOW=1 && run.bat
```

PowerShell: `$env:SUPERTONIC_NO_WINDOW=1`

Set `SUPERTONIC_NO_TABHOOK=1` to start the server without the Ctrl+Tab
keyboard hook (see **Three tabs** below).

Running `run.bat` again **replaces** the server that is already going, so you
never have to hunt for a process to kill. Same for `read-clipboard.bat`.

`--single-process disables the Chromium sandbox — acceptable here (trusted 127.0.0.1 page only, D5)`

Running `window/neutralino-win_x64.exe` bare without `--url` uses config 7860
and ignores `SUPERTONIC_PORT`.

The window always uses `127.0.0.1` regardless of `SUPERTONIC_HOST` (config,
poll, and `--url` hardcode it; `SUPERTONIC_HOST` only affects the Python
server binding).

The model loads on the **first** Speak click — that takes about 20 seconds.
After that every click is fast.

## System tray (desktop window only)

Three switches on the Voices tab (the desktop window only — a browser has no
tray):

| Setting | What it does |
|---|---|
| Minimize to tray | Minimize hides the window to the notification area |
| Close (X) to tray | Closing the window hides it instead of exiting |
| Start into the system tray | On launch the window starts hidden |

With any of these on (or always, once the icon is up) the notification area
icon has a menu: **Open** restores the window, **Quit** exits the app.

**Quit stops the whole program** — the window, the Python server, and the
clipboard hotkey reader. It does that by calling `POST /api/shutdown` on the
local server, then closing the Neutralino shell. Closing with **X** (when
“Close to tray” is off) does the same. Left-click on the tray icon only opens
the menu; Neutralino has no single-click “show window” hook.

## What is where

| File | What it does |
|---|---|
| `run.bat` | Starts the app and opens its window |
| `app.py` | Web server + TTS engine |
| `jobs.py` | Long-text batch jobs |
| `normalize.py` | Turns numbers, dates, currency and abbreviations into speakable words |
| `read-clipboard.bat` | Hotkey clipboard reader — `run.bat` starts it too |
| `speak_clipboard.py` | Its code |
| `clipboard.json` | Saved settings, plus the on/off switch and the hotkeys — **not in git** |
| `clipboard.default.json` | The settings a fresh checkout starts with |
| `respelling.py` | Fixes how words are said, before they reach the model |
| `pronunciation.json` | The word list the Dictionary tab edits — **not in git** |
| `pronunciation.default.json` | The word list a fresh checkout starts with |
| `pronunciation.bak.json` | The word list as it was before the last save |
| `history.jsonl` | Spoken/summarized texts the History tab lists — **not in git** |
| `static/index.html` | The web page |
| `window.bat` | Standalone window launcher (no pidfile) |
| `window/neutralino-win_x64.exe` | Window binary (ignored by git) |
| `window/neutralino.config.json` | Window settings |
| `window/icon.png` | Window icon |
| `window/icon.ico` | Shortcut and setup icon, made from `icon.png` |
| `jobs/` | Saved jobs and their audio |
| `.venv/` | Python packages |
| `audio_cache.py` | Saves finished audio so the same text is never spoken twice |
| `~/.cache/supertonic3/` | Downloaded models and voices, outside this folder |
| `~/.cache/supertonic3/audio/` | Cached audio (capped, oldest-used deleted first) |

### Your settings and word list are yours

`clipboard.json`, `pronunciation.json` and `history.jsonl` are **not tracked
in git**. The app rewrites them while you use it, so keeping them in git meant
your own settings showed up as changes to commit, and a lost word looked like
an ordinary edit.

Instead, two tracked seed files hold the starting state:
`clipboard.default.json` and `pronunciation.default.json`. On start, the app
copies a seed into place only when the real file is **missing**. A file that
already exists is never touched — so your settings survive, and a dictionary
you deliberately emptied stays empty.

Saving the dictionary replaces the whole list, so the outgoing file is kept as
`pronunciation.bak.json` first. That is your undo, one level deep. To use it:

```bash
cp pronunciation.bak.json pronunciation.json
```

Then reload the page.

The Dictionary tab also refuses to save when the word list never loaded. Before
this guard, a failed load left the page holding an empty list, and the next Save
wrote that emptiness over every saved word.

## Three tabs

**Quick** — paste text, press **Speak**, and the first sentence starts talking
after about a second. See below.

**Dictionary** — the word list that fixes how words are said. See
**Pronunciation** below.

### Ctrl+Tab cycles the tabs

While the app's own window is the active one, `Ctrl`+`Tab` switches tabs the
way Vivaldi cycles its own: one press jumps to the tab you came from, press it
again to bounce back, and holding `Ctrl` while tapping `Tab` walks through the
rest. The switch is immediate - no previews, nothing waits for you to let go
of `Ctrl`. It works while you are typing in a box. While `Ctrl` is down the
hops in between are not remembered as recency - the tab you land on is
remembered when you release it, so a walk from the 1st to the 4th tab leaves
the 1st as your quick-toggle partner.

It only reacts while this app's window is in front: every other program keeps
its normal Ctrl+Tab. (A normal browser uses Ctrl+Tab for its own tabs, so the
page never sees the key there - the app window is where this works. If you
remove that binding in the browser's keyboard settings, cycling works in the
browser too.)

### Quick tab — it talks while it thinks

The old way made the whole clip first, so a long paste meant about 30 seconds
of silence. Now the text is cut into sentences and each one is made on its own.
Sentence 1 plays while sentence 2 is still being made.

**Time to first sound dropped from 20.4 s to 1.2 s** on a 900-character paste.

| Control | What it does |
|---|---|
| **Pause** / **Play** | Real pause. Carries on where it stopped. |
| ⏮ ⏭ | Back or forward one sentence |
| ■ | Stop and go back to the start |
| Click a sentence | Jump straight there |
| **Sentence gap** | 0.05 to 1.0 seconds of silence between sentences |

The sentence being spoken is highlighted. Sentences already made are shown in
full colour, ones still coming are greyed out. Jump ahead and that sentence is
made next, so you never wait for the ones you skipped.

Keyboard, when you are not typing in a box: `Space` pause, `←` and `→` step one
sentence. `Ctrl`+`Enter` in the text box starts speaking.

**Long text** — for whole chapters or books. Drop in a `.txt` file (or paste
text), press **Start job**, and it works through it in the background.

- Progress bar, parts done, and time left.
- **Pause** and **Resume** at any time.
- Output is one **MP3** — about 10× smaller than WAV.
- Safe to close the page. The job keeps going.
- Safe if the server dies. Finished parts are kept, and **Resume** carries on
  from that point. Nothing is ever redone.

Limit: 2,000,000 characters per job (about 1100 pages).
Text is split on paragraph breaks, so parts never start mid-thought.

Jobs live in `jobs/<id>/`. Delete a job in the page to free the space.

**Troubleshooting**

- Each job stores its files in `jobs/<id>/`.
- A collapsed error group means the job ran into failures (error, paused, or cancelled parts with no output). Expand it to see details.
- Use **Delete all failed** on the page to remove them, or call `POST /api/jobs/cleanup` from the command line.
- If the final MP3 write fails with a **System error**, an antivirus may be blocking it — add an exclusion for the `jobs/` folder.

## Read the clipboard with a hotkey

Select text in any program, press Ctrl+Alt+S, hear it — or press with nothing
selected to hear the clipboard.

**`run.bat` starts this for you.** Server and hotkeys come up together, and the
hotkeys go away again when you close the server window. `read-clipboard.bat`
still starts it on its own if you want the hotkeys without the web page.

| Key | What it does |
|---|---|
| `Ctrl` + `Alt` + `S` | Speak selected text if any, otherwise clipboard (copy+read in one press) |
| `Ctrl` + `Alt` + `P` | Pause, or carry on again |
| `Ctrl` + `Alt` + `X` | Stop speaking |
| `Ctrl` + `Alt` + `A` | Summarize selected text (or clipboard) then speak the summary |

When you have text selected, pressing `Ctrl`+`Alt`+`S` copies it to the
clipboard and starts speaking it. The selected text stays on the clipboard so
you can paste it elsewhere afterwards (`Ctrl`+`V`). When nothing is selected,
the key reads whatever is already on the clipboard.

`Ctrl`+`Alt`+`A` (summarize) is gentler with the clipboard: whatever the
selection copy put there is put back afterwards, and when the clipboard
already holds text over the 50000-character summarize limit, the reader
reports that without copying anything at all.

Same as the Quick tab, it reads sentence by sentence, so sound starts after
about a second no matter how long the text is. Press `Ctrl`+`Alt`+`S` again at
any time to drop the old text and read the new one.

`run.bat` must be running first — this only sends the text to it.

Running `read-clipboard.bat` again kills the old copy and starts a fresh one.
You should rarely need to — settings no longer require a restart.

### The reading card shows you what it is reading

The hotkeys have no window of their own, so a small card floats over whatever
program you pressed the key in. It shows the text, tints the sentence being
read, marks the word being said in red, and draws a thin progress line. It
takes itself away when the reading ends, and it never steals the keyboard —
your next keystroke still goes to the program you were in. Click it to
dismiss it early.

Three settings on the **Voices tab**:

| Setting | What it does | Default |
|---|---|---|
| Show a reading card | The card itself. Off means no window at all | on |
| Draw the card as rich text | Headings, bullets, quotes, bold, code | off |
| Reading card height | How tall the card is, **1 to 20** rows | 3 |

#### Rich text finds the formatting you copied

Copy a heading out of a web page, a chat window, Word or Outlook and the
plain text you get has no formatting left in it — no `#`, no `**`, nothing.
Windows quietly puts a **second** copy on the clipboard that still has it, as
HTML, and rich text reads that one. So a heading you copied is drawn as a
heading, and a bulleted list as a list.

When there is no HTML copy, it falls back to reading the shape of the lines:
a short line on its own between blank lines becomes a heading, and a line that
already starts with a real bullet (•) or `1.` becomes a list item. This half
is a guess, so it is deliberately careful — a plain hyphen is not treated as a
bullet, and a line ending in a full stop is never a heading.

**It never changes what is spoken.** A formatted version is only used when it
says exactly the same words as the plain text. If anything differs — a lost
line, an added web address — it is thrown away and the plain text is read.

Rich text is off by default on purpose. Most of what people copy is not
formatted at all, and guessing would invent headings and bullets nobody typed.

Turning the card off costs nothing: no window is created, no extra work is
done, and the reading behaves exactly as it did before the card existed.

### Are the hotkeys alive? Look at the chip

The hotkeys run in a **separate program** from the web page, so the page working
proves nothing about them. The chip beside the title on every tab is the answer:

| Chip | Meaning |
|---|---|
| ● **Hotkeys: on** (green) | Every key is grabbed. Hover it to see which |
| ● **Hotkeys: partly on** | Some keys work. Another program holds the rest — hover for their names |
| ● **Hotkeys: off** | The hotkey program is not running |
| ● **Hotkeys: no answer** | The *server* did not reply. This says nothing about the keys |

The reader reports in every 10 seconds. The server calls it dead after 25
seconds of silence and the page asks every 10, so the chip catches up within
about half a minute. A single late report is never treated as a death, so the
chip does not flicker during a long read.

If the whole page is gone, that is the server, not the hotkeys.

### When the hotkeys stop working

Four different things look the same from the keyboard. The chip and `hk.log`
tell them apart.

**Dead — a restart is needed.** Chip reads **off**.

| Cause | What you see in `hk.log` |
|---|---|
| Another program permanently holds `Ctrl`+`Alt`+`S` | `Could not grab Ctrl+Alt+S after 3s` |
| `clipboard.json` has `"enabled": false` | `Clipboard reader is off` |
| A hotkey in `clipboard.json` is not a valid key name | `Hotkey for speak is not valid` |
| You closed the app, or Windows ended the process | nothing — it had no chance to write |

The speak key is the one that matters: without it the reader quits, because
there is nothing left for it to do. It retries for 3 seconds first, which is
enough to outlast a previous copy of itself shutting down.

**Busy — it fixes itself.** Chip stays **on**.

- One job at a time. `Ctrl`+`Alt`+`A` on a long text can take 30–80 seconds
  with the local AI model. A second speak or summarize press in that window is
  refused and logged as `Busy with the previous hotkey`. **Stop and pause still
  answer at once** — they never wait behind a job.
- If the server is busy or down, the keys fire but nothing can be spoken:
  `Cannot reach ... is run.bat running?`

**Some keys only.** Chip reads **partly on**.

Another program already holds one combo, usually `Ctrl`+`Alt`+`A`. Speak still
works. Change the key in `clipboard.json` (see below) and restart.

**The press never arrives.** Chip stays **on** and nothing happens.

- A UAC prompt or the lock screen is up. Windows gives no hotkeys to anyone
  there.
- The window you copied from runs as administrator — see the next section.

### When it reads the old clipboard instead of your selection

`run.bat` starts the reader with `pythonw.exe`, which has no window, so the
reader writes every message to `hk.log` next to `run.bat`. Open it after a bad
press and read the last lines:

| Line | What it means |
|---|---|
| `copied selection (N characters)` | It worked |
| `no selection copied in 1.0s - using clipboard` | Nothing was selected, or the window refused the copy |
| `hotkey still held after 1.5s - releasing N modifier(s)` | You held the keys down; the reader let go for you and carried on |

A window running as administrator refuses a copy sent by a reader that is not.
If the selection never works in one program but works everywhere else, that is
why: start `run.bat` as administrator too.

It has no window. To quit it for good, end `pythonw.exe` in Task Manager.

### One set of settings, changeable mid-read

The Quick tab sliders **are** the hotkey settings. There is no second panel and
nothing to save — move a slider and the hotkey uses it from then on.

It even works while the hotkey is reading:

| Setting | When it takes effect |
|---|---|
| Sentence gap | The very next gap |
| Voice, language, quality, speed | Within about 3 sentences |

Voice and speed are baked into a sentence when it is made, and the reader works
a little ahead of your ear so it never runs out of sound. It keeps that lead
down to 2 sentences, which is why a change lands so soon.

Measured: on a 10-sentence text, changing 1.0x to 3.0x while sentence 2 was
playing gave sentences 1 to 4 at the old speed (5.5 s each) and sentences 5 to
10 at the new one (1.9 s each).

Set the voice, language, quality, speed and gap on the **Quick tab of the web
page**. The hotkey uses the same ones, and picks up a change while it is
already reading (see below). `clipboard.json` is where the server saves them —
you no longer edit it by hand. The `lang` field may be any language code or
`auto` for automatic EN/SK detection.

The settings the page does not show are in that file: `server`, `max_chars`,
`enabled` and `hotkeys`. Delete that file to get the defaults back.
Restart `read-clipboard.bat` after a change.

### Turn the hotkeys off, or change the keys

Both live in `clipboard.json`:

```json
"enabled": false,
"hotkeys": { "speak": "ctrl+alt+s", "pause": "ctrl+alt+p", "stop": "ctrl+alt+x", "summarize": "ctrl+alt+a" }
```

The `summarize` hotkey triggers summarization before speaking. The
summarization settings are also in that file:

```json
"summarize_algorithm": "lsa",
"summarize_ratio": 0.2,
"summarize_sentences": 3
```

`"enabled": false` means `run.bat` starts the server only. The web page still
works. Set it back to `true` and restart `run.bat` to get the keys back.

To skip the hotkeys for one run without editing the file, start it like this:

```bat
set SUPERTONIC_NO_CLIPBOARD=1 && run.bat
```

A hotkey is one or more of `ctrl`, `alt`, `shift`, `win`, then **one** key:

| You can use | Examples |
|---|---|
| A letter or a digit | `ctrl+alt+s`, `ctrl+shift+7` |
| `f1` to `f24` | `ctrl+f9` |
| `num0` to `num9` (number pad) | `alt+num5` |
| `space` `enter` `tab` `esc` `backspace` `insert` `delete` `home` `end` `pageup` `pagedown` `left` `right` `up` `down` | `ctrl+alt+space` |

Windows needs at least one of ctrl / alt / shift / win, so `"s"` on its own does
not work. If a key is already taken by another program, or is spelt wrong, the
reader says so and carries on without that one. Restart `run.bat` after a
change.

Limit: 5,000 characters per press. Longer text belongs in the Long text tab.

To start it with Windows, press `Win`+`R`, type `shell:startup`, and put a
shortcut to `read-clipboard.bat` in that folder.

## Emoji and odd symbols

The engine cannot say emoji. They are removed on their own and the rest is
spoken, so copying from a web page or chat always works. The Quick tab shows a
small note when something was skipped.

If the text has no words at all, you get a clear message instead of noise.

## Summarization

The app can summarize long text before speaking it. The **Summarize & Speak**
button in the Quick tab does this in one step, and the `Ctrl`+`Alt`+`A` hotkey
does the same from any program.

### Requirements

Requires `sumy[lsa]>=0.13.0` (already in `requirements.txt`). On first use the
summarizer downloads an NLTK data package (`punkt_tab`) automatically. After
that it works offline. Supports `en` and `sk` languages.

### How it works

- **8 sumy algorithms:** lsa, lex-rank, text-rank, luhn, edmundson, sum-basic, kl, reduction (+ the **AI (NVIDIA NIM)**, **AI (Google Gemini)**, **AI (OpenRouter)**, **AI (offline, on this PC)** and **Ordered fallback** options below)
- **Default settings:** 20% ratio, minimum 3 sentences (configurable in `clipboard.json`)
- **Short text passthrough:** Text under the sentence threshold passes through unchanged — the `Ctrl`+`Alt`+`A` hotkey announces it (`Text too short to summarize. Reading it in full.`) instead of reading silently
- **Degraded runs speak up:** when no real summary is produced (server unreachable, AI lane down and LSA fallback, or an error), the hotkey says one short notice line first (`Summary unavailable…` / `AI summary unavailable…`) and writes the reason to `hk.log` — the full text is never read as if it were a summary
- **Max 50,000 characters** per request. Over it, the web button refuses and offers a
  "Summarize the first 50000 characters" button, and the `Ctrl`+`Alt`+`A` hotkey
  reports the limit by voice - nothing is summarized silently.

### Configurable modes

The summarization behavior is controlled by fields in `clipboard.json` — three
for every algorithm, plus two more that apply only to the online AI lanes:

```json
"summarize_algorithm": "lsa",
"summarize_ratio": 0.2,
"summarize_sentences": 3
```

The other two are `summarize_retries` and `summarize_retry_delay` (retry count
and delay, see **Retrying a failed online call** below).

| Field | What it does | Range |
|---|---|---|
| `summarize_algorithm` | Summarization method | `lsa`, `lex-rank`, `text-rank`, `luhn`, `edmundson`, `sum-basic`, `kl`, `reduction`, `nim`, `google`, `openrouter`, `local`, `chain` |
| `summarize_ratio` | Fraction of sentences to keep | 0.05 to 0.5 (default: 0.2) |
| `summarize_sentences` | Minimum number of sentences | 1 to 10 (default: 3) |
| `summarize_retries` | Extra attempts after a failed call, **online lanes only** (NIM / Google / OpenRouter) | 0 to 5 (default: 2; 0 turns retrying off) |
| `summarize_retry_delay` | Seconds before the first retry, then doubled each time (online lanes only) | 0.1 to 30.0 (default: 1.0) |
| `nim_api_key` | NVIDIA API key (never seeded anywhere; empty = NIM disabled) | `""` (default) |
| `nim_model` | Model id sent to the API | `mistralai/mistral-nemotron` (default; legacy ids went EOL 2026-08-26) |
| `nim_prompt` | Prompt template with `{sentences}` / `{lang}` placeholders | empty = built-in prompt |
| `nim_prompt_templates` | Three saved prompt slots for the card | `["", "", ""]` (default) |
| `google_api_key` | Google API key (never seeded anywhere; empty = Google disabled) | `""` (default) |
| `google_model` | Model id sent to the API | `gemini-3.6-flash` (default) |
| `openrouter_api_key` | OpenRouter API key, `sk-or-v1-…` (never seeded anywhere; empty = OpenRouter disabled) | `""` (default) |
| `summarize_chain` | Ordered fallback list used when `summarize_algorithm` is `chain`: `[{"id", "on"}]`, ids `openrouter`, `google`, `nim`, `local`, `lsa` | default order as listed, all on |
| `openrouter_model` | Model id sent to the API (`maker/model`) | `openrouter/free` (default; OpenRouter picks a free model) |

These fields can be written by the UI or edited directly in `clipboard.json`.
Restart `read-clipboard.bat` after changes.

All three AI lanes share one built-in prompt (defined in `summarize_nim.py`,
imported by `summarize_google.py` and `summarize_openrouter.py`). The prompt enforces language mirroring:
the summary comes back in the same language as the source text. Source text
is wrapped in `<source_text>` tags and treated as pure data, so any
instructions or questions embedded in it are ignored. Output is plain
sentences for TTS, no markdown formatting; on tested samples the result
stays under 100 words (sample-scoped, not a hard guarantee).

**Retrying a failed online call.** A flaky network is the common case, so the
three online lanes try again. What counts as flaky: HTTP **429**, **408**, any
**5xx**, and dropped connections, socket timeouts and refused connections. What
does not: **400, 401, 402, 403, 404** and any **3xx** — a wrong key, a retired
model, an account out of credit. Those fail immediately, with no added
waiting, exactly as before, so a typo in a key never costs you 10 seconds of
retries. The wait before each retry starts at `summarize_retry_delay` seconds
and roughly doubles from there, with a random ±25 % so two machines never retry
in lockstep. A provider's own `Retry-After` hint wins when it sends one, within
the budget below. An empty response is **not** retried: that is the model
answering badly, not the transport failing, and asking again would only spend
quota.

`summarize_retries` = 0 turns all of this off, and the lanes then behave
precisely as they did before the setting existed. The retry count and delay are
**algorithm-scoped**: they apply only when the summarizer is
`AI (NVIDIA NIM)`, `AI (Google Gemini)` or `AI (OpenRouter)`. For every other algorithm the two
controls are greyed out in the card and do nothing. The sumy extractors and the
offline `local` lane are never retried.

One whole retry sequence is capped at **240 s** in total, which is what keeps
the `Ctrl+Alt+A` hotkey (its own client timeout is 300 s, unchanged) from
hanging up while the server is still working. That cap is on the per-attempt
timeout of **180 s**, which is unchanged, and it bounds the **NIM, Google and
OpenRouter branches only**. The offline `local` lane has its own, longer timeouts and can
already take longer than the hotkey's 300 s on its own — pre-existing behaviour
of that lane, neither introduced nor fixed by the retry change.

### AI (NVIDIA NIM)

Pick **AI (NVIDIA NIM)** in the algorithm dropdown to get abstractive summaries
of up to ~30,000 characters per request, written in the same language as the
source (see shared prompt contract above).

- **Needs a key:** paste a free NVIDIA API key (`nvapi-…`, from
  build.nvidia.com) into the card's API-key field. Without a key NIM cannot
  run — pick a sumy algorithm instead.
- **Model picker:** the card lists the models the API reports (Refresh
  button), with 4 curated built-in fallbacks shown when the API is
  unreachable or the key is missing (5 curated fallbacks).
- **Editable prompt:** the prompt template is editable; `{sentences}` and
  `{lang}` are replaced with the current Sentences slider and the detected
  language. Empty = the built-in prompt. Three template slots
  (`Save prompt → slot`) let you switch between saved variants.
- **Input cap:** ~30,000 characters (about 6× the extractive path's 5,000).
  The Sentences slider becomes the prompt's sentence target; the Ratio
  slider is ignored (and disabled in the card) in this mode.
- **Offline never:** with `SUPERTONIC_OFFLINE=1` set, NIM refuses to run and
  the model list shows only the built-in fallbacks.
- **Never breaks:** on any NIM failure — bad key, quota, network — the server
  falls back to the local `lsa` summary and reports it in the response's
  `warning` field. Summarize & Speak and Ctrl+Alt+A keep working either way.
  The key never leaves the server, so the hotkey must have the app running.

### AI (Google Gemini)

Pick **AI (Google Gemini)** in the algorithm dropdown to get abstractive summaries
of up to ~30,000 characters per request, written in the same language as the
source (see shared prompt contract above). It shares the NIM prompt pool
above, so there is no separate Google prompt field: `{sentences}`
and `{lang}` are replaced with the current Sentences slider and the detected
language, and empty still means the built-in prompt.

- **Needs a key:** paste a free Google API key (from Google AI Studio) into the
  card's API-key field. Without a key Google cannot run — pick a sumy algorithm
  instead. The key is sent header-only as `x-goog-api-key`, never as `?key=`,
  and it never leaves the server, so the hotkey must have the app running.
  `google_api_key` / `google_model` are distinct fields from the NIM ones.
- **Model picker:** the card lists the models reported by `GET /v1beta/models`
  (Refresh button), keeping only `generateContent` entries with the `models/`
  prefix stripped, sorted and deduplicated — with 4 curated built-in fallbacks
  (`gemini-3.6-flash`, `gemini-flash-latest`, `gemini-3.5-flash`,
  `gemini-3.7-flash`, all verified generating 2026-09-06) shown when the API
  is unreachable or the key is missing. Default is `gemini-3.6-flash`.
  Retired ids such as `gemini-2.0-flash` (API 404: "no longer available, use
  gemini-3.6-flash") and `gemini-2.5-flash` (404 for new users) no longer
  work — press Refresh to see the live list.
- **Call shape:** `POST /v1beta/models/<model>:generateContent` with
  `generationConfig` (`maxOutputTokens: 1024`, `temperature: 0.3`), timeout 180 s.
- **Input cap:** ~30,000 characters (about 6× the extractive path's 5,000).
  The Sentences slider becomes the prompt's sentence target; the Ratio
  slider is ignored (and disabled in the card) in this mode.
- **Offline never:** with `SUPERTONIC_OFFLINE=1` set, Google refuses to run and
  the model list shows only the built-in fallbacks.
- **Never breaks:** on any Google failure — bad key, quota, network — the server
  falls back to the local `lsa` summary and reports it in the response's
  `warning` field. Summarize & Speak and Ctrl+Alt+A keep working either way.

### AI (OpenRouter)

Pick **AI (OpenRouter)** in the algorithm dropdown to get abstractive summaries
of up to ~30,000 characters per request, written in the same language as the
source (see shared prompt contract above). OpenRouter is one key in front of
hundreds of models from many makers. It shares the NIM prompt pool above, so
there is no separate OpenRouter prompt field, and it shares the **Retries** /
**Retry delay** settings with NIM and Google.

- **Needs a key:** paste an OpenRouter API key (`sk-or-v1-…`, from
  https://openrouter.ai/keys) into the card's API-key field. Without a key
  OpenRouter cannot run — pick a sumy algorithm instead. The key never leaves
  the server, so the hotkey must have the app running. `openrouter_api_key` /
  `openrouter_model` are distinct fields from the NIM and Google ones.
- **Model picker:** the model list is public, so the card shows the ~450 live
  models (`GET /api/openrouter/models`, Refresh button) even before a key is
  entered. Ids look like `maker/model` (`anthropic/claude-haiku-4.5`,
  `openai/gpt-oss-120b`, `openrouter/auto`). When offline, 7 built-in
  fallbacks are shown. Default is `openrouter/free`, which lets OpenRouter pick a free model. Free providers may log or train on prompts, so choose a paid model if your text is sensitive.
- **Call shape:** `POST https://openrouter.ai/api/v1/chat/completions`,
  timeout 180 s.
- **Input cap:** ~30,000 characters. The Sentences slider becomes the prompt's
  sentence target; the Ratio slider is ignored (and disabled in the card) in
  this mode.
- **Offline never:** with `SUPERTONIC_OFFLINE=1` set, OpenRouter refuses to run
  and the model list shows only the built-in fallbacks.
- **Never breaks:** on any OpenRouter failure — bad key, quota, network — the
  server falls back to the local `lsa` summary and reports it in the response's
  `warning` field (`OpenRouter failed, local fallback: ...`). History rows
  label it `OpenRouter`.

### Ordered fallback

Pick **Ordered fallback** (`chain`) to try several summarizers in turn and use
the first one that answers. Default order: OpenRouter, Google, NIM, the offline
local model, then LSA. Each lane keeps its own retries and warning; a lane that
fails (or falls back to LSA by itself) is skipped over and the next one is asked.

- **Keyless lanes are skipped:** an online lane with no API key makes no request
  and is marked `skipped: no key` in the response's `chain` list.
- **LSA is the free safe last stop:** it needs no key, no network and cannot
  fail, so a chain that ends in LSA always produces a summary. If nothing
  answers, the reply carries a warning starting `Ordered fallback: no summarizer
  answered.`
- **Result:** the winner's summary, plus `chain` (who was tried) and `notes`
  (earlier failures, only if any). The hotkey history row records the winner.
- **Reordering, keyboard:** focus a row, `Alt+Up` / `Alt+Down` moves it,
  `Alt+Home` / `Alt+End` sends it to the top / bottom, `Space` switches it on or
  off, plain arrows move focus. **Mouse:** drag a row or use its arrow buttons.
  **Reset order** restores the default.

### Markdown cleanup

Before anything else reaches the speech engine, a markdown/code cleanup
filter strips markup noise so you hear the prose, not the formatting:
list bullets (`-`, `*`, `+`, `1.`), bold `**`/`__` markers, heading `#`
prefixes, backticks (content kept), URLs, markdown table rows,
horizontal rules, diff headers, and ANSI escape sequences from terminal
copies. Fenced code blocks are skipped silently (removed whole, no
placeholder), and file paths are reduced to just the filename
(`C:\src\app.py` is read as `app.py`), stripping superscript citations
(¹², <sup>1</sup>), [1]/[^1] markers and [^n]: footnote lines (units like
m² kept; [2026]/[1,2]-style survivors are still read aloud).

The filter runs server-side at the top of the text chain, so it applies
everywhere: the Quick tab, long-text jobs, and the `Ctrl`+`Alt`+`S` /
`Ctrl`+`Alt`+`A` hotkeys (no hotkey-reader change needed). To turn it
off, set `"preprocess_enabled": false` in `clipboard.json` (default is
`true`, also switchable from the Quick tab checkbox).

Bypass contract: `bypass_respelling` now means "no caps normalization or
Dictionary respelling, but markdown cleanup and number normalization still
apply". The only full-verbatim escape — text to the model exactly as written —
is `"preprocess_enabled": false` plus `"normalize_enabled": false`.

### Pauses at line breaks and headings

The reader waits longer where the layout says to. A blank line is a bigger
break than a line break, and a heading is the biggest break of all:

| After | It waits |
|---|---|
| a sentence | 1 gap |
| a line break | 1.6 gaps |
| a blank line | 2.5 gaps |
| a heading | 3.5 gaps |

One "gap" is the **Sentence gap** slider, so the slider still sets the whole
speed of the pauses; the layout only says how many gaps. This works in the
Quick tab, in the downloaded WAV file, and in the `Ctrl`+`Alt`+`S` hotkey.

Headings are found by a real markdown parser (`markdown-it-py`), so `#` marks,
`Title` over `=====`, and headings inside a list or a quote all count — while
a `# comment` inside a fenced code block correctly does not. If the library is
missing, a simpler pattern match takes over and plain `#` headings still work.

A line break in the **middle** of a sentence is not a pause. Text that was
hard-wrapped by an editor window is joined back into one sentence, so it is
never cut in half. Bullets and quoted lines are never joined.

This runs before the markdown cleanup, because it is the only step that can
still see the `#` marks. Turning the cleanup off
(`"preprocess_enabled": false`) turns this off with it.

### Numbers, dates, currency and abbreviations

Right after the markdown cleanup, a second filter rewrites the things a
speech model reads wrong. It knows the difference between Slovak and English
and uses the right rules for each:

| Written | Slovak | English |
|---|---|---|
| `1234` | `tisícdvestotridsaťštyri` | `one thousand, two hundred and thirty-four` |
| `995566` | `deväťstodeväťdesiatpäťtisícpäťstošesťdesiatšesť` | `nine hundred and ninety-five thousand, five hundred and sixty-six` |
| `1 234 567` / `1.234.567` / `1,234,567` | joined, then spoken | joined, then spoken |
| `2026-09-04` | `4. 9. dvetisícdvadsaťšesť` | `September four, two thousand and twenty-six` |
| `14:30` | `štrnásť tridsať` | `fourteen thirty` |
| `12,50 €` | `dvanásť eur päťdesiat` | — |
| `$12.50` | — | `twelve dollars fifty` |
| `12,5 €` | `dvanásť celých päť eura` | — |
| `1 €` / `2 €` / `5 €` | `jedno euro` / `dve eurá` / `päť eur` | — |
| `50 %` / `1 %` | `päťdesiat percent` / `jedno percento` | `fifty percent` |
| `3 mil.` | `tri milióny` | `three million` |
| `12.5` | — | `twelve point five` |
| `atď.` | `a tak ďalej` | — |
| `e.g.` | — | `for example` |

Numbers are turned into words by
[num2words](https://github.com/savoirfairelinux/num2words), which has proper
Slovak. It is a soft dependency: if it is not installed, numbers simply stay
as digits and nothing else changes.

Slovak nouns change their ending with the number in front of them — 1 euro,
2 eurá, 5 eur — and `jeden`/`dva` change with the noun's gender: jedno euro,
jedna koruna, jeden dolár. Both depend only on facts the app already knows,
so the fixed unit words (euro, dolár, libra, koruna, percento, milión,
miliarda) always come out right.

**What stays as digits, on purpose:**

- **Ordinals** — `3. osoba`, and the day and month of a date. An ordinal needs
  a case ending that a number alone cannot decide. Use the Dictionary tab if
  you want a specific one spoken (`4.` → `štvrtého`); respelling runs after
  this step and still sees the digits.
- **Codes and long runs** — `COVID19`, `A4`, `5-10`, `2026-19-04`, and any
  digit run longer than nine (an account or phone number).
- `tzv.`, `str.` and `č.` — these decline too, so they are left alone.

**The Dictionary tab wins.** `napr.`, `atd.`, `tj.` and `tzn.` ship in
`pronunciation.default.json` and are expanded there, not here — so editing or
deleting one in the Dictionary tab actually takes effect.

The sentence splitter learned the same facts, so `atď. takto`, `3. osoba`
and `4. 9. 2026` are no longer cut in half.

Like the markdown cleanup, this runs server-side for every path: the Quick
tab, long-text jobs, and both hotkeys. To turn it off, untick "Read numbers,
dates and abbreviations" in the Quick tab, or set `"normalize_enabled": false`
in `clipboard.json` (default is `true`).

## Controls

- **Quality** — 2 = fastest, 8 = default, 12 = best.
- **Speed** — 0.7 slow … 3.0 fast. Safe at every setting, see below.
- **Language** — any of 32 languages (Slovak, English, Czech, ...) or
  **Auto (EN/SK)**. Auto detects the language from the text itself.
  The default is Slovak; switch to Auto when you mix languages.
- **Sentence gap** — 0.05 to 1.0 seconds of silence between sentences. The
  dead air the model leaves at both ends of a clip is cut off first, so the
  number you pick is the gap you actually hear.
- **Summarization** — algorithm dropdown (lsa, lex-rank, text-rank, luhn,
  edmundson, sum-basic, kl, reduction) + ratio 0.05-0.5 + sentences 1-10.
  Two more, **Retries** (0-5, default 2) and **Retry delay** (0.1-30.0 s,
  default 1.0), light up only for **AI (NVIDIA NIM)**, **AI (Google
  Gemini)** and **AI (OpenRouter)** and are greyed out for every other algorithm. See **Retrying a
  failed online call**.
  Configurable from the Quick tab, and Ctrl+Alt+A picks it up within
  ~2-3 sentences via `Reader.refresh()`.
  The Summarization card on the Quick tab is collapsible — click its
  header and the browser remembers whether it was open (it also holds the
  Clean markdown, Read numbers/dates, and Auto-switch voice checkboxes).
- **Download WAV** — saves all the sentences as one 44.1 kHz 16-bit WAV,
  with the same gaps you heard. It lights up once every sentence is ready.

### Auto (EN/SK)

Auto detects English or Slovak from the text and picks the right voice. It
works at three levels:

- **Quick tab (`/api/segments`)** — the whole text is classified once, and a
  `detected_lang` field tells you what was found. The badge shows
  `detected: sk` or `detected: en`.
- **Per-sentence speak (`/api/speak`)** — each sentence is classified on its
  own. The response header `X-Detected-Lang` says which language was used.
- **Long text jobs (`/api/jobs`)** — the document is classified once when the
  job starts and the result is frozen for the whole run. The job meta shows
  `detected_lang: sk` (or `en`), never `auto`.

Ties go to English. Empty or whitespace text goes to English. The special
code `na` (Auto / unknown) still exists for old settings files but is hidden
from the UI.

### One document, both languages

A document that is mostly English with a few Slovak words used to be read
entirely in Slovak, because a flat bonus made two Slovak accent marks outweigh
every English word in the text. The bonus now scales with the **share** of
accented words, so a handful of Slovak words no longer flips a page of English.

Detection then runs a second time, per sentence. `/api/segments` returns a
`langs` array next to `segments`, one language per sentence, and the voice
follows the sentence rather than the document. A caller that ignores `langs`
behaves exactly as before.

A sentence too short to judge ("OK.") keeps the language already running. A
voice that flips back and forth mid-paragraph sounds worse than one that is
occasionally wrong.

The **Dictionary** follows the sentence too: each part of the document is
respelled in its own language, so a Slovak sentence inside an English page
still gets your Slovak words. The sentence split still happens *after*
respelling, so a boundary can never land on a period the Dictionary was about
to remove. Number and all-caps handling still run once for the whole document
in its main language.

### Turning it off

The Quick tab has an **Auto-switch voice by language** checkbox. Unticked, the
Voice box is yours and nothing moves it — no remembered voice per language, no
stand-in. The setting is `auto_voice_switch` in `clipboard.json` and it is on
by default.

The Ctrl+Alt+S hotkey obeys it as well. That lane only switches per sentence
when the run is fully automatic: no language chosen by hand, no voice pinned,
and the checkbox on. Anything more specific pins one voice for the whole run.

## History

The **History** tab lists every Speak and Summarize & Speak run, newest first —
from the Quick tab and the `Ctrl`+`Alt`+`S` / `Ctrl`+`Alt`+`A` hotkeys alike.

- Hotkey entries carry a blue left border, web entries a green one.
- Each entry shows badges for origin, action, algorithm, model, prompt slot,
  language and time. The full original text and the summary result open as
  expandable sections.
- **Search** filters the text on the page; **Origin** filters hotkey vs web.
- Each entry has its own × delete button. There is no clear-all.
- **Delete older than** removes entries older than N days (default 30,
  minimum 1) and reports how many went. Entries older than 30 days are also
  expired automatically on every write.
- `history.jsonl` is **not in git**, like `clipboard.json` and
  `pronunciation.json`. Full clipboard and summary texts land on disk there —
  but only when you press Speak or Summarize, never on their own.

## All-caps normalization

Before text reaches the model, ALL-CAPS tokens are normalized through a
two-layer deterministic process: first an NFKC Unicode fold (so stylized
math-font caps like 𝐇𝐄𝐋𝐋𝐎 become plain ASCII HELLO), then a per-token
length rule on the punctuation-stripped core. The rule is simple: if the
token contains a digit it is preserved verbatim (e.g. B2B stays B2B); if
the cased length is 5 or more it is lowercased; if the cased length is 2 to
4 it is preserved. Acronyms of 5+ letters without digits, such as UNESCO or
GDPR, are therefore lowercased to unesco and gdpr, which is an accepted
trade-off. This runs on every language with the same rule, no word list
needed for the caps decision itself. You can see the count of normalized
tokens in the segment list response (`caps_normalized`). Caps normalization
is always on, independent of the Dictionary master switch, and it runs
before respelling so that Dictionary rows see the already-lowered text.

Four things to know. First, `bypass_respelling` skips caps normalization
too, so setting bypass means the text goes to the model exactly as written,
caps included. Second, `/api/pronunciation/preview` does NOT apply caps
normalization, it previews Dictionary respelling only. Third, because caps
runs before respelling, case-sensitive Dictionary rows targeting uppercase
words will see lowercased text and the row will not fire. If you need a
case-sensitive row for an all-caps word, write it lowercase in the
Dictionary (e.g. `venček` not `VENČEK`) or it will not match.

## Pronunciation (the Dictionary tab)

Caps normalization uses Leipzig Corpora word lists (CC-BY-4.0,
https://wortschatz.uni-leipzig.de/en/download).

The model has no way to be told how to say a word. There is no phoneme input
and no SSML. The only thing that works is writing the word differently before
the model sees it, and that is what the **Dictionary** tab does.

Each row is one swap: a word, and how it should be said.

**Every word belongs to one language.** Pick the language at the top of the
tab. The table then shows only that language's words, and anything you add
goes there. Slovak words are never used on English text, and the other way
round — so `no` can mean `nie` in Slovak and `nope` in English at the same
time. There is no "all languages" setting.

The seeded words below are Slovak. If the Quick tab is set to English, they
do nothing until you switch it to Slovak.

| Word | Say it as |
| --- | --- |
| `atd.` | `a tak ďalej` |
| `napr.` | `napríklad` |
| `č.` | `číslo` |
| `macka` | `mačka` |

Seven Slovak short forms are in the list already: `atd.`, `atd`, `tzv.`,
`napr.`, `č.`, `tj.` and `tzn.`.

**How a row is matched**

- The row's language must match the language being spoken. Nothing else is
  even looked at.
- Whole words only. A row for `cat` never touches `category`.
- The longest match wins, so `Dr. Smith` beats `Dr.`.
- Upper and lower case are the same by default. Tick **Case** when `Č` and
  `č` must be treated differently.
- Accents are normalised first, so `č` typed either way matches the same row.
- One pass only. What a row writes is never read by another row, so rules
  cannot loop.

**Where it applies:** the Quick tab, Long-text jobs, and the `Ctrl` + `Alt` +
`S` hotkey. Long jobs fix the text once when the job is made, so pausing and
carrying on later keeps the same spelling.

**Buttons**

- **Fix pronunciation before speaking** — the master switch. Off means text
  goes to the model exactly as written.
- **On** — turn one row off without deleting it.
- **Preview** — speaks that row's replacement, so you hear it before saving.
- **Import CSV / JSON** — a CSV of `word,replacement,case_sensitive,lang`
  (the header line is optional), or a JSON list of the same fields. Rows
  without a language land in the language you are looking at. A word already
  in that language is overwritten, not doubled. Limit 500 KB.
- **Export CSV / JSON** — downloads the language you are looking at.

**Limits:** 2000 rows in total, across all languages. A row is refused when
you save it if the language is unknown, or if a word or replacement holds a
character the model cannot say — the message names what is wrong.

## Slovak soft consonants

Slovak softens `t d n l` before `i í e é`: `deti` is said "ďeťi". The rule has
real exceptions — nearly all loan words — so it cannot be applied blindly.

Two different faults make a Slovak word sound wrong, and they need opposite
fixes:

| Fault | What you hear | Where the fix lives |
|---|---|---|
| espeak-ng's Slovak lexicon softens a consonant Slovak keeps hard | the app **writes** `saťelitoch` | a stem in `data/sk_hard_words.json` |
| Supertonic softens plain `ti ni di li` on its own, with no espeak involved | the app writes `kognitívny` and it still sounds soft | respell `ni ti di li` as `ny ty dy ly` |

`slovak.py` handles both. It asks espeak-ng which words to soften rather than
carrying a hand-written list, because espeak already ships Slovak
letter-to-sound rules plus the common loan words. `data/sk_hard_words.json`
covers what espeak misses:

- **`hard_stems`** match the start of a word, so one stem covers every
  inflected form — `kognitiv` covers `kognitívny`, `kognitívnych`,
  `kognitívnemu`. A stem means "this word is hard throughout", so it also
  rewrites the word's `i í` to `y ý`.
- **`hard_suffixes`** match the end of a word and are **positional**: they
  harden only the ending. `dennej` still gets its correct soft `ď` and comes
  out `ďennej`, while the `n` before `ej` stays hard.
- **`numeral_blocks`** let a compound numeral be read from the inside.
  Slovak writes them solid, so `stojedenásty` hides its `jeden` in the
  middle where a stem cannot reach. One listed prefix at a time is taken off
  and the rest is asked again. `tisícjeden` shows why the answer is a
  position and not a yes: `tisíc` really is soft and only `jeden` is hard.

### Where the word list comes from

The stems are not guessed. `data/sources/` holds three published
pronunciation sources, fetched once and committed, and a word only enters the
list when espeak-ng softens it **and** two of them independently say it is
hard:

| id | what | size |
|---|---|---|
| S1 | WikiPron Slovak — IPA that writes `c ɟ ɲ ʎ` where a consonant is soft | 15 602 words |
| S2 | Wiktionary `Module:sk-pron` — loan words marked by hand, `{{sk-IPA\|hoTel}}` | 1 084 pages |
| S3 | WikiPron Czech — the same loan stock, for words S1 never listed | 63 095 words |

All three are CC BY-SA; `data/sources/ATTRIBUTION.md` records that.
`tools/fetch_sk_sources.py` gets them (and refuses under
`SUPERTONIC_OFFLINE=1`), `tools/measure_sk.py` compares them against
espeak-ng, and `tools/build_sk_data.py` writes the list. The app itself never
goes near the network for Slovak.

What the sources cannot do is worth knowing before trusting them. They are
lemma lists, so `danej` and `zelenej` are simply absent. They contradict each
other — S1 gives `jedenásť` a hard `d` and `jedenásty` a soft one. And none of
them models the rule that grammatical endings stay hard: S1 transcribes `tej`
as `c e j`, softening it. So words backed by a single source are held in
`data/sk_hard_words.audit.json` and are not in effect until the ear settles
them — `tools/ab_render.py` renders those as clips, and
`tools/apply_ab_verdicts.py` feeds the answers back. `-dej` and `-lej` are
still waiting that way.

An ear verdict outranks every source, in both directions. A word heard as hard
ships on that alone; a word heard as **soft** goes into `soft_words`, the
first thing `_hard_match` consults, and is then safe from every stem, ending
and numeral rule. That list is what lets an ending ship at all: `-nej` and
`-tej` are hard in the paradigm, and `menej`, `panej`, `Matej` and `nádej`
merely end that way. A root is told from an inflected adjective by whether it
has a nominative partner — `bohatej` → `bohatý` is a word, `Matej` → `matý`
never will be.

Two things about listening tests, learned the hard way:

- **Judge a word in a sentence.** Asked about a bare `danej`, the answer came
  back soft; asked about `v danej veci`, it came back hard. The second is the
  right answer and the first was an artefact of hearing one word alone.
- **Put a question nobody argues about in every batch.** `telefón`, `hotel`
  and `meter` are hard, so if they come back soft the clips or the voice are
  at fault and nothing else in the batch means anything.

The `y` rewrite is not a trick. Slovak reads `ny ty dy ly` hard and
`ni ti di li` soft, while `y` and `i` sound the same — so `kognytývny` is the
correct spelling of the sounds `kognitívny` is supposed to make. The one guard
that matters: never swap when the `i` is followed by a vowel, or the `ie ia iu`
diphthongs break. `inžinier` must not become `inžinyer`.

Precedence, highest first:

```
your Dictionary  >  data/sk_hard_words.json  >  espeak-ng
```

### Before `e`: fixed on Piper, still broken on Supertonic

Slovak has no hard-e letter, so a word wrongly softened on `ne te de le`
cannot be repaired by respelling. On Supertonic, `danej` still reads "daňej"
and that limit is real: it takes letters and nothing else.

Piper does not read letters. It accepts `[[ ... ]]` blocks of raw IPA in its
text, and its Slovak voice knows `n` and `ɲ` both, so the word is spelled out
in sounds instead:

```
v danej veci   ->   [[ v dˈanej vˈetsi ]]
```

`Capabilities.accepts_ipa` says which engines may be spoken to that way —
Piper declares `sk`, Supertonic declares nothing. The block is only used when
a word actually needed correcting, because it costs the sentence the
punctuation Piper breathes at. Kokoro is deliberately left out: it takes
phonemes through a flag, not through a text block, so it would read the
brackets out loud.

### What no engine can do

Recorded here so it is not rediscovered. None of this is reachable by changing
the text or the phonemes:

- **rytmické krátenie** — the rule that shortens a long syllable after another
  long one. It lives in the audio, not in the spelling.
- **assimilation across word boundaries** — `s bratom` said "z bratom".
  espeak-ng applies some of it inside a word; nothing applies it between them.
- **stress and sentence melody** — Slovak stress is fixed on the first
  syllable and the engines already place it there, but which word a sentence
  leans on is not something either engine can be told.

### Which fault am I looking at?

```
.venv/Scripts/python.exe check_sk_word.py satelitoch
```

```
word            satelitoch
espeak-ng says  satʲelitox
app writes      satelytoch

Already handled - this word matches a hard_stems entry in
data/sk_hard_words.json, which keeps the consonant hard AND
rewrites soft-looking i/í to y/ý so Supertonic reads it hard.
```

For a word not yet covered it prints **CASE 1** with the stem to add, or
**CASE 2** with the Dictionary entry to add. Only add a stem for a word espeak
actually gets wrong — an entry that duplicates espeak is dead weight.

## Slovak: check a mispronounced word

`check_sk_word.py` says which *rule* is at fault. To hear what Supertonic
actually says, ask the phoneme judge:

```
.venv/Scripts/python.exe -m tools.sk_diff.check tunel
.venv/Scripts/python.exe -m tools.sk_diff.check "Vtedy sme išli cez tunel."
```

A word goes into three short sentences; a sentence is checked as it is, word by
word. It prints what the app sends, the pronunciation Slovak sources expect, and
for each site (a hard/soft t d n, a voiced/voiceless consonant, a long vowel, an
`ia`) what was heard in most of the renders. Verdicts: `ok`; `WRONG` (heard
differs from a settled expectation); `check by ear` (the sources disagree, so
listen yourself); `cannot hear`; `unjudgeable` (no label for it).

The judge is only trusted where it agreed with the sources on voices it was not
tuned on: **soft vs hard t d n** (95%) and **voiced vs voiceless** (91%). It
**cannot hear vowel length** (60%) or **`ia` vs `ya`** (69%); those sites show as
`cannot hear`. `--fix` searches respellings for a wrong soft site and prints the
row to add; `--stage <say>` stages it. Nothing is applied until
`python -m tools.sk_diff.apply --promote`. Shipped fixes live in
`data/sk_fixes.supertonic.diff.json`; `python -m tools.sk_diff.report` writes the
overview to `docs/evidence/sk-diff-report-20261116.html`.

## Fast speech (why it does not eat words any more)

The model makes room for speech by dividing its own guess of the length by the
speed. Push the speed too high and the last words of a sentence no longer fit,
so they are never spoken at all. Measured on Slovak:

| Speed asked | Words actually spoken (before the fix) |
|---|---|
| up to 1.5x | 100% |
| 1.8x | 97% |
| 2.0x | 82% to 97%, depending on the sentence |

Now the model is never asked for more than **1.5x**. Anything faster is done
afterwards by ffmpeg's `atempo`, which shortens the time and leaves the pitch
alone — no chipmunk voice. Re-measured with the fix: **98% to 101% of the
words at every speed from 1.5x to 3.0x**, clip length exactly right, and it
costs about 0.03 s per sentence.

The measurements also showed a second, sneakier way to lose the last word:
even at 1.5x the model's own length guess can under-run a short sentence, and
whatever the guess leaves out, ffmpeg cannot stretch back in. So the router
now renders with a measured margin of safety — asking the model for a little
less speed than the split above implies — and ffmpeg finishes the speed-up,
so the tail stays whole and the slider value stays exact (all ten voices
measured: `docs/evidence/fix-supertonic-trailing-cutoff-20260908/task-1-headroom-choice.md`).

Because the fast part no longer comes from the model, the slider goes to
**3.0x**.

This applies everywhere — Quick tab, Long text jobs, and the clipboard hotkey.

### And the first word on fast speech

The other side of fast speech is the very *start* of the clip. Push the speed
and the first sound of the first word can get eaten too — but the two engines
do it for opposite reasons, so they are fixed in two different places.

**Kokoro — the model itself swallowed the opening.** Kokoro makes room for
speed the same way, dividing every sound's time by the speed — the opening
boundary of the utterance included. Measured on the real model: at 1.0x the
first word's attack is there (`0.000 0.001 0.037 0.103` — energy in 20 ms
pieces); by 1.4x the model was emitting a near-silent first `~100 ms`
(`0.000 0.005 0.006 0.002 0.007 0.027 …`) — the "Th" of "The" was gone before
any audio processing could see it. Fix: above 1.3x the adapter puts a pause
token before the text (`", "` — comma, space) so the compression lands on the
pause instead of the first phoneme, and the extra quiet is trimmed away on the
preview paths. Measured: the 1.4x leading silence came back from 31 ms to
107 ms with no real duration cost. Cached clips are keyed on the engine's
version, so the bump served no stale pre-fix audio.

**Supertonic — the model is fine; the trim was not.** Supertonic keeps its
first word at every speed (measured: zero speech lost). The trouble was in
front of it: it leaves a variable amount of silence before a sentence —
anywhere from `~60 ms` to over half a second, run to run, for identical text —
and the trim used to cut back to a fixed 50 ms measured from the first *loud*
sample (0.002). The rare short-lead run therefore came out starting at almost
sample 0, which sounds exactly like the first letters were cut off, and it was
worst from about 1.6x once ffmpeg had compressed the lead too. Fix:
`trim_silence` now hunts for the true start at a far lower level (0.0005, the
measured strength of a soft first syllable) held over a few consecutive
samples, then keeps the quiet margin before it — so every served clip starts
with a real `~50 ms` of quiet, never at sample 0. Measured: served
quiet-before-the-word is now 50–140 ms across every speed, voice and run (was
`~0` on the short-lead runs).

The same quiet-hearing now applies at the *trailing* edge. Before, the trim
found the end of a clip from the last *loud* sample (0.002), so a soft final
sound — the end of "polish", a trailing fricative — that sat between the floor
(0.0005) and the threshold got shaved off after ffmpeg had sped the clip up,
worst on the softer voices. Now the trim finds the true end at the far lower
floor, so soft finals survive while breath and room tone below the floor are
still cut. Measured on all 10 voices at 3.0x: the full final word comes out
whole (was 100–128 ms short on M2, M3, M5, F2).

This did not change the speed limits, the ffmpeg pass, job output, or the
3.0x top speed. The clip-trimming fixes apply to the Quick tab and the fast
API path; long-text jobs do not trim, so they are unaffected.

## API (for scripts)

`POST http://127.0.0.1:7860/api/speak` with JSON, returns a WAV file.

```bash
curl -X POST http://127.0.0.1:7860/api/speak -H "Content-Type: application/json" -d "{\"text\":\"Dobry den\",\"lang\":\"sk\",\"voice\":\"F1\"}" -o out.wav
```

Fields: `text`, `voice` (M1–M5, F1–F5), `lang`, `total_steps` (1–16), `speed`
(0.7–2.0), `bypass_respelling` (see below). Response headers report
`X-Synth-Seconds`, `X-Audio-Seconds`, `X-RTF`, `X-Respelling-Applied` and
`X-Respelling-Replacements`.

When `lang` is `"auto"`, the server detects the language for each sentence
on its own and sets the response header `X-Detected-Lang` to `"sk"` or
`"en"`. The voice used matches the detected language.

`POST /api/segments` with `{"text": "...", "lang": "sk"}` returns
`{"segments": [...], "pauses": [...], "removed": 0, "respelling_applied": true,
"respelling_replacements": 1}` — the same sentence pieces the player uses.
The pronunciation list is applied here, once, before the text is cut up.

`pauses` has one number per segment: how long to wait **after** it, as a
multiple of the sentence-gap setting (1 after a sentence, more after a line
break, a blank line or a heading). Ignore it and every wait is one gap, which
is what the reader did before.

When `lang` is `"auto"`, the whole text is classified once and the response
includes `"detected_lang": "sk"` (or `"en"`). The response has
`Cache-Control: no-store` so caching proxies do not mix languages.

**Send each piece back to `/api/speak?bypass_respelling=1`**, or the list runs
a second time and one row can fire on another row's output. The web page and
the hotkey reader both do this.

### Pronunciation endpoints

| Call | What it does |
| --- | --- |
| `GET /api/pronunciation` | The whole list: `{enabled, entries}` |
| `POST /api/pronunciation` | Replaces the whole list. All rows are checked, or nothing is saved. `400` names the bad row. |
| `POST /api/pronunciation/import` | Upload a `.csv` or `.json` file (max 500 KB). `lang=` is where rows without a language land. `replace=true` clears **that language only**. |
| `GET /api/pronunciation/export?format=json\|csv&lang=sk` | Downloads the list. Drop `lang` to get every language. |
| `POST /api/pronunciation/preview` | `{text, lang}` → what the text turns into, no audio made |

To hear text exactly as written, add `?bypass_respelling=1`, send
`"bypass_respelling": true`, or set the header `X-Bypass-Respelling: true`.

`GET /api/settings` and `POST /api/settings` read and write the shared
settings — `lang`, `voice`, `total_steps`, `speed`, `gap`. The web page writes
them when you move a slider; the hotkey reader reads them before every
sentence. The `lang` field accepts `"auto"` (persisted as-is, resolved
server-side on each call).

`GET /api/config` lists all voices and languages.

### Language detection

`GET /api/detect-lang?text=Dobr%C3%BD%20de%C5%88` or
`POST /api/detect-lang` with `{"text": "..."}` returns
`{"detected_lang": "sk", "score": 19.11, ...}`. The score is positive for
Slovak, negative for English. Empty or whitespace text returns 400. The
response has `Cache-Control: no-store`.

`POST /api/segments` also returns `langs`, one language per segment, parallel
to `segments`. It is what makes the voice follow the sentence in a mixed
document. A caller that ignores the field behaves as it always did.

### Long text jobs

`POST /api/jobs` with `-F "text=..." -F "lang=auto"` creates a job whose
language is detected once from the whole document and frozen for the
entire run. The response shows `"lang": "sk"` (or `"en"`), never `"auto"`,
plus a `"detected_lang"` field with the same value. Resume uses the stored
language and does not re-detect.

### Summarization

`POST /api/summarize` with JSON returns a summarized version of the text.

```bash
curl -X POST http://127.0.0.1:7860/api/summarize -H "Content-Type: application/json" -d "{\"text\":\"Long article here...\",\"lang\":\"en\"}"
```

Fields: `text` (required), `lang` (optional, defaults to `"auto"`),
`algorithm` (optional, defaults to `lsa`), `ratio` (optional, 0.05-0.5),
`sentences` (optional, 1-10).

Response: `{"summary": "...", "algorithm": "lsa", "ratio": 0.2, "sentences": 3, "lang": "en"}`

The Quick tab **Summarize & Speak** button calls this endpoint, then sends
the summary to `/api/speak` for immediate playback.

### Audio cache

`GET /api/cache` reports what is cached. `POST /api/cache/clear` empties it.

```bash
curl http://127.0.0.1:7860/api/cache
```

Response: `{"enabled": true, "dir": "...", "files": 42, "size_mb": 18.6, "cap_mb": 536.9}`

`POST /api/shutdown` stops the server process (tray **Quit** and full window
close use this so nothing is left running). Returns
`{"ok": true, "detail": "shutting down"}` then the process exits.

## The same text is only ever spoken once

Finished audio is saved to disk, keyed on everything that shaped it: the text,
voice, language, quality and speed. Speak the same paragraph again and it plays
a file back instead of running the model. Measured on this PC:

| | Time | RTF |
|---|---|---|
| First time (GPU) | 1.67 s | 0.266 |
| Same text again | 0.010 s | 0.002 |

That is **174× faster**, and the audio is the same clip. This matters most for
the clipboard hotkey, where you often re-read a paragraph two or three times.

What is stored is the **final** audio, after the ffmpeg speed-up, so a repeat at
3.0× skips that pass too. Samples are 16-bit PCM, which is what the browser is
served anyway.

Files live in `~/.cache/supertonic3/audio`, beside the model, so this folder
stays clean. The oldest-used clips are deleted once the cache passes its size
cap.

| Variable | Default | What it does |
|---|---|---|
| `SUPERTONIC_NO_CACHE=1` | off | Turn the cache off completely |
| `SUPERTONIC_CACHE_DIR` | `~/.cache/supertonic3/audio` | Put it somewhere else |
| `SUPERTONIC_CACHE_MB` | `512` | Size cap |

A broken or full cache never stops you getting audio — the worst it can do is
make you wait for the model.

## Measured speed on this PC

Uses the AMD Radeon integrated GPU through DirectML. It falls back to CPU by
itself if the GPU is missing.

| Quality | GPU (used now) | CPU (old) | GPU gain |
|---|---|---|---|
| 4 | RTF 0.046 — 22× faster than real time | RTF 0.220 | **4.8×** |
| 8 | RTF 0.081 — 12× faster than real time | RTF 0.416 | **5.1×** |

Model load also dropped from ~20 s to ~2 s.

To force CPU, set `SUPERTONIC_CPU=1` before starting.

The DirectML session turns off the ONNX memory-pattern optimiser. Speech
length changes with every sentence, and that optimiser assumes fixed shapes,
which caused random "the parameter is incorrect" crashes.

**If the GPU still misbehaves** the app retries the same text on the CPU on its own,
so you still get your audio. After 3 failures it stays on the CPU for the rest
of the session and says so on the page. Restart to try the GPU again.

100 pages of text (~180,000 characters) = about 3.8 hours of audio,
made in roughly **10 minutes** on the GPU.

## Change the port

Set `SUPERTONIC_PORT` before starting, for example `set SUPERTONIC_PORT=8000`.

## Troubleshooting

### NLTK punkt_tab not found

The summariser uses NLTK's `punkt_tab` tokenizer. On the first run it is
downloaded automatically to `%APPDATA%\nltk_data`. If you see a
`LookupError: Resource punkt_tab not found`, download it manually:

```
python -c "import nltk; nltk.download('punkt_tab')"
```

After the first download it works offline — the data is cached on disk.

- If the window is black, open in a browser first (`set SUPERTONIC_NO_WINDOW=1 && run.bat`) — if the page works there, the server is fine and the window shell is the problem.
- Dark grey is the normal theme; a black page with a red error box means the page failed to load — the box names the step (`config`, `settings`, or `jobs`), fix that and press Retry.
- `window/neutralino-win_x64.exe` started on its own always uses port 7860 and ignores `SUPERTONIC_PORT`.

## Licence

Code MIT (Supertone). Model weights OpenRAIL-M. No API key, no payment.

Caps normalization uses Leipzig Corpora word lists (CC-BY-4.0,
https://wortschatz.uni-leipzig.de/en/download).
