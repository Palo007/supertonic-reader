# Packaging Supertonic as one EXE — the brief, and the shape of the answer

This file is the prompt the work was done from. It is kept because the
*constraints* are the interesting part; the build script is the easy part.

## The brief

> Package this application so that it is a **single EXE installer** and **no
> downloads except for the models and voices** are needed. At the same time I
> must be able to **continue to work on this project without any additional
> steps**.

## The two facts that decide everything

**1. A `.venv` is not portable.** `C:\Backup\Tools\TTS\.venv\Scripts\python.exe`
is a ~60 KB launcher. `pyvenv.cfg` points `home=` at the real Python installed
on this PC, and the standard library is *there*, not in the venv. Ship the venv
and it dies on any machine without that exact Python. So the installer carries
a **Python embeddable distribution** instead: a self-contained
`python.exe` + `python313.dll` + `python313.zip` (the stdlib), ~10 MB, that
needs nothing installed.

**2. The app writes its own folder.** `pronunciation.json`, `clipboard.json`,
`history.jsonl`, `profiles.json` and `mixes.json` are written next to `app.py`,
and `/api/config` reports that folder as `root` — a fact `tests/
test_live_server_guard.py` pins and CLAUDE.md forbids weakening. So the install
target must be **writable without admin**:

    %LOCALAPPDATA%\Programs\Supertonic

`Program Files` would need a separate data directory, which means changing what
`root` means, which means touching the one invariant that stops the word list
being destroyed. Not worth it. Per-user install, no admin prompt, no code change.

## What was already fine

Models and voices are **not** in the repo. `engines/kokoro.py:54` and its
siblings put them in `~/.cache/supertonic3` — 1.7 GB on this machine today.
`downloads.py` fetches them on demand, resumable and sha256-checked. That is
exactly the "except for the models and voices" the brief allows, and both the
dev copy and the installed copy share the one cache. Nothing to do.

## What was NOT fine: two hidden downloads

Neither is a model, so both had to be killed.

| What | Where it came from | Fix |
|---|---|---|
| `ffmpeg.exe` | `app.py:152` — `shutil.which("ffmpeg")`, found on PATH via winget | look in `<app>\bin\ffmpeg.exe` **first**; setup downloads it there |
| `nltk punkt_tab` | `summarize.py:91` — `nltk.download(...)` the first time sumy summarizes | pre-fetch into `<app>\nltk_data` at build time, point `NLTK_DATA` at it |

### ffmpeg is the one thing setup still downloads, and the numbers say why

Measured: `ffmpeg.exe` is **0.5 MB**. It cannot run without `avcodec-63.dll`
(86 MB), `avfilter-12.dll` (29 MB), `avformat-63.dll` (22 MB) and four more —
**147 MB on disk** in the smallest build that is licence-clean. Bundling it made
the installer 154 MB; leaving it out makes it **109 MB**.

And it buys exactly **one** feature: `atempo` in `app._faster`, which speeds
audio past the rate the model manages on its own. The MP3 lane does not need it
— measured, the bundled `libsndfile` 1.2.2 reports `MPEG_LAYER_III: True`, so
`jobs.py`'s ffmpeg branches are a fallback for hosts whose libsndfile cannot,
which this one can.

So `installer\fetch-ffmpeg.ps1` downloads it during setup, as an **optional
task you can decline**, and three rules make that safe:

- **a failed or declined download is not a broken install.** The app runs
  without ffmpeg; only speeds above the model's cap become silent no-ops, which
  is the behaviour `app.py` already had and warned about. Inno does not check
  `[Run]` exit codes, so a failure cannot fail the install.
- **it is repairable, and that is the whole reason it may fail.** There is a
  Start-menu item, `Download or repair ffmpeg`, and the missing-ffmpeg warning
  in `app.py` names it. A declined download that could not be undone would be
  the same mistake the aligner re-offer button exists to prevent.
- **the URL is pinned to an immutable tag, not to `latest`.** BtbN rebuilds the
  `latest` assets daily, so a `latest` URL plus a sha256 is a check that fails
  every day. `autobuild-2026-09-18-13-22` never changes, so the sha256 is real.
  Pass `-BundleFfmpeg` to put all 147 MB back inside the installer.

A third was nearly missed: the **embeddable Python has no `tkinter`**, and
`overlay.py` — the reading card, `overlay_enabled` defaults **on** — is Tk.
The build copies `_tkinter.pyd`, `tcl86t.dll`, `tk86t.dll`, `Lib\tkinter` and
the `tcl\` tree out of the dev Python and sets `TCL_LIBRARY` / `TK_LIBRARY`.
Without it the card is silently dead, because `overlay.py`'s own rule is that
*every failure lands on "no card", never on a broken read* — so it would never
have complained.

## How the dev workflow survives untouched

The whole answer is **one `if exist`**. `run.bat` and `read-clipboard.bat` now
ask which Python is there:

```bat
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0runtime\python.exe"
```

- In `C:\Backup\Tools\TTS` the `.venv` exists → the same Python as yesterday.
- In the installed copy there is no `.venv`, but there is `runtime\` → the
  bundled one.

Nothing else in the repo knows packaging exists. `pytest` is unchanged,
`run.bat` is unchanged to use, the source ships as plain `.py` files — there is
no freeze step, no `sys._MEIPASS`, no import hooks, no PyInstaller spec to keep
in sync. **That is why PyInstaller was rejected**: it would have made every
`Path(__file__)` in this repo a question, and this repo has a lot of them.

## The build, in order

`installer\build.ps1` does this and prints the size of each part:

1. fetch the Python embeddable zip (cached in `build\cache`, one download **on
   the build PC only**) and unpack it to `payload\runtime`;
2. rewrite `python313._pth` so `import site`, `..` (the app folder) and
   `Lib\site-packages` are on the path;
3. **copy `.venv\Lib\site-packages`** into the runtime, minus a trim list. Copy,
   not re-resolve: re-running pip risks pulling plain `onnxruntime` over
   `onnxruntime-directml`, which CLAUDE.md calls out as silently killing the
   GPU. The working set is copied exactly as it works today. `~*` leftovers
   from a half-finished pip run are skipped;
4. graft `tkinter` in;
5. ship `fetch-ffmpeg.ps1` to `payload\tools` (or, with `-BundleFfmpeg`,
   download the LGPL ffmpeg, **run it** and refuse `--enable-gpl`, then prune
   `ffplay`/`ffprobe` and copy the rest to `payload\bin`);
6. pre-fetch `punkt_tab` to `payload\nltk_data`;
7. copy the app: `git ls-files`, minus `tests/`, `ui_qt/`, `scripts/`,
   `tools/`, `gate-samples/` and `data/`, plus `window\` (the neutralino exe
   is gitignored but needed) and the one `data\` file the app opens —
   see *The payload ships what the app opens* below;
8. generate `payload\licences\` — see below;
9. hand `payload\` to **Inno Setup** (`ISCC.exe`), which emits one
   `build\SupertonicSetup-<version>.exe`.

## The payload ships what the app opens, not what built it

Two folders looked like app data and were not. Trimming them took the installer
from 109 MB to **95 MB**:

- **`data\`** is 29.2 MB in 14 files, and the app opens **one** of them —
  `sk_hard_words.json`, 4 KB, at `slovak.py:99`. The other thirteen
  (`words\en.txt` 12 MB, `sources\sk_freq_2018.txt` 9 MB, the measurement
  reports) are **input to `tools\build_sk_data.py`**, which produced that file,
  and `tools\` was already excluded. Shipping the inputs beside the output is
  shipping the sawdust with the table.
- **`nltk_data\`** is 14.5 MB because `nltk.download('punkt_tab')` fetches 18
  languages *and* leaves a zipped copy of the same data beside the unpacked
  one. `summarize_text` aliases Slovak to `czech` and everything it does not
  recognise to `english`, so sixteen of them can never be reached. Shipping two
  is **0.9 MB**.

`$KeepData` and `$KeepLangs` in `build.ps1` are the allow-lists, and
`tests/test_payload_trimming.py` is what stops them becoming a lie. It reads
both lists **out of the build script** and checks them against the running
code: it wraps `sumy`'s `Tokenizer`, drives `summarize_text` with thirteen
language codes including nonsense and the empty string, and fails if a name is
asked for that the installer drops; and it scans every shipped module for the
*name* of any dropped `data\` file. A hand-kept list nobody checks is the
failure this project keeps writing down; this one is checked by running the
thing it makes claims about.

Verified in the packaged build, not merely in the repo: `slovak.soften("deti")`
still answers `ďeťi` with `hotel` and `telefón` left hard, and `en`, `sk`, `cs`
and a language that falls back to english all still summarize.

## Sharing it: the source is Apache-2.0, the installer is not

`LICENSE` at the repo root is Apache-2.0, and `NOTICE` says what that covers.
The **installer is GPL-3.0**, and this is not a choice so much as a
consequence: `slovak.py:126` does `from phonemizer.backend import
EspeakBackend`. **phonemizer is GPL-3.0 and espeak-ng is GPL-3.0-or-later**,
they are imported into the app's own process, and Piper voices, Kokoro voices
and Slovak softening all depend on them. A program that links GPL-3.0 code is
distributed under the GPL-3.0. Nothing in this repository links to them; the
installer does, by installing them.

So the installer shows `licences\INSTALLER-LICENSE.txt` on its first page,
before anyone installs it. It names both licences, says which applies to what,
and carries the written offer of source the GPL asks for.

`installer\collect_licences.py` generates `licences\THIRD-PARTY.md` **from the
payload**, and copies each package's own licence file into
`licences\python-packages\<name>\`. It reads the shipped `*.dist-info` rather
than a hand-kept list, because a hand-kept list goes stale the first time a
dependency moves — and a stale notice is worse than none, since it is a claim
nobody checked. It sorts packages into copyleft, weak copyleft and the rest,
and reports an unreadable licence as `unknown` rather than guessing one.

ffmpeg is the easy one: an **LGPL** build, run as a separate child process,
never linked, shipped as `ffmpeg.exe` plus replaceable DLLs — which is what the
LGPL asks for and what a static link would not give. Both the build script and
`fetch-ffmpeg.ps1` **run the binary** and refuse `--enable-gpl` or
`--enable-nonfree`, because a filename with `lgpl` in it is a hope, not a proof.

The **user's live state files are never copied.** `app.py:1743` calls
`seed_runtime_files()` at import, which copies `*.default.json` in on first
run. A fresh install therefore starts with the seed word list, and
`C:\Backup\Tools\TTS\pronunciation.json` is never read, never written, never
looked at by the build. That was a deliberate choice, and it is the same rule
as the first section of CLAUDE.md.

## One footgun, left in on purpose

`run.bat` kills whatever is listening on port 7860 before it starts. So
launching the installed app **stops your dev server**, and launching `run.bat`
in the repo stops the installed one. That is the safe direction: two servers
would be two writers of the same kind of files. And the case that actually
destroys data — running `pytest` against a server serving a *different* folder
— is already refused by `_skip_reason()` in `tests/test_pronunciation_api.py`,
because `/api/config` reports `root`. Do not "fix" this by giving the installed
copy its own port.

## Rebuild command

```
powershell -ExecutionPolicy Bypass -File installer\build.ps1
```

Add `-SkipInstaller` to stop after `payload\` (useful to test the bundle by
running `build\payload\run.bat` directly, which is the fastest way to prove the
runtime works before waiting on compression).
