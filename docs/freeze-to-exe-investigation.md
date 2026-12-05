# One .exe without Rust — freezing the Python app

Date: 2026-09-11. Status: investigation only. No code written.
Companion to `docs/rust-tauri-investigation.md`.

---

## Short answer

Yes. Freeze the Python app with **PyInstaller** or **Nuitka**. You get a
shipped app with no venv and no pip. The GPU cannot break, because there is
no `site-packages` to install into — the DLLs are fixed at build time.

This does **not** need a rewrite. It needs about a week of packaging work
and one small but sensitive code change (see B1 below).

---

## 1. Does it really fix "pip broke my GPU"?

Yes, and completely.

The failure today is: `onnxruntime-directml` and plain `onnxruntime` install
into the same folder and overwrite each other's DLLs. A frozen build has no
installer at run time. The DLLs are copied in once, at build time, and
nothing can replace them.

Evidence that the hazard is live right now — this folder is in the venv:

```
18M  .venv/Lib/site-packages/~nnxruntime
```

That is a half-finished pip operation left behind. Exactly the class of
damage the freeze removes.

---

## 2. Size — what you actually ship

| Item | Size |
|---|---|
| Whole venv today | 442 MB |
| onnxruntime + DirectML.dll | 70 MB |
| piper | 45 MB |
| numpy | 36 MB |
| espeakng_loader | 19 MB |
| nltk | 15 MB |
| **Unused, can be dropped** | sympy 73 MB, pycountry 22 MB, pip 13 MB, setuptools 8 MB, pygments 10 MB |

Expect a bundle of roughly **200–250 MB**. The TTS models are **not** in it:
they already live in `~/.cache/supertonic3` and `~/.cache/huggingface`
(1.4 GB today) and are downloaded on first use. That stays the same.

---

## 3. Do not use `--onefile`

A real single file must unpack ~250 MB into `%TEMP%` on **every launch**.
That is seconds of delay each time, and antivirus scans it each time.

Use **one-dir** plus an installer (Inno Setup or WiX). The user still sees
one thing to install and one icon to click. Behind it is a folder.

---

## 4. Blockers, worst first

### B1 — user state would be written into a temp folder (data loss)

This is the important one, because it touches the files `CLAUDE.md` protects.

Five files do this:

| File | Line |
|---|---|
| `app.py` | 86 — `HERE = Path(__file__).parent` |
| `app.py` | 786 — `TIMING_DECISION_PATH` |
| `speak_clipboard.py` | 45 |
| `jobs.py` | 34 — `JOBS_DIR` |
| `respelling.py` | 21 |
| `slovak.py` | 99 |

Under a frozen build `__file__` no longer means "next to my code":

- **onefile**: it points into a temp folder that is **deleted on exit**.
  `pronunciation.json`, `pronunciation.bak.json`, `clipboard.json`,
  `history.jsonl` and `history/` would vanish every run.
- **one-dir under Program Files**: the folder is read-only for a normal
  user. Every save fails.

**The fix**: split the paths in two.

- read-only, ships with the app: `static/`, `data/sk_hard_words.json`,
  `*.default.json` — these resolve against `sys._MEIPASS`;
- read-write, user state: `pronunciation.json`, `pronunciation.bak.json`,
  `clipboard.json`, `history.jsonl`, `history/`, `jobs/` — these move to
  `%APPDATA%\Supertonic\`.

Write one helper, `user_data_dir()`, and route all six constants through it.
Add a one-time migration that copies existing files from the project folder
on first run.

`tests/conftest.py` and its `USER_STATE` list must follow the same helper,
or the tests protect the wrong path.

### B2 — onnxruntime DLLs are loaded by name, not by import

PyInstaller cannot see DLLs that are opened by string at run time. This is a
well-known onnxruntime problem and it fails only in the frozen build.

Needed in the spec file:

- `collect_all('onnxruntime')`;
- `onnxruntime.dll` **and** `onnxruntime_providers_shared.dll` copied to the
  output root as well as to `onnxruntime/capi/`;
- `DirectML.dll` (18 MB) copied explicitly;
- a runtime hook that calls `os.add_dll_directory()` on
  `sys._MEIPASS/onnxruntime/capi` **before** onnxruntime is imported;
- the MSVC redistributables: `msvcp140.dll`, `msvcp140_1.dll`,
  `vcruntime140.dll`, `vcruntime140_1.dll`. A missing `msvcp140_1.dll` is a
  common cause of error 126 / 1114.

Acceptance test: the frozen exe must print `DmlExecutionProvider` from
`onnxruntime.get_available_providers()`. Put that in the build script.

### B3 — uvicorn and fastapi load modules by name

`uvicorn` picks its loop and protocol classes from strings. PyInstaller will
miss them. Add hidden imports: `uvicorn.logging`, `uvicorn.loops.auto`,
`uvicorn.loops.asyncio`, `uvicorn.protocols.http.auto`,
`uvicorn.protocols.http.h11_impl`, `uvicorn.protocols.websockets.auto`,
`uvicorn.lifespan.on`, `uvicorn.lifespan.off`.

Symptom if missed: the server starts and then dies with no useful message.

### B4 — data files that ship inside packages

Each needs `collect_data_files` or `collect_all`:

- `espeakng_loader` — 19 MB of espeak-ng dictionaries and the DLL;
- `piper` — 45 MB, its own espeak data;
- `kokoro_onnx`;
- `nltk` — the code, but **not** its corpora. `sumy` needs the `punkt`
  tokenizer, which nltk downloads at run time to a user folder. Either ship
  `punkt` inside the bundle and set `NLTK_DATA`, or accept a first-run
  download, or drop the local summarizers (see O4 in the Rust document).

### B5 — three processes, one exe

`run.bat` starts three things: `python app.py`, `pythonw speak_clipboard.py`
and `neutralino-win_x64.exe`.

Frozen, the first two become subcommands of the same exe —
`Supertonic.exe --server` and `Supertonic.exe --clipboard`. `run.bat`
becomes a small launcher, or the logic moves into `app.py`. Neutralino stays
as it is, or is replaced by Tauri later (Phase 0 of the Rust plan; the two
plans do not conflict).

### B6 — antivirus

A PyInstaller exe that installs a **global low-level keyboard hook**
(`tabhook.py`, `WH_KEYBOARD_LL`) is a classic false-positive shape. Expect
SmartScreen warnings and possibly quarantine.

Fixes, in order of effect: code-sign the exe; prefer one-dir over onefile;
submit the build to Microsoft for a false-positive review.

### B7 — the build must be reproducible

Freeze the versions. `requirements.txt` today lists three packages loosely
(`sumy`, `num2words`, `markdown-it-py`) and does not mention
`onnxruntime-directml`, `supertonic`, `piper-tts`, `kokoro-onnx`, `fastapi`
or `uvicorn` at all. Write a pinned `requirements.lock` before the first
build, or two builds a month apart will differ silently.

### B8 — what does not change

- Development still uses `.venv`. The freeze is a release step only.
- The 82 pytest files still run against the source, unchanged.
- ffmpeg is still an external exe.
- Models still download to `~/.cache` on first use.
- Start-up will be **slower** than `python app.py`, not faster — a frozen
  Python still imports the same modules.

---

## 5. Two ways to build it

### Option A — PyInstaller one-dir plus Inno Setup (recommended)

- Mature, huge amount of prior art for onnxruntime specifically.
- A `.spec` file is plain Python, so the DLL rules above are easy to write.
- Build time: minutes.
- Output: a folder plus a normal Windows installer.

### Option B — Nuitka standalone

- Compiles to real C, so it starts faster and is harder to read.
- Fewer hidden-import surprises, because it follows imports properly.
- Build time: much longer (tens of minutes), and it needs a C compiler.
- Less prior art for the onnxruntime DirectML case.

**Go with A.** The problems above are all packaging problems, and A has the
most known answers. Nuitka is worth trying later if start-up time annoys you.

---

## 6. Plan — about one week

| Step | Work |
|---|---|
| 1 | Pin every dependency into `requirements.lock`. Build a clean venv from it and check `DmlExecutionProvider` is still there. |
| 2 | **B1 first**: add `user_data_dir()`, route the six path constants through it, add the one-time migration, update `tests/conftest.py`. Ship this to the normal app and live with it for a few days **before** freezing anything. |
| 3 | Write the `.spec`: `collect_all` for onnxruntime, piper, kokoro_onnx, espeakng_loader; the DLL copies; the runtime hook; the uvicorn hidden imports. |
| 4 | Build one-dir. Run the frozen exe and check: providers list, a Supertonic sentence, a Piper sentence, the Dictionary save, the hotkey, Ctrl+Tab. |
| 5 | Trim the bundle — exclude sympy, pycountry, pip, setuptools, pygments, lxml. Re-test. |
| 6 | Wrap in Inno Setup. Sign it if you have a certificate. |
| 7 | Add the build to a script so it is repeatable, with the provider check as a hard gate. |

Step 2 is the one with real risk to your data. Do it on its own, and do not
mix it into the packaging commit.

---

## 7. How this compares

| | Freeze (this doc) | Rust + Tauri |
|---|---|---|
| No venv, no pip | yes | yes |
| GPU cannot break | yes | yes |
| One installed app | yes | yes |
| Effort | ~1 week | 2–3 months |
| Shipped size | ~250 MB | ~60 MB |
| Start-up | same or slower | much faster |
| Edit-and-listen loop | unchanged | slower |
| Risk | one data-path change | Supertonic has no Rust port |

The freeze gets you the three things you asked for. The Rust port gets you
size and speed on top, for roughly ten times the work.
