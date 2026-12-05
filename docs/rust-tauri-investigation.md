# Rust + Tauri port — investigation and plan

Date: 2026-09-11. Status: investigation only. No code written.

---

## 1. What is here today

| Part | Size | Notes |
|---|---|---|
| Python app code | ~13,000 lines | `app.py` alone is 3,803 lines / 165 KB |
| Python tests | 22,653 lines, 82 files | 10 of them shell out to **node** to check JS |
| Frontend | `static/index.html`, 5,286 lines / 248 KB | one file, plain JS |
| Vendored JS | 546 KB | tiptap 2.4.0 + prosemirror-markdown |
| Shell | Neutralino (`window/neutralino-win_x64.exe`) | WebView2 |
| HTTP API | 39 routes | includes one SSE route, `/api/tab-events` |

The app is already a **local web app**: a Python HTTP server plus one HTML
page. Tauri also runs a WebView2 page. So the frontend is the easy half.

### Third-party Python the port must replace

| Python | What it does | Rust answer |
|---|---|---|
| `supertonic` 1.3.1 | main TTS engine, 4 ONNX sessions | **none exists — hand port** |
| `piper-tts` 1.8.0 | Piper voices | `piper-rs` exists |
| `kokoro-onnx` 0.6.1 | Kokoro voices | `tts-rs` / `kokoroxide`, hobby grade |
| `onnxruntime-directml` | GPU | `ort` crate, `directml` feature — **confirmed OK** |
| `espeakng_loader` | Slovak softening + Piper phonemes | `espeak-rs`, or call the exe |
| `sumy[lsa]` + `nltk` | 8 local summarizers | **no equivalent** |
| `num2words` | Slovak numbers | hand port (already partly hand-written) |
| `fastapi` / `uvicorn` | server | `axum` |
| `numpy` | aligner, audio maths | `ndarray` |
| ffmpeg (exe) | `atempo` speed | unchanged, still a subprocess |

---

## 2. Obstacles, worst first

### O1 — Supertonic has no Rust port (biggest risk)

`engines/supertonic.py` drives the pip package `supertonic`, which is
~1,500 lines of Python: a tokenizer, four `InferenceSession` objects, style
vectors, a flow-matching sampler with a `total_steps` loop, and chunking.
Porting means rewriting all of that in Rust and getting **the same audio**.

Extra traps already recorded in `CLAUDE.md`:

- the 1000-wide cross-attention limit (`MODEL_TEXT_IDS_LIMIT`) and the
  run-on splitter built around it;
- the DirectML GPU/CPU dual-session dance with a failure counter;
- the 1.5x model speed limit and the duration headroom at speed.

This one item is larger than everything else put together.

### O2 — one `ort` version for the whole binary

`ort-sys` declares `links = "onnxruntime"`. Cargo allows **only one** crate
in the graph to link a given native library. `piper-rs` pins
`ort = 2.0.0-rc.12` exactly, and the current `ort` release is newer.

So every engine must agree on one `ort` version. Expect to fork or patch
`piper-rs` (and whichever Kokoro crate is chosen). Plan for it; do not find
it at link time.

### O3 — espeak-ng licence

espeak-ng is **GPL-3.0**. Today Python loads it as a DLL at run time
(`espeakng_loader`), which keeps it at arm's length. `espeak-rs-sys`
**compiles espeak-ng from source with cmake and links it statically** —
that pulls GPL-3.0 into the shipped binary.

Safe routes: call `espeak-ng.exe` as a subprocess (a process boundary), or
load the DLL at run time as Python does. Decide before writing code,
because `piper-rs` links it by default.

This also touches `slovak.soften()`, which asks espeak-ng which Slovak
words to change.

### O4 — the summarizers

`summarize.py` exposes eight sumy algorithms (LSA, LexRank, TextRank,
Luhn, Edmundson, SumBasic, KL, Reduction) on top of NLTK tokenizers and
stop-word lists. Rust has nothing close.

Three ways out:

1. keep only the cloud summarizers (`summarize_google.py`,
   `summarize_nim.py`) — both are plain HTTP and port in an afternoon;
2. hand-port the two local algorithms that are really used;
3. keep a small Python sidecar for this one job.

### O5 — the test suite does not come along

22,653 lines of pytest hold years of behaviour. Rewriting them in Rust is a
second project, and it would lose that knowledge.

**Do this instead**: keep the 39 HTTP routes identical and run the existing
pytest suite against the Rust server as a black-box acceptance harness.
`tests/test_pronunciation_api.py` already drives a live server on
`127.0.0.1:7860`, so the pattern exists. The node-driven JS tests keep
working untouched, because the frontend does not change.

### O6 — the edit-run loop gets slower

Python: save, reload, hear it. Rust with `ort` plus a cmake-built espeak-ng:
a clean build is minutes, an incremental one tens of seconds. The Slovak
rules, the ramp curve and the reading view are still tuned by ear. That
tuning gets more expensive.

### O7 — numeric parity in the aligner and the normalizer

`aligner.py` is a numpy Viterbi over CTC log-probs plus resampling.
`normalize.py` is 767 lines of Slovak rules with hand-written tables.
Both port cleanly, but both need golden-output tests written **before** the
port, not after.

### O8 — smaller items, known cost

| Item | Rust |
|---|---|
| clipboard + hotkeys (`speak_clipboard.py`, ctypes) | `windows` crate — cleaner than ctypes |
| `WH_KEYBOARD_LL` hook (`tabhook.py`) | `windows` crate, same API |
| MCI audio playback | `rodio` |
| WAV read and write | `hound` |
| SSE `/api/tab-events` | `axum` SSE, or replace it with Tauri events |
| `detect_lang.py` | pure Python, no deps — a clean port |
| history JSONL plus sidecars | `serde_json`, direct |

---

## 3. What the port buys

- **One .exe.** No venv, and no `pip install onnxruntime` quietly killing
  DirectML — a real failure mode already recorded for this project.
- **Faster start** and lower idle memory.
- **Real packaging**: Tauri gives an installer, a tray icon, auto-update and
  code signing. Neutralino gives none of that.
- **Fewer moving parts**: the hotkey listener, the server and the window
  become one process instead of three.

---

## 4. Plan — phases, each one shippable

### Phase 0 — swap the shell only (1–2 days)

Replace Neutralino with Tauri. Keep the Python server as a **sidecar**
process that Tauri starts and stops. Frontend unchanged.
Gets: installer, tray, updater, one icon. Risk: near zero.
This is the phase that pays first.

### Phase 1 — port the pure-text core (no ONNX)

A new Rust crate holding `detect_lang`, `preprocess`, `structure`, `caps`,
`respelling`, `normalize`, `slovak` and `ramp` — about 2,500 lines, no
models, no GPU.
Gate: a parity harness that feeds the same inputs to Python and to Rust and
diffs the output. Build the harness first.

### Phase 2 — engines that already have Rust crates

Piper first (`piper-rs`), then Kokoro. This is where O2 (the `ort` version)
and O3 (the espeak licence) get settled for real, on the cheap engines.
Prove here: the DirectML session, the audio cache key, the ffmpeg `atempo`
speed path.

### Phase 3 — Supertonic (the big one)

Port the four-session pipeline. Keep the Python engine alive behind a
feature flag until `tests/test_baseline_golden.py` and
`tests/test_sk_supertonic.py` pass against the Rust one.

### Phase 4 — the server

`axum` with the same 39 routes and the same JSON. Run the existing pytest
suite against it. Change no route shape during this phase.

### Phase 5 — fold in the desktop parts

Move clipboard reading, hotkeys and the Ctrl+Tab hook into the Tauri
process. Delete the Python sidecar. Settle the summarizers per O4.

---

## 5. Rough size

| Phase | Effort |
|---|---|
| 0 shell swap | 1–2 days |
| 1 text core | 1–2 weeks |
| 2 Piper + Kokoro | 1–2 weeks |
| 3 Supertonic | 3–6 weeks, highest variance |
| 4 server | 1–2 weeks |
| 5 desktop and cleanup | 1 week |

Full port: about 2–3 months of focused work, and Phase 3 can overrun.

---

## 6. Questions to answer before Phase 1

1. Is the Supertonic ONNX graph set stable, or does upstream change it?
   A moving target makes a hand port a treadmill.
2. Which summarizers are really used? If only the cloud ones, O4 disappears.
3. Is GPL-3.0 acceptable for this app? If yes, O3 disappears and
   `espeak-rs` can link statically.
4. Keep the OpenAI-compatible route `/v1/audio/speech`? It shapes the axum
   layer.
