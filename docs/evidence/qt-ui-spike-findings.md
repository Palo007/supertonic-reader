> **Archived 2026-09-25.** This was `ui_qt/README.md`. The PySide6 front end was
> removed as a dead end (`git rm -r ui_qt/`); the summary is in `docs/dead-ends.html`.
> The code is in git history before that commit. `stretch.py` (repo root) is the
> part that survived: the hotkey lane bakes its speed ramp with it.

# ui_qt — the parallel PySide6 front end

Plan: `docs/parallel-qt-ui-plan.md`. Ledger: `docs/evidence/qt-ui-scope-1.review-ledger.md`.

Nothing here is wired into the running app. Teardown is `rm -rf ui_qt/`.

## A12 — the speed-ramp spike: **FAIL**

Date: 2026-09-11. PySide6 6.11.2, Python 3.13.14, Windows 10.
Clip: `ramp_sample.wav`, 30.17 s, 16-bit PCM mono 44100 Hz, from
`POST /api/speak` (supertonic:F1, GPU/DirectML).
Script: `scripts/ramp_diag.py`.

**`QMediaPlayer.setPlaybackRate()` stops playback.** Not a glitch, not a
jump, not a pitch shift — the player stops. The plan's three fail conditions
were written for a player that keeps playing; the real failure is worse than
any of them.

### Evidence — each row is 3 runs

| What the run does | Survived |
|---|---|
| play, never touch the rate | **3 / 3** |
| set 1.7x once, before play, never again | **3 / 3** |
| **control: 80 ms timer running, rate never set** | **3 / 3** |
| one `setPlaybackRate` 3 s into playback | 3 / 3 (one earlier run died: 3/4 overall) |
| ramp, one call every 1000 ms | 2 / 3 |
| ramp, one call every 500 ms | 2 / 3 |
| ramp, one call every 250 ms | 2 / 3 |
| ramp, one call every 150 ms | **0 / 3** |
| ramp, one call every 80 ms — what the feature needs | **0 / 3** |
| ramp at 80 ms, `QT_MEDIA_BACKEND=ffmpeg` | **0 / 3** |
| ramp at 80 ms, `QT_MEDIA_BACKEND=windows` | **0 / 3** |

The control row is the one that matters. Same timer, same curve maths, same
80 ms cadence — only the `setPlaybackRate` call removed — and playback runs
to the end every time. The timer is innocent. The call is the fault.

When it dies, `position()` jumps to 30.17 s (the **end** of the clip) within
~0.1 s and the state goes to `StoppedState`. It reads like the rate change
is being applied to the position, not to the clock.

### What this rules out

- **Not the backend.** Qt's FFmpeg and Windows backends fail identically.
- **Not the clip.** Plain 16-bit PCM mono; it plays start to finish untouched.
- **Not the timer.** See the control row.
- **Not step size.** Smaller steps fail *more*: 80 ms (Δ≈0.01x) never
  survives, 1000 ms (Δ≈0.12x) usually does. Frequency is the variable.
- **Not a threshold to tune around.** There is no reliable cadence. Even one
  call per second dies a third of the time.

### A separate bug found on the way, worth keeping

`player.play()` immediately after `player.setSource()` races the loader:
`PlayingState` arrives before `LoadedMedia`, and playback stops after ~0.5 s
with no error. Wait for `MediaStatus.LoadedMedia`, then call `play()`.
Whatever scope 1 ends up doing, `player.py` needs this.

### What it means

`CLAUDE.md` is explicit that one-speed-per-sentence is a rejected design with
an audible jump, and that the browser lane rides `playbackRate` retimed every
80 ms. Qt cannot be in that lane through `QMediaPlayer`.

Gate 2 of the plan (§10) says: stop, or accept a documented downgrade. This
is the documentation. The options, none of them free:

1. **Drop the ramp in the Qt UI.** Scope 2 loses the flagship feature and the
   Qt window becomes a strictly worse client — which is exactly the death
   gate 3 describes.
2. **Bake the ramp into the audio.** Ask the server for each sentence at its
   own speed. That is the rejected design: the speed can then only change at
   a sentence boundary, and the first step is audible.
3. **Stop using `QMediaPlayer`.** Feed PCM to a `QAudioSink` and resample in
   the app, so the rate is continuous and under our control. This is the only
   route that keeps the good lane, and it is real work — not part of scope 1
   as planned, and it needs its own spike before anyone commits to it.

**A12 as written is failed.** Option 3 was then spiked and it works — see below.

## Option 3 spiked: bake the ramp, never call setPlaybackRate — **WORKS**

Date: 2026-09-11. Owner confirmed by ear **twice**: once before the drift fix
below, and again on the corrected renders. The ramp eases smoothly, the
constant-1.7x clip keeps its pitch, and the post-fix speeds sound right.

The move is to stop asking the player to change speed at all. Stretch the
audio ourselves, write a normal clip, and play it the way we measured as
reliable 3/3: `setSource` -> wait for `MediaStatus.LoadedMedia` -> `play()`,
and never touch the rate again.

`stretch.py` (repo root — it is product code, shared with the hotkey lane) is WSOLA overlap-add — the same family as ffmpeg's
`atempo`. **Not resampling**: resampling would change speed and pitch
together and put the voice up about nine semitones at 1.7x.

| Measure | Result |
|---|---|
| bake 30.17 s source -> 28.29 s ramped | 3.05 s, **9.3x faster than real time** |
| bake the same source at a flat 1.7x | 1.00 s, 17.7x faster than real time |
| length accuracy at a flat 1.7x | 17.74 s against an exact 17.75 s — **0.33%** |
| playback of the baked file | ran to the end, 0 rate calls, 0 stalls |
| pitch | preserved (WSOLA, not resampling) |
| speed change granularity | every 512 samples — **~12 ms**, finer than the browser's 80 ms |

### Why this is better than what the browser does, not just equal

- **Finer.** The browser retimes every 80 ms. Baking changes speed every
  synthesis hop, about 12 ms.
- **The clock is right for free.** `CLAUDE.md` requires the ramp clock to be
  "seconds already heard" and to stop while paused. A baked ramp lives on the
  audio timeline, so pausing cannot spend it. No timer to get wrong.
- **It answers the old objection.** `CLAUDE.md` rejected "ask the server for
  a slower clip" because speed could then only change at a sentence boundary.
  Baking changes it *inside* the clip, many times a second.

### A drift bug the tests caught, kept here because it is invisible by ear

The first version advanced the analysis position from wherever the WSOLA
search had *landed*, so every search nudge accumulated. The clip came out
**4.9% short at 1.7x** — a "1.7x" render was really about 1.51x. Nobody can
hear that: it is simply slightly slower speech, and it sounds correct.

The fix is to pace from an exact ideal position that advances by
`HOP_SYN * rate` every frame, and let the search nudge only *which* samples
are read, never the pacing. After it: 0.33% at 1.7x, confirmed twice over
(17.74 s against an exact 17.75 s, and the ramped clip landing on 28.29 s,
which is what integrating the curve predicts).

This is the argument for test 14 existing at all. Run the harness with:

```
ui_qt/.venv/Scripts/python.exe ui_qt/scripts/check_stretch.py
```

### Tests — all seven verified passing against the real stretcher

| # | Test | Result |
|---|---|---|
| 13 | rate 1.0 is transparent | in 264600, out 263680 |
| 14 | rate 1.7 gives `len/1.7` | 0.33% off |
| 15 | **pitch preserved** | 440 Hz in, 440 Hz out (resampling gives 748) |
| 16 | rate callback gets output seconds, rising | 396 calls, last 4.598 s = output length |
| 17 | no NaN, no inf, nothing over 1.0 | peak 0.6908 |

Test 15 is the one that matters. It fails the moment somebody "simplifies"
WSOLA into resampling — a change that looks like a cleanup and raises the
voice nine semitones.

### What it still costs — name these before building

1. **Word highlighting breaks unless timings are warped too.** *(Mechanism
   built 2026-09-11: `stretch()` returns `(out, mapping)` and `warp()` moves a
   time through it. The input column is `ideal`, never `ana` — see
   `test_18_*`. Applying it to real timings is still scope 3.)* `CLAUDE.md`
   says the highlight reads media time and the word rows are in media time.
   Baking **warps the media time axis**, so every word timing from
   `POST /api/timings` must be warped through the same curve. This is real
   work and it lands in scope 3, not scope 1.
2. **Per-sentence state.** The app synthesizes sentence by sentence, but the
   ramp clock is cumulative across them. The stretcher needs to carry
   "seconds heard so far" between calls.
3. **Latency at read start.** ~1 s of CPU to bake the first 8 seconds. It
   overlaps with synthesis, which was measured at 4.4 s for this clip, so it
   should hide — but it must be measured, not assumed.
4. **Only the ramp needs baking.** After 8 seconds the rate is 1.0 and the
   audio is copied untouched, so the cost is one-off per read, not per second.
5. **Where the rest of the speed comes from is undecided.** Today the engine
   makes audio up to 1.5x and ffmpeg `atempo` does the rest. Baking could do
   all of it, or only the ramp portion. Pick before scope 2.

### Verdict

**Scope 2 is no longer gated shut** — it is gated on warping the word
timings (point 1), which is a scope-3 problem. The ramp itself has a working
Qt route.

## Files

| File | What |
|---|---|
| `backend.py` | the seam - stdlib only, no Qt, no process spawning |
| `main.py` | the window: text box, voice picker, Speak, status line |
| `player.py` | playback. Never changes the rate; waits for `LoadedMedia` |
| `start.bat` | the launcher - attaches to a running server, never starts one |
| `tests/` | 49 tests, run by the ROOT `.venv` with no config change |
| `scripts/mem_snapshot.py` | A11 - summed USS, server reported apart |
| `scripts/ramp_diag.py` | the A12 harness — modes `flat10`, `flat17`, `one`, `ramp`, `tick` |
| `../stretch.py` | WSOLA time-stretch, rate is a function of seconds heard. **It lives at the repo root, not here**: the hotkey lane bakes its ease-in with it, and `git rm -r ui_qt/` must not take that with it. Scope 2 wires it into `player.py`; scope 1 does not |
| `scripts/render_ramp.py` | bakes `ramp_baked.wav` and `flat17_wsola.wav`, reports speed |
| `scripts/play.py` | plays a wav the safe way (wait for `LoadedMedia`) |
| `scripts/ramp_spike.py` | first attempt; superseded by `ramp_diag.py` |
| `ramp_sample.wav` | the 30 s clip (git-ignored by `*.wav`) |
| `.venv/` | PySide6 6.11.2 + psutil 7.2.2 + numpy 2.5.3 (git-ignored by `.venv/`) |

Reproduce:

```
WATCH_S=8 ui_qt/.venv/Scripts/python.exe ui_qt/scripts/ramp_diag.py ramp 80
WATCH_S=8 ui_qt/.venv/Scripts/python.exe ui_qt/scripts/ramp_diag.py tick 80
```


## Scope 1 — what is built

A window with four things and nothing else: a text box capped at 5000
characters, a voice picker, a **Speak** button, and a one-line status bar.
No ramp (scope 2), no word highlighting, no Dictionary, no History.

Run it with the server already up:

```
ui_qt\start.bat
```

With no server it prints what to do and exits non-zero — it never starts one,
because a second server is a second writer of the user's word list.

Tests, under the **root** `.venv` (it never needs PySide6):

```
.venv/Scripts/python.exe -m pytest ui_qt/tests -q
```

### A bug the new tests found in `stretch.py`

`stretch()` sized its output buffer at `len(x) + FRAME`. That is fine while
the rate stays **above** 1, where the output is shorter than the input. At a
rate **below** 1 the output must be longer, so the buffer filled and the loop
stopped early — the clip was **truncated instead of slowed**. Asked for 0.8x
on a 2.0 s clip it returned 2.0 s of audio where 2.5 s was due.

The buffers now grow on demand. Nothing changes for rates above 1, so all
seven checks in `scripts/check_stretch.py` still pass unchanged.


## A11 — the memory measurement, run 2026-09-11

Metric: summed **USS**, median of 3 samples per state (D8). `scripts/mem_snapshot.py`
measures each process group directly, so a client figure never depends on the
server's.

| State | client USS | server | note |
|---|---|---|---|
| 1 — server alone | — | 529.6 MB | idle, before any synthesis |
| 2 — WebView, idle | 59.5 MB | 594.2 MB | page loaded and live, no read |
| 3 — Qt, idle | 29.3 MB | 588.7 MB | voices loaded, nothing spoken |
| **2 — WebView, after a real read** | **110.9 MB** | 1399.8 MB | ~2 min, owner driving |
| **3 — Qt, after a matched read** | **31.3 MB** | 1489.7 MB | 24x text, 6 clips spoken |

Every state was stable to 0.1 MB across its three samples.

### Gate 1: the ratio passes, the absolute number does not

> Abandon if `client2 − client3 < 120 MB`, **or** if `client3 / client2 > 60%`.

| Comparison | saving | ratio | |
|---|---|---|---|
| idle vs idle | 30.2 MB | 49% | |
| **after a real read** | **79.6 MB** | **28%** | ratio **PASS**, saving **FAIL** |

Qt is **28% of the WebView — a 3.5x win** — and the saving is 79.6 MB against
the 120 MB the gate demands. The ratio test, which is the one that asks "is Qt
meaningfully lighter", passes by a wide margin. The absolute test does not.

**Correction (the first write-up of this got it wrong).** An earlier version of
this section said the 120 MB was sized against the plan's "nine
`msedgewebview2` processes" claim and was therefore built on a false premise.
That is not where the number comes from. D8 derives it from measurement noise:

> A Chromium tree drifts ±30–40 MB per run, so the gate must sit ~3x the noise
> floor.

So 120 MB means "the saving must be clearly larger than the error bars", not
"the WebView should be this big". The nine-processes claim justified choosing
**USS over working set**, which is a different decision. That claim *is* wrong
here — the app owns two `msedgewebview2` processes and the other seven belong
to `ms-teams.exe` — but it does not undermine the 120.

The premise that actually holds up the 120 is the ±30–40 MB between-run drift,
and **nobody has measured it.** The stability quoted above is *within* a single
run (0.1 MB); between-run drift means cold-starting everything and repeating,
which was not done.

### Gate 1 was overruled, deliberately — 2026-09-11

The owner retired the absolute test in favour of the ratio. This is recorded as
a **decision, not a finding**: no claim is made that 120 MB was the wrong
number, and the drift premise behind it remains untested. The judgement is that
**3.5x lighter is the result the effort was for**, and that a proportion is the
honest way to state it — a ratio needs no noise floor, which is the one thing
about this measurement that was never verified.

What stands from now on: **gate 1 is `client3 / client2 > 60%`.** Measured 28%.
Passed. See ledger D23.

### What the server drift does and does not affect

The server grew all run: 529.6 → 594 → 1400 → 1490 MB. States 2 and 3 are
89.9 MB apart, outside D21's ±40 MB band.

It does **not** contaminate the gate. D21 assumed the client figure is obtained
by subtracting a server total; `mem_snapshot.py` measures the neutralino tree
and the Qt process directly instead, so `client2` and `client3` never contain a
server term to cancel. The band is worth keeping as an environment sanity
check, not as a correctness condition on the subtraction.
