# The engine adapter interface — roadmap item 7

Status: **built**. `engines/base.py` is the contract, `engines/__init__.py`
the registry, and `engines/supertonic.py` the first adapter. `app.py` calls
through it and all tests pass. This note explains why the boundary sits where
it does.

## Two layers, not one

`app.py` had one `Engine` class meaning "a Supertonic model loaded on one ONNX
provider", and a module-level `synthesize()` doing caching, speed handling and
lane scheduling around it. Splitting that in the obvious place — "make `Engine`
abstract" — would have been wrong, because most of what surrounded it was not
Supertonic-specific at all.

The split is by one question: **would Piper need this too?**

| Belongs to the **adapter** | Belongs to the **router** (`app.synthesize`) |
|---|---|
| Model files, tokeniser, phonemiser | The disk audio cache |
| Voice list, speaker metadata, licences | Clamping speed, the ffmpeg `atempo` pass |
| Step count, or having none | `note_preview` / `cpu_lane_open` timing |
| Its own sample rate | Picking the adapter from the voice name |
| GPU/CPU sessions, **its own locks**, its own fallback | `trim_silence` |

The one that surprises people is the last row on the left. The DirectML
failure counter, `GPU_FAILURE_LIMIT`, the two `Engine` singletons and the
per-engine `threading.Lock` all moved **inside** the Supertonic adapter. They
are facts about a fragile DirectML session, not about text-to-speech. Piper is
CPU-only and has none of them; Kokoro's GPU story is its own.

What stays in `app.py` is `PREVIEW_QUIET` and `cpu_lane_open()`, because those
are about the machine's shared CPU and are true across engines.

## The interface

```
TTSEngine
  id, label, version, sample_rate, capabilities
  list_voices()  -> [Voice]        installed and usable, no model load
  languages()    -> {str}          union of its voices'
  voice(id)      -> Voice | None
  is_ready()     -> bool           item 13 asks before offering a download
  load()                           optional warm-up
  backend_name() -> str            for the X-Backend header
  synthesize(text, voice, lang, *, total_steps, speed, role) -> Synth
  validate_text(text) -> (ok, [bad chars])
  phonemise(text, lang) -> str | None
```

`Synth` carries `wav`, `duration`, `sample_rate`, `backend` and `elapsed`. The
rate travels with the audio instead of being read from a global — that global
is exactly what breaks when a 22050 Hz Piper voice and a 44100 Hz Supertonic
voice are both installed. `elapsed` starts once the engine holds whatever lock
it needs, so waiting for a busy GPU is still not counted as synthesis, which is
what `X-Synth-Seconds` has always meant.

Two methods are not in the roadmap's list of four and are here because the
code demanded them:

- **`validate_text`** — `clean_text()` used to reach into
  `engine().tts.model.text_processor`. It sits inside the text pipeline, so it
  could not keep asking a global engine once there was more than one. See
  *question 3*.
- **`phonemise`** — item 8's stated payoff for the Dictionary tab. Adding it
  later would have meant reopening every adapter.

## Answers to the questions Gate A had to settle

### 1. `LANGUAGES` — per engine, or one union?

**Neither: languages belong to the voice.**

One Supertonic voice speaks all 31 languages. One Piper voice speaks exactly
one — `sk_SK-lili-medium` is Slovak and cannot be anything else. An
engine-level language list cannot express both, so `Voice.languages` holds it,
`TTSEngine.languages()` is the union of its voices', and the app's list is the
union across engines.

`app.LANGUAGES` stays where it is as the **display** list: the code-to-name
table plus the two pseudo-codes `auto` and `na`, which are app concepts the
router resolves before any adapter is called. No adapter ever sees `auto`.

The UI change this implies: picking a voice narrows the language list. That is
item 12's job, not item 7's.

### 2. The audio cache key — CLAUDE.md rule 4

The key was `(KEY_VERSION, text, voice, lang, total_steps, speed)`, and
leaving the backend out was deliberate: Supertonic on the GPU and on the
CPU produce the same audio, and the fallback path depends on that being true.

**That stays true, and stays out. Two other things went in:**

- **`engine.id`** — Piper and Supertonic produce genuinely different audio for
  the same text and the same voice name. Without this, a bare `F1` cached by
  one engine could be served for the other.
- **`engine.version`** — new weights are new audio. Item 13 pins versions, so
  the value already has to exist; putting it in the key is what makes an
  upgrade invalidate the right clips instead of all of them.

The execution provider still stays out, for the original reason.

`KEY_VERSION` went from 1 to 2, which retires the existing cache once. That is
the correct cost and it is paid once.

**This also closes a bug that looked like a separate job.** A cache hit's
duration is `len(wav) / rate`, and the rate comes from the voice rather than
from the file — which is only safe if one key can never name audio at some
other rate. It cannot, because a rate change means a different voice, a
different engine or a different version, and all three are now in the key. So
`audio_cache.get()` needed no change at all.

### 3. `clean_text` reaches for a global engine

`clean_text()` is step four of the five-step text pipeline that CLAUDE.md says
must be kept identical in three places, and it asked `engine()` — a Supertonic
singleton — which characters were unsupported.

It became `clean_text(text, eng=None)`, calling `eng.validate_text(text)`.
`None` means the default engine, which keeps the pronunciation editor and
respelling's own re-check working — neither of those knows which voice a word
will one day be read in.

Two of the three pipeline places pass a real engine (`/api/speak` and the jobs
path, both via `engine_for(voice)`). **The third cannot: `SegmentRequest` has
no `voice` field.** `/api/segments` splits text and never says who will speak
it, so it asks the default engine. That is a real limitation, recorded here
rather than papered over: item 12 gives the request a voice, and then it can
name the engine that will really speak.

Engines that phonemise through espeak-ng answer `(True, [])` and make the step
a no-op, so nothing else has to know.

## What moved, and what it cost

The blast radius was small, which is why "no behaviour change" was achievable:

- `jobs.py` **never imports `app`.** It takes `synth`, `synth_cpu` and
  `cpu_lane_open` as injected callables, so the two-lane job path needed no
  change at all.
- Outside `app.py`, only `tests/test_caps_regression.py` touched engine
  internals, and it goes through `app.engine()`, which still exists.
- Inside `app.py`, the whole Supertonic surface was five lines: the voice
  style lookup, the two `tts.synthesize` calls and two `validate_text` calls.
  Everything else was scheduling and plumbing, and it stayed.

`app.py` keeps `engine()`, `cpu_engine()` and `using_gpu()` as thin shims onto
the adapter, because `/api/config`, `warm_cpu_engine` and that one test ask the
app rather than an engine.

`app.synthesize()` kept its signature, so `jobs.py`, `/api/speak` and every
test call it unchanged. It is now the router: resolve the voice to an engine,
check the cache, clamp the speed, call the adapter, apply ffmpeg, cache the
result.

Test changes were confined to the wiring, not the assertions: the fixtures that
stood in for the GPU and CPU engines now stand in on the adapter
(`app._supertonic.session` / `.cpu_session` / `.using_gpu` / `.gpu_failures`)
instead of on `app` module globals. What each test proves is unchanged.

## What items 8 and 9 proved

The interface survived two more engines without changing shape. Three things
it did have to grow, each because a real engine forced it:

**`Capabilities.handles_speed`.** Piper's `length_scale` looked like a proper
duration control but is sub-linear: asking for 3.0x delivered 1.80x, and 2.0x
delivered 1.54x. Rather than let the speed slider quietly lie, Piper declares
`handles_speed=False`, the router calls it at 1.0, and ffmpeg's `atempo` does
the whole job. Measured again afterwards: accurate within a few percent at
every speed. `_faster` had to learn to slow down as well as speed up, which
it had never needed to do when Supertonic was the only engine.

**`Licences.redistributable()` got stricter.** It used to reject only
"unknown". Piper's `en_US-lessac-medium` is Blizzard 2013 — a real licence
with real conditions — which parsed as "custom" and therefore passed. Calling
that redistributable would have been exactly the mistake the four-licence
record exists to prevent, so "custom" is refused too.

**`is_loaded()`** was added when `/api/config` needed to answer "is a model in
memory" without poking at a private field. `is_ready()` means the files are on
disk; `is_loaded()` means the next call is instant. Item 12 needs both.

Everything else held. Piper disagrees with Supertonic about sample rate, about
languages per voice, about having a step count at all, about phonemes and
about GPUs — and all five were answered by `Voice`, `Capabilities` or a
default method, so nothing outside `engines/piper.py` learned the word Piper.

The `jobs.py` rate, left undone at item 7, is done: `JobManager` takes a
`rate_for` hook injected the same way `synth` is, so a 22050 Hz Piper job is
no longer written at 44100.

Two things Kokoro caught that were about the app, not the model:

- It cannot run on DirectML — it dies inside `ConvTranspose` with the same
  "the parameter is incorrect" fault Supertonic guards against. `kokoro-onnx`
  builds its own session from whatever providers exist, so the adapter builds
  a CPU one and hands it over. This is the clearest justification yet for
  provider choice living inside the adapter.
- Its first `list_voices()` loaded the whole 325 MB model, and `/api/config`
  calls that on every page load. The voice names are in a numpy archive, so
  they are read from the zip directory instead: 54 names in 13 ms.

## Drift guards

Two `assert`s run at import in `app.py`, because both facts are now stated in
two places and silence is the worst way to find out they disagree:

- Every language any registered engine claims must be listed in `LANGUAGES`.
  This started as "must equal Supertonic's list" and had to become a union the
  moment Kokoro arrived speaking Mandarin, which Supertonic cannot. It is
  deliberately not an equality in the other direction: `LANGUAGES` may list a
  language nothing installed speaks yet, because downloading a voice pack
  makes one speakable and the display list must not change with it.
- `PREVIEW` / `JOB` / `JOB_CPU` must match the adapter's own copies. The
  adapter spells them out rather than importing them from the app it plugs
  into, so this is where the two copies are held to each other.

**Libra TTS** (`engines/libra.py`, CPU only, no numeric speed so `handles_speed=False`): built locally by `tools/libra/build_model.py`, not downloaded; `list_voices()` is empty until it has been run.

### Expressive controls (step P2)

`Capabilities.styles`, `paces` and `tags` (all `()` by default) name the controls an engine has. Libra fills them from its own model `config.json` (`engines.libra.read_options`), so the lists are never typed twice.

- **Style and pace.** `/api/speak` (and `/api/timings`) take optional `style` and `pace`. The router passes `style=`/`pace=` to `TTSEngine.synthesize` only for an engine that lists styles; every other adapter keeps its signature. A pace needs a style. An unknown name for an engine that has styles is a 400; for any other engine both are ignored.
- **Cache key.** `audio_cache.key_for(..., style="", pace="")` appends them only when a style is set, so every existing key is unchanged. They are normalised per engine first (`app._expressive`), so whispering on Kokoro is the same clip as plain on Kokoro.
- **Tags.** An engine with `tags` gets the text as written and performs them. For every other engine `app._spoken_cache_key` runs `engines.strip_tags`, which removes exactly the known set (`engines.known_tags()`, the union of all engines' tags) and leaves any other `<...>` alone. A piece that was only a tag is served as 50 ms of silence.
- **Page.** `/api/config` already carries `capabilities`, so the style dropdown, the pace chip and the tag palette show only when the selected voice's engine lists them. The choice is saved as `expressive_style` / `expressive_pace`. The Ctrl+Alt+S hotkey reader does not send them yet.
