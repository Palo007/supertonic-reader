# -*- coding: utf-8 -*-
"""What every TTS engine in this app must be able to do.

Roadmap item 7. Read `docs/engine-interface.md` for why the boundary sits
where it does; this file is the contract itself.

The short version: an **adapter** owns one model family. It knows that
model's voices, its file layout, its tokeniser, its phonemiser, its step
count, its sample rate, and how to run one inference on whatever hardware it
has. Everything an adapter owns is genuinely not interchangeable between
models, which is exactly why it stays inside.

The **router** - `app.synthesize()` - owns everything that is the same
whatever engine answers: the disk cache, the speed clamp and the ffmpeg pass
above it, the preview/job lanes, and choosing an adapter from a voice name.

The line between them is drawn at "would Piper need this too?". Supertonic's
DirectML fallback would not, so it lives in the Supertonic adapter. The audio
cache would, so it lives in the router.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# licences - four separate things, recorded per voice from day one
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Licence:
    """One licence. `code` is an SPDX id where one exists, else free text."""

    code: str = "unknown"
    url: str = ""
    notes: str = ""


@dataclass(frozen=True)
class Licences:
    """The four licences a voice actually carries - CLAUDE.md rule 5.

    They really are four different things and they really do differ. Piper's
    adapter code is GPL, its runtime is MIT, its checkpoints and each voice
    pack are licensed one by one, and some voice packs are not redistributable
    at all. Recording only "the engine's licence" loses the one that matters.

    `app` is this repository's own licence and is the same everywhere, but it
    is kept in the record so a voice card can show all four without the UI
    having to know where the fourth comes from.
    """

    app: Licence = field(default_factory=lambda: Licence("see LICENSE"))
    runtime: Licence = field(default_factory=Licence)
    weights: Licence = field(default_factory=Licence)
    voice: Licence = field(default_factory=Licence)

    #: Codes that do not, on their own, say a thing may be handed on.
    #: "custom" is here because it means "read the linked terms" - Piper's
    #: en_US-lessac voice is Blizzard 2013, which has real conditions. Calling
    #: that redistributable because it is not literally "unknown" would be the
    #: exact mistake this record exists to prevent.
    NOT_CLEARLY_FREE = ("unknown", "custom", "")

    def redistributable(self) -> bool:
        """False unless all four parts name a licence that clearly allows it.

        The safe answer for item 12: a voice this returns False for may be
        used locally, but must not be offered for download or bundled without
        somebody reading the terms first.
        """
        return all(part.code not in Licences.NOT_CLEARLY_FREE
                   for part in (self.app, self.runtime, self.weights, self.voice))


def stricter(x: Licence, y: Licence) -> Licence:
    """The safer of two licences for the same part, for a mixed voice.

    A mix carries whatever its two parents carry, so it can never be freer
    than the less free of them. Three cases, and the last one is the point:

    - identical: nothing to decide;
    - one is `unknown` or `custom`: that one wins, so `redistributable()`
      stays False exactly as it would for that parent alone;
    - two *different* clearly-free licences: the answer is `custom`, because
      a work under both sets of terms needs somebody to read both. Calling it
      by one parent's name would be a claim nobody checked.
    """
    if x == y:
        return x
    if x.code in Licences.NOT_CLEARLY_FREE:
        return x
    if y.code in Licences.NOT_CLEARLY_FREE:
        return y
    return Licence("custom", x.url or y.url,
                   f"combines {x.code} and {y.code}; read both")


def stricter_licences(x: Licences, y: Licences) -> Licences:
    """`stricter()` applied to all four parts."""
    return Licences(
        app=stricter(x.app, y.app),
        runtime=stricter(x.runtime, y.runtime),
        weights=stricter(x.weights, y.weights),
        voice=stricter(x.voice, y.voice),
    )


# --------------------------------------------------------------------------
# mixed voices - a name that is also a recipe
# --------------------------------------------------------------------------

#: `F1+M2@40` - voice A, voice B, and how much of B, as a whole percent.
#:
#: A Supertonic voice is two small vectors, so averaging two of them makes a
#: third voice for the cost of one array add. The interesting decision is not
#: the maths but the NAME: everything downstream of the router - the settings
#: file, the per-language `voices` map, the audio cache key, `jobs.py`, the
#: hotkey lane and the Qt window - only ever passes a voice *string*. Make the
#: recipe the string and none of them need to learn a thing.
#:
#: It also decides what deleting a mix means. The saved list only gives a mix
#: a card and a friendly label; the name alone still resolves. So removing one
#: cannot strand a setting that names it - the same stance `packs.remove()`
#: takes when it leaves `clipboard.json` alone.
#:
#: An optional pitch tail shifts the mix by whole or half semitones: `~-3`
#: is three lower, `~+2.5` two and a half higher, up to `PITCH_MAX` either
#: way (`F1+M2@40~-3`). It is part of the name for the same reason the weight
#: is: the cache key, the settings and every lane then tell a shifted mix
#: from a plain one without learning anything. Pitch is not a blend:
#: averaging or extrapolating Supertonic style vectors was measured to move
#: pitch by noise only (M2 92 Hz, every blend 88-96 Hz), so the router shifts
#: the finished clip with ffmpeg (`app._pitch_shift`).
MIX_RE = re.compile(
    r"^([A-Za-z0-9_.\-]+)\+([A-Za-z0-9_.\-]+)@(\d{1,3})(?:~([+-])(\d{1,2}(?:\.5)?))?$")

#: `M2~-3` - ONE voice, pitch-shifted, no blend. Without it a pitch-only voice
#: needed a dummy second parent at 0 %, and `M2+F1@0~-3` / `M2+M5@0~-3` were
#: the same sound under two names, two labels and two cache entries.
SOLO_RE = re.compile(r"^([A-Za-z0-9_.\-]+)~([+-])(\d{1,2}(?:\.5)?)$")

#: Past six semitones either way the voice turns to a slur or a cartoon.
PITCH_MAX = 6.0


def pitch_words(pitch: float) -> str:
    """`-3` -> `", 3 st lower"`, `2.5` -> `", 2.5 st higher"`, `0` -> `""`."""
    if not pitch:
        return ""
    return f", {abs(pitch):g} st {'higher' if pitch > 0 else 'lower'}"


def pitch_tail(pitch: float) -> str:
    """`-3.0` -> `"~-3"`, `2.5` -> `"~+2.5"`, `0` -> `""`: one spelling each."""
    if not pitch:
        return ""
    return f"~{'+' if pitch > 0 else '-'}{abs(pitch):g}"


@dataclass(frozen=True)
class Mix:
    """Two voice ids of one engine, the weight between them, and a pitch.

    `b == ""` is a solo recipe (`M2~-3`): voice A alone, shifted. It always
    has a pitch, because a solo with none would just be voice A.
    """

    a: str
    b: str
    pct: int                  # 0-100, how much of B is in the result
    label: str = ""           # the user's own name for it; display only
    pitch: float = 0.0        # semitones, -PITCH_MAX (lower) to +PITCH_MAX

    @property
    def id(self) -> str:
        """The voice id, which is also the whole recipe."""
        return f"{self.blend_id}{pitch_tail(self.pitch)}"

    @property
    def blend_id(self) -> str:
        """The recipe without its pitch: what the style vectors depend on."""
        return self.a if not self.b else f"{self.a}+{self.b}@{self.pct}"

    @property
    def alpha(self) -> float:
        return self.pct / 100.0


def parse_mix(voice_id: str) -> Mix | None:
    """`"F1+M2@40"` -> `Mix("F1", "M2", 40)`, else None.

    Three refusals, and each one closes a real hole:

    - **a percent outside 0-100** is not a blend of anything;
    - **a voice mixed with itself** is just that voice under a second name,
      which would give the audio cache two keys for one clip;
    - **a nested mix** (`A+B@50+C@50`) cannot happen, because neither part may
      contain `+` or `@`. One hop deep by construction - the rule a history
      replay pointer follows for the same reason.

    A pitch tail past `PITCH_MAX`, or off the half-step grid, is refused too,
    and so is any second spelling of an amount (`~-0`, `~+03`, `~-3.0`): each
    would be an existing voice under a second name, the same cache hole as a
    self-mix. A solo recipe (`M2~-3`) follows the same pitch rules.
    """
    raw = (voice_id or "").strip()
    solo = SOLO_RE.match(raw)
    if solo:
        pitch = _parse_pitch(solo.group(2), solo.group(3))
        return None if pitch is None else Mix(solo.group(1), "", 0, pitch=pitch)
    m = MIX_RE.match(raw)
    if not m:
        return None
    a, b, pct = m.group(1), m.group(2), int(m.group(3))
    if pct > 100 or a == b:
        return None
    pitch = 0.0
    if m.group(4) is not None:
        pitch = _parse_pitch(m.group(4), m.group(5))
        if pitch is None:
            return None
    return Mix(a, b, pct, pitch=pitch)


def _parse_pitch(sign: str, amount: str) -> float | None:
    """A tail's semitones, or None when out of range or not its one spelling."""
    pitch = float(amount) * (1 if sign == "+" else -1)
    if not 0 < abs(pitch) <= PITCH_MAX:
        return None
    if f"{sign}{amount}" != pitch_tail(pitch)[1:]:
        return None
    return pitch


# --------------------------------------------------------------------------
# voices
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Voice:
    """One selectable voice, always named within its engine.

    `languages` sits on the voice and not on the engine on purpose. A Piper
    voice speaks exactly one language - `sk_SK-lili-medium` is Slovak and
    nothing else - while one Supertonic voice speaks all 31. An engine-level
    language list cannot say both, so the voice owns it and the engine's list
    is the union of its voices'.

    `sample_rate` of 0 means "whatever the engine says". Only set it when a
    single engine ships voices at different rates, which Piper does.
    """

    id: str
    label: str = ""
    languages: tuple[str, ...] = ()
    gender: str = "unknown"          # male | female | neutral | unknown
    sample_rate: int = 0             # 0 = inherit engine.sample_rate
    licences: Licences = field(default_factory=Licences)
    sample_url: str = ""             # a pre-rendered clip, for item 12
    notes: str = ""

    #: Set only on a blended voice, and then it is the recipe this voice was
    #: built from. The page reads it to draw the mix chip and offer Delete;
    #: nothing in the synthesis path needs it, because the id says the same
    #: thing and the id is what travels.
    mix_of: Mix | None = None

    def speaks(self, lang: str) -> bool:
        return not self.languages or lang in self.languages


# --------------------------------------------------------------------------
# capabilities - what the router is allowed to ask of this engine
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Capabilities:
    """What an engine can do, so callers never have to name the engine.

    `model_speed_limit` is the one number the router really needs: above it
    the model starts dropping words, so the router asks the model for
    `min(speed, model_speed_limit)` and makes up the rest with ffmpeg. An
    engine with no such weakness sets it to its own `speed_max`.

    `steps` is None for an engine with no step count at all, which is most of
    them - Piper and Kokoro have none. The UI hides the slider in that case
    rather than sending a number nobody reads.
    """

    speed_min: float = 0.5
    speed_max: float = 3.0
    model_speed_limit: float = 3.0

    #: Fraction of the model's own speed held back as headroom (0.0 = none).
    #:
    #: The model's duration estimator under-predicts short sentences, so at
    #: speed the last word is dropped. The router asks the model for
    #: `model_speed / (1 + h)` so the word fits, and hands the complement to
    #: ffmpeg - the delivered speed is unchanged. An engine whose estimator
    #: keeps up leaves this at 0.0.
    model_speed_headroom: float = 0.0
    steps: tuple[int, int] | None = None
    default_steps: int | None = None
    gpu: bool = False                # can use a GPU at all
    phonemes: bool = False           # can show phonemes (item 8, Dictionary tab)
    validates_text: bool = False     # has its own unsupported-character check

    #: Whether two of this engine's voices can be averaged into a third.
    #:
    #: The question is what a voice *is*. Supertonic's is two small vectors,
    #: so a blend is one array add. Kokoro's is one vector in a `.npz` bank,
    #: so it could join with a blend function of its own. Piper's is a whole
    #: ONNX model - two voices are two models and there is nothing to average,
    #: so its cards say "cannot be mixed" rather than offering a control that
    #: would have to fail.
    #:
    #: An engine that turns this on must also override `blend_style()`, or
    #: whatever its own synthesis path reads a voice's style from.
    can_mix: bool = False

    #: Whether this engine's own speed control is accurate enough to trust.
    #: False means "do not ask me to change speed at all" - the router calls
    #: the engine at 1.0 and does the whole job with ffmpeg instead.
    #:
    #: Piper is why this exists. Its `length_scale` is sub-linear: measured on
    #: one Slovak sentence, asking for 1.5x gave 1.32x, 2.0x gave 1.54x and
    #: 3.0x gave 1.80x. A speed slider that silently means something else is
    #: worse than one extra ffmpeg pass, and Piper runs at RTF 0.05 so the
    #: pass costs nothing.
    handles_speed: bool = True

    #: Languages this engine already spells out correctly by itself, so the
    #: router must not "fix" the letters on the way in.
    #:
    #: Slovak is why this exists. It softens `t d n l` before `i í e é`, with
    #: loan-word exceptions, and Supertonic does not do it - so `slovak.py`
    #: rewrites `tim` as `ťim` before Supertonic ever sees the text. Piper and
    #: Kokoro phonemise through espeak-ng, which knows the rule already, and
    #: applying it a second time would be wrong. They therefore declare `sk`.
    #:
    #: A new engine lists every language whose spelling rules it handles on its
    #: own. Codes it does not list get the router's fixups. Add a code here the
    #: day a fixup for that language appears.
    native_g2p: frozenset[str] = frozenset()

    #: Languages this engine will accept as raw IPA instead of as letters, so
    #: the router can name the sounds it wants rather than hoping a spelling
    #: produces them.
    #:
    #: Slovak before `e` is why this exists. `danej` needs a hard `n` and
    #: Slovak has no letter for one, so no respelling can reach it - but a
    #: phoneme can. Piper takes `[[ ... ]]` blocks in its text and its Slovak
    #: voice knows both `n` and `ɲ`, so the word is simply spelled out.
    #:
    #: Always a subset of `native_g2p`: an engine that does not phonemise the
    #: language itself has no phonemes to be given. An engine that cannot take
    #: them leaves this empty and keeps getting letters.
    accepts_ipa: frozenset[str] = frozenset()

    #: Expressive controls, for an engine that has them (Libra). Empty means
    #: "none", and the page then hides the style dropdown, the pace chip and
    #: the tag palette rather than offering controls nothing reads.
    #:
    #: `styles` are names the engine accepts as `style=`; `paces` the words it
    #: accepts as `pace=` (only applied together with a style); `tags` the
    #: inline sound tags exactly as written in the text, angle brackets
    #: included (`<laugh>`). The adapter reads all three from its own model
    #: config, so the list is never typed in twice. An engine with `tags`
    #: performs them where they stand; for every other engine the router
    #: strips them, so no engine ever reads "<laugh>" aloud.
    styles: tuple[str, ...] = ()
    paces: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


# --------------------------------------------------------------------------
# one finished piece of audio
# --------------------------------------------------------------------------

@dataclass
class Synth:
    """What `TTSEngine.synthesize` hands back.

    `sample_rate` travels with the audio rather than being read from a global.
    That global is exactly what breaks the moment a 22050 Hz Piper voice and a
    44100 Hz Supertonic voice are both in the app.
    """

    wav: np.ndarray
    duration: float
    sample_rate: int
    backend: str            # "GPU (DirectML)", "CPU", ... - shown in X-Backend
    #: seconds the model itself took. It starts once the engine holds whatever
    #: lock it needs, so waiting for a busy GPU is not counted as synthesis -
    #: which is what X-Synth-Seconds has always meant.
    elapsed: float = 0.0
    #: per-piece measured seconds (todo-9 Supertonic path). Filled by the
    #: ROUTER post-`trim_silence`, never by the adapter: the adapter never
    #: sees trimmed audio, so measuring there would be pre-trim and violate
    #: D5 measured-only (Cycle-4 placement fix). Per-call per-piece array,
    #: NOT per-segment (Cycle-4 cardinality fix) — `len(samples)/sample_rate`
    #: post-trim, pre-gap, never model-internal duration sums. The served
    #: segment anchor is measured separately as `len(trimmed)/rate`;
    #: these serve only as proportional weights (Cycle-5 attribution fix).
    #: None on every other engine (untouched) and whenever the router did
    #: not measure (e.g. cache hits, non-Supertonic voices).
    chunk_seconds: tuple[float, ...] | None = None
    #: per-piece boundary map into the joined clip (todo-9, Cycle-6 fix,
    #: Cycle-7 name+type pin). Flattened (start, end) sample pairs per
    #: spoken piece — piece i spans `joined[start:end]`, the library's
    #: inter-piece silence excluded — SAMPLE space, not seconds, so the
    #: router can slice pieces for post-trim measurement (boundaries are
    #: lost at supertonic.py join time; the unjoined-pieces alternative
    #: was removed). None on every other engine.
    piece_samples: tuple[int, ...] | None = None


# --------------------------------------------------------------------------
# the interface
# --------------------------------------------------------------------------

class TTSEngine(ABC):
    """One model family, behind one door.

    An adapter may be constructed cheaply and must not load a model until
    `load()` or the first `synthesize()`. The app builds every registered
    adapter at import time to list voices, and loading three models to draw a
    dropdown would be absurd.
    """

    #: stable, lowercase, and the prefix in a qualified voice name
    id: str = ""
    #: for humans
    label: str = ""
    #: model version. It goes into the audio cache key, so it MUST change
    #: whenever the weights change - see item 13's version pinning.
    version: str = "0"
    #: the rate this engine's audio comes back at, unless a Voice overrides it
    sample_rate: int = 0
    capabilities: Capabilities = Capabilities()

    # -- discovery ---------------------------------------------------------

    @abstractmethod
    def list_voices(self) -> list[Voice]:
        """Every voice that is installed and usable right now.

        Must not load the model and must not hit the network. An engine whose
        files are missing returns an empty list, not an exception - item 13's
        download manager is what turns that into a prompt.
        """

    def languages(self) -> set[str]:
        """The union of what this engine's voices can speak."""
        out: set[str] = set()
        for v in self.list_voices():
            out.update(v.languages)
        return out

    def voice(self, voice_id: str) -> Voice | None:
        for v in self.list_voices():
            if v.id == voice_id:
                return v
        return self.mix_voice(parse_mix(voice_id))

    # -- mixed voices ------------------------------------------------------
    #
    # Two halves that are deliberately not the same thing:
    #
    #   `voice()` above resolves ANY well-formed mix name whose two parents
    #   are installed, saved or not. That is what makes a mix name safe to
    #   store anywhere, and what makes deleting one harmless.
    #
    #   `saved_mixes` is only the list that gets a card and a label. The app
    #   owns the file and hands it down with `set_mixes()`; an adapter never
    #   opens it, so `engines/` keeps doing no I/O of its own.

    #: Filled by `set_mixes()`. A tuple, so the default is shared safely and
    #: an engine that is never given any still answers.
    saved_mixes: tuple[Mix, ...] = ()

    def set_mixes(self, rows) -> None:
        """Replace this engine's saved mixes.

        Every engine keeps its solo recipes (`af_heart~-3`): a pitch shift is
        an ffmpeg pass on the finished clip, so it needs nothing from the
        model. Blends are kept only when `can_mix`.
        """
        self.saved_mixes = tuple(
            m for m in rows
            if isinstance(m, Mix) and (not m.b or self.capabilities.can_mix))

    def mix_voice(self, mix: Mix | None) -> Voice | None:
        """The synthetic `Voice` for one recipe, or None if it cannot exist.

        None for three reasons, all of them "this is not a voice right now":
        the name was not a recipe, it is a blend and the engine cannot mix, or
        a parent is not installed. The last one is why a mix built on a
        removed pack behaves like any other voice from that pack instead of
        like a typo. A solo recipe (`af_heart~-3`) works on every engine: the
        router shifts the finished clip and the model only ever sees voice A.
        """
        if mix is None or (mix.b and not self.capabilities.can_mix):
            return None
        base = {v.id: v for v in self.list_voices()}
        shift = pitch_words(mix.pitch)
        if not mix.b:
            # A solo recipe is voice A, shifted: its gender, languages and
            # licences are A's own - nothing was blended.
            a = base.get(mix.a)
            if a is None:
                return None
            return Voice(
                id=mix.id,
                label=mix.label or f"{a.label or a.id}{shift}",
                languages=a.languages, gender=a.gender,
                sample_rate=a.sample_rate, licences=a.licences,
                notes=f"{mix.a}{shift}", mix_of=mix,
            )
        a, b = base.get(mix.a), base.get(mix.b)
        if a is None or b is None:
            return None
        langs = tuple(code for code in a.languages if code in b.languages)
        # 0 % and 100 % are one parent's voice, so they keep its gender.
        gender = (a.gender if mix.pct == 0 or a.gender == b.gender
                  else b.gender if mix.pct == 100 else "mixed")
        return Voice(
            id=mix.id,
            label=mix.label or f"{a.label or a.id} + {b.label or b.id} ({mix.pct}%{shift})",
            languages=langs,
            # Not "male" or "female": the blend is neither, and saying one of
            # them would be the card's most misleading possible word.
            gender=gender,
            sample_rate=a.sample_rate if a.sample_rate == b.sample_rate else 0,
            licences=stricter_licences(a.licences, b.licences),
            notes=f"{100 - mix.pct}% {mix.a}, {mix.pct}% {mix.b}{shift}",
            mix_of=mix,
        )

    def voices_with_mixes(self) -> list[Voice]:
        """Every voice a chooser should offer: the real ones, then the mixes.

        Separate from `list_voices()` on purpose. `is_ready()` asks that one
        whether this engine has any files at all, and a saved recipe must
        never make an engine with no model look ready.

        Mixes come last so `_any_voice_for()`'s stand-in still reaches for a
        plain voice first - a stand-in is a fallback, not a taste.
        """
        rows = list(self.list_voices())
        for mix in self.saved_mixes:
            built = self.mix_voice(mix)
            if built is not None:
                rows.append(built)
        return rows

    # -- readiness ---------------------------------------------------------

    def is_ready(self) -> bool:
        """True when the files are on disk. Item 13 asks this before offering
        a download, and item 12 greys out a voice that answers False."""
        return bool(self.list_voices())

    def load(self) -> None:
        """Warm the model up. Optional: the first `synthesize` must work
        without it. `app.warm_cpu_engine` is the existing caller."""

    def is_loaded(self) -> bool:
        """True once a model is actually in memory, not merely installed.

        `is_ready()` answers "are the files here"; this answers "would the next
        call be instant". `/api/config` shows it, and item 12's voice browser
        needs the same distinction to say "installed" versus "warm".
        """
        return False

    def backend_name(self) -> str:
        """Which hardware the next call would most likely use."""
        return "CPU"

    # -- the work ----------------------------------------------------------

    @abstractmethod
    def synthesize(self, text: str, voice: str, lang: str, *,
                   total_steps: int | None = None, speed: float = 1.0,
                   role: str = "job") -> Synth:
        """Speak `text` once and return the audio.

        An engine whose `capabilities.styles` is non-empty also accepts
        `style=` and `pace=` keywords (None = neutral). The router passes
        them only to such an engine, so every other adapter keeps this
        signature unchanged.

        The adapter is handed a speed the model can actually do - the router
        has already clamped it to `capabilities.model_speed_limit` and will
        apply anything beyond that with ffmpeg afterwards.

        `total_steps` is None for an engine whose `capabilities.steps` is
        None, and such an engine must ignore it rather than fail.

        `role` is advisory scheduling: "preview" wants latency and will accept
        slower hardware, "job" will wait for the best, "job-cpu" must never
        touch the GPU. An engine with one lane ignores it. Whatever locking
        that scheduling needs belongs in here, because it is a fact about this
        engine's sessions and not about the app.

        Caching is NOT done here. The router caches, so an adapter that cached
        too would double-store and would hide the version in its own key.
        """

    def validate_text(self, text: str) -> tuple[bool, list[str]]:
        """Which characters this engine cannot say. Default: it says all.

        Supertonic raises on an unknown character, which is why `clean_text`
        exists at all. Engines that phonemise through espeak-ng simply drop
        what they do not know, so they answer True and the pipeline is a
        no-op for them.
        """
        return True, []

    def phonemise(self, text: str, lang: str) -> str | None:
        """The phonemes this engine would speak, or None if it cannot say.

        This is what unblocks the Dictionary tab's phoneme view in item 8.
        Only an engine whose `capabilities.phonemes` is True returns a string.
        """
        return None
