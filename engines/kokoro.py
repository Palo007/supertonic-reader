# -*- coding: utf-8 -*-
"""Kokoro, the English narration engine. Roadmap item 9, third adapter.

82 million parameters, Apache-2.0 weights, and noticeably better English
prosody than a small Piper voice at a similar cost. Supertonic stays the
Slovak engine and the multilingual workhorse; Piper stays the instant one;
Kokoro takes long English narration, where prosody is the thing you actually
hear.

Measured here: 24000 Hz, RTF 0.37 on the CPU — about 2.7x faster than real
time, between Supertonic and Piper.

## Two things this adapter found out the hard way

**It cannot run on DirectML.** The first CPU-or-GPU attempt died inside
`ConvTranspose` with "The parameter is incorrect" — the same DirectML fault
Supertonic guards against, in a different operator. `kokoro-onnx` builds its
own session from whatever providers onnxruntime offers, and this machine
offers DirectML first, so the session has to be built here and handed in with
`Kokoro.from_session`. That is the whole reason the interface lets an adapter
own its provider choice.

**Its speed control has a hard ceiling.** `create(speed=...)` raises above
2.0 and below 0.5, so it can never simply be passed the caller's number.
Measured against the same sentence at 1.0:

    asked   0.50   0.75   1.50   2.00
    got     0.49   0.72   1.55   1.77

Good to about 1.5 and drifting after, so `model_speed_limit` is 1.5 and the
router's ffmpeg pass covers everything above — which also keeps this adapter
comfortably inside the range Kokoro will accept at all. The input is clamped
here as well, because a `ValueError` from inside a model is a 500 and a
clamp is not.

## Licences

The cleanest of the three. `weights` really is Apache-2.0, the runtime
wrapper is MIT, and there are no separate voice packs — every voice ships in
one `voices-v1.0.bin`, under the same terms. So unlike Piper's `lessac`,
these come out `redistributable()` True.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from .base import Capabilities, Licence, Licences, Synth, TTSEngine, Voice

MODEL_DIR = Path.home() / ".cache" / "supertonic3" / "kokoro"
MODEL_FILE = "kokoro-v1.0.onnx"
VOICES_FILE = "voices-v1.0.bin"

SAMPLE_RATE = 24000

#: Accurate to about here; see the measurements above.
MODEL_SPEED_LIMIT = 1.5
#: What `kokoro_onnx` itself will accept before raising.
HARD_SPEED_MIN, HARD_SPEED_MAX = 0.5, 2.0

#: Above this *model* speed the first phoneme's attack comes out swallowed.
#: Measured against the real model (20 ms onset RMS bins): 1.0x gives
#: `0.000 0.001 0.037 0.103`, 1.4x gives `0.000 0.005 0.006 0.002 0.007
#: 0.027 0.128` - the first ~100 ms is near-silent. The speed factor
#: divides every token's duration, the utterance's opening boundary token
#: included (upstream hexgrad/kokoro#344), so past this point the text is
#: handed over with a leading pause token that absorbs the compression
#: instead of the first phoneme.
ONSET_PROTECT_SPEED = 1.3
PAUSE_PREFIX = ", "

#: -- todo-11 branch-B pin (verdict SWAP, tests/fixtures/timing_decision.json)
#:
#: Native EN word times rest on three facts measured offline by todo-2
#: (`docs/evidence/task-2-rich-text-input-continuous-reader.json`): the
#: LOCAL standard export exposes a second output, `duration` (`pred_dur`,
#: `has_timings=True` on kokoro-onnx 0.6.1, espeak-only, no misaki in this
#: stack); `len(audio) / sum(pred_dur)` is EXACTLY 600.0 on 10/10 sentences
#: (5 EN + 5 SK, spread 0.0000 - a 25 ms duration grid at 24 kHz); and the
#: in-stack join port (`create_timed`: token_edges + timings in sliding.py)
#: yields monotonic per-phoneme spans ending at the clip end. No
#: onnx-community timestamped variant is on disk and none is needed or ever
#: fetched - the pin below names the standard file (hash+size from FILES,
#: cache path MODEL_DIR) plus the `duration` output requirement.
#:
#: The plan hypothesized MAGIC_DIVISOR=80. The export does NOT match it.
#: Every frames->samples conversion in this adapter MUST use 600; 80 must
#: never appear in a timing path (tests/test_kokoro_cache_key.py pins this).
NATIVE_DIVISOR = 600

#: Timestamped-variant names the spike looked for locally (never fetched).
#: Absence is FINE - the standard export carries the `duration` output, so
#: "timestamped absent at runtime" below means: model files absent OR the
#: loaded export reports no `duration` output OR `create_timed` raises. Any
#: of those degrades to the aligner fallback, which on the todo-3 NO-GO
#: (no aligner backend offline) is itself segment-only - recorded, with a
#: warning, playback continuing.
TIMESTAMPED_CANDIDATES = (
    "kokoro-v1.0-timestamped.onnx",
    "model_timestamped.onnx",
    "kokoro-82m-timestamped.onnx",
)

#: First characters that already imply a pause, so the onset protection
#: never adds a second one on top.
_ONSET_PUNCT = set(",.:!?;'\"“”‘’()[]—–-")

LICENCES = Licences(
    app=Licence("see LICENSE"),
    runtime=Licence("MIT", "https://github.com/thewh1teagle/kokoro-onnx",
                    "kokoro-onnx; onnxruntime underneath it is MIT"),
    weights=Licence("Apache-2.0", "https://huggingface.co/hexgrad/Kokoro-82M",
                    "Kokoro-82M"),
    voice=Licence("Apache-2.0", "https://huggingface.co/hexgrad/Kokoro-82M",
                  "no separate voice packs; all 54 ship in one file"),
)

#: Kokoro names a voice `<language><gender>_<name>`. The first letter is the
#: language and the second is the gender, so the whole voice list can be
#: described without a lookup table of 54 entries.
#:
#: The value is (this app's language code, the `lang` string kokoro-onnx
#: wants). They differ: the app speaks ISO codes and kokoro-onnx wants
#: espeak-ng's names, and Mandarin is "cmn" to espeak but "zh" here.
LANG_PREFIXES = {
    "a": ("en", "en-us"),      # American English
    "b": ("en", "en-gb"),      # British English
    "e": ("es", "es"),
    "f": ("fr", "fr-fr"),
    "h": ("hi", "hi"),
    "i": ("it", "it"),
    "j": ("ja", "ja"),
    "p": ("pt", "pt-br"),      # Brazilian Portuguese
    "z": ("zh", "cmn"),        # Mandarin; espeak-ng calls it cmn
}
GENDERS = {"f": "female", "m": "male"}

REGIONS = {"a": "American", "b": "British", "p": "Brazilian"}


class KokoroEngine(TTSEngine):
    """Kokoro-82M through kokoro-onnx, on the CPU."""

    id = "kokoro"
    label = "Kokoro 82M"
    # 1.2: native EN word timings (todo-11 branch B, SWAP). Same weights -
    # minor bump - but the clip a key names is unchanged while the timings
    # beside it are new, so pre-swap cache entries must miss from here on.
    # app.py:374-375 passes this into audio_cache.key_for automatically.
    version = "1.2"          # model file + onset-protection behaviour; cache key
    sample_rate = SAMPLE_RATE
    capabilities = Capabilities(
        speed_min=0.5, speed_max=3.0,
        model_speed_limit=MODEL_SPEED_LIMIT,
        steps=None, default_steps=None,      # no step count
        gpu=False,                           # DirectML crashes it; see above
        phonemes=False,                      # kokoro-onnx does not expose them
        validates_text=False,                # espeak-ng drops what it cannot say
        handles_speed=True,                  # accurate to model_speed_limit
        native_g2p=frozenset({"sk"}),        # phonemises through espeak-ng
    )

    def __init__(self, model_dir: Path | None = None):
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self._kokoro = None
        self.lock = threading.Lock()         # one session, so one lock
        self._load_lock = threading.Lock()
        self._voices: list[Voice] | None = None

    # -- files -------------------------------------------------------------

    @property
    def model_path(self) -> Path:
        return self.model_dir / MODEL_FILE

    @property
    def voices_path(self) -> Path:
        return self.model_dir / VOICES_FILE

    def is_ready(self) -> bool:
        """Both files present and not obviously truncated.

        The size floor catches a half-finished download that item 13's
        resume would otherwise have to notice later; the real model is 325 MB
        and the voice bank 28 MB.
        """
        try:
            return (self.model_path.stat().st_size > 100_000_000
                    and self.voices_path.stat().st_size > 1_000_000)
        except OSError:
            return False

    # -- discovery ---------------------------------------------------------

    def list_voices(self) -> list[Voice]:
        """The voices in the bank, or none if the model is not installed.

        `voices-v1.0.bin` is a numpy archive whose member names *are* the
        voice names, so this reads the zip directory and nothing else: 54
        names in 13 ms, with the 325 MB model left on disk. Going through
        `Kokoro.get_voices()` would have loaded it, and `/api/config` calls
        this on every page load.
        """
        if self._voices is None:
            self._voices = self._scan()
        return self._voices

    def rescan(self) -> list[Voice]:
        self._voices = None
        return self.list_voices()

    def _scan(self) -> list[Voice]:
        if not self.is_ready():
            return []
        try:
            with np.load(self.voices_path) as bank:
                names = sorted(bank.files)
        except Exception as exc:
            print(f"Kokoro voice list unavailable: {exc}", flush=True)
            return []

        out: list[Voice] = []
        for name in names:
            prefix = name[:1]
            lang, _espeak = LANG_PREFIXES.get(prefix, ("en", "en-us"))
            gender = GENDERS.get(name[1:2], "unknown")
            pretty = name.split("_", 1)[-1].replace("_", " ").title()
            region = REGIONS.get(prefix, "")
            out.append(Voice(
                id=name,
                label=f"{pretty} ({region + ' ' if region else ''}{lang}, {gender})",
                languages=(lang,),
                gender=gender,
                sample_rate=SAMPLE_RATE,
                licences=LICENCES,
                notes="Kokoro-82M",
            ))
        return out

    # -- session -----------------------------------------------------------

    def _load(self):
        """Build the CPU session once. Never DirectML — see the module note."""
        if self._kokoro is None:
            with self._load_lock:
                if self._kokoro is None:
                    import onnxruntime as ort
                    from kokoro_onnx import Kokoro

                    if not self.is_ready():
                        raise FileNotFoundError(
                            f"kokoro model not installed in {self.model_dir}")
                    t0 = time.time()
                    print("Loading kokoro-82M on CPUExecutionProvider ...", flush=True)
                    session = ort.InferenceSession(
                        str(self.model_path), ort.SessionOptions(),
                        providers=["CPUExecutionProvider"],
                    )
                    self._kokoro = Kokoro.from_session(session, str(self.voices_path))
                    print(f"Kokoro ready in {time.time() - t0:.1f}s", flush=True)
        return self._kokoro

    def is_loaded(self) -> bool:
        return self._kokoro is not None

    def load(self) -> None:
        if self.is_ready():
            self._load()

    def backend_name(self) -> str:
        return "CPU (Kokoro)"

    # -- the work ----------------------------------------------------------

    def _effective_text(self, text: str, speed: float) -> tuple[str, bool, float]:
        """Clamp speed and apply the onset-protection pause, in one place.

        `synthesize` and `word_timings` MUST agree on the exact bytes the
        model hears: the timings are spans inside this audio, so a guard the
        synth path adds but the timings path forgets would shift every word.
        Returns (effective text, prefix added, clamped model speed).
        """
        safe = min(max(speed, HARD_SPEED_MIN), HARD_SPEED_MAX)
        # `safe` is the model speed - the router has already clamped the
        # caller's number to MODEL_SPEED_LIMIT, so a 2.5x request is asked
        # for here as 1.5 and still gets the protection. Text that already
        # opens with punctuation would only gain a doubled pause, so it is
        # left alone.
        if safe > ONSET_PROTECT_SPEED and text and text[0] not in _ONSET_PUNCT:
            return PAUSE_PREFIX + text, True, safe
        return text, False, safe

    def native_pin(self) -> dict:
        """What branch-B native timings rest on: file, cache path, output."""
        sha, size = FILES[MODEL_FILE]
        return {
            "model_file": MODEL_FILE,
            "sha256": sha,
            "size": size,
            "cache_dir": str(self.model_dir),
            "needs_duration_output": True,   # `pred_dur`, has_timings
            "divisor": NATIVE_DIVISOR,        # measured 600, never 80
            "timestamped_variant_present": any(
                (self.model_dir / n).exists() for n in TIMESTAMPED_CANDIDATES),
        }

    def _espeak_lang(self, voice_id: str, lang: str) -> str:
        """What `kokoro-onnx` should be told the language is.

        The voice decides, not the caller. A Kokoro voice is trained on one
        language, so asking `bm_george` to read Slovak would not produce
        Slovak — it would produce an English speaker mangling it. The
        caller's `lang` only breaks a tie between two the voice could do,
        which today is never.
        """
        _app_lang, espeak = LANG_PREFIXES.get(voice_id[:1], ("en", "en-us"))
        return espeak

    def synthesize(self, text: str, voice: str, lang: str, *,
                   total_steps: int | None = None, speed: float = 1.0,
                   role: str = "job") -> Synth:
        """Speak the text on the CPU.

        `total_steps` and `role` are ignored: Kokoro has no step count, and
        one session means there is no lane to choose. The lock is still real,
        because that session is not safe for parallel calls.

        `speed` is clamped into the range `kokoro_onnx` will accept. The
        router has already held it at `model_speed_limit`, so the clamp only
        fires if something calls this adapter directly — and a clamp is a far
        better answer there than a `ValueError` surfacing as a 500.

        Above `ONSET_PROTECT_SPEED` the text goes in with a leading pause
        token. Kokoro's duration scaling divides every token's length by the
        speed, the utterance's opening boundary token included, and past
        ~1.3x that crushes the first phoneme's attack into near-silence -
        measured onset RMS (20 ms bins) at 1.4x: `0.000 0.005 0.006 0.002
        0.007 0.027 0.128`, against `0.000 0.001 0.037 0.103` at 1.0x. The
        pause absorbs the compression instead, and `trim_silence` in the
        router removes the added quiet on the preview paths. Mechanism per
        upstream hexgrad/kokoro#344.
        """
        kokoro = self._load()
        eff_text, _prefix_added, safe = self._effective_text(text, speed)

        with self.lock:
            t0 = time.time()
            audio, rate = kokoro.create(
                eff_text, voice=voice, speed=safe,
                lang=self._espeak_lang(voice, lang),
            )
            elapsed = time.time() - t0

        wav = np.asarray(audio, dtype="float32").squeeze()
        rate = int(rate or SAMPLE_RATE)
        return Synth(wav, len(wav) / rate if rate else 0.0, rate,
                     self.backend_name(), elapsed)

    def synthesize_timed(self, text: str, voice: str, lang: str, *,
                         total_steps: int | None = None, speed: float = 1.0,
                         role: str = "job"):
        """D10 Option C: ONE timed run yields the served clip AND the rows.

        Same effective text (`_effective_text`) and same clip build as
        `synthesize`, but via `create_timed`: the returned audio is the run
        the rows describe, so no second inference is ever needed for EN
        timings. Returns `(Synth, rows)`; rows may be [] (partition refused
        -> seg-only degrade, audio still served from this one run). Returns
        None when this path cannot run at all (non-EN, missing model files,
        export without `duration` output, `create_timed` failure) — the
        caller falls back to plain `synthesize()`, today's behavior.
        """
        espeak_lang = self._espeak_lang(voice, lang)
        if lang != "en" or not espeak_lang.startswith("en"):
            return None
        try:
            kokoro = self._load()
        except Exception:
            return None
        if not getattr(kokoro, "has_timings", False):
            return None
        eff_text, prefix_added, safe = self._effective_text(text, speed)
        try:
            with self.lock:
                t0 = time.time()
                audio, rate, spoken = kokoro.create_timed(
                    eff_text, voice, safe, espeak_lang)
                elapsed = time.time() - t0
        except Exception:
            return None
        wav = np.asarray(audio, dtype="float32").squeeze()
        rate = int(rate or SAMPLE_RATE)
        out = Synth(wav, len(wav) / rate if rate else 0.0, rate,
                    self.backend_name(), elapsed)
        rows, _source = self._rows_from_spoken(
            kokoro, eff_text, espeak_lang, spoken, text, prefix_added)
        return out, rows

    def _phoneme_word_groups(self, kokoro, eff_words: list[str],
                             espeak_lang: str,
                             n_ph_words: int) -> list[list[int]] | None:
        """Which text words espeak-ng fused into ONE phoneme word.

        espeak writes clitics as one group - "for the" comes back as a
        single space-free phoneme word - so counting spaces in the phoneme
        stream falls short of the word count. That used to drop the WHOLE
        sentence's timings (3 of 7 ordinary EN sentences in the repro: "for
        the", "of the"), which is what made the word highlight vanish.

        Where inside a fused group each word ends is NOT recoverable, and
        D3 forbids guessing it, so the fusion is located exactly instead:
        phonemize growing prefixes and watch for the append that adds no
        phoneme word. Those words then SHARE one measured span - honest,
        because the model really does say them as one run - and the page
        lights them together.

        Returns groups of text-word indices with len(groups) == n_ph_words,
        or None when the walk does not reconcile (caller degrades to
        seg-only exactly as before). Runs ONLY on a mismatch, and espeak is
        already in-process, so the cost is one cheap call per word.
        """
        groups: list[list[int]] = []
        prev = 0
        for i in range(1, len(eff_words) + 1):
            try:
                ph = " ".join(kokoro.tokenizer.phonemize(
                    " ".join(eff_words[:i]), espeak_lang).split())
            except Exception as exc:
                print(f"kokoro group walk abandoned (phonemize raised: "
                      f"{type(exc).__name__}: {exc})", flush=True)
                return None
            n = len(ph.split(" ")) if ph else 0
            if n == prev and groups:
                groups[-1].append(i - 1)      # fused onto the group before it
            elif n == prev + 1:
                groups.append([i - 1])        # its own phoneme word
            else:
                return None                   # a split or a jump: never guess
            prev = n
        return groups if len(groups) == n_ph_words else None

    def word_timings(self, text: str, voice: str, lang: str, *,
                     speed: float = 1.0) -> tuple[list[dict], str]:
        """EN word timings from the model's own durations (branch B, SWAP).

        Takes exactly one branch, no caller discretion. EN through an EN
        voice goes native: `create_timed` (the in-stack join_timestamps
        port - token_edges maps pred_dur frames onto samples on the
        measured 600 grid, timings pairs each phoneme with its span) is run
        on the SAME effective text `synthesize` hears, and the per-phoneme
        spans are partitioned across the text's words. Anything else -
        non-EN text (SK always), a non-EN voice, missing model files, an
        export with no `duration` output, a `create_timed` failure, or a
        word/phoneme alignment that does not add up EXACTLY - falls back:
        the aligner path is requested, which on the todo-3 NO-GO (no
        aligner backend offline) is itself segment-only, so ([], "seg-only")
        with a printed warning and playback continuing. EN math is NEVER
        forced onto SK; fallback rows are ABSENT, never mislabelled native.

        Returns (rows, source): rows are {"w", "start", "end"} in seconds
        from the clip start (kokoro-trimmed-audio basis, the same basis the
        served clip is cut from apart from the router's ~50 ms quiet margin
        - inside the +/-80 ms eval tolerance); source is "native" or
        "seg-only", printed per row by the caller, no silent substitution.
        Never raises.
        """
        espeak_lang = self._espeak_lang(voice, lang)
        if lang != "en" or not espeak_lang.startswith("en"):
            print(f"kokoro timings fallback (non-EN never native: lang={lang!r} "
                  f"voice={voice!r} espeak={espeak_lang!r} -> espeak/aligner; "
                  f"aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        try:
            kokoro = self._load()
        except Exception as exc:
            print(f"kokoro timings fallback (model absent at runtime: "
                  f"{type(exc).__name__}: {exc} -> aligner; aligner NO-GO "
                  f"so seg-only)", flush=True)
            return [], "seg-only"
        if not getattr(kokoro, "has_timings", False):
            print("kokoro timings fallback (loaded export has no `duration` "
                  "output -> aligner; aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        eff_text, prefix_added, safe = self._effective_text(text, speed)
        try:
            with self.lock:
                _audio, _rate, spoken = kokoro.create_timed(
                    eff_text, voice, safe, espeak_lang)
        except Exception as exc:
            print(f"kokoro timings fallback (create_timed failed: "
                  f"{type(exc).__name__}: {exc} -> aligner; aligner NO-GO "
                  f"so seg-only)", flush=True)
            return [], "seg-only"
        return self._rows_from_spoken(
            kokoro, eff_text, espeak_lang, spoken, text, prefix_added)

    def _rows_from_spoken(self, kokoro, eff_text: str, espeak_lang: str,
                          spoken, text: str,
                          prefix_added: bool) -> tuple[list[dict], str]:
        """Partition one timed run's phoneme spans across the text's words.

        Shared by `word_timings` (rows for audio it discards) and
        `synthesize_timed` (rows for audio it serves): the same effective
        text, the same guards, the same rows. Anything that does not add up
        EXACTLY falls back to ([], "seg-only") — never a guess.
        """
        if not spoken:
            print("kokoro timings fallback (create_timed yielded no spans "
                  "-> aligner; aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        # Partition check: `spoken` is one entry per known-phoneme char of
        # the joined phoneme stream (spaces included - both are in-vocab),
        # in order, batch joins concatenated, trim only shifting edges and
        # insert_pauses only shifting later spans. Recompute that stream and
        # demand an EXACT decomposition - a guess here would slide words.
        joined = " ".join(kokoro.tokenizer.phonemize(eff_text, espeak_lang).split())
        known_full = kokoro.tokenizer.known(joined)
        if len(spoken) != len(known_full):
            print(f"kokoro timings fallback (span/phoneme count mismatch: "
                  f"{len(spoken)} spans vs {len(known_full)} phonemes "
                  f"-> aligner; aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        eff_words = eff_text.split()
        ph_words = joined.split(" ")
        if len(eff_words) == len(ph_words):
            groups: list[list[int]] | None = [[i] for i in range(len(eff_words))]
        else:
            groups = self._phoneme_word_groups(
                kokoro, eff_words, espeak_lang, len(ph_words))
        if groups is None:
            print(f"kokoro timings fallback (word/phoneme-word mismatch "
                  f"unreconciled: {len(eff_words)} words vs {len(ph_words)} "
                  f"phoneme words -> aligner; aligner NO-GO so seg-only)",
                  flush=True)
            return [], "seg-only"
        chunks = [kokoro.tokenizer.known(p) for p in ph_words]
        if "".join(t.phoneme for t in spoken) != known_full:
            print("kokoro timings fallback (span phonemes != recomputed "
                  "stream -> aligner; aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        # One pass per PHONEME word, not per text word: a fused group hands
        # its single measured span to each of its members. `gids` stays
        # parallel to `rows` so the monotonicity check below can tell "two
        # words the model said as one run" from "the clock went backwards".
        rows: list[dict] = [{} for _ in eff_words]
        gids: list[int] = [0] * len(eff_words)
        pos = 0
        prev_end = 0.0
        for gi, chunk in enumerate(chunks):
            if not chunk:
                # Punctuation outside the vocab (a pause mark, not speech):
                # zero-width at the running position, monotonicity kept.
                start = end = prev_end
            else:
                first, last = spoken[pos], spoken[pos + len(chunk) - 1]
                start, end = float(first.start), float(last.end)
                prev_end = end
                pos += len(chunk)
            members = groups[gi]
            for wi in members:
                rows[wi] = {"w": eff_words[wi], "start": start, "end": end}
                if len(members) > 1:
                    # Additive key: the page lights a whole group at once.
                    # A reader that ignores it sees the same {w,start,end}
                    # rows it always did.
                    rows[wi]["g"] = gi
                gids[wi] = gi
            if gi + 1 < len(chunks):
                pos += 1  # the in-vocab space between phoneme words
        if pos != len(spoken):
            print("kokoro timings fallback (partition did not consume all "
                  "spans -> aligner; aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        # The leading-pause-comma guard: the prefix is silence the trim
        # already cut around, and "," is not a spoken word - drop its row and
        # keep the rest UNSHIFTED (times are already relative to the trimmed
        # audio the router serves, modulo its ~50 ms margin).
        if prefix_added:
            rows = rows[1:]
            gids = gids[1:]
        if [r["w"] for r in rows] != text.split():
            print("kokoro timings fallback (row/word identity drift "
                  "-> aligner; aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        starts = [r["start"] for r in rows]
        ends = [r["end"] for r in rows]
        overlap = False
        for a in range(len(rows) - 1):
            if gids[a] == gids[a + 1]:
                # Same fused group: the two rows MUST carry the identical
                # span. Equal is legal here and only here.
                if starts[a] != starts[a + 1] or ends[a] != ends[a + 1]:
                    overlap = True
            elif starts[a + 1] < ends[a] - 1e-9:
                overlap = True
        if any(s < 0 for s in starts) or any(e < s for s, e in zip(starts, ends)) \
                or overlap:
            print("kokoro timings fallback (non-monotonic spans "
                  "-> aligner; aligner NO-GO so seg-only)", flush=True)
            return [], "seg-only"
        return rows, "native"


# --------------------------------------------------------------------------
# item 13: what has to be downloaded, and how to know it arrived intact
# --------------------------------------------------------------------------

RELEASE = ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
           "model-files-v1.1")

#: sha256 and exact size of the two files this adapter loads. Pinning them
#: here is what makes `version` above meaningful: change either file and both
#: this block and `version` must change, because `version` is in the audio
#: cache key and old clips must not be served for new weights.
FILES = {
    MODEL_FILE: ("beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
                 325505369),
    VOICES_FILE: ("bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
                  28214398),
}


def assets(model_dir: Path | None = None):
    """The model and the voice bank, as `downloads.Asset` records."""
    from downloads import Asset

    d = Path(model_dir) if model_dir else MODEL_DIR
    return [
        Asset(name, f"{RELEASE}/{name}", d / name, sha, size, engine="kokoro",
              notes="Kokoro-82M, Apache-2.0")
        for name, (sha, size) in FILES.items()
    ]
