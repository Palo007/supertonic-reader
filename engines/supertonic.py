# -*- coding: utf-8 -*-
"""Supertonic-3, behind the engine interface. Roadmap item 7, first adapter.

Everything here was in `app.py` and does the same thing it did there. What
moved is the whole DirectML story: two sessions, a lock each, a failure
counter, and the rule that a preview never queues behind a job. None of that
is a fact about text-to-speech - it is a fact about one fragile ONNX provider,
so it belongs to the engine that suffers from it and not to the app.

What did NOT move: the audio cache, the ffmpeg speed-up above the model's
limit, and the preview-quiet timer. Those are the same for every engine, so
they stayed in the router, `app.synthesize()`.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time

import numpy as np

from .base import (Capabilities, Licence, Licences, Synth, TTSEngine, Voice,
                   parse_mix)

# Roles, repeated rather than imported from app.py so the adapter does not
# depend on the app it plugs into. app.py asserts these agree.
PREVIEW = "preview"
JOB = "job"
JOB_CPU = "job-cpu"

SAMPLE_RATE = 44100
GPU_FAILURE_LIMIT = 3       # after this many trips, stop trying the GPU
#: The spare CPU copy costs ~400 MB of RAM (measured 2026-09-25, see
#: docs/rewrite-feasibility.html) and reloads in ~1.4s. Free it after this
#: long unused, but only while the GPU is the main lane.
CPU_IDLE_RELEASE_S = 600
CPU_IDLE_CHECK_S = 60
MODEL_SPEED_LIMIT = 1.5     # above this the model starts dropping the last words

#: The vector estimator cross-attends over the text's unicode ids under a
#: fixed 1000-wide constant inside the ONNX graph. Exceed it and ONNX dies:
#: "Attempting to broadcast an axis by a dimension other than 1. 1000 by
#: <ids>". Measured on this exact model (supertonic-3 1.3.1): a 1206-character
#: run-on became 1216 ids, a 1499-character one became 1509 - and each killed
#: a long job at one part, after everything before it had already spoken.
MODEL_TEXT_IDS_LIMIT = 1000
SAFE_TEXT_IDS = 900         # split until the measured ids fit under this

VOICE_IDS = ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5")

#: The 31 languages this model speaks. `app.LANGUAGES` holds the same codes
#: plus their display names and the two app-level pseudo-codes "auto" and
#: "na", which are resolved before any engine is called.
LANGS = (
    "sk", "cs", "en", "de", "pl", "hu", "uk", "ru", "ar", "bg", "da", "el",
    "es", "et", "fi", "fr", "hi", "hr", "id", "it", "ja", "ko", "lt", "lv",
    "nl", "pt", "ro", "sl", "sv", "tr", "vi",
)

# Not verified against upstream yet - "unknown" is the honest answer and it is
# what `Licences.redistributable()` reads, so item 12 cannot offer a download
# of something nobody checked. Fill these in when item 13 pins the version.
LICENCES = Licences(
    app=Licence("see LICENSE"),
    runtime=Licence("MIT", "https://github.com/microsoft/onnxruntime", "onnxruntime"),
    weights=Licence("unknown", "https://github.com/supertone-inc/supertonic",
                    "verify before item 12 offers this for download"),
    voice=Licence("unknown", "https://github.com/supertone-inc/supertonic",
                  "ships with the weights; no separate voice pack"),
)


def pick_providers() -> list[str]:
    """Use the AMD GPU through DirectML when it is there, else plain CPU."""
    import onnxruntime as ort

    if os.environ.get("SUPERTONIC_CPU") == "1":
        return ["CPUExecutionProvider"]
    if "DmlExecutionProvider" in ort.get_available_providers():
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


PROVIDERS = pick_providers()

# Must be set before the model is loaded. loader.py copies the name at import
# time, so patch both modules here as well as in `Session.__init__`.
import supertonic.config as _cfg        # noqa: E402
import supertonic.loader as _loader     # noqa: E402

_cfg.DEFAULT_ONNX_PROVIDERS = PROVIDERS
_loader.DEFAULT_ONNX_PROVIDERS = PROVIDERS

from supertonic import TTS     # noqa: E402  - after the providers are set
from supertonic.utils import chunk_text  # noqa: E402


@contextlib.contextmanager
def _dml_session_options(providers: list[str]):
    """Turn off the ONNX memory-pattern optimiser while loading on DirectML.

    Memory patterns assume fixed tensor shapes. Speech length changes with
    every sentence, and on DirectML that mismatch shows up as a random
    "the parameter is incorrect" crash inside attention. Upstream sets
    sequential execution but not this flag, so we add it here.
    """
    import onnxruntime as ort

    if "DmlExecutionProvider" not in providers:
        yield
        return

    original = ort.SessionOptions

    def patched():
        opts = original()
        opts.enable_mem_pattern = False
        return opts

    ort.SessionOptions = patched
    try:
        yield
    finally:
        ort.SessionOptions = original


def _is_window_overflow(exc: BaseException) -> bool:
    """The ONNX broadcast error of a tensor outgrowing the attention window.

    Deterministic: the same text dies the same way on any provider, so it is
    an input problem, not a GPU failure to route around.
    """
    message = str(exc)
    return "vector_estimator" in message and "Attempting to broadcast" in message


def _cut_runon(text: str, max_chars: int) -> list[str]:
    """Cut a stretch with no sentence boundary into pieces of at most
    `max_chars` characters, at word boundaries. A single token longer than
    the cap is hard-cut: a piece must have a length at all.
    """
    pieces: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > max_chars:        # one absurd token, e.g. a URL
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def blend(a, b, alpha: float):
    """Average two `Style` objects: `(1-alpha)*a + alpha*b`.

    A Supertonic voice is two numpy arrays - `ttl` is the voice and `dp` its
    rhythm - so a blend really is a straight-line average of both. The same
    two lines run in the Android app's Rust
    (`DevGitPit/supertonic-android`, `rust/src/helper.rs`), which is where
    this was measured to sound like a voice rather than like mush.

    Built as `type(a)(...)` rather than by importing `Style`: the adapter
    already avoids naming upstream internals, and it lets a test hand in two
    stand-ins without the real package loaded.
    """
    if a.ttl.shape != b.ttl.shape or a.dp.shape != b.dp.shape:
        raise ValueError("voice style dimensions differ; these cannot be mixed")
    return type(a)(a.ttl * (1.0 - alpha) + b.ttl * alpha,
                   a.dp * (1.0 - alpha) + b.dp * alpha)


class Session:
    """One loaded model plus its voice styles.

    Was `app.Engine`. Styles belong to the session that made them, so each
    backend keeps its own.
    """

    def __init__(self, providers: list[str]):
        self.providers = providers
        # The ONNX session is not safe for parallel calls, so each session
        # guards its own. One lock per session — not one global — is what lets
        # a preview run on the CPU while a job holds the GPU, and it makes
        # "wrong lock for this session" impossible to write.
        self.lock = threading.Lock()
        self.name = "GPU (DirectML)" if providers[0] == "DmlExecutionProvider" else "CPU"
        t0 = time.time()
        print(f"Loading supertonic-3 on {providers[0]} ...", flush=True)
        _cfg.DEFAULT_ONNX_PROVIDERS = providers
        _loader.DEFAULT_ONNX_PROVIDERS = providers
        with _dml_session_options(providers):
            self.tts = TTS(auto_download=True)
        self.styles: dict[str, object] = {}
        print(f"Model ready in {time.time() - t0:.1f}s ({self.name})", flush=True)

    def style(self, voice: str):
        """The style vectors for a voice name, built once and kept.

        A mixed name (`F1+M2@40`) is blended here rather than anywhere else,
        because this is the one place that already owns a loaded model and a
        style cache. The blend is two array adds, and the result is cached
        under the mixed name like any other voice - so a mix costs one add on
        its first sentence and nothing after that.

        A pitch tail (`F1+M2@40~-3`, `M2~-3`) does not touch the vectors - the
        router shifts the finished clip - so every pitch of one blend shares
        the blend's entry, and a solo recipe is its voice's own entry.
        """
        if voice not in self.styles:
            mix = parse_mix(voice)
            if mix is None:
                self.styles[voice] = self.tts.get_voice_style(voice_name=voice)
            elif mix.blend_id != voice:
                self.styles[voice] = self.style(mix.blend_id)
            else:
                self.styles[voice] = blend(self.style(mix.a), self.style(mix.b),
                                           mix.alpha)
        return self.styles[voice]


class SupertonicEngine(TTSEngine):
    """Supertonic-3 on ONNX Runtime, with a CPU session behind the GPU one."""

    id = "supertonic"
    label = "Supertonic 3"
    version = "3"
    sample_rate = SAMPLE_RATE
    capabilities = Capabilities(
        speed_min=0.7, speed_max=3.0,
        model_speed_limit=MODEL_SPEED_LIMIT,
        # h = 0.25: the only tested ask (1.2) keeping the tail whole on all
        # 10 voices - measured, docs/evidence/fix-supertonic-trailing-cutoff-20260908/task-1-headroom-choice.md
        model_speed_headroom=0.25,
        steps=(1, 16), default_steps=8,
        gpu=True, phonemes=False, validates_text=True,
        native_g2p=frozenset(),              # letters only; needs slovak.py
        # A voice here is two vectors, so two of them average into a third.
        # `Session.style()` does it; `blend()` above is the whole of it.
        can_mix=True,
    )

    def __init__(self, providers: list[str] | None = None):
        self.providers = providers or PROVIDERS
        self._gpu: Session | None = None        # the preferred backend
        self._cpu: Session | None = None        # stand-in when the GPU misbehaves
        self.gpu_failures = 0
        self._load_lock = threading.Lock()      # guards one-time model load
        self._cpu_used = 0.0                    # monotonic time of last CPU synth
        self._cpu_reaper: threading.Thread | None = None
        #: Called after the idle CPU copy is freed, so the app can warm it again.
        self.on_cpu_release = None

    # -- discovery ---------------------------------------------------------

    def list_voices(self) -> list[Voice]:
        return [
            Voice(
                id=v,
                label=f"{'Male' if v[0] == 'M' else 'Female'} {v[1]}",
                languages=LANGS,
                gender="male" if v[0] == "M" else "female",
                licences=LICENCES,
            )
            for v in VOICE_IDS
        ]

    def is_ready(self) -> bool:
        """Always true: the library downloads its own weights on first use."""
        return True

    # -- sessions ----------------------------------------------------------

    def session(self) -> Session:
        """Load the preferred model once, on first use."""
        if self._gpu is None:
            with self._load_lock:
                if self._gpu is None:
                    self._gpu = Session(self.providers)
        return self._gpu

    def cpu_session(self) -> Session:
        """Load a CPU copy, only if the GPU ever lets us down."""
        if self._cpu is None:
            with self._load_lock:
                if self._cpu is None:
                    self._cpu = Session(["CPUExecutionProvider"])
                    self._cpu_used = time.monotonic()
                    self._start_cpu_reaper()
        return self._cpu

    def release_idle_cpu(self, idle_s: float = CPU_IDLE_RELEASE_S) -> bool:
        """Drop the CPU copy if the GPU is the main lane and it sat unused.

        Never while it is busy: its lock is only tried, not waited for. A
        caller that already holds a reference keeps a working session; the
        memory goes when the last reference does.
        """
        if not self.using_gpu() or self._cpu is None:
            return False
        if time.monotonic() - self._cpu_used < idle_s:
            return False
        with self._load_lock:
            sess = self._cpu
            if sess is None or not sess.lock.acquire(blocking=False):
                return False
            try:
                self._cpu = None
            finally:
                sess.lock.release()
        print("Freed the idle CPU copy of supertonic-3.", flush=True)
        if self.on_cpu_release is not None:
            self.on_cpu_release()
        return True

    def _start_cpu_reaper(self) -> None:
        """One daemon thread for the engine's lifetime; started on first CPU load."""
        if self._cpu_reaper is not None:
            return

        def loop():
            while True:
                time.sleep(CPU_IDLE_CHECK_S)
                try:
                    self.release_idle_cpu()
                except Exception as exc:        # never let the reaper die silently
                    print(f"CPU release check failed: {exc!r}", flush=True)

        self._cpu_reaper = threading.Thread(target=loop, name="supertonic-cpu-reaper",
                                            daemon=True)
        self._cpu_reaper.start()

    def using_gpu(self) -> bool:
        return (self.providers[0] == "DmlExecutionProvider"
                and self.gpu_failures < GPU_FAILURE_LIMIT)

    def backend_name(self) -> str:
        return "GPU (DirectML)" if self.using_gpu() else "CPU"

    def load(self) -> None:
        self.cpu_session()

    def is_loaded(self) -> bool:
        return self._gpu is not None or self._cpu is not None

    # -- the work ----------------------------------------------------------

    def validate_text(self, text: str) -> tuple[bool, list[str]]:
        ok, unsupported = self.session().tts.model.text_processor.validate_text(text)
        return ok, list(unsupported)

    def synthesize(self, text: str, voice: str, lang: str, *,
                   total_steps: int | None = None, speed: float = 1.0,
                   role: str = JOB) -> Synth:
        """Speak the text, falling back to the CPU if the GPU driver trips.

        DirectML on an integrated Radeon can fail mid-run with "the parameter
        is incorrect". It is a driver hiccup, not bad input, and a plain CPU
        retry gets the same audio. Repeated trouble makes CPU the default for
        the rest of the session, so nobody waits through the same failure
        twice.

        The text is first split into pieces the model's attention window can
        hold (`_pieces`). The library chunks at 300 characters but lets one
        boundary-free sentence through whole, and 1200 such characters are
        1216 unicode ids against a hard 1000-wide constant in the ONNX graph
        - the broadcast crash that killed a 40-minute job at its 41st part.
        Pieces are spoken one by one and joined with the same silence the
        library puts between its own chunks.

        `role` decides who waits. A JOB takes the GPU lock and blocks on it;
        one segment can be 1500 characters, so that wait is about 32 seconds.
        A PREVIEW only takes the GPU if it is free, and otherwise runs on the
        CPU session instead of queueing. Measured: 1.26s on the GPU, 2.46s on
        the CPU, so the diverted preview is about 2x slower — and 12x faster
        than waiting. The choice is made per call, not per session, because
        when nothing else runs a preview should still get the GPU.

        JOB_CPU is a job's second lane. It skips the GPU altogether, because
        the job's first lane is already on it: the two run one segment each at
        the same time, which is worth about 1.5x on throughput. Its politeness
        is `app.cpu_lane_open`, enforced by the caller.

        The caller has already clamped `speed` to MODEL_SPEED_LIMIT; anything
        beyond that is ffmpeg's job, in the router.
        """
        steps = self.capabilities.default_steps if total_steps is None else total_steps

        if self.using_gpu() and role != JOB_CPU:
            sess = self.session()
            # A job waits for the GPU; a preview takes it only if it is free
            # and drops through to the CPU below if a job holds it. A job's
            # second lane skips this block - the first lane already has it.
            if sess.lock.acquire(blocking=(role != PREVIEW)):
                failed: Exception | None = None
                try:
                    return self._synthesize_pieces(sess, text, voice, lang,
                                                   steps, speed)
                except Exception as exc:
                    failed = exc
                    if _is_window_overflow(exc):
                        # The text outgrew the model's own window. _pieces
                        # should make that impossible; if it fires anyway it
                        # is a bug worth seeing, not a driver hiccup - the
                        # CPU would die on the same input the same way.
                        raise
                finally:
                    sess.lock.release()     # released early; ffmpeg needs no GPU
                self.gpu_failures += 1
                print(f"GPU synthesis failed ({self.gpu_failures}/{GPU_FAILURE_LIMIT}): "
                      f"{type(failed).__name__}: {str(failed)[:120]}", flush=True)
                if self.gpu_failures >= GPU_FAILURE_LIMIT:
                    print("Too many GPU failures - using the CPU from now on.", flush=True)

        # Reached three ways: the GPU is switched off, the GPU call just
        # failed, or this is a preview that found the GPU busy. All three want
        # the CPU session under the CPU session's own lock.
        sess = self.cpu_session()
        with sess.lock:
            try:
                return self._synthesize_pieces(sess, text, voice, lang, steps, speed)
            finally:
                self._cpu_used = time.monotonic()

    def _text_ids(self, sess: Session, text: str, lang: str) -> int:
        """How many unicode ids the model would actually see for this text."""
        proc = sess.tts.model.text_processor
        ids, _mask = proc([text], lang)
        return int(ids.shape[1])

    def _pieces(self, sess: Session, text: str, lang: str) -> list[str]:
        """Split text into pieces the attention window cannot overflow.

        The library's own chunking stays in charge of prosody; this only
        re-cuts what it lets through whole, then measures ids instead of
        trusting a chars-to-ids ratio that is near one but not one.
        """
        max_chars = int(getattr(_cfg, "DEFAULT_MAX_CHUNK_LENGTH", 300))
        rough: list[str] = []
        for chunk in chunk_text(text, max_chars):
            rough.extend([chunk] if len(chunk) <= max_chars
                         else _cut_runon(chunk, max_chars))
        if not rough:
            rough = [text]
        safe: list[str] = []
        queue = list(rough)
        while queue:
            piece = queue.pop(0)
            if len(piece) <= 2 or self._text_ids(sess, piece, lang) <= SAFE_TEXT_IDS:
                safe.append(piece)
                continue
            halves = _cut_runon(piece, max(10, len(piece) // 2))
            if len(halves) == 1:            # no spaces at all: hard cut
                mid = len(piece) // 2
                halves = [piece[:mid], piece[mid:]]
            queue = halves + queue
        return safe

    def _synthesize_pieces(self, sess: Session, text: str, voice: str,
                           lang: str, steps: int, speed: float) -> Synth:
        """Speak each piece under one hold of the session lock, then join.

        Emits the per-piece boundary map (`Synth.piece_samples`, todo-9):
        flattened (start, end) sample pairs into the joined clip, one pair
        per spoken piece with the library's inter-piece silence excluded,
        so the router can slice pieces for post-trim measurement. Sample
        space, not seconds; `duration` stays the model-internal sum, never
        a measurement (D5: the router measures `len(trimmed)/rate` itself).
        """
        t0 = time.time()
        pieces = self._pieces(sess, text, lang)
        silence = int(_cfg.DEFAULT_SILENCE_DURATION * SAMPLE_RATE)
        wavs: list[np.ndarray] = []
        bounds: list[int] = []
        offset = 0
        total = 0.0
        for i, piece in enumerate(pieces):
            wav, dur = sess.tts.synthesize(
                piece, voice_style=sess.style(voice), lang=lang,
                total_steps=steps, speed=speed,
            )
            w = np.asarray(wav)
            wavs.append(w)
            n = int(w.squeeze().size)
            bounds.extend([offset, offset + n])
            offset += n
            total += float(np.sum(dur))
            if i < len(pieces) - 1:
                wavs.append(np.zeros((1, silence), dtype=np.float32))
                offset += silence
                total += _cfg.DEFAULT_SILENCE_DURATION
        joined = np.concatenate(wavs, axis=1) if len(wavs) > 1 else wavs[0]
        return Synth(joined, total, self.sample_rate, sess.name, time.time() - t0,
                     piece_samples=tuple(bounds))
