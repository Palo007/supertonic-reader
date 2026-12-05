# -*- coding: utf-8 -*-
"""Libra-TTS (Ekam/Libra-TTS), the fifth local adapter - plan step P1.

Where it differs from Kokoro (docs/libra-tts-investigation.html, 2 / 2c-2g):

  * No numeric speed. The model only knows a pace word (slow / fast) and 12
    styles, so `handles_speed` is False: the router speaks at 1.0 and stretches
    the clip with ffmpeg. Styles, pace and the 22 inline tags are step P2.
  * Every voice speaks all 16 languages, and the language is passed in
    explicitly - Libra's own "auto" reads every Latin-script text as English.
  * Sampling is seeded (seed 0, so one text and voice always gives one clip),
    which keeps the audio cache honest.
  * Not downloadable from a hosted file: the fast CPU graphs are built from the
    pinned Hugging Face revision by `python tools/libra/build_model.py <dir>`.
    Until that has been run, `list_voices()` is empty and the engine is "not
    installed", like Kokoro before its download.
  * ~2x real time on a long text, ~1.3x on one sentence, CPU only
    (engines/libra_runtime.py). A GPU is not used.

The code (libra-tts), the weights and the codec are Apache-2.0.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import numpy as np

from .base import Capabilities, Licence, Licences, Synth, TTSEngine, Voice

MODEL_DIR = Path.home() / ".cache" / "supertonic3" / "libra"
SAMPLE_RATE = 24000

#: pinned inputs; tools/libra/build_model.py carries the same two values and
#: tests/test_libra_engine.py checks they agree.
HF_REVISION = "a29b9e64155bffd08966f180502ca412cb358c92"
CODE_COMMIT = "2642632179db91866041ba1a90d0988705217a09"
RECIPE = "w4a4-d32-4"

LANGUAGES = ("en", "zh", "ja", "ko", "de", "fr", "es", "it", "pt", "ru",
             "ar", "hi", "pa", "bn", "ur", "id")
#: (id, gender)
#: model order (config.json), which tests/test_libra_engine.py holds it to
VOICES = (("nina", "female"), ("sofia", "female"), ("aliya", "female"), ("omar", "male"),
          ("jon", "male"), ("bob", "male"), ("maya", "female"), ("sam", "male"))

#: the files a built model folder must hold (name -> a size floor that catches
#: a truncated build without hashing 1 GB on every call)
REQUIRED = {
    "config.json": 1_000,
    "tokenizer.json": 1_000_000,
    "onnx/talker.onnx": 100_000_000,
    "onnx/talker_step.onnx": 100_000_000,
    "onnx/predictor.onnx": 30_000_000,
}
#: the decoder's weights live in onnx/decoder.data (shared by decoder.onnx and decoder_snake.onnx);
#: older builds keep them inline in decoder.onnx
DECODER_FLOOR = 100_000_000

_APACHE = Licence("Apache-2.0", "https://huggingface.co/Ekam/Libra-TTS", "Libra-TTS")
LICENCES = Licences(
    app=Licence("see LICENSE"),
    runtime=Licence("Apache-2.0", "https://github.com/ekambrar100/Libra-TTS",
                    "libra-tts; onnxruntime underneath it is MIT"),
    weights=Licence("Apache-2.0", "https://huggingface.co/Ekam/Libra-TTS",
                    "talker, predictor and codec; re-quantised locally (4-bit / 8-bit)"),
    voice=_APACHE,
)

_LANG_ALIASES = {"cmn": "zh", "in": "id"}

_options_cache: dict = {}


def read_options(model_dir: Path | None = None) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(styles, paces, tags) from the model's own config.json; all empty until it is built.

    The single source: capabilities, the page and the tag stripper all read
    these, so nothing is typed in twice. Cached on the file's mtime, so a model
    built while the app runs shows its controls without a restart.
    """
    path = Path(model_dir or MODEL_DIR) / "config.json"
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return (), (), ()
    hit = _options_cache.get(stamp[0])
    if hit and hit[0] == stamp[1]:
        return hit[1]
    try:
        import json
        c = json.loads(path.read_text(encoding="utf-8"))
        out = (tuple(c.get("styles", {})), tuple(c.get("paces", {})), tuple(c.get("tags", [])))
    except (OSError, ValueError, AttributeError):
        out = ((), (), ())
    _options_cache[stamp[0]] = (stamp[1], out)
    return out


def normalize_lang(lang: str) -> str:
    """`pt-BR` / `zh_CN` / `EN` -> the bare ISO code Libra uses."""
    code = re.split(r"[-_]", (lang or "").strip().lower())[0]
    return _LANG_ALIASES.get(code, code)


class LibraEngine(TTSEngine):
    """Libra-TTS through a batched onnxruntime CPU runner."""

    id = "libra"
    label = "Libra TTS"
    # <hf rev>-<code commit>-<recipe>: any of the three changing changes the
    # audio, and `version` is in the audio cache key.
    version = f"{HF_REVISION[:7]}-{CODE_COMMIT[:7]}-{RECIPE}"
    sample_rate = SAMPLE_RATE
    # Playback segment hints (read by app.play_ramp_for). One utterance runs at
    # ~1.3x real time and a batched long text at ~2x, but a call returns only
    # when ALL its utterances are done. So the first piece is one short
    # sentence (sound starts fast) and each later piece may be 1.5x longer
    # than the one before (it is made while that one plays), up to 200
    # characters (about 14 s of speech).
    play_first_chars = 90
    play_growth = 1.5
    play_segment_chars = 200
    _BASE_CAPS = dict(
        speed_min=0.5, speed_max=3.0,
        model_speed_limit=1.0,               # the model cannot change speed at all
        steps=None, default_steps=None,
        gpu=False,                           # CPU graphs only
        phonemes=False,
        validates_text=False,
        handles_speed=False,                 # the router stretches with ffmpeg
        can_mix=False,
    )

    #: the class value is read from the default model folder at import; each
    #: instance re-reads its own folder (see __init__), so a test or a second
    #: model dir gets its own lists.
    capabilities = Capabilities(**_BASE_CAPS, **dict(zip(("styles", "paces", "tags"), read_options())))

    def __init__(self, model_dir: Path | None = None):
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        styles, paces, tags = read_options(self.model_dir)
        self.capabilities = Capabilities(**self._BASE_CAPS, styles=styles, paces=paces, tags=tags)
        self._runtime = None
        self.lock = threading.Lock()         # one set of sessions, so one lock
        self._load_lock = threading.Lock()

    # -- files -------------------------------------------------------------

    def is_ready(self) -> bool:
        try:
            dec = self.model_dir / "onnx"
            dec_bytes = sum(p.stat().st_size for p in (dec / "decoder.onnx", dec / "decoder.data")
                            if p.name == "decoder.onnx" or p.exists())
            return dec_bytes >= DECODER_FLOOR and all(
                (self.model_dir / name).stat().st_size >= floor for name, floor in REQUIRED.items())
        except OSError:
            return False

    def list_voices(self) -> list[Voice]:
        if not self.is_ready():
            return []
        return [Voice(id=name, label=name.title(), languages=LANGUAGES, gender=gender,
                      licences=LICENCES)
                for name, gender in VOICES]

    # -- session -----------------------------------------------------------

    def _load(self):
        if self._runtime is None:
            with self._load_lock:
                if self._runtime is None:
                    from .libra_runtime import LibraRuntime

                    if not self.is_ready():
                        raise FileNotFoundError(
                            f"libra model not built in {self.model_dir}; run "
                            f"python tools/libra/build_model.py \"{self.model_dir}\"")
                    t0 = time.time()
                    print("Loading Libra-TTS on CPUExecutionProvider ...", flush=True)
                    rt = LibraRuntime(self.model_dir)
                    rt.load("long")
                    self._runtime = rt
                    print(f"Libra ready in {time.time() - t0:.1f}s", flush=True)
        return self._runtime

    def is_loaded(self) -> bool:
        return self._runtime is not None and self._runtime.is_loaded()

    def load(self) -> None:
        if self.is_ready():
            self._load()

    def backend_name(self) -> str:
        return "CPU (Libra)"

    # -- the work ----------------------------------------------------------

    def synthesize(self, text: str, voice: str, lang: str, *,
                   total_steps: int | None = None, speed: float = 1.0,
                   role: str = "job", style: str | None = None,
                   pace: str | None = None) -> Synth:
        """Speak `text` on the CPU, in `style` (one of capabilities.styles) and
        `pace` (slow / fast; ignored without a style, as the model only knows a
        pace as part of a style). Inline tags in `text` are performed.
        `speed`, `total_steps` and `role` are ignored:
        Libra has no numeric speed (the router stretches), no step count and one
        lane. An unsupported language raises ValueError rather than being read
        as English."""
        if voice not in {v for v, _ in VOICES}:
            raise ValueError(f"unknown libra voice: {voice!r}")
        code = normalize_lang(lang)
        rt = self._load()
        if code in ("", "auto"):
            from libra_tts.frontend import language_runs
            runs = [(t, lg) for lg, t in language_runs(text)]
        elif code in LANGUAGES:
            runs = [(text, code)]
        else:
            raise ValueError(f"libra does not speak {lang!r} (it speaks {', '.join(LANGUAGES)})")
        with self.lock:
            t0 = time.time()
            wav = rt.synthesize(runs, voice, seed=0, style=style or None,
                                pace=(pace or None) if style else None)
            elapsed = time.time() - t0
        wav = np.asarray(wav, dtype="float32")
        return Synth(wav, len(wav) / SAMPLE_RATE, SAMPLE_RATE, self.backend_name(), elapsed)
