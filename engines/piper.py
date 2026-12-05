# -*- coding: utf-8 -*-
"""Piper, the instant CPU engine. Roadmap item 8, second adapter.

Small ONNX voices, no GPU, and measured here at RTF 0.05 — twenty times
faster than real time on this machine's CPU. That makes it the right engine
for auditioning a sentence, for the clipboard hotkey, and as a real answer
when DirectML misbehaves, instead of falling back to a slow CPU Supertonic
run.

It is also the engine that proves the interface, which is why it comes first
after item 7. It disagrees with Supertonic on nearly everything that matters:

| | Supertonic | Piper |
|---|---|---|
| sample rate | 44100 | 22050, **per voice** |
| languages | 31 per voice | exactly one per voice |
| step count | 1-16 | none at all |
| speed | divides a predicted length, drops words past 1.5x | `length_scale`, but sub-linear enough to be unusable — see below |
| bad characters | raises | espeak-ng drops them silently |
| phonemes | not available | IPA, which is what the Dictionary tab wanted |
| GPU | DirectML, with a fallback | CPU only |

Every one of those is answered by `Voice`, `Capabilities` or a default method
on `TTSEngine`, so nothing outside this file had to learn the word "Piper".

## Licences — four, and they really do differ

CLAUDE.md rule 5, and Piper is the reason the rule exists:

* **code** — this repository, see LICENSE
* **runtime** — Piper itself is **GPL-3.0**, onnxruntime is MIT
* **weights** — the Piper checkpoint, MIT with the code
* **voice** — *per voice pack, and not the same one twice.*
  `sk_SK-lili-medium` is CC0. `en_US-lessac-medium` is Blizzard 2013, which
  is a custom licence with terms, not an open one.

The voice licence is read from the `MODEL_CARD` file saved next to the model,
never from the network — `list_voices()` may not do I/O beyond the local
directory. A voice with no model card reports "unknown", which makes
`Licences.redistributable()` False, which is what stops item 12 offering it.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .base import Capabilities, Licence, Licences, Synth, TTSEngine, Voice

VOICES_DIR = Path.home() / ".cache" / "supertonic3" / "piper"

#: Piper's own code licence. It is GPL, and it is a dependency rather than
#: vendored source, but it is recorded per voice so a voice card can show all
#: four without the UI knowing where each one comes from.
RUNTIME_LICENCE = Licence(
    "GPL-3.0-or-later", "https://github.com/OHF-Voice/piper1-gpl",
    "piper-tts; onnxruntime underneath it is MIT",
)
WEIGHTS_LICENCE = Licence(
    "MIT", "https://huggingface.co/rhasspy/piper-voices",
    "the Piper checkpoint; the training data has its own licence, see voice",
)

# Piper's own speed control is not trustworthy, so it is not used.
#
# `length_scale` looked like a real duration control - unlike Supertonic's
# "divide a predicted length", it does not truncate the last words. But it is
# sub-linear, and badly so. Measured on one Slovak sentence, against the same
# sentence at 1.0:
#
#     asked   0.50   0.75   1.25   1.50   2.00   3.00
#     got     0.59   0.82   1.09   1.32   1.54   1.80
#
# It saturates: ask for three times faster and you get not quite twice. A
# speed slider that quietly means something else is worse than one extra
# ffmpeg pass, and Piper runs at RTF 0.05, so `handles_speed=False` costs
# nothing and makes the number on the slider true.
#
# The limit below is therefore only what the router reads when it needs a
# ceiling for something else; with handles_speed False, Piper is always asked
# for 1.0 and ffmpeg's atempo does the whole job.
MODEL_SPEED_LIMIT = 1.0


def _licence_from_model_card(path: Path) -> Licence:
    """Read the `License:` line out of a saved MODEL_CARD.

    The card is Markdown written for people, so this stays deliberately dumb:
    find the dataset licence line, take what follows the colon, and if it does
    not look like a licence name treat it as a URL. Anything unparsed is
    "unknown", which is the answer that keeps item 12 safe.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return Licence("unknown", notes="no MODEL_CARD saved next to the voice")

    m = re.search(r"^\s*\*?\s*License:\s*(.+?)\s*$", text, re.MULTILINE | re.IGNORECASE)
    if not m:
        return Licence("unknown", notes="MODEL_CARD has no License line")
    value = m.group(1)
    if value.startswith("http"):
        return Licence("custom", value, "see the linked terms; not a standard licence")
    return Licence(value, notes="dataset licence, from the voice's MODEL_CARD")


class _Loaded:
    """One `PiperVoice` plus the lock its ONNX session needs.

    Same rule as Supertonic's `Session`: the session is not safe for parallel
    calls, so it guards its own. One lock per voice — not one per engine —
    because two Piper voices are two separate sessions and there is no reason
    a Slovak preview should wait for an English one.
    """

    def __init__(self, voice_id: str, model: Path):
        from piper import PiperVoice

        self.lock = threading.Lock()
        t0 = time.time()
        print(f"Loading piper {voice_id} ...", flush=True)
        self.voice = PiperVoice.load(model)      # use_cuda=False: CPU only
        self.sample_rate = int(self.voice.config.sample_rate)
        print(f"Piper {voice_id} ready in {time.time() - t0:.1f}s "
              f"({self.sample_rate} Hz)", flush=True)


class PiperEngine(TTSEngine):
    """Piper voices from a local directory. No GPU, no downloads at call time."""

    id = "piper"
    label = "Piper"
    version = "1.8"          # piper-tts; part of the audio cache key
    sample_rate = 22050      # the usual rate; each Voice carries its own
    capabilities = Capabilities(
        speed_min=0.5, speed_max=3.0,
        model_speed_limit=MODEL_SPEED_LIMIT,
        steps=None, default_steps=None,      # Piper has no step count at all
        gpu=False, phonemes=True, validates_text=False,
        handles_speed=False,                 # measured sub-linear; see below
        native_g2p=frozenset({"sk"}),        # phonemises through espeak-ng
        accepts_ipa=frozenset({"sk"}),       # takes `[[ ipa ]]` in the text
    )

    def __init__(self, voices_dir: Path | None = None):
        self.voices_dir = Path(voices_dir) if voices_dir else VOICES_DIR
        self._loaded: dict[str, _Loaded] = {}
        self._load_lock = threading.Lock()
        self._voices: list[Voice] | None = None

    # -- discovery ---------------------------------------------------------

    def list_voices(self) -> list[Voice]:
        """Every `*.onnx` with a config beside it. Scans once, then caches.

        A missing directory is an empty list and not an error: an engine with
        nothing installed is a normal state that item 13 turns into a prompt.
        Call `rescan()` after a download.
        """
        if self._voices is None:
            self._voices = self._scan()
        return self._voices

    def rescan(self) -> list[Voice]:
        """Forget the cached voice list. Item 13 calls this after a download."""
        self._voices = None
        return self.list_voices()

    def _scan(self) -> list[Voice]:
        out: list[Voice] = []
        try:
            models = sorted(self.voices_dir.glob("*.onnx"))
        except OSError:
            return out

        for model in models:
            cfg_path = model.with_suffix(".onnx.json")
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue                     # half-downloaded or not a voice

            voice_id = model.name[:-len(".onnx")]
            lang = cfg.get("language", {})
            family = lang.get("family") or voice_id.split("_")[0]
            rate = int(cfg.get("audio", {}).get("sample_rate", self.sample_rate))
            card = self.voices_dir / f"{voice_id}.MODEL_CARD"

            out.append(Voice(
                id=voice_id,
                label=f"{cfg.get('dataset', voice_id)} "
                      f"({lang.get('name_english', family)}, "
                      f"{cfg.get('audio', {}).get('quality', '?')})",
                languages=(family,),          # one Piper voice, one language
                gender="unknown",             # Piper's metadata does not say
                sample_rate=rate,
                licences=Licences(
                    app=Licence("see LICENSE"),
                    runtime=RUNTIME_LICENCE,
                    weights=WEIGHTS_LICENCE,
                    voice=_licence_from_model_card(card),
                ),
                notes=f"{cfg.get('num_speakers', 1)} speaker(s), "
                      f"espeak-ng voice {cfg.get('espeak', {}).get('voice', '?')}",
            ))
        return out

    def is_ready(self) -> bool:
        return bool(self.list_voices())

    def backend_name(self) -> str:
        return "CPU (Piper)"

    def is_loaded(self) -> bool:
        return bool(self._loaded)

    def load(self) -> None:
        """Warm the first voice. Cheap enough to be worth doing eagerly."""
        voices = self.list_voices()
        if voices:
            self._get(voices[0].id)

    # -- sessions ----------------------------------------------------------

    def _get(self, voice_id: str) -> _Loaded:
        """The loaded voice, built once. One model file, one ONNX session."""
        got = self._loaded.get(voice_id)
        if got is None:
            with self._load_lock:
                got = self._loaded.get(voice_id)
                if got is None:
                    model = self.voices_dir / f"{voice_id}.onnx"
                    if not model.exists():
                        raise FileNotFoundError(f"piper voice not installed: {voice_id}")
                    got = _Loaded(voice_id, model)
                    self._loaded[voice_id] = got
        return got

    # -- the work ----------------------------------------------------------

    def phonemise(self, text: str, lang: str) -> str | None:
        """The IPA this engine would speak, one string per sentence, joined.

        This is item 8's payoff for the Dictionary tab: espeak-ng is what
        Piper phonemises through, so the phonemes are simply available. It
        needs a voice, and `lang` is a language rather than a voice name, so
        the first installed voice that speaks that language answers.
        """
        for v in self.list_voices():
            if v.speaks(lang):
                loaded = self._get(v.id)
                with loaded.lock:
                    sentences = loaded.voice.phonemize(text)
                return " ".join("".join(s) for s in sentences)
        return None

    def synthesize(self, text: str, voice: str, lang: str, *,
                   total_steps: int | None = None, speed: float = 1.0,
                   role: str = "job") -> Synth:
        """Speak the text on the CPU.

        `total_steps` is ignored, and must be: `capabilities.steps` is None,
        so the caller is entitled to pass whatever the UI still has in its
        slider and expect it to be dropped rather than to fail.

        `role` is ignored too. Supertonic needs it to choose between a GPU
        and a CPU session; Piper has one lane and is faster than real time on
        it, so there is nothing to schedule. The lock is still per voice, so
        two different voices genuinely run at once.

        `speed` still becomes `length_scale`, its reciprocal, because the
        adapter must honour whatever it is asked for. But `handles_speed` is
        False, so the router asks for 1.0 and does the real work with ffmpeg -
        see the measurements at the top of this file for why.
        """
        from piper import SynthesisConfig

        loaded = self._get(voice)
        syn = SynthesisConfig(length_scale=1.0 / max(speed, 1e-3))

        with loaded.lock:
            t0 = time.time()
            chunks = list(loaded.voice.synthesize(text, syn))
            elapsed = time.time() - t0

        if not chunks:
            wav = np.zeros(0, dtype="float32")
        else:
            wav = np.concatenate([c.audio_float_array for c in chunks])
        wav = np.asarray(wav, dtype="float32").squeeze()

        rate = loaded.sample_rate
        return Synth(wav, len(wav) / rate if rate else 0.0, rate,
                     self.backend_name(), elapsed)


# --------------------------------------------------------------------------
# item 13: what has to be downloaded, and how to know it arrived intact
# --------------------------------------------------------------------------

VOICES_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

#: The committed catalogue: every voice `rhasspy/piper-voices` publishes, with
#: the path each lives under and the sha256 of the exact file that path served.
#: `scripts/gen_piper_catalogue.py` writes it and explains how 176 checksums
#: are obtained for about 1 MB of traffic instead of 11 GB.
CATALOGUE_PATH = Path(__file__).with_name("piper_voices.json")

#: What the catalogue said before it was a file: kept as the floor, not as a
#: preference. If `piper_voices.json` is missing or unreadable — a half-copied
#: checkout, a packaging mistake — the app still knows how to fetch the two
#: voices it shipped with, instead of losing Piper entirely.
_FALLBACK_VOICES = {
    "sk_SK-lili-medium": {
        "path": "sk/sk_SK/lili/medium",
        "onnx": ("d8e21603e0165252849efe0bcb3fbffd1b3193c36bd1f556e1106911e8015526",
                 63201294),
        "json": ("b7c474eba411913f9feb65b9da322463e8698e7b200d2b757f6e684802951333",
                 4963),
    },
    "en_US-lessac-medium": {
        "path": "en/en_US/lessac/medium",
        "onnx": ("5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
                 63201294),
        "json": ("efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
                 4885),
    },
}

#: The catalogue's own header, for anything that wants to say where the list
#: came from. Filled in by `_load_catalogue()`.
CATALOGUE_META: dict = {}


def _load_catalogue(path: Path | None = None) -> dict:
    """Read `piper_voices.json` into the `KNOWN_VOICES` shape.

    This is a **repo** file read once at import, not voice discovery: it is
    not on `list_voices()`'s path, which is still forbidden any I/O outside
    `voices_dir`. A 176-entry catalogue therefore costs a page load nothing,
    and it never asks the network — the checksums are pinned in the file.

    A catalogue that will not parse is not fatal. It falls back to the two
    voices that used to be hardcoded here, because an app that can still
    fetch two voices is better than one that can fetch none.
    """
    global CATALOGUE_META
    p = path or CATALOGUE_PATH
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        entries = raw["voices"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"piper: no usable catalogue at {p} ({exc}); "
              f"falling back to {len(_FALLBACK_VOICES)} built-in voices", flush=True)
        CATALOGUE_META = {"source": "built-in fallback", "voice_count": len(_FALLBACK_VOICES)}
        return dict(_FALLBACK_VOICES)

    CATALOGUE_META = {k: v for k, v in raw.items() if k != "voices"}
    out = {}
    for name, spec in entries.items():
        onnx, cfg = spec.get("onnx"), spec.get("json")
        if not (spec.get("path") and onnx and cfg):
            continue                          # an entry missing its checksums
        out[name] = dict(spec, onnx=(onnx[0], int(onnx[1])), json=(cfg[0], int(cfg[1])))
    return out or dict(_FALLBACK_VOICES)


#: Name -> spec, for every voice this app knows how to fetch. Beyond `path`,
#: `onnx` and `json`, a catalogue entry also carries `lang`, `lang_name`,
#: `quality` and `sample_rate`, so the Voices tab can draw a card for a voice
#: that is not installed. `assets()` reads only the first three.
KNOWN_VOICES = _load_catalogue()


def catalogue_entry(name: str) -> dict:
    """What the catalogue says about one voice, or `{}`. No I/O."""
    return dict(KNOWN_VOICES.get(name) or {})


def assets(voices_dir: Path | None = None, only: list[str] | None = None):
    """Every file a known voice needs, as `downloads.Asset` records.

    The MODEL_CARD is fetched with the voice and not on demand, because
    `list_voices()` is forbidden from touching the network - so the licence
    has to already be on disk by the time anybody asks. It carries no
    checksum: it is a few hundred bytes of prose that upstream may reword,
    and refusing to install a voice over a changed sentence would be absurd.
    """
    from downloads import Asset

    d = Path(voices_dir) if voices_dir else VOICES_DIR
    out = []
    for name, spec in KNOWN_VOICES.items():
        if only and name not in only:
            continue
        onnx_sha, onnx_size = spec["onnx"]
        json_sha, json_size = spec["json"]
        # The URL is percent-encoded, the local filename is not: one voice
        # upstream is spelled `pt_PT-tugão-medium`, and urllib will not send a
        # raw non-ASCII path. The file on disk keeps the real letters, because
        # that is the name `list_voices()` reads back as the voice id.
        base = f"{VOICES_BASE}/{quote(spec['path'])}"
        url_name = quote(name)
        out += [
            Asset(f"{name}.onnx", f"{base}/{url_name}.onnx?download=true",
                  d / f"{name}.onnx", onnx_sha, onnx_size, engine="piper",
                  notes="the voice model"),
            Asset(f"{name}.onnx.json", f"{base}/{url_name}.onnx.json?download=true",
                  d / f"{name}.onnx.json", json_sha, json_size, engine="piper",
                  notes="sample rate, phoneme map, language"),
            Asset(f"{name}.MODEL_CARD", f"{base}/MODEL_CARD",
                  d / f"{name}.MODEL_CARD", "", 0, min_size=32, engine="piper",
                  notes="the voice pack's own licence; read offline"),
        ]
    return out
