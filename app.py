"""Supertonic-3 local TTS web app.

Runs fully offline after the first model download.
Start with:  run.bat      (or)  .venv\\Scripts\\python.exe app.py
Then open:   http://127.0.0.1:7860
"""

from __future__ import annotations

import asyncio
import datetime
import io
import json
import os
import re
import shutil
import struct
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Literal

# Before numpy loads: OpenBLAS otherwise reserves a buffer per CPU thread,
# 482 MB committed on a 16-thread PC against 17 MB with one (measured
# 2026-09-25, docs/rewrite-feasibility.html). Nothing here needs threaded
# BLAS - the models run in ONNX Runtime, which has its own thread pool.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (FileResponse, JSONResponse, PlainTextResponse, Response,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, field_validator

import aligner
import audio_cache
import downloads
import ffmpeg_setup
import mixes
import packs
import ramp
import slovak
import summarize_retry
import tabhook
from caps import normalize_caps
from detect_lang import detect_lang, detect_lang_detailed, detect_lang_runs, split_spans
from normalize import normalize_text
from preprocess import display_text, preprocess_text
from structure import annotate, blocks
from summarize_nim import DEFAULT_MODEL, DEFAULT_PROMPT, FALLBACK_MODELS
from summarize_google import DEFAULT_MODEL as GOOGLE_DEFAULT_MODEL, FALLBACK_MODELS as GOOGLE_FALLBACK_MODELS
from summarize_openrouter import DEFAULT_MODEL as OPENROUTER_DEFAULT_MODEL, FALLBACK_MODELS as OPENROUTER_FALLBACK_MODELS
import summarize_local
from summarize_local import MODEL_NAME as LOCAL_MODEL_NAME
from respelling import (
    DICT_PATH as PRONUNCIATION_PATH,
    MAX_ENTRIES as PRONUNCIATION_MAX_ENTRIES,
    apply_respelling_detailed,
    load_dictionary,
    nfc,
    save_dictionary,
)


import engines
import engines.supertonic as _st
from engines.supertonic import SupertonicEngine

from jobs import JobManager, _cut_point, split_sentences

# One instance, registered once. Building it loads nothing - the model waits
# for the first `synthesize`, so listing voices costs nothing.
_supertonic = SupertonicEngine()
engines.register(_supertonic.id, lambda: _supertonic)

# Piper: instant, CPU-only, one language per voice. Registering it costs
# nothing - the adapter only scans a directory, and a machine with no voices
# installed simply reports none. Item 13 turns that into a download prompt.
from engines.piper import PiperEngine       # noqa: E402

_piper = PiperEngine()
engines.register(_piper.id, lambda: _piper)

# Kokoro: better English prosody, CPU only, 24000 Hz - a third sample rate,
# which is the point at which "the rate travels with the audio" stops being
# theoretical.
import engines.kokoro                       # noqa: E402
import engines.piper                        # noqa: E402
from engines.kokoro import KokoroEngine     # noqa: E402

_kokoro = KokoroEngine()
engines.register(_kokoro.id, lambda: _kokoro)

# Libra TTS: 8 voices x 16 languages, CPU only, 24000 Hz. Not a hosted
# download: tools/libra/build_model.py builds the model folder, and until it
# exists the engine lists no voices (like Kokoro before its download).
from engines.libra import LibraEngine       # noqa: E402

_libra = LibraEngine()
engines.register(_libra.id, lambda: _libra)

# Google Cloud: the one engine that can cost money. Every request books its
# characters in cloud_usage.json first and is refused past 90 % of the free
# pool (see cloud_quota.py). It reads the key per call, so saving a key in
# the settings page needs no restart. Registered last, so it is never the
# first engine a bare voice name is looked up in.
from cloud_quota import MonthlyQuota            # noqa: E402
from engines.google_tts import GoogleTTSEngine  # noqa: E402

GOOGLE_TTS_VOICES_PATH = Path(__file__).parent / "google_voices.json"
_google_quota = MonthlyQuota(Path(__file__).parent / "cloud_usage.json")
_google_tts = GoogleTTSEngine(
    GOOGLE_TTS_VOICES_PATH, _google_quota,
    get_key=lambda: str(read_settings().get("gcloud_tts_api_key", "")),
    get_langs=lambda: list(read_settings().get("gcloud_tts_langs") or []))
engines.register(_google_tts.id, lambda: _google_tts)

# Gemini API speech (AI Studio key): long recordings only, ~10 free requests
# a day per model. Its voices start hidden (see _seed_gemini_hidden); the
# Voices tab shows them. The key is google_api_key, shared with Summary.
from cloud_quota import DailyRequests                   # noqa: E402
from engines.gemini_tts import DAILY_LIMIT as _GEMINI_DAILY  # noqa: E402
from engines.gemini_tts import GeminiTTSEngine          # noqa: E402
from engines.gemini_tts import VOICES as _GEMINI_VOICES  # noqa: E402

_gemini_quota = DailyRequests(Path(__file__).parent / "gemini_usage.json",
                              limit=_GEMINI_DAILY)
_gemini_tts = GeminiTTSEngine(_gemini_quota, get_settings=lambda: read_settings())
engines.register(_gemini_tts.id, lambda: _gemini_tts)


def _push_mixes(rows=None) -> list[dict]:
    """Hand the saved mixes down to the engines that can use them.

    The app owns `mixes.json` and the adapters own no files, so the list is
    read here and pushed in. Called once at import and again after every
    write, which is what makes a new mix appear in the voice box without a
    restart. Returns the rows, so a handler can answer with what it saved.
    """
    saved = mixes.read() if rows is None else mixes.clean(rows)
    engines.set_mixes(mixes.by_engine(saved))
    return saved


_push_mixes()

HERE = Path(__file__).parent
STATIC = HERE / "static"

HOST = os.environ.get("SUPERTONIC_HOST", "127.0.0.1")
PORT = int(os.environ.get("SUPERTONIC_PORT", "7860"))

# The engine owns which voices exist; this is just the app's cached view of
# them. Item 12 replaces it with a list across every registered engine.
VOICES = [v.id for v in _supertonic.list_voices()]

LANGUAGES = [
    ("sk", "Slovak"), ("cs", "Czech"), ("en", "English"), ("de", "German"),
    ("pl", "Polish"), ("hu", "Hungarian"), ("uk", "Ukrainian"), ("ru", "Russian"),
    ("ar", "Arabic"), ("bg", "Bulgarian"), ("da", "Danish"), ("el", "Greek"),
    ("es", "Spanish"), ("et", "Estonian"), ("fi", "Finnish"), ("fr", "French"),
    ("hi", "Hindi"), ("hr", "Croatian"), ("id", "Indonesian"), ("it", "Italian"),
    ("ja", "Japanese"), ("ko", "Korean"), ("lt", "Lithuanian"), ("lv", "Latvian"),
    ("nl", "Dutch"), ("pt", "Portuguese"), ("ro", "Romanian"), ("sl", "Slovenian"),
    ("sv", "Swedish"), ("tr", "Turkish"), ("vi", "Vietnamese"),
    ("zh", "Chinese (Mandarin)"),      # Kokoro only; Supertonic cannot
    ("bn", "Bengali"), ("pa", "Punjabi"), ("ur", "Urdu"),   # Libra only
    ("na", "Auto / unknown"),
    ("auto", "Auto (EN/SK)"),
]
LANG_CODES = {c for c, _ in LANGUAGES}

# LANGUAGES owns the display names and the two app-level pseudo-codes; each
# engine owns which languages it can actually speak. The list must therefore
# cover the union of every engine, or a voice could name a language the UI has
# no word for and `/api/speak` would reject its own voice.
#
# It is deliberately not an equality: `LANGUAGES` may list a language nothing
# installed can speak yet, because a language becomes speakable the moment a
# voice pack is downloaded and the list must not have to change with it.
_ENGINE_LANGS = {lang for eng in engines.all_engines() for lang in eng.languages()}
assert _ENGINE_LANGS <= LANG_CODES, (
    f"engines speak languages LANGUAGES does not list: "
    f"{sorted(_ENGINE_LANGS - LANG_CODES)}")

SAMPLE_RATE = 44100

# ffmpeg is required for speed changes beyond what the model can do natively
# (_faster, below). A bare "ffmpeg" relies on the process PATH, which the
# server may not inherit (e.g. launched from run.bat in a shell without the
# WinGet Links dir on PATH) — when that happened, _faster silently fell back
# to the engine's own 1.5x cap. Resolve once at import time so the full path
# is always used.
# The packaged build ships its own copy in <app>\bin, so a machine with no
# ffmpeg anywhere still changes speed. It is looked at FIRST: a bundled binary
# is the one this build was tested against, and PATH on someone else's PC is
# not something this app gets to choose.
_FFMPEG_BUNDLED = Path(__file__).resolve().with_name("bin") / "ffmpeg.exe"
# The last resort used to be one developer's WinGet path, which is a fact about
# one PC and nothing else. `shutil.which` already covers a WinGet install.
_FFMPEG = (str(_FFMPEG_BUNDLED) if _FFMPEG_BUNDLED.exists()
           else shutil.which("ffmpeg") or "ffmpeg")
if not Path(_FFMPEG).exists():
    import warnings
    _hint = ""
    if (Path(__file__).resolve().parent / "tools" / "fetch-ffmpeg.ps1").exists():
        # Packaged build whose optional ffmpeg download was declined or failed.
        # Naming the repair is the whole reason that download is allowed to fail.
        _hint = (" — run \"Download or repair ffmpeg\" from the Start menu, or"
                 " tools\\fetch-ffmpeg.ps1, to fix this")
    warnings.warn(f"ffmpeg not found at {_FFMPEG!r} — speed is capped at each engine's own limit{_hint}", RuntimeWarning, stacklevel=1)

# --------------------------------------------------------------------------
# The speed ceiling this PC can really deliver
# --------------------------------------------------------------------------
# Everything above an engine's own `model_speed_limit` is done by ffmpeg's
# atempo, and atempo needs the codec libraries beside ffmpeg.exe. So on a PC
# with no working ffmpeg the top of the slider is a promise the app cannot
# keep: `_faster` catches the failure, logs one line and hands back the clip
# at the engine's own pace. The reader asked for 3.0x, heard 1.5x, and
# nothing on screen said why.
#
# Three facts shape the check:
#
# - **"the file is there" is the wrong question.** An `ffmpeg.exe` whose
#   `avcodec-*.dll` is missing dies with 0xC0000135 (STATUS_DLL_NOT_FOUND)
#   before it prints a byte. Only running it answers.
# - **It is asked once.** Every sentence of every read would otherwise pay
#   for a process launch. The answer is cached behind a lock.
# - **It can be asked again without a restart.** The optional ffmpeg download
#   is allowed to fail precisely because it is repairable, so
#   `POST /api/ffmpeg/recheck` re-resolves the path and probes again. A cap
#   that needed a restart to lift would make the repair button a lie.
_FFMPEG_PROBE: dict | None = None
_FFMPEG_PROBE_LOCK = threading.Lock()


#: Where a Windows PC keeps an ffmpeg it already has. Asking a reader to
#: download 76 MB of something they installed last year is the rudest thing
#: this feature could do, and PATH alone does not find it: a `winget install`
#: writes a shim that the app's own process may not have inherited, and
#: Chocolatey, Scoop and a hand-unzipped `C:\ffmpeg` are all common.
#:
#: It is a SHORT FIXED LIST, never a disk scan. Walking the drive for a
#: filename is slow, and a program that rummages through someone's disk to
#: find a binary has overstepped. Nothing here reaches into another
#: application's private copy either - borrowing the ffmpeg inside a video
#: editor works until that editor updates, and then the fault is ours.
def _ffmpeg_known_places() -> list[Path]:
    env = os.environ.get
    home = Path.home()
    local = env("LOCALAPPDATA", "")
    spots: list[Path] = []
    if local:
        # winget: the shim first, then the real package folder it points at.
        spots.append(Path(local) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe")
        packages = Path(local) / "Microsoft" / "WinGet" / "Packages"
        try:
            for pkg in packages.glob("*ffmpeg*/**/bin/ffmpeg.exe"):
                spots.append(pkg)
        except OSError:
            pass
    for root in (env("ProgramData", ""), env("ProgramFiles", ""),
                 env("ProgramFiles(x86)", "")):
        if root:
            spots.append(Path(root) / "chocolatey" / "bin" / "ffmpeg.exe")
            spots.append(Path(root) / "ffmpeg" / "bin" / "ffmpeg.exe")
    spots.append(home / "scoop" / "shims" / "ffmpeg.exe")
    spots.append(Path("C:/ffmpeg/bin/ffmpeg.exe"))
    return spots


def _ffmpeg_candidates() -> list[str]:
    """Every ffmpeg worth trying on this PC, best first.

    1. `<app>\\bin` - a packaged build ships its own, and that is the binary
       this build was tested against;
    2. the shared cache, where `ffmpeg_setup.install()` puts the one the app
       downloaded for itself;
    3. PATH;
    4. the places Windows installers actually put it.

    Only paths that EXIST are returned, so the probe never spawns a process
    for a name that is not there - and a list rather than one answer is the
    point: a broken copy on PATH used to hide a working one two folders
    away, and the reader was offered a download they did not need.
    """
    out: list[str] = []
    seen: set[str] = set()

    def add(path: str | Path | None) -> None:
        if not path:
            return
        text = str(path)
        # Case-insensitively, because Windows is: `shutil.which` answers
        # `ffmpeg.EXE` for the very shim the list below names `ffmpeg.exe`,
        # and probing one file twice is a wasted process launch.
        key = text.lower()
        if key not in seen and Path(text).exists():
            seen.add(key)
            out.append(text)

    add(_FFMPEG_BUNDLED)
    add(ffmpeg_setup.installed())
    add(shutil.which("ffmpeg"))
    for spot in _ffmpeg_known_places():
        add(spot)
    return out


def _resolve_ffmpeg() -> str:
    """The best candidate, without running any of them."""
    found = _ffmpeg_candidates()
    return found[0] if found else "ffmpeg"


def _ffmpeg_hint() -> str:
    """One sentence a reader can act on, for THIS build and THIS machine.

    The app can fetch ffmpeg itself now, so that is the first thing offered -
    a hint that only names a thing to go and do elsewhere is the weakest
    repair on offer. Offline mode and a non-Windows host fall back to the
    older advice rather than to a button that would refuse.
    """
    if ffmpeg_setup.can_download():
        return ('Press Download ffmpeg to fetch it (%d MB, LGPL build). '
                'Nothing else changes if you do not.' % ffmpeg_setup.size_mb())
    if downloads.offline():
        return ('%s is set, so nothing will be downloaded. Unset it and press '
                'Check again, or install ffmpeg yourself.' % downloads.OFFLINE_ENV)
    if (HERE / "tools" / "fetch-ffmpeg.ps1").exists():
        # Packaged build: the download is optional, so naming its repair is
        # the whole reason it is allowed to fail.
        return ('Run "Download or repair ffmpeg" from the Start menu, '
                'then press Check again.')
    return ('Install ffmpeg (winget install Gyan.FFmpeg), or put ffmpeg.exe '
            'in ' + str(HERE / "bin") + ', then press Check again.')


def _probe_ffmpeg(path: str) -> dict:
    """Run ffmpeg once and report what it can do. Raises nothing."""
    import subprocess
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run([path, "-hide_banner", "-version"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=15, creationflags=flags)
    except FileNotFoundError:
        return {"available": False, "path": path, "reason": "not-found",
                "detail": "ffmpeg was not found on this PC."}
    except OSError as exc:
        # This is the avcodec case on Windows: the loader refuses to start
        # the process at all, because a codec library beside it is missing.
        return {"available": False, "path": path, "reason": "will-not-start",
                "detail": ("ffmpeg is here but will not start (%s). A codec "
                           "library such as avcodec is missing." % exc)}
    except subprocess.SubprocessError as exc:
        return {"available": False, "path": path, "reason": "will-not-start",
                "detail": "ffmpeg did not answer (%s)." % exc}
    out = (done.stdout or b"").decode("utf-8", "replace")
    if done.returncode != 0:
        err = (done.stderr or b"").decode("utf-8", "replace").strip()
        return {"available": False, "path": path, "reason": "will-not-start",
                "detail": ("ffmpeg exited with %s. A codec library such as "
                           "avcodec is probably missing. %s"
                           % (done.returncode, err[:200])).strip()}
    if "libavcodec" not in out:
        # It ran, but it is not reporting the codec library atempo needs.
        # Believe what it printed, never the filename.
        return {"available": False, "path": path, "reason": "no-avcodec",
                "detail": "ffmpeg ran but reported no avcodec library."}
    first = out.strip().splitlines()[0] if out.strip() else "ffmpeg"
    return {"available": True, "path": path, "reason": "", "detail": first[:200]}


def ffmpeg_status(refresh: bool = False) -> dict:
    """Can this PC change speed beyond the model's own cap?

    `{"available", "path", "reason", "detail", "hint"}`. Probed once, then
    remembered; `refresh=True` looks again, which is what the repair button
    and a finished install both need.

    Every candidate is tried until one works, not just the best one. A reader
    with a broken ffmpeg on PATH and a good one in `C:\\ffmpeg\\bin` has a
    working PC, and offering them a 76 MB download would be this feature
    getting the answer exactly backwards.

    When none work, the failure reported is the most INFORMATIVE one - a
    copy that is present and will not start, over a copy that is simply
    absent. "avcodec is missing" is something a reader can act on; "not
    found" said about the third place we looked is not.
    """
    global _FFMPEG_PROBE, _FFMPEG
    with _FFMPEG_PROBE_LOCK:
        if _FFMPEG_PROBE is None or refresh:
            # Stop at the first that works. A PC with four copies of ffmpeg
            # should pay for one process launch, not four.
            tried: list[dict] = []
            probe = None
            for candidate in _ffmpeg_candidates():
                tried.append(_probe_ffmpeg(candidate))
                if tried[-1]["available"]:
                    probe = tried[-1]
                    break
            if probe is None:
                broken = [p for p in tried if p["reason"] != "not-found"]
                # No candidates at all means every place we know of is empty,
                # PATH included. Spawning "ffmpeg" anyway would hand the
                # answer to whatever the shell resolves, which is the guess
                # this list exists to replace.
                probe = (broken or tried or [{
                    "available": False, "path": "ffmpeg", "reason": "not-found",
                    "detail": "ffmpeg was not found on this PC."}])[0]
            _FFMPEG = probe["path"]
            probe["hint"] = "" if probe["available"] else _ffmpeg_hint()
            _FFMPEG_PROBE = probe
        return dict(_FFMPEG_PROBE)


def speed_range_for(caps, ffmpeg_ok: bool | None = None) -> tuple[float, float]:
    """The speed range an engine can really deliver on this PC.

    With ffmpeg the engine's advertised range stands: whatever the model will
    not do itself, atempo finishes. Without it, the model IS the range:

    - `handles_speed` True (Supertonic, Kokoro) - the model does its own
      speed down to `speed_min` and up to `model_speed_limit`, above which it
      starts dropping the last words of a sentence. Only the top moves.
    - `handles_speed` False (Piper) - the router asks that engine for 1.0 and
      gives the WHOLE speed change to ffmpeg, because its own control is
      sub-linear. With no ffmpeg there is no speed change at all, in either
      direction, so the range collapses to exactly 1.0. Reporting 0.7-1.0
      there would be the same silent lie the other way round.
    """
    if ffmpeg_ok is None:
        ffmpeg_ok = ffmpeg_status()["available"]
    lo, hi = float(caps.speed_min), float(caps.speed_max)
    if ffmpeg_ok:
        return lo, hi
    if not caps.handles_speed:
        return 1.0, 1.0
    return lo, min(hi, float(caps.model_speed_limit))


def capped_speed(speed: float, voice: str) -> float:
    """`speed`, held inside what the voice's engine can really deliver.

    Applied where the speed is DECIDED, not only where the audio is made, so
    `X-Speed-Applied` and the audio-cache key carry the number the listener
    really gets. A clip stored under 3.0x that is really 1.5x would be served
    back for every later 3.0x request, and the cap would then outlive the
    repair that fixed ffmpeg.

    A voice nothing can resolve is left alone: `synthesize()` raises on it a
    moment later with a better message than a silent speed change.
    """
    try:
        eng, _chosen = engines.resolve(voice)
    except Exception:
        return float(speed)
    lo, hi = speed_range_for(eng.capabilities)
    return min(max(float(speed), lo), hi)


app = FastAPI(title="Supertonic Local TTS")


@app.exception_handler(RequestValidationError)
async def _detect_lang_validation_handler(request: Request, exc: RequestValidationError):
    """Map empty-text validation to 400 for /api/detect-lang etc (Field min_length=1 → 422 → 400)."""
    if request.url.path in ("/api/detect-lang", "/api/segments", "/api/speak"):
        for err in exc.errors():
            loc = err.get("loc", ())
            err_type = err.get("type", "")
            if "text" in loc and ("string_too_short" in err_type or "missing" in err_type):
                return JSONResponse(status_code=400, content={"detail": "text is empty"})
        return JSONResponse(status_code=422, content={"detail": exc.errors()})
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.exception_handler(Exception)
async def _cloud_voice_refusal_handler(request: Request, exc: Exception):
    """A cloud voice that refuses (Gemini live read, a used-up free limit)
    is a 409 with the reason, not a bare 500. Anything else stays a 500."""
    from cloud_quota import QuotaExceeded
    from engines.gemini_tts import GeminiTTSError
    if isinstance(exc, (GeminiTTSError, QuotaExceeded)):
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    return PlainTextResponse("Internal Server Error", status_code=500)


# Supertonic's sessions, locks and DirectML fallback now live in
# `engines/supertonic.py`. These three stay as the app's own names for them:
# `/api/config` and `warm_cpu_engine` ask the app rather than an engine, and
# `tests/test_caps_regression.py` calls `engine()` directly.


def engine():
    """The preferred Supertonic session, loaded on first use."""
    return _supertonic.session()


def cpu_engine():
    """The CPU Supertonic session, loaded on first use."""
    return _supertonic.cpu_session()


def using_gpu() -> bool:
    return _supertonic.using_gpu()


def _atempo_chain(factor: float) -> list[str]:
    """atempo stages for `factor`. One stage handles 0.5x to 2.0x, so bigger
    jumps in either direction are chained."""
    chain, left = [], factor
    while left > 2.0:
        chain.append("atempo=2.0")
        left /= 2.0
    while left < 0.5:
        chain.append("atempo=0.5")
        left /= 0.5
    chain.append(f"atempo={left:.6f}")
    return chain


def _ffmpeg_filter(data: np.ndarray, chain: list[str], rate: int) -> np.ndarray:
    """Run mono float32 PCM through one ffmpeg filter chain and back.

    Raises OSError / CalledProcessError; each caller decides what a failure
    means for its clip.
    """
    import subprocess

    io_args = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    out = subprocess.run(
        [_FFMPEG, "-v", "error", *io_args, "-i", "pipe:0",
         "-filter:a", ",".join(chain), *io_args, "pipe:1"],
        input=np.asarray(data, dtype=np.float32).tobytes(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout
    return np.frombuffer(out, dtype=np.float32)


def _faster(wav: np.ndarray, factor: float, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Change the playback speed without making the voice squeaky.

    ffmpeg's atempo stretches time and leaves the pitch alone. One stage
    handles 0.5x to 2.0x, so bigger jumps in either direction are chained.
    A factor below 1.0 slows down: engines whose own speed control cannot be
    trusted (`capabilities.handles_speed` False) send every speed here, slow
    ones included.
    """
    import subprocess

    data = np.asarray(wav, dtype=np.float32).squeeze()
    try:
        return _ffmpeg_filter(data, _atempo_chain(factor), rate)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Speed change to {factor:.3f}x failed, keeping the "
              f"engine's own pace: {exc}", flush=True)
        return data


def _pitch_shift(wav: np.ndarray, semitones: float, rate: int = SAMPLE_RATE,
                 tempo: float = 1.0):
    """Shift the voice by `semitones` (minus = lower), and speed it up by
    `tempo`, in ONE ffmpeg pass.

    This is a mix's `~-3` / `~+2` tail. Played slower (asetrate) the voice
    drops in pitch and in formants, so it sounds bigger rather than just lower;
    played faster it rises and sounds smaller. atempo then sets the length:
    `tempo / k` both undoes the rate change and applies the router's speed-up,
    so a shifted mix read fast costs one process, not two. The result is
    exactly `round(n / tempo)` samples, which keeps word timings and the
    clip's duration exact. Returns None on any failure: the caller serves the
    clip unshifted (better than silence) but must not cache it under a name
    that promises another pitch.
    """
    import subprocess

    data = np.asarray(wav, dtype=np.float32).squeeze()
    want = int(round(data.size / tempo))
    k = 2.0 ** (float(semitones) / 12.0)
    chain = [f"asetrate={rate * k:.3f}", f"aresample={rate}",
             *_atempo_chain(tempo / k)]
    # The chain is not sample-exact: measured -12..+5 ms on 1-6 s clips, and
    # a shift UP loses it from the END - the last sound of the sentence. So
    # 0.2 s of silence goes in behind the clip for the filters to eat, and the
    # result is cut back to exactly `want`: right length, last sound whole.
    padded = np.concatenate([data, np.zeros(int(rate * 0.2), np.float32)])
    try:
        out = _ffmpeg_filter(padded, chain, rate)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Pitch shift of {semitones:+g} st failed, keeping the "
              f"voice's own pitch: {exc}", flush=True)
        return None
    shifted = out[:want]
    if shifted.size < want:
        shifted = np.concatenate([shifted, np.zeros(want - shifted.size, np.float32)])
    return shifted


TRIM_THRESHOLD = 0.002      # louder than this is unmistakably speech
TRIM_KEEP = 0.05            # seconds of quiet kept at each end
#: Both edges of a clip are detected at a level far below TRIM_THRESHOLD,
#: because a first syllable's attack and a last syllable's decay often sit
#: between the two. Measured on the real voices: Supertonic's soft onsets sit
#: around 0.0005, and its leading silence is stochastic - 66 ms to 534 ms run
#: to run for identical input - so hunting only for 0.002 let the occasional
#: short-lead clip be trimmed to sample 0 and sound as though its first
#: letters were cut, worse at speed once ffmpeg had compressed the lead
#: further. The same quiet-hearing applies at the trailing edge: a soft final
#: sound (like the end of "polish") that sits below 0.002 but above the floor
#: is sustained speech, not silence, and must survive the trim. TRIM_GATE_SAMPLES
#: is how many consecutive above-floor samples count as proof of speech -
#: enough to shrug off a single click of sub-threshold noise, far below a real
#: phoneme.
TRIM_FLOOR = 0.0005
TRIM_GATE_SAMPLES = 20


def _ends_abruptly(wav: np.ndarray, rate: int = SAMPLE_RATE) -> bool:
    """True when a clip's last sound stops dead instead of dying away.

    A finished word decays: the loudest 10 ms in the last 30 ms before the
    final sound is well under the clip's loudest 10 ms. A render cut mid-vowel
    is still near full volume right up to the edge. Measured on Supertonic at
    2.2x: whole clips <= 0.26 (one 1.0x render 0.51), cut clips 0.66-0.87.
    """
    x = np.asarray(wav, dtype=np.float32).squeeze()
    idx = np.nonzero(np.abs(x) > TRIM_THRESHOLD)[0]
    win = max(1, int(rate * 0.010))
    if idx.size == 0 or len(x) < win * 8:
        return False
    end = int(idx[-1]) + 1
    if end < win * 6:
        return False

    def rms(a: int) -> float:
        seg = x[a:a + win]
        return float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0

    peak = max(rms(a) for a in range(0, end - win, win))
    if peak <= 0:
        return False
    tail = max(rms(a) for a in range(max(0, end - 3 * win), end - win + 1, win))
    return tail / peak > 0.5


def trim_silence(wav: np.ndarray, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Cut the dead air the model leaves at both ends of a clip.

    Every clip comes back with roughly half a second of silence before the
    first word and again after the last one. Playing sentences one after
    another turned a 0.1 s setting into more than a second of real gap, so
    the sentence-gap slider could not do its job. A short margin is kept so
    a soft first or last sound is never clipped.

    Both margins are measured the same way: from the first/last sample that
    clears the low floor (TRIM_FLOOR) for TRIM_GATE_SAMPLES samples running
    - or from the first/last unmistakably-loud sample, whichever comes
    first/last - so a soft first syllable is never mistaken for lead-in
    silence and shaved away, and a soft final sound (like the end of
    "polish") is never shaved off after the speed-up pass. Supertonic in
    particular leaves a stochastic amount of quiet before a sentence, and
    without this floor the rare short-lead run came out of the trim starting
    at sample 0, which sounds like the first letters were cut off.
    """
    data = np.asarray(wav, dtype=np.float32).squeeze()
    start, end = _trim_bounds(data, rate)
    return data[start:end]


def trim_with_offset(wav: np.ndarray, rate: int = SAMPLE_RATE
                     ) -> tuple[np.ndarray, int]:
    """`trim_silence` plus the leading-kept offset in samples (todo-9).

    Returns `(trimmed, start)` where `trimmed` is byte-identical to
    `trim_silence(wav, rate)` and `start` is the kept slice's start index
    into the untrimmed clip. `offset_s = start / rate` shifts native or
    aligner times measured on raw audio onto served (trimmed) audio:
    `served_t = raw_t - offset_s`, clamped at 0.
    """
    data = np.asarray(wav, dtype=np.float32).squeeze()
    start, end = _trim_bounds(data, rate)
    return data[start:end], start
def _trim_bounds(data: np.ndarray, rate: int = SAMPLE_RATE) -> tuple[int, int]:
    """`(start, end)` sample indices `trim_silence` would keep.

    Single source for both `trim_silence` (return shape unchanged — the
    tests/test_sample_rates.py + test_openai_api.py monkeypatch targets)
    and `trim_with_offset` (todo-9: the router also needs the leading-kept
    offset in samples, so native/aligner times map onto served audio).
    """
    keep = int(TRIM_KEEP * rate)
    absd = np.abs(data)

    strong = np.flatnonzero(absd > TRIM_THRESHOLD)

    # The lowest believable speech onset: the first run of TRIM_GATE_SAMPLES
    # consecutive samples above the low floor. A lone sub-threshold blip must
    # not be read as speech, but an attack sustained across the gate is.
    onset: int | None = None
    gate = int(TRIM_GATE_SAMPLES)
    if data.size >= gate:
        above = absd > TRIM_FLOOR
        cum = np.concatenate(([0], np.cumsum(above.astype(np.int64))))
        window = cum[gate:] - cum[: data.size - gate + 1]
        hits = np.flatnonzero(window == gate)
        if hits.size:
            onset = int(hits[0])
    if strong.size:
        onset = int(strong[0]) if onset is None else min(onset, int(strong[0]))

    if onset is None:
        return 0, data.size                 # nothing that could be speech

    start = max(0, onset - keep)
    end = data.size
    if strong.size:
        end = min(data.size, int(strong[-1]) + keep + 1)
    # The trailing edge: the last sample above the low floor. Unlike the onset
    # (which needs a sustained attack to reject a lone blip), the tail only
    # needs to find where speech last clears the floor — brief dips below it
    # are part of a decaying final sound, not silence opening a new gate.
    last_above = np.flatnonzero(absd > TRIM_FLOOR)
    if last_above.size:
        end = max(end, min(data.size, int(last_above[-1]) + keep + 1))
    return start, end


PREVIEW = "preview"     # the Quick tab: latency matters more than the GPU
JOB = "job"             # a long-text worker: it waits for the GPU
JOB_CPU = "job-cpu"     # a job's second lane: the CPU engine, never the GPU

# The adapter spells these out itself rather than importing them from the app
# it plugs into, so this is where the two copies are held to each other.
assert (PREVIEW, JOB, JOB_CPU) == (_st.PREVIEW, _st.JOB, _st.JOB_CPU)

# A job's second lane stands down for this long after a preview. Measured: a
# 1500-character segment is ~32s of GPU work and ~62s on the CPU, and an ONNX
# call cannot be handed back once it starts. So the only way to keep previews
# snappy is to stop the lane *starting* a segment while the Quick tab is in
# use. While you audition sentences the job runs GPU-only and previews get the
# CPU engine to themselves; a minute after you stop, the job takes it back and
# runs ~1.5x faster.
PREVIEW_QUIET = 60.0
_last_preview = 0.0


def note_preview() -> None:
    """Record that the Quick tab just asked for audio."""
    global _last_preview
    _last_preview = time.monotonic()


def cpu_lane_open() -> bool:
    """True when no preview has been asked for recently.

    A cache hit counts: it still means the user is auditioning, and the next
    sentence probably will not hit.
    """
    return (time.monotonic() - _last_preview) > PREVIEW_QUIET


# M8: hand the aligner the same lane gate the job lane uses. Injected rather
# than imported, so `aligner.py` keeps knowing nothing about this module —
# the same arrangement `jobs.py` has. Without it a prefetch-lane align took
# only its own `_run_lock` and competed for CPU with preview synthesis.
aligner.cpu_lane_open = cpu_lane_open


def _expressive(eng, style, pace):
    """(style, pace) this engine will really use, else (None, None).

    An engine with no `capabilities.styles` ignores both, and so does the cache
    key: whispering on Kokoro is the same clip as plain on Kokoro. A pace needs
    a style (Libra only knows it as part of one). A name the engine does not
    list is dropped rather than failing a read; the HTTP route has already
    refused it with a 400.
    """
    caps = eng.capabilities
    style = (style or "").strip().lower() or None
    if not caps.styles or style not in caps.styles:
        return None, None
    pace = (pace or "").strip().lower() or None
    return style, (pace if pace in caps.paces else None)


def _spoken_cache_key(text: str, voice: str, lang: str, total_steps: int,
                      speed: float, style: str | None = None,
                      pace: str | None = None):
    """(eng, chosen, fixed_text, rate, key) for the clip `synthesize()` serves.

    Single source of truth for the audio-cache key: `synthesize()` stores
    under this, and `POST /api/timings` looks up under this. The Slovak
    fixup runs above the key on purpose — a clip is stored under the text
    really spoken (softened letters for an engine that reads letters,
    IPA blocks for one that takes phonemes). Raises LookupError on an
    unknown voice (via `engines.resolve`); HTTP callers validate with
    `engine_for` first so that surfaces as a 400.
    """
    eng, chosen = engines.resolve(voice)
    rate = chosen.sample_rate or eng.sample_rate
    if not eng.capabilities.tags:
        # an engine that cannot perform "<laugh>" must never read it aloud
        text = engines.strip_tags(text)
    style, pace = _expressive(eng, style, pace)
    if lang == slovak.LANG and lang not in eng.capabilities.native_g2p:
        text = slovak.engine_fixes(slovak.soften(text), eng.id)
    elif lang == slovak.LANG and lang in eng.capabilities.accepts_ipa:
        text = slovak.to_ipa(text) or text
    key = audio_cache.key_for(text, chosen.id, lang, total_steps, speed,
                              engine=eng.id, version=eng.version,
                              style=style or "", pace=pace or "")
    return eng, chosen, text, rate, key


def _touch_pack(engine_id: str, voice_id: str) -> None:
    """Record that this pack spoke. Never the reason a sentence fails."""
    try:
        packs.touch(packs.pack_id_for(engine_id, voice_id))
    except Exception:
        pass


def synthesize(text: str, voice: str, lang: str, total_steps: int, speed: float,
               role: str = JOB, timings: bool = True, style: str | None = None,
               pace: str | None = None):
    """Speak the text with whichever engine owns `voice`.

    This is the router. It does the parts that are the same whatever engine
    answers — the disk cache, the speed clamp and the ffmpeg pass above it —
    and hands the model call itself to an adapter in `engines/`. Everything
    an engine does differently, Supertonic's two ONNX sessions and its
    DirectML fallback included, is behind that one call.

    A finished clip is cached on disk under every input that shaped it, so
    speaking the same paragraph twice — which the clipboard hotkey does often
    — reads a file back instead of running the model. A hit reports the engine
    name as "cache". The key names the engine and its version, because two
    engines handed the same text and the same voice name do not produce the
    same audio. See `audio_cache` for where it lives and how to turn it off.

    The model is never asked to go faster than its own
    `capabilities.model_speed_limit`. Supertonic makes room for the speech by
    dividing its predicted length by the speed, and past 1.5x the last words
    of a sentence no longer fit and are never spoken at all. Measured: 100% of
    the words up to 1.5x, 97% at 1.8x, 90% at 2.0x. Anything faster than the
    limit is done afterwards with ffmpeg, which keeps every word and leaves
    the pitch alone. Even under the limit the estimator can under-run a short
    sentence and drop its last word, so the router adds headroom: the model is
    asked for `model_speed / (1 + h)` and ffmpeg finishes the speed-up, the
    slider's delivered value unchanged (Supertonic ships h = 0.25, measured
    across all ten voices:
    `docs/evidence/fix-supertonic-trailing-cutoff-20260908/task-1-headroom-choice.md`).

    `role` is passed straight through. What "preview", "job" and "job-cpu"
    cost is the engine's business — for Supertonic it decides which session
    and whether to wait for a lock. `cpu_lane_open()` stays here, because it
    is about this machine's shared CPU rather than about any one engine.

    Returns `(wav, duration, elapsed, backend)`, unchanged, so `jobs.py`,
    `/api/speak` and every test call it exactly as before.
    """
    # Slovak softening, last of all and only for engines that need it. It goes
    # after the Dictionary on purpose - the user's spelling is the final word -
    # and above the cache key, so a clip is stored under the text really spoken.
    # An engine that phonemises through espeak-ng already applies the rule and
    # says so with `native_g2p`; doing it twice would be wrong.
    # An engine that reads phonemes gets told the sounds instead. It is the
    # same knowledge, in the one notation that can hold a hard consonant
    # before `e` - so `danej` is finally right on Piper, and stays wrong on
    # Supertonic because letters cannot say it. `to_ipa` returns None when no
    # word needed correcting, and then the text travels as text.
    # (Key + fixup live in `_spoken_cache_key` — `POST /api/timings` looks
    # the clip up under the same key, so the two must never drift apart.)
    #
    # The cap comes first, ABOVE the key. Without a working ffmpeg there is no
    # atempo pass, so a clip asked for at 3.0x really is the model's 1.5x -
    # and storing it under 3.0x would serve that same slow clip back for ever,
    # outliving the repair that fixed ffmpeg. Every caller is capped at its own
    # decision point as well, so this is the backstop, not the announcement.
    speed = capped_speed(speed, voice)
    eng, chosen, text, rate, key = _spoken_cache_key(
        text, voice, lang, total_steps, speed, *((style, pace) if style else ()))
    style, pace = _expressive(eng, style, pace)
    # only an engine that has styles is handed the keywords, so every other
    # adapter keeps the signature it has always had
    xkw = {"style": style, "pace": pace} if style else {}
    if not text.strip():
        # a piece that was only a sound tag, on an engine that cannot play it
        return (np.zeros(int(0.05 * rate), np.float32), 0.05, 0.0, eng.backend_name())

    # "Last used: never" is what turns "which of these gigabytes can I safely
    # delete" from a guess into a fact, so it is recorded here — above the
    # cache check, because a cache hit still means the user listened to this
    # pack today. `touch` throttles its own writes and never raises.
    # A solo recipe (`af_heart~-3`) is voice A, shifted afterwards, so the
    # model is asked for voice A itself. Every engine can do that; only a
    # blend needs the engine to know the recipe.
    mix_of = getattr(chosen, "mix_of", None)
    model_voice = mix_of.a if mix_of is not None and not mix_of.b else chosen.id
    _touch_pack(eng.id, model_voice)

    t_cache = time.time()
    cached = audio_cache.get(key)
    if cached is not None:
        # Second value: the model returns per-segment durations as an array,
        # so callers already fold it with np.sum(); a plain float of seconds
        # satisfies the same contract. Mono 1-D matches what `_faster` returns
        # above the limit, and every consumer squeezes on arrival anyway.
        return (cached, len(cached) / rate, time.time() - t_cache, "cache")

    # An engine whose own speed control cannot be trusted is asked for 1.0 and
    # ffmpeg does the whole job. Piper is the case: its length_scale is
    # sub-linear, so a slider saying 2x delivered 1.54x. See its adapter.
    caps = eng.capabilities
    model_speed = min(speed, caps.model_speed_limit) if caps.handles_speed else 1.0
    # Headroom: the model's duration estimate under-runs short sentences at
    # speed, so the tail word is dropped. Ask for `model_speed / (1 + h)` -
    # still inside the clamp above, so nothing over the limit is ever asked -
    # and let ffmpeg finish the speed-up. Delivered speed is unchanged; the
    # tail word fits instead of being cut. Measured, h = 0.25, all 10 Supertonic
    # voices whole: docs/evidence/fix-supertonic-trailing-cutoff-20260908/
    # task-1-headroom-choice.md
    asked = (model_speed / (1.0 + caps.model_speed_headroom)
             if model_speed > 1.0 else model_speed)
    extra = speed / asked

    out = None
    kok_rows: list = []
    if (eng.id == "kokoro" and hasattr(eng, "synthesize_timed")
            and timings and _wants_word_rows()):
        # D10 Option C (todo-8): the ONE timed synthesis run yields the
        # served clip AND the word rows. Falls back to plain synthesize()
        # (today's path) when the timed path cannot run; rows then stay
        # absent and that segment degrades seg-only — never a second run.
        #
        # C1 gate (D6 + D9): the timed run is NOT free — it costs a second
        # full phonemize per segment, a per-word phonemize on clitic
        # mismatch, and a rows JSON write. So it runs only when the caller
        # asked for rows (`timings`) AND the user turned accurate mode on.
        # The hotkey lane posts `timings: false` and therefore does ZERO
        # timing work (D9), and fast mode estimates client-side (D7).
        # `timings` defaults True, so every older caller is unchanged.
        timed = eng.synthesize_timed(text, model_voice, lang,
                                     total_steps=total_steps,
                                     speed=asked, role=role)
        if timed is not None:
            out, kok_rows = timed
    if out is None:
        out = eng.synthesize(text, model_voice, lang, total_steps=total_steps,
                             speed=asked, role=role, **xkw)
    wav, dur, elapsed = out.wav, out.duration, out.elapsed

    # A pitch-shifted mix (`A+B@40~-3`, `M2~-3`). The name is in the cache
    # key already; the shift itself happens on the finished clip.
    pitch = getattr(getattr(chosen, "mix_of", None), "pitch", 0.0) or 0.0

    def _finish(o):
        """(wav, duration, elapsed, pitch_ok) for one model output."""
        w, d, el = o.wav, o.duration, o.elapsed
        faster = abs(extra - 1.0) > 0.001
        ok = True
        t0 = time.time()
        if pitch:
            # One ffmpeg pass for pitch AND speed. Exact length, so `d` and any
            # word rows stay exact. On failure the speed is still delivered,
            # and `ok` keeps the unshifted clip out of the cache.
            shifted = _pitch_shift(w, pitch, o.sample_rate, tempo=extra)
            ok = shifted is not None
            if ok:
                w = shifted
            elif faster:
                w = _faster(w, extra, o.sample_rate)
        elif faster:
            w = _faster(w, extra, o.sample_rate)   # no lock held; ffmpeg needs no GPU
        if faster:
            d = d / extra
        el += time.time() - t0
        return w, d, el, ok

    wav, dur, elapsed, pitch_ok = _finish(out)

    # A render can end mid-vowel: the last word is simply not finished. Rare,
    # and invisible to a length check, but the cache made it permanent - the
    # same cut clip was served on every replay. Look at how the clip ends and
    # draw once more if it stops dead; a clip that still stops dead is served
    # but never cached, so the next play gets a fresh draw.
    cacheable = True
    if speed > 1.3 and _ends_abruptly(wav, out.sample_rate):
        retry = eng.synthesize(text, model_voice, lang, total_steps=total_steps,
                               speed=asked, role=role, **xkw)
        rwav, rdur, rel, rok = _finish(retry)
        elapsed += rel + retry.elapsed
        if not _ends_abruptly(rwav, retry.sample_rate):
            out, wav, dur, pitch_ok = retry, rwav, rdur, rok
        else:
            cacheable = False
            print("Clip ends abruptly twice; served, not cached.", flush=True)

    # cache the finished audio, so a hit needs no ffmpeg pass either. A
    # shifted mix whose pitch pass failed is not what its name says: serve,
    # do not cache.
    if cacheable and pitch_ok:
        audio_cache.put(key, wav, out.sample_rate)
    if kok_rows:
        # D10: rows from the timed run are relative to the MODEL output, but
        # the served clip may be the ffmpeg-stretched one. atempo is a uniform
        # stretch, so scaling every span by 1/extra keeps them exact on the
        # served timeline (extra == 1.0 at 1.0-1.5x: verbatim). "g" rides
        # along for fused groups; the row-cache validation allows it.
        if abs(extra - 1.0) > 0.001:
            kok_rows = [{**r, "start": r["start"] / extra,
                         "end": r["end"] / extra} for r in kok_rows]
        _write_timing_rows(key, kok_rows)
    return wav, dur, elapsed, out.backend


def default_engine():
    """The engine to ask when nobody said which voice will speak."""
    return engines.get(engines.default_id())


def rate_for(voice: str) -> int:
    """The sample rate that voice speaks at.

    `jobs.py` writes every part and the joined file at this rate. It matters
    from item 8 onward: Piper is 22050 and Supertonic 44100, and writing one
    at the other's rate is the classic chipmunk bug. Injected into
    `JobManager` the same way `synth` is, so `jobs.py` still never imports
    this module.
    """
    eng, chosen = engines.resolve(voice)
    return chosen.sample_rate or eng.sample_rate


def engine_for(voice: str):
    """The engine that owns `voice`, as an HTTP error rather than a LookupError.

    Two different failures, two different answers:

    - **409** when a pack would give you this voice and that pack is gone.
      The body carries `pack`, `pack_label` and `bytes`, so the page can offer
      the download instead of showing a dead end. This is the case a removal
      creates on purpose: settings are never rewritten by a removal, so the
      user's saved pick outlives the files and has to come back to life when
      the pack does.
    - **400** when nothing claims the name at all - a typo is not a download.
    """
    try:
        return engines.resolve(voice)[0]
    except LookupError as exc:
        pack = packs.pack_for_voice(voice, _pack_list())
        if pack is not None and pack.state != packs.INSTALLED:
            raise HTTPException(409, {
                "error": f"{voice} is not installed",
                "voice": voice,
                "pack": pack.id,
                "pack_label": pack.label,
                "bytes": pack.bytes_total,
                "state": pack.state,
            }) from exc
        raise HTTPException(400, str(exc)) from exc


def clean_text(text: str, eng=None) -> tuple[str, list[str]]:
    """Drop characters the engine that will speak cannot say, e.g. emoji.

    Supertonic raises on anything it does not know, which turned a pasted
    emoji into a 500 error. Its own checker already decomposes accents, so
    Slovak letters, curly quotes and tabs all pass — only real strays are
    reported, and those are the ones removed here.

    `eng` is the engine that will actually speak, because engines disagree
    about what is sayable: one that phonemises through espeak-ng silently
    drops what it does not know and answers "all fine", making this step a
    no-op for it. None means the default engine — which is the right answer
    for the pronunciation editor and for respelling's own re-check, since
    neither knows which voice a word will one day be read in.
    """
    ok, unsupported = (eng or default_engine()).validate_text(text)
    if ok:
        return text, []
    bad = set(unsupported)
    cleaned = "".join(c for c in text if c not in bad)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)      # close the gaps left behind
    return cleaned.strip(), sorted(bad)


def respell(text: str, lang: str = "sk", bypass: bool = False,
            verify: bool = True) -> tuple[str, bool, int]:
    """Swap words from the pronunciation list. Returns text, applied, count.

    Order matters: `clean_text` has already run, so the model checker never
    saw the replacement strings. Save-time validation in POST
    /api/pronunciation is the real guard; here we only re-run the checker
    and log if it would have dropped something, because failing a synthesis
    over a bad dictionary row would be worse than saying it slightly wrong.

    Long jobs pass `verify=False`: their text can be two million characters
    and every segment goes through `clean_text` on its own anyway.
    """
    if bypass:
        return text, False, 0

    out, hits = apply_respelling_detailed(text, lang)
    if hits and verify:
        checked, dropped = clean_text(out)
        if dropped:
            print(f"[respelling] replacement holds characters the model cannot "
                  f"say: {''.join(dropped)!r} - using the cleaned form")
            out = checked
    return out, True, hits


def _respell_per_language(text: str, doc_lang: str, bypass: bool,
                           verify: bool = True) -> tuple[str, bool, int]:
    """Respell each part of a mixed document in its own language.

    A single whole-document `respell()` call under `doc_lang` misses every
    Dictionary entry written in the *other* language: an English-dominant
    document currently applies none of a user's Slovak entries, because
    `compile_pattern` only ever loads one language's rows. This splits the
    text into rough spans first, so a Slovak sentence sitting inside an
    English document still gets its Slovak entries.

    The split is deliberately rough (`split_spans`) rather than the real
    sentence split: a wrong cut costs nothing, because both halves of a
    wrongly-split abbreviation belong to the same language either way, and
    the pieces are glued back together below. The split that actually has to
    land correctly - the one after respelling, so a boundary can never fall
    inside a word being swapped - still happens once, afterwards, unchanged.
    """
    if bypass:
        return respell(text, doc_lang, bypass, verify=verify)

    spans = split_spans(text)
    texty = [s for s in spans if s.strip()]
    if len(texty) <= 1:
        return respell(text, doc_lang, bypass, verify=verify)

    langs = detect_lang_runs(texty, default=doc_lang)
    if len(set(langs)) <= 1:
        return respell(text, doc_lang, bypass, verify=verify)

    lang_iter = iter(langs)
    out_parts: list[str] = []
    applied = False
    hits = 0
    for span in spans:
        if not span.strip():
            out_parts.append(span)
            continue
        piece, piece_applied, piece_hits = respell(span, next(lang_iter), bypass, verify=verify)
        out_parts.append(piece)
        applied = applied or piece_applied
        hits += piece_hits
    return "".join(out_parts), applied, hits


def _wants_bypass(request: Request | None, flag: bool = False) -> bool:
    """`?bypass_respelling=1`, an `X-Bypass-Respelling` header, or a JSON field.

    Anything we do not recognise counts as off, so a typo cannot silently
    turn respelling off.
    """
    if flag:
        return True
    if request is None:
        return False
    truthy = {"1", "true", "yes", "on"}
    if str(request.query_params.get("bypass_respelling", "")).lower() in truthy:
        return True
    return str(request.headers.get("X-Bypass-Respelling", "")).lower() in truthy


def _wants_stream(request: Request | None, flag: bool = False) -> bool:
    """`?stream=1`, an `X-Stream` header, or a JSON field turns on chunked audio.

    Same shape as `_wants_bypass`: streaming is opt-in, so anything we do not
    recognise counts as off.
    """
    if flag:
        return True
    if request is None:
        return False
    truthy = {"1", "true", "yes", "on"}
    if str(request.query_params.get("stream", "")).lower() in truthy:
        return True
    return str(request.headers.get("X-Stream", "")).lower() in truthy


def _resolve_stream_format(request: Request | None, fmt: str) -> str:
    """`?format=mp3`, an `X-Stream-Format` header, or the JSON field - "wav" wins by default."""
    value = fmt
    if request is not None:
        qp = request.query_params.get("format")
        if qp:
            value = qp
        else:
            hdr = request.headers.get("X-Stream-Format")
            if hdr:
                value = hdr
    value = str(value).strip().lower()
    if value not in ("wav", "mp3"):
        raise HTTPException(400, f"unknown stream format: {value}")
    return value


# --------------------------------------------------------------------------
# playback segments - short pieces so the first sound comes fast
# --------------------------------------------------------------------------

PLAY_SEGMENT_MIN = 60    # a piece shorter than this is glued to the one before
PLAY_SEGMENT_MAX = 280   # stay under the library's own 300-char auto-split


# How long to wait after a piece, as a multiple of the sentence-gap slider.
# The slider still sets the unit; layout only says how many units.
PAUSE_SENTENCE = 1.0
PAUSE_LINE = 1.6         # a line break
PAUSE_PARAGRAPH = 2.5    # a blank line
PAUSE_HEADING = 3.5      # a heading — the longest wait

_PAUSE_FOR_NEWLINES = {0: PAUSE_SENTENCE, 1: PAUSE_LINE, 2: PAUSE_PARAGRAPH}


def split_for_playback(text: str, min_chars: int = PLAY_SEGMENT_MIN,
                       max_chars: int = PLAY_SEGMENT_MAX) -> list[str]:
    """The pieces only, for the callers that never needed the pauses."""
    return split_with_pauses(text, min_chars, max_chars)[0]


def play_ramp_for(voice: str | None) -> dict:
    """Segment-size hints of the engine that will speak `voice`, as keyword
    arguments for `split_with_pauses`. An engine that is slow enough for the
    first piece to matter sets `play_first_chars` (size of piece 0) and
    `play_growth` (each later piece may be that much longer, up to the usual
    maximum), so the first sound starts fast and each next piece is made while
    the one before it plays. No hint, an unknown or empty voice: no change."""
    if not voice:
        return {}
    try:
        eng = engines.resolve(voice)[0]
    except LookupError:
        return {}
    first = int(getattr(eng, "play_first_chars", 0) or 0)
    if first <= 0:
        return {}
    ramp = {"first_chars": first,
            "growth": float(getattr(eng, "play_growth", 1.0) or 1.0)}
    top = int(getattr(eng, "play_segment_chars", 0) or 0)
    if top > 0:
        ramp["max_chars"] = min(top, PLAY_SEGMENT_MAX)
    return ramp


def split_with_pauses(text: str, min_chars: int = PLAY_SEGMENT_MIN,
                      max_chars: int = PLAY_SEGMENT_MAX,
                      first_chars: int | None = None, growth: float = 1.0
                      ) -> tuple[list[str], list[float]]:
    """Cut text into short pieces that can be spoken one after another.

    Short pieces are the whole point: the first one is synthesized in about a
    second, so sound starts while the rest is still rendering. Pieces stay
    under the library's internal 300-char chunk size, so each one is a single
    engine call with no hidden split inside it.

    Sentence ends drive the cut. A stray fragment ("Ano.") is glued to the
    piece before it so playback does not stutter, but never across a line or
    paragraph break.

    The second list is how long to wait after each piece, as a multiple of
    the gap slider. Every sentence gets 1.0; the last sentence of a line, a
    paragraph or a heading gets more, because the run of newlines after it
    said so. See ``structure.py``.

    `first_chars` / `growth` (see `play_ramp_for`) shrink the early pieces:
    piece n may hold at most first_chars * growth**n characters.
    """
    out: list[str] = []
    pauses: list[float] = []

    def limit(n: int) -> int:
        if not first_chars:
            return max_chars
        return min(max_chars, max(1, int(first_chars * growth ** n)))

    for block, newlines in blocks(text):
        first = len(out)                       # nothing before this belongs here

        for sentence in split_sentences(block):
            while len(sentence) > limit(len(out)):   # one sentence longer than a piece
                cut = _cut_point(sentence, limit(len(out)))
                out.append(sentence[:cut].strip())
                pauses.append(PAUSE_SENTENCE)
                sentence = sentence[cut:].strip()
            if not sentence:
                continue
            if (len(out) > first and len(out[-1]) < min_chars
                    and len(out[-1]) + len(sentence) + 1 <= limit(len(out) - 1)):
                out[-1] = f"{out[-1]} {sentence}"
            else:
                out.append(sentence)
                pauses.append(PAUSE_SENTENCE)

        if len(out) > first:                   # the block's own pause, at its end
            pauses[-1] = _PAUSE_FOR_NEWLINES.get(newlines, PAUSE_HEADING)

    keep = [i for i, p in enumerate(out) if re.search(r"[^\W_]", p, re.UNICODE)]
    return [out[i] for i in keep], [pauses[i] for i in keep]


class SegmentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)
    lang: str = "sk"
    bypass_respelling: bool = False
    # C5 additive contract (todo-5): optional full voice name + window offset.
    # Absent = current default-engine path, byte-identical. `voice` must be a
    # FULL engine:voice name (e.g. supertonic:F1), never a bare engine id:
    # a colon-less name is parsed as a *voice* id (engines/__init__.py:142-146)
    # and engine_for turns the miss into HTTP 400. `start_seg` windows the
    # N=10 timings scope; segments outside [start_seg, start_seg+N) get [].
    voice: str | None = None
    start_seg: int = Field(default=0, ge=0)
    # D9 zero-waste hotkey timing (todo-11): additive opt-out. Absent/True =
    # today's behavior, byte-identical. False = skip every timing backend
    # (no verdict read, no model load, no tokenization) and serve all-[].
    # The hotkey Reader always posts False (no timing UI in any mode); the
    # page posts isAccurateTiming() (False in fast, True in accurate).
    timings: bool = True


# Todo-10 Piper path: aligner-only word times + latency acceptance.
#
# Piper's shipped ONNX exposes no word timings (engines/piper.py:246
# `phonemise` is IPA-text only, not timing — accepted finding D2), so word
# times come ONLY from the todo-3 default aligner. The adapter is never
# patched and no espeak-timing hacks are added.
#
# ALIGNMENT RUNS ON POST-FFMPEG AUDIO: Piper declares
# `handles_speed=False` (engines/piper.py:145; engines/base.py:144-184), so
# the router asks the model for 1.0 and does the whole speed job with
# ffmpeg (`synthesize()` router above: `model_speed = 1.0`, `extra` via
# `_faster`). The aligner therefore runs on the FINAL cached clip —
# `len(wav)/rate` after `_faster` — never on the pre-stretch model output.
# At 3.0x the clip the ear hears is the clip the aligner saw, so highlight
# stays glued after the stretch.
PIPER_ALIGN_P50_BUDGET_MS = 400.0   # todo-3 spike budget (clean+noise gate)
PIPER_ALIGN_WORST_CASE_S = 30.0     # longest segment promised within budget
PIPER_ALIGN_CHUNK_S = 2.5           # prefetch-friendly chunk: worst-case
# segments align chunk-wise, so the per-utterance bound is per-chunk cost
# (CHUNK_S audio ≈ P50_BUDGET_MS/10 of aligner work) × chunk count, and
# every chunk — worst case included — stays within budget.

#: Runtime data, beside clipboard.json — NOT under `tests/`. It used to live in
#: `tests/fixtures/`, which meant any install or package shipped without the
#: test tree silently degraded EVERY voice to segment-only, reported as one
#: stdout line nobody reads. Product behaviour must not depend on `tests/`.
TIMING_DECISION_PATH = Path(__file__).resolve().parent / "timing_decision.json"
#: The old location, read once as a fallback for one release so a working tree
#: that still carries the fixture keeps its verdict. Delete after that.
TIMING_DECISION_LEGACY_PATH = (
    Path(__file__).resolve().parent / "tests" / "fixtures" / "timing_decision.json"
)


def _piper_aligner_verdict() -> dict:
    """The todo-3 `aligner_choice` verdict.

    Read order: the runtime file, then the legacy `tests/fixtures/` copy.

    With NEITHER present the answer depends on the model, not on the file: a
    machine whose aligner weights are installed and pass `is_ready()` gets GO,
    because the verdict file records a decision already made — its absence is
    a packaging accident, not a NO-GO decision. Without the weights there is
    nothing to run, so NO-GO stands and the caller serves segment-only
    timings [] (never a 500) and playback continues.
    """
    for path in (TIMING_DECISION_PATH, TIMING_DECISION_LEGACY_PATH):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        choice = raw.get("aligner_choice", {})
        if isinstance(choice, dict) and choice.get("verdict"):
            return choice
    if aligner.is_ready():
        return {"aligner": "mms-300m-1130-forced-aligner",
                "model": aligner.MODEL_FILE, "verdict": "GO",
                "reason": "no timing_decision.json; aligner weights present "
                          "and is_ready() — verdict defaults to GO"}
    return {"aligner": "none", "model": "none", "verdict": "NO-GO",
            "reason": "timing_decision.json unreadable and aligner weights "
                      "absent"}


class _AlignerUnavailable(RuntimeError):
    """Aligner backend unavailable — callers degrade to segment-only []."""


def _run_piper_aligner_backend(wav, sample_rate: int, tokens: list[str],
                               role: str = JOB) -> list:
    """Invoke the todo-3 default aligner on post-ffmpeg audio. Full path.

    The one call site when the aligner exists (plan todo 4): `wav` is the
    FINAL cached clip (post-`_faster`), so the aligner's spans are already
    served-relative and map 1:1 onto `tokens` in the locked row shape
    `[{w, start, end}]` — the caller serves this list verbatim per segment.
    Raises _AlignerUnavailable on any degrade-worthy condition (no audio,
    span/token count mismatch, weights missing, session failure); the
    caller catches it and degrades to segment-only [].
    """
    if wav is None or not sample_rate:
        raise _AlignerUnavailable(
            "ALIGNER-UNAVAILABLE: no post-ffmpeg audio to align")
    spans = aligner.align(wav, sample_rate, tokens, role=role)
    if spans and len(spans) != len(tokens):
        # A positional map with missing/extra entries would light the wrong
        # word. Degrade, never guess.
        raise _AlignerUnavailable(
            f"ALIGNER-UNAVAILABLE: {len(spans)} spans for {len(tokens)} "
            "tokens — count mismatch")
    return [{"w": tok, "start": round(float(s), 3),
             "end": round(float(e), 3)}
            for tok, (s, e) in zip(tokens, spans)]


def _piper_spoken_tokens(text: str) -> list[str]:
    """Spoken-token stream the aligner maps against (single-token codes).

    9-digit+ runs/codes are normalize passthrough (digits stay digits, see
    normalize.py: codes, long runs, COVID19/A4 stay verbatim), so the
    aligner must see each run as ONE token — no per-digit drift. `\\w+`
    keeps a digit run whole, which this asserts.
    """
    toks = _word_tokens(text)
    for t in toks:
        if t.isdigit() and len(t) > 9:
            assert re.fullmatch(r"\w+", t), t  # one token, never split
    return toks


def _piper_word_timings(text: str, wav=None, sample_rate: int = 0,
                        duration: float = 0.0, role: str = JOB) -> list:
    """Word timings for one Piper segment, or [] on the NO-GO degrade path.

    ALIGNMENT RUNS ON POST-FFMPEG AUDIO (asserted): when `wav` is given it
    MUST be the final clip after the router's `_faster` pass — speed came
    from ffmpeg (`handles_speed=False`, engines/base.py:144-184), timings
    come from the aligner on that final audio. The duration/shape check
    below enforces it: `duration == len(wav)/rate` within 3%.

    Todo-3 verdict NO-GO (timing_decision.json): logs a warning and returns
    [] — segment-only degrade, playback continues, `timings: []` gate
    vacated by owner (Cycle-6). MUST NOT claim hit_rate >= 0.95 on this
    path. GO verdict (todo-4 flip, backend wired): tokenizes (9-digit+
    single-token), asserts worst-case long-segment cost within budget, then
    calls the aligner on the post-ffmpeg audio; with `wav=None` (e.g. the
    /api/segments prefetch path) the backend raises _AlignerUnavailable and
    this degrades to [].
    """
    verdict = _piper_aligner_verdict()
    if verdict.get("verdict") != "GO":
        print(f"[piper-timing] aligner {verdict.get('aligner', 'none')}: "
              f"{verdict.get('reason', 'NO-GO')} — segment-only degrade, "
              "timings []", flush=True)
        return []  # LIVE PATH on todo-3 NO-GO
    tokens = _piper_spoken_tokens(text)
    # m3: two asserts used to sit here and both were vacuous.
    #   1. `abs(rendered - duration) <= 3%` — /api/timings computes `duration`
    #      as `len(wav)/rate` from the SAME wav it passes in, so both sides
    #      were the same arithmetic and could never disagree. It looked like a
    #      post-ffmpeg check and proved nothing.
    #   2. `chunk_ms <= PIPER_ALIGN_P50_BUDGET_MS` — chunk_ms is that same
    #      budget scaled by CHUNK_S / WORST_CASE_S, two module constants with
    #      CHUNK_S < WORST_CASE_S. It compared a constant with itself.
    # Both are deleted rather than fixed: neither had a failure mode to catch.
    try:
        return _run_piper_aligner_backend(wav, sample_rate, tokens, role)
    except _AlignerUnavailable as exc:
        print(f"[piper-timing] {exc} — segment-only degrade, timings []",
              flush=True)
        return []


# Todo-9 Supertonic path: router-measured chunk durations + aligner word
# times, SK coverage.
#
# D5 measured-only: every second below is `len(samples)/sample_rate`
# post-`trim_silence`, pre-gap — never model-internal duration sums from
# `_synthesize_pieces` (supertonic.py:386) and never measured in the adapter
# pre-trim (Cycle-4: trim runs in the router after `synthesize()` returns,
# so the adapter cannot see trimmed audio). The adapter contributes only
# the per-piece boundary map (`Synth.piece_samples`, sample space).
NATIVE_DIVISOR = 600.0  # todo-2 measured join divisor (never the plan's 80);
# any native per-token duration math divides by this.


def _supertonic_spoken_tokens(text: str, lang: str, voice: str) -> list[str]:
    """Post-fixup spoken tokens the timings must follow (SK diacritic path).

    Mirrors the router `synthesize()` SK branch: for `sk` on an engine
    without `native_g2p` (Supertonic reads letters), `slovak.soften`
    rewrites the text last of all, so word times keyed on pre-fixup text
    would point at words the ear never hears. Tokens come from the fixed
    text; other languages pass through unchanged.
    """
    fixed = text
    if lang == slovak.LANG:
        try:
            eng = engine_for(voice)
        except HTTPException:
            eng = None
        if eng is not None and lang not in eng.capabilities.native_g2p:
            fixed = slovak.engine_fixes(slovak.soften(text), eng.id)
    return _word_tokens(fixed)


def _measured_chunks(wav: np.ndarray, piece_samples: tuple[int, ...] | None,
                     rate: int) -> tuple[tuple[float, ...], float]:
    """Per-piece post-trim seconds + the ONE served segment anchor.

    Slices the joined clip via `piece_samples`, trims each piece with
    `trim_with_offset`, measures `len(trimmed)/rate` per piece
    (`chunk_seconds`, proportional weights only — Cycle-5), and measures
    the served anchor as `len(trim_silence(full))/rate` (Cycle-3 fan-out:
    adapter emits N floats, the router serves 1 anchor). Joint silence is
    trimmed once around the whole clip, not per piece, so the anchor and
    the per-piece sum agree only within tolerance (Cycle-6) — enforced by
    `_provenance_ok`, not assumed here. Empty/None map degrades to a
    single chunk spanning the whole clip.
    """
    import numpy as _np
    data = _np.asarray(wav, dtype=_np.float32).squeeze()
    anchor = len(trim_silence(data, rate)) / rate if rate else 0.0
    if not piece_samples:
        return ((anchor,) if anchor else (), anchor)
    chunks: list[float] = []
    pairs = list(zip(piece_samples[::2], piece_samples[1::2]))
    for start, end in pairs:
        piece = data[max(0, start):min(data.size, end)]
        trimmed, _ = trim_with_offset(piece, rate)
        chunks.append(len(trimmed) / rate if rate else 0.0)
    return tuple(chunks), anchor


def _provenance_ok(chunk_seconds: tuple[float, ...], anchor: float,
                   tol: float = 0.03) -> bool:
    """Post-trim per-piece sum == served anchor within `tol` (default 3%)."""
    if anchor <= 0:
        return not chunk_seconds or sum(chunk_seconds) <= 0
    return abs(sum(chunk_seconds) - anchor) <= tol * anchor


def _shift_native_to_served(pred_dur, offset_s: float,
                            divisor: float = NATIVE_DIVISOR) -> list[tuple[float, float]]:
    """Native per-token durations (counts) -> served-timeline (start, end).

    Divides by the measured join divisor (600, never 80) and shifts by the
    leading-kept offset (`served = raw - offset`, clamped at 0), so times
    measured on raw audio land on the trimmed clip the ear hears.
    """
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    for count in pred_dur:
        raw_start = cursor / divisor
        cursor += float(count)
        raw_end = cursor / divisor
        spans.append((max(0.0, raw_start - offset_s),
                      max(0.0, raw_end - offset_s)))
    return spans


def _run_supertonic_aligner_backend(wav, sample_rate: int,
                                    tokens: list[str],
                                    role: str = JOB) -> list:
    """Invoke the todo-3 default aligner on served (trimmed) audio. Full path.

    The one call site when the aligner exists (plan todo 4): the caller
    hands in the post-`trim_with_offset` clip, so the returned spans are
    served-relative raw `(start, end)` tuples — the caller owns the
    token/row mapping, the count-mismatch gate, and the anchor-coverage
    assertions around this call (they are the contract, untouched). Raises
    _AlignerUnavailable on no audio / missing weights; the caller degrades
    to segment-only [].
    """
    if wav is None or not sample_rate:
        raise _AlignerUnavailable(
            "ALIGNER-UNAVAILABLE: no served audio to align")
    return aligner.align(wav, sample_rate, tokens, role=role)


def _supertonic_word_timings(text: str, voice: str, lang: str, wav=None,
                             sample_rate: int = 0,
                             piece_samples: tuple | None = None,
                             role: str = JOB) -> list:
    """Word timings for one Supertonic segment, or [] on NO-GO degrade.

    Full path (aligner GO): per-piece post-trim `chunk_seconds` measured
    via the boundary map, anchor pre-summed with `sum(pieces)` to ONE
    served reference, provenance asserted within 3%, post-fixup SK tokens
    aligned on the final trimmed audio, proportional attribution by chunk
    weights (Cycle-5), native times shifted by the leading-kept offset.

    Todo-3 verdict NO-GO (timing_decision.json): logs a warning and returns
    [] — segment-only degrade, playback continues, `timings: []` gate
    vacated by owner (Cycle-6). MUST NOT claim hit_rate >= 0.95 on this
    path. GO verdict (todo-4 flip, backend wired): the audioless
    /api/segments call (wav=None) still degrades to [] below; callers with
    real audio reach the aligned full path.
    """
    verdict = _piper_aligner_verdict()  # shared todo-3 file, own key
    if verdict.get("verdict") != "GO":
        print(f"[supertonic-timing] aligner {verdict.get('aligner', 'none')}: "
              f"{verdict.get('reason', 'NO-GO')} — segment-only degrade, "
              "timings []", flush=True)
        return []  # LIVE PATH on todo-3 NO-GO
    tokens = _supertonic_spoken_tokens(text, lang, voice)
    # D5: align on the SOFTENED tokens (what the ear hears) but serve the
    # PLAIN ones (what the display shows, what `segWordMap` matches). The
    # two lists are positionally parallel by construction (`slovak.soften`
    # rewrites letters, never splits/joins words) — asserted, not assumed.
    plain_tokens = _word_tokens(text)
    if len(plain_tokens) != len(tokens):
        # Softening changed the word count: a positional map would light
        # the wrong word. Degrade, never estimate.
        print("[supertonic-timing] spoken/plain token count mismatch "
              "(%d soft vs %d plain) — segment-only degrade, timings []"
              % (len(tokens), len(plain_tokens)), flush=True)
        return []
    if wav is None or not sample_rate:
        print("[supertonic-timing] aligner GO but no audio to align — "
              "segment-only degrade, timings []", flush=True)
        return []
    import numpy as _np
    data = _np.asarray(wav, dtype=_np.float32).squeeze()
    # Backend aligns the TRIMMED clip, so its spans are already
    # served-relative (the leading-kept shift is applied by trimming, not
    # by arithmetic; `_shift_native_to_served` covers native-array callers).
    trimmed, _start = trim_with_offset(data, sample_rate)
    chunk_seconds, anchor = _measured_chunks(data, piece_samples,
                                             sample_rate)
    # NOT an assert. `python -O` deletes asserts, and this one is control
    # flow on a production path: with it gone, unvalidated rows are served.
    # post-trim sum == anchor within 3%
    if not _provenance_ok(chunk_seconds, anchor):
        print("[supertonic-timing] chunk provenance off the served anchor "
              "(%r vs %.3f) — segment-only degrade, timings []"
              % (chunk_seconds, anchor), flush=True)
        return []
    try:
        spans = _run_supertonic_aligner_backend(trimmed, sample_rate,
                                                tokens, role)
    except _AlignerUnavailable as exc:
        print(f"[supertonic-timing] {exc} — segment-only degrade, "
              "timings []", flush=True)
        return []
    if not spans:  # backend produced nothing: degrade, never guess
        return []
    if len(spans) != len(tokens) or len(spans) != len(plain_tokens):
        # Count mismatch: serving a positional map with missing or extra
        # entries would light the wrong word. Degrade, never estimate.
        print("[supertonic-timing] aligner returned %d spans for %d "
              "tokens — segment-only degrade, timings []"
              % (len(spans), len(tokens)), flush=True)
        return []
    out = [{"w": tok, "start": round(float(s), 3), "end": round(float(e), 3)}
           for tok, (s, e) in zip(plain_tokens, spans)]
    # Served times stay inside the single anchor the router serves, and
    # cover it: the aligner timed the whole served clip, not a fragment.
    # Calibrated 2026-09-11 (todo-8 e2e, 12 real Supertonic SK segments):
    # head 0.06-0.20 (kept-quiet 50 ms + onset ramp absorbed into the first
    # word), tail 0.22-0.46 (final-vowel decay + reverb tail above the trim
    # floor — non-speech the highlight must NOT light, so it stays uncovered
    # by design; verified by 50 ms-bin RMS profile on seg0: speech to ~3.43,
    # floor-level tail after). The old single |covered - anchor| budget could
    # not hold both edges; the split keeps the same net with the same fail
    # direction (degrade to seg-only): a dropped first/last word still trips
    # its edge, and interior collapse is caught by the count + letter_hit
    # gates (Viterbi tiles every frame; squeezed words starve letter_hit).
    if out:
        # HARD bound, so it degrades: a row that ends past the served clip
        # would light a word after the audio stopped. Explicit `if`, never an
        # assert — `python -O` would delete it and serve the bad rows.
        if out[-1]["end"] > anchor + 0.08:
            print("[supertonic-timing] last row ends %.3f past the served "
                  "anchor %.3f — segment-only degrade, timings []"
                  % (out[-1]["end"], anchor), flush=True)
            return []
        # SOFT bound, so it only warns. The 0.30/0.60 budget was calibrated
        # on 12 SK segments that all open promptly; a segment that genuinely
        # opens on a long pause has a large head through no fault of the
        # aligner, and killing its rows for that is worse than reading them.
        # Correctness is already held by the hard bound above plus the token
        # count and letter-hit gates. Widen or re-tighten this only with new
        # measured evidence.
        head = out[0]["start"]
        tail = anchor - out[-1]["end"]
        if head > 0.30 or tail > 0.60:
            print("[supertonic-timing] wide edges (head %.3f, tail %.3f, "
                  "anchor %.3f) — rows still served, see the soft-bound note"
                  % (head, tail, anchor), flush=True)
    return out


# C5 timings window (Scope C5 cap): at most N=10 segments carry word timings
# per /api/segments call; playback re-POSTs with start_seg=k to slide it.
TIMINGS_WINDOW_N = 10


def _segment_timings(parts: list[str], voice: str | None,
                     start_seg: int, langs: list[str] | None = None,
                     timings: bool = True) -> list:
    """Word timings parallel to `parts`, or the empty-fallback.

    Locked shape: [[{"w": str, "start": float-s, "end": float-s}, ...], ...]
    in spoken-token space (`w` = post-normalize+respell+SK-fixup tokens sent
    to synthesize; join key = positional index into that token stream).
    Unavailable segments contribute []; a fully unavailable response carries
    "timings": [] and old clients render segment highlight only.

    Todo-4 verdict GO: the aligner backend is wired, but segments still
    degrade to [] whenever no audio is available for them (NO-GO verdict,
    OFFLINE, cache miss, count mismatch, low confidence) — never estimate.
    The voice/start_seg plumbing is enforced (400 on bad voice, windowing
    shape) and todos 6/9/10 fill the per-segment lists from real audio:
    never reuse timings across voices (pinning is
    EXACT string equality — supertonic:F1 != supertonic:M1 → re-align or
    seg-only), never estimate guessed-word times (segment-only degrade).

    Todo-10 Piper wire: a piper voice routes each in-window part through
    `_piper_word_timings` (aligner-only, post-ffmpeg audio). On the LIVE
    NO-GO verdict that helper returns [] per part, so the served value is
    unchanged today; when an aligner exists the same call site fills the
    per-segment lists without touching this function again.

    Todo-9 Supertonic wire: a supertonic voice routes each in-window part
    through `_supertonic_word_timings` (router-measured chunks + aligner on
    served audio, post-fixup SK tokens). On the LIVE NO-GO verdict that
    helper returns [] per part with no synthesis cost (the verdict check
    runs before any audio exists); `langs` (parallel to `parts`, from the
    endpoint's per-segment detection) picks the token fixup per part.

    Kokoro wire (D10 Option C, todo-8): a kokoro voice serves EN rows from
    the ONE timed synthesis run, cached beside the clip when /api/speak (or
    a job) synthesized it — served here with ZERO inference. No cached rows
    (never spoken, settings drift, partition refused) degrades to [] with no
    warning needed; the old inline `word_timings` second-synthesis path is
    retired, so this branch never runs the model. Non-EN parts stay seg-only
    by design; any failure degrades to [] with a warning and never raises.
    """
    if voice is not None:
        # Pinning granularity: FULL engine:voice, exact-string match.
        if ":" not in voice:
            raise HTTPException(
                400, "voice must be a full engine:voice name "
                      f"(e.g. supertonic:F1), got {voice!r}")
        engine_for(voice)  # 400 on unknown engine or voice
    if timings is False or not read_settings().get("word_highlight", True):
        # D9 zero-waste short-circuit (todo-11): the hotkey Reader and fast
        # mode never render words, so no timing backend is ever touched — no
        # verdict read, no model load, no tokenization, no timing print.
        # `word_highlight` is the same gate from the settings side, so a
        # caller that asks for rows while the reader turned the highlight off
        # still costs nothing.
        return [[] for _ in parts]
    start = max(0, start_seg)
    if voice is not None and voice.split(":")[0] in ("piper", "supertonic"):
        # M7: THIS ENDPOINT HAS NO AUDIO, and both aligner helpers need it.
        # Walking the window called them anyway, so every windowed part paid a
        # verdict read, a `_supertonic_spoken_tokens` (which calls
        # `slovak.soften`) and a `_word_tokens` before hitting the guaranteed
        # `return []` — 10 wasted calls and 10 log lines on the path to first
        # sound. The answer cannot be anything but [], so say so directly.
        # The prefetch lane (/api/timings) is where these voices get rows: it
        # has the finished clip and calls the same helpers WITH audio.
        per_seg = [[] for _ in parts]
    elif voice is not None and voice.split(":")[0] == "kokoro":
        # D10 serve (zero inference): the timed synthesis run already stored
        # this part's rows beside its clip; serve them from the row cache.
        # The key uses the persisted slider settings — the same values the
        # page synthesizes with — so a settings drift just misses into []
        # and the prefetch lane (/api/timings) fills the rows after the blob
        # lands. engine_for validated the voice above; _spoken_cache_key
        # still cannot raise past this point, but the branch never raises.
        langs = langs or ["sk"] * len(parts)  # SegmentRequest.lang default
        # m6: ONE read. This used to call read_settings() twice, which is
        # two file reads under the settings lock on every /api/segments call.
        _settings = read_settings()
        try:
            steps = int(_settings.get("total_steps", 8))
        except (ValueError, TypeError):
            steps = 8
        try:
            spd = float(_settings.get("speed", 1.0))
        except (ValueError, TypeError):
            spd = 1.0
        per_seg = [[] for _ in parts]
        for i, part in enumerate(parts):
            if i < start or i >= start + TIMINGS_WINDOW_N:
                continue  # outside the window stays []
            seg_lang = langs[i] if i < len(langs) else "sk"
            if seg_lang != "en":
                continue  # SK seg-only by design (native is EN-only)
            try:
                _, _, _, _, key = _spoken_cache_key(
                    part, voice, seg_lang, steps, spd)
            except Exception as exc:
                print(f"kokoro timings fallback (cache key failed: "
                      f"{type(exc).__name__}: {exc} -> seg-only)",
                      flush=True)
                continue
            rows = _read_timing_rows(key)
            if rows:
                per_seg[i] = rows
    else:
        per_seg: list[list] = [[] for _ in parts]  # NO-GO: aligner unavailable
    if all(len(t) == 0 for t in per_seg):
        return []
    windowed: list[list] = []
    for i, t in enumerate(per_seg):
        if i < start or i >= start + TIMINGS_WINDOW_N:
            windowed.append([])
        else:
            windowed.append(t)
    return windowed


def _word_tokens(text: str) -> list[str]:
    """Lowercased word pieces, markers ignored — the fuzzy-match keyset.

    ``re`` on a ``str`` is Unicode-aware, so Slovak diacritics match. Markdown
    punctuation (``#``, ``**``, backticks, pipes…) is not a word and never
    enters the keyset, which is what lets a rich display slice and its spoken
    twin line up even though the display kept the markers the speech dropped.
    """
    return re.findall(r"\w+", text.lower())


def _display_overlap(a: list[str], b: list[str]) -> float:
    """How much of spoken token list *a* survives in display token list *b*.

    Position-blind containment, scaled down by the length ratio so a one-word
    spoken fragment cannot swallow a whole paragraph's display slice. A score
    of 1.0 means every spoken word appears in the rich slice.
    """
    if not a or not b:
        return 0.0

    b_counts = Counter(b)
    inter = sum(min(a.count(t), b_counts[t]) for t in set(a))
    recall = inter / len(a)
    ratio = min(len(a), len(b)) / max(len(a), len(b))
    return recall * ratio


def _display_coverage(spoken: list[str], rich: list[str]) -> float:
    """Share of display tokens *rich* that the spoken tokens account for."""
    if not rich:
        return 0.0
    counts = Counter(spoken)
    return sum(min(c, counts[t]) for t, c in Counter(rich).items()) / len(rich)


_NUM_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand million billion and point percent "
    "dollar dollars euro euros "
    "nula jeden jedna jedno dva dve tri styri pat sest sedem osem devat desat "
    "sto tisic milion milionov percent percento eur eura "
    # the same words with Slovak diacritics (_word_tokens keeps them)
    "štyri päť šesť sedem osem deväť desať jedenásť dvanásť trinásť štrnásť "
    "pätnásť šestnásť sedemnásť osemnásť devätnásť dvadsať tridsať štyridsať "
    "päťdesiat šesťdesiat sedemdesiat osemdesiat deväťdesiat dvesto tisíc tisíce "
    "milión milióny miliónov".split()
)


def _kept(tokens: list[str]) -> list[str]:
    """Tokens that survive number expansion: no digits, no number words."""
    return [t for t in tokens if t not in _NUM_WORDS and not t.isdigit()]


def _score_tokens(spoken: list[str], rich: list[str]) -> tuple[list[str], list[str]]:
    """Drop what number expansion rewrites (both sides alike)."""
    return _kept(spoken), _kept(rich)


def _match_score(spoken: list[str], rich: list[str]) -> float:
    plain = _display_overlap(spoken, rich)
    s, r = _score_tokens(spoken, rich)
    if len(s) < 2 or len(r) < 2:
        return plain
    return max(plain, _display_overlap(s, r))


_ABBREVIATIONS = frozenset(
    "dr. mr. mrs. ms. prof. st. vs. etc. e.g. i.e.".split())


def _is_abbrev(word: str) -> bool:
    """A word ending in "." that does not end a sentence (Dr., U.S., J.)."""
    w = word.rstrip("\"')]}*_")
    if not w.endswith("."):
        return False
    return (w.lower() in _ABBREVIATIONS or re.fullmatch(r"[A-Z]\.", w) is not None
            or "." in w[:-1])


def _ends_sentence(word: str) -> bool:
    w = word.rstrip("\"')]}*_")
    return w[-1:] in (".", "!", "?") and not _is_abbrev(word)


def _tail_cut(rich: str, have: list[str], nxt: list[str]) -> int | None:
    """Word index where display sentence *rich* splits between two spoken parts.

    The spoken boundary can fall inside a display part: the next spoken part
    then starts with the words of the display part's tail. Returns the index
    of the first tail word, or None when no sentence end fits.
    """
    words = rich.split()
    for c in range(1, len(words)):
        if not _ends_sentence(words[c - 1]):
            continue
        tail = _kept(_word_tokens(" ".join(words[c:])))
        head = _kept(_word_tokens(" ".join(words[:c])))
        if len(tail) < 2 or len(head) < 2 or len(nxt) < len(tail):
            continue
        if sum(a == b for a, b in zip(nxt, tail)) / len(tail) < 0.8:
            continue
        if _display_coverage(have, head) < 0.8:
            continue
        return c
    return None


def _align_display(parts: list[str], rich_parts: list[str]) -> list[str]:
    """One display string per spoken part, aligned by word anchors.

    ``rich_parts`` was split from the markdown-keeping text, ``parts`` from
    the spoken one (normalise/caps/respell may have rewritten words, URLs and
    citations were dropped, so the match is deliberately fuzzy). The spoken
    parts are walked in order and each is matched against the next few rich
    parts; unmatched spoken parts fall back to their own text - markdown-free
    and safe, which is exactly what the plan requires when alignment is
    impossible. One rich part may belong to several spoken parts (cut between
    them, including earlier fallback parts) and one spoken part may span
    several rich parts (they are joined).

    Always returns ``len(parts)`` strings: the client may zip the arrays
    without padding.
    """
    rich_parts = list(rich_parts)           # a tail cut edits this copy
    out: list[str] = []
    j = 0
    i = 0
    fb_start: int | None = None     # first of the fallback parts just before i
    n_rich = len(rich_parts)
    while i < len(parts):
        tokens = _word_tokens(parts[i])
        best: int | None = None
        best_score = 0.0
        for k in range(j, min(j + 3, n_rich)):
            score = _match_score(tokens, _word_tokens(rich_parts[k]))
            # the earliest candidate wins unless a later one is clearly better
            if best is None or score > best_score + 0.05:
                best, best_score = k, score
        if best is None or best_score < 0.5:
            out.append(parts[i])                # fallback: the spoken text
            if fb_start is None:
                fb_start = i
            i += 1
            continue
        # A long sentence is split again for speech (the spoken words run
        # longer once numbers are written out), so one display sentence can
        # belong to several spoken parts. Take the next parts in while that
        # explains the display sentence better, then cut it between them.
        rich_tokens = _kept(_word_tokens(rich_parts[best]))
        rich_set = set(rich_tokens)
        group_tokens = _kept(tokens)
        covered = _display_coverage(group_tokens, rich_tokens)
        size = 1
        while i + size < len(parts) and covered < 0.9:
            nxt = _kept(_word_tokens(parts[i + size]))
            more = group_tokens + nxt
            gain = _display_coverage(more, rich_tokens)
            # Take the next part only if it mostly belongs to this display
            # sentence and it fills in a real share of what is still missing.
            if gain < covered + 0.1 or _display_coverage(rich_tokens, nxt) < 0.5:
                break
            group_tokens, covered, size = more, gain, size + 1
        # The next spoken part was refused: if it opens with the tail of this
        # display part, the boundary is inside it - cut and carry the tail on.
        carried = False
        if i + size < len(parts) and covered < 0.9:
            cut_at = _tail_cut(rich_parts[best], group_tokens,
                               _kept(_word_tokens(parts[i + size])))
            if cut_at is not None:
                words = rich_parts[best].split()
                tail = " ".join(words[cut_at:])
                rich_parts[best] = " ".join(words[:cut_at])
                if best + 1 < n_rich:
                    rich_parts[best + 1] = tail + " " + rich_parts[best + 1]
                else:
                    rich_parts.append(tail)
                    n_rich += 1
                carried = True
        # Fallback parts just before that already belong to this same display
        # sentence (a number sank their own match): cut it among them too.
        start = i
        if fb_start is not None:
            fb_words = _kept(_word_tokens(" ".join(parts[fb_start:i])))
            if len(fb_words) >= 2 and (
                    sum(1 for t in fb_words if t in rich_set) / len(fb_words) >= 0.6):
                start = fb_start
                del out[fb_start:i]
        group = parts[start:i + size]
        if len(group) == 1:
            piece = [rich_parts[best]]
        else:
            piece = _cut_display(rich_parts[best], group)
            # more spoken parts than display words: never show an empty piece
            piece = [p if p.strip() else g for p, g in zip(piece, group)]
        j = best + 1
        # One spoken part can also run on into the next display sentences.
        while j < n_rich and not carried:
            nxt_tokens = _kept(_word_tokens(rich_parts[j]))
            if _display_coverage(group_tokens, nxt_tokens) < 0.5:
                break
            if i + size < len(parts) and _match_score(
                    _word_tokens(parts[i + size]), _word_tokens(rich_parts[j])) >= 0.5:
                break
            piece[-1] = piece[-1] + " " + rich_parts[j]
            j += 1
        out.extend(piece)
        fb_start = None
        i += size
    return out


def _cut_display(rich: str, group: list[str]) -> list[str]:
    """Cut one display sentence into ``len(group)`` pieces, one per spoken part.

    Speech splits a long sentence after a comma, so a cut lands after the
    display word that ends with the same mark, nearest to where the spoken
    word count says it should be. Without such a word it falls back to that
    proportional guess.
    """
    words = rich.split()
    n = len(words)
    sizes = [max(1, len(p.split())) for p in group]
    total = sum(sizes)
    pieces: list[str] = []
    prev = 0
    done = 0
    for gi in range(len(group) - 1):
        done += sizes[gi]
        lo, hi = prev + 1, n - (len(group) - 1 - gi)
        guess = min(max(round(done / total * n), lo), hi)
        tail = group[gi].rstrip()[-1:]
        if tail in ",;:.!?":
            marked = [x for x in range(lo, hi + 1)
                      if words[x - 1].endswith(tail) and not _is_abbrev(words[x - 1])]
            if marked:
                guess = min(marked, key=lambda x: abs(x - guess))
        pieces.append(" ".join(words[prev:guess]))
        prev = guess
    pieces.append(" ".join(words[prev:]))
    return pieces


@app.post("/api/segments")
def segments(req: SegmentRequest, request: Request):
    """Split text the same way the player will speak it."""
    if req.lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {req.lang}")
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is empty")

    # markdown/code cleanup first — standalone, never gated by bypass
    settings = read_settings()
    # structure first: it only adds newlines, and it must see the "#" marks
    # while preprocess has not yet stripped them
    text = annotate(text, enabled=settings.get("preprocess_enabled", True))
    text = preprocess_text(text, enabled=settings.get("preprocess_enabled", True))

    # whole-text detection before caps/respell (respell is one-pass whole-text)
    resolved = detect_lang(req.text) if req.lang == "auto" else req.lang

    # numbers/dates/currency need the language, so they wait for `resolved`;
    # still ahead of caps (an expanded word must not read as shouting) and of
    # respell (the user dictionary has to be able to override anything here)
    text = normalize_text(text, resolved, enabled=settings.get("normalize_enabled", True))

    bypass = _wants_bypass(request, req.bypass_respelling)
    # caps first, before clean_text: NFKC folds stylized letters (e.g. 𝐇𝐄𝐋𝐋𝐎)
    # back to plain ASCII, which validate_text in clean_text would otherwise drop
    caps_n = 0
    if not bypass:
        text, caps_n = normalize_caps(text, resolved)
    # No voice on this request, so the default engine's character checker is
    # the only one that can be asked. Item 12 gives /api/segments a voice, and
    # then this can name the engine that will really speak.
    text, removed = clean_text(text)
    # respell before splitting, so a segment boundary can never land in the
    # middle of a word we are about to swap
    text, applied, hits = _respell_per_language(text, resolved, bypass)
    ramp = play_ramp_for(req.voice)
    parts, pauses = split_with_pauses(text, **ramp)
    if not parts:
        raise HTTPException(400, "nothing to say - the text has no words")

    # Rich reading view: additive display data. The spoken `parts` bytes stay
    # frozen (old clients ignore the two new fields); the display re-runs the
    # pipeline from the original text but keeps the inline markdown markers,
    # then aligns each display slice to its spoken twin by word anchors.
    rich_text = display_text(
        annotate(req.text.strip(), enabled=settings.get("preprocess_enabled", True))
    )
    rich_parts, _ = split_with_pauses(rich_text, **ramp)
    display = _align_display(parts, rich_parts)
    # Sound tags (<sigh>) are performed by the engine, never read or lit up:
    # the shown text and the word list drop them, on every engine. The spoken
    # `parts` keep them. Word indexes stay aligned with the rows /api/timings
    # returns, which are aligned on the same tag-free text.
    display = [engines.strip_tags(d) if isinstance(d, str) else d for d in display]
    words = [engines.strip_tags(p).split() for p in parts]

    # Per-segment language for voice choice only. The pipeline above still ran
    # once for the whole document under `resolved` — normalize/caps/respell
    # stay whole-text; per-segment respelling is a separate, larger job.
    langs = (detect_lang_runs(parts, default=resolved)
             if req.lang == "auto" else [resolved] * len(parts))

    # C5 additive timings (todo-5): validated here, produced per segment by
    # todos 9-11. Old keys above are untouched — old clients ignore `timings`.
    timings = _segment_timings(parts, req.voice, req.start_seg, langs,
                                 req.timings)

    if req.lang == "auto":
        return _no_store({
            "segments": parts,
            "pauses": pauses,
            "removed": len(removed),
            "respelling_applied": applied,
            "respelling_replacements": hits,
            "caps_normalized": caps_n,
            "detected_lang": resolved,
            "langs": langs,
            "display": display,
            "words": words,
            "timings": timings,
        })

    return {
        "segments": parts,
        "pauses": pauses,
        "removed": len(removed),
        "respelling_applied": applied,
        "respelling_replacements": hits,
        "caps_normalized": caps_n,
        "langs": langs,
        "display": display,
        "words": words,
        "timings": timings,
    }


class TimingsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    lang: str = "sk"
    voice: str
    speed: float = Field(default=1.0, ge=0.7, le=3.0)
    # Outside the page contract: falls back to the current slider setting,
    # which is what the clip the page just heard was synthesized with.
    total_steps: int | None = Field(default=None, ge=1, le=16)
    #: the expressive controls the clip was made with (they are in its cache key)
    style: str | None = Field(default=None, max_length=40)
    pace: str | None = Field(default=None, max_length=20)


def _timings_rows_path(key: str) -> Path:
    return audio_cache.cache_dir() / f"{key}.timings.json"


def _read_timing_rows(key: str) -> list | None:
    """Rows cached beside a clip, or None when the file is unusable.

    m7: the key SET was checked but not the VALUE TYPES, so a corrupt file —
    `{"w": null, "start": "x", "end": []}` — passed and was served verbatim to
    the page, which then did arithmetic on a string. None means "no rows", and
    every caller already treats that as a segment-only degrade.
    """
    try:
        rows = json.loads(_timings_rows_path(key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rows, list) or not rows:
        return None
    for r in rows:
        if not isinstance(r, dict):
            return None
        if set(r) not in ({"w", "start", "end"}, {"w", "start", "end", "g"}):
            return None
        if not isinstance(r["w"], str):
            return None
        # bool is an int in Python, and `True` as a timestamp is nonsense.
        for field in ("start", "end"):
            v = r[field]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            if v != v or v in (float("inf"), float("-inf")) or v < 0:
                return None   # NaN, infinity, or a negative time
        if r["end"] < r["start"]:
            return None
        if "g" in r and not isinstance(r["g"], (int, str)):
            return None
    return rows


#: M9: how many row writes between orphan sweeps. A `.timings.json` whose
#: `.wav` is gone wastes a few KB, so sweeping late costs disk, while sweeping
#: on every write costs a full directory glob on the synthesis critical path.
ORPHAN_SWEEP_EVERY = 50
_rows_written_since_sweep = 0


def _write_timing_rows(key: str, rows: list) -> None:
    """Cache rows beside the clip. Best-effort: never raises, so a row-cache
    failure can never break synthesis (a test double for `audio_cache`
    without `cache_dir` hits this path too)."""
    if not rows:
        return
    try:
        _timings_rows_path(key).write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    except OSError:
        return
    except Exception:
        return
    # M9: the orphan sweep is a FULL directory glob plus a per-file exists().
    # It used to run on EVERY row write — that is, on the synthesis critical
    # path of every Kokoro EN segment and on every /api/timings hit. The sweep
    # only reclaims disk, so it is cheap to do rarely and expensive to do
    # often: run it once every ORPHAN_SWEEP_EVERY writes instead.
    global _rows_written_since_sweep
    _rows_written_since_sweep += 1
    if _rows_written_since_sweep < ORPHAN_SWEEP_EVERY:
        return
    _rows_written_since_sweep = 0
    try:
        d = audio_cache.cache_dir()
        for f in d.glob("*.timings.json"):
            sibling = d / (f.name[: -len(".timings.json")] + ".wav")
            if not sibling.exists():
                try:
                    f.unlink()
                except OSError:
                    pass
    except OSError:
        pass
    except Exception:
        pass


@app.post("/api/timings")
def timings(req: TimingsRequest):
    """Word rows for a clip the page already heard.

    Looks the clip up in the audio cache under the exact key `synthesize()`
    stored it with — never re-synthesizes. On a hit, aligns the cached clip
    and returns the locked `[{w,start,end}]` rows (cached beside the clip,
    so a replay is free); on a miss, under `SUPERTONIC_OFFLINE=1`, on a
    NO-GO verdict, or on any align failure returns `{"timings": []}` with
    200 — a miss is normal, not an error — never 500, never an estimate.
    400 on a bad `engine:voice`, matching `_segment_timings`. Kokoro EN
    stays on its own (D10) path and is never aligned here.
    """
    if req.lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {req.lang}")
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is empty")
    if ":" not in req.voice:
        raise HTTPException(
            400, "voice must be a full engine:voice name "
                 f"(e.g. supertonic:F1), got {req.voice!r}")
    eng = engine_for(req.voice)
    if not read_settings().get("word_highlight", True):
        # The reader turned the word highlight off, so nothing can light.
        # Aligning is the most expensive thing this server does per clip, so
        # answer the normal "no rows" 200 before touching the cache. The 400s
        # above still fire first: a bad request stays a bad request.
        return {"timings": []}
    total_steps = req.total_steps
    if total_steps is None:
        try:
            total_steps = int(read_settings().get("total_steps", 8))
        except (ValueError, TypeError):
            total_steps = 8
    _eng, _chosen, _fixed, rate, key = _spoken_cache_key(
        text, req.voice, req.lang, total_steps, req.speed, req.style, req.pace)
    rows = _read_timing_rows(key)
    wav = audio_cache.get(key)
    heard_text = engines.strip_tags(text)   # words to align: tags are sound, not words
    if wav is None:
        if rows is not None:
            try:
                _timings_rows_path(key).unlink(missing_ok=True)
            except OSError:
                pass
        return {"timings": []}
    if rows is not None:
        return {"timings": rows}
    if eng.id == "kokoro" and req.lang == "en":
        return {"timings": []}
    if downloads.offline() and not aligner.is_ready():
        return {"timings": []}
    try:
        if eng.id == "piper":
            import numpy as _np
            duration = len(_np.asarray(wav).squeeze()) / rate if rate else 0.0
            # M8: the prefetch lane joins the router's CPU arbitration, so
            # an align never competes with the preview synthesis whose
            # first-sound budget this feature is measured against.
            fresh = _piper_word_timings(heard_text, wav, rate, duration,
                                        role=JOB_CPU)
        else:
            fresh = _supertonic_word_timings(heard_text, req.voice, req.lang,
                                             wav, rate, role=JOB_CPU)
    except Exception as exc:
        print(f"[timings] align failed ({type(exc).__name__}: {exc}) — "
              "segment-only degrade, timings []", flush=True)
        return {"timings": []}
    _write_timing_rows(key, fresh)
    return {"timings": fresh}


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = "F1"
    lang: str = "sk"
    total_steps: int = Field(default=8, ge=1, le=16)
    speed: float = Field(default=1.0, ge=0.7, le=3.0)
    bypass_respelling: bool = False
    stream: bool = False
    format: str = "wav"
    #: Expressive controls, for an engine whose capabilities list them (Libra).
    #: None/"" = neutral, today's behaviour and today's cache key. Ignored for
    #: any other engine; a name the engine does not list is a 400. `pace`
    #: only applies together with a `style`.
    style: str | None = Field(default=None, max_length=40)
    pace: str | None = Field(default=None, max_length=20)
    #: additive, default True — mirrors `SegmentRequest.timings`. False means
    #: "this caller will never show word rows", so `synthesize()` skips the
    #: Kokoro timed path outright. The hotkey Reader always sends False (D9).
    timings: bool = True
    #: Seconds of audio the caller has ALREADY heard in this read. None (the
    #: default) means "no ramp" — every older caller keeps its exact speed.
    #: See `ramp.py`: the caller counts, this server owns the curve, and the
    #: speed it decided comes back in `X-Speed-Applied`.
    ramp_elapsed: float | None = Field(default=None, ge=0.0, le=100000.0)


# --------------------------------------------------------------------------
# shared settings - the Quick tab sliders also drive the clipboard hotkey
# --------------------------------------------------------------------------

# The summarizers the "Ordered fallback" option can walk, in the order a fresh
# install tries them. The first four are AI lanes; "lsa" is the free extractive
# one that needs nothing and cannot fail, so it is always a safe last stop.
CHAIN_LANES = ("openrouter", "google", "nim", "local", "lsa")
# The free lane keeps its id "lsa" (history, settings and the UI all store it),
# but runs the centroid scorer in summarize.py (TF-IDF centroid + a small position
# prior - redundancy). On 40+40 held-out news articles NO extractive method beat
# random picking by a significant margin; this one kept the most headline facts
# (cross-validated: ~44% vs LSA ~42%, random ~41%). See scripts/bench_final.py.
FREE_EXTRACTIVE = "centroid"
# Seconds after which the chain stops STARTING slow lanes (client limit is 300).
_CHAIN_BUDGET_S = 60.0

SETTINGS_PATH = HERE / "clipboard.json"
CLIPBOARD_DEFAULT_PATH = HERE / "clipboard.default.json"
SHARED_KEYS = ("lang", "voice", "voices", "total_steps", "speed", "expressive_style", "expressive_pace", "gap", "summarize_algorithm", "summarize_ratio", "summarize_sentences", "summarize_length_mode", "summarize_retries", "summarize_retry_delay", "preprocess_enabled", "normalize_enabled", "auto_voice_switch", "word_highlight", "word_timing_accurate", "overlay_enabled", "overlay_skip_when_page_highlights", "overlay_rich", "overlay_rows", "overlay_font_size", "overlay_width", "ramp_enabled", "ramp_threshold", "ramp_seconds", "aligner_consent_launch", "aligner_consent_toggle", "nim_api_key", "nim_model", "nim_prompt", "nim_prompt_templates", "prompt_templates", "prompt_active", "summarize_chain", "google_api_key", "google_model", "gcloud_tts_api_key", "gcloud_tts_langs", "gcloud_tts_project", "gemini_tts_model", "gemini_tts_fallback", "gemini_tts_style", "gemini_tts_extra_keys", "openrouter_api_key", "openrouter_model", "local_model_path", "minimize_to_tray", "close_to_tray", "start_to_tray", "hotkeys", "hidden_voices")
_settings_lock = threading.Lock()

_HOTKEY_ACTIONS = ("speak", "pause", "stop", "summarize")


def _load_default_hotkeys() -> dict:
    """The four hotkeys' defaults, read from `clipboard.default.json` itself.

    Not hand-copied: that file is the seed a fresh checkout gets, so reading
    it here is the one way this cannot drift from it.
    """
    fallback = {"speak": "ctrl+alt+s", "pause": "ctrl+alt+p",
                "stop": "ctrl+alt+x", "summarize": "ctrl+alt+a"}
    try:
        raw = json.loads(CLIPBOARD_DEFAULT_PATH.read_text(encoding="utf-8"))
        hk = raw.get("hotkeys")
        if isinstance(hk, dict):
            for k in _HOTKEY_ACTIONS:
                v = hk.get(k)
                if isinstance(v, str) and v.strip():
                    fallback[k] = v
    except (OSError, ValueError):
        pass                                  # missing or broken; use the hardcoded fallback
    return fallback


DEFAULT_HOTKEYS = _load_default_hotkeys()

SETTINGS_DEFAULTS = {
    "server": f"http://{HOST}:{PORT}",
    "lang": "sk", "voice": "F1", "voices": {}, "total_steps": 8, "speed": 1.0, "gap": 0.3,
    "max_chars": 5000,
    "summarize_algorithm": "lsa",
    "summarize_ratio": 0.2,
    "summarize_sentences": 3,
    "summarize_length_mode": "fixed",
    "summarize_retries": summarize_retry.DEFAULT_RETRIES,
    "summarize_retry_delay": summarize_retry.DEFAULT_DELAY_S,
    "preprocess_enabled": True,
    "normalize_enabled": True,
    "auto_voice_switch": True,
    "word_highlight": True,
    "word_timing_accurate": False,
    "overlay_enabled": True,
    "overlay_skip_when_page_highlights": False,
    "overlay_rich": False,
    "overlay_rows": 3,
    "overlay_font_size": 13,
    "overlay_width": 760,
    "ramp_enabled": True,
    "ramp_threshold": ramp.RAMP_THRESHOLD_DEFAULT,
    "ramp_seconds": ramp.RAMP_SECONDS_DEFAULT,
    "aligner_consent_launch": "",
    "aligner_consent_toggle": "",
    "local_model_path": "",
    "nim_api_key": "",
    "nim_model": DEFAULT_MODEL,
    "nim_prompt": "",
    "nim_prompt_templates": ["", "", ""],
    "prompt_templates": [],
    "prompt_active": "",
    "google_api_key": "",
    "summarize_chain": [{"id": i, "on": True} for i in CHAIN_LANES],
    "google_model": GOOGLE_DEFAULT_MODEL,
    # Google Cloud Text-to-Speech (the paid-past-free engine). A Cloud key,
    # not the Gemini one: it needs the Text-to-Speech API on its project.
    "gcloud_tts_api_key": "",
    "gcloud_tts_langs": ["sk", "en"],
    # The key's Google Cloud project id; only builds the Console links.
    "gcloud_tts_project": "",
    # Installed voices kept OUT of the Voice menus (engine-qualified names).
    # A hide list, not a show list: a voice installed later shows up.
    # The 30 Gemini voices start hidden: each read spends a free request.
    "hidden_voices": [f"gemini:{n}" for n in sorted(_GEMINI_VOICES)],
    # True once an older settings file got its Gemini voices hidden.
    "gemini_voices_seeded": True,
    "gemini_tts_model": "gemini-3.8-flash-lite-tts",
    "gemini_tts_fallback": True,
    "gemini_tts_style": "",
    "expressive_style": "",
    "expressive_pace": "",
    "gemini_tts_extra_keys": [],
    "openrouter_api_key": "",
    "openrouter_model": OPENROUTER_DEFAULT_MODEL,
    # The desktop window's tray behaviour (Neutralino shell only). False is
    # what every older settings file already means: X quits the window,
    # minimize goes to the taskbar, and a start shows the window.
    "minimize_to_tray": False,
    "close_to_tray": False,
    "start_to_tray": False,
    "hotkeys": dict(DEFAULT_HOTKEYS),
}


def seed_runtime_files() -> list[str]:
    """Copy `<name>.default.json` into place for any runtime file that is gone.

    `clipboard.json` and `pronunciation.json` are user state: the app rewrites
    them while you use it, so they are not tracked in git. The tracked seeds
    beside them give a fresh checkout a working first run.

    A file that already exists is never touched — so deliberately emptying your
    dictionary stays empty, and your own settings are never overwritten. Returns
    the names actually seeded, for the startup log.
    """
    seeded: list[str] = []
    for live in (SETTINGS_PATH, PRONUNCIATION_PATH):
        seed = live.with_name(live.stem + ".default.json")
        if live.exists() or not seed.exists():
            continue
        try:
            live.write_bytes(seed.read_bytes())
        except OSError as exc:                # read-only dir; defaults still apply
            print(f"could not seed {live.name} from {seed.name}: {exc}")
            continue
        seeded.append(live.name)
    return seeded


seed_runtime_files()


PROMPT_TEMPLATE_MAX = 20        # enough that nobody meets it; a dropdown still fits
PROMPT_NAME_MAX = 40
PROMPT_TEXT_MAX = 4000


def _prompt_template_id(taken: set[str]) -> str:
    """A short id for a template, not already in `taken`."""
    while True:
        candidate = "t_" + uuid.uuid4().hex[:6]
        if candidate not in taken:
            taken.add(candidate)
            return candidate


def _clamp_prompt_templates(data: dict) -> None:
    """Coerce the named prompt list in place, and mirror it onto the old keys.

    The list is the truth: `prompt_templates` is `[{id, name, text, created}]`
    and `prompt_active` names the one being sent ("" = the built-in, which is
    never in the list and cannot be edited or deleted).

    `nim_prompt` and `nim_prompt_templates` are then **written from** the list,
    the way `voice` is written beside `voices`. That is what lets the three
    summarize lanes keep reading `settings["nim_prompt"]` unchanged.

    A file written before this existed carries no list, so it is migrated once:
    the non-blank slots become named templates and whatever `nim_prompt` held
    becomes the active one. The trigger is "empty list, non-empty old keys",
    which after one save can no longer be true — the mirror empties the old
    keys whenever the list is empty.
    """
    raw = data.get("prompt_templates")
    items: list[dict] = []
    taken: set[str] = set()
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            text = str(entry.get("text", ""))[:PROMPT_TEXT_MAX]
            name = str(entry.get("name", "")).strip()[:PROMPT_NAME_MAX]
            ident = str(entry.get("id", "")).strip()[:32]
            if not ident or ident in taken:
                # Deterministic, not random: read_settings() does not write
                # back, so a fresh id per read would make the id the page
                # already holds stop matching on the very next request.
                ident = f"t_ix{len(items)}"
                while ident in taken:
                    ident += "x"
            taken.add(ident)
            try:
                created = int(entry.get("created", 0))
            except (TypeError, ValueError):
                created = 0
            items.append({"id": ident, "name": name or "Untitled",
                          "text": text, "created": created})
            if len(items) >= PROMPT_TEMPLATE_MAX:
                break

    old_slots = [t for t in data.get("nim_prompt_templates", []) if t]
    old_prompt = data.get("nim_prompt", "")
    if not items and (old_slots or old_prompt):
        now = int(time.time())
        # Ids named after where the text came from, so every read of an
        # un-saved file agrees with the last one (see the comment above).
        for i, text in enumerate(data.get("nim_prompt_templates", [])):
            if not text:
                continue
            items.append({"id": f"t_slot{i + 1}", "name": f"Slot {i + 1}",
                          "text": text, "created": now})
        if old_prompt and not any(t["text"] == old_prompt for t in items):
            items.append({"id": "t_prompt", "name": "My prompt",
                          "text": old_prompt, "created": now})
        data["prompt_active"] = next(
            (t["id"] for t in items if t["text"] == old_prompt), "")

    active = str(data.get("prompt_active", "") or "")
    if active and not any(t["id"] == active for t in items):
        active = ""                       # a deleted template falls back to built-in
    data["prompt_templates"] = items
    data["prompt_active"] = active
    # The mirror. Old readers see the active text, and the first three
    # templates, exactly as they did when the slots were the truth.
    data["nim_prompt"] = next((t["text"] for t in items if t["id"] == active), "")
    data["nim_prompt_templates"] = ([t["text"] for t in items[:3]]
                                    + ["", "", ""])[:3]


def _adopt_legacy_prompt(data: dict, text: str) -> None:
    """Point `prompt_active` at `text`, adding a template if none holds it.

    A client that predates the named list sends only `nim_prompt`. Without
    this the mirror in _clamp_prompt_templates() would overwrite that write
    with the active template's text, and the caller's prompt would vanish.
    """
    items = data.get("prompt_templates")
    if not isinstance(items, list):
        items = []
    if not text:
        data["prompt_active"] = ""
        return
    for t in items:
        if isinstance(t, dict) and t.get("text") == text:
            data["prompt_active"] = str(t.get("id", ""))
            return
    if len(items) >= PROMPT_TEMPLATE_MAX:
        return                      # full; the mirror keeps the active one
    taken = {str(t.get("id")) for t in items if isinstance(t, dict)}
    ident = _prompt_template_id(taken)
    items.append({"id": ident, "name": "My prompt",
                  "text": text[:PROMPT_TEXT_MAX], "created": int(time.time())})
    data["prompt_templates"] = items
    data["prompt_active"] = ident


def _clamp_summarize(data: dict) -> dict:
    """Clamp summarize fields in-place, preserving non-summarize keys."""
    try:
        data["summarize_algorithm"] = str(data.get("summarize_algorithm", "lsa")).lower()
    except Exception:
        data["summarize_algorithm"] = "lsa"
    if data["summarize_algorithm"] not in {"lsa", "lex-rank", "lexrank", "text-rank", "textrank", "text_rank", "luhn", "edmundson", "sum-basic", "sumbasic", "kl", "kl-sum", "reduction", "nim", "google", "openrouter", "local", "chain"}:
        data["summarize_algorithm"] = "lsa"
    try:
        data["summarize_ratio"] = max(0.05, min(0.5, float(data.get("summarize_ratio", 0.2))))
    except Exception:
        data["summarize_ratio"] = 0.2
    try:
        data["summarize_sentences"] = max(1, min(10, int(data.get("summarize_sentences", 3))))
    except Exception:
        data["summarize_sentences"] = 3
    from summarize import clamp_length_mode
    data["summarize_length_mode"] = clamp_length_mode(data.get("summarize_length_mode", "fixed"))
    data["summarize_retries"] = summarize_retry.clamp_retries(
        data.get("summarize_retries", summarize_retry.DEFAULT_RETRIES))
    data["summarize_retry_delay"] = summarize_retry.clamp_delay(
        data.get("summarize_retry_delay", summarize_retry.DEFAULT_DELAY_S))
    # M4: the aligner-download answer. Only three values are meaningful, and
    # anything else means "never asked" — a junk value must never be read as
    # a decline, because a decline suppresses the offer.
    for _k in ("aligner_consent_launch", "aligner_consent_toggle"):
        if data.get(_k) not in ("yes", "no", "n/a"):
            data[_k] = ""
    # Where the offline lane's GGUF lives. "" means "the copy we manage".
    # Only ever read from, so pointing it at another tool's download is safe.
    data["local_model_path"] = str(data.get("local_model_path", "") or "").strip()[:400]
    # NIM fields (AI (NVIDIA NIM) option); the key is never seeded anywhere
    data["nim_api_key"] = str(data.get("nim_api_key", ""))[:400]
    data["nim_model"] = str(data.get("nim_model", "")).strip()[:200] or DEFAULT_MODEL
    data["nim_prompt"] = str(data.get("nim_prompt", ""))[:4000]
    _t = data.get("nim_prompt_templates")
    if not isinstance(_t, list):
        _t = []
    data["nim_prompt_templates"] = [str(t)[:4000] for t in _t][:3]
    _clamp_prompt_templates(data)
    # Google fields (AI (Google Gemini) option); share the nim_prompt pool per D3
    data["google_api_key"] = str(data.get("google_api_key", ""))[:400]
    data["google_model"] = str(data.get("google_model", "")).strip()[:200] or GOOGLE_DEFAULT_MODEL
    data["summarize_chain"] = _clamp_chain(data.get("summarize_chain"))
    data["gcloud_tts_api_key"] = str(data.get("gcloud_tts_api_key", "")).strip()[:400]
    _gl = data.get("gcloud_tts_langs")
    if isinstance(_gl, str):
        _gl = _gl.replace(",", " ").split()
    if not isinstance(_gl, list):
        _gl = ["sk", "en"]
    data["gcloud_tts_langs"] = [str(c).strip().lower()[:8] for c in _gl if str(c).strip()][:40]
    data["gcloud_tts_project"] = _gcloud_project_id(data.get("gcloud_tts_project"))
    _hv = data.get("hidden_voices")
    if not isinstance(_hv, list):
        _hv = []
    _hv = (str(n).strip()[:200] for n in _hv)
    data["hidden_voices"] = list(dict.fromkeys(n for n in _hv if n))[:2000]
    from engines.gemini_tts import DEFAULT_MODEL as _gm_def, MODELS as _gm_all
    _gm = str(data.get("gemini_tts_model", "") or "").strip()
    data["gemini_tts_model"] = _gm if _gm in _gm_all else _gm_def
    data["gemini_tts_fallback"] = bool(data.get("gemini_tts_fallback", True))
    data["gemini_tts_style"] = str(data.get("gemini_tts_style", "") or "")[:2000]
    data["gemini_tts_extra_keys"] = _clamp_extra_keys(
        data.get("gemini_tts_extra_keys"), data["google_api_key"])
    # OpenRouter fields (AI (OpenRouter) option); also on the shared nim_prompt pool
    data["openrouter_api_key"] = str(data.get("openrouter_api_key", ""))[:400]
    data["openrouter_model"] = str(data.get("openrouter_model", "")).strip()[:200] or OPENROUTER_DEFAULT_MODEL
    return data


def _clamp_chain(raw) -> list[dict]:
    """The ordered-fallback list as `[{"id", "on"}]`, always every known lane once.

    Unknown ids and repeats are dropped, a lane the list forgot is appended
    switched on, and a non-list becomes the default order. So a stale file, a
    hand edit or a client from before a lane existed can never lose a lane or
    smuggle in a name the server would try to call.
    """
    out: list[dict] = []
    seen: set[str] = set()
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, str):
            item = {"id": item, "on": True}
        if not isinstance(item, dict):
            continue
        lane = str(item.get("id", "")).strip().lower()
        if lane in CHAIN_LANES and lane not in seen:
            seen.add(lane)
            out.append({"id": lane, "on": item.get("on", True) is not False})
    out.extend({"id": lane, "on": True} for lane in CHAIN_LANES if lane not in seen)
    return out


def _chain_ready(lane: str, settings: dict) -> bool:
    """A cloud lane is only worth a request when its key is set."""
    key = {"nim": "nim_api_key", "google": "google_api_key",
           "openrouter": "openrouter_api_key"}.get(lane)
    if key is not None:
        return bool(str(settings.get(key, "")).strip())
    if lane == "local":
        # No model on disk means every run would burn a failure note on it.
        try:
            return bool(_local_lane(settings).installed())
        except Exception:
            return True
    return True


def _clamp_preprocess(data: dict) -> dict:
    """Coerce preprocess_enabled in-place to a real bool, defaulting to True."""
    v = data.get("preprocess_enabled", True)
    if v is None:
        data["preprocess_enabled"] = True
    elif isinstance(v, bool):
        data["preprocess_enabled"] = v
    elif isinstance(v, (int, float)):
        data["preprocess_enabled"] = bool(v)
    elif isinstance(v, str):
        data["preprocess_enabled"] = v.strip().lower() in {"1", "true", "yes", "on"}
    else:
        data["preprocess_enabled"] = True
    return data


def _clamp_normalize(data: dict) -> dict:
    """Coerce normalize_enabled in-place to a real bool, defaulting to True."""
    v = data.get("normalize_enabled", True)
    if v is None:
        data["normalize_enabled"] = True
    elif isinstance(v, bool):
        data["normalize_enabled"] = v
    elif isinstance(v, (int, float)):
        data["normalize_enabled"] = bool(v)
    elif isinstance(v, str):
        data["normalize_enabled"] = v.strip().lower() in {"1", "true", "yes", "on"}
    else:
        data["normalize_enabled"] = True
    return data


def _clamp_hotkeys(data: dict) -> dict:
    """Coerce `hotkeys` in-place: all four keys always present.

    A missing key, a junk value or a stray fifth key falls back to
    `DEFAULT_HOTKEYS` rather than being dropped or raising - this is the
    read-side safety net, not the gate. `set_settings()` is the gate: it 400s
    a bad `hotkeys` payload before it can ever reach a file this reads.
    """
    raw = data.get("hotkeys")
    keys = dict(DEFAULT_HOTKEYS)
    if isinstance(raw, dict):
        for k in _HOTKEY_ACTIONS:
            v = raw.get(k)
            if isinstance(v, str) and v.strip() and len(v) <= 40:
                keys[k] = v
    data["hotkeys"] = keys
    return data


def _seed_gemini_hidden(data: dict, raw: dict) -> None:
    """A file from before the Gemini voices joined the Voices tab.

    Hide every Gemini voice except the ones the old on/off list had on, and
    move an own Gemini TTS key to the one shared key. Done in memory on each
    read until the next save writes `gemini_voices_seeded`, so a save that
    sends its own hidden_voices still wins.
    """
    on = raw.get("gemini_voices_enabled")
    on = set(on) if isinstance(on, list) else set()
    hv = data.get("hidden_voices")
    hv = list(hv) if isinstance(hv, list) else []
    hv += [f"gemini:{n}" for n in sorted(_GEMINI_VOICES)
           if n not in on and f"gemini:{n}" not in hv]
    data["hidden_voices"] = hv
    own = str(raw.get("gemini_tts_api_key") or "").strip()
    if own and not str(data.get("google_api_key") or "").strip():
        data["google_api_key"] = own
    data["gemini_voices_seeded"] = True


def read_settings() -> dict:
    """Whole settings file, defaults filled in for anything missing."""
    data = dict(SETTINGS_DEFAULTS)
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        data.update(raw)
        if isinstance(raw, dict) and "gemini_voices_seeded" not in raw:
            _seed_gemini_hidden(data, raw)
    except (OSError, ValueError):
        pass                                  # missing or half-written; use defaults
    # Older files: one Gemini key now (google_api_key), no on/off list.
    data.pop("gemini_tts_api_key", None)
    data.pop("gemini_voices_enabled", None)
    _clamp_summarize(data)
    _clamp_preprocess(data)
    _clamp_normalize(data)
    _clamp_hotkeys(data)
    return data


def _wants_word_rows(st: dict | None = None) -> bool:
    """Does this reader want per-word rows at all, and made how?

    TWO settings, one answer, so no lane can read half of it:
    `word_highlight` is the outer switch (False = never light a word, in any
    mode) and `word_timing_accurate` chooses the source once it is on. Only
    the accurate lane costs the server anything — fast mode estimates in the
    browser — so the server asks this one question and does timing work for
    nobody else.
    """
    if st is None:
        st = read_settings()
    return bool(st.get("word_highlight", True)
                and st.get("word_timing_accurate"))


def ramped_speed(speed: float, elapsed: float | None,
                 st: dict | None = None) -> float:
    """`speed`, eased down for the opening seconds of a read (see ramp.py).

    `elapsed` is None for every caller that does not ramp, and the settings
    switch turns it off for everyone at once. The settings are read here, not
    passed in, so the three lanes cannot drift apart on what "on" means — a
    caller that already has them hands them in rather than re-reading the file
    once per sentence.
    """
    if elapsed is None:
        return speed
    if st is None:
        st = read_settings()
    if not st.get("ramp_enabled", True):
        return speed
    try:
        threshold = float(st.get("ramp_threshold", ramp.RAMP_THRESHOLD_DEFAULT))
        seconds = float(st.get("ramp_seconds", ramp.RAMP_SECONDS_DEFAULT))
    except (TypeError, ValueError):
        return speed
    return ramp.speed_at(speed, elapsed, threshold, seconds)


def _speaks(name: str, lang: str) -> bool:
    """Does this voice claim `lang`?  An unknown name is left alone (True)."""
    if not name:
        return False
    try:
        _eng, voice = engines.resolve(name)
    except LookupError:
        return True                          # not ours to judge; let the caller 400
    return voice.speaks(lang)


def _installed(name: str) -> bool:
    """Is this voice on disk right now?

    "Installed" is only knowable by asking the registry, so a name no engine
    claims is not installed - whether its pack was removed or the name was
    simply mistyped. Both cases want the same thing here: skip it and let the
    stand-in answer, rather than hand back a voice that cannot speak.

    Nothing is written back, so the moment the pack returns the user's own
    pick decides again. That is the whole reason a removal may leave
    `clipboard.json` alone.
    """
    if not name:
        return False
    try:
        engines.resolve(name)
    except LookupError:
        return False
    return True


def _any_voice_for(lang: str) -> str | None:
    """The first installed voice that speaks `lang`, default engine first."""
    default = engines.default_id()
    # A cloud voice can cost money, so it is only ever the user's own pick,
    # never a stand-in chosen behind their back.
    found = [(eng, v) for eng, v in engines.all_voices()
             if v.speaks(lang) and not getattr(eng, "costs_money", False)]
    if not found:
        return None
    found.sort(key=lambda ev: ev[0].id != default)   # default engine wins ties
    eng, voice = found[0]
    return engines.qualify(eng.id, voice.id)


def voice_for_lang(lang: str, settings: dict | None = None) -> str:
    """Which voice should read `lang`.

    `lang` must already be resolved — "auto" has no remembered voice of its
    own, the detector picks "sk" or "en" first.

    Three steps, and the language check is what makes it worth having:

    1. the voice remembered for `lang` — but only if it is **still installed**
       and still speaks it, so a removed pack or a replaced voice cannot
       strand the language;
    2. else the single most recent `voice`, again only if it is installed and
       speaks `lang`. Without the language check an English-only Kokoro voice
       would happily be handed Slovak text, which is the whole bug this
       feature exists to stop;
    3. else any installed voice that does speak it, default engine first.

    Step 3 is a stand-in, not a preference: nothing is written back, so the
    user's own pick still decides the moment they make one.

    Step 0: the user turned auto-switching off, so the Voice box is the
    whole answer, checked before any of the three steps above run.
    """
    data = read_settings() if settings is None else settings
    # The user turned auto-switching off, so the Voice box is the whole answer.
    # No remembered voice, no stand-in: an off switch that still swapped the
    # voice behind your back would not be an off switch.
    if not data.get("auto_voice_switch", True):
        return data.get("voice") or "F1"
    remembered = (data.get("voices") or {}).get(lang)
    if remembered and _installed(remembered) and _speaks(remembered, lang):
        return remembered
    current = data.get("voice")
    if current and _installed(current) and _speaks(current, lang):
        return current
    return _any_voice_for(lang) or current or "F1"


class Settings(BaseModel):
    """Shared slider settings — lang may be any LANG_CODES entry including 'auto' and 'na'."""
    lang: str = "sk"
    voice: str = "F1"
    #: last voice used per *resolved* language, e.g. {"en": "piper:en_US-lessac-medium"}.
    #: `voice` stays the single most recent pick, so every older reader keeps working.
    voices: dict[str, str] = Field(default_factory=dict)
    total_steps: int = Field(default=8, ge=1, le=16)
    speed: float = Field(default=1.0, ge=0.7, le=3.0)
    #: Libra's expressive controls ("" = none). Saved so a reload keeps them;
    #: the page only shows them for an engine that lists them.
    expressive_style: str = Field(default="", max_length=40)
    expressive_pace: str = Field(default="", max_length=20)
    gap: float = Field(default=0.3, ge=0.0, le=3.0)
    summarize_algorithm: str = Field(default="lsa")
    summarize_ratio: float = Field(default=0.2, ge=0.05, le=0.5)
    summarize_sentences: int = Field(default=3, ge=1, le=10)
    #: "fixed" asks for summarize_sentences; "percent" asks for summarize_ratio
    #: of the source's sentences (summarize.target_sentences).
    summarize_length_mode: str = Field(default="fixed", pattern="^(fixed|percent)$")
    #: The shared online-lane retry policy. The bounds are the module's own
    #: constants, not literals, so these and the retry loop cannot diverge.
    summarize_retries: int = Field(default=summarize_retry.DEFAULT_RETRIES,
                                   ge=summarize_retry.MIN_RETRIES, le=summarize_retry.MAX_RETRIES)
    summarize_retry_delay: float = Field(default=summarize_retry.DEFAULT_DELAY_S,
                                         ge=summarize_retry.MIN_DELAY_S, le=summarize_retry.MAX_DELAY_S)
    preprocess_enabled: bool = Field(default=True)
    normalize_enabled: bool = Field(default=True)
    auto_voice_switch: bool = Field(default=True)
    #: Master switch for the per-word highlight (item: "stop the read-word
    #: highlight even in fast mode"). False means "this reader never wants
    #: word rows", so BOTH lanes go quiet: the page stops estimating in fast
    #: mode and stops asking the server for rows in accurate mode. It is the
    #: outer gate - `word_timing_accurate` only chooses HOW rows are made
    #: once this is True. Default True, so every older settings file keeps
    #: exactly today's behaviour.
    word_highlight: bool = Field(default=True)
    word_timing_accurate: bool = Field(default=False)
    #: The reading card the HOTKEY lane draws (`overlay.py`). Ctrl+Alt+S has
    #: no screen, so this small always-on-top window is the only place that
    #: lane can show what it is reading. The server only stores the answer -
    #: nothing here draws it, and the page never reads it for its own view.
    #: Off means off completely: `speak_clipboard` then starts no window, no
    #: thread, and asks MCI for no clip position. It does NOT change what
    #: either lane sends as `timings` - the card estimates the word cursor
    #: from the clip it is already playing, so no server rows are ever built
    #: for it, in any mode.
    overlay_enabled: bool = Field(default=True)
    #: How the card draws, once it is on. `overlay_rich` asks for the markdown
    #: to be DRAWN - headings, bullets, quotes, bold - instead of read out as
    #: characters; it feeds on the `display` list `/api/segments` has always
    #: returned, so it costs no extra request and no timing row. Default off,
    #: because clipboard text is usually not markdown and rendering a line
    #: that merely starts with "- " as a bullet invents formatting nobody
    #: typed - the same rule `histFieldIsMarkdown()` follows on the page.
    #: `overlay_rows` is how tall the card is, 1 to 20 rows. The bound is the
    #: point: a card that filled the screen would hide the window the reader
    #: pressed the hotkey in.
    overlay_rich: bool = Field(default=False)
    overlay_rows: int = Field(default=3, ge=1, le=20)
    #: How big the card draws. `overlay_font_size` is the text size in points
    #: and `overlay_width` the card width in DESIGN pixels - `overlay.px()`
    #: scales the width to the display, so one number means one apparent size
    #: at 100% and at 150%. The bounds are `overlay.SIZE_MIN`/`SIZE_MAX` and
    #: `WIDTH_MIN`/`WIDTH_MAX`, repeated here because a 422 is a better answer
    #: than a silently clamped value, and pinned equal by the tests.
    overlay_font_size: int = Field(default=13, ge=9, le=28)
    overlay_width: int = Field(default=760, ge=400, le=1600)
    #: When a browser page is already highlighting the read (an in-page
    #: extension reports a `match`), skip opening the card at all - two
    #: cursors for one read is one too many. Off by default: no existing
    #: reader's behaviour changes until they ask for it. See
    #: .kilo/plans/overlay-skip-when-page-highlights.md.
    overlay_skip_when_page_highlights: bool = Field(default=False)
    #: Ease into fast speech (ramp.py). `ramp_threshold` is BOTH the speed
    #: above which the ramp runs and the speed it opens at, because a ramp
    #: that started below the threshold would be slower than the user ever
    #: asked to hear.
    ramp_enabled: bool = Field(default=True)
    ramp_threshold: float = Field(default=ramp.RAMP_THRESHOLD_DEFAULT,
                                  ge=ramp.RAMP_THRESHOLD_MIN, le=ramp.RAMP_THRESHOLD_MAX)
    ramp_seconds: float = Field(default=ramp.RAMP_SECONDS_DEFAULT,
                                ge=ramp.RAMP_SECONDS_MIN, le=ramp.RAMP_SECONDS_MAX)
    #: The two aligner-download answers, kept SERVER-side on purpose (M4).
    #: The model is ONE machine-global file, so a per-browser localStorage
    #: answer split the truth — WebView2 and a real browser each kept their
    #: own — and a decline latched forever in whichever store saw it.
    #: "" = never asked, "yes"/"no" = answered, "n/a" = nothing to offer.
    #: The page can clear either one to re-offer (the hint beside the
    #: checkbox), which is what stops a decline being permanent.
    aligner_consent_launch: str = Field(default="", max_length=8)
    aligner_consent_toggle: str = Field(default="", max_length=8)
    local_model_path: str = Field(default="", max_length=400)
    nim_api_key: str = Field(default="", max_length=400)
    nim_model: str = Field(default=DEFAULT_MODEL, max_length=200)
    nim_prompt: str = Field(default="", max_length=4000)
    nim_prompt_templates: list[str] = Field(default_factory=lambda: ["", "", ""])
    #: The named prompt list and the id of the one being sent. Free-form dicts
    #: here on purpose: _clamp_prompt_templates() is the single gate that
    #: coerces every field, caps the list and rebuilds the two keys above from
    #: it, so a second set of rules in the model could only drift from it.
    prompt_templates: list[dict] = Field(default_factory=list)
    prompt_active: str = Field(default="", max_length=32)
    google_api_key: str = Field(default="", max_length=400)
    google_model: str = Field(default=GOOGLE_DEFAULT_MODEL, max_length=200)
    gcloud_tts_api_key: str = Field(default="", max_length=400)
    gcloud_tts_langs: list[str] | str = Field(default_factory=lambda: ["sk", "en"])
    gcloud_tts_project: str = Field(default="", max_length=100)
    #: Voices left out of the Voice menus. Names only; the voices stay installed.
    hidden_voices: list[str] = Field(default_factory=list, max_length=2000)
    gemini_tts_model: str = Field(default="gemini-3.8-flash-lite-tts", max_length=100)
    gemini_tts_fallback: bool = True
    gemini_tts_style: str = Field(default="", max_length=2000)
    #: More Gemini keys for speech only: a list, or one string split on
    #: spaces, commas or new lines. _clamp_extra_keys() is the one gate.
    gemini_tts_extra_keys: list[str] | str = Field(default_factory=list)
    #: Gemini voices switched ON. Empty by default: every voice starts off.
    summarize_chain: list[dict | str] = Field(default_factory=lambda: [{"id": i, "on": True} for i in CHAIN_LANES])
    openrouter_api_key: str = Field(default="", max_length=400)
    openrouter_model: str = Field(default=OPENROUTER_DEFAULT_MODEL, max_length=200)
    #: The four hotkey bindings the clipboard reader grabs. None (the default,
    #: also what an omitted field means under `exclude_unset=True`) means
    #: "leave the stored bindings alone" - a caller that only wants to change
    #: the speed slider must not silently reset every hotkey to its default.
    #: A partial dict here is a PATCH, not a replacement: `set_settings()`
    #: merges it key by key into whatever is already stored, so changing one
    #: binding never has to know the other three. Shape is checked in
    #: `set_settings()` (400 on an unknown action or a bad value), not here,
    #: so the same one place both routes for hotkeys go through applies it.
    #: Typed as a loose `dict`, not `dict[str, str]`: a wrong-typed value
    #: (123, null) must 400 through `_validate_hotkeys_or_400()` like any
    #: other bad hotkey, not 422 through pydantic before that check ever runs.
    #: The desktop window's tray options - Neutralino shell only. Browser
    #: mode and the Qt UI have no tray, and the toggles say so. The server
    #: only stores the answers; the window reads them live and decides what
    #: a close/minimize/start does. All three default False, which is what
    #: every older settings file already means.
    minimize_to_tray: bool = Field(default=False)
    close_to_tray: bool = Field(default=False)
    start_to_tray: bool = Field(default=False)
    hotkeys: dict | None = None

    @field_validator("summarize_algorithm", mode="before")
    @classmethod
    def _norm_summarize_algorithm(cls, v):
        try:
            vv = str(v).lower() if v is not None else "lsa"
        except Exception:
            return "lsa"
        if vv not in {"lsa", "lex-rank", "lexrank", "text-rank", "textrank", "text_rank", "luhn", "edmundson", "sum-basic", "sumbasic", "kl", "kl-sum", "reduction", "nim", "google", "openrouter", "local", "chain"}:
            return "lsa"
        return vv


@app.get("/api/settings")
def get_settings():
    data = read_settings()
    # never let a browser or proxy hand back an old copy of these
    return Response(
        content=json.dumps({k: data[k] for k in SHARED_KEYS}),
        media_type="application/json",
        headers={"Cache-Control": "no-store"},
    )


def _validate_hotkeys_or_400(hotkeys: dict | None) -> None:
    """400 on a bad `hotkeys` payload. None (not sent) always passes."""
    if hotkeys is None:
        return
    for k, v in hotkeys.items():
        if k not in _HOTKEY_ACTIONS:
            raise HTTPException(400, f"unknown hotkey action: {k}")
        if not isinstance(v, str) or not v.strip() or len(v) > 40:
            raise HTTPException(
                400, f"hotkey for {k} must be 1-40 characters")


@app.post("/api/settings")
def set_settings(req: Settings):
    """Save what the sliders say. The hotkey reader picks it up on its own."""
    engine_for(req.voice)                    # 400 if no engine claims it
    if req.lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {req.lang}")
    for code, name in req.voices.items():
        if code not in LANG_CODES or code == "auto":
            raise HTTPException(400, f"unknown language in voices: {code}")
        engine_for(name)                     # 400 if no engine claims it
    _validate_hotkeys_or_400(req.hotkeys)

    with _settings_lock:
        data = read_settings()
        was_accurate = bool(data.get("word_timing_accurate"))
        sent = req.model_dump(exclude_unset=True)
        # `hotkeys` is a PATCH, not a replacement: merge the sent keys into
        # whatever is already stored so changing one binding leaves the other
        # three untouched, and leave the stored dict alone entirely when the
        # field was not sent at all (per-key merge of nothing is a no-op, but
        # skipping it also skips re-writing an unrelated key back unchanged).
        hotkeys_sent = sent.pop("hotkeys", None)
        data.update(sent)
        if hotkeys_sent is not None:
            merged = dict(data.get("hotkeys") or {})
            merged.update(hotkeys_sent)
            data["hotkeys"] = merged
        # A caller that knows only the old nim_prompt still steers which prompt
        # is active; one that sends prompt_active has already said so itself.
        if "nim_prompt" in sent and "prompt_active" not in sent:
            _adopt_legacy_prompt(data, str(sent["nim_prompt"]))
        _clamp_summarize(data)
        _clamp_hotkeys(data)
        # write beside the real file and swap it in, so a reader never sees
        # half a file
        tmp = SETTINGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, SETTINGS_PATH)
    # m2: accurate mode just went OFF, so give the ~300 MB aligner session
    # back. Nothing will ask for it until the mode returns, and the next
    # align() reloads on demand. Outside the settings lock: unload waits on
    # the aligner's own run lock and must not hold this one while it does.
    if was_accurate and not data.get("word_timing_accurate"):
        try:
            if aligner.unload():
                print("[aligner] accurate mode off — ONNX session unloaded",
                      flush=True)
        except Exception:
            pass
    return {k: data[k] for k in SHARED_KEYS}


# --------------------------------------------------------------------------
# settings profiles - named snapshots of the sliders, saved and reapplied
#
# `profiles.json` is untracked user state (see CLAUDE.md): it is in
# `tests/conftest.py`'s USER_STATE and in .gitignore, and it deliberately has
# no `.bak` - the same reasoning as `mixes.json`. A profile is a handful of
# settings values; rebuilding one costs seconds, so a backup file here would
# only be one more thing that can go stale and lie.
# --------------------------------------------------------------------------

PROFILES_PATH = HERE / "profiles.json"
PROFILES_MAX = 20


def _read_profiles() -> list[dict]:
    """Every saved profile. A missing or broken file is an empty list."""
    try:
        raw = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("items") if isinstance(raw, dict) else None
    return [p for p in items if isinstance(p, dict)] if isinstance(items, list) else []


def _write_profiles(items: list[dict]) -> None:
    """Save the list, written beside the real file and swapped in."""
    tmp = PROFILES_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"items": items}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    os.replace(tmp, PROFILES_PATH)


class ProfileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    settings: dict = Field(default_factory=dict)


@app.get("/api/profiles")
def list_profiles():
    return _no_store({"items": _read_profiles()})


@app.post("/api/profiles")
def save_profile(req: ProfileRequest):
    """Save or overwrite one named snapshot.

    `settings` is validated through the same `Settings` model `/api/settings`
    uses, so a profile can never hold a value that endpoint would refuse - the
    stored snapshot is a whitelist-checked, exclude-unset subset, never the
    caller's raw dict.

    The tray prefs are the one exception, stripped below: they are window
    state, not a reading preset, and applying a saved profile must never
    hide or re-show the window the reader is looking at.
    """
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "profile name must be 1-40 characters")
    try:
        validated = Settings(**req.settings).model_dump(exclude_unset=True)
    except ValidationError as exc:
        raise HTTPException(400, f"invalid settings: {exc}") from exc

    # Stripped from the snapshot only - a normal `/api/settings` POST still
    # carries the tray keys, so the live values are saved as usual. A profile
    # that carried them would let a reading preset move the window.
    for key in ("minimize_to_tray", "close_to_tray", "start_to_tray"):
        validated.pop(key, None)
    items = _read_profiles()
    is_new = not any(p.get("name") == name for p in items)
    if is_new and len(items) >= PROFILES_MAX:
        raise HTTPException(400, f"at most {PROFILES_MAX} saved profiles")
    items = [p for p in items if p.get("name") != name]
    items.append({"name": name, "created": int(time.time()), "settings": validated})
    _write_profiles(items)
    return _no_store({"items": items})


@app.delete("/api/profiles/{name}")
def delete_profile(name: str):
    """Forget one saved profile. The live settings are never touched."""
    items = _read_profiles()
    remaining = [p for p in items if p.get("name") != name]
    if len(remaining) == len(items):
        raise HTTPException(404, f"no saved profile named {name}")
    _write_profiles(remaining)
    return _no_store({"removed": name, "items": remaining})


@app.post("/api/profiles/{name}/apply")
def apply_profile(name: str):
    """Write a saved profile's settings through `set_settings()` itself.

    Reusing the function - not copying its clamps - is the point: whatever
    `/api/settings` does to a payload (the summarize/hotkeys clamps, the
    aligner unload on leaving accurate mode, the legacy-prompt adoption) an
    applied profile gets too, with nothing here able to drift from it.
    """
    items = _read_profiles()
    row = next((p for p in items if p.get("name") == name), None)
    if row is None:
        raise HTTPException(404, f"no saved profile named {name}")
    try:
        req = Settings(**row.get("settings", {}))
    except ValidationError as exc:
        raise HTTPException(400, f"invalid settings: {exc}") from exc
    return set_settings(req)


# --------------------------------------------------------------------------
# pronunciation dictionary - the word list the Dictionary tab edits
# --------------------------------------------------------------------------

MAX_IMPORT_BYTES = 500_000


class PronunciationEntry(BaseModel):
    id: str = ""
    word: str = Field(max_length=200)
    replacement: str = Field(max_length=500)
    case_sensitive: bool = False
    lang: str = "sk"
    enabled: bool = True


class PronunciationDict(BaseModel):
    enabled: bool = True
    entries: list[PronunciationEntry] = Field(default_factory=list)


def _unspeakable(text: str) -> str:
    """Characters the model would choke on, as one string. Empty means fine."""
    if not text:
        return ""
    ok, unsupported = default_engine().validate_text(text)
    return "" if ok else "".join(sorted(set(unsupported)))


def _validated_rows(rows: list[dict]) -> list[dict]:
    """Clean rows or an HTTP 400 saying exactly which one is wrong.

    This is the real guard: `clean_text` runs before respelling, so a bad
    character hidden in a replacement would otherwise sail straight into
    `synthesize()` and turn into a 500.
    """
    if len(rows) > PRONUNCIATION_MAX_ENTRIES:
        raise HTTPException(
            400, f"too many entries ({len(rows)}, max {PRONUNCIATION_MAX_ENTRIES})")

    out: list[dict] = []
    seen: set[tuple[str, bool, str]] = set()
    for i, raw in enumerate(rows):
        word = nfc(raw.get("word")).strip()
        replacement = nfc(raw.get("replacement")).strip()
        if not word:
            raise HTTPException(400, f"row {i + 1}: word is empty")
        if not replacement:
            raise HTTPException(400, f"row {i + 1}: replacement is empty")

        for label, value in (("word", word), ("replacement", replacement)):
            bad = _unspeakable(value)
            if bad:
                raise HTTPException(
                    400,
                    f"row {i + 1}: {label} {value!r} holds characters the model "
                    f"cannot say: {bad}",
                )

        case_sensitive = bool(raw.get("case_sensitive", False))
        lang = str(raw.get("lang") or "sk").strip().lower()
        # one language per row - no wildcard, so a Slovak row cannot fire on
        # English text
        if lang not in LANG_CODES:
            raise HTTPException(
                400, f"row {i + 1}: unknown language {lang!r} - "
                     f"use one of {', '.join(sorted(LANG_CODES))}")
        if lang == "auto":
            raise HTTPException(
                400, f"row {i + 1}: unknown language {lang!r} - dictionary rows cannot use 'auto'")
        key = (word if case_sensitive else word.casefold(), case_sensitive, lang)
        if key in seen:
            raise HTTPException(400, f"row {i + 1}: duplicate word {word!r}")
        seen.add(key)

        out.append({
            "id": str(raw.get("id") or "").strip() or f"e{i}",
            "word": word,
            "replacement": replacement,
            "case_sensitive": case_sensitive,
            "lang": lang,
            "enabled": bool(raw.get("enabled", True)),
        })
    return out


def _no_store(payload: dict) -> Response:
    return Response(
        content=json.dumps(payload, ensure_ascii=False),
        media_type="application/json",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/pronunciation")
def get_pronunciation():
    data = load_dictionary()
    return _no_store({"enabled": data["enabled"], "entries": data["entries"]})


@app.post("/api/pronunciation")
def set_pronunciation(req: PronunciationDict):
    """Replace the whole list. All-or-nothing, so a bad row saves nothing."""
    rows = _validated_rows([e.model_dump() for e in req.entries])
    saved = save_dictionary({"enabled": req.enabled, "version": 1, "entries": rows})
    return _no_store({"enabled": saved["enabled"], "entries": saved["entries"]})


def _rows_from_csv(text: str, lang: str) -> list[dict]:
    import csv

    reader = csv.reader(io.StringIO(text.lstrip("﻿")))
    rows: list[dict] = []
    for cells in reader:
        cells = [c.strip() for c in cells]
        if not cells or not cells[0]:
            continue
        if len(cells) < 2:
            raise HTTPException(400, f"CSV row needs at least word,replacement: {cells}")
        if cells[0].casefold() == "word" and cells[1].casefold() == "replacement":
            continue                                    # header line
        rows.append({
            "word": cells[0],
            "replacement": cells[1],
            "case_sensitive": len(cells) > 2 and cells[2].strip().lower()
            in ("1", "true", "yes"),
            # a file without a language column belongs to the language the
            # Dictionary tab is showing
            "lang": cells[3] if len(cells) > 3 and cells[3] else lang,
        })
    return rows


@app.post("/api/pronunciation/import")
async def import_pronunciation(file: UploadFile = File(...),
                               replace: bool = Form(False),
                               lang: str = Form("sk")):
    """Add rows from a CSV or JSON file. Same validation as a normal save.

    `lang` is the language rows land in when the file does not name one.
    `replace` clears only that language, never the whole list.
    """
    lang = lang.strip().lower()
    if lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {lang}")
    if lang == "auto":
        raise HTTPException(400, f"unknown language: {lang} - dictionary rows cannot use 'auto'")
    raw = await file.read()
    if len(raw) > MAX_IMPORT_BYTES:
        raise HTTPException(400, f"file too big ({len(raw)} bytes, "
                                 f"max {MAX_IMPORT_BYTES})")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1250", errors="replace")   # common for Slovak

    name = (file.filename or "").lower()
    if name.endswith(".json") or text.lstrip()[:1] in ("[", "{"):
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise HTTPException(400, f"not valid JSON: {exc}")
        incoming = parsed.get("entries") if isinstance(parsed, dict) else parsed
        if not isinstance(incoming, list):
            raise HTTPException(400, "JSON must be a list of entries")
        for row in incoming:
            if not isinstance(row, dict):
                raise HTTPException(400, f"entry must be an object: {row!r}")
            row.setdefault("lang", lang)
    else:
        incoming = _rows_from_csv(text, lang)

    if not incoming:
        raise HTTPException(400, "the file holds no entries")

    current = load_dictionary()

    def key_of(e):
        # match _validated_rows' dedup key exactly - word, case_sensitive AND
        # lang. Dropping case_sensitive here would fold a case-sensitive row
        # onto its case-insensitive twin and silently lose one of them before
        # a single imported row is even considered.
        w = nfc(e.get("word")).strip()
        cs = bool(e.get("case_sensitive"))
        return (w if cs else w.casefold(), cs, str(e.get("lang") or lang).strip().lower())

    if replace:
        # clear this language only - the other languages are untouched
        kept = [e for e in current["entries"] if e["lang"] != lang]
        merged = kept + list(incoming)
    else:
        # a word already in that language is overwritten, not doubled
        by_key = {key_of(e): dict(e) for e in current["entries"]}
        for row in incoming:
            k = key_of(row)
            prev = by_key.get(k)
            if prev is None:
                by_key[k] = row
                continue
            # imported rows carry no id, so an overwritten word would otherwise
            # be renumbered - keep the id it already had
            merged_row = {**prev, **row}
            if not str(row.get("id") or "").strip():
                merged_row["id"] = prev.get("id", "")
            by_key[k] = merged_row
        merged = list(by_key.values())

    rows = _validated_rows(merged)
    saved = save_dictionary({"enabled": current["enabled"], "version": 1,
                             "entries": rows})
    return _no_store({"enabled": saved["enabled"], "entries": saved["entries"],
                      "imported": len(incoming)})


@app.get("/api/pronunciation/export")
def export_pronunciation(format: str = "json", lang: str = ""):
    """The whole list, or one language when `lang` names one."""
    data = load_dictionary()
    if lang:
        lang = lang.strip().lower()
        if lang not in LANG_CODES:
            raise HTTPException(400, f"unknown language: {lang}")
        if lang == "auto":
            raise HTTPException(400, f"unknown language: {lang} - dictionary rows cannot use 'auto'")
        data = dict(data,
                    entries=[e for e in data["entries"] if e["lang"] == lang])
    stem = f"pronunciation-{lang}" if lang else "pronunciation"
    if format == "csv":
        import csv

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["word", "replacement", "case_sensitive", "lang"])
        for e in data["entries"]:
            writer.writerow([e["word"], e["replacement"],
                             "true" if e["case_sensitive"] else "false",
                             e["lang"]])
        return Response(
            content="﻿" + buf.getvalue(),          # so Excel reads Slovak
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.csv"',
                     "Cache-Control": "no-store"},
        )
    if format != "json":
        raise HTTPException(400, "format must be json or csv")
    return Response(
        content=json.dumps(data, indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{stem}.json"',
                 "Cache-Control": "no-store"},
    )


class PreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    lang: str = "sk"


@app.post("/api/pronunciation/preview")
def preview_pronunciation(req: PreviewRequest):
    """Show what the text turns into, without making any audio."""
    # caps not applied — preview is respell-only by design
    out, hits = apply_respelling_detailed(req.text, req.lang)
    return _no_store({"input": nfc(req.text), "output": out, "replacements": hits})


class DetectRequest(BaseModel):
    text: str = Field(..., max_length=5000, min_length=1)


@app.get("/api/detect-lang")
def detect_lang_get(text: str = Query(..., max_length=5000)):
    if not text or not text.strip():
        raise HTTPException(400, "text is empty")
    lang, score, debug = detect_lang_detailed(text)
    return _no_store({"text": text, "detected_lang": lang, "score": float(score), "debug": debug})


@app.post("/api/detect-lang")
def detect_lang_post(req: DetectRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(400, "text is empty")
    lang, score, debug = detect_lang_detailed(req.text)
    return _no_store({"text": req.text, "detected_lang": lang, "score": float(score), "debug": debug})


@app.get("/api/config")
def config():
    return {
        "voices": VOICES,
        "languages": [{"code": c, "name": n} for c, n in LANGUAGES],
        "loaded": _supertonic.is_loaded(),
        "backend": _supertonic.backend_name(),
        "gpu_failures": _supertonic.gpu_failures,
        # Which folder this server reads and WRITES. Only a test asks: the
        # live-server tests must refuse to run against a server that owns a
        # different checkout's pronunciation.json — see
        # tests/test_pronunciation_api.py. Localhost-only app, own machine.
        "root": str(HERE.resolve()),
        # The built-in summarizer prompt, so the page can SHOW it instead of
        # leaving an empty box and a placeholder to explain the rule. It is
        # read-only there: typing forks it into a real template.
        "default_prompt": DEFAULT_PROMPT,
        # The DEFAULT value of every Settings field, derived from the model
        # itself (never hand-copied - a hand-written copy drifts). The page
        # uses this to draw a "changed from default" dot and a per-row Reset.
        "setting_defaults": Settings().model_dump(),
        # Whether this PC can change speed beyond the model's own limit at
        # all. Speed above that limit is an ffmpeg atempo pass, so with no
        # working ffmpeg the top of the slider was a promise nothing kept.
        # The page draws the cap from `speed_cap` per engine below and this
        # for the reason and the repair.
        "ffmpeg": ffmpeg_status(),
        # Which engine a bare voice name resolves against. The hotkey lane
        # sends "auto" and lets the server pick, so it has no engine to read a
        # ceiling from until it knows this one.
        "default_engine": engines.default_id(),
        # Everything the voice browser needs, added ahead of item 12 so the
        # API can already speak with any engine. "voices" above stays the
        # Supertonic list the current dropdown expects.
        "engines": [
            {
                "id": eng.id,
                "label": eng.label,
                "version": eng.version,
                "ready": eng.is_ready(),
                "loaded": eng.is_loaded(),
                "backend": eng.backend_name(),
                "capabilities": vars(eng.capabilities),
                # What this engine can really deliver on THIS PC, ffmpeg
                # included or missing. `capabilities` says what the engine
                # can do; these two say what the machine will do with it, so
                # the page never has to re-derive the rule.
                "speed_floor": speed_range_for(eng.capabilities)[0],
                "speed_cap": speed_range_for(eng.capabilities)[1],
                "voices": [
                    {
                        "name": engines.qualify(eng.id, v.id),
                        "id": v.id,
                        "label": v.label or v.id,
                        "languages": list(v.languages),
                        "gender": v.gender,
                        "sample_rate": v.sample_rate or eng.sample_rate,
                        "notes": v.notes,
                        "licences": {
                            part: {"code": lic.code, "url": lic.url, "notes": lic.notes}
                            for part, lic in (
                                ("app", v.licences.app),
                                ("runtime", v.licences.runtime),
                                ("weights", v.licences.weights),
                                ("voice", v.licences.voice),
                            )
                        },
                        "redistributable": v.licences.redistributable(),
                        # Only a blended voice carries this, and the page uses
                        # it for the mix chip, the Edit button and Delete. A
                        # plain voice has no such row, so an older page that
                        # never looks for it draws exactly what it drew before.
                        "mix": ({"a": v.mix_of.a, "b": v.mix_of.b,
                                 "pct": v.mix_of.pct,
                                 "pitch": v.mix_of.pitch}
                                if v.mix_of is not None else None),
                    }
                    for v in eng.voices_with_mixes()
                ],
            }
            for eng in engines.all_engines()
        ],
    }


# --------------------------------------------------------------------------
# item 13: model downloads - resumable, checksummed, pinned, offline-aware
# --------------------------------------------------------------------------

_downloads = downloads.Downloads()
for _asset in [*engines.piper.assets(), *engines.kokoro.assets(),
               *aligner.assets(), *summarize_local.assets()]:
    _downloads.register(_asset)


def _rescan(touched: set[str]) -> None:
    """Let an engine notice files that arrived after it last looked."""
    for engine_id in touched:
        try:
            engines.get(engine_id).rescan()
        except (LookupError, AttributeError):
            pass


# --------------------------------------------------------------------------
# Fetching ffmpeg from inside the app
# --------------------------------------------------------------------------
# A cap that cannot be lifted is the worse half of the fault above it, and
# "go and install ffmpeg yourself" is the weakest lift on offer. `downloads.py`
# already knows how to fetch a large pinned file safely, so this lane is only
# the thread, the progress record and the three routes that drive it.
#
# It is NOT registered with `_downloads`. That registry answers "every file
# each engine needs", and ffmpeg is needed by no engine - every engine speaks
# without it, just not faster than its own limit. A row there would also
# outlive the install: the zip is deleted once it is unpacked, so `present`
# would read False for ever on a machine where ffmpeg works perfectly.
#
# What it DOES borrow is the one-at-a-time rule: a 73 MB fetch racing a model
# download makes both slower and both progress bars useless.
_ffmpeg_job_lock = threading.Lock()
_ffmpeg_job: dict = {"state": "idle", "done": 0, "total": 0, "error": "",
                     "fraction": 0.0}
_ffmpeg_cancel = threading.Event()
_ffmpeg_thread: threading.Thread | None = None


def _ffmpeg_job_note(p) -> None:
    with _ffmpeg_job_lock:
        _ffmpeg_job.update(state=p.state, done=p.done, total=p.total,
                           fraction=round(p.fraction, 4), error=p.error)


def _ffmpeg_job_state() -> dict:
    with _ffmpeg_job_lock:
        return dict(_ffmpeg_job)


def _ffmpeg_install_running() -> bool:
    t = _ffmpeg_thread
    return t is not None and t.is_alive()


def _ffmpeg_payload() -> dict:
    """Everything the notice under the speed slider needs, in one answer."""
    status = ffmpeg_status()
    return {
        "ffmpeg": status,
        "installed_here": ffmpeg_setup.installed() is not None,
        "can_download": ffmpeg_setup.can_download(),
        "offline": downloads.offline(),
        "offline_env": downloads.OFFLINE_ENV,
        "download_mb": ffmpeg_setup.size_mb(),
        "install": _ffmpeg_job_state(),
        "busy": _ffmpeg_install_running(),
        "models_busy": _downloads.busy(),
        "engines": [
            {"id": eng.id,
             "speed_floor": speed_range_for(eng.capabilities)[0],
             "speed_cap": speed_range_for(eng.capabilities)[1]}
            for eng in engines.all_engines()
        ],
    }


@app.get("/api/ffmpeg")
def ffmpeg_state():
    """Is speed capped, why, and what this machine can do about it."""
    return _no_store(_ffmpeg_payload())


@app.post("/api/ffmpeg/recheck")
def ffmpeg_recheck():
    """Ask again whether ffmpeg works, and report the new speed ceiling.

    The whole point of a cap that can be lifted. A reader who has just run
    the repair should not have to restart the app to get their speed back,
    and the button that offers the repair would be a lie without this.
    """
    ffmpeg_status(refresh=True)
    return _no_store(_ffmpeg_payload())


@app.post("/api/ffmpeg/install")
def ffmpeg_install():
    """Fetch and install the pinned LGPL ffmpeg, in the background.

    Answers at once with the same payload `/api/ffmpeg` gives, so the page
    can start drawing a bar without a second call. Every refusal is a 409
    with the reason in it - an install that silently did nothing would be
    indistinguishable from one that is still going.
    """
    global _ffmpeg_thread
    if _downloads.busy():
        # One large download at a time, the rule `downloads.Downloads` already
        # keeps for models. Two of them on a home connection make both slower
        # and both bars meaningless.
        raise HTTPException(409, "a model download is running; try again when it finishes")
    if downloads.offline():
        raise HTTPException(
            409, f"{downloads.OFFLINE_ENV} is set; nothing will be downloaded")
    if ffmpeg_status()["available"]:
        raise HTTPException(409, "ffmpeg already works here")

    def run():
        try:
            ffmpeg_setup.install(_ffmpeg_job_note, _ffmpeg_cancel.is_set)
        except downloads.DownloadError as exc:
            # Every failure lands on "no ffmpeg", never on a broken app: the
            # cap simply stays where it was and the reason is now a sentence
            # the reader can act on.
            with _ffmpeg_job_lock:
                _ffmpeg_job.update(state="failed", error=str(exc))
            print(f"[ffmpeg] install failed: {exc}", flush=True)
            return
        except Exception as exc:                  # never leave the lane silent
            with _ffmpeg_job_lock:
                _ffmpeg_job.update(state="failed", error=f"unexpected: {exc}")
            print(f"[ffmpeg] install failed: {exc}", flush=True)
            return
        # The probe is the verdict, not the copy: an install that finished and
        # still will not run must not lift the cap.
        status = ffmpeg_status(refresh=True)
        with _ffmpeg_job_lock:
            if status["available"]:
                _ffmpeg_job.update(state="done", fraction=1.0, error="")
            else:
                _ffmpeg_job.update(state="failed",
                                   error=status.get("detail", "it still will not run"))

    with _ffmpeg_job_lock:
        # The running check and starting the thread that answers it must be one
        # atomic step under the same lock `run()` reports through - otherwise two
        # requests arriving together can both pass the check before either sets
        # _ffmpeg_thread, and both start an install.
        if _ffmpeg_install_running():
            raise HTTPException(409, "an ffmpeg install is already running")
        _ffmpeg_cancel.clear()
        _ffmpeg_job.update(state="waiting", done=0, total=ffmpeg_setup.ZIP_BYTES,
                           fraction=0.0, error="")
        _ffmpeg_thread = threading.Thread(target=run, name="ffmpeg-install", daemon=True)
        _ffmpeg_thread.start()
    return _no_store(_ffmpeg_payload())


@app.post("/api/ffmpeg/cancel")
def ffmpeg_cancel():
    """Stop the install. The `.part` stays, so resuming is cheap."""
    _ffmpeg_cancel.set()
    return _no_store({"cancelled": True})


@app.get("/api/models")
def models():
    """Every file each engine needs, and whether it is really here.

    "present" is not the same claim as "verified": a file with no published
    checksum is trusted by its size alone, and this says so rather than
    implying more. `offline` being true means nothing will be fetched.
    """
    return _no_store({
        "offline": downloads.offline(),
        "offline_env": downloads.OFFLINE_ENV,
        "busy": _downloads.busy(),
        "cache_root": str(downloads.CACHE_ROOT),
        "free_bytes": downloads.free_bytes(downloads.CACHE_ROOT),
        "assets": _downloads.status(),
    })


# NIM model picker: cache the live /v1/models answer per key for 5 minutes
_nim_models_cache: dict = {}          # api_key -> (fetched_at, [ids])
_NIM_MODELS_TTL = 300.0


@app.get("/api/nim/models")
def nim_models():
    """Live NIM model ids for the picker; curated fallback without a key."""
    s = read_settings()
    key = s.get("nim_api_key", "")
    if downloads.offline():
        return _no_store({"models": FALLBACK_MODELS, "source": "fallback", "offline": True})
    if not key:
        return _no_store({"models": FALLBACK_MODELS, "source": "fallback", "offline": False})
    hit = _nim_models_cache.get(key)
    if hit and (time.time() - hit[0]) < _NIM_MODELS_TTL:
        return _no_store({"models": hit[1], "source": "cache", "offline": False})
    try:
        from summarize_nim import list_models
        ids = list_models(key)
    except Exception as exc:
        return _no_store({"models": FALLBACK_MODELS, "source": "fallback",
                          "offline": False, "warning": str(exc)})
    _nim_models_cache[key] = (time.time(), ids)
    return _no_store({"models": ids, "source": "live", "offline": False})


def _local_lane(settings: dict | None = None):
    """The offline lane with the user's chosen model path already applied.

    Every entry point goes through this. The module deliberately holds no
    opinion about settings - it is a pure module - so somebody has to hand it
    the path, and doing that in one place is why a saved path cannot be live
    in one endpoint and stale in another.
    """
    import summarize_local as sl
    s = settings if settings is not None else read_settings()
    sl.set_model_override(str(s.get("local_model_path", "") or ""))
    return sl


@app.get("/api/summarize/local/status")
def local_llm_status():
    """Is the offline summarizer usable, and is it already warm?

    The card needs both answers: "installed" decides whether to offer the
    download, "running" decides whether the next summary pays the 8 s model
    load on top of its own work.
    """
    sl = _local_lane()
    return _no_store({
        "model_path": str(sl.model_path()),
        "installed": sl.installed(),
        "running": sl._server.alive() or sl._server._healthy(),
        "model": sl.MODEL_NAME,
        "llama_build": sl.installed_build(),
        # Two detail blocks so a screen can name the model and the runtime
        # without a second call and without the network: which file, whose it
        # is, which build, and what day that build was published.
        "model_info": sl.model_info(),
        "llama": sl.build_info(),
        "assets": downloads.verify(sl.assets()),
    })


class LocalModelRequest(BaseModel):
    path: str = Field(default="", max_length=400)
    verify: bool = Field(default=False)


@app.get("/api/summarize/local/models")
def local_model_candidates():
    """GGUF files already on this machine that could serve as the model.

    A 2.7 GB download is worth not repeating, and the file is only ever read,
    so an Ollama blob or an LM Studio copy can be used where it already sits.
    Scans only when asked: walking a drive behind the user's back is not this
    endpoint's business.
    """
    sl = _local_lane()
    return _no_store({"current": str(sl.model_path()),
                      "candidates": sl.find_existing_models()})


@app.post("/api/summarize/local/model")
def local_model_set(req: LocalModelRequest):
    """Check a path and, if it holds up, save it. A blank path resets to ours.

    Validation is the point: the alternative is saving a bad path and finding
    out 8 seconds into the first summary. `verify` additionally hashes the
    file, which takes about ten seconds for 2.7 GB, so the caller opts in.
    """
    sl = _local_lane()
    path = (req.path or "").strip()
    row = {"path": "", "ok": True, "why": "back to the managed copy",
           "bytes": 0, "is_pinned_model": False, "verified": False}
    if path:
        row = sl.check_model_file(path, verify=req.verify)
        if not row["ok"]:
            raise HTTPException(400, row["why"])
    # Same locked, clamped, atomic write /api/settings uses: a reader must
    # never see half a settings file, and the clamp is what keeps this one
    # field honest alongside all the others.
    with _settings_lock:
        data = read_settings()
        data["local_model_path"] = path
        _clamp_summarize(data)
        tmp = SETTINGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, SETTINGS_PATH)
    sl.set_model_override(path)
    sl.stop_server()          # the old model is loaded; the next call reloads
    row["current"] = str(sl.model_path())
    return _no_store(row)


@app.get("/api/summarize/local/llama")
def local_llama_version():
    """Installed llama.cpp build against the newest published one.

    Separate from /api/models on purpose: that report must answer offline,
    and this one asks GitHub. A machine that cannot reach GitHub gets a
    `warning` and keeps summarizing - never an error.
    """
    import summarize_local as sl
    return _no_store(sl.update_available())


@app.post("/api/summarize/local/llama/update")
def local_llama_update():
    """Fetch, verify and install a newer llama.cpp.

    Worth offering rather than pinning forever: this lane's entire cost is
    prefill and decode, and that is exactly what llama.cpp keeps making
    faster. The update is verified against GitHub's own published sha256, and
    a build that publishes none is refused rather than installed on trust.
    """
    import summarize_local as sl
    try:
        return _no_store(sl.update_llama())
    except sl.LocalError as exc:
        raise HTTPException(409, str(exc))
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.post("/api/summarize/local/preload")
def local_llm_preload():
    """Load the model now, so the first summary does not wait for it.

    Measured: cold, the first spoken sentence lands at ~55 s because load and
    prefill run back to back. Warm, it lands at ~26 s. Called when the
    Summarization card is opened with the offline lane selected.
    """
    sl = _local_lane()
    try:
        seconds = sl.preload()
    except Exception as exc:
        raise HTTPException(503, str(exc))
    return _no_store({"seconds": round(seconds, 2), "model": sl.MODEL_NAME})


# Google model picker: cache the live /v1beta/models answer per key for 5 minutes
_google_models_cache: dict[str, tuple[float, list[str]]] = {}
_GOOGLE_MODELS_TTL = 300.0


@app.get("/api/google/models")
def google_models():
    """Live Google model ids for the picker; curated fallback without a key."""
    s = read_settings()
    key = s.get("google_api_key", "")
    if downloads.offline():
        return _no_store({"models": GOOGLE_FALLBACK_MODELS, "source": "fallback", "offline": True})
    if not key:
        return _no_store({"models": GOOGLE_FALLBACK_MODELS, "source": "fallback", "offline": False})
    hit = _google_models_cache.get(key)
    if hit and (time.time() - hit[0]) < _GOOGLE_MODELS_TTL:
        return _no_store({"models": hit[1], "source": "cache", "offline": False})
    try:
        from summarize_google import list_google_models
        ids = list_google_models(key)
    except Exception as exc:
        return _no_store({"models": GOOGLE_FALLBACK_MODELS, "source": "fallback",
                          "offline": False, "warning": str(exc)})
    _google_models_cache[key] = (time.time(), ids)
    return _no_store({"models": ids, "source": "live", "offline": False})


@app.get("/api/google-tts/usage")
def google_tts_usage():
    """This month's Google TTS characters per tier, against the app's limit."""
    from cloud_quota import QuotaUnreadable
    try:
        out = _google_quota.usage()
    except QuotaUnreadable as exc:
        return _no_store({"error": str(exc)})
    s = read_settings()
    out["voices"] = len(_google_tts.list_voices())
    out["key_set"] = bool(str(s.get("gcloud_tts_api_key", "")).strip())
    out["project"] = _gcloud_project_id(s.get("gcloud_tts_project"))
    return _no_store(out)


@app.get("/api/gemini-tts/usage")
def gemini_tts_usage():
    """Today's Gemini requests per model (Pacific day), against the free limit."""
    from cloud_quota import QuotaUnreadable
    from engines.gemini_tts import MODELS
    try:
        out = _gemini_tts.usage()
    except QuotaUnreadable as exc:
        return _no_store({"error": str(exc)})
    out["models"] = [{"id": m, "label": label} for m, label in MODELS.items()]
    return _no_store(out)


def _clamp_extra_keys(value, main_key: str = "") -> list[str]:
    """Extra Gemini speech keys: at most 10, each at most 400 chars, no
    repeats and never the main key again. Accepts a list or one string."""
    if isinstance(value, str):
        value = re.split(r"[\s,;]+", value)
    if not isinstance(value, list):
        value = []
    main = str(main_key or "").strip()
    out: list[str] = []
    for k in value:
        k = str(k or "").strip()[:400]
        if k and k != main and k not in out:
            out.append(k)
    return out[:10]


def _gcloud_project_id(value) -> str:
    """A Google Cloud project id, or "" (6-30 of a-z 0-9 -, starts with a letter)."""
    v = str(value or "").strip().lower()
    return v if re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", v) else ""


#: The Console pages the settings links open. Built here, never from the
#: request, so the endpoint below cannot be made to open an arbitrary URL.
GOOGLE_CONSOLE_PAGES = {
    # Cost per SKU; the free characters show as usage with a matching credit.
    "billing": "https://console.cloud.google.com/billing/reports",
    # Requests and errors of the Text-to-Speech API over time.
    "traffic": "https://console.cloud.google.com/apis/api/texttospeech.googleapis.com/metrics",
}


def _from_own_page(request: Request) -> bool:
    """False for a request a browser marks as sent by another site.

    Browsers send Sec-Fetch-Site and, on a POST, Origin; a tool like curl
    sends neither and is a local user anyway, so a missing header passes."""
    if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return False
    origin = request.headers.get("origin")
    if origin and origin != "null":
        from urllib.parse import urlsplit
        host = urlsplit(origin).hostname or ""
        return host in ("127.0.0.1", "localhost", "::1")
    return True


@app.post("/api/google-tts/console/{page}")
def google_tts_open_console(page: str, request: Request):
    """Open a Google Cloud Console page in the system browser.

    The desktop window has no os.open in its allow list, so a plain link
    would open inside the app window (or nowhere); the server opens it.
    Only the app's own page may ask: any web site can send a simple POST to
    127.0.0.1, and this one opens a window on the desktop."""
    if not _from_own_page(request):
        raise HTTPException(403, "only the app's own page can open this")
    url = GOOGLE_CONSOLE_PAGES.get(page)
    if not url:
        raise HTTPException(404, "unknown page")
    project = _gcloud_project_id(read_settings().get("gcloud_tts_project"))
    if project:
        url += "?project=" + project
    import webbrowser
    webbrowser.open(url)
    return _no_store({"url": url})


@app.post("/api/google-tts/voices")
def google_tts_refresh_voices():
    """Fetch Google's voice list (free: it costs no characters) into a file."""
    from engines.google_tts import GoogleTTSError, fetch_voices
    key = str(read_settings().get("gcloud_tts_api_key", "")).strip()
    if not key:
        raise HTTPException(400, "set the Google Cloud TTS key first")
    try:
        rows = fetch_voices(key)
    except GoogleTTSError as exc:
        raise HTTPException(502, str(exc))
    tmp = GOOGLE_TTS_VOICES_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    os.replace(tmp, GOOGLE_TTS_VOICES_PATH)
    return _no_store({"fetched": len(rows), "shown": len(_google_tts.list_voices())})


# OpenRouter model picker: the /v1/models list is public, so it is fetched with
# or without a key. One cached answer per key, 5 minutes, like the other lanes.
_openrouter_models_cache: dict[str, tuple[float, list[str]]] = {}
_OPENROUTER_MODELS_TTL = 300.0


@app.get("/api/openrouter/models")
def openrouter_models():
    """Live OpenRouter model ids for the picker; curated fallback when offline."""
    s = read_settings()
    key = s.get("openrouter_api_key", "")
    if downloads.offline():
        return _no_store({"models": OPENROUTER_FALLBACK_MODELS, "source": "fallback", "offline": True})
    hit = _openrouter_models_cache.get(key)
    if hit and (time.time() - hit[0]) < _OPENROUTER_MODELS_TTL:
        return _no_store({"models": hit[1], "source": "cache", "offline": False})
    try:
        from summarize_openrouter import list_openrouter_models
        ids = list_openrouter_models(key)
    except Exception as exc:
        return _no_store({"models": OPENROUTER_FALLBACK_MODELS, "source": "fallback",
                          "offline": False, "warning": str(exc)})
    _openrouter_models_cache[key] = (time.time(), ids)
    return _no_store({"models": ids, "source": "live", "offline": False})


class DownloadRequest(BaseModel):
    names: list[str] = Field(default_factory=list)
    engine: str = ""


@app.post("/api/models/download")
def models_download(req: DownloadRequest):
    """Start fetching. Either name the files, or name an engine to get its set."""
    names = list(req.names)
    if req.engine:
        names += [a.name for a in _downloads.assets(req.engine) if not a.present()]
    if not names:
        raise HTTPException(400, "nothing to download: give names or an engine")

    try:
        _downloads.start(names, on_finish=_rescan)
    except downloads.OfflineError as exc:
        raise HTTPException(409, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _no_store({"started": names, "busy": _downloads.busy()})


@app.post("/api/models/cancel")
def models_cancel():
    """Stop the running download. Its `.part` stays, so resume is cheap."""
    _downloads.cancel()
    return _no_store({"cancelled": True})


# --------------------------------------------------------------------------
# item 18: packs - the unit a user installs, keeps, or removes
# --------------------------------------------------------------------------
#
# A layer on top of the file rows above, never a replacement: `/api/models`
# and `/api/models/download` are untouched, and they are still the only place
# that says "unpinned, trusted by size only". `packs.py` explains the shape.


def _pack_list() -> list[packs.Pack]:
    """Every pack, from the one download registry this process owns."""
    return packs.build(_downloads)


def _engine_in_use(engine_id: str) -> bool:
    """Is a job speaking with this engine right now?

    Reads `_jobs` directly rather than calling `jobs()`: building the manager
    is a side effect, and asking "is anything running" must not be the thing
    that starts one up.
    """
    manager = _jobs
    if manager is None:
        return False
    default = engines.default_id()
    for row in manager.list():
        if row.get("status") not in ("running", "queued", "pausing"):
            continue
        voice = row.get("voice") or ""
        owner = voice.partition(":")[0] if ":" in voice else default
        if owner == engine_id:
            return True
    return False


@app.get("/api/packs")
def list_packs():
    """The library: one row per pack, installed or not.

    Cheap by contract - `stat()` only, nothing hashed - because the Voices tab
    draws this on every visit. `/api/models` is where a checksum is read.
    """
    return _no_store({
        "offline": downloads.offline(),
        "offline_env": downloads.OFFLINE_ENV,
        "busy": _downloads.busy(),
        "cache_root": str(downloads.CACHE_ROOT),
        "free_bytes": downloads.free_bytes(downloads.CACHE_ROOT),
        "packs": [p.as_dict() for p in _pack_list()],
    })


@app.post("/api/packs/{pack_id}/install")
def install_pack(pack_id: str):
    """Fetch whatever this pack is still missing, through the same machinery."""
    try:
        pack = packs.get(pack_id, _downloads)
    except packs.UnknownPack as exc:
        raise HTTPException(404, str(exc)) from exc

    names = packs.missing_asset_names(pack, _downloads)
    if not names:
        return _no_store({"started": [], "busy": _downloads.busy(),
                          "already_installed": True})
    try:
        _downloads.start(names, on_finish=_rescan)
    except downloads.OfflineError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _no_store({"started": names, "busy": _downloads.busy()})


class PackRemoveRequest(BaseModel):
    """`confirm` is required and defaults to False on purpose.

    A removal is the one irreversible thing this app does to a download, so
    the caller has to say so out loud. The page asks first and names what it
    frees; this is the half that cannot be forgotten by a UI change.
    """
    confirm: bool = False


@app.post("/api/packs/{pack_id}/remove")
def remove_pack(pack_id: str, req: PackRemoveRequest):
    """Delete exactly this pack's files. `clipboard.json` is never opened."""
    try:
        result = packs.remove(pack_id, _downloads, confirm=req.confirm,
                              in_use=_engine_in_use,
                              rescan=lambda engine_id: _rescan({engine_id}))
    except packs.UnknownPack as exc:
        raise HTTPException(404, str(exc)) from exc
    except packs.NeedsConfirm as exc:
        raise HTTPException(400, str(exc)) from exc
    except packs.PackBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except packs.PackError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _no_store(result)


# --------------------------------------------------------------------------
# saved voice mixes
#
# Three small routes, and none of them touch `clipboard.json`. A mix name is
# its own recipe (see `engines/base.py`), so this list only decides which
# blends get a card and a label - which is what makes DELETE harmless.
# --------------------------------------------------------------------------

class MixRequest(BaseModel):
    engine: str = "supertonic"
    a: str = Field(min_length=1, max_length=64)
    #: Empty = a solo recipe (`M2~-3`): voice A alone, pitch-shifted.
    b: str = Field(default="", max_length=64)
    pct: int = Field(default=0, ge=0, le=100)
    label: str = Field(default="", max_length=mixes.MAX_LABEL)
    #: Semitones, minus = lower, in half steps. Range is checked by
    #: `parse_mix`, so the refusal names the rule instead of a pydantic 422.
    pitch: float = 0.0


def _mix_row(row: dict) -> dict:
    """One stored row as the page wants it: the voice name spelled out."""
    mix = engines.Mix(row["a"], row["b"], row["pct"], row["label"],
                      row.get("pitch", 0.0))
    return {**row, "name": mixes.key(row["engine"], mix), "id": mix.id}


@app.get("/api/mixes")
def list_mixes():
    """Every saved mix. The voice records themselves come from /api/config."""
    return _no_store({"mixes": [_mix_row(r) for r in mixes.read()]})


@app.post("/api/mixes")
def save_mix(req: MixRequest):
    """Save one blend, or rename one that already exists.

    Every refusal here is a 400 that names the reason, because each one is a
    different mistake and a single "bad request" would leave the page unable
    to say which. The parents are checked against `list_voices()` and not
    `voices()` on purpose: a mix of a mix is not allowed, and refusing it here
    is friendlier than letting `parse_mix()` silently decline the name later.
    """
    try:
        eng = engines.get(req.engine)
    except LookupError as exc:
        raise HTTPException(400, str(exc)) from exc
    # Pitch alone works on every engine (an ffmpeg pass on the clip); only a
    # blend needs an engine whose voices can be averaged.
    if req.b.strip() and not eng.capabilities.can_mix:
        raise HTTPException(400, f"{eng.label} voices cannot be mixed; "
                                 "a pitch change on one voice can be saved")

    tail = engines.pitch_tail(req.pitch)
    recipe = (f"{req.a}{tail}" if not req.b.strip()
              else f"{req.a}+{req.b}@{req.pct}{tail}")
    mix = engines.parse_mix(recipe)
    if mix is None:
        raise HTTPException(
            400, "a mix needs two different voices of the same engine and a "
                 "percentage from 0 to 100, or one voice and a pitch; a pitch "
                 f"runs from -{engines.PITCH_MAX:g} to +{engines.PITCH_MAX:g} "
                 "semitones in half steps")
    installed = {v.id for v in eng.list_voices()}
    missing = [v for v in (mix.a, mix.b) if v and v not in installed]
    if missing:
        raise HTTPException(400, f"not installed: {', '.join(missing)}")

    rows = mixes.read()
    named = engines.Mix(mix.a, mix.b, mix.pct, req.label.strip(), mix.pitch)
    # The "list is full" rule lives in `mixes.add()` alone. This route used to
    # carry its own copy of it, which is one rule in two places waiting to
    # drift - and a rename must not be refused, which is the half a copy here
    # is most likely to get wrong.
    try:
        saved = mixes.write(mixes.add(rows, req.engine, named))
    except mixes.MixesFull as exc:
        raise HTTPException(400, str(exc)) from exc
    _push_mixes(saved)
    return _no_store({"mixes": [_mix_row(r) for r in saved],
                      "name": mixes.key(req.engine, mix)})


@app.delete("/api/mixes/{name}")
def delete_mix(name: str):
    """Forget one saved mix. Nothing else is touched, ever.

    Not the settings, not the per-language map, not the audio cache, not the
    history. A setting that still names this mix keeps speaking, because the
    name is the recipe - so this is closer to removing a bookmark than to
    removing a voice, and needs no undo file to be safe.

    404 when no row matched, so a double-click on Delete is visible as what it
    is rather than reported as a second successful removal.
    """
    rows, removed = mixes.remove(mixes.read(), name)
    if not removed:
        raise HTTPException(404, f"no saved mix named {name}")
    saved = mixes.write(rows)
    _push_mixes(saved)
    return _no_store({"removed": name,
                      "mixes": [_mix_row(r) for r in saved]})


class PhonemeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    lang: str = "sk"
    voice: str = ""


@app.post("/api/phonemes")
def phonemes(req: PhonemeRequest):
    """How the text would actually be pronounced, in IPA.

    Item 8's stated payoff. Piper phonemises through espeak-ng, so its
    adapter can simply hand the phonemes over; Supertonic and Kokoro cannot,
    and say so through `capabilities.phonemes`. This is what the Dictionary
    tab needs to show a user why a word comes out wrong: a respelling that
    looks right can still phonemise to something else entirely.

    With no `voice`, the first engine that can answer for that language does.
    That is deliberately not "the default engine": the default one cannot do
    this at all, and returning nothing when another installed engine has the
    answer would be unhelpful.
    """
    lang = (req.lang or "sk").strip().lower()
    if lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {req.lang}")

    candidates = [engine_for(req.voice)] if req.voice else list(engines.all_engines())
    tried: list[str] = []
    for eng in candidates:
        if not eng.capabilities.phonemes:
            tried.append(eng.id)
            continue
        out = eng.phonemise(req.text, lang)
        if out:
            return _no_store({"text": req.text, "lang": lang, "engine": eng.id,
                              "phonemes": out})
        tried.append(eng.id)

    raise HTTPException(
        404,
        f"no installed engine can phonemise {lang!r} "
        f"(tried: {', '.join(tried) or 'none'}). Piper can, so installing a "
        f"{lang} Piper voice would answer this.")


@app.get("/api/cache")
def cache_stats():
    """How much audio is cached, and where it lives."""
    return _no_store(audio_cache.stats())


@app.post("/api/cache/clear")
def cache_clear():
    """Throw away every cached clip. Only costs you the next re-synthesis."""
    return _no_store({"deleted": audio_cache.clear(), **audio_cache.stats()})


# --------------------------------------------------------------------------
# Is the hotkey lane alive? (see speak_clipboard.start_heartbeat)
#
# The hotkeys used to live in a second process, `pythonw speak_clipboard.py`,
# which this server could not see. So a dead reader and a healthy page looked
# exactly alike, and the only way to find out was to press a key and hear
# nothing. They now run as a thread of this process (the "hotkeys" thread,
# speak_clipboard.start_in_server), but the lane can still die or lose its
# keys, and SUPERTONIC_HOTKEYS_EXTERNAL=1 brings the second process back.
#
# The reader therefore still reports in, and this holds the last report. Memory only:
# a restarted server learns the truth again within one beat, and a fact this
# short-lived has no business in a file - the first rule in CLAUDE.md is about
# what writes to user state.
# --------------------------------------------------------------------------

#: A missed beat is not a death. The reader is called dead only after this
#: many of its own intervals have passed with nothing.
HOTKEY_BEAT_GRACE = 2.5

_hotkeys_lock = threading.Lock()
_hotkeys_beat: dict = {}


class HotkeyBeat(BaseModel):
    """One report from the hotkey lane. Every field is optional on purpose:
    an older reader that only knows how to say "I am here" still lights the
    lamp, it just cannot list its keys."""

    pid: int = 0
    interval: float = 10.0
    hotkeys: dict[str, str] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)
    leaving: bool = False

    @field_validator("interval")
    @classmethod
    def _sane_interval(cls, v: float) -> float:
        # It is the grace period's unit, so an absurd one would keep a dead
        # reader lit for ever.
        return max(1.0, min(120.0, float(v)))

    @field_validator("hotkeys")
    @classmethod
    def _small_map(cls, v: dict) -> dict:
        return {str(k)[:32]: str(x)[:32] for k, x in list(v.items())[:8]}

    @field_validator("missing")
    @classmethod
    def _small_list(cls, v: list) -> list:
        return [str(x)[:32] for x in v[:8]]


@app.post("/api/hotkeys/alive")
def hotkeys_alive(req: HotkeyBeat):
    """The hotkey lane checking in. `leaving` is its goodbye."""
    with _hotkeys_lock:
        _hotkeys_beat.clear()
        if not req.leaving:
            _hotkeys_beat.update(req.model_dump(exclude={"leaving"}))
            _hotkeys_beat["at"] = time.time()
    return {"ok": True}


@app.get("/api/hotkeys/status")
def hotkeys_status():
    """Is the hotkey lane alive, and which keys did it actually grab?

    `reason` is always a sentence a reader can act on. "Never reported" and
    "stopped reporting" are different facts and must not both read as "off".
    """
    with _hotkeys_lock:
        beat = dict(_hotkeys_beat)
    if not beat:
        return _no_store({
            "alive": False, "seconds_ago": None, "pid": 0,
            "hotkeys": {}, "missing": [],
            "reason": "No hotkey reader has reported to this server.",
        })
    ago = max(0.0, time.time() - float(beat.get("at", 0.0)))
    interval = float(beat.get("interval") or 10.0)
    alive = ago <= interval * HOTKEY_BEAT_GRACE
    missing = list(beat.get("missing") or [])
    if not alive:
        reason = f"No word from the hotkey reader for {int(ago)}s."
    elif missing:
        reason = ("Running, but these keys are held by another program: "
                  + ", ".join(missing) + ".")
    else:
        reason = "Running."
    return _no_store({
        "alive": alive, "seconds_ago": round(ago, 1),
        "pid": int(beat.get("pid") or 0),
        "hotkeys": dict(beat.get("hotkeys") or {}),
        "missing": missing, "reason": reason,
    })


# --------------------------------------------------------------------------
# Read inbox - the browser extension's "read this article" hands its text to
# the hotkey lane, so an article is read with the same card, pause and stop
# keys as Ctrl+Alt+S. The lane long-polls; the server only holds ONE item,
# because a read asked for twice should be the newer one, never both.
# Memory only, like `_hotkeys_beat`. No CORS: only the extension's service
# worker (exempt through host_permissions) and the lane itself call these.
# --------------------------------------------------------------------------

#: An item nobody took within this many seconds was asked for while the lane
#: was stuck; reading it later would surprise the user, so it is dropped.
READ_INBOX_TTL = 20.0

_read_inbox_cond = threading.Condition()
_read_inbox: dict = {}


class ReadTextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    #: display-only shape for the reading card, see Reader._markup_for
    html: str = Field(default="", max_length=2_000_000)
    title: str = Field(default="", max_length=500)
    url: str = Field(default="", max_length=2000)


@app.post("/api/read-text")
def read_text(req: ReadTextRequest):
    """Queue *text* for the hotkey lane. 503 when no lane is listening."""
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is empty")
    status = json.loads(hotkeys_status().body)
    if not status["alive"]:
        raise HTTPException(503, status["reason"])
    item = {"id": uuid.uuid4().hex[:12], "text": text, "html": req.html,
            "title": req.title, "url": req.url, "at": time.time()}
    with _read_inbox_cond:
        _read_inbox.clear()
        _read_inbox.update(item)
        _read_inbox_cond.notify_all()
    return {"ok": True, "id": item["id"], "chars": len(text)}


@app.get("/api/read-inbox")
def read_inbox(wait: float = Query(default=25.0, ge=0.0, le=55.0)):
    """The lane's long poll. The item, or 204 after *wait* seconds of nothing.

    Taking the item empties the slot: there is one lane, and a read handed
    out twice would be heard twice.
    """
    deadline = time.monotonic() + wait
    with _read_inbox_cond:
        while True:
            if _read_inbox:
                item = dict(_read_inbox)
                _read_inbox.clear()
                if time.time() - item["at"] <= READ_INBOX_TTL:
                    return _no_store(item)
                continue
            left = deadline - time.monotonic()
            if left <= 0:
                return Response(status_code=204, headers={"Cache-Control": "no-store"})
            _read_inbox_cond.wait(left)


# --------------------------------------------------------------------------
# Now-playing channel - the hotkey lane reports where it is in a read, so an
# in-page highlight extension can light the sentence and word without a
# second copy of the word-timing maths. Memory only, like `_hotkeys_beat`:
# a fact this short-lived has no business in a file. No CORS - deliberate,
# see .kilo/plans/in-page-highlight-extension.md.
# --------------------------------------------------------------------------

_now_lock = threading.Lock()
_now_playing: dict = {}
_now_subscribers: set = set()


class NowPlaying(BaseModel):
    """One report from the hotkey lane about the read in progress.

    `session` is a short opaque id, one per read - it is how a late
    `segment` from a finished read is recognised and dropped.
    """

    event: Literal["start", "segment", "stop", "match", "pause", "resume"]
    session: str
    segments: list[str] = Field(default_factory=list)
    display: list[str] = Field(default_factory=list)
    index: int | None = None
    duration: float | None = None
    words: list[str] = Field(default_factory=list)
    #: Optional real word times for a `segment`: `{w, start, end}` seconds
    #: from the forced aligner. Empty means "none yet" - the page estimates.
    rows: list[dict] = Field(default_factory=list)
    at: float | None = None
    matched: int | None = None
    segments_total: int | None = None

    @field_validator("session")
    @classmethod
    def _short_session(cls, v: str) -> str:
        return str(v)[:64]


def _now_playing_fanout(payload: dict) -> None:
    """Push `payload` to every subscriber queue; drop it for a full one
    rather than block the poster."""
    for q in list(_now_subscribers):
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass


@app.post("/api/now-playing")
async def post_now_playing(req: NowPlaying):
    """Where the hotkey lane is now. Memory only, like `_hotkeys_beat`.

    It is `async` on purpose, and that is not style. `asyncio.Queue` is not
    thread safe: `put_nowait` from FastAPI's threadpool would fill the queue
    without waking the coroutine waiting on it, and the event would sit there
    until the next timeout. Running on the loop thread wakes the waiter at
    once, which is what lets the reader poll a second apart instead of 30 ms.
    """
    payload = req.model_dump()
    with _now_lock:
        if req.event == "start":
            _now_playing.clear()
            _now_playing["start"] = payload
            _now_playing["session"] = req.session
        elif req.event == "segment":
            if req.session != _now_playing.get("session"):
                return {"ok": True}  # late event from a finished read
            _now_playing["segment"] = payload
        elif req.event == "match":
            if req.session != _now_playing.get("session"):
                return {"ok": True}  # late event from a finished read
            _now_playing["match"] = payload
            _now_playing["match_at"] = time.time()
        elif req.event in ("pause", "resume"):
            if req.session != _now_playing.get("session"):
                return {"ok": True}  # late event from a finished read
            _now_playing["pause"] = payload
        elif req.event == "stop":
            _now_playing.clear()
    _now_playing_fanout(payload)
    return {"ok": True}


async def _now_playing_stream():
    """Replay the last `start`/`segment` on connect, then stream new events.

    Same shape as `_tab_event_stream` (app.py:5682): a queue per client, a
    ping keepalive on the same cadence, and the queue always leaves the
    subscriber set in `finally` so a dropped client never leaks memory.
    """
    q: asyncio.Queue = asyncio.Queue(maxsize=32)
    with _now_lock:
        _now_subscribers.add(q)
        replay = [_now_playing[k] for k in ("start", "segment", "pause") if k in _now_playing]
    try:
        for payload in replay:
            yield f"event: now-playing\ndata: {json.dumps(payload)}\n\n"
        last_beat = time.monotonic()
        while True:
            try:
                payload = await asyncio.wait_for(q.get(), timeout=1.0)
                yield f"event: now-playing\ndata: {json.dumps(payload)}\n\n"
                last_beat = time.monotonic()
            except asyncio.TimeoutError:
                if time.monotonic() - last_beat >= 15.0:
                    yield ": ping\n\n"           # keepalive, not a client event
                    last_beat = time.monotonic()
    finally:
        with _now_lock:
            _now_subscribers.discard(q)


@app.get("/api/now-playing")
def get_now_playing():
    return StreamingResponse(
        _now_playing_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/now-playing/state")
def get_now_playing_state():
    """Plain-JSON snapshot of the last `match` report, for a client that
    wants one answer instead of an SSE subscription. `match_at` is what
    tells "no report yet" (`null`) apart from "reported zero"."""
    with _now_lock:
        match = _now_playing.get("match")
        pause = _now_playing.get("pause")
        return {
            "listeners": len(_now_subscribers),
            "session": match.get("session") if match else None,
            "matched": match.get("matched") if match else None,
            "segments_total": match.get("segments_total") if match else None,
            "match_at": _now_playing.get("match_at"),
            "paused": bool(pause) and pause.get("event") == "pause",
        }


#: The sentences the test card shows. Long enough that a narrow card really
#: wraps and a short row count really clips - a sample that fits every size is
#: a sample that answers nothing.
OVERLAY_SAMPLE = [
    "This is the reading card.",
    "It appears over whatever window you pressed the hotkey in, and it takes "
    "itself away when the read ends.",
    "The sentence being read is tinted and the spoken word is red.",
    "Change the size until this looks right, then close the card.",
]
OVERLAY_TEST_SECONDS = 6.0      # long enough to look at, short enough to wait out
_overlay_test_timer: threading.Timer | None = None
_overlay_test_lock = threading.Lock()


_overlay_metrics_cache: dict = {}
_overlay_metrics_lock = threading.Lock()


@app.get("/api/overlay/metrics")
def overlay_metrics():
    """How tall one row of the reading card really is, at every text size.

    The page draws a preview of the card and can measure Segoe UI itself -
    and at 13 pt the two agree exactly. Not everywhere: Tk's `linespace` is
    ascent plus descent while the browser's `line-height: normal` follows the
    font's own line gap, and measured on this PC they part by up to 2 px a
    row at the larger sizes. Two pixels a row is forty on a twenty-row card,
    and a preview forty pixels out is not the life-size sample it claims to
    be. So the card is asked, and the browser's own measurement is only the
    fallback.

    Cached, and behind a lock: the answer cannot change while the process
    runs - a font and a display scale are settled long before this - and the
    settings screen repaints on every nudge of the size slider.

    An empty `line` map is the honest "ask your own browser": no tkinter, no
    display, or a card thread that did not reply. It is a 200, not an error,
    because nothing is broken - the preview simply falls back to what it did
    before this endpoint existed.
    """
    global _overlay_metrics_cache
    with _overlay_metrics_lock:
        if _overlay_metrics_cache:
            return _no_store(dict(_overlay_metrics_cache))
        try:
            import overlay as _ov
            raw = _ov.CARD.metrics(range(_ov.SIZE_MIN, _ov.SIZE_MAX + 1))
        except Exception:
            raw = {}
        out = {
            "line": {k: v for k, v in raw.items()
                     if k not in ("head", "scale")},
            "head": raw.get("head"),
            "scale": raw.get("scale"),
            "source": "card" if raw else "none",
        }
        if raw:                              # only a real answer is worth keeping
            _overlay_metrics_cache = out
        return _no_store(dict(out))


class OverlayTest(BaseModel):
    rows: int = Field(default=3, ge=1, le=20)
    size: int = Field(default=13, ge=9, le=28)
    width: int = Field(default=760, ge=400, le=1600)
    rich: bool = False


@app.post("/api/overlay/test")
def overlay_test(req: OverlayTest):
    """Draw the real reading card for a few seconds, at these numbers.

    The page's preview is an arithmetic; this is the card. They are allowed to
    disagree - a font substitution, a display scale, a Tk that will not start -
    and when they do, this one is right. That is the whole reason the button
    exists beside the preview rather than instead of it.

    It is drawn by THIS process, not by the hotkey reader. The server has no
    way to speak to that process - the heartbeat only runs the other way, and
    it beats every ten seconds, which is not a preview loop. `overlay.CARD` is
    a plain singleton with its own thread, so the server can own one too; the
    two cards never meet, because a reader adjusting the size is not also
    holding down Ctrl+Alt+S.

    Every failure lands on "no card", never on a broken server: `CARD.show()`
    swallows its own, and a Tk that will not start sets `_dead` once. So the
    answer says what was ATTEMPTED, and the reader's eyes say whether it
    worked - claiming success for a window nobody can see would be the one
    dishonest answer here.
    """
    global _overlay_test_timer
    try:
        import overlay as _ov
    except Exception as e:                      # pragma: no cover - import guard
        raise HTTPException(500, f"The card module would not load: {e}")
    if os.environ.get("SUPERTONIC_NO_OVERLAY"):
        return _no_store({"shown": False,
                          "reason": "SUPERTONIC_NO_OVERLAY is set on the server."})
    _ov.CARD.show(OVERLAY_SAMPLE, highlight=True, speed=1.0,
                  rows=req.rows, rich=req.rich, size=req.size, width=req.width)
    _ov.CARD.at(1, 0.45)                        # a tinted sentence and a red word
    with _overlay_test_lock:
        # One timer, replaced. Pressing the button twice must not leave the
        # first timer to hide the second card a moment after it opens.
        if _overlay_test_timer is not None:
            _overlay_test_timer.cancel()
        _overlay_test_timer = threading.Timer(OVERLAY_TEST_SECONDS, _ov.CARD.hide)
        _overlay_test_timer.daemon = True
        _overlay_test_timer.start()
    return _no_store({"shown": True, "seconds": OVERLAY_TEST_SECONDS,
                      "reason": "Card asked for. Click it to close it sooner."})


def _wav_stream_header(rate: int = SAMPLE_RATE) -> bytes:
    """A 44-byte RIFF/WAVE PCM_16 mono header at `rate`, with unknown sizes.

    The RIFF and `data` chunk sizes are set to 0xFFFFFFFF ("unknown length")
    because we do not know the total length until synthesis finishes - the
    convention most players accept for a live stream. Built with `struct`
    rather than soundfile, which insists on knowing the size up front.

    `rate` has to be the speaking voice's own, not the app default. A 24000 Hz
    Kokoro clip behind a 44100 Hz header plays at not quite twice the speed,
    which is the whole reason the rate travels with the audio.
    """
    channels = 1
    bits_per_sample = 16
    byte_rate = rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    return b"".join([
        b"RIFF", struct.pack("<I", 0xFFFFFFFF), b"WAVE",
        b"fmt ", struct.pack("<IHHIIHH", 16, 1, channels, rate,
                             byte_rate, block_align, bits_per_sample),
        b"data", struct.pack("<I", 0xFFFFFFFF),
    ])


def _pcm16_bytes(wav: np.ndarray) -> bytes:
    """Raw little-endian PCM_16 samples - the payload a WAV stream carries.

    Scale by 2**15 and floor (not round) before clipping to the int16 range -
    that is what libsndfile does for a PCM_16 WAV, so a streamed piece and the
    same audio written non-streamed via soundfile agree bit for bit.
    """
    scaled = np.floor(np.clip(wav, -1.0, 1.0).astype(np.float64) * 32768.0)
    return np.clip(scaled, -32768, 32767).astype("<i2").tobytes()


def _mp3_bytes(wav: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    """Encode one piece of audio as MP3 frames, at the voice's own rate."""
    buf = io.BytesIO()
    try:
        sf.write(buf, wav, rate, format="MP3", subtype="MPEG_LAYER_III")
    except Exception as exc:
        raise HTTPException(500, f"mp3 encoding is not available on this server: {exc}") from exc
    return buf.getvalue()


def _speak_stream(text: str, req: SpeakRequest, resolved: str, fmt: str,
                  voice: str, speed: float):
    """Yield audio as each playback piece is synthesized.

    `voice` is passed in already resolved: a request may say "auto", and the
    answer depends on `resolved`, which the caller worked out first.

    `note_preview()` runs once per request, before the loop - matching the
    non-streaming path, not once per piece. If the client goes away, Starlette
    closes this generator, which raises `GeneratorExit` at the `yield`; we
    stop looping right there instead of synthesizing further pieces nobody
    will receive.
    """
    pieces = split_for_playback(text)
    note_preview()
    try:
        rate = rate_for(voice)
        if fmt == "wav":
            yield _wav_stream_header(rate)
        for piece in pieces:
            wav, _dur, _elapsed, _backend = synthesize(
                piece, voice, resolved, req.total_steps, speed, role=PREVIEW,
                timings=req.timings, style=req.style, pace=req.pace,
            )
            wav = trim_silence(wav, rate)
            yield _mp3_bytes(wav, rate) if fmt == "mp3" else _pcm16_bytes(wav)
    except GeneratorExit:
        print("[stream] client disconnected - stopping synthesis", flush=True)
        raise


@app.post("/api/speak")
def speak(req: SpeakRequest, request: Request):
    if req.lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {req.lang}")

    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is empty")

    # markdown/code cleanup first — standalone, never gated by bypass
    settings = read_settings()
    # structure first: it only adds newlines, and it must see the "#" marks
    # while preprocess has not yet stripped them
    text = annotate(text, enabled=settings.get("preprocess_enabled", True))
    text = preprocess_text(text, enabled=settings.get("preprocess_enabled", True))

    resolved = detect_lang(req.text) if req.lang == "auto" else req.lang
    assert resolved != "auto", "auto must be resolved before synthesize"

    # voice="auto" means "the voice saved for whatever language this turns out
    # to be", so it can only be answered once the detector has spoken.
    voice = voice_for_lang(resolved, settings) if req.voice == "auto" else req.voice
    _veng = engine_for(voice)                # 400 if no engine claims it
    _vcaps = _veng.capabilities
    if (req.style or "").strip().lower() not in ("", *_vcaps.styles) and _vcaps.styles:
        raise HTTPException(400, f"unknown style {req.style!r}; one of {', '.join(_vcaps.styles)}")
    if (req.pace or "").strip().lower() not in ("", *_vcaps.paces) and _vcaps.styles:
        raise HTTPException(400, f"unknown pace {req.pace!r}; one of {', '.join(_vcaps.paces)}")

    # normalise before caps and respell — see /api/segments for the reasoning
    text = normalize_text(text, resolved, enabled=settings.get("normalize_enabled", True))

    bypass = _wants_bypass(request, req.bypass_respelling)
    caps_n = 0
    if not bypass:
        text, caps_n = normalize_caps(text, resolved)
    text, removed = clean_text(text, engine_for(voice))
    if not re.search(r"[^\W_]", text, re.UNICODE):
        raise HTTPException(400, "nothing to say - the text has no words")

    text, applied, hits = _respell_per_language(text, resolved, bypass)

    # Ease into fast speech: the opening seconds of a read are synthesized
    # slower than asked (ramp.py). `speed` from here down is the delivered
    # speed, and it is what the audio cache keys on — so `X-Speed-Applied`
    # below is not a nicety: /api/timings has to send the SAME number back or
    # it misses the clip it wants word rows for.
    speed = ramped_speed(req.speed, req.ramp_elapsed, settings)
    # ...and then held inside what this PC can really deliver. Without a
    # working ffmpeg there is no atempo pass, so anything above the model's
    # own limit was silently delivered at the limit. Capping HERE and not
    # only in `synthesize()` is what keeps `X-Speed-Applied` and the
    # audio-cache key honest.
    speed = capped_speed(speed, voice)

    if _wants_stream(request, req.stream):
        fmt = _resolve_stream_format(request, req.format)
        media_type = "audio/mpeg" if fmt == "mp3" else "audio/wav"
        ext = "mp3" if fmt == "mp3" else "wav"
        return StreamingResponse(
            _speak_stream(text, req, resolved, fmt, voice, speed),
            media_type=media_type,
            headers={"Content-Disposition": f'inline; filename="speech.{ext}"'},
        )

    # Tell a running job's second lane to stand down: from here on the CPU
    # engine belongs to previews until PREVIEW_QUIET seconds of silence.
    note_preview()

    wav, dur, elapsed, backend = synthesize(
        text, voice, resolved, req.total_steps, speed, role=PREVIEW,
        timings=req.timings, style=req.style, pace=req.pace,
    )

    # The voice's own rate, never the app default: Piper speaks at 22050 and
    # Kokoro at 24000, and writing either into a 44100 Hz WAV is the chipmunk
    # bug in its purest form.
    rate = rate_for(voice)
    wav = trim_silence(wav, rate)
    audio_seconds = len(wav) / rate

    buf = io.BytesIO()
    sf.write(buf, wav, rate, subtype="PCM_16", format="WAV")
    data = buf.getvalue()

    headers: dict[str, str] = {
        "X-Synth-Seconds": f"{elapsed:.3f}",
        "X-Audio-Seconds": f"{audio_seconds:.3f}",
        "X-Speed-Applied": f"{speed:.4f}",
        "X-RTF": f"{elapsed / max(audio_seconds, 1e-3):.4f}",
        "X-Removed-Chars": str(len(removed)),
        "X-Respelling-Applied": "true" if applied else "false",
        "X-Respelling-Replacements": str(hits),
        "X-Caps-Normalized": str(caps_n),
        "X-Backend": backend,
        "Content-Disposition": 'inline; filename="speech.wav"',
    }
    if req.lang == "auto":
        headers["X-Detected-Lang"] = resolved
    return Response(
        content=data,
        media_type="audio/wav",
        headers=headers,
    )


# --------------------------------------------------------------------------
# OpenAI-compatible speech - POST /v1/audio/speech
#
# This is the public contract, so it is deliberately the first thing built in
# the engine phase: three questions get answered here and every later engine
# adapter builds against the answers.
#
# 1. Voice names carry their own engine. "engine:voice" is the canonical form
#    - "supertonic:F1" today, "piper:sk_SK-lili-medium" later. A bare name is
#    looked up in OPENAI_VOICE_ALIASES and then taken as a voice of the
#    default engine, so OpenAI's own names and this app's "F1" both work.
#
# 2. response_format answers wav, mp3 and pcm. opus, aac and flac are valid
#    OpenAI values this server cannot encode yet, so they get a clear 400
#    instead of a silent wav. Roadmap item 14 fills them in.
#
# 3. speed accepts OpenAI's whole 0.25-4.0 range and then clamps it into the
#    band this server can actually deliver, reporting what it used in
#    X-Speed-Applied. A value outside 0.25-4.0 is a 400, because that is a
#    caller bug rather than a capability gap.
#
# The route itself stays thin on purpose: it validates, builds a SpeakRequest
# and calls `speak()`. The text pipeline is NOT repeated here - CLAUDE.md
# already has to keep three copies of it in step, and a fourth would be a bug
# waiting to happen.
# --------------------------------------------------------------------------

DEFAULT_ENGINE = "supertonic"

# OpenAI ships 11 voice names and this engine has 10, so one name doubles up.
# The pairing is by perceived gender and nothing more - these are aliases for
# client compatibility, not claims that the voices sound alike.
OPENAI_VOICE_ALIASES = {
    "alloy": "M1", "ash": "M2", "ballad": "M3", "echo": "M4", "onyx": "M5",
    "verse": "M1",
    "nova": "F1", "coral": "F2", "sage": "F3", "shimmer": "F4", "fable": "F5",
}

OPENAI_FORMATS = ("wav", "mp3", "pcm")
OPENAI_FORMATS_LATER = ("opus", "aac", "flac")   # roadmap item 14
OPENAI_MEDIA_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "pcm": "audio/pcm"}

OPENAI_SPEED_MIN, OPENAI_SPEED_MAX = 0.25, 4.0   # what OpenAI's schema allows
SPEAK_SPEED_MIN, SPEAK_SPEED_MAX = 0.7, 3.0      # what SpeakRequest.speed allows
OPENAI_INPUT_MAX = 4096                          # OpenAI's own input cap


def _openai_voice(name: str) -> str:
    """Turn a public voice name into a voice this engine knows.

    Accepts "engine:voice", an OpenAI alias, or a plain "F1". Raises 400 with
    the name the caller actually sent, not the rewritten one.
    """
    raw = (name or "").strip()
    if not raw:
        raise HTTPException(400, "voice is empty")

    # An OpenAI alias only ever means a voice of the default engine, so it is
    # expanded before the registry sees the name. "supertonic:nova" is allowed
    # for the same reason "nova" is.
    prefix = ""
    if ":" in raw:
        prefix, _, rest = raw.partition(":")
        raw = rest.strip()
    raw = OPENAI_VOICE_ALIASES.get(raw.lower(), raw)
    if prefix:
        raw = f"{prefix.strip()}:{raw}"

    try:
        eng, chosen = engines.resolve(raw)
    except engines.UnknownEngine as exc:
        raise HTTPException(400, str(exc)) from exc
    except engines.UnknownVoice as exc:
        raise HTTPException(400, f"unknown voice: {name}") from exc
    # Always hand back the qualified form. A bare name resolves default-engine
    # first, and two engines are free to ship the same voice id.
    return engines.qualify(eng.id, chosen.id)


class OpenAISpeechRequest(BaseModel):
    """OpenAI's speech body, plus a few fields of ours they have no place for.

    `model` is accepted and ignored: real clients hard-code "tts-1" and the
    engine is chosen by the voice name instead. `language`, `total_steps` and
    `stream` are extensions - an OpenAI client never sends them and gets
    language auto-detection, this app's default step count and a whole file.
    """

    model: str = DEFAULT_ENGINE
    input: str = Field(min_length=1, max_length=OPENAI_INPUT_MAX)
    voice: str = "alloy"
    response_format: str = "mp3"
    speed: float = 1.0
    # extensions, not part of OpenAI's schema
    language: str = "auto"
    total_steps: int = Field(default=8, ge=1, le=16)
    stream: bool = False
    #: Libra's expressive controls, as on /api/speak (other engines ignore them)
    style: str | None = Field(default=None, max_length=40)
    pace: str | None = Field(default=None, max_length=20)


@app.post("/v1/audio/speech")
def openai_speech(req: OpenAISpeechRequest, request: Request):
    fmt = (req.response_format or "mp3").strip().lower()
    if fmt in OPENAI_FORMATS_LATER:
        raise HTTPException(
            400,
            f"response_format '{fmt}' is not encoded by this server yet - "
            f"use one of {', '.join(OPENAI_FORMATS)}",
        )
    if fmt not in OPENAI_FORMATS:
        raise HTTPException(400, f"unknown response_format: {req.response_format}")

    voice = _openai_voice(req.voice)

    if not OPENAI_SPEED_MIN <= req.speed <= OPENAI_SPEED_MAX:
        raise HTTPException(
            400, f"speed must be between {OPENAI_SPEED_MIN} and {OPENAI_SPEED_MAX}"
        )
    speed = min(max(req.speed, SPEAK_SPEED_MIN), SPEAK_SPEED_MAX)
    # ...and then by what this PC can really deliver. `speak()` below caps
    # it again, which is idempotent - but this lane OVERWRITES
    # X-Speed-Applied with its own number, so the cap has to be in this
    # copy too or the header reports a speed nobody heard.
    speed = capped_speed(speed, voice)

    lang = (req.language or "auto").strip().lower()
    if lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {req.language}")

    streaming = _wants_stream(request, req.stream)
    if streaming and fmt == "pcm":
        raise HTTPException(
            400,
            "response_format 'pcm' cannot stream - stream 'wav', which carries "
            "the same samples behind a 44-byte header",
        )

    inner = SpeakRequest(
        text=req.input,
        voice=voice,
        lang=lang,
        total_steps=req.total_steps,
        speed=speed,
        stream=streaming,
        format="mp3" if fmt == "mp3" else "wav",
        style=req.style,
        pace=req.pace,
    )

    result = speak(inner, request)
    rate = rate_for(voice)

    if isinstance(result, StreamingResponse):
        result.headers["X-Speed-Applied"] = f"{speed:.3f}"
        result.headers["X-Sample-Rate"] = str(rate)
        return result

    # `speak()` hands back a whole WAV. Re-encode only when the caller asked
    # for something else, so the wav path stays byte-for-byte /api/speak. The
    # rate comes back with the file rather than from a global, so a 22050 Hz
    # Piper clip is re-encoded at 22050 and the pcm answer is honest about it.
    data = result.body
    if fmt != "wav":
        wav, file_rate = sf.read(io.BytesIO(data), dtype="float32")
        rate = int(file_rate)
        data = _mp3_bytes(wav, rate) if fmt == "mp3" else _pcm16_bytes(wav)

    headers = dict(result.headers)
    # dict() lower-cases every key, so the Title-Case names set below would
    # otherwise land BESIDE the ones /api/speak already sent and the client
    # would read "1.0000, 1.000".
    for stale in ("content-length", "content-type", "x-speed-applied", "x-sample-rate"):
        headers.pop(stale, None)
    headers["Content-Disposition"] = f'inline; filename="speech.{fmt}"'
    headers["X-Speed-Applied"] = f"{speed:.3f}"
    headers["X-Sample-Rate"] = str(rate)
    return Response(content=data, media_type=OPENAI_MEDIA_TYPES[fmt], headers=headers)


SUMMARIZE_LOG = HERE / "summarize.log"


def _log_summarize(algo, model, lang, sentences, original_len, outcome, warning=None,
                   attempts=None, lane=None):
    """Append one JSON line per summarize run (stdlib only). An ordered-fallback run writes one line per lane tried plus one for the chain itself.

    Never logs secrets or text — lengths and names only. Never raises:
    a bad log path still returns 200 with the correct body.
    """
    try:
        import datetime
        rec = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "algo": algo,
            "lang": lang,
            "sentences": sentences,
            "original_len": original_len,
            "outcome": outcome,
        }
        if model is not None:
            rec["model"] = model
        if warning:
            rec["warning"] = str(warning)[:500]
        if attempts is not None:
            rec["attempts"] = int(attempts)
        if lane:
            rec["lane"] = str(lane)     # ordered fallback: which lane actually answered
        with open(SUMMARIZE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


HISTORY_PATH = HERE / "history.jsonl"
# The bodies live beside the index, one file per entry, like jobs/<id>/.
# history.jsonl stays a small index so listing never parses the big texts.
HISTORY_DIR = HERE / "history"
# Single-writer funnel: safe ONLY because all writes go through server HTTP
# (same process). Direct multi-process writers would need a file lock.
_history_lock = threading.Lock()
_history_last_prune = 0.0
# Preview kept inline in the index line. Same number the list view shows, so
# an un-expanded card needs no sidecar read at all.
_HISTORY_PREVIEW = 500


def _history_body_paths(entry_id: str) -> tuple[Path, Path]:
    """(original, result) sidecar paths for one entry id.

    Ids are uuid4 hex, so no separator can appear; str() + a basename guard
    keeps a hand-edited index line from escaping HISTORY_DIR.
    """
    safe = os.path.basename(str(entry_id)).replace("..", "")
    return HISTORY_DIR / f"{safe}.txt", HISTORY_DIR / f"{safe}.result.txt"


def _write_history_bodies(entry_id: str, text: str, result: str) -> None:
    """Write both sidecars. Called BEFORE the index line is appended.

    Order is the whole safety story: a crash between the two leaves an orphan
    body, which the startup sweep removes and no card ever points at. The
    other order would leave a card pointing at nothing.
    """
    HISTORY_DIR.mkdir(exist_ok=True)
    text_path, result_path = _history_body_paths(entry_id)
    text_path.write_text(text, encoding="utf-8")
    # Mirrored results cost a second copy for nothing: the reader falls back
    # to the original when the result file is absent.
    if result != text:
        result_path.write_text(result, encoding="utf-8")


def _drop_history_bodies(entry_id: str) -> None:
    """Unlink both sidecars for one id. Never raises."""
    for path in _history_body_paths(entry_id):
        try:
            path.unlink()
        except OSError:
            pass


def _history_row_by_id(entry_id: str) -> dict | None:
    """One index row by id, or None.

    Lock-free on purpose: `read_history()` only reads, and `_history_lock` is
    a plain Lock, so taking it again from inside a writer would deadlock.
    """
    if not entry_id:
        return None
    target = str(entry_id)
    for rec in read_history():
        if str(rec.get("id")) == target:
            return rec
    return None


def _read_history_body(rec: dict, _depth: int = 0) -> tuple[str, str]:
    """(full original, full result) for one index row.

    Falls back to whatever the row carries inline, so a pre-split record —
    one written when the whole text lived in the index — still reads back in
    full without a migration having run.
    """
    # A replay owns no sidecar: it is a POINTER at the row that really holds
    # the text, so listening to an entry twice never writes the text twice.
    # Depth-capped, so a damaged chain of pointers cannot loop for ever - and
    # a dangling pointer simply falls through to the preview below.
    pointer = rec.get("replay_of")
    if pointer and _depth < 4:
        own_text_path, _own_result = _history_body_paths(rec.get("id", ""))
        if not own_text_path.exists():
            src = _history_row_by_id(str(pointer))
            if src is not None:
                src_text, src_result = _read_history_body(src, _depth + 1)
                body = src_result if rec.get("replay_field") == "result" else src_text
                return body, body
    inline_text = rec.get("text") or ""
    if not isinstance(inline_text, str):
        inline_text = str(inline_text)
    inline_result = rec.get("result_text")
    if inline_result is None:
        inline_result = inline_text
    elif not isinstance(inline_result, str):
        inline_result = str(inline_result)
    text_path, result_path = _history_body_paths(rec.get("id", ""))
    try:
        text = text_path.read_text(encoding="utf-8")
    except OSError:
        text = inline_text
    try:
        result = result_path.read_text(encoding="utf-8")
    except OSError:
        # No result file means "same as the original" for a split record, but
        # an inline result for a pre-split one. The inline value covers both:
        # the split writer only omits the file when the two were equal.
        result = inline_result if not text_path.exists() else text
    return text, result


def sweep_history_orphans() -> int:
    """Delete sidecars no index line claims. Returns how many went.

    Runs once at import, under the same lock every writer takes, so it can
    never race a half-finished append.
    """
    with _history_lock:
        if not HISTORY_DIR.is_dir():
            return 0
        live = set()
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict) and rec.get("id"):
                        live.add(str(rec["id"]))
        except FileNotFoundError:
            pass
        except OSError:
            return 0
        gone = 0
        for path in HISTORY_DIR.glob("*.txt"):
            stem = path.name[:-len(".result.txt")] if path.name.endswith(".result.txt")                 else path.name[:-len(".txt")]
            if stem in live:
                continue
            try:
                path.unlink()
                gone += 1
            except OSError:
                pass
        return gone


def _parse_history_ts(value) -> datetime.datetime | None:
    """Parse a stored iso ts into a tz-aware UTC datetime.

    Naive values are treated as UTC (no local-time rotation drift).
    Returns None when unparsable.
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def append_history(origin="", action="", algorithm="", text="",
                   prompt=None, prompt_slot=None, model=None,
                   result_text=None, warning=None, outcome=None,
                   replay_of=None, replay_field=None, **kwargs):
    """Append one JSONL record to HISTORY_PATH under _history_lock.

    Full texts stored UNTRUNCATED (truncation is a list-view concern).
    result_text is the spoken/summarized output (None allowed: mirrored
    from text so list view stays consistent). Returns the record dict.
    """
    # Tolerate alternate caller spellings; tests use prompt_slot/model.
    if prompt is None and "prompt_text" in kwargs:
        prompt = kwargs["prompt_text"]
    if prompt_slot is None and "slot" in kwargs:
        prompt_slot = kwargs["slot"]
    if result_text is None and "summary" in kwargs:
        result_text = kwargs["summary"]
    full_text = text if isinstance(text, str) else str(text)
    if result_text is None:
        result_text = full_text
    elif not isinstance(result_text, str):
        result_text = str(result_text)

    # A replay is a pointer, not a copy. It brings no text of its own: the
    # preview and the true length are taken from the row it points at, so the
    # card can show what was heard while the bytes stay in one place. The
    # lookup happens BEFORE the lock, because `read_history()` opens the same
    # file every writer holds it for.
    replay_of = str(replay_of or "") or None
    if replay_field not in ("text", "result"):
        replay_field = None
    replay_ts = None
    replay_len = None
    if replay_of:
        src = _history_row_by_id(replay_of)
        if src is not None:
            replay_ts = src.get("ts")
            if replay_field == "result":
                full_text = str(src.get("result_text") or src.get("text") or "")
                replay_len = src.get("result_len")
            else:
                full_text = str(src.get("text") or "")
                replay_len = src.get("text_len")
            if not isinstance(replay_len, int):
                replay_len = len(full_text)
        result_text = full_text

    rec = {
        "id": uuid.uuid4().hex[:12],
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "origin": origin,
        "action": action,
        "algorithm": algorithm,
        "text": full_text,
        "result_text": result_text,
        "prompt": prompt,
        "prompt_slot": prompt_slot,
        "model": model,
        # What actually happened, in the row itself. `outcome` is the shape
        # ("ok" / "fallback-lsa" / "raw"); `warning` is the sentence a reader
        # can act on. Both are None on a row that had nothing to report, and
        # every card written before this field existed reads back as None too.
        "warning": warning or None,
        "outcome": outcome or None,
        #: Set only on a replay row: the id of the entry whose text was read
        #: again, which half of it was read, and when that entry was written.
        "replay_of": replay_of,
        "replay_field": replay_field if replay_of else None,
        "replay_ts": replay_ts,
        "text_len": replay_len if replay_len is not None else len(full_text),
        "result_len": replay_len if replay_len is not None else len(result_text),
    }
    # The index line carries previews only; the full texts go to sidecars.
    # Bodies first, index line last (see _write_history_bodies).
    index_rec = dict(rec)
    index_rec["text"] = full_text[:_HISTORY_PREVIEW]
    index_rec["result_text"] = result_text[:_HISTORY_PREVIEW]
    with _history_lock:
        if not replay_of:
            _write_history_bodies(rec["id"], full_text, result_text)
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(index_rec, ensure_ascii=False) + "\n")
    # The caller gets the FULL record: POST /api/history has always answered
    # with the untruncated texts and still does.
    return rec


def read_history():
    """Read all history records, newest-first.

    Skips corrupt lines silently without raising (jobs.Job.load precedent).
    Missing file returns []. Never raises.
    """
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return []
    except OSError:
        return []
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        rows.append(rec)
    rows.reverse()
    return rows


def delete_history(id=None, **kwargs):
    """Remove the record with matching id via tmp+replace under lock.

    Returns True when an entry was removed, False otherwise. Never raises
    on a missing file.
    """
    target = id
    if target is None:
        target = kwargs.get("entry_id", kwargs.get("record_id"))
    if target is None:
        return False
    target = str(target)
    with _history_lock:
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except FileNotFoundError:
            return False
        except OSError:
            return False
        kept = []
        removed = False
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                kept.append(line)
                continue
            if isinstance(rec, dict) and str(rec.get("id")) == target:
                removed = True
                continue
            kept.append(line)
        if not removed:
            return False
        tmp = HISTORY_PATH.with_suffix(".jsonl.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                for line in kept:
                    f.write(line + "\n")
            os.replace(tmp, HISTORY_PATH)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise
        # The index line is gone, so the bodies are unreachable: drop them
        # last, keeping the "an orphan is harmless" write order.
        _drop_history_bodies(target)
        return True


def _wpm(words, seconds) -> float:
    """Words per minute, the one definition.

    Derived on the server on purpose: the browser measures the two inputs,
    but if it also did the division then a later caller — the Qt window, the
    hotkey lane — could arrive at a different number for the same read and
    the trend would be comparing two things.

    Guarded below three seconds: a two-word sentence heard for one second is
    a real measurement of nothing, and one such row drags a daily mean.
    """
    try:
        words = float(words or 0)
        seconds = float(seconds or 0)
    except (TypeError, ValueError):
        return 0.0
    if words <= 0 or seconds < 3.0:
        return 0.0
    return round(words / (seconds / 60.0), 1)


def update_history_playback(entry_id, playback: dict):
    """Attach what actually happened during the read to an existing row.

    The row is written BEFORE the first sound — it has to be, because the
    text is what gets logged and playback may never start — so the listening
    numbers can only arrive afterwards. Same tmp+replace shape as
    `delete_history`, so a failed rewrite leaves the old file byte-identical.

    **A patch never shrinks a read.** The page reports on every stop, pause
    and page-hide, and those can arrive late or out of order; taking the
    larger `heard_seconds` means a stale beacon can never erase a longer
    session. Returns the updated record, or None when the id is unknown.
    """
    target = str(entry_id)
    with _history_lock:
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except (FileNotFoundError, OSError):
            return None
        out, updated = [], None
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                out.append(line)
                continue
            if not (isinstance(rec, dict) and str(rec.get("id")) == target):
                out.append(line)
                continue
            old = rec.get("playback") or {}
            new = dict(playback)
            if float(old.get("heard_seconds") or 0) > float(new.get("heard_seconds") or 0):
                out.append(line)
                updated = rec
                continue
            new["wpm"] = _wpm(new.get("words_heard"), new.get("heard_seconds"))
            rec["playback"] = new
            updated = rec
            out.append(json.dumps(rec, ensure_ascii=False))
        if updated is None:
            return None
        tmp = HISTORY_PATH.with_suffix(".jsonl.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                for line in out:
                    f.write(line + "\n")
            os.replace(tmp, HISTORY_PATH)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise
        return updated


def prune_history(days=30, **kwargs):
    """Drop records older than `days` (tz-aware UTC compare).

    Keeps rows with age <= cutoff; days <= 0 wipes all. Atomic via
    tmp-write + os.replace (tmp written first, replace last, so a replace
    failure leaves the old file byte-identical). Missing file returns 0.
    Returns the number of records removed.
    """
    if "older_than_days" in kwargs and kwargs["older_than_days"] is not None:
        days = kwargs["older_than_days"]
    try:
        cutoff_days = float(days)
    except (TypeError, ValueError):
        cutoff_days = 30.0
    with _history_lock:
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                raw = f.read().splitlines()
        except FileNotFoundError:
            return 0
        except OSError:
            return 0
        now = datetime.datetime.now(datetime.timezone.utc)
        kept = []
        corrupt_raw = []
        dropped_ids = []   # bodies to unlink once the index rewrite succeeds
        for line in raw:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                corrupt_raw.append(line)
                continue
            if not isinstance(rec, dict):
                continue
            if cutoff_days <= 0:
                if rec.get("id"):
                    dropped_ids.append(str(rec["id"]))
                continue  # 0-day wipes all valid rows
            ts = _parse_history_ts(rec.get("ts"))
            if ts is None:
                kept.append(line)  # can't judge age: keep
                continue
            age_days = (now - ts).total_seconds() / 86400.0
            if age_days <= cutoff_days:
                kept.append(line)
            elif rec.get("id"):
                dropped_ids.append(str(rec["id"]))
        removed = len([ln for ln in raw if ln.strip()]) - len(kept) - len(corrupt_raw)
        # corrupt lines are dropped as a side effect; count only real prunes
        # of valid rows so callers see >= 1 when an old entry is expired.
        out_lines = kept + corrupt_raw if cutoff_days > 0 else []
        if cutoff_days <= 0:
            removed = len([ln for ln in raw if ln.strip()])
        tmp = HISTORY_PATH.with_suffix(".jsonl.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                for line in out_lines:
                    f.write(line + "\n")
            os.replace(tmp, HISTORY_PATH)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise
        for gone_id in dropped_ids:
            _drop_history_bodies(gone_id)
        return removed


# --------------------------------------------------------------------------
# history API (T3: thin layer over the T2 store above — no store semantics here)
# --------------------------------------------------------------------------

_HISTORY_RETENTION_DAYS = 30
_HISTORY_PRUNE_THROTTLE_S = 600.0  # at most one auto-expiry per 10 min/process
_HISTORY_TRUNCATE = 500  # list-view truncation; GET{id}/POST keep full texts


class HistoryIn(BaseModel):
    origin: Literal["key", "web"]
    action: Literal["speak", "summarize", "replay"]
    algorithm: str  # REQUIRED: client must say which lane produced the entry
    text: str = Field(default="", max_length=100000)  # over-limit → 422, never truncate
    # Summarized/spoken output: web spelling (result_text) + hotkey spelling
    # (summary). Over-limit on either → 422, same never-truncate rule.
    result_text: str | None = Field(default=None, max_length=100000)
    summary: str | None = Field(default=None, max_length=100000)
    prompt: str | None = None
    model: str | None = None
    lang: str | None = None
    # Per-request template override (else server nim_prompt_templates rule).
    templates: list[str] | None = None
    prompt_templates: list[str] | None = None
    #: Which named template was used. Sent by the page so the row is stamped
    #: with a name that cannot change later — the string matcher below is only
    #: the fallback for a caller that does not know about the list.
    prompt_id: str | None = Field(default=None, max_length=32)
    #: What went wrong, verbatim from /api/summarize. Capped rather than
    #: rejected: a row that reports a failure must never itself fail to save.
    warning: str | None = Field(default=None, max_length=2000)
    #: The shape of that failure: "ok", "fallback-lsa", "raw", "blank".
    outcome: str | None = Field(default=None, max_length=40)
    #: A replay points at the entry it read again instead of copying the
    #: text. `replay_field` says which half was read.
    replay_of: str | None = Field(default=None, max_length=64)
    replay_field: Literal["text", "result"] | None = None


class PruneIn(BaseModel):
    # Both spellings accepted: tests POST {"days": 0}; store owns older_than_days.
    days: int | None = Field(default=None, ge=0)
    older_than_days: int | None = Field(default=None, ge=0)


def _history_slot_and_model(req: HistoryIn, settings: dict) -> tuple[str, str | None]:
    """Server enrichment: slot + model stamp.

    Model is stamped ONLY for summarize via an AI lane (nim/google/openrouter/local) — the
    settings always carry nim/google defaults, so unconditional stamping
    would mislabel extractive runs (lsa-tail/blank carry no model → null).
    Non-AI entries get prompt_slot "—".

    The slot label is taken from `prompt_id` when the caller sends one: the
    template's NAME is copied into the row, so editing or deleting that
    template later cannot relabel a row that is already written. Only a caller
    that sends no id falls back to matching the prompt text against the
    templates, which is what every row written before the named list did.
    """
    algo = (req.algorithm or "").strip().lower()
    is_ai = req.action == "summarize" and algo in ("nim", "google", "openrouter", "local")
    if not is_ai:
        return "—", None
    if algo == "nim":
        default_model = settings.get("nim_model") or DEFAULT_MODEL
    elif algo == "local":
        # The local lane has one model and the server owns it, so a caller
        # never has to know its name - but the row still says which it was.
        default_model = LOCAL_MODEL_NAME
    elif algo == "openrouter":
        default_model = settings.get("openrouter_model") or OPENROUTER_DEFAULT_MODEL
    else:
        default_model = settings.get("google_model") or GOOGLE_DEFAULT_MODEL
    model = req.model or default_model
    if req.prompt_id is not None:
        if not req.prompt_id:
            return "Built-in", model
        name = next((str(t.get("name", "")) for t in settings.get("prompt_templates", [])
                     if isinstance(t, dict) and t.get("id") == req.prompt_id), "")
        return (name or "Custom"), model
    templates = req.templates
    if templates is None:
        templates = req.prompt_templates
    if templates is None:
        templates = settings.get("nim_prompt_templates") or []
    prompt = req.prompt or ""
    if prompt == "":
        return "Built-in", model
    for i, template in enumerate(templates):
        if prompt == template:
            return f"Slot {i + 1}", model
    return "Custom", model


def _maybe_expire_history() -> None:
    """Best-effort auto-expiry, throttled to once per 10 min per process.

    Never raises: a forced prune failure still yields the caller's 201.
    """
    global _history_last_prune
    now = time.time()
    if now - _history_last_prune < _HISTORY_PRUNE_THROTTLE_S:
        return
    _history_last_prune = now
    try:
        prune_history(days=_HISTORY_RETENTION_DAYS)
    except Exception:
        pass


def _history_list_item(rec: dict) -> dict:
    """List-view copy: previews only, plus the true lengths.

    Split records already carry previews and lengths. A pre-split record
    carries the whole text and no lengths, so both are derived here — that is
    what lets old and new rows share one card.

    text_len/result_len are what tell the card it is showing a cut text.
    Without them a 500-char entry and a 50 000-char one look the same.
    """
    item = dict(rec)
    text = item.get("text", "")
    if not isinstance(text, str):
        text = str(text)
    result = item.get("result_text")
    if result is None:
        result = text
    elif not isinstance(result, str):
        result = str(result)
    if not isinstance(item.get("text_len"), int):
        item["text_len"] = len(text)
    if not isinstance(item.get("result_len"), int):
        item["result_len"] = len(result)
    item["text"] = text[:_HISTORY_TRUNCATE]
    item["result_text"] = result[:_HISTORY_TRUNCATE]
    return item


def _history_full(rec: dict) -> dict:
    """Full-text copy for POST responses and GET{id} (never truncated).

    Reads the sidecars; a pre-split row falls back to its own inline text.
    """
    full = dict(rec)
    text, result = _read_history_body(full)
    full["text"] = text
    full["result_text"] = result
    full["text_len"] = len(text)
    full["result_len"] = len(result)
    return full


def _history_matches(rec: dict, needle: str) -> bool:
    """Case-insensitive search over one entry.

    Tries the cheap fields first — the previews and the badges — and only
    opens the sidecars when they miss, so a short query usually never
    touches the disk at all.
    """
    cheap = " ".join(str(rec.get(k) or "") for k in
                     ("text", "result_text", "algorithm", "model",
                      "prompt_slot", "prompt", "origin", "action",
                      "warning", "outcome"))
    if needle in cheap.lower():
        return True
    text, result = _read_history_body(rec)
    return needle in text.lower() or needle in result.lower()


@app.post("/api/history", status_code=201)
def history_create(req: HistoryIn):
    settings = read_settings()
    _maybe_expire_history()  # best-effort; never blocks the 201
    prompt_slot, model = _history_slot_and_model(req, settings)
    result = req.result_text if req.result_text is not None else req.summary
    try:
        rec = append_history(origin=req.origin, action=req.action,
                             algorithm=req.algorithm, text=req.text,
                             prompt=req.prompt, prompt_slot=prompt_slot,
                             model=model, result_text=result,
                             warning=req.warning, outcome=req.outcome,
                             replay_of=req.replay_of,
                             replay_field=req.replay_field)
    except Exception as exc:
        raise HTTPException(500, str(exc))
    return _history_full(rec)


@app.get("/api/history")
def history_list(origin: str | None = None, action: str | None = None,
                 q: str | None = Query(default=None, max_length=200),
                 limit: int = Query(default=100, ge=1, le=200)):
    try:
        rows = read_history()  # newest-first lives in the store
    except Exception as exc:
        raise HTTPException(500, str(exc))
    if origin is not None:
        rows = [r for r in rows if r.get("origin") == origin]
    if action is not None:
        rows = [r for r in rows if r.get("action") == action]
    # Search runs on the server because the browser only ever receives the
    # preview. It reads sidecars, so it runs ONLY when a query was asked for.
    needle = (q or "").strip().lower()
    if needle:
        rows = [r for r in rows if _history_matches(r, needle)]
    return {"items": [_history_list_item(r) for r in rows[:limit]]}


@app.post("/api/history/prune")
def history_prune(req: PruneIn):
    days = req.days
    if days is None:
        days = req.older_than_days
    if days is None:
        days = _HISTORY_RETENTION_DAYS
    try:
        removed = prune_history(days=days)
    except Exception as exc:
        raise HTTPException(500, str(exc))
    return {"deleted": removed}


def _plural(count: int, word: str) -> str:
    """`2 reads` / `1 read`. A reason a person reads should read like one."""
    return f"{count} {word}" + ("" if count == 1 else "s")


def _listening_rows(rows, days: int) -> list[dict]:
    """Every row that carries a real measurement, oldest first.

    A read with no `playback` never started playing, and one under the floor
    below is a click, not a listening session. Both are dropped here rather
    than being averaged in as zeros.
    """
    cutoff = (datetime.datetime.now(datetime.timezone.utc)
              - datetime.timedelta(days=max(1, days)))
    out = []
    for rec in rows:
        pb = rec.get("playback")
        if not isinstance(pb, dict):
            continue
        heard = float(pb.get("heard_seconds") or 0)
        wpm = float(pb.get("wpm") or 0)
        if heard < _LISTEN_FLOOR_SECONDS or wpm <= 0:
            continue
        ts = _parse_history_ts(rec.get("ts"))
        if ts is None or ts < cutoff:
            continue
        out.append({
            "id": rec.get("id"),
            "ts": rec.get("ts"),
            "date": ts.date().isoformat(),
            "speed": round(float(pb.get("speed") or 0), 2),
            "wpm": wpm,
            "heard_seconds": round(heard, 1),
            "words_heard": int(pb.get("words_heard") or 0),
            "finished": bool(pb.get("finished")),
            "segments_played": int(pb.get("segments_played") or 0),
            "segments_total": int(pb.get("segments_total") or 0),
        })
    out.sort(key=lambda r: r["ts"] or "")
    return out


#: Under this, a row is a click and not a listening session. Ten seconds is
#: also about where the speed ease-in stops dominating the measurement.
_LISTEN_FLOOR_SECONDS = 10.0
#: A slope needs something to be a slope OF. Below either of these the trend
#: is reported as null with a reason, never as a confident number - five
#: reads in one afternoon say nothing about how the ear changed.
_TREND_MIN_READS = 6
_TREND_MIN_DAYS = 3


def _slope_per_day(points: list[tuple[float, float]]) -> float:
    """Least-squares slope, x in days. Zero when x never varies."""
    n = len(points)
    if n < 2:
        return 0.0
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    denom = sum((p[0] - mx) ** 2 for p in points)
    if denom <= 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in points) / denom


@app.get("/api/history/stats")
def history_stats(days: int = Query(default=90, ge=1, le=3650)):
    """Listening trends: per-read points, per-day means, and one slope.

    The maths lives here rather than in the page because it is the kind of
    thing that has to be the same everywhere and has to be testable. The
    page draws what this returns and computes nothing of its own.

    `trend` is **null with a reason** until there is enough to fit. A slope
    through four reads is noise with a direction, and showing it as a finding
    would be the most misleading thing this endpoint could do.
    """
    try:
        rows = read_history()
    except Exception as exc:
        raise HTTPException(500, str(exc))
    reads = _listening_rows(rows, days)
    if not reads:
        return _no_store({"days": days, "reads": [], "daily": [], "trend": None,
                          "totals": {"reads": 0, "minutes": 0.0, "words": 0},
                          "reason": "No read has been measured yet."})

    daily: dict[str, dict] = {}
    for r in reads:
        d = daily.setdefault(r["date"], {"date": r["date"], "reads": 0,
                                         "seconds": 0.0, "words": 0,
                                         "speed_sum": 0.0, "finished": 0})
        d["reads"] += 1
        d["seconds"] += r["heard_seconds"]
        d["words"] += r["words_heard"]
        d["speed_sum"] += r["speed"]
        d["finished"] += 1 if r["finished"] else 0
    daily_list = []
    for d in sorted(daily.values(), key=lambda x: x["date"]):
        daily_list.append({
            "date": d["date"],
            "reads": d["reads"],
            "minutes": round(d["seconds"] / 60.0, 1),
            "avg_speed": round(d["speed_sum"] / d["reads"], 2),
            # Pooled, not a mean of means: a 20-minute read and a 20-second
            # one must not weigh the same in a day's words-per-minute.
            "wpm": _wpm(d["words"], d["seconds"]),
            "finish_rate": round(d["finished"] / d["reads"], 2),
        })

    first_day = datetime.date.fromisoformat(daily_list[0]["date"])
    span = (datetime.date.fromisoformat(daily_list[-1]["date"]) - first_day).days
    totals = {
        "reads": len(reads),
        "minutes": round(sum(r["heard_seconds"] for r in reads) / 60.0, 1),
        "words": sum(r["words_heard"] for r in reads),
        "days_span": span,
        "finish_rate": round(sum(1 for r in reads if r["finished"]) / len(reads), 2),
    }
    if len(reads) < _TREND_MIN_READS or span < _TREND_MIN_DAYS:
        return _no_store({
            "days": days, "reads": reads, "daily": daily_list, "trend": None,
            "totals": totals,
            "reason": (f"{_plural(len(reads), 'measured read')} "
                       + ("on one day. " if span == 0
                          else f"over {_plural(span + 1, 'day')}. ")
                       + f"A trend needs at least {_TREND_MIN_READS} reads "
                       f"spanning {_TREND_MIN_DAYS} days."),
        })

    def _x(r):
        return (_parse_history_ts(r["ts"]) - _parse_history_ts(reads[0]["ts"])).total_seconds() / 86400.0

    pts_wpm = [(_x(r), r["wpm"]) for r in reads]
    pts_speed = [(_x(r), r["speed"]) for r in reads]
    half = max(1, len(reads) // 3)
    early = reads[:half]
    late = reads[-half:]
    trend = {
        "wpm_per_day": round(_slope_per_day(pts_wpm), 2),
        "speed_per_day": round(_slope_per_day(pts_speed), 4),
        # The two ends as a reader would state them, so the slope can be
        # checked against something concrete instead of trusted.
        "wpm_early": _wpm(sum(r["words_heard"] for r in early),
                          sum(r["heard_seconds"] for r in early)),
        "wpm_late": _wpm(sum(r["words_heard"] for r in late),
                         sum(r["heard_seconds"] for r in late)),
        "speed_early": round(sum(r["speed"] for r in early) / len(early), 2),
        "speed_late": round(sum(r["speed"] for r in late) / len(late), 2),
        "window_reads": half,
    }
    return _no_store({"days": days, "reads": reads, "daily": daily_list,
                      "trend": trend, "totals": totals, "reason": ""})


@app.get("/api/history/{entry_id}")
def history_get(entry_id: str):
    try:
        rows = read_history()
    except Exception as exc:
        raise HTTPException(500, str(exc))
    for rec in rows:
        if str(rec.get("id")) == entry_id:
            return _history_full(rec)
    raise HTTPException(404, "unknown history id")


class PlaybackIn(BaseModel):
    """What the listener actually heard, measured by the page.

    Every bound is a sanity guard, not a policy: a negative or absurd number
    here would poison a trend for good, and a row is far cheaper to reject
    than to find later.
    """
    #: The speed the reader ASKED for. The ease-in means the opening seconds
    #: run slower, which is why `wpm` below is measured rather than derived.
    speed: float = Field(ge=0.1, le=5.0)
    #: Seconds of audio actually heard: the ramp clock, so a pause, a
    #: sentence gap and a wait for synthesis are all excluded.
    heard_seconds: float = Field(ge=0, le=86400)
    #: Words in the sentences heard to the END. Partial sentences are not
    #: counted, so this under-reports slightly and never over-reports.
    words_heard: int = Field(default=0, ge=0, le=10_000_000)
    segments_played: int = Field(default=0, ge=0, le=100000)
    segments_total: int = Field(default=0, ge=0, le=100000)
    finished: bool = False
    ramp_seconds: float | None = Field(default=None, ge=0, le=600)
    ramp_threshold: float | None = Field(default=None, ge=0.1, le=5.0)


class HistoryPatchIn(BaseModel):
    playback: PlaybackIn


@app.patch("/api/history/{entry_id}")
def history_patch(entry_id: str, req: HistoryPatchIn):
    """Attach listening numbers to a row that already exists.

    The only field a patch may touch is `playback`. Texts, badges and the
    timestamp are written once and never rewritten — a history row is a
    record of what happened, and an endpoint that could edit it would make it
    something else.
    """
    try:
        rec = update_history_playback(entry_id, req.playback.model_dump())
    except Exception as exc:
        raise HTTPException(500, str(exc))
    if rec is None:
        raise HTTPException(404, "unknown history id")
    return _history_list_item(rec)


@app.delete("/api/history/{entry_id}")
def history_delete(entry_id: str):
    try:
        removed = delete_history(entry_id)
    except Exception as exc:
        raise HTTPException(500, str(exc))
    if not removed:
        raise HTTPException(404, "unknown history id")
    return {"deleted": True}


# Always-on-start expiry: one best-effort pass at import (the server's
# startup path), throttling later POST-triggered passes via the timestamp.
try:
    _history_last_prune = time.time()
    prune_history(days=_HISTORY_RETENTION_DAYS)
except Exception:
    pass

# Bodies whose index line never landed (a crash mid-append) are dead weight.
try:
    sweep_history_orphans()
except Exception:
    pass


class SummarizeRequest(BaseModel):
    text: str = Field(default="", max_length=50000)
    lang: str = "sk"
    algorithm: str | None = None
    ratio: float | None = None
    sentences: int | None = None
    length_mode: str | None = None


@app.post("/api/summarize")
def summarize(req: SummarizeRequest):
    settings = read_settings()
    lang = req.lang if req.lang is not None else settings.get("lang", "sk")
    if lang == "auto":
        if req.text.strip():
            try:
                from detect_lang import detect_lang
                lang = detect_lang(req.text)
            except Exception:
                lang = "en"
        else:
            lang = "en"
    algo = req.algorithm if req.algorithm is not None else settings.get("summarize_algorithm", "lsa")
    ratio = req.ratio if req.ratio is not None else settings.get("summarize_ratio", 0.2)
    sentences = req.sentences if req.sentences is not None else settings.get("summarize_sentences", 3)
    length_mode = req.length_mode if req.length_mode is not None else settings.get("summarize_length_mode", "fixed")
    # Percent mode turns the ratio into a sentence count here, once, so every
    # lane below (AI prompt, offline model, free fallback) asks for the same.
    from summarize import target_sentences
    sentences = target_sentences(req.text, length_mode, ratio, sentences)

    def _emit(result, outcome, model=None, attempts=None):
        # The caller gets the same verdict the log gets. Without it a fallback
        # is invisible to everyone downstream: the answer still arrives, just
        # from a different engine than the one that was asked for.
        result["outcome"] = outcome
        _log_summarize(algo=algo, model=model, lang=lang, sentences=sentences,
                       original_len=len(req.text), outcome=outcome,
                       warning=result.get("warning"), attempts=attempts)
        return result

    if not req.text.strip():
        return _emit({"summary": req.text, "original_len": len(req.text), "summary_len": len(req.text), "algorithm": algo, "truncated": False}, "blank")

    if algo == "chain":
        # Ordered fallback: ask each switched-on lane in turn through this same
        # endpoint, so every lane keeps its own retries, log line and warning.
        # A lane that answered without a `warning` is the winner; one that fell
        # back to LSA is just a failure. Lanes with no key are skipped without
        # a request. `lsa` cannot fail, so a chain that reaches it always ends.
        order = [c["id"] for c in _clamp_chain(settings.get("summarize_chain")) if c["on"]]
        tried: list[dict] = []
        notes: list[str] = []
        last = None
        started = time.monotonic()
        for lane in order:
            # One chain, one client waiting: the hotkey gives up at 300 s, and a
            # lane can use up to 240 s. So a lane that is not LSA only starts
            # while there is room for a full attempt; LSA is instant and always
            # runs. (A lane already in flight is not cut short.)
            if lane != "lsa" and time.monotonic() - started > _CHAIN_BUDGET_S:
                tried.append({"lane": lane, "ok": False, "skipped": "time budget"})
                continue
            if not _chain_ready(lane, settings):
                tried.append({"lane": lane, "ok": False, "skipped": "no key"})
                continue
            res = summarize(SummarizeRequest(text=req.text, lang=lang, algorithm=lane,
                                             ratio=ratio, sentences=sentences))
            ok = not res.get("warning")
            tried.append({"lane": lane, "ok": ok})
            if ok:
                res["chain"] = tried
                if notes:
                    res["notes"] = notes
                _log_summarize(algo="chain", lane=res.get("algorithm"), model=res.get("model"), lang=lang, sentences=sentences,
                               original_len=len(req.text), outcome="ok", attempts=res.get("attempts"))
                return res
            notes.append(str(res["warning"])[:200])
            last = res
        # Nothing answered. Hand back the last lane's own fallback summary.
        if last is None:
            from summarize import summarize_text
            try:
                text = summarize_text(req.text, lang=lang, algorithm=FREE_EXTRACTIVE, ratio=ratio, sentences=sentences)
                last = {"summary": text, "original_len": len(req.text), "summary_len": len(text),
                        "algorithm": "lsa", "truncated": len(text) < len(req.text), "outcome": "fallback-lsa"}
            except Exception:
                last = {"summary": req.text, "original_len": len(req.text), "summary_len": len(req.text),
                        "algorithm": "lsa", "truncated": False, "outcome": "raw"}
        last["warning"] = ("Ordered fallback: no summarizer answered. " + " | ".join(notes))[:500]
        last["chain"] = tried
        _log_summarize(algo="chain", lane=last.get("algorithm"), model=last.get("model"), lang=lang, sentences=sentences,
                       original_len=len(req.text), outcome=last.get("outcome", "fallback-lsa"),
                       warning=last["warning"])
        return last

    if algo == "nim":
        model = str(settings.get("nim_model", "") or DEFAULT_MODEL)
        warning = None
        double_failed = False
        stats: dict = {}
        try:
            from summarize_nim import summarize_nim_text
            summary = summarize_nim_text(
                req.text, settings.get("nim_api_key", ""), model=model,
                lang=lang, sentences=sentences,
                prompt=str(settings.get("nim_prompt", "") or ""),
                retries=settings.get("summarize_retries", summarize_retry.DEFAULT_RETRIES),
                delay=settings.get("summarize_retry_delay", summarize_retry.DEFAULT_DELAY_S),
                stats=stats)
        except Exception as exc:            # NimError or anything else
            n = int(stats.get("attempts", 1) or 1)
            try:
                from summarize import summarize_text
                summary = summarize_text(req.text, lang=lang, algorithm=FREE_EXTRACTIVE,
                                         ratio=ratio, sentences=sentences)
            except Exception:
                summary = req.text
                double_failed = True
            # `warning` means FAILURE and nothing else: the hotkey speaks
            # FALLBACK_NOTICE on any truthy warning, so a "retry helped" note
            # here would announce "AI summary unavailable" over a good summary.
            # A recovery is reported by `attempts` alone. Cut at the
            # construction site too - the history row caps warning at 2000.
            # Two numbers, so two markers: `attempt` keys off n and `retr` keys
            # off n - 1. Keying the second off n is what rendered
            # "after 2 attempts (1 retries)", and a zero retry count is plural
            # in English, so (0 retries) is right too.
            warning = (f"NIM failed, local fallback: after {n} attempt{'' if n == 1 else 's'} "
                       f"({n - 1} retr{'y' if n - 1 == 1 else 'ies'}): {exc}")[:500]
        from summarize import _truncate     # same 5000-char treatment as the tail below
        summary = _truncate(summary, 5000)
        result = {"summary": summary, "original_len": len(req.text),
                  "summary_len": len(summary), "algorithm": "nim",
                  "model": model, "truncated": len(summary) < len(req.text),
                  "attempts": int(stats.get("attempts", 1) or 1)}
        if warning:
            result["warning"] = warning
        outcome = "ok" if not warning else ("raw" if double_failed else "fallback-lsa")
        return _emit(result, outcome, model=model, attempts=result["attempts"])

    elif algo == "google":
        model = str(settings.get("google_model", "") or GOOGLE_DEFAULT_MODEL)
        warning = None
        double_failed = False
        summary = None
        stats: dict = {}
        try:
            from summarize_google import summarize_google_text
            summary = summarize_google_text(
                req.text, settings.get("google_api_key", ""), model=model,
                lang=lang, sentences=sentences,
                prompt=str(settings.get("nim_prompt", "") or ""),
                retries=settings.get("summarize_retries", summarize_retry.DEFAULT_RETRIES),
                delay=settings.get("summarize_retry_delay", summarize_retry.DEFAULT_DELAY_S),
                stats=stats)
        except Exception as exc:            # GoogleError or anything else
            n = int(stats.get("attempts", 1) or 1)
            # Same two numbers as the NIM branch above, and the same rule: the
            # `retr` marker follows the retry count n - 1, not the attempt count.
            warning = (f"Google failed, local fallback: after {n} attempt{'' if n == 1 else 's'} "
                       f"({n - 1} retr{'y' if n - 1 == 1 else 'ies'}): {exc}")[:500]
            try:
                from summarize import summarize_text
                summary = summarize_text(req.text, lang=lang, algorithm=FREE_EXTRACTIVE,
                                         ratio=ratio, sentences=sentences)
            except Exception:
                summary = req.text
                double_failed = True
        from summarize import _truncate     # same 5000-char treatment as the tail below
        summary = _truncate(summary, 5000)
        result = {"summary": summary, "original_len": len(req.text),
                  "summary_len": len(summary), "algorithm": "google",
                  "model": model, "truncated": len(summary) < len(req.text),
                  "attempts": int(stats.get("attempts", 1) or 1)}
        if warning:
            result["warning"] = warning
        outcome = "ok" if not warning else ("raw" if double_failed else "fallback-lsa")
        return _emit(result, outcome, model=model, attempts=result["attempts"])

    elif algo == "openrouter":
        model = str(settings.get("openrouter_model", "") or OPENROUTER_DEFAULT_MODEL)
        warning = None
        double_failed = False
        summary = None
        stats: dict = {}
        try:
            from summarize_openrouter import summarize_openrouter_text
            summary = summarize_openrouter_text(
                req.text, settings.get("openrouter_api_key", ""), model=model,
                lang=lang, sentences=sentences,
                prompt=str(settings.get("nim_prompt", "") or ""),
                retries=settings.get("summarize_retries", summarize_retry.DEFAULT_RETRIES),
                delay=settings.get("summarize_retry_delay", summarize_retry.DEFAULT_DELAY_S),
                stats=stats)
        except Exception as exc:            # OpenRouterError or anything else
            n = int(stats.get("attempts", 1) or 1)
            # Same two numbers and the same rule as the NIM and Google branches.
            warning = (f"OpenRouter failed, local fallback: after {n} attempt{'' if n == 1 else 's'} "
                       f"({n - 1} retr{'y' if n - 1 == 1 else 'ies'}): {exc}")[:500]
            try:
                from summarize import summarize_text
                summary = summarize_text(req.text, lang=lang, algorithm=FREE_EXTRACTIVE,
                                         ratio=ratio, sentences=sentences)
            except Exception:
                summary = req.text
                double_failed = True
        from summarize import _truncate     # same 5000-char treatment as the tail below
        summary = _truncate(summary, 5000)
        result = {"summary": summary, "original_len": len(req.text),
                  "summary_len": len(summary), "algorithm": "openrouter",
                  "model": model, "truncated": len(summary) < len(req.text),
                  "attempts": int(stats.get("attempts", 1) or 1)}
        if warning:
            result["warning"] = warning
        outcome = "ok" if not warning else ("raw" if double_failed else "fallback-lsa")
        return _emit(result, outcome, model=model, attempts=result["attempts"])

    elif algo == "local":
        # The only AI lane that never uploads the text, so it is also the only
        # one that still works under SUPERTONIC_OFFLINE=1. Same fallback shape
        # as NIM and Gemini: a failure degrades to LSA rather than to nothing.
        model = LOCAL_MODEL_NAME
        warning = None
        double_failed = False
        try:
            summarize_local_text = _local_lane(settings).summarize_local_text
            summary = summarize_local_text(
                req.text, lang=lang, sentences=sentences,
                prompt=str(settings.get("nim_prompt", "") or ""))
        except Exception as exc:            # LocalError or anything else
            warning = f"local model failed, LSA fallback: {exc}"
            try:
                from summarize import summarize_text
                summary = summarize_text(req.text, lang=lang, algorithm=FREE_EXTRACTIVE,
                                         ratio=ratio, sentences=sentences)
            except Exception:
                summary = req.text
                double_failed = True
        from summarize import _truncate     # same 5000-char treatment as the tail below
        summary = _truncate(summary, 5000)
        result = {"summary": summary, "original_len": len(req.text),
                  "summary_len": len(summary), "algorithm": "local",
                  "model": model, "truncated": len(summary) < len(req.text)}
        if warning:
            result["warning"] = warning
        outcome = "ok" if not warning else ("raw" if double_failed else "fallback-lsa")
        return _emit(result, outcome, model=model)

    try:
        from summarize import summarize_text
    except ImportError:
        summary = req.text
        if len(summary) > 5000:
            cut = summary[:5000]
            best = -1
            for sep in (". ", "? ", "! ", ".\n", "?\n", "!\n"):
                idx = cut.rfind(sep)
                if idx > best:
                    best = idx
            if best != -1:
                summary = cut[: best + 1].strip()
            else:
                last_dot = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
                if last_dot != -1 and last_dot > 5000 * 0.5:
                    summary = cut[: last_dot + 1].strip()
                else:
                    ws = cut.rfind(" ")
                    if ws != -1 and ws > 5000 * 0.5:
                        summary = cut[:ws].strip()
                    else:
                        summary = cut.strip()[:5000]
        return _emit({"summary": summary, "original_len": len(req.text), "summary_len": len(summary), "algorithm": algo, "truncated": len(summary) < len(req.text)}, "raw")

    plain_warning = None
    try:
        summary = summarize_text(req.text, lang=lang, algorithm=(FREE_EXTRACTIVE if algo == "lsa" else algo), ratio=ratio, sentences=sentences)
        local_ok = True
    except Exception as exc:
        summary = req.text
        local_ok = False
        plain_warning = f"{algo} failed, read the original instead: {exc}"

    if len(summary) > 5000:
        cut = summary[:5000]
        best = -1
        for sep in (". ", "? ", "! ", ".\n", "?\n", "!\n"):
            idx = cut.rfind(sep)
            if idx > best:
                best = idx
        if best != -1:
            summary = cut[: best + 1].strip()
        else:
            last_dot = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
            if last_dot != -1 and last_dot > 5000 * 0.5:
                summary = cut[: last_dot + 1].strip()
            else:
                ws = cut.rfind(" ")
                if ws != -1 and ws > 5000 * 0.5:
                    summary = cut[:ws].strip()
                else:
                    summary = cut.strip()[:5000]

    tail = {"summary": summary, "original_len": len(req.text),
            "summary_len": len(summary), "algorithm": algo,
            "truncated": len(summary) < len(req.text)}
    if plain_warning:
        tail["warning"] = plain_warning
    return _emit(tail, "ok" if local_ok else "raw")


# --------------------------------------------------------------------------
# long-text batch jobs
# --------------------------------------------------------------------------

_cpu_warmed = False


def warm_cpu_engine() -> None:
    """Build the CPU engine in the background, once a job is running.

    A diverted preview would otherwise pay the 1.7s model load on top of its
    2.5s synth. Loading here costs the job nothing: it runs on a throwaway
    thread while the job holds the GPU. Only the first call starts a thread.
    """
    global _cpu_warmed
    if _cpu_warmed:
        return
    _cpu_warmed = True
    threading.Thread(target=cpu_engine, daemon=True).start()


def _cpu_released() -> None:
    """The engine freed its idle CPU copy; the next job warms it again."""
    global _cpu_warmed
    _cpu_warmed = False


_supertonic.on_cpu_release = _cpu_released


def _synth_for_job_cpu(text: str, voice: str, lang: str, total_steps: int,
                       speed: float):
    """The job's second lane. Same work, other engine."""
    return _synth_for_job(text, voice, lang, total_steps, speed, role=JOB_CPU)


def _synth_for_job(text: str, voice: str, lang: str, total_steps: int, speed: float,
                   role: str = JOB):
    warm_cpu_engine()
    text, _ = clean_text(text, engine_for(voice))
    if not re.search(r"[^\W_]", text, re.UNICODE):
        return np.zeros(0, dtype="float32"), 0.0     # a part with no words
    # D9 zero-waste: a job is a file to keep, never a highlighted read, so it
    # must never pay the timed-synthesis cost (a second phonemize per segment
    # plus a rows JSON write). `timings` defaulted True here, so accurate mode
    # bought rows nobody could ever see.
    wav, dur, _elapsed, _backend = synthesize(text, voice, lang, total_steps, speed,
                                              role=role, timings=False)
    seconds = float(np.sum(dur)) if isinstance(dur, np.ndarray) else float(dur)
    return wav, seconds


def _one_lane_for(voice: str) -> bool:
    """True when the voice's engine takes one request at a time (Gemini)."""
    try:
        return bool(getattr(engines.resolve(voice)[0], "one_lane", False))
    except LookupError:
        return False


def _segment_chars_for(voice: str) -> int:
    """Part size of a long recording for this voice's engine."""
    from jobs import MAX_SEGMENT_CHARS
    try:
        eng = engines.resolve(voice)[0]
    except LookupError:
        return MAX_SEGMENT_CHARS
    return int(getattr(eng, "job_segment_chars", 0) or MAX_SEGMENT_CHARS)


_jobs: "JobManager | None" = None
_jobs_lock = threading.Lock()


def jobs() -> "JobManager":
    global _jobs
    if _jobs is None:
        with _jobs_lock:
            if _jobs is None:
                _jobs = JobManager(_synth_for_job,
                                   synth_cpu=_synth_for_job_cpu,
                                   cpu_lane_open=cpu_lane_open,
                                   rate_for=rate_for,
                                   one_lane_for=_one_lane_for)
                # Fresh read: the top-level from-import is still the
                # pre-probe snapshot, the live flag sits on the module.
                from jobs import MP3_AVAILABLE as _live_mp3
                if _live_mp3 is False:
                    print(
                        "MP3 unavailable: libsndfile has no MPEG_LAYER_III "
                        "encoder; install a libsndfile build with MP3 "
                        "support or use WAV fallback output.",
                        flush=True,
                    )
    return _jobs


MAX_JOB_CHARS = 2_000_000  # about 1100 pages

MODEL_NAME = "supertonic-3"
try:
    from importlib.metadata import version as _pkg_version
    MODEL_VERSION = _pkg_version("supertonic")
except Exception:
    MODEL_VERSION = ""


def _caps_then_respell(text: str, lang: str, bypass: bool) -> tuple[str, int, bool]:
    """Caps then respell in one worker call; returns (text, caps count, applied).

    Async handlers call this once via run_in_threadpool so both steps stay off
    the event loop.
    """
    # markdown/code cleanup first — standalone, never gated by bypass
    settings = read_settings()
    # structure first: it only adds newlines, and it must see the "#" marks
    # while preprocess has not yet stripped them
    text = annotate(text, enabled=settings.get("preprocess_enabled", True))
    text = preprocess_text(text, enabled=settings.get("preprocess_enabled", True))
    # normalisation is a correctness step, not a preference: above the bypass
    text = normalize_text(text, lang, enabled=settings.get("normalize_enabled", True))
    if bypass:
        return text, 0, False
    text, caps_n = normalize_caps(text, lang)
    text, applied, _hits = _respell_per_language(text, lang, bypass, verify=False)
    return text, caps_n, applied


@app.post("/api/jobs")
async def create_job(
    text: str = Form(""),
    name: str = Form("Untitled"),
    voice: str = Form("F1"),
    lang: str = Form("sk"),
    total_steps: int = Form(4),
    speed: float = Form(1.0),
    bypass_respelling: bool = Form(False),
    file: UploadFile | None = File(None),
):
    if file is not None and file.filename:
        raw = await file.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("cp1250", errors="replace")  # common for Slovak
        name = file.filename.rsplit(".", 1)[0][:80] or name

    text = text.strip()
    if not text:
        raise HTTPException(400, "no text given")
    if len(text) > MAX_JOB_CHARS:
        raise HTTPException(400, f"text too long ({len(text)} chars, max {MAX_JOB_CHARS})")
    engine_for(voice)                        # 400 if no engine claims it
    if lang not in LANG_CODES:
        raise HTTPException(400, f"unknown language: {lang}")
    total_steps = max(1, min(16, total_steps))
    speed = max(0.7, min(3.0, speed))

    # Per-document freeze: detect once on the whole decoded text before
    # caps/respell; mixed-language long docs use whole-text winner.
    resolved = detect_lang(text) if lang == "auto" else lang
    assert resolved != "auto", "auto must be resolved before jobs"
    detected = resolved if lang == "auto" else None

    raw_text = text

    # once, here, before the text is cut into segments; `_synth_for_job` must
    # not repeat it or a two-step rule could fire twice on a resume
    text, _caps_n, applied = await run_in_threadpool(
        _caps_then_respell, text, resolved, bypass_respelling
    )

    try:
        job = jobs().create(text, name[:80], resolved, voice, total_steps, speed,
                            use_respelling=applied, detected_lang=detected,
                            raw_text=raw_text, model=MODEL_NAME, model_version=MODEL_VERSION,
                            max_chars=_segment_chars_for(voice))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return job.meta()


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": jobs().list()}


@app.post("/api/jobs/cleanup")
def cleanup_jobs():
    """Manual-only cleanup of dead jobs. Never runs automatically.

    Deletes jobs with `status in ("error","paused","pausing","cancelled")`
    that have no joined output (`has_output==False`); the `done` count is
    irrelevant (an error job with done=48 and 0 parts is still deletable).
    Jobs with output, plus running/queued/done jobs, are always kept.
    Returns `{deleted:[ids], kept:[ids]}`; idempotent (empty error set
    returns `{"deleted":[],"kept":[...]}` with 200).
    """
    mgr = jobs()
    deleted: list[str] = []
    kept: list[str] = []
    for meta in mgr.list():
        if meta["status"] in ("error", "paused", "pausing", "cancelled") \
                and not meta["has_output"]:
            if mgr.delete(meta["id"]):
                deleted.append(meta["id"])
                continue
        kept.append(meta["id"])
    return {"deleted": deleted, "kept": kept}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs().get(job_id)
    if not job:
        raise HTTPException(404, "no such job")
    return job.meta()


@app.post("/api/jobs/{job_id}/segments/{index}/rerender")
async def rerender_segment(job_id: str, index: int, text: str = Form("")):
    mgr = jobs()
    new_text: str | None = None
    if text.strip():
        job = mgr.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        new_text, _caps_n, _applied = await run_in_threadpool(
            _caps_then_respell, text.strip(), job.lang, not job.use_respelling
        )
    try:
        job = await run_in_threadpool(mgr.rerender, job_id, index, new_text)
    except KeyError:
        raise HTTPException(404, "no such job")
    except IndexError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return job.meta()


@app.post("/api/jobs/{job_id}/{action}")
def job_action(job_id: str, action: str):
    mgr = jobs()
    if action == "resume":
        ok = mgr.resume(job_id)
    elif action == "cancel":
        ok = mgr.cancel(job_id)
    else:
        raise HTTPException(400, "action must be resume or cancel")
    if not ok:
        raise HTTPException(409, f"cannot {action} this job now")
    return mgr.get(job_id).meta()


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if not jobs().delete(job_id):
        raise HTTPException(404, "no such job")
    return {"deleted": job_id}


def download_name(name: str) -> str:
    """A safe file name that keeps accented letters ("Sú všetky" stays "Sú všetky").

    Only characters Windows forbids, control characters, and path tricks become "_".
    Starlette sends non-ASCII names as RFC 5987 ``filename*``, so browsers keep them.
    """
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name or "").strip().strip(".")
    return safe or "audiobook"


@app.get("/api/jobs/{job_id}/download")
def download_job(job_id: str):
    job = jobs().get(job_id)
    if not job:
        raise HTTPException(404, "no such job")
    if not job.output.exists():
        raise HTTPException(409, "not finished yet")
    safe = download_name(job.name)
    return FileResponse(job.output, media_type="audio/mpeg", filename=f"{safe}.mp3")


@app.get("/favicon.ico")
def favicon():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="7" fill="#3b5bfd"/>'
        '<path d="M12 11v10M8 14v4M16 8v16M20 12v8M24 15v2" '
        'stroke="#fff" stroke-width="2.5" stroke-linecap="round"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


# --------------------------------------------------------------------------
# Ctrl+Tab pulses (see tabhook.py) - one SSE stream per open page
# --------------------------------------------------------------------------

async def _tab_event_stream():
    """Push one `tabcycle` event per swallowed Ctrl+Tab, plus keepalive pings.

    The hook thread bumps tabhook.pulses; this loop only reads it, so a plain
    int under the GIL is the whole synchronisation story. A dropped client
    cancels the generator and the finally gives the count back, which is what
    keeps the hook passive when no page is around.
    """
    tabhook.client_enter()
    try:
        seen = tabhook.pulses
        yield "event: ping\ndata: hello\n\n"     # instant "you are connected"
        last_beat = time.monotonic()
        while True:
            if tabhook.pulses != seen:
                seen = tabhook.pulses
                yield "event: tabcycle\ndata: tab\n\n"
                last_beat = time.monotonic()
            elif time.monotonic() - last_beat >= 15.0:
                yield ": ping\n\n"               # keepalive, not a client event
                last_beat = time.monotonic()
            await asyncio.sleep(0.03)
    finally:
        tabhook.client_exit()


@app.get("/api/tab-events")
def tab_events():
    return StreamingResponse(
        _tab_event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


def _schedule_process_exit(delay: float = 0.25) -> None:
    """Kill this process after `delay` seconds (daemon thread).

    Split out so tests can monkeypatch it and never die. `os._exit` skips
    atexit/on-exit hooks on purpose: the job is "leave nothing in memory",
    and a hung engine session must not block Quit.
    """
    def _die() -> None:
        time.sleep(delay)
        os._exit(0)

    threading.Thread(target=_die, daemon=True, name="tts-shutdown").start()


@app.post("/api/shutdown")
def api_shutdown() -> JSONResponse:
    """Tray Quit / full close: stop the Python server, not just the shell.

    Neutralino's `app.exit()` only tears down the window process. Under
    run.bat the server is a sibling, so the shell must ask us to die first;
    the 200 is written before the exit is scheduled so the caller always
    gets an answer while we are still alive. run.bat then reaps the
    clipboard reader (CLIP_PID) when this process exits.
    """
    _schedule_process_exit()
    return JSONResponse({"ok": True, "detail": "shutting down"})


@app.get("/")
def index():
    # no-cache = ask every time (a 304 when unchanged). With no header at all,
    # WebView2 kept serving the page from before an update, restart or not.
    return FileResponse(STATIC / "index.html", media_type="text/html",
                        headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn

    if tabhook.start():
        print("Ctrl+Tab tab-cycling hook active (SUPERTONIC_NO_TABHOOK=1 turns it off)")
    # The clipboard hotkeys run as a thread of this process; see
    # speak_clipboard.start_in_server. Imported here, not at the top, so tests
    # and tools that import app never load the hotkey lane.
    if os.environ.get("SUPERTONIC_HOTKEYS_EXTERNAL") != "1":
        import speak_clipboard
        if speak_clipboard.start_in_server():
            print("Clipboard hotkeys run inside the server "
                  "(SUPERTONIC_HOTKEYS_EXTERNAL=1 runs them as a separate process)")
    print(f"Open http://{HOST}:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
