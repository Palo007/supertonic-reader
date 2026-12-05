"""Disk cache for finished audio — pure module, no app state.

Public API:
    key_for(text, voice, lang, total_steps, speed[, engine, version, style, pace]) -> str
    get(key) -> np.ndarray | None
    put(key, wav, sample_rate) -> bool
    stats() -> dict
    clear() -> int
    enabled() -> bool

Why this exists: every Speak click runs the model again, even for text that was
just spoken. The clipboard hotkey makes it worse — the same paragraph is often
re-read two or three times while you decide what it said. Reading a WAV back is
hundreds of times cheaper than synthesising it, so a repeat becomes instant.

What is stored is the **final** audio, after the ffmpeg speed-up, so `speed` is
part of the key and a hit needs no further work. Duration is not stored: it is
recomputed as ``len(wav) / SAMPLE_RATE``, exactly as ``/api/speak`` already
does for its own reporting.

Samples are written as 16-bit PCM, which is what the browser is served anyway.
A cached clip is therefore quantised where a fresh one is float32 — inaudible,
and MP3 output is lossier still. It halves the disk cost.

Location: ``~/.cache/supertonic3/audio``, beside the downloaded model, so the
project folder stays clean.

    SUPERTONIC_NO_CACHE=1      turn it off completely
    SUPERTONIC_CACHE_DIR=path  put it somewhere else
    SUPERTONIC_CACHE_MB=512    size cap; oldest-used files are dropped first

Every failure here is swallowed and logged. A broken or full cache must never
stop you getting audio — the worst it may do is make you wait for the model.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

# Bump to throw away every cached clip, e.g. after a change that alters what
# the same inputs produce. It is hashed into every key, so old files simply
# stop being asked for and age out of the size cap on their own.
# v3: clips rendered at model 1.5x carry truncated tails; trim-at-serve cannot repair them.
KEY_VERSION = 3

_DEFAULT_DIR = Path.home() / ".cache" / "supertonic3" / "audio"
_DEFAULT_CAP_MB = 512

_lock = threading.Lock()
_bytes_since_sweep = 0


def enabled() -> bool:
    return os.environ.get("SUPERTONIC_NO_CACHE", "").strip().lower() not in {
        "1", "true", "yes", "on"}


def cache_dir() -> Path:
    raw = os.environ.get("SUPERTONIC_CACHE_DIR", "").strip()
    return Path(raw).expanduser() if raw else _DEFAULT_DIR


def cap_bytes() -> int:
    try:
        mb = float(os.environ.get("SUPERTONIC_CACHE_MB", _DEFAULT_CAP_MB))
    except ValueError:
        mb = _DEFAULT_CAP_MB
    return int(max(0.0, mb) * 1024 * 1024)


def key_for(text: str, voice: str, lang: str, total_steps: int,
            speed: float, engine: str = "supertonic", version: str = "3",
            style: str = "", pace: str = "") -> str:
    """One key per distinct request. Every input that changes the audio is in.

    `speed` is rounded to 4 places so a slider that emits 1.0500000000000002
    still hits the clip it made a moment ago.

    `engine` and `version` are what make this safe with more than one engine.
    Piper and Supertonic given the same text and the same voice name produce
    genuinely different audio, and new weights are new audio too. The
    execution provider is deliberately still absent: one engine on the GPU and
    on the CPU produces the same clip, and the DirectML fallback depends on
    that staying true.

    They also settle a second question. A clip's duration is read back as
    ``len(wav) / rate``, and the rate comes from the voice rather than the
    file - which is only correct if a key can never name audio at some other
    rate. Because a rate change means either a different voice, a different
    engine or a different version, and all three are in the key, it cannot.
    """
    parts = (str(KEY_VERSION), engine, str(version), text, voice, lang,
             str(int(total_steps)), f"{float(speed):.4f}")
    if style:
        # Only when asked for: no style (and so no pace, which the model only
        # applies with a style) leaves every existing key exactly as it was.
        parts += (f"style={style}", f"pace={pace}")
    blob = "\x00".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:32]


def _path(key: str) -> Path:
    return cache_dir() / f"{key}.wav"


def get(key: str) -> np.ndarray | None:
    """The cached clip, or None. Never raises."""
    if not enabled():
        return None
    p = _path(key)
    try:
        wav, _sr = sf.read(p, dtype="float32", always_2d=False)
    except Exception:
        return None                      # missing, half-written, or unreadable
    if getattr(wav, "size", 0) == 0:
        return None
    try:
        os.utime(p, None)                # mark as recently used, for eviction
    except OSError:
        pass
    return np.asarray(wav, dtype=np.float32)


def put(key: str, wav: np.ndarray, sample_rate: int) -> bool:
    """Store a finished clip. True when it landed. Never raises.

    The model hands back shape ``(1, N)``, and `sf.write` would read that
    second axis as N channels and refuse the file. Squeezing to mono 1-D is
    what every other consumer in the app already does — `_faster`,
    `trim_silence` and the job writer all call `.squeeze()` on arrival.
    """
    global _bytes_since_sweep
    if not enabled() or wav is None or getattr(wav, "size", 0) == 0:
        return False
    cap = cap_bytes()
    if cap <= 0:
        return False

    mono = np.asarray(wav, dtype=np.float32).squeeze()
    if mono.ndim != 1 or mono.size == 0:
        return False                     # not a mono clip; do not guess
    wav = mono

    p = _path(key)
    tmp = p.with_suffix(".wav.tmp")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(tmp, wav, sample_rate, subtype="PCM_16", format="WAV")
        os.replace(tmp, p)
    except Exception as exc:
        print(f"audio cache write failed ({type(exc).__name__}: {exc}); "
              f"synthesis is unaffected", flush=True)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False

    # Sweeping means listing the directory, so do it only once the cache has
    # grown by a tenth of the cap since the last sweep - not on every write.
    with _lock:
        _bytes_since_sweep += p.stat().st_size if p.exists() else 0
        due = _bytes_since_sweep >= max(cap // 10, 1024 * 1024)
        if due:
            _bytes_since_sweep = 0
    if due:
        _sweep(cap)
    return True


def _sweep(cap: int) -> int:
    """Drop least-recently-used files until well under the cap. Returns count.

    Trims to 90% of the cap rather than exactly the cap, so the next few writes
    do not each trigger another sweep.
    """
    try:
        files = [(f.stat().st_mtime, f.stat().st_size, f)
                 for f in cache_dir().glob("*.wav")]
    except OSError:
        return 0

    total = sum(size for _m, size, _f in files)
    if total <= cap:
        return 0

    target = int(cap * 0.9)
    dropped = 0
    for _mtime, size, f in sorted(files):          # oldest use first
        if total <= target:
            break
        try:
            f.unlink()
        except OSError:
            continue
        total -= size
        dropped += 1
    return dropped


def stats() -> dict:
    """Files, size and settings — for the /api/cache endpoint."""
    d = cache_dir()
    count = 0
    total = 0
    try:
        for f in d.glob("*.wav"):
            count += 1
            total += f.stat().st_size
    except OSError:
        pass
    return {
        "enabled": enabled(),
        "dir": str(d),
        "files": count,
        "size_mb": round(total / 1e6, 1),
        "cap_mb": round(cap_bytes() / 1e6, 1),
    }


def clear() -> int:
    """Delete every cached clip. Returns how many files went."""
    global _bytes_since_sweep
    gone = 0
    try:
        for f in cache_dir().glob("*.wav"):
            try:
                f.unlink()
                gone += 1
            except OSError:
                pass
    except OSError:
        pass
    with _lock:
        _bytes_since_sweep = 0
    return gone
