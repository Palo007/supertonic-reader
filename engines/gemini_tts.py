# -*- coding: utf-8 -*-
"""Gemini API speech (AI Studio key), for long recordings only.

Ported from C:\\Backup\\CoDiNG\\GeminiTTS-automatizer\\tts_engine.py. What makes
it different from every other engine here is the free tier: about 10 requests
a day per model and 3 a minute. So:

- one request carries up to `MAX_CHARS` (~7.5 min of audio). `jobs.py` asks
  `job_segment_chars` and cuts long recordings to that size, not 1500;
- every request is booked with `DailyRequests` BEFORE it is sent, and a day
  that is used up pauses the job (`DailyLimitReached.pause_job`), it does
  not fail it. With `fallback` on, the other model is tried first;
- requests go one at a time, `MIN_GAP_S` apart (`one_lane` keeps the job's
  second lane away);
- live reading is refused (`role="preview"`): the Quick tab, the clipboard
  hotkey and the browser extension would each spend a day's request on a
  sentence.

Voices: 30 names, each speaks every language Gemini knows (the language
comes from the text). `list_voices()` returns all 30 (when a key is set).
They start hidden: app.py puts every "gemini:" name in `hidden_voices`
once, and the Voices tab shows or hides them like any other voice.
The key is `google_api_key`, the same key the Gemini summary uses.

Extra keys (`gemini_tts_extra_keys`, speech only): each key has its own
daily counter, so when Google says one key's day is over the next key is
tried. Google counts the free tier per Cloud PROJECT, so keys only add
requests when they come from different projects. The main key keeps the
plain model name as its counter (`quota_bucket`), so today's count survives.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

import numpy as np

from cloud_quota import DailyLimitReached, DailyRequests, QuotaExceeded
from downloads import offline

from .base import Capabilities, Licence, Licences, Synth, TTSEngine, Voice

API = "https://generativelanguage.googleapis.com/v1beta/models"
SAMPLE_RATE = 24000              # raw 16-bit PCM, mono
REQUEST_TIMEOUT_S = 240
MIN_GAP_S = 21                   # free tier: 3 requests per minute
MAX_CHARS = 7000                 # ~7.5 min of audio (model cap ~10.9 min)
DAILY_LIMIT = 10                 # free tier, per model, per Pacific day

#: model id -> label. The cheaper one first: it is the default.
MODELS = {
    "gemini-3.8-flash-lite-tts": "3.8 Flash Lite (cheaper)",
    "gemini-3.8-flash-tts": "3.8 Flash (best)",
}
DEFAULT_MODEL = next(iter(MODELS))

#: name -> (gender, character). Gender is Google's own (google_voices.json,
#: the same 30 names as Chirp 3 HD); the character word is Gemini's docs.
VOICES = {
    "Achernar": ("female", "soft"), "Achird": ("male", "friendly"),
    "Algenib": ("male", "gravelly"), "Algieba": ("male", "smooth"),
    "Alnilam": ("male", "firm"), "Aoede": ("female", "breezy"),
    "Autonoe": ("female", "bright"), "Callirrhoe": ("female", "easy-going"),
    "Charon": ("male", "informative"), "Despina": ("female", "smooth"),
    "Enceladus": ("male", "breathy"), "Erinome": ("female", "clear"),
    "Fenrir": ("male", "excitable"), "Gacrux": ("female", "mature"),
    "Iapetus": ("male", "clear"), "Kore": ("female", "firm"),
    "Laomedeia": ("female", "upbeat"), "Leda": ("female", "youthful"),
    "Orus": ("male", "firm"), "Puck": ("male", "upbeat"),
    "Pulcherrima": ("female", "forward"), "Rasalgethi": ("male", "informative"),
    "Sadachbia": ("male", "lively"), "Sadaltager": ("male", "knowledgeable"),
    "Schedar": ("male", "even"), "Sulafat": ("female", "warm"),
    "Umbriel": ("male", "easy-going"), "Vindemiatrix": ("female", "gentle"),
    "Zephyr": ("female", "bright"), "Zubenelgenubi": ("male", "casual"),
}

_LICENCES = Licences(
    runtime=Licence("custom", "https://ai.google.dev/gemini-api/terms",
                    "Gemini API service; audio is yours to use under its terms"),
    weights=Licence("custom", "https://ai.google.dev/gemini-api/terms"),
    voice=Licence("custom", "https://ai.google.dev/gemini-api/terms"),
)


class GeminiTTSError(RuntimeError):
    """A Gemini call failed. The message says why."""


class _ApiError(Exception):
    def __init__(self, kind: str, msg: str):
        super().__init__(msg)
        self.kind = kind     # day | minute | server | timeout | empty | cut | fatal


def _post(model: str, key: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{API}/{model}:generateContent",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        # The key goes in a header, never the URL, so it is not in any log.
        headers={"x-goog-api-key": key,
                 "Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        msg = e.read()[:800].decode("utf-8", "replace")
        if e.code == 429:
            day = re.search(r"PerDay|per day|daily", msg, re.I)
            raise _ApiError("day" if day else "minute", msg) from e
        if e.code >= 500:
            raise _ApiError("server", f"HTTP {e.code}: {msg}") from e
        raise _ApiError("fatal", f"HTTP {e.code}: {msg}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise _ApiError("timeout", str(e)) from e


def split_for_gemini(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Whole sentences packed into pieces of at most `max_chars`."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?…])\s+", text):
        while len(s) > max_chars:                     # one giant sentence
            cut = max(s.rfind(", ", 0, max_chars), s.rfind(" ", 0, max_chars))
            cut = cut + 1 if cut > 0 else max_chars
            if cur:
                out.append(cur)
                cur = ""
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if cur and len(cur) + 1 + len(s) > max_chars:
            out.append(cur)
            cur = ""
        cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def _decode(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    if raw[:4] == b"RIFF":                            # a WAV file: skip its header
        idx = raw.find(b"data")
        raw = raw[idx + 8:] if idx >= 0 else raw[44:]
    raw = raw[: len(raw) // 2 * 2]
    return np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0


class GeminiTTSEngine(TTSEngine):
    id = "gemini"
    #: "free" tells it apart from the Google Cloud voices with the same names
    label = "Gemini (free tier, long text only)"
    sample_rate = SAMPLE_RATE
    #: read by `app._any_voice_for`: a paid voice is never a stand-in
    costs_money = True
    #: read by `jobs.py` through app.py: segment size and "no second lane"
    job_segment_chars = MAX_CHARS
    one_lane = True
    capabilities = Capabilities(
        speed_min=0.5, speed_max=3.0, model_speed_limit=1.0,
        steps=None, default_steps=None, gpu=False, handles_speed=False,
        # Gemini reads every language by its own rules: no Slovak respelling.
        native_g2p=frozenset({"sk", "cs", "en", "de", "pl", "hu", "uk", "ru",
                              "ar", "bg", "da", "el", "es", "et", "fi", "fr",
                              "hi", "hr", "id", "it", "ja", "ko", "lt", "lv",
                              "nl", "pt", "ro", "sl", "sv", "tr", "vi", "zh"}),
    )

    def __init__(self, quota: DailyRequests,
                 get_settings: Callable[[], dict],
                 post: Callable[..., dict] = _post,
                 sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = lambda m: print(m, flush=True)):
        self.quota = quota
        self._settings = get_settings
        self._post = post
        self._sleep = sleep
        self._log = log
        self._lock = threading.Lock()     # one request at a time
        self._last = 0.0

    # -- settings ------------------------------------------------------------

    def _s(self) -> dict:
        try:
            return self._settings() or {}
        except Exception:
            return {}

    def key(self) -> str:
        """The main Gemini API key: Summary uses the same key."""
        return str(self._s().get("google_api_key") or "").strip()

    def keys(self) -> list[str]:
        """The main key first, then the extra speech keys, no repeats."""
        extra = self._s().get("gemini_tts_extra_keys") or []
        if isinstance(extra, str):
            extra = re.split(r"[\s,;]+", extra)
        out: list[str] = []
        for k in [self.key(), *extra]:
            k = str(k or "").strip()
            if k and k not in out:
                out.append(k)
        return out

    def quota_bucket(self, model: str, key: str) -> str:
        """The counter name for one model on one key. The main key keeps the
        plain model name; an extra key gets a short hash, never the key."""
        if key == self.key():
            return model
        return f"{model}#{hashlib.sha256(key.encode('utf-8')).hexdigest()[:8]}"

    def usage(self) -> dict:
        """Today's use per model, summed over every key. `limit` is the total
        for all keys, so the Long text line needs no change to add it up."""
        keys = self.keys() or [""]
        buckets = {m: [self.quota_bucket(m, k) for k in keys] for m in MODELS}
        raw = self.quota.usage([b for bs in buckets.values() for b in bs])
        used = {m: sum(int(raw["used"].get(b, 0)) for b in bs)
                for m, bs in buckets.items()}
        return {"day": raw["day"], "limit": raw["limit"] * len(keys),
                "per_key_limit": raw["limit"], "keys": len(keys), "used": used}

    def models(self) -> list[str]:
        """The model to use first, then the fallback (if allowed)."""
        s = self._s()
        first = s.get("gemini_tts_model") if s.get("gemini_tts_model") in MODELS else DEFAULT_MODEL
        rest = [m for m in MODELS if m != first] if s.get("gemini_tts_fallback", True) else []
        return [first] + rest

    def style(self) -> str:
        return str(self._s().get("gemini_tts_style") or "").strip()

    @property
    def version(self) -> str:          # goes into the audio cache key
        h = hashlib.sha1(self.style().encode("utf-8")).hexdigest()[:8]
        return f"v1-{self.models()[0]}-{h}"

    # -- discovery -----------------------------------------------------------

    def list_voices(self) -> list[Voice]:
        # All 30, like any engine. Which ones show in the Voice boxes is the
        # Voices tab's job (settings.hidden_voices); they start hidden there.
        if not self.key():
            return []
        return [Voice(id=n, label=f"{n} ({t}) · free", languages=(), gender=g,
                      sample_rate=SAMPLE_RATE, licences=_LICENCES,
                      notes="Gemini cloud voice; long recordings only")
                for n, (g, t) in sorted(VOICES.items())]

    def backend_name(self) -> str:
        return "Gemini"

    def is_loaded(self) -> bool:
        return self.is_ready()

    # -- the work ------------------------------------------------------------

    def synthesize(self, text: str, voice: str, lang: str, *,
                   total_steps: int | None = None, speed: float = 1.0,
                   role: str = "job") -> Synth:
        if role == "preview":
            raise GeminiTTSError(
                "Gemini voices are for long recordings only "
                "(each read would use one of ~10 free requests a day)")
        if offline():
            raise GeminiTTSError("offline mode is on")
        key = self.key()
        if not key:
            raise GeminiTTSError("Gemini API key is not set")
        if voice not in VOICES:
            raise GeminiTTSError(f"unknown Gemini voice: {voice}")
        t0 = time.time()
        parts = [self._one(piece, voice, self.keys()) for piece in split_for_gemini(text)]
        wav = np.concatenate(parts) if parts else np.zeros(0, dtype="float32")
        return Synth(wav, len(wav) / SAMPLE_RATE, SAMPLE_RATE,
                     self.backend_name(), time.time() - t0)

    def _wait_gap(self) -> None:
        wait = MIN_GAP_S - (time.time() - self._last)
        if wait > 0:
            self._sleep(wait)

    def _one(self, text: str, voice: str, keys: list[str] | str) -> np.ndarray:
        """One request, with the source tool's rules for limits and failures.

        Tries (model, key) pairs in order: the first model on every key, then
        the fallback model on every key. A key Google refuses (bad key, no
        access) is skipped for this piece while another key is left."""
        if isinstance(keys, str):
            keys = [keys]
        style = self.style()
        prompt = f"## Style:\n{style}\n\n## Transcript:\n{text}" if style else text
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}}},
            },
        }
        models = self.models()
        pairs = [(m, k) for m in models for k in keys]
        refused: set[str] = set()                  # keys Google said no to
        failures = minute_waits = 0
        with self._lock:
            while True:
                pick = next(((m, k) for m, k in pairs if k not in refused
                             and self.quota.left(self.quota_bucket(m, k)) > 0), None)
                if pick is None:
                    many = f" on all {len(keys)} keys" if len(keys) > 1 else ""
                    raise DailyLimitReached(
                        "Gemini: today's free requests are used up for "
                        + " and ".join(models) + many + ". Finished parts are "
                        "kept. Press Resume after 9:00 (Slovak time).")
                model, key = pick
                bucket = self.quota_bucket(model, key)
                self._wait_gap()
                try:
                    self.quota.reserve(bucket)     # booked before it is sent
                except QuotaExceeded:
                    continue                       # raced to zero: next pair
                self._last = time.time()
                try:
                    d = self._post(model, key, body)
                    cand = (d.get("candidates") or [{}])[0]
                    finish = cand.get("finishReason", "?")
                    try:
                        data = cand["content"]["parts"][0]["inlineData"]["data"]
                    except (KeyError, IndexError, TypeError):
                        raise _ApiError("empty", f"no audio returned (finishReason={finish})")
                    if finish != "STOP":
                        raise _ApiError("cut", f"audio may be cut short (finishReason={finish})")
                    return _decode(data)
                except _ApiError as e:
                    which = f" on key {keys.index(key) + 1}" if len(keys) > 1 else ""
                    if e.kind == "day":
                        self.quota.mark_used_up(bucket)
                        self._log(f"[gemini] daily limit of {model}{which} reached")
                        continue
                    # Only a refused KEY moves on; a bad request would fail
                    # the same way on every key and spend one request each.
                    if (e.kind == "fatal"
                            and re.search(r"HTTP (401|403)|API[ _]key", str(e), re.I)
                            and any(k != key and k not in refused for k in keys)):
                        refused.add(key)
                        self._log(f"[gemini] key {keys.index(key) + 1} refused, "
                                  f"trying the next key: {str(e)[:200]}")
                        continue
                    if e.kind == "minute":
                        minute_waits += 1
                        if minute_waits > 5:
                            raise GeminiTTSError(f"still rate limited after 5 minutes: {e}")
                        self._log("[gemini] per-minute limit hit, waiting 60 s")
                        self._sleep(60)
                        continue
                    if e.kind == "fatal":
                        raise GeminiTTSError(str(e)) from e
                    failures += 1
                    self._log(f"[gemini] problem ({e.kind}): {str(e)[:200]}")
                    if failures >= 2:
                        raise GeminiTTSError(
                            f"Gemini failed twice ({e.kind}). Finished parts are kept; "
                            "press Resume to try again.") from e
                    self._sleep(30)
