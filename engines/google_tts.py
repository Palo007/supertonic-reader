# -*- coding: utf-8 -*-
"""Google Cloud Text-to-Speech, behind the same door as the local engines.

The only cloud engine. Two things make it different from Piper or Kokoro, and
both are about money rather than sound:

- every character sent can cost real money once the month's free pool is
  gone, so every request first books its characters with `cloud_quota` and
  is refused, unsent, past the limit;
- only the voice tiers that HAVE a free pool are offered at all. Studio,
  Polyglot, Chirp HD (not 3) and Gemini voices are dropped from the list, so
  they cannot be chosen by mistake.

The voice list comes from Google's free `voices.list` call, which costs no
characters. The app fetches it once (`fetch_voices`) and keeps it in a file;
`list_voices()` only reads that file, because listing voices must never touch
the network. No key, or no file, means no voices - the engine simply looks
not installed.

Speed is left to the router (`handles_speed=False`). Chirp 3 HD and the
older tiers do not take one rate control the same way, and ffmpeg already
does it for Piper at no cost.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from cloud_quota import MonthlyQuota
from downloads import offline

from .base import Capabilities, Licence, Licences, Synth, TTSEngine, Voice

API = "https://texttospeech.googleapis.com/v1"
SAMPLE_RATE = 24000
TIMEOUT_S = 60.0

#: Google refuses an input over 5000 bytes. A margin stays for the JSON.
MAX_INPUT_BYTES = 4500

#: Voice-name marker -> the free pool it draws from. Anything else is dropped.
TIERS = (
    ("-Chirp3-HD-", "chirp3-hd"),
    ("-Wavenet-", "wavenet"),
    ("-Neural2-", "neural2"),
    ("-Standard-", "standard"),
)

_LICENCES = Licences(
    runtime=Licence("custom", "https://cloud.google.com/terms",
                    "Google Cloud service; audio is yours to use under its terms"),
    weights=Licence("custom", "https://cloud.google.com/terms"),
    voice=Licence("custom", "https://cloud.google.com/terms"),
)


class GoogleTTSError(RuntimeError):
    """A Google call failed. The message says why."""


def tier_of(name: str) -> str | None:
    for marker, tier in TIERS:
        if marker in name:
            return tier
    return None


def _post(path: str, key: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{API}/{path}", data=data, method="GET" if body is None else "POST",
        # The key goes in a header, never the URL, so it is not in any log.
        headers={"X-Goog-Api-Key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", "replace")
        raise GoogleTTSError(f"Google TTS HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise GoogleTTSError(f"Google TTS unreachable: {exc}") from exc


def fetch_voices(key: str) -> list[dict]:
    """Every voice in a free tier, from `voices.list`. Costs no characters."""
    if offline():
        raise GoogleTTSError("offline mode is on")
    rows = []
    for v in _post("voices", key).get("voices", []):
        name = str(v.get("name", ""))
        if tier_of(name) is None:
            continue
        rows.append({"name": name,
                     "languages": list(v.get("languageCodes", [])),
                     "gender": str(v.get("ssmlGender", "")).lower()})
    rows.sort(key=lambda r: r["name"])
    return rows


def split_for_google(text: str, limit: int = MAX_INPUT_BYTES) -> list[str]:
    """Cut text into pieces under `limit` UTF-8 bytes, at sentence ends first."""
    if len(text.encode("utf-8")) <= limit:
        return [text]
    out, cur = [], ""
    for part in re.split(r"(?<=[.!?…])\s+|\s+", text):
        cand = f"{cur} {part}" if cur else part
        if len(cand.encode("utf-8")) <= limit:
            cur = cand
            continue
        if cur:
            out.append(cur)
        while len(part.encode("utf-8")) > limit:     # one giant "word"
            cut = limit // 4                          # 4 bytes per char at worst
            out.append(part[:cut])
            part = part[cut:]
        cur = part
    if cur:
        out.append(cur)
    return out


class GoogleTTSEngine(TTSEngine):
    id = "google"
    #: "cloud" tells it apart from the free Gemini voices with the same names:
    #: this one needs a Cloud project with billing on (docs/gemini-vs-google-cloud-voices.html)
    label = "Google Cloud (billing account)"
    version = "v1"
    sample_rate = SAMPLE_RATE
    #: read by `app._any_voice_for`: a paid voice is never a stand-in
    costs_money = True
    capabilities = Capabilities(
        speed_min=0.5, speed_max=3.0, model_speed_limit=1.0,
        steps=None, default_steps=None, gpu=False,
        handles_speed=False,
        # Google reads every language it speaks by its own rules, so the
        # router must not respell Slovak first.
        native_g2p=frozenset({"sk", "cs", "en", "de", "pl", "hu", "uk", "ru",
                              "ar", "bg", "da", "el", "es", "et", "fi", "fr",
                              "hi", "hr", "id", "it", "ja", "ko", "lt", "lv",
                              "nl", "pt", "ro", "sl", "sv", "tr", "vi", "zh"}),
    )

    def __init__(self, voices_path: Path, quota: MonthlyQuota,
                 get_key: Callable[[], str],
                 get_langs: Callable[[], list[str]] = lambda: ["sk", "en"],
                 post: Callable[..., dict] = _post):
        self.voices_path = Path(voices_path)
        self.quota = quota
        self._get_key = get_key
        self._get_langs = get_langs
        self._post = post
        self._cache: tuple | None = None

    # -- discovery ---------------------------------------------------------

    def list_voices(self) -> list[Voice]:
        # Settings may not be readable yet (the app asks for languages while
        # it is still importing), and "no key" is a normal state, not an error.
        try:
            if not self._get_key().strip():
                return []
            want = tuple(sorted(set(self._get_langs())))
            stamp = self.voices_path.stat().st_mtime_ns
        except Exception:
            return []
        # Voice names are resolved many times per request; parse the file
        # once per change, not once per lookup.
        if self._cache and self._cache[0] == (stamp, want):
            return self._cache[1]
        try:
            rows = json.loads(self.voices_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        out = self._build(rows, set(want))
        self._cache = ((stamp, want), out)
        return out

    def _build(self, rows: list, want: set) -> list[Voice]:
        out = []
        for r in rows:
            name = r.get("name", "")
            tier = tier_of(name)
            if tier is None:
                continue
            langs = tuple(sorted({c.split("-")[0].lower()
                                  for c in r.get("languages", [])}))
            if want and not want.intersection(langs):
                continue
            locale = (r.get("languages") or ["?"])[0]
            short = name.rsplit("-", 1)[-1]
            out.append(Voice(
                id=name, label=f"{short} ({tier}, {locale}) · cloud", languages=langs,
                gender=r.get("gender") if r.get("gender") in ("male", "female", "neutral") else "unknown",
                sample_rate=SAMPLE_RATE, licences=_LICENCES,
                notes=f"cloud voice; uses the free {tier} pool"))
        return out

    def backend_name(self) -> str:
        return "Google Cloud"

    def is_loaded(self) -> bool:
        return self.is_ready()

    # -- the work ----------------------------------------------------------

    def synthesize(self, text: str, voice: str, lang: str, *,
                   total_steps: int | None = None, speed: float = 1.0,
                   role: str = "job") -> Synth:
        """One or more `text:synthesize` calls, each booked before it is sent.

        No retries on purpose: a retry is another set of characters.
        """
        if offline():
            raise GoogleTTSError("offline mode is on")
        key = self._get_key().strip()
        if not key:
            raise GoogleTTSError("Google Cloud TTS key is not set")
        tier = tier_of(voice)
        if tier is None:
            raise GoogleTTSError(f"{voice} is not in a free tier; blocked")
        locale = voice.split("-", 2)
        locale = "-".join(locale[:2]) if len(locale) > 2 else "en-US"

        parts, t0 = [], time.time()
        for piece in split_for_google(text):
            if not piece.strip():
                continue
            self.quota.reserve(tier, len(piece))      # raises before sending
            res = self._post("text:synthesize", key, {
                "input": {"text": piece},
                "voice": {"languageCode": locale, "name": voice},
                "audioConfig": {"audioEncoding": "LINEAR16",
                                "sampleRateHertz": SAMPLE_RATE},
            })
            parts.append(_decode(res.get("audioContent", "")))
        elapsed = time.time() - t0

        wav = np.concatenate(parts) if parts else np.zeros(0, dtype="float32")
        return Synth(wav, len(wav) / SAMPLE_RATE, SAMPLE_RATE,
                     self.backend_name(), elapsed)


def _decode(b64: str) -> np.ndarray:
    """LINEAR16 comes back as a whole WAV file; read it to float32."""
    raw = base64.b64decode(b64)
    if raw[:4] != b"RIFF":
        pcm = np.frombuffer(raw, dtype="<i2")
    else:
        with wave.open(io.BytesIO(raw)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            if w.getnchannels() > 1:
                pcm = pcm.reshape(-1, w.getnchannels())[:, 0]
    return (pcm.astype("float32") / 32768.0)
