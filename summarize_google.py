"""Google Gemini chat client — pure module, stdlib only.

Summarizes text through Google's Gemini REST API
(`https://generativelanguage.googleapis.com/v1beta/models/<model>:generateContent`).
The API key, model and prompt live in clipboard.json (server-side); this module
only makes the HTTP calls and maps every failure to GoogleError.

Pure module: no side effects on import. All failures raise GoogleError with
a message meant for the /api/summarize warning field.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from urllib.parse import quote

import summarize_retry
from downloads import offline
from summarize import _truncate
# DEFAULT_PROMPT is re-exported, not used here: both AI lanes must share
# one default prompt, and test_summarize_lang_lock pins that they do.
from summarize_nim import DEFAULT_PROMPT, build_prompt  # noqa: F401

GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.6-flash"
FALLBACK_MODELS = [
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
]

_MAX_INPUT_CHARS = 30000
_MAX_TOKENS = 1024
_TEMPERATURE = 0.3
_TIMEOUT_S = 180.0


class GoogleError(RuntimeError):
    """A Google call could not be completed. The message says why."""


def _raise_google_http(exc: urllib.error.HTTPError) -> "GoogleError":
    detail = exc.read()[:200].decode("utf-8", "replace")
    return GoogleError(f"Google HTTP {exc.code}: {detail}")


def _generate(api_key: str, model: str, prompt: str, text: str,
              retries: int = summarize_retry.DEFAULT_RETRIES,
              delay: float = summarize_retry.DEFAULT_DELAY_S,
              sleep: Callable[[float], None] = time.sleep,
              rng: Callable[[], float] = random.random,
              stats: dict | None = None) -> str:
    """One generateContent call. Raises GoogleError on anything but success."""
    bare = model.removeprefix("models/")
    segment = quote(bare, safe="")
    safe = _truncate(text.replace("</source_text", "<\\/source_text"), _MAX_INPUT_CHARS)
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt + "\n\n<source_text>\n" + safe + "\n</source_text>"}]}],
        "generationConfig": {
            "maxOutputTokens": _MAX_TOKENS,
            "temperature": _TEMPERATURE,
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{GOOGLE_BASE_URL}/models/{segment}:generateContent",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    # The retry wraps ONLY the raw urlopen: the policy classifies the transport
    # exception and re-raises whichever one survives, so the two messages below
    # are unchanged. `stats` goes to with_retry because the helper owns the
    # counter and writes it in a finally — an exhausted sequence raises, so a
    # fill after the call would stay empty.
    #
    # The `with` is hoisted OUT of the retry: with_retry returns the OPEN
    # response from the first fetch that does not raise, so exactly one open
    # response reaches exactly one `with` block here. The body read and the
    # JSON parse stay outside the fetch callable, which keeps the policy
    # classifying only what it was written to classify - a transport failure.
    # A non-JSON body raises a ValueError and `is_retryable` answers False for
    # it, so reading it inside the fetch would NOT re-post: measured at 1 POST
    # with retries=2.
    try:
        (resp, _attempts) = summarize_retry.with_retry(
            lambda timeout: urllib.request.urlopen(req, timeout=timeout),
            retries=retries,
            delay=delay,
            timeout_s=_TIMEOUT_S,
            sleep=sleep,
            rng=rng,
            stats=stats,
        )
    except urllib.error.HTTPError as exc:
        raise _raise_google_http(exc)
    except (OSError, ValueError) as exc:
        # URLError, socket timeout, or a body that is not JSON
        raise GoogleError(f"Google call failed: {exc}")
    try:
        with resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except (OSError, ValueError) as exc:
        # Reading the body or parsing it can still fail; same mapping as above.
        raise GoogleError(f"Google call failed: {exc}")
    try:
        content = payload["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        content = ""
    if not isinstance(content, str) or not content.strip():
        # Raised AFTER urlopen returned, so the retry wrapper never sees it. An
        # empty completion is a model-output condition, not a transport failure:
        # asking again burns quota for nothing.
        raise GoogleError(f"Google returned no summary: {str(payload)[:200]}")
    return content.strip()


def summarize_google_text(text: str, api_key: str, model: str = DEFAULT_MODEL,
                          lang: str = "en", sentences: int = 3,
                          prompt: str = "",
                          retries: int = summarize_retry.DEFAULT_RETRIES,
                          delay: float = summarize_retry.DEFAULT_DELAY_S,
                          sleep: Callable[[float], None] = time.sleep,
                          rng: Callable[[], float] = random.random,
                          stats: dict | None = None) -> str:
    """Summarize `text` via Google; returns the summary only.

    Raises GoogleError on: offline mode, missing key, transport failure,
    malformed payload. Blank text returns "" without any HTTP call.

    `retries` / `delay` / `sleep` / `rng` are the retry policy's own knobs and
    are declared HERE, not only at the with_retry call: a test that injects
    through this entry needs them to be real parameters, and a def-time default
    cannot be swapped by monkeypatching `time.sleep` after import.
    `stats`, when a dict is passed, comes back as `{"attempts": n}` — filled on
    the failure path too, so an exhausted retry still reports its count.
    """
    if offline():
        raise GoogleError("SUPERTONIC_OFFLINE=1: Google needs the network")
    if not isinstance(api_key, str) or not api_key.strip():
        raise GoogleError("no Google API key set (Summarization card -> AI (Google Gemini))")
    if not isinstance(text, str) or not text.strip():
        return ""
    trimmed = _truncate(text.strip(), _MAX_INPUT_CHARS)
    used_model = model.strip() if isinstance(model, str) and model.strip() else DEFAULT_MODEL
    return _generate(
        api_key.strip(), used_model, build_prompt(lang, sentences, prompt), trimmed,
        retries=retries, delay=delay, sleep=sleep, rng=rng, stats=stats,
    )


def list_google_models(api_key: str) -> list[str]:
    """Live model ids from /v1beta/models, sorted, deduplicated.

    Raises GoogleError on: offline mode, missing key, transport failure,
    missing/empty data.
    """
    if offline():
        raise GoogleError("SUPERTONIC_OFFLINE=1: Google needs the network")
    if not isinstance(api_key, str) or not api_key.strip():
        raise GoogleError("no Google API key set (Summarization card -> AI (Google Gemini))")
    req = urllib.request.Request(
        f"{GOOGLE_BASE_URL}/models",
        headers={"x-goog-api-key": api_key.strip()},
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        raise _raise_google_http(exc)
    except (OSError, ValueError) as exc:
        raise GoogleError(f"Google call failed: {exc}")
    data = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise GoogleError(f"Google /models returned no model list: {str(payload)[:200]}")
    ids: set[str] = set()
    for m in data:
        if not isinstance(m, dict):
            continue
        name = m.get("name")
        if not isinstance(name, str) or not name:
            continue
        methods = m.get("supportedGenerationMethods", [])
        if not isinstance(methods, list) or "generateContent" not in methods:
            continue
        ids.add(name.removeprefix("models/"))
    ids = sorted(ids)
    if not ids:
        raise GoogleError(f"Google /models returned no usable ids: {str(payload)[:200]}")
    return ids
