"""OpenRouter chat client — pure module, stdlib only.

Summarizes text through OpenRouter's OpenAI-compatible chat API
(`https://openrouter.ai/api/v1/chat/completions`). One key reaches hundreds of
models from many makers, so the model id carries the maker: `google/gemini-2.5-flash`; `openrouter/free` lets OpenRouter pick a free one.
The API key, model and prompt live in clipboard.json (server-side); this module
only makes the HTTP calls and maps every failure to OpenRouterError.

Pure module: no side effects on import. All failures raise OpenRouterError with
a message meant for the /api/summarize warning field.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable

import summarize_retry
from downloads import offline
from summarize import _truncate
# DEFAULT_PROMPT is re-exported, not used here: every AI lane must share
# one default prompt, and test_summarize_lang_lock pins that they do.
from summarize_nim import DEFAULT_PROMPT, build_prompt  # noqa: F401

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Ids checked against the live /models list on 2026-10-01. The list moves
# fast, so these are only the picker's offline answer; a saved id that is not
# here is kept by the picker, never dropped.
# `openrouter/free` is OpenRouter's own router: it picks a free model per request,
# so the default costs nothing and never goes stale when a free model retires.
DEFAULT_MODEL = "openrouter/free"
FALLBACK_MODELS = [
    "openrouter/free",
    "google/gemini-2.5-flash",
    "openai/gpt-oss-120b",
    "anthropic/claude-haiku-4.5",
    "meta-llama/llama-3.3-70b-instruct",
    "deepseek/deepseek-chat-v3.1",
    "openrouter/auto",
]

_MAX_INPUT_CHARS = 30000
# Higher than the other lanes: the free router often lands on a reasoning model,
# whose thinking is paid out of the same budget and can leave `content` empty.
_MAX_TOKENS = 2048
_TEMPERATURE = 0.3
_TIMEOUT_S = 180.0


class OpenRouterError(RuntimeError):
    """An OpenRouter call could not be completed. The message says why."""


def _raise_openrouter_http(exc: urllib.error.HTTPError) -> "OpenRouterError":
    detail = exc.read()[:200].decode("utf-8", "replace")
    return OpenRouterError(f"OpenRouter HTTP {exc.code}: {detail}")


def _error_text(payload) -> str:
    """The message of an `{"error": ...}` body, or "" when there is none.

    OpenRouter can answer HTTP 200 and still carry a failure in the body (the
    upstream maker refused or ran dry mid-request), so a missing `choices`
    is not always an empty completion.
    """
    err = payload.get("error") if isinstance(payload, dict) else None
    if not err:
        return ""
    if isinstance(err, dict):
        return str(err.get("message") or err)[:200]
    return str(err)[:200]


def _chat(api_key: str, model: str, prompt: str, text: str,
          *, retries: int = summarize_retry.DEFAULT_RETRIES,
          delay: float = summarize_retry.DEFAULT_DELAY_S,
          sleep: Callable[[float], None] = time.sleep,
          rng: Callable[[], float] = random.random,
          stats: dict | None = None) -> str:
    """One chat/completions call. Raises OpenRouterError on anything but success.

    The retry policy wraps ONLY the raw `urlopen`, as in the NIM and Google
    lanes: it classifies the transport exception, and only an error that
    survives the retries becomes an OpenRouterError. `stats`, when a dict is
    passed, comes back as `{"attempts": n}`, filled on the failure path too.
    """
    safe = _truncate(text.replace("</source_text", "<\\/source_text"), _MAX_INPUT_CHARS)
    user_content = "<source_text>\n" + safe + "\n</source_text>"
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": _MAX_TOKENS,
        "temperature": _TEMPERATURE,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    # The `with` is hoisted out of the retry: with_retry returns the OPEN
    # response from the first fetch that does not raise, and the body read and
    # JSON parse stay outside the fetch so a non-JSON body is not re-posted.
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
        raise _raise_openrouter_http(exc)
    except (OSError, ValueError) as exc:
        # URLError, socket timeout, or a body that is not JSON
        raise OpenRouterError(f"OpenRouter call failed: {exc}")
    try:
        with resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except (OSError, ValueError) as exc:
        raise OpenRouterError(f"OpenRouter call failed: {exc}")
    try:
        content = payload["choices"][0]["message"]["content"]
    except Exception:
        content = ""
    if not isinstance(content, str) or not content.strip():
        # Raised AFTER urlopen returned, so the retry wrapper never sees it:
        # an empty completion is a model-output condition, not a transport one.
        reason = _error_text(payload)
        if reason:
            raise OpenRouterError(f"OpenRouter error: {reason}")
        raise OpenRouterError(f"OpenRouter returned no summary: {str(payload)[:200]}")
    return content.strip()


def summarize_openrouter_text(text: str, api_key: str, model: str = DEFAULT_MODEL,
                              lang: str = "en", sentences: int = 3,
                              prompt: str = "",
                              retries: int = summarize_retry.DEFAULT_RETRIES,
                              delay: float = summarize_retry.DEFAULT_DELAY_S,
                              sleep: Callable[[float], None] = time.sleep,
                              rng: Callable[[], float] = random.random,
                              stats: dict | None = None) -> str:
    """Summarize `text` via OpenRouter; returns the summary only.

    Raises OpenRouterError on: offline mode, missing key, transport failure,
    malformed payload. Blank text returns "" without any HTTP call.
    `sleep` / `rng` are real parameters so tests can inject them here.
    """
    if offline():
        raise OpenRouterError("SUPERTONIC_OFFLINE=1: OpenRouter needs the network")
    if not isinstance(api_key, str) or not api_key.strip():
        raise OpenRouterError("no OpenRouter API key set (Summarization card -> AI (OpenRouter))")
    if not isinstance(text, str) or not text.strip():
        return ""
    trimmed = _truncate(text.strip(), _MAX_INPUT_CHARS)
    used_model = model.strip() if isinstance(model, str) and model.strip() else DEFAULT_MODEL
    return _chat(api_key.strip(), used_model, build_prompt(lang, sentences, prompt), trimmed,
                 retries=retries, delay=delay, sleep=sleep, rng=rng, stats=stats)


def list_openrouter_models(api_key: str = "") -> list[str]:
    """Live text-output model ids from /v1/models, sorted, deduplicated.

    The list is public, so a key is optional (it is sent when there is one).
    Image-only and audio-only models are dropped: they cannot summarize.
    Raises OpenRouterError on: offline mode, transport failure, missing/empty data.
    """
    if offline():
        raise OpenRouterError("SUPERTONIC_OFFLINE=1: OpenRouter needs the network")
    headers = {}
    if isinstance(api_key, str) and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(f"{OPENROUTER_BASE_URL}/models", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        raise _raise_openrouter_http(exc)
    except (OSError, ValueError) as exc:
        raise OpenRouterError(f"OpenRouter call failed: {exc}")
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise OpenRouterError(f"OpenRouter /models returned no model list: {str(payload)[:200]}")
    ids: set[str] = set()
    for m in data:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        arch = m.get("architecture")
        outputs = arch.get("output_modalities") if isinstance(arch, dict) else None
        # No modality info: keep it. Info that says "text" is missing: drop it.
        if isinstance(outputs, list) and "text" not in outputs:
            continue
        ids.add(str(m["id"]))
    out = sorted(ids)
    if not out:
        raise OpenRouterError(f"OpenRouter /models returned no usable ids: {str(payload)[:200]}")
    return out
