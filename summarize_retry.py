"""Shared retry policy for the online summarize lanes — pure module, stdlib only.

`summarize_nim.py` and `summarize_google.py` each make exactly one `urlopen`
today; any failure degrades straight to the local `lsa` summary. Both lanes
get their retries from here so neither grows its own copy of the policy.

Pure module: no side effects on import, no network, no settings file is read.
`with_retry` takes `fetch` as a callable and every source of non-determinism
(`sleep`, `now`, `rng`) as a def-time default argument, so a test injects all
three and never waits or draws a real random number.

The budget is the point. `TOTAL_BUDGET_S` is 240 s and the hotkey reader's own
client timeout (`speak_clipboard.py:723-724`, 300 s) is untouched, so the whole
retry sequence must fit under the budget with 60 s of headroom to spare. The
clamp in step 2 below is what buys that: `sleep_for <= remaining - timeout_s`,
so the sleeps telescope and `sum(sleep) <= budget_s - timeout_s = 60 s` for any
jitter, any `Retry-After` and any legal setting. (Unclamped, the worst legal
case would sleep up to `37.5 + 60 * 4 = 277.5 s`.) After a sleep `t <= 60 s`, so
the next attempt still gets its full `timeout_s` and can end at
`t <= 60 + 180 = 240 = budget_s`. That total elapsed `<= budget_s` is the number
that protects the 300 s client timeout.

KNOWN LIMIT — stated here, not fixed here: `urllib.request.urlopen(timeout=...)`
is an *inactivity* timeout, not a total-request deadline, and it does not bound
DNS resolution. A server that trickles a byte every 170 s can hold one attempt
open past the budget. Passing `timeout=min(timeout_s, remaining)` bounds what
this helper can add, but cannot bound a pre-existing property of the 180 s
`_TIMEOUT_S`. That is pre-existing behaviour of both lanes and is out of scope.
"""

from __future__ import annotations

import io
import json
import random
import socket
import time
import urllib.error

# How many extra attempts a lane makes after the first failure.
DEFAULT_RETRIES = 2
# The first retry's base wait, in seconds (attempt is 0-based, see backoff_delay).
DEFAULT_DELAY_S = 1.0

# Settings clamp bounds. MIN_DELAY_S > 0 so a legal delay can never be 0.
MIN_RETRIES = 0
MAX_RETRIES = 5
MIN_DELAY_S = 0.1
MAX_DELAY_S = 30.0

# The ceiling on one computed backoff, and the share of it that is jitter.
MAX_BACKOFF_S = 60.0
JITTER_FRACTION = 0.25

# Total wall-clock a whole retry sequence may take, sleeps included.
TOTAL_BUDGET_S = 240.0

# HTTP codes worth trying again: the two the spec says "come back", plus the
# whole 5xx server-error class.
_RETRY_CODES = frozenset({408, 429})


# ── clamping ──────────────────────────────────────────────────────────────

def _to_float(value, default: float) -> float:
    """float(value) or `default` for anything that is not a number."""
    try:
        out = float(value)
    except Exception:
        return default
    if out != out or out in (float("inf"), float("-inf")):  # NaN / inf
        return default
    return out


def clamp_retries(value) -> int:
    """Coerce junk to an int inside [MIN_RETRIES, MAX_RETRIES].

    Same idiom as `_clamp_summarize` (app.py:2157-2164) for
    `summarize_sentences`: coerce inside a try, fall back to the default when
    the value is not a number at all, clamp when it is. `None` and `"abc"` are
    therefore defaults, not exceptions.
    """
    try:
        out = int(value)
    except Exception:
        return DEFAULT_RETRIES
    return max(MIN_RETRIES, min(MAX_RETRIES, out))


def clamp_delay(value) -> float:
    """Coerce junk to a float inside [MIN_DELAY_S, MAX_DELAY_S]. See clamp_retries."""
    return max(MIN_DELAY_S, min(MAX_DELAY_S, _to_float(value, DEFAULT_DELAY_S)))


# ── classification ────────────────────────────────────────────────────────

def is_retryable(exc) -> bool:
    """Is this exception worth another attempt?

    ORDER IS LOAD-BEARING. `HTTPError.__mro__` is
    `HTTPError -> URLError -> OSError`, so an OSError-first classifier would
    catch 401 and 404 in its net and make every auth failure and every wrong
    model name retryable — which destroys the fail-fast rule the lanes rely on.
    `HTTPError` is therefore tested first, and its "anything else" branch is
    False.
    """
    if isinstance(exc, urllib.error.HTTPError):
        code = getattr(exc, "code", None)
        if not isinstance(code, int) or isinstance(code, bool):
            return False
        return code in _RETRY_CODES or 500 <= code < 600
    # Named explicitly so the two classes the lanes actually raise are visible
    # in the code; both are OSError subclasses (socket.timeout is TimeoutError
    # since 3.10), so the generic branch below would catch them too.
    if isinstance(exc, (socket.timeout, urllib.error.URLError)):
        return True
    if isinstance(exc, OSError):
        return True
    if isinstance(exc, ValueError):
        # A body that is not JSON. Ambiguous: the same ValueError shape comes
        # back from a truncated response as from a corrupt one, so the safe
        # default is not to retry — a bad key and a bad model both land here
        # and neither gets better by being asked again.
        return False
    return False


# ── provider hints ────────────────────────────────────────────────────────

def _find_retry_delay(payload, depth: int = 0):
    """Find a "retryDelay" value anywhere in a small decoded JSON body.

    Gemini puts it at `{"error": {"details": [{"retryDelay": "37s"}]}}`, so the
    walk descends. Bounded on both depth and list length: this reads a provider
    error body, and it must never become a general JSON crawler.
    """
    if depth > 4:
        return None
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "retryDelay":
                return value
        for value in payload.values():
            found = _find_retry_delay(value, depth + 1)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload[:20]:
            found = _find_retry_delay(value, depth + 1)
            if found is not None:
                return found
    return None


# `HTTPError` has no class-level `read`. `tempfile._TemporaryFileWrapper.__getattr__`
# materialises it from `self.__dict__['file']` and then CACHES the result back
# onto the instance (`setattr(self, name, a)`), and urllib's own `addbase` also
# keeps `fp` pointing at the same stream. Verified on a real instance: after one
# read(), re-pointing `.file` alone still returns b"" — the cached delegate is
# what the caller reaches. So all three have to move.
_STREAM_ATTRS = ("file", "fp")
_READ_ATTRS = ("read", "readline", "readlines", "readinto")


def _restore_body(exc, body) -> None:
    """Make `exc` deliver `body` again, so a later `exc.read()` is not empty.

    Both lanes turn the same error into the operator's only clue about the
    failure — `summarize_nim.py:77-79` and `summarize_google.py:44-46` both do
    `exc.read()[:200].decode(...)` to build the message that reaches the API
    warning, summarize.log, hk.log and the history row. A helper that peeks at
    the body must therefore hand it back.

    A seek/tell rewind is not enough and is not used: a socket-backed `fp` is
    not seekable, so `tell()` raises and the body is still gone in production.
    The stream object itself is replaced with a fresh `io.BytesIO`.

    That is one replay, not an infinitely rewindable buffer — a second read
    still comes back empty, which is all a lane needs since each of them reads
    the body exactly once.

    Every assignment is guarded. `exc` belongs to the caller, and an exception
    object that refuses attribute assignment must turn a hint lookup into a
    `None`, never into a crash.
    """
    if not body:
        return
    try:
        stream = io.BytesIO(body)
    except Exception:
        return
    for name in _STREAM_ATTRS:
        try:
            setattr(exc, name, stream)
        except Exception:
            pass
    for name in _READ_ATTRS:
        try:
            replacement = getattr(stream, name, None)
            if replacement is not None:
                setattr(exc, name, replacement)
        except Exception:
            pass


def retry_after_seconds(exc) -> float | None:
    """Seconds the provider asked us to wait, or None if it did not say.

    Non-destructive: whatever happens to the JSON below, `exc.read()` still
    returns the same bytes afterwards.

    Two forms, both parsed as an integer number of seconds:
      * the `Retry-After` header, read only in its integer form. The HTTP-date
        form is deliberately NOT implemented — it is rare from these two
        providers and would pull a date parser in for no gain; a header we
        cannot read simply returns None and the caller falls back to backoff.
        A header that answers is returned from before the body is touched at
        all, so the common case does not pay for the peek.
      * `"retryDelay": "<N>s"` in the JSON error body, which is what Gemini
        sends.

    `exc.headers` is None on every fake HTTPError this repo builds
    (`HTTPError(url, code, "x", None, BytesIO(...))`), so the header lookup is
    guarded: this returns None, it does not raise.
    """
    if not isinstance(exc, urllib.error.HTTPError):
        return None

    headers = getattr(exc, "headers", None)
    if headers is not None:
        raw = None
        try:
            for name in ("Retry-After", "retry-after"):
                if name in headers:
                    raw = headers[name]
                    break
        except Exception:
            raw = None
        if raw is not None:
            try:
                return max(0.0, float(int(str(raw).strip())))
            except Exception:
                # Includes the HTTP-date form. Not parsed on purpose.
                return None

    try:
        body = exc.read()
    except Exception:
        return None
    if not body:
        return None
    # Restore BEFORE parsing. The JSON parse is the step most likely to fail —
    # most provider errors are not JSON at all — and a failed parse must never
    # be the reason the lane loses its error text.
    _restore_body(exc, body)
    try:
        payload = json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return None
    field = _find_retry_delay(payload)
    if field is None:
        return None
    try:
        return max(0.0, float(int(str(field).strip().rstrip("s").strip())))
    except Exception:
        return None


# ── backoff ───────────────────────────────────────────────────────────────

def backoff_delay(attempt, base_delay, rng=random.random) -> float:
    """Jittered exponential backoff for a 0-based attempt index.

    `attempt` is 0-BASED: the first retry (attempt 0) waits exactly
    `base_delay`, the second 2x, the third 4x. This is pinned by a test
    because the repo has two conflicting precedents —
    `speak_clipboard.py:830-837` starts at 1.0 and
    `tools/fetch_sk_sources.py:136` uses `2 ** (attempt + 1)` — so the rule
    must be read here, not inferred from a neighbour.

    The cap is applied AFTER the jitter, so the return value can never exceed
    MAX_BACKOFF_S: `min(base * 2**n, 60) * 1.25` would be 75 s, and clamping
    only before the jitter would let that through.
    """
    try:
        index = max(0, int(attempt))
    except Exception:
        index = 0
    base = max(0.0, _to_float(base_delay, DEFAULT_DELAY_S))
    # The exponent is bounded so `2 ** index` cannot overflow on a junk index;
    # by 32 the product is already far past the cap and gets clamped to it.
    scaled = min(base * (2.0 ** min(index, 32)), MAX_BACKOFF_S)
    try:
        unit = float(rng())
    except Exception:
        unit = 0.5
    factor = 1.0 + (max(0.0, min(1.0, unit)) * 2.0 - 1.0) * JITTER_FRACTION
    return max(0.0, min(MAX_BACKOFF_S, scaled * factor))


# ── the loop ──────────────────────────────────────────────────────────────

def with_retry(
    fetch,
    *,
    retries,
    delay,
    budget_s: float = TOTAL_BUDGET_S,
    timeout_s: float,
    sleep=time.sleep,
    now=time.monotonic,
    rng=random.random,
    stats: dict | None = None,
):
    """Call `fetch(timeout)` until it answers, the error is not retryable, the
    retry count runs out, or the budget does.

    `sleep`, `now` and `rng` are def-time defaults, not lazily resolved
    `sleep=None` + `sleep or time.sleep` — that form makes the real clock and
    the real RNG live until something overrides them, which is exactly the
    thing that makes a test suite slow and non-deterministic.

    `stats`, when a dict is passed, gets `stats["attempts"]` written on EVERY
    exit — the normal return and every re-raise. A counter that only exists on
    the success path reports `attempts == 1` after three real calls, and the
    callers log that number, so `with_retry` owns the counter and writes it in
    a `finally`. Returns `(result, attempts)` so a caller that passed no dict
    can still report the count.

    `retries <= 0` means exactly one call and no sleep, which is what makes
    "retries=0 is identical to today" true.
    """
    attempts = 0
    last_exc = None
    start = now()
    budget = max(0.0, _to_float(budget_s, TOTAL_BUDGET_S))
    timeout = max(0.0, _to_float(timeout_s, 180.0))
    base_delay = clamp_delay(delay)
    max_attempts = 1 + clamp_retries(retries)

    try:
        while attempts < max_attempts:
            if last_exc is None:
                call_timeout = timeout
            else:
                remaining = budget - (now() - start)
                if remaining < timeout:
                    # Not enough budget left for a whole attempt. Checked BEFORE
                    # the sleep, never after: sleeping first and discovering
                    # this afterwards is how the total escapes the budget.
                    break
                # `retry_after_seconds` is consulted FIRST. This order is
                # load-bearing: `backoff_delay` always returns a positive
                # float (delay >= 0.1, jitter factor >= 0.75), so writing it
                # first would short-circuit the `or` below and the provider's
                # own Retry-After hint would be silently ignored forever.
                hinted = retry_after_seconds(last_exc)
                if hinted is not None and hinted > 0:
                    requested = hinted
                else:
                    requested = backoff_delay(attempts - 1, base_delay, rng)
                # The computed backoff is clamped by the remaining budget
                # exactly like the Retry-After value, so the sleeps telescope
                # and sum(sleep) <= budget_s - timeout_s.
                sleep_for = min(requested, max(0.0, remaining - timeout))
                if sleep_for <= 0:
                    break
                sleep(sleep_for)
                call_timeout = min(timeout, remaining)

            attempts += 1
            try:
                result = fetch(call_timeout)
            except Exception as exc:  # noqa: BLE001 — classified, then re-raised
                last_exc = exc
                if not is_retryable(exc):
                    # Fail fast: no sleep, no further call, same exception out.
                    raise
                continue
            return result, attempts

        if last_exc is not None:
            raise last_exc
        # Unreachable: max_attempts >= 1 and the first iteration either returns,
        # raises, or records last_exc. Kept so the function can never fall off
        # the end and return None.
        raise RuntimeError("summarize_retry.with_retry: no attempt was made")
    finally:
        if isinstance(stats, dict):
            stats["attempts"] = attempts
