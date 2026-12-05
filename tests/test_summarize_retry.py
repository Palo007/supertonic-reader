"""Tests for summarize_retry.py — pure-function style, no real network.

Same convention as tests/test_summarize_google.py: every socket is faked, and
every source of non-determinism (`sleep`, `now`, `rng`) is injected, so no
test ever waits on a real clock and no test draws a real random number. The
suite is fast because it injects a no-op, NOT because the clock is faked
underneath — except for the three budget tests, which deliberately couple
`now` to `sleep` so the budget arithmetic is determinate.
"""

from __future__ import annotations

import io
import json
import socket
import urllib.error

import pytest

from summarize_retry import (
    DEFAULT_DELAY_S,
    DEFAULT_RETRIES,
    MAX_BACKOFF_S,
    MAX_DELAY_S,
    MAX_RETRIES,
    MIN_DELAY_S,
    MIN_RETRIES,
    TOTAL_BUDGET_S,
    backoff_delay,
    clamp_delay,
    clamp_retries,
    is_retryable,
    retry_after_seconds,
    with_retry,
)


# ── fakes ────────────────────────────────────────────────────────────────

def _http_error(code: int, body: bytes = b'{"error":"nope"}', headers=None, stream=None) -> urllib.error.HTTPError:
    """The shape every HTTPError in this repo is built with.

    Note `headers=None` — that is not an edge case here, it is the default
    shape of every fake HTTPError in the test suite, so retry_after_seconds
    must return None rather than raise on exactly this object.
    """
    return urllib.error.HTTPError(
        "https://example.invalid/x", code, "x", headers, stream if stream is not None else io.BytesIO(body)
    )


class _UncacheableAttributeError(urllib.error.HTTPError):
    """An HTTPError whose delegated attribute cannot be cached on the instance.

    `HTTPError` has no class-level `read`: it arrives through
    `tempfile._TemporaryFileWrapper.__getattr__`, which fetches the delegate
    from the wrapped stream and then `setattr`s it back onto the instance. The
    freeze makes that caching setattr fail, so the lookup itself raises and
    `exc.read()` is unreachable. The object has to stay buildable, so the freeze
    is armed after construction.
    """

    _frozen = False

    def __setattr__(self, name, value):
        if self._frozen and name in ("file", "fp", "read", "readline", "readlines", "readinto"):
            raise AttributeError(f"{name} is read-only")
        super().__setattr__(name, value)


class _UnrepointableStreamError(urllib.error.HTTPError):
    """An HTTPError that can be READ but refuses to be re-pointed.

    The difference from `_UncacheableAttributeError` is the whole point of this
    fake: `read` is a real class attribute here, so `exc.read()` resolves
    through normal attribute lookup and needs no caching setattr. The read
    therefore SUCCEEDS, `retry_after_seconds` carries on to `_restore_body`,
    and the two guarded assignment loops are the ones under test.

    `refused` records every refused name, so the test can assert the guards
    were reached rather than infer it.
    """

    refused: list = []

    def __setattr__(self, name, value):
        if self._frozen and name in ("file", "fp", "read", "readline", "readlines", "readinto"):
            type(self).refused.append(name)
            raise AttributeError(f"{name} is read-only")
        super().__setattr__(name, value)

    _frozen = False

    def read(self, *args):
        return self._body


def _retryable_error() -> urllib.error.HTTPError:
    """A fresh 503 per call, so each attempt gets an unread body."""
    return _http_error(503)


def _fetch_always(error, calls: list):
    """fetch stub that records the timeout it was given and always fails."""

    def fetch(timeout):
        calls.append(timeout)
        raise error()

    return fetch


def _fetch_fail_once(error, calls: list, result="SUMMARY"):
    """fetch stub that fails the first time, then answers."""

    def fetch(timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise error()
        return result

    return fetch


def _fetch_ok(calls: list, result="SUMMARY"):
    def fetch(timeout):
        calls.append(timeout)
        return result

    return fetch


def _coupled_clock():
    """A sleep stub that advances the injected `now` by exactly its argument.

    The budget assertion is only determinate with this coupling. A record-only
    sleep stub leaves `now` on the real monotonic clock, so `remaining` never
    shrinks, the room left for each sleep never shrinks, and the measured sum
    inflates to the unclamped worst case (277.5 s) — turning `<= 60.0` into a
    coin flip. Here the clock only moves when the code under test sleeps, so
    the whole budget can be measured with no real waiting at all.
    """
    state = {"t": 0.0}
    slept: list = []

    def now() -> float:
        return state["t"]

    def sleep(seconds) -> None:
        slept.append(seconds)
        state["t"] += seconds

    return now, sleep, slept, state


# ── is_retryable ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("code", [408, 429, 500, 503])
def test_is_retryable_says_come_back(code):
    assert is_retryable(_http_error(code)) is True


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404])
def test_is_retryable_says_no_to_client_errors(code):
    # Every failure recorded in summarize.log on 2026-09-29 was 400 or 401.
    # Retrying those is the difference between a clear fail-fast and a lane
    # that burns its whole budget on a bad key.
    assert is_retryable(_http_error(code)) is False


@pytest.mark.parametrize("code", [301, 302, 307])
def test_is_retryable_default_branch_is_false(code):
    # Pins the "everything else is False" fallthrough: if HTTPError ever stops
    # being tested before OSError, every one of these silently becomes True.
    assert is_retryable(_http_error(code)) is False


def test_is_retryable_network_failures():
    assert is_retryable(urllib.error.URLError("connection refused")) is True
    assert is_retryable(socket.timeout()) is True


def test_value_error_is_not_retryable():
    # A body that is not JSON. Ambiguous on purpose: the safe default is to
    # stop rather than ask again.
    assert is_retryable(ValueError("Expecting value: line 1 column 1")) is False


def test_unknown_exception_is_not_retryable():
    assert is_retryable(RuntimeError("boom")) is False


# ── clamps ────────────────────────────────────────────────────────────────

def test_clamp_retries_maps_junk_into_range():
    assert clamp_retries(None) == DEFAULT_RETRIES
    assert clamp_retries("abc") == DEFAULT_RETRIES
    assert clamp_retries(-5) == MIN_RETRIES
    assert clamp_retries(99) == MAX_RETRIES
    assert clamp_retries(3) == 3
    # Never raises, and never leaves the range.
    for value in (None, "abc", -5, 99, 2.7, "3", float("nan")):
        assert MIN_RETRIES <= clamp_retries(value) <= MAX_RETRIES


def test_clamp_delay_maps_junk_into_range():
    assert clamp_delay(None) == DEFAULT_DELAY_S
    assert clamp_delay("abc") == DEFAULT_DELAY_S
    assert clamp_delay(-9.0) == MIN_DELAY_S
    assert clamp_delay(9999.0) == MAX_DELAY_S
    assert clamp_delay(2.5) == 2.5
    for value in (None, "abc", -9.0, 9999.0, 0.0, "1.5"):
        assert MIN_DELAY_S <= clamp_delay(value) <= MAX_DELAY_S


# ── backoff ───────────────────────────────────────────────────────────────

def test_first_retry_waits_exactly_the_base_delay():
    # attempt is 0-BASED. The first retry waits base_delay, not 2 * base_delay.
    # Pinned, not inferred: speak_clipboard.py:830-837 starts at 1.0 and
    # tools/fetch_sk_sources.py:136 uses 2 ** (attempt + 1).
    assert backoff_delay(0, 1.0, rng=lambda: 0.5) == 1.0
    assert backoff_delay(0, 1.0, rng=lambda: 0.5) != 2.0
    assert backoff_delay(1, 1.0, rng=lambda: 0.5) == 2.0


def test_jitter_factor_is_bounded_at_both_ends():
    assert backoff_delay(0, 1.0, rng=lambda: 0.0) == 0.75
    assert backoff_delay(0, 1.0, rng=lambda: 1.0) == 1.25
    assert backoff_delay(3, 2.0, rng=lambda: 0.0) == pytest.approx(0.75 * 16.0)
    assert backoff_delay(3, 2.0, rng=lambda: 1.0) == pytest.approx(1.25 * 16.0)


def test_backoff_never_exceeds_the_cap():
    assert backoff_delay(10, 1.0, rng=lambda: 1.0) <= MAX_BACKOFF_S
    assert backoff_delay(10, 1.0, rng=lambda: 1.0) == MAX_BACKOFF_S


def test_cap_is_applied_after_the_jitter():
    # 30 * 2**4 = 480, capped to 60, then jitter would push it to 75 — the
    # final clamp is what makes it exactly 60.0, never 75.
    assert backoff_delay(4, 30.0, rng=lambda: 1.0) == MAX_BACKOFF_S
    assert backoff_delay(4, 30.0, rng=lambda: 1.0) == 60.0


# ── retry_after_seconds ───────────────────────────────────────────────────

def test_retry_after_returns_none_when_headers_is_none():
    # The default shape of every fake HTTPError in this repo. It must return
    # None, not raise.
    assert retry_after_seconds(_http_error(429)) is None


def test_retry_after_reads_an_integer_header():
    exc = _http_error(429, headers={"Retry-After": "7"})
    assert retry_after_seconds(exc) == 7.0


def test_retry_after_ignores_the_http_date_form():
    exc = _http_error(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
    assert retry_after_seconds(exc) is None


def test_retry_after_reads_the_gemini_body_form():
    exc = _http_error(
        429,
        body=b'{"error": {"code": 429, "details": [{"@type": "RetryInfo", "retryDelay": "12s"}]}}',
    )
    assert retry_after_seconds(exc) == 12.0


def test_retry_after_is_none_for_a_non_http_error():
    assert retry_after_seconds(ValueError("x")) is None
    assert retry_after_seconds(socket.timeout()) is None


# ── retry_after_seconds must not eat the error body ───────────────────────
#
# Both lanes build the operator's only clue about a failure out of the same
# stream: `summarize_nim.py:77-79` and `summarize_google.py:44-46` both do
# `exc.read()[:200].decode("utf-8", "replace")` into NimError/GoogleError,
# which is what reaches the API warning, summarize.log, hk.log and the history
# row. A helper that peeks at the body to look for a Retry-After hint has to
# hand it back.

def test_retry_after_leaves_a_plain_text_body_readable():
    body = b"provider said: capacity exhausted"
    exc = _http_error(503, body=body)
    assert retry_after_seconds(exc) is None
    assert exc.read() == body


def test_retry_after_parses_the_gemini_hint_without_eating_the_body():
    body = b'{"error": {"code": 429, "message": "quota", "details": [{"retryDelay": "12s"}]}}'
    exc = _http_error(429, body=body)
    assert retry_after_seconds(exc) == 12.0
    assert exc.read() == body


def test_retry_after_leaves_a_json_body_without_a_delay_readable():
    body = b'{"error": {"code": 500, "message": "internal"}}'
    exc = _http_error(500, body=body)
    assert retry_after_seconds(exc) is None
    assert exc.read() == body


def test_retry_after_header_hit_never_touches_the_body():
    # A header that answers must return before the body is read at all — the
    # identity assertion is what proves it: a read-then-restore implementation
    # would also leave the bytes intact, but it would have swapped the stream.
    body = b"never looked at"
    stream = io.BytesIO(body)
    exc = _http_error(429, body=body, headers={"Retry-After": "7"}, stream=stream)
    assert retry_after_seconds(exc) == 7.0
    assert exc.fp is stream
    assert exc.read() == body


def test_retry_after_is_none_when_the_stream_attribute_cannot_be_cached():
    # `exc` belongs to the caller, not to us. A hostile one must yield None,
    # never a crash. This fake makes the delegated `read` lookup itself raise
    # (the wrapper cannot cache it), so the call returns from the read guard at
    # summarize_retry.py:247-250 and never reaches `_restore_body` — which is
    # why the guards themselves need the test below.
    exc = _UncacheableAttributeError("https://example.invalid/x", 503, "x", None, io.BytesIO(b"capacity exhausted"))
    exc._frozen = True
    with pytest.raises(AttributeError):
        exc.read()
    assert retry_after_seconds(exc) is None


def test_the_restore_guards_absorb_a_stream_that_cannot_be_re_pointed():
    # The guards in `_restore_body` (summarize_retry.py:189-204), on a real
    # restore: `read` is a class attribute on this fake, so the read succeeds
    # and the helper really does reach `_restore_body` instead of bouncing off
    # the read guard. `refused` is asserted, so the coverage is measured and
    # not assumed — delete either guarded loop and this test raises.
    body = b'{"error": {"code": 503, "details": [{"retryDelay": "4s"}]}}'
    exc = _UnrepointableStreamError("https://example.invalid/x", 503, "x", None, None)
    exc._body = body
    exc._frozen = True
    _UnrepointableStreamError.refused.clear()
    # The hint is parsed AFTER the restore, so a returned value is itself proof
    # the restore ran and was survived rather than skipped.
    assert retry_after_seconds(exc) == 4.0
    assert _UnrepointableStreamError.refused == [
        "file", "fp", "read", "readline", "readlines", "readinto",
    ]


# ── with_retry ────────────────────────────────────────────────────────────

def test_retries_zero_calls_once_and_never_sleeps():
    calls: list = []
    slept: list = []
    result, attempts = with_retry(
        _fetch_ok(calls), retries=0, delay=1.0, timeout_s=180.0, sleep=slept.append,
    )
    assert (result, attempts) == ("SUMMARY", 1)
    assert len(calls) == 1
    assert slept == []


def test_retries_zero_never_retries_even_a_retryable_failure():
    calls: list = []
    slept: list = []
    with pytest.raises(urllib.error.HTTPError):
        with_retry(
            _fetch_always(_retryable_error, calls),
            retries=0, delay=1.0, timeout_s=180.0, sleep=slept.append,
        )
    assert len(calls) == 1
    assert slept == []


def test_fail_once_with_a_retryable_error_then_success():
    calls: list = []
    slept: list = []
    result, attempts = with_retry(
        _fetch_fail_once(_retryable_error, calls),
        retries=2, delay=1.0, timeout_s=180.0, sleep=slept.append, rng=lambda: 0.5,
    )
    assert result == "SUMMARY"
    assert attempts == 2
    assert len(calls) == 2
    assert len(slept) == 1
    # The first retry waits exactly base_delay (0-based attempt, no jitter at
    # rng=0.5).
    assert slept == [1.0]
    # The timeout handed to fetch is passed straight through, ready for urlopen.
    assert calls == [180.0, 180.0]


def test_non_retryable_error_fails_fast():
    calls: list = []
    slept: list = []
    with pytest.raises(urllib.error.HTTPError) as caught:
        with_retry(
            _fetch_always(lambda: _http_error(401), calls),
            retries=5, delay=30.0, timeout_s=180.0, sleep=slept.append,
        )
    assert caught.value.code == 401
    assert len(calls) == 1
    assert slept == []


# ── the numbers the lanes' hoisted-`with` comments cite ────────────────────
#
# summarize_nim.py and summarize_google.py each justify hoisting the `with`
# out of the retry, and the justification is a claim about this policy. A
# claim in a comment is as rot-prone as a claim in a test that is never run,
# so the two numbers those comments quote are pinned here.

class _OpenResponse:
    """A response the policy can pass back untouched, counted on entry/exit."""

    entered = 0
    exited = 0

    def __init__(self, body: bytes = b'{"ok": 1}'):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        type(self).entered += 1
        return self

    def __exit__(self, *exc):
        type(self).exited += 1
        return False


def test_a_non_json_body_costs_one_post_even_when_the_body_is_read_inside_the_fetch():
    # The counterfactual both comments describe: the open, the read and the
    # JSON parse all inside the fetch callable, retries=2, a body that is not
    # JSON. `is_retryable` answers False for the ValueError, so the policy
    # re-raises on the first attempt — 1 POST, no sleep. Three POSTs here would
    # mean a bad body had become retryable, and the comments would be lies.
    calls: list[float] = []
    slept: list[float] = []

    def fetch(timeout):
        calls.append(timeout)
        with _OpenResponse(b"<html>gateway said no</html>") as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))

    with pytest.raises(ValueError):
        with_retry(fetch, retries=2, delay=1.0, timeout_s=180.0,
                   sleep=slept.append, rng=lambda: 0.5)
    assert len(calls) == 1, "a non-JSON body is not a transport failure"
    assert slept == []


def test_the_policy_returns_one_open_response_that_only_the_caller_enters():
    # The other half of the justification: the response object never reaches
    # the policy. It is returned by the first fetch that does not raise and
    # nothing else ever opens one, so the single `with` in each lane is entered
    # exactly once per successful attempt. A fail-then-succeed run must also
    # return only the second attempt's response, never both.
    _OpenResponse.entered = _OpenResponse.exited = 0
    calls: list[float] = []

    def fetch_fails_then_succeeds(timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise OSError("connection reset")
        return _OpenResponse(b'{"ok": 1}')

    (resp, attempts) = with_retry(fetch_fails_then_succeeds, retries=2, delay=1.0,
                                  timeout_s=180.0, sleep=lambda s: None)
    assert attempts == 2
    assert _OpenResponse.entered == 0, "the policy must not enter the response"
    with resp as opened:
        assert opened.read() == b'{"ok": 1}'
    assert _OpenResponse.entered == 1
    assert _OpenResponse.exited == 1


def test_provider_retry_after_wins_over_computed_backoff():
    # Load-bearing order inside with_retry: `backoff_delay` always returns a
    # positive float, so evaluating it first would short-circuit the `or` and
    # the provider's own hint would be ignored forever.
    calls: list = []
    slept: list = []
    header = {"Retry-After": "3"}
    with pytest.raises(urllib.error.HTTPError):
        with_retry(
            _fetch_always(lambda: _http_error(429, headers=header), calls),
            retries=1, delay=30.0, timeout_s=180.0, sleep=slept.append, rng=lambda: 1.0,
        )
    assert slept == [3.0]
    assert slept != [37.5]


# ── the stats channel ─────────────────────────────────────────────────────

def test_stats_is_written_on_the_reraise_path():
    calls: list = []
    stats: dict = {}
    with pytest.raises(urllib.error.HTTPError):
        with_retry(
            _fetch_always(_retryable_error, calls),
            retries=2, delay=1.0, timeout_s=180.0, sleep=lambda _s: None, stats=stats,
        )
    # Three real calls happened, and the count has to survive the raise: a
    # counter written only on the success path would say 1 here.
    assert len(calls) == 3
    assert stats == {"attempts": 3}


def test_stats_is_written_on_success():
    calls: list = []
    stats: dict = {}
    result, attempts = with_retry(
        _fetch_fail_once(_retryable_error, calls),
        retries=2, delay=1.0, timeout_s=180.0, sleep=lambda _s: None, stats=stats,
    )
    assert (result, attempts) == ("SUMMARY", 2)
    assert stats == {"attempts": 2}


def test_stats_is_written_when_retries_is_zero():
    calls: list = []
    stats: dict = {}
    with_retry(
        _fetch_ok(calls), retries=0, delay=1.0, timeout_s=180.0, sleep=lambda _s: None, stats=stats,
    )
    assert stats == {"attempts": 1}


def test_it_works_with_no_stats_dict_at_all():
    calls: list = []
    result, attempts = with_retry(
        _fetch_ok(calls), retries=2, delay=1.0, timeout_s=180.0, sleep=lambda _s: None,
    )
    assert (result, attempts) == ("SUMMARY", 1)


# ── the budget proof ──────────────────────────────────────────────────────

def test_budget_holds_at_the_worst_legal_settings():
    # retries=5, delay=30.0, timeout_s=180 and the maximum jitter (1.25) is
    # the worst case the settings can produce.
    now, sleep, slept, state = _coupled_clock()
    calls: list = []
    with pytest.raises(urllib.error.HTTPError):
        with_retry(
            _fetch_always(_retryable_error, calls),
            retries=MAX_RETRIES, delay=MAX_DELAY_S, budget_s=TOTAL_BUDGET_S,
            timeout_s=180.0, sleep=sleep, now=now, rng=lambda: 1.0,
        )
    assert sum(slept) <= 60.0          # budget_s - timeout_s, the telescoping bound
    assert len(calls) <= MAX_RETRIES + 1
    start = 0.0
    assert now() - start <= TOTAL_BUDGET_S
    assert sum(slept) == pytest.approx(state["t"])


def test_budget_holds_at_the_default_settings():
    now, sleep, slept, state = _coupled_clock()
    calls: list = []
    with pytest.raises(urllib.error.HTTPError):
        with_retry(
            _fetch_always(_retryable_error, calls),
            retries=DEFAULT_RETRIES, delay=DEFAULT_DELAY_S, budget_s=TOTAL_BUDGET_S,
            timeout_s=180.0, sleep=sleep, now=now, rng=lambda: 1.0,
        )
    assert len(calls) == 3
    assert sum(slept) <= 60.0
    start = 0.0
    assert now() - start <= TOTAL_BUDGET_S


def test_budget_holds_when_the_attempts_succeed():
    # A lane that succeeds late still has to fit the budget the same way.
    now, sleep, slept, state = _coupled_clock()
    calls: list = []
    result, attempts = with_retry(
        _fetch_fail_once(_retryable_error, calls, result="LATE"),
        retries=DEFAULT_RETRIES, delay=DEFAULT_DELAY_S, budget_s=TOTAL_BUDGET_S,
        timeout_s=180.0, sleep=sleep, now=now, rng=lambda: 1.0,
    )
    assert (result, attempts) == ("LATE", 2)
    assert sum(slept) <= 60.0
    start = 0.0
    assert now() - start <= TOTAL_BUDGET_S


# ── the error text survives a real retry sequence ──────────────────────────

_DETAIL = b"provider said: capacity exhausted"


def _fetch_always_503(calls: list):
    def fetch(timeout):
        calls.append(timeout)
        raise _http_error(503, body=_DETAIL)

    return fetch


def _detail_of(exc) -> str:
    """Exactly what summarize_nim.py:77-79 / summarize_google.py:44-46 build."""
    return exc.read()[:200].decode("utf-8", "replace")


def test_the_raised_error_keeps_its_detail_when_the_budget_runs_out():
    # The reachable end-to-end path. `retry_after_seconds` is called on the
    # error of the attempt before the last one, and when the budget refuses the
    # sleep (`remaining - timeout_s == 0`) the loop breaks and re-raises exactly
    # that error — one whose body the helper has already read.
    now, sleep, slept, state = _coupled_clock()
    calls: list = []
    with pytest.raises(urllib.error.HTTPError) as caught:
        with_retry(
            _fetch_always_503(calls),
            retries=MAX_RETRIES, delay=1.0, budget_s=185.0, timeout_s=180.0,
            sleep=sleep, now=now, rng=lambda: 0.5,
        )
    assert len(calls) == 4            # the budget bound, not the count bound
    # Read once, exactly as a lane does. The restore hands back one replay of
    # the body, not an infinitely rewindable buffer.
    detail = _detail_of(caught.value)
    assert detail == _DETAIL.decode()
    assert f"NIM HTTP 503: {detail}" == "NIM HTTP 503: provider said: capacity exhausted"


def test_the_raised_error_keeps_its_detail_at_the_production_default():
    # At the shipped 240/180 defaults the retry-count bound fires first, so the
    # re-raised error is one the helper never touched. Pinned because that is
    # luck, not design: the budget test above is the path that depends on the
    # restore actually working.
    now, sleep, slept, state = _coupled_clock()
    calls: list = []
    with pytest.raises(urllib.error.HTTPError) as caught:
        with_retry(
            _fetch_always_503(calls),
            retries=DEFAULT_RETRIES, delay=DEFAULT_DELAY_S, budget_s=TOTAL_BUDGET_S,
            timeout_s=180.0, sleep=sleep, now=now, rng=lambda: 0.5,
        )
    assert len(calls) == 3
    assert _detail_of(caught.value) == _DETAIL.decode()
