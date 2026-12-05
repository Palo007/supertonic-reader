# -*- coding: utf-8 -*-
"""Server-contract regression pin for the /api/summarize endpoint.

Mirrors tests/test_nim_api.py's client setup: `app.SETTINGS_PATH`
monkeypatched to a tmp file, so the real clipboard.json is never touched.
Pins the exact validation contract the UI's apiErr helper now relies on:

  * >50000 chars → HTTP 422, detail is a list, detail[0].msg mentions 50000
  * exactly 50000 chars → HTTP 200 with summary/original_len/algorithm
  * empty string → HTTP 200 passthrough (existing behavior guard)

The server's SummarizeRequest cap is NOT changed by this work — these tests
pin it so a future regression is caught.

The online lanes also report `attempts` — how many provider calls it really
took. It is the only channel a *recovered* call can use, because `warning` is
a speech trigger in the hotkey: any truthy warning makes it say "AI summary
unavailable" (speak_clipboard.py, FALLBACK_NOTICE), even over a good summary.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
import summarize
import summarize_google
import summarize_nim

ROOT = Path(__file__).resolve().parent.parent

_LONG = (
    "The city council approved a new public transport plan on Monday. "
    "The plan adds three tram lines and extends bus service to the suburbs. "
    "Commuters welcomed the news after years of traffic congestion."
)


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


# ── /api/summarize validation contract ──────────────────────────────────

def test_summarize_text_over_50000_is_422(isolated_settings, client):
    """50001 chars must be rejected with 422 before the handler runs."""
    huge = "a " * 25001  # 50002 chars
    r = client.post("/api/summarize", json={"text": huge, "lang": "en"})
    assert r.status_code == 422
    body = r.json()
    assert isinstance(body["detail"], list), "detail must be a list"
    assert body["detail"], "detail must be non-empty"
    assert "50000" in body["detail"][0].get("msg", ""), (
        "detail[0].msg must mention the 50000 limit"
    )


def test_summarize_text_at_50000_is_200(isolated_settings, client):
    """Exactly 50000 chars is the boundary — must succeed."""
    # Repeated plain sentences so the local fallback path is deterministic;
    # "a " is 2 chars × 25000 = exactly 50000
    text = "a " * 25000
    assert len(text) == 50000
    r = client.post("/api/summarize", json={"text": text, "lang": "en"})
    assert r.status_code == 200
    body = r.json()
    for key in ("summary", "original_len", "algorithm"):
        assert key in body, f"response must include {key}"
    assert body["original_len"] == 50000


def test_summarize_empty_is_200_passthrough(isolated_settings, client):
    """Empty string is the documented passthrough — must stay 200."""
    r = client.post("/api/summarize", json={"text": "", "lang": "en"})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"] == ""
    assert body["original_len"] == 0


# ── the attempts field: the only channel a recovery can use ──────────────

class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _chat_body(content: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": content}}]}
    ).encode("utf-8")


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        code, "x", None, io.BytesIO(b'{"detail":"nope"}'),
    )


@pytest.fixture
def fast_retry_settings(isolated_settings):
    """A real lane, retried, with the shortest legal delay.

    The retry loop lives INSIDE summarize_nim_text, so the only way to prove
    the app reports the real count is to let the real function run against a
    faked socket. delay=0.1 keeps two real sleeps under half a second instead
    of the ~3 s the 1.0 default would cost per case.
    """
    isolated_settings.write_text(json.dumps({
        "nim_api_key": "nvapi-test",
        "summarize_retries": 2,
        "summarize_retry_delay": 0.1,
    }), encoding="utf-8")
    return isolated_settings


def test_nim_recovered_second_attempt_reports_two_and_no_warning(
        fast_retry_settings, client, monkeypatch):
    """503 then success. The run is a SUCCESS, so `warning` must stay absent:
    a note there would make the hotkey say "AI summary unavailable" over a
    perfectly good AI summary. `attempts` is the only place it can be seen."""
    calls: list[int] = []

    def fake_open(req, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            raise _http_error(503)
        return _FakeResponse(_chat_body("RECOVERED SUMMARY"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    r = client.post("/api/summarize", json={"text": _LONG, "algorithm": "nim"})
    assert r.status_code == 200
    body = r.json()
    assert len(calls) == 2, "the real lane retried exactly once"
    assert body["outcome"] == "ok"
    assert body["attempts"] == 2
    assert "warning" not in body, "a recovered run must carry no recovery note"
    assert body["summary"] == "RECOVERED SUMMARY"


def test_nim_exhausted_retry_reports_fallback_with_the_real_count(
        fast_retry_settings, client, monkeypatch):
    """Every attempt failed. The count is the real number of provider calls
    (3 = 1 + 2 retries), not 1, so an exhausted retry is visible as such
    instead of looking like a first-try failure that retrying cannot fix."""
    calls: list[int] = []

    def fake_open(req, timeout=None):
        calls.append(1)
        raise _http_error(503)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(summarize, "summarize_text",
                        lambda text, **kw: "LOCAL LSA MARKER")
    r = client.post("/api/summarize", json={"text": _LONG, "algorithm": "nim"})
    assert r.status_code == 200
    body = r.json()
    assert len(calls) == 3
    assert body["outcome"] == "fallback-lsa"
    assert body["attempts"] == 3
    assert body["warning"].startswith("NIM failed")
    assert "after 3 attempts" in body["warning"]
    assert "(2 retries)" in body["warning"]
    assert body["summary"] == "LOCAL LSA MARKER"


def test_nim_401_fails_fast_and_says_one_attempt(fast_retry_settings, client, monkeypatch):
    """401 is not retryable, so the real count is 1 — and zero retries is still
    a PLURAL count in English, so the warning says "(0 retries)". The n == 2
    case in `test_the_warning_agrees_with_its_own_counts` is the one that used
    to render "(1 retries)"; the n == 1 case pins the mirror image of the same
    wrong-number keying, so both ends of the range are covered here."""
    calls: list[int] = []

    def fake_open(req, timeout=None):
        calls.append(1)
        raise _http_error(401)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(summarize, "summarize_text",
                        lambda text, **kw: "LOCAL LSA MARKER")
    r = client.post("/api/summarize", json={"text": _LONG, "algorithm": "nim"})
    assert r.status_code == 200
    body = r.json()
    assert len(calls) == 1, "a bad key must not be retried"
    assert body["attempts"] == 1
    assert "after 1 attempt" in body["warning"]
    assert "(0 retries)" in body["warning"]
    assert "retr)" not in body["warning"] and "retr:" not in body["warning"]


# ── the warning's two numbers must each drive their own word ──────────────
#
# The failure string carries BOTH counts: the attempt count `n` and the retry
# count `n - 1`. Each plural marker has to key off the number it actually
# qualifies. A marker driven by `n` renders "after 2 attempts (1 retries)" —
# the one shape a human reads as broken — and it is reachable through the
# shipped Retries = 1 control. The expected strings below are written out
# literally, per case, so the test cannot inherit the bug it is looking for.

_WARNING_FORMS = [
    (1, "after 1 attempt (0 retries)", "after 1 attempt (0 retry)"),
    (2, "after 2 attempts (1 retry)", "after 2 attempts (1 retries)"),
    (3, "after 3 attempts (2 retries)", "after 2 attempts (2 retries)"),
]


@pytest.fixture
def nim_lane_with_retries(isolated_settings):
    """A NIM-keyed settings file whose retry count the test picks.

    `retries = n - 1` makes the real lane make exactly `n` provider calls
    against a socket that always answers 503, so `n` in the warning is a real
    measured count and not a number the test put there itself.
    """
    def _set(retries: int) -> None:
        isolated_settings.write_text(json.dumps({
            "nim_api_key": "nvapi-test",
            "summarize_retries": retries,
            "summarize_retry_delay": 0.1,
        }), encoding="utf-8")
    return _set


@pytest.mark.parametrize("n,expected,unwanted", _WARNING_FORMS)
def test_the_warning_agrees_with_its_own_counts(n, expected, unwanted,
                                                nim_lane_with_retries, client, monkeypatch):
    """Real NIM lane, faked socket, one POST per attempt — the warning's
    attempt and retry words are checked against the exact English form for
    every count the retry clamp allows in the low range."""
    nim_lane_with_retries(n - 1)
    calls: list[int] = []

    def fake_open(req, timeout=None):
        calls.append(1)
        raise _http_error(503)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(summarize, "summarize_text",
                        lambda text, **kw: "LOCAL LSA MARKER")
    r = client.post("/api/summarize", json={"text": _LONG, "algorithm": "nim"})
    assert r.status_code == 200
    body = r.json()
    assert len(calls) == n, f"the real lane must have made {n} provider calls"
    assert body["attempts"] == n
    assert body["warning"].startswith("NIM failed, local fallback")
    assert expected in body["warning"], (
        f"at {n} attempt(s) the warning must say {expected!r}; got {body['warning']!r}"
    )
    assert unwanted not in body["warning"]


@pytest.mark.parametrize("n,expected,unwanted", _WARNING_FORMS)
def test_the_google_warning_agrees_with_its_own_counts(n, expected, unwanted,
                                                       isolated_settings, client, monkeypatch):
    """The same contract for the second copy of the template. The two branches
    are separate f-strings, so passing the NIM case pins nothing about Google."""
    def boom(*a, **k):
        if k.get("stats") is not None:
            k["stats"]["attempts"] = n
        raise summarize_google.GoogleError("Google HTTP 500: down")

    monkeypatch.setattr(summarize_google, "summarize_google_text", boom)
    monkeypatch.setattr(summarize, "summarize_text",
                        lambda text, **kw: "LOCAL LSA MARKER")
    r = client.post("/api/summarize", json={"text": _LONG, "algorithm": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["attempts"] == n
    assert body["warning"].startswith("Google failed, local fallback")
    assert expected in body["warning"], (
        f"at {n} attempt(s) the warning must say {expected!r}; got {body['warning']!r}"
    )
    assert unwanted not in body["warning"]


def test_google_double_failure_reports_attempts_with_raw(
        isolated_settings, client, monkeypatch):
    """`raw` — the summary is the untouched original — still reports how many
    attempts were spent before giving up."""
    def boom(*a, **k):
        if k.get("stats") is not None:
            k["stats"]["attempts"] = 3
        raise summarize_google.GoogleError("Google HTTP 500: down")

    monkeypatch.setattr(summarize_google, "summarize_google_text", boom)
    monkeypatch.setattr(summarize, "summarize_text",
                        lambda text, **kw: (_ for _ in ()).throw(RuntimeError("lsa broken")))
    r = client.post("/api/summarize", json={"text": _LONG, "algorithm": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] == "raw"
    assert body["attempts"] == 3
    assert body["warning"].startswith("Google failed")
    assert "after 3 attempts" in body["warning"]
    assert "(2 retries)" in body["warning"]


def test_google_happy_run_reports_attempts_and_stays_silent(
        isolated_settings, client, monkeypatch):
    def ok(*a, **k):
        if k.get("stats") is not None:
            k["stats"]["attempts"] = 1
        return "GOOGLE SUMMARY"

    monkeypatch.setattr(summarize_google, "summarize_google_text", ok)
    r = client.post("/api/summarize", json={"text": _LONG, "algorithm": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["attempts"] == 1
    assert "warning" not in body


def test_attempts_is_not_a_request_field(isolated_settings, client, monkeypatch):
    """A client sending its own `attempts` must not be able to move it — the
    number has to come from the lane that actually made the calls."""
    monkeypatch.setattr(summarize_nim, "summarize_nim_text",
                        lambda text, key, **kw: "AI SUMMARY")
    r = client.post("/api/summarize",
                    json={"text": _LONG, "algorithm": "nim", "attempts": 99})
    assert r.status_code == 200
    assert r.json()["attempts"] == 1
