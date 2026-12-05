# -*- coding: utf-8 -*-
"""Ordered-fallback ("chain") summarize tests.

Fixture style copied from tests/test_openrouter_api.py and
tests/test_summarize_logging.py: SETTINGS_PATH and SUMMARIZE_LOG point at tmp
files, every lane module is stubbed, no real HTTP.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
import speak_clipboard as sc
import summarize_google
import summarize_local
import summarize_nim
import summarize_openrouter

TEXT = (
    "The city council approved a new public transport plan on Monday. "
    "The plan adds three tram lines and extends bus service to the suburbs. "
    "Commuters welcomed the news after years of traffic congestion. "
    "Funding comes from the state budget and European grants. "
    "Construction is expected to start next spring and finish within two years."
)
DEFAULT = ["openrouter", "google", "nim", "local", "lsa"]
KEYS = {"openrouter_api_key": "k", "google_api_key": "k", "nim_api_key": "k"}


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    p = tmp_path / "summarize.log"
    monkeypatch.setattr(app_module, "SUMMARIZE_LOG", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


@pytest.fixture
def calls(monkeypatch):
    """Stub all four AI lanes; each records its call and answers `<LANE> SUMMARY`."""
    log: list[str] = []
    fail: set[str] = set()

    def make(name, attr, mod, err):
        def fn(*a, **k):
            log.append(name)
            if name in fail:
                raise err(f"{name} down")
            return f"{name.upper()} SUMMARY"
        monkeypatch.setattr(mod, attr, fn)

    make("openrouter", "summarize_openrouter_text", summarize_openrouter, summarize_openrouter.OpenRouterError)
    make("google", "summarize_google_text", summarize_google, summarize_google.GoogleError)
    make("nim", "summarize_nim_text", summarize_nim, summarize_nim.NimError)
    make("local", "summarize_local_text", summarize_local, RuntimeError)
    monkeypatch.setattr(summarize_local, "installed", lambda: True)   # the chain skips a lane with no model on disk
    holder = type("Calls", (), {})()
    holder.log, holder.fail = log, fail
    return holder


def _cfg(path, chain=None, keys=True, **extra):
    d = {"summarize_algorithm": "chain"}
    if keys:
        d.update(KEYS)
    if chain is not None:
        d["summarize_chain"] = chain
    d.update(extra)
    path.write_text(json.dumps(d), encoding="utf-8")


def _on(*ids):
    return [{"id": i, "on": True} for i in ids]


def _post(client, text=TEXT):
    r = client.post("/api/summarize", json={"text": text})
    assert r.status_code == 200
    return r.json()


def _ids(v):
    return [c["id"] for c in v]


# -- _clamp_chain ------------------------------------------------------------

def test_clamp_non_list_gives_default_all_on():
    for raw in (None, "x", 5, {"id": "nim"}):
        out = app_module._clamp_chain(raw)
        assert _ids(out) == DEFAULT
        assert all(c["on"] is True for c in out)


def test_clamp_drops_unknown_and_duplicates():
    out = app_module._clamp_chain([{"id": "nim"}, {"id": "bogus"}, {"id": "NIM", "on": False}, 7, None])
    assert _ids(out)[0] == "nim"
    assert sorted(_ids(out)) == sorted(DEFAULT)
    assert out[0]["on"] is True


def test_clamp_accepts_bare_strings_and_appends_missing():
    out = app_module._clamp_chain(["lsa", "google"])
    assert _ids(out) == ["lsa", "google", "openrouter", "nim", "local"]
    assert all(c["on"] for c in out)


def test_clamp_on_false_only_when_explicit():
    out = app_module._clamp_chain([{"id": "nim", "on": False}, {"id": "google", "on": 0},
                                   {"id": "local", "on": None}, {"id": "lsa"}])
    by = {c["id"]: c["on"] for c in out}
    assert by["nim"] is False
    assert by["google"] is True and by["local"] is True and by["lsa"] is True


# -- settings ----------------------------------------------------------------

def test_settings_round_trip_chain(isolated_settings, client):
    chain = [{"id": "lsa", "on": True}, {"id": "nim", "on": False}]
    r = client.post("/api/settings", json={"summarize_chain": chain, "summarize_algorithm": "chain"})
    assert r.status_code == 200
    expect = app_module._clamp_chain(chain)
    assert r.json()["summarize_chain"] == expect
    assert r.json()["summarize_algorithm"] == "chain"
    persisted = json.loads(isolated_settings.read_text(encoding="utf-8"))
    assert persisted["summarize_chain"] == expect
    assert persisted["summarize_algorithm"] == "chain"
    again = client.get("/api/settings").json()
    assert again["summarize_chain"] == expect
    assert again["summarize_algorithm"] == "chain"


def test_settings_uppercase_algorithm_clamps_to_chain(isolated_settings, client):
    r = client.post("/api/settings", json={"summarize_algorithm": "CHAIN"})
    assert r.status_code == 200
    assert r.json()["summarize_algorithm"] == "chain"


def test_settings_default_chain_when_unset(isolated_settings, client):
    body = client.get("/api/settings").json()
    assert _ids(body["summarize_chain"]) == DEFAULT


# -- chain behaviour ---------------------------------------------------------

def test_first_ready_lane_wins_later_never_called(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings)
    body = _post(client)
    assert body["summary"] == "OPENROUTER SUMMARY"
    assert body["algorithm"] == "openrouter"
    assert calls.log == ["openrouter"]
    assert body["chain"] == [{"lane": "openrouter", "ok": True}]
    assert "notes" not in body


def test_failed_lane_falls_to_next_with_notes(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings)
    calls.fail.add("openrouter")
    body = _post(client)
    assert body["algorithm"] == "google"
    assert body["summary"] == "GOOGLE SUMMARY"
    assert calls.log == ["openrouter", "google"]
    assert body["chain"] == [{"lane": "openrouter", "ok": False}, {"lane": "google", "ok": True}]
    assert len(body["notes"]) == 1 and "openrouter down" in body["notes"][0]
    assert not body.get("warning")


def test_keyless_lanes_skipped_without_calls(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings, keys=False)
    body = _post(client)
    assert body["algorithm"] == "local"
    assert calls.log == ["local"]
    assert body["chain"][:3] == [{"lane": lane, "ok": False, "skipped": "no key"}
                                 for lane in ("openrouter", "google", "nim")]
    assert body["chain"][3] == {"lane": "local", "ok": True}
    assert "notes" not in body


def test_lane_switched_off_is_not_called(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings, chain=[{"id": "openrouter", "on": False}])
    body = _post(client)
    assert body["algorithm"] == "google"
    assert "openrouter" not in calls.log
    assert all(c["lane"] != "openrouter" for c in body["chain"])


def test_reorder_changes_winner(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings, chain=_on("nim", "openrouter"))
    body = _post(client)
    assert body["algorithm"] == "nim"
    assert calls.log == ["nim"]


def test_all_cloud_fail_lsa_answers_clean(isolated_settings, log_path, client, calls):
    only = [{"id": i, "on": i in ("openrouter", "google", "nim", "lsa")}
            for i in ("openrouter", "google", "nim", "local", "lsa")]
    _cfg(isolated_settings, chain=only)
    calls.fail.update({"openrouter", "google", "nim"})
    body = _post(client)
    assert body["algorithm"] == "lsa"
    assert not body.get("warning")
    assert [c["lane"] for c in body["chain"]] == ["openrouter", "google", "nim", "lsa"]
    assert body["chain"][-1]["ok"] is True
    assert len(body["notes"]) == 3
    assert body["summary"]


def test_only_failing_lanes_gives_warning_and_chain(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings, chain=[{"id": "openrouter", "on": True}, {"id": "google", "on": True},
                                   {"id": "nim", "on": False}, {"id": "local", "on": False},
                                   {"id": "lsa", "on": False}])
    calls.fail.update({"openrouter", "google"})
    body = _post(client)
    assert body["warning"].startswith("Ordered fallback: no summarizer answered. ")
    assert body["chain"] == [{"lane": "openrouter", "ok": False}, {"lane": "google", "ok": False}]
    assert body["summary"]


def test_no_lane_tried_gives_plain_lsa_with_warning(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings, keys=False,
         chain=[{"id": "openrouter", "on": True}, {"id": "google", "on": True},
                {"id": "nim", "on": False}, {"id": "local", "on": False}, {"id": "lsa", "on": False}])
    body = _post(client)
    assert body["warning"].startswith("Ordered fallback: no summarizer answered. ")
    assert body["algorithm"] == "lsa"
    assert calls.log == []
    assert all(c.get("skipped") == "no key" for c in body["chain"])


@pytest.mark.parametrize("text", ["", "   \n "])
def test_blank_text_calls_nothing(isolated_settings, log_path, client, calls, text):
    _cfg(isolated_settings)
    body = _post(client, text)
    assert body["summary"] == text
    assert calls.log == []
    assert "chain" not in body


def test_log_records_chain_once_plus_lane_lines(isolated_settings, log_path, client, calls):
    _cfg(isolated_settings)
    calls.fail.add("openrouter")
    _post(client)
    recs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").strip().splitlines()]
    algos = [r["algo"] for r in recs]
    assert algos.count("chain") == 1
    assert algos == ["openrouter", "google", "chain"]
    assert recs[-1]["outcome"] == "ok"
    assert recs[0]["outcome"] != "ok"
    assert recs[-1]["lane"] == "google"        # the chain line names who answered


# -- hotkey ------------------------------------------------------------------

def test_api_summarize_exposes_winning_algorithm(monkeypatch):
    monkeypatch.setattr(sc, "_call", lambda *a, **k: json.dumps(
        {"summary": " S ", "algorithm": "google", "warning": "x", "outcome": "ok", "attempts": 2}))
    assert sc.api_summarize("http://127.0.0.1:7860", "t", "en") == "S"
    assert sc.api_summarize.algorithm == "google"
    monkeypatch.setattr(sc, "_call", lambda *a, **k: json.dumps({"summary": "S"}))
    sc.api_summarize("http://127.0.0.1:7860", "t", "en")
    assert sc.api_summarize.algorithm == ""


def test_every_failure_note_is_kept(isolated_settings, log_path, client, calls):
    """Four lanes can fail before LSA; the first one's note must not be dropped."""
    _cfg(isolated_settings)
    calls.fail.update({"openrouter", "google", "nim", "local"})
    body = _post(client)
    assert body["algorithm"] == "lsa" and len(body["notes"]) == 4
    assert "openrouter down" in body["notes"][0]


def test_local_lane_without_a_model_is_skipped(isolated_settings, log_path, client, calls, monkeypatch):
    _cfg(isolated_settings, chain=_on("local", "lsa"))
    monkeypatch.setattr(summarize_local, "installed", lambda: False)
    body = _post(client)
    assert "local" not in calls.log
    assert body["chain"][0] == {"lane": "local", "ok": False, "skipped": "no key"} or body["chain"][0]["lane"] == "local"
    assert body["algorithm"] == "lsa"


def test_slow_lanes_are_not_started_after_the_chain_budget(isolated_settings, log_path, client, calls, monkeypatch):
    """A lane can take 240 s and the hotkey gives up at 300: once the budget is
    spent only LSA (instant) may still run."""
    _cfg(isolated_settings)
    calls.fail.update({"openrouter", "google", "nim", "local"})
    monkeypatch.setattr(app_module, "_CHAIN_BUDGET_S", -1.0)   # budget already spent
    body = _post(client)
    assert calls.log == []
    assert [c.get("skipped") for c in body["chain"][:4]] == ["time budget"] * 4
    assert body["algorithm"] == "lsa"


def test_settings_accept_bare_strings_in_the_chain(isolated_settings, client):
    r = client.post("/api/settings", json={"summarize_chain": ["nim", "lsa"]})
    assert r.status_code == 200, r.text
    assert _ids(client.get("/api/settings").json()["summarize_chain"])[:2] == ["nim", "lsa"]
