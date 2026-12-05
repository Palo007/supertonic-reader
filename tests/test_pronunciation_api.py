"""End-to-end checks against a running server.

Skipped when nothing answers on 127.0.0.1:7860, because these need the model
loaded - the save-time validator asks the model which characters it can say.

**Also skipped when that server belongs to a different folder.** This file is
the one place in the suite that cannot monkeypatch anything: it drives a real
server, and that server writes the word list of *its own* checkout.
`conftest.preserve_user_state` protects the files of whichever folder the tests
live in (`ROOT = Path(__file__).parent.parent`). Run the suite from a git
worktree while the app is up and those two are different folders, so the safety
net guards the wrong `pronunciation.json` and the real one is overwritten with
this file's two-word fixture - in both the live file and its `.bak`, in the
same second, which is why the damage banner cannot see it.

That is not hypothetical: it happened on 2026-09-11 and cost the user's
23-word list, recoverable only from a copy kept outside the repo. Hence
`_server_owns_this_checkout()`. Do not weaken it into a warning.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from conftest import DICT_PATH, ROOT, book, entry

BASE = "http://127.0.0.1:7860"

# the model accepts emoji, so a test needs a character it really refuses
UNSPEAKABLE = "█"


def _config() -> dict | None:
    try:
        r = httpx.get(f"{BASE}/api/config", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def _skip_reason() -> str:
    cfg = _config()
    if cfg is None:
        return "server not running on 127.0.0.1:7860"
    root = cfg.get("root")
    if root is None:
        # A server older than the `root` field. It may well be another
        # checkout's, and there is no way to tell, so refuse.
        return ("the server on 7860 does not report its root (pre-2026-09-11 "
                "build); restart it from this folder before running this file")
    if Path(root).resolve() != ROOT:
        return (f"the server on 7860 serves {root}, not {ROOT} - it would "
                f"write THAT folder's pronunciation.json, which nothing here "
                f"protects. Restart the app from this folder, or close it.")
    return ""


_SKIP = _skip_reason()
pytestmark = pytest.mark.skipif(bool(_SKIP), reason=_SKIP or "ok")


@pytest.fixture
def client(isolated_dict):
    """A client whose edits land on a throwaway word list."""
    isolated_dict(book([entry("atd.", "a tak ďalej"),
                        entry("napr.", "napríklad")]))
    with httpx.Client(base_url=BASE, timeout=90) as c:
        yield c
    # the fixture restores the file; make the server drop its cached pattern
    httpx.post(f"{BASE}/api/pronunciation/preview",
               json={"text": "x", "lang": "sk"}, timeout=30)


# ---- reading ------------------------------------------------------------

def test_get_returns_the_list_and_forbids_caching(client):
    r = client.get("/api/pronunciation")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-store"
    assert {"atd.", "napr."} <= {e["word"] for e in r.json()["entries"]}


def test_preview_shows_the_swap_without_making_audio(client):
    r = client.post("/api/pronunciation/preview",
                    json={"text": "atd. a napr.", "lang": "sk"})
    assert r.status_code == 200
    assert r.json() == {"input": "atd. a napr.",
                        "output": "a tak ďalej a napríklad",
                        "replacements": 2}


# ---- writing ------------------------------------------------------------

def test_post_replaces_the_whole_list(client):
    r = client.post("/api/pronunciation",
                    json={"enabled": True,
                          "entries": [{"word": "test", "replacement": "ok"}]})
    assert r.status_code == 200
    assert [e["word"] for e in client.get("/api/pronunciation").json()["entries"]] == ["test"]


@pytest.mark.parametrize("rows,fragment", [
    ([{"word": "", "replacement": "x"}], "word is empty"),
    ([{"word": "x", "replacement": "   "}], "replacement is empty"),
    ([{"word": "ok", "replacement": f"blok {UNSPEAKABLE}"}], "cannot say"),
    ([{"word": "a", "replacement": "b"}, {"word": "A", "replacement": "c"}], "duplicate"),
    ([{"word": "a", "replacement": "b", "lang": "*"}], "unknown language"),
    ([{"word": "a", "replacement": "b", "lang": "zz"}], "unknown language"),
])
def test_bad_rows_are_refused(client, rows, fragment):
    r = client.post("/api/pronunciation", json={"entries": rows})
    assert r.status_code == 400
    assert fragment in r.json()["detail"]


def test_too_many_rows_are_refused(client):
    rows = [{"word": f"w{i}", "replacement": "x"} for i in range(2001)]
    r = client.post("/api/pronunciation", json={"entries": rows})
    assert r.status_code == 400
    assert "too many entries" in r.json()["detail"]


def test_a_refused_save_changes_nothing(client):
    before = client.get("/api/pronunciation").json()
    client.post("/api/pronunciation",
                json={"entries": [{"word": "fine", "replacement": "ok"},
                                  {"word": "bad", "replacement": UNSPEAKABLE}]})
    assert client.get("/api/pronunciation").json() == before


# ---- import and export --------------------------------------------------

def test_import_csv_merges_without_doubling(client):
    csv = ("word,replacement,case_sensitive,lang\n"
           "atd.,a tak ďalej inak,false,sk\n"
           "tzv.,takzvaný,false,sk\n")
    r = client.post("/api/pronunciation/import",
                    files={"file": ("d.csv", csv.encode("utf-8"), "text/csv")})
    assert r.status_code == 200
    words = [e["word"] for e in r.json()["entries"]]
    assert words.count("atd.") == 1
    assert "tzv." in words
    assert next(e for e in r.json()["entries"]
                if e["word"] == "atd.")["replacement"] == "a tak ďalej inak"


def test_import_json_list(client):
    body = json.dumps([{"word": "tj.", "replacement": "to je"}]).encode()
    r = client.post("/api/pronunciation/import",
                    files={"file": ("d.json", body, "application/json")})
    assert r.status_code == 200
    assert "tj." in {e["word"] for e in r.json()["entries"]}


def test_import_replace_clears_only_that_language(client):
    # park an English row that must survive a Slovak replace
    client.post("/api/pronunciation/import",
                files={"file": ("e.json",
                                json.dumps([{"word": "etc.",
                                             "replacement": "et cetera"}]).encode(),
                                "application/json")},
                data={"lang": "en"})
    body = json.dumps([{"word": "only", "replacement": "jediny"}]).encode()
    r = client.post("/api/pronunciation/import",
                    files={"file": ("d.json", body, "application/json")},
                    data={"replace": "true", "lang": "sk"})
    rows = r.json()["entries"]
    assert {(e["word"], e["lang"]) for e in rows} == {("only", "sk"), ("etc.", "en")}


def test_import_puts_rows_in_the_language_you_name(client):
    csv = "word,replacement\netc.,et cetera\n"
    r = client.post("/api/pronunciation/import",
                    files={"file": ("d.csv", csv.encode("utf-8"), "text/csv")},
                    data={"lang": "en"})
    assert next(e for e in r.json()["entries"] if e["word"] == "etc.")["lang"] == "en"


def test_import_rejects_an_unknown_language(client):
    r = client.post("/api/pronunciation/import",
                    files={"file": ("d.csv", b"a,b\n", "text/csv")},
                    data={"lang": "zz"})
    assert r.status_code == 400
    assert "unknown language" in r.json()["detail"]


@pytest.mark.parametrize("case,name,fragment", [
    ("one-column", "d.csv", "at least word,replacement"),
    ("broken-json", "d.json", "not valid JSON"),
    ("oversized", "d.csv", "file too big"),
    ("blank", "d.csv", "no entries"),
])
def test_bad_imports_are_refused(client, case, name, fragment):
    # built here, not in the parameter list - an 800 KB test id overflows the
    # environment variable pytest writes for the running test
    body = {
        "one-column": b"onlyonecolumn\n",
        "broken-json": b"{bad json",
        "oversized": b"a,b\n" * 200_000,
        "blank": b"\n\n",
    }[case]
    r = client.post("/api/pronunciation/import",
                    files={"file": (name, body, "text/plain")})
    assert r.status_code == 400
    assert fragment in r.json()["detail"]


def test_export_csv_has_a_header_and_the_rows(client):
    r = client.get("/api/pronunciation/export?format=csv")
    assert r.status_code == 200
    lines = r.text.lstrip("﻿").splitlines()
    assert lines[0] == "word,replacement,case_sensitive,lang"
    assert "atd.,a tak ďalej,false,sk" in lines


def test_export_json_round_trips_into_import(client):
    exported = client.get("/api/pronunciation/export?format=json").text
    r = client.post("/api/pronunciation/import",
                    files={"file": ("d.json", exported.encode("utf-8"),
                                    "application/json")},
                    data={"replace": "true"})
    assert r.status_code == 200
    assert {"atd.", "napr."} == {e["word"] for e in r.json()["entries"]}


def test_export_rejects_an_unknown_format(client):
    assert client.get("/api/pronunciation/export?format=xml").status_code == 400


def test_export_can_be_narrowed_to_one_language(client):
    client.post("/api/pronunciation", json={"enabled": True, "entries": [
        {"word": "atd.", "replacement": "a tak ďalej", "lang": "sk"},
        {"word": "etc.", "replacement": "et cetera", "lang": "en"}]})
    sk = client.get("/api/pronunciation/export?format=json&lang=sk").json()
    assert [e["word"] for e in sk["entries"]] == ["atd."]
    both = client.get("/api/pronunciation/export?format=json").json()
    assert len(both["entries"]) == 2
    assert client.get("/api/pronunciation/export?format=json&lang=zz").status_code == 400


# ---- the speaking paths -------------------------------------------------

def test_segments_are_respelled_once_before_the_split(client):
    j = client.post("/api/segments",
                    json={"text": "ahoj atd. ahoj", "lang": "sk"}).json()
    assert j["segments"] == ["ahoj a tak ďalej ahoj"]
    assert j["respelling_applied"] is True
    assert j["respelling_replacements"] == 1


@pytest.mark.parametrize("how", ["query", "header", "field"])
def test_every_bypass_route_works(client, how):
    url = "/api/segments" + ("?bypass_respelling=1" if how == "query" else "")
    body = {"text": "ahoj atd. ahoj", "lang": "sk"}
    if how == "field":
        body["bypass_respelling"] = True
    headers = {"X-Bypass-Respelling": "true"} if how == "header" else {}
    j = client.post(url, json=body, headers=headers).json()
    assert j["segments"] == ["ahoj atd. ahoj"]
    assert j["respelling_applied"] is False


def test_an_unknown_bypass_value_leaves_respelling_on(client):
    j = client.post("/api/segments?bypass_respelling=maybe",
                    json={"text": "atd.", "lang": "sk"}).json()
    assert j["respelling_applied"] is True


def test_the_master_switch_turns_everything_off(client):
    client.post("/api/pronunciation",
                json={"enabled": False,
                      "entries": [{"word": "atd.", "replacement": "a tak ďalej"}]})
    j = client.post("/api/segments", json={"text": "atd.", "lang": "sk"}).json()
    assert j["segments"] == ["atd."]
    assert j["respelling_replacements"] == 0


def test_language_filter_is_honoured_by_the_server(client):
    client.post("/api/pronunciation",
                json={"enabled": True,
                      "entries": [{"word": "atd.", "replacement": "a tak ďalej",
                                   "lang": "sk"}]})
    assert client.post("/api/segments", json={"text": "atd.", "lang": "en"}
                       ).json()["segments"] == ["atd."]


def test_speak_reports_what_it_did_in_the_headers(client):
    r = client.post("/api/speak", json={"text": "test atd.", "lang": "sk",
                                        "voice": "F1", "total_steps": 1})
    assert r.status_code == 200
    assert r.headers["x-respelling-applied"] == "true"
    assert r.headers["x-respelling-replacements"] == "1"
    assert r.content[:4] == b"RIFF"

    r = client.post("/api/speak?bypass_respelling=1",
                    json={"text": "test atd.", "lang": "sk", "voice": "F1",
                          "total_steps": 1})
    assert r.headers["x-respelling-applied"] == "false"


def test_empty_text_is_still_refused(client):
    assert client.post("/api/segments", json={"text": "   "}).status_code == 400
    assert client.post("/api/speak", json={"text": "   "}).status_code == 400


# ---- surviving a broken file -------------------------------------------

def test_a_broken_file_does_not_take_the_server_down(client):
    DICT_PATH.write_text("{ this is not json", encoding="utf-8")
    r = client.get("/api/pronunciation")
    assert r.status_code == 200
    assert r.json()["entries"] == []
    j = client.post("/api/segments", json={"text": "atd.", "lang": "sk"}).json()
    assert j["segments"] == ["atd."]
