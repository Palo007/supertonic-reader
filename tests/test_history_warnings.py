# -*- coding: utf-8 -*-
"""A history row says what actually happened, not what was asked for.

`/api/summarize` answers **200 with a summary** when an AI lane fails: it
catches the error, runs LSA instead, and attaches a `warning`. Before this,
every caller threw that away, so the row claimed a Gemini summary Gemini never
wrote — and the hotkey lane, which has no screen at all, reported nothing
anywhere.

Pinned here:
  * the record carries `warning` + `outcome`, and both are None when unsaid;
  * `/api/summarize` returns its `outcome` (the verdict the log already had),
    and the plain sumy lane no longer fails silently;
  * `local` is an AI lane for the stamp rule, so its rows name their model;
  * the server search can find a row by its failure;
  * the page sends both fields, and the card draws the strip and an arrow chip;
  * the hotkey lane carries the server's verdict, and stamps its own when the
    whole call dies.

Isolation: every store test redirects BOTH `HISTORY_PATH` and `HISTORY_DIR`
into tmp_path (see tests/test_history_split_store.py:3) — `conftest` is the
net behind that, never a substitute.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import append_history

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
CLIP = (ROOT / "speak_clipboard.py").read_text(encoding="utf-8")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    monkeypatch.setattr(app_module, "HISTORY_DIR", tmp_path / "history")
    return tmp_path


@pytest.fixture
def client(store):
    return TestClient(app_module.app)


def _post(client, **kw):
    body = {"origin": "web", "action": "summarize", "algorithm": "google",
            "text": "Hello world. Second sentence."}
    body.update(kw)
    return client.post("/api/history", json=body)


# ── (a) the record carries the verdict ───────────────────────────────

def test_append_history_stores_warning_and_outcome(store):
    rec = append_history(origin="web", action="summarize", algorithm="google",
                         text="Some text.", result_text="Short.",
                         warning="Google failed, local fallback: HTTP 401",
                         outcome="fallback-lsa")
    assert rec["warning"] == "Google failed, local fallback: HTTP 401"
    assert rec["outcome"] == "fallback-lsa"


def test_append_history_defaults_both_to_none(store):
    """A quiet row must read back as quiet, not as an empty string.

    The card tests `it.warning` for truthiness, so "" and None behave the
    same there — but every row written before these fields existed reads
    back as None, and a new quiet row must not look different from those.
    """
    rec = append_history(origin="web", action="speak", algorithm="lsa",
                         text="Hi.")
    assert rec["warning"] is None
    assert rec["outcome"] is None


def test_post_roundtrips_warning_and_outcome(client):
    r = _post(client, warning="Google failed, local fallback: boom",
              outcome="fallback-lsa")
    assert r.status_code == 201
    assert r.json()["warning"] == "Google failed, local fallback: boom"
    assert r.json()["outcome"] == "fallback-lsa"


def test_warning_survives_into_the_list_view(client):
    _post(client, warning="NIM failed, local fallback: timeout",
          outcome="fallback-lsa")
    items = client.get("/api/history").json()["items"]
    assert items[0]["warning"] == "NIM failed, local fallback: timeout"
    assert items[0]["outcome"] == "fallback-lsa"


def test_an_over_long_warning_is_refused_not_silently_cut(client):
    """The cap is a guard on the field, not a truncation of the message.

    2000 characters is far past any real traceback line; anything longer is a
    caller bug, and a row that quietly held half a sentence would be worse
    than a 422.
    """
    assert _post(client, warning="x" * 2001).status_code == 422
    assert _post(client, warning="x" * 2000).status_code == 201


# ── (b) search finds a failure ───────────────────────────────────────

def test_search_matches_the_warning_text(client):
    _post(client, text="Alpha beta.", warning="Google failed, local fallback: HTTP 401",
          outcome="fallback-lsa")
    _post(client, text="Gamma delta.")
    hits = client.get("/api/history", params={"q": "HTTP 401"}).json()["items"]
    assert len(hits) == 1
    assert hits[0]["text"].startswith("Alpha")


def test_search_matches_the_outcome(client):
    _post(client, text="Alpha beta.", outcome="fallback-lsa")
    _post(client, text="Gamma delta.")
    hits = client.get("/api/history", params={"q": "fallback-lsa"}).json()["items"]
    assert len(hits) == 1


# ── (c) the local lane is an AI lane for the stamp rule ──────────────

def test_local_summarize_stamps_its_model(client):
    """One model, owned by the server — but the row still names it.

    `local` was left out of the AI set, so its rows carried `model: null` and
    `prompt_slot: "—"` and looked like extractive runs, which they are not.
    """
    r = _post(client, algorithm="local")
    assert r.json()["model"] == app_module.LOCAL_MODEL_NAME
    assert r.json()["prompt_slot"] != "—"


def test_local_summarize_names_its_prompt_template(client):
    r = _post(client, algorithm="local", prompt_id="")
    assert r.json()["prompt_slot"] == "Built-in"


def test_extractive_lanes_are_still_not_ai(client):
    r = _post(client, algorithm="lsa")
    assert r.json()["model"] is None
    assert r.json()["prompt_slot"] == "—"


# ── (d) /api/summarize tells the caller its verdict ──────────────────

def test_summarize_returns_its_outcome(client):
    data = client.post("/api/summarize",
                       json={"text": "One. Two. Three. Four. Five.",
                             "algorithm": "lsa", "lang": "en"}).json()
    assert data["outcome"] == "ok"


def test_summarize_blank_reports_blank(client):
    data = client.post("/api/summarize", json={"text": "   "}).json()
    assert data["outcome"] == "blank"


def test_plain_lane_failure_now_carries_a_warning(client, monkeypatch):
    """The one lane that used to fail in silence.

    An AI lane already attached a warning on fallback; sumy just returned the
    untouched text with `outcome: raw` and nothing to read.
    """
    import summarize as summarize_module

    def boom(*a, **kw):
        raise RuntimeError("sumy exploded")

    monkeypatch.setattr(summarize_module, "summarize_text", boom)
    data = client.post("/api/summarize",
                       json={"text": "One. Two. Three.", "algorithm": "lsa",
                             "lang": "en"}).json()
    assert data["outcome"] == "raw"
    assert "sumy exploded" in data["warning"]


def test_ai_lane_fallback_reports_both(client, monkeypatch):
    import summarize_nim

    def boom(*a, **kw):
        raise RuntimeError("HTTP 401 Unauthorized")

    monkeypatch.setattr(summarize_nim, "summarize_nim_text", boom)
    data = client.post("/api/summarize",
                       json={"text": "One. Two. Three. Four.",
                             "algorithm": "nim", "lang": "en"}).json()
    assert data["outcome"] == "fallback-lsa"
    assert "HTTP 401 Unauthorized" in data["warning"]
    # The answer still arrives — a fallback is a warning, never a 500.
    assert data["summary"]


# ── (e) the page passes it on and draws it ───────────────────────────

def _historycard_body() -> str:
    start = HTML.index("function historyCard(it) {")
    return HTML[start:HTML.index("function renderHistory(items) {", start)]


def test_page_sends_warning_and_outcome():
    start = HTML.index("function postSummarizeHistory(original, data) {")
    body = HTML[start:HTML.index("async function loadHistory()", start)]
    assert "warning: data.warning || null," in body
    assert "outcome: data.outcome || null," in body


def test_card_draws_the_warning_strip():
    body = _historycard_body()
    assert 'warn.className = "hist-warn"' in body
    assert "card.insertBefore(warn, card.children[1])" in body
    # textContent, never innerHTML: the message quotes a server error string.
    assert "warn.textContent" in body
    assert "warn.innerHTML" not in body


def test_card_names_both_lanes_on_a_fallback():
    assert '"fallback-lsa": " → LSA"' in HTML
    assert 'raw: " → not summarized"' in HTML
    body = _historycard_body()
    assert "HIST_OUTCOME_SUFFIX[String(it.outcome" in body
    assert 'fell ? "chip-warn" : ""' in body


def test_card_hides_summary_only_chips_on_a_speak_row():
    """algorithm/model/slot describe a summary run, not a speak one."""
    body = _historycard_body()
    assert 'if (action === "summarize") {' in body
    gate = body.index('if (action === "summarize") {')
    for field in ("it.algorithm", "it.model", "it.prompt_slot"):
        assert body.index(field) > gate, f"{field} must sit inside the gate"


def test_warn_style_exists_in_both_themes():
    assert HTML.count("--warn-fg:") == 2
    assert ".hist-warn {" in HTML
    assert ".chip-warn {" in HTML


# ── (f) the hotkey lane, which has no screen ─────────────────────────

def test_api_summarize_hands_back_the_verdict_beside_the_string():
    """`api_fn` is a test seam whose stubs take exactly (server, text, lang).

    So the verdict cannot ride in the return value or a fourth argument. It is
    set on the function, read with getattr, and rewritten on every real call —
    a stub therefore reports nothing instead of crashing or going stale.
    """
    start = CLIP.index("def api_summarize(")
    body = CLIP[start:CLIP.index("def api_history_post(", start)]
    assert "api_summarize.warning = str(data.get(\"warning\") or \"\")" in body
    assert "api_summarize.outcome = str(data.get(\"outcome\") or \"\")" in body


def test_handle_summarize_posts_the_verdict():
    start = CLIP.index("def handle_summarize(")
    body = CLIP[start:CLIP.index("def main()", start)]
    assert 'warning = str(getattr(api_fn, "warning", "") or "")' in body
    assert '"warning": warning or None' in body
    assert '"outcome": outcome or None' in body


def test_handle_summarize_stamps_its_own_total_failure():
    start = CLIP.index("def handle_summarize(")
    body = CLIP[start:CLIP.index("def main()", start)]
    assert 'warning = f"{algo} failed, read the original instead: {exc}"' in body
    assert 'outcome = "raw"' in body


def test_hotkey_carries_a_server_warning_into_the_row(monkeypatch):
    """End to end on the seam: server warns, the row says so."""
    import speak_clipboard as sc

    posted = []

    def fake_api(server, text, lang):
        return "SUMMARY."

    fake_api.warning = "Google failed, local fallback: HTTP 401"
    fake_api.outcome = "fallback-lsa"

    class Reader:
        def __init__(self):
            self.cfg = {"server": "http://x", "lang": "en",
                        "summarize_algorithm": "google"}
            self.live = dict(self.cfg)
            self.spoken = None

        def start(self, text, html=""):
            self.spoken = text

    monkeypatch.setattr(sc, "api_history_post",
                        lambda server, payload, timeout=2: posted.append(payload))
    sc.handle_summarize(Reader(), text_fn=lambda: "One. Two. Three.",
                        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
                        api_fn=fake_api)
    assert len(posted) == 1
    assert posted[0]["warning"] == "Google failed, local fallback: HTTP 401"
    assert posted[0]["outcome"] == "fallback-lsa"


def test_hotkey_stamps_raw_when_the_whole_call_dies(monkeypatch):
    import speak_clipboard as sc

    posted = []

    def boom(server, text, lang):
        raise RuntimeError("connection refused")

    class Reader:
        def __init__(self):
            self.cfg = {"server": "http://x", "lang": "en",
                        "summarize_algorithm": "nim"}
            self.live = dict(self.cfg)
            self.spoken = None

        def start(self, text, html=""):
            self.spoken = text

    monkeypatch.setattr(sc, "api_history_post",
                        lambda server, payload, timeout=2: posted.append(payload))
    reader = Reader()
    sc.handle_summarize(reader, text_fn=lambda: "One. Two. Three.",
                        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
                        api_fn=boom)
    # The reader still speaks — a failure degrades, it does not go quiet.
    assert reader.spoken == f"{sc.RAW_NOTICE} One. Two. Three."
    assert posted[0]["outcome"] == "raw"
    assert "connection refused" in posted[0]["warning"]


def test_the_hotkey_unit_tests_cannot_write_the_real_history():
    """A guard on the tests themselves, not on the app.

    `tests/test_hotkey_summarize.py` gives its FakeReader the REAL
    `http://127.0.0.1:7860`, because several of its tests assert that the
    hotkey asks the server instead of summarizing locally. It stubs `api_fn`
    for that — but `api_history_post` was left live, so with the app open
    every run appended fixture rows to the developer's own `history.jsonl`.
    `conftest.preserve_tree` restored them at the end, which is precisely why
    it hid: a run killed part-way skips the restore and the junk latches, the
    same trap CLAUDE.md documents for the word list. Found with 30 fixture
    rows sitting in a 53-row file.
    """
    src = (ROOT / "tests" / "test_hotkey_summarize.py").read_text(encoding="utf-8")
    fixture = src[src.index("def hermetic_clipboard("):src.index("# ── handle_summarize")]
    assert 'monkeypatch.setattr(sc, "api_history_post"' in fixture, (
        "the autouse fixture must neutralise api_history_post, or these "
        "tests post to whatever server is running")


def test_a_clean_hotkey_run_reports_nothing(monkeypatch):
    """A stub with no attributes must not leave the row claiming a failure."""
    import speak_clipboard as sc

    posted = []

    def fake_api(server, text, lang):
        return "SUMMARY."

    class Reader:
        def __init__(self):
            self.cfg = {"server": "http://x", "lang": "en",
                        "summarize_algorithm": "google"}
            self.live = dict(self.cfg)

        def start(self, text, html=""):
            pass

    monkeypatch.setattr(sc, "api_history_post",
                        lambda server, payload, timeout=2: posted.append(payload))
    sc.handle_summarize(Reader(), text_fn=lambda: "One. Two.",
                        summarize_fn=lambda t, **kw: "SHOULD NOT REACH",
                        api_fn=fake_api)
    assert posted[0]["warning"] is None
    assert posted[0]["outcome"] is None
