# -*- coding: utf-8 -*-
"""Todo-7 wiring: converted markdown feeds histText IDENTICAL to spoken text.

Proves (client, string pins — no behavior change):
  * SAME single accessor getEditorMarkdown() feeds BOTH the histText capture
    and the /api/segments POST body (capture BEFORE fetch, todo-1 order pin).
  * speakAll posts history BEFORE /api/segments, fire-and-forget, exactly once.
  * Summarize path: original = getEditorMarkdown(); over-limit (>50000) shows
    the cut offer and returns BEFORE any history write; malformed summary
    throws BEFORE postSummarizeHistory (catch restores original); success
    writes postSummarizeHistory(original, data) then setEditorMarkdown(summary)
    (<p>-wrapped esc paragraphs via ed().setContent) then speakAll(true), so
    the re-submit IS the spoken summary.
  * Client historyCard renders the full entry text (no client truncation).

Proves (server, live TestClient on an isolated HISTORY_PATH — read-only pins,
no store/endpoint change):
  * Native-markdown fixture: history entry text byte-equal to submitted text.
  * Semantic-equality canonicalization contract (trailing-whitespace +
    link-flavor) on representative pairs.
  * List-view 500-char truncation vs full GET{id} unchanged
    (app.py _HISTORY_TRUNCATE=500, _history_list_item vs _history_full).
  * Over-limit /api/summarize (>50000 chars) still 422s.

Ownership: histText + summarize write-back + history POST wiring ONLY.
Keyboard/jumpTo/transport/focus/aria/dual-player belong to todo-6 — untouched.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

# Natively-typed markdown fixture: must round-trip byte-identical.
NATIVE_FIXTURE = (
    "# Reader history\n"
    "\n"
    "Hello **world**, see [docs](https://example.com).\n"
    "\n"
    "- one\n"
    "- two\n"
)


def _speakall_body() -> str:
    start = HTML.index("async function speakAll(skipHistory = false) {")
    end = HTML.index('async function apiErr(res) {', start)
    return HTML[start:end]


def _summarize_body() -> str:
    start = HTML.index("async function summarizeAndSpeak(cutOk) {")
    end = HTML.index('/* ---------------- history (T6)', start)
    return HTML[start:end]


def _historycard_body() -> str:
    start = HTML.index("function historyCard(it) {")
    end = HTML.index("function renderHistory(items) {", start)
    return HTML[start:end]


def canon(md: str) -> str:
    """Semantic-equality canonicalization (todo-7 contract).

    Both submit-edge converters (PM-primary + DOM-bridge fallback) emit the
    same flavors, but an editor round-trip may still differ cosmetically:
      * trailing whitespace per line ([ \\t]+\\n -> \\n, ends trimmed),
      * link flavor: `[text](http...)` vs bare `text` (non-http degrades to
        text-only on both lanes) vs autolink `<http...>` vs bare URL.
    Canonicalize all of those to the visible text before comparing.
    """
    s = re.sub(r"[ \t]+\n", "\n", str(md))
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)  # [t](u) -> t
    s = re.sub(r"<(https?://[^>]+)>", r"\1", s)      # <u> -> u
    return s


# ── (a) single accessor feeds BOTH histText and POST body ──────────────

def test_single_accessor_feeds_histtext_and_post():
    body = _speakall_body()
    assert "const histText = getEditorMarkdown();" in body
    # B1 fix: first window carries voice via segBody (same $("voice")
    # selector the window re-POSTs use).
    assert "JSON.stringify(segBody)" in body
    assert "segBody.voice" in body


def test_histtext_captured_before_segments_fetch():
    body = _speakall_body()
    assert (body.index("const histText = getEditorMarkdown();")
            < body.index('fetch("/api/segments"'))


def test_history_post_logs_same_value_before_segments():
    body = _speakall_body()
    # Moved into speakText() when History gained replay; same invariant.
    assert ("if (logHistory && histText && histText.trim()) "
            "postSpeakHistory(histText);") in body
    assert (body.index("postSpeakHistory(histText)")
            < body.index('fetch("/api/segments"'))


def test_speakall_posts_history_exactly_once():
    body = _speakall_body()
    assert body.count("postSpeakHistory(") == 1
    assert "postSummarizeHistory" not in body


def test_history_post_fire_and_forget_with_hint():
    assert 'fetch("/api/history", {' in HTML
    assert "History unavailable: " in HTML


# ── (b) summarize write-back + repaints ────────────────────────────────

def test_summarize_reads_single_accessor():
    body = _summarize_body()
    assert "const original = getEditorMarkdown();" in body


def test_summarize_history_then_writeback_then_respeak_order():
    body = _summarize_body()
    i_hist = body.index("postSummarizeHistory(original, data);")
    i_write = body.index("setEditorMarkdown(data.summary);")
    i_speak = body.index("await speakAll(true);")
    assert i_hist < i_write < i_speak
    # re-submit reads the editor (now holding the summary) via the SAME
    # accessor, so the spoken text IS the summary: source-order pin.
    speak = _speakall_body()
    assert "const histText = getEditorMarkdown();" in speak


def test_summarize_writeback_p_wrapped_esc_setcontent():
    # Pinned editor-API call (recorded in evidence):
    #   ed().setContent(html)
    # with html = paras.map(para => "<p>" + esc(para) + "</p>").join("")
    assert '"<p>" + esc(para) + "</p>"' in HTML
    assert "ed().setContent(html);" in HTML
    assert "setEditorMarkdown(data.summary);" in _summarize_body()


def test_summarize_catch_restores_original():
    body = _summarize_body()
    assert "setEditorMarkdown(original);" in body
    assert '"Failed: " + e.message' in body


def test_malformed_summary_writes_no_history():
    # Guard sits BEFORE postSummarizeHistory: a non-string summary throws,
    # the catch restores `original`, and nothing reaches history.
    body = _summarize_body()
    i_guard = body.index('typeof data.summary !== "string"')
    i_hist = body.index("postSummarizeHistory(original, data);")
    assert i_guard < i_hist
    assert "bad summary response" in body


def test_overlimit_cut_offer_returns_before_any_history_write():
    body = _summarize_body()
    assert "if (original.length > 50000 && !cutOk) {" in body
    assert "askCutInstead(original.length);" in body
    assert "Summarize the first 50000 characters" in HTML
    # The cut-offer return precedes every history write on this path.
    assert (body.index("askCutInstead(original.length);")
            < body.index("postSummarizeHistory(original, data);"))


# ── (c) client renders full text (no client truncation) ────────────────

def test_historycard_renders_full_original_text():
    """The card never cuts a text itself.

    It now renders the server's preview and, when the server says the entry
    is longer, fetches the rest on first open. So the ban on client-side
    cutting still holds - the card just hands the job to histDetails.
    """
    body = _historycard_body()
    assert 'histDetails("Original", it, "text", it.text_len)' in body
    for snippet in ("slice(", "substring(", "substr(", "..."):
        assert snippet not in body, f"historyCard must not truncate ({snippet})"


def test_historycard_offers_replay_without_logging():
    """A replay must never write a new history entry."""
    assert "async function histPlay(it, field, what) {" in HTML
    start = HTML.index("async function histPlay(")
    body = HTML[start:HTML.index("function histPlayButton(")]
    assert "history: false" in body, "histPlay must pass history:false"
    assert "postSpeakHistory" not in body


def test_full_text_is_fetched_not_shipped():
    """The list ships a preview; the full text comes from GET /api/history/id."""
    assert 'fetch("/api/history/" + encodeURIComponent(id))' in HTML
    assert "it.text_len" in HTML and "it.result_len" in HTML


# ── (d) server pins (read-only; store/endpoints unchanged) ─────────────

def _isolated_client(tmp_path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    # The bodies live in their own directory now: redirect it too, or these
    # tests write sidecars into the real history/ folder.
    monkeypatch.setattr(app_module, "HISTORY_DIR", tmp_path / "history")
    return TestClient(app_module.app)


def test_native_fixture_byte_equal_in_history(tmp_path, monkeypatch):
    client = _isolated_client(tmp_path, monkeypatch)
    created = client.post("/api/history", json={
        "origin": "web", "action": "speak", "algorithm": "lsa",
        "text": NATIVE_FIXTURE,
    }).json()
    assert created["text"] == NATIVE_FIXTURE  # byte-equality, native fixture
    full = client.get(f"/api/history/{created['id']}").json()
    assert full["text"] == NATIVE_FIXTURE


def test_canon_semantic_equality_contract():
    # Trailing-whitespace variants canonicalize equal.
    assert canon("hello   \nworld\t \n") == canon("hello\nworld")
    # Link-flavor variants canonicalize equal (PM vs bridge vs typed):
    # a bare/autolinked URL round-trips through the Link mark as [url](url).
    assert (canon("see [https://example.com](https://example.com) ok")
            == canon("see https://example.com ok")
            == canon("see <https://example.com> ok"))
    # A titled link canonicalizes to its visible text on every lane.
    assert canon("see [docs](https://example.com) ok") == "see docs ok"
    # canon is idempotent: the property semantic comparison relies on.
    assert canon(canon(NATIVE_FIXTURE)) == canon(NATIVE_FIXTURE)


def test_list_truncates_500_vs_get_full_unchanged(tmp_path, monkeypatch):
    import app as app_module

    assert app_module._HISTORY_TRUNCATE == 500  # server pin, unchanged
    client = _isolated_client(tmp_path, monkeypatch)
    long_text = "x" * 2000
    long_result = "y" * 2000
    created = client.post("/api/history", json={
        "origin": "web", "action": "summarize", "algorithm": "lsa",
        "text": long_text, "result_text": long_result,
    }).json()
    listed = client.get("/api/history").json()["items"][0]
    assert len(listed["text"]) <= 500
    assert len(listed["result_text"]) <= 500
    full = client.get(f"/api/history/{created['id']}").json()
    assert full["text"] == long_text
    assert full["result_text"] == long_result


def test_summarize_overlimit_still_422(tmp_path, monkeypatch):
    client = _isolated_client(tmp_path, monkeypatch)
    r = client.post("/api/summarize", json={"text": "z" * 50001, "lang": "en"})
    assert r.status_code == 422
    # ... and nothing was written to history by the refusal.
    assert client.get("/api/history").json()["items"] == []


def test_history_response_shape_unchanged(tmp_path, monkeypatch):
    client = _isolated_client(tmp_path, monkeypatch)
    body = client.post("/api/history", json={
        "origin": "web", "action": "speak", "algorithm": "lsa",
        "text": NATIVE_FIXTURE,
    }).json()
    for key in ("id", "ts", "origin", "action", "algorithm",
                "text", "result_text", "prompt_slot", "model"):
        assert key in body, f"history shape changed: missing {key}"
