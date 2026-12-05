# -*- coding: utf-8 -*-
"""Reading speed, measured during playback and read back as a trend.

A history row is written BEFORE the first sound — it has to be, because the
text is the thing being logged and playback may never start at all. So the
listening numbers arrive afterwards, by PATCH, and everything here follows
from that one fact:

  * a patch may touch `playback` and nothing else;
  * a patch never SHRINKS a read, because the page reports at every stopping
    point and those reports can arrive late or out of order;
  * words-per-minute is derived on the server, once, so two callers cannot
    reach two numbers for the same read;
  * a trend is **null with a reason** until there is enough to fit one.

Isolation: every test redirects BOTH `HISTORY_PATH` and `HISTORY_DIR` into
tmp_path (see tests/test_history_split_store.py:3).
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "HISTORY_PATH", tmp_path / "history.jsonl")
    monkeypatch.setattr(app_module, "HISTORY_DIR", tmp_path / "history")
    return tmp_path


@pytest.fixture
def client(store):
    return TestClient(app_module.app)


def _row(client, text="word " * 300):
    return client.post("/api/history", json={
        "origin": "web", "action": "speak", "algorithm": "lsa", "text": text,
    }).json()["id"]


def _play(**kw):
    body = {"speed": 1.75, "heard_seconds": 300.0, "words_heard": 1500,
            "segments_played": 20, "segments_total": 20, "finished": True}
    body.update(kw)
    return {"playback": body}


def _backdate(store, days_apart=1.5, start_days_ago=30):
    """Spread the rows in the file over real days, oldest first.

    A trend needs a span, and every row a test writes lands in the same
    second. Rewritten in place because the store has no way to set a ts.
    """
    path = app_module.HISTORY_PATH
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    base = (datetime.datetime.now(datetime.timezone.utc)
            - datetime.timedelta(days=start_days_ago))
    # read_history is newest-first, so the FILE is oldest-first.
    for i, rec in enumerate(rows):
        rec["ts"] = (base + datetime.timedelta(days=i * days_apart)).isoformat()
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


# ── (a) the patch ────────────────────────────────────────────────────

def test_patch_stores_playback_and_derives_wpm(client):
    rid = _row(client)
    r = client.patch(f"/api/history/{rid}", json=_play())
    assert r.status_code == 200
    pb = r.json()["playback"]
    assert pb["speed"] == 1.75
    assert pb["heard_seconds"] == 300.0
    # 1500 words in 5 minutes. Derived here, never sent by the caller.
    assert pb["wpm"] == 300.0


def test_wpm_is_not_taken_from_the_client(client):
    """A caller can send whatever it likes; the server still does the sum."""
    rid = _row(client)
    body = _play()
    body["playback"]["wpm"] = 9999
    pb = client.patch(f"/api/history/{rid}", json=body).json()["playback"]
    assert pb["wpm"] == 300.0


def test_a_patch_never_shrinks_a_read(client):
    """The page reports on end, Stop, Pause and page-hide.

    Those can arrive late or out of order — a `pagehide` beacon from a tab
    that was already reported on could otherwise erase a longer session.
    """
    rid = _row(client)
    client.patch(f"/api/history/{rid}", json=_play(heard_seconds=300.0, words_heard=1500))
    client.patch(f"/api/history/{rid}", json=_play(heard_seconds=12.0, words_heard=40))
    pb = client.get(f"/api/history/{rid}").json()["playback"]
    assert pb["heard_seconds"] == 300.0
    assert pb["words_heard"] == 1500


def test_a_longer_report_does_replace_a_shorter_one(client):
    rid = _row(client)
    client.patch(f"/api/history/{rid}", json=_play(heard_seconds=30.0, words_heard=100))
    client.patch(f"/api/history/{rid}", json=_play(heard_seconds=300.0, words_heard=1500))
    pb = client.get(f"/api/history/{rid}").json()["playback"]
    assert pb["heard_seconds"] == 300.0


def test_a_patch_touches_nothing_but_playback(client):
    """A history row records what happened. It is written once."""
    rid = _row(client, text="The original words.")
    before = client.get(f"/api/history/{rid}").json()
    client.patch(f"/api/history/{rid}", json=_play())
    after = client.get(f"/api/history/{rid}").json()
    for field in ("text", "ts", "origin", "action", "algorithm", "id",
                  "result_text", "text_len"):
        assert after[field] == before[field], field


def test_patch_404_on_an_unknown_id(client):
    assert client.patch("/api/history/nope", json=_play()).status_code == 404


@pytest.mark.parametrize("bad", [
    {"speed": 0},            # a speed of zero is not a reading
    {"speed": 99},
    {"heard_seconds": -1},
    {"words_heard": -5},
])
def test_patch_refuses_impossible_numbers(client, bad):
    """One absurd row poisons a trend for good; rejecting is cheap."""
    rid = _row(client)
    assert client.patch(f"/api/history/{rid}", json=_play(**bad)).status_code == 422


def test_wpm_floor_under_three_seconds(client):
    """Two words heard for one second measures nothing, and one such row
    drags a daily mean. It is recorded as zero, not as 120 wpm."""
    rid = _row(client)
    pb = client.patch(f"/api/history/{rid}",
                      json=_play(heard_seconds=2.0, words_heard=4)).json()["playback"]
    assert pb["wpm"] == 0.0


# ── (b) the stats endpoint ───────────────────────────────────────────

def test_stats_is_not_swallowed_by_the_by_id_route(client):
    """`/api/history/stats` must be declared BEFORE `/api/history/{id}`.

    FastAPI matches in definition order, so the wrong order turns this into
    a 404 for an entry named "stats".
    """
    r = client.get("/api/history/stats")
    assert r.status_code == 200
    assert "totals" in r.json()


def test_stats_empty_says_so_and_offers_no_trend(client):
    data = client.get("/api/history/stats").json()
    assert data["totals"]["reads"] == 0
    assert data["trend"] is None
    assert data["reason"]


def test_a_row_that_never_played_is_not_a_zero(client):
    """Rows with no playback are absent, not averaged in as nothing."""
    _row(client)
    _row(client)
    assert client.get("/api/history/stats").json()["totals"]["reads"] == 0


def test_short_reads_are_below_the_floor(client):
    rid = _row(client)
    client.patch(f"/api/history/{rid}", json=_play(heard_seconds=8.0, words_heard=40))
    assert client.get("/api/history/stats").json()["totals"]["reads"] == 0


def test_trend_is_null_until_there_is_enough(client, store):
    """Four reads in one afternoon say nothing about how the ear changed."""
    for _ in range(4):
        client.patch(f"/api/history/{_row(client)}", json=_play())
    data = client.get("/api/history/stats").json()
    assert data["totals"]["reads"] == 4
    assert data["trend"] is None
    assert "at least" in data["reason"]


def test_trend_appears_once_there_are_enough_reads_over_enough_days(client, store):
    ids = [_row(client) for _ in range(12)]
    _backdate(store)
    for i, rid in enumerate(ids):
        client.patch(f"/api/history/{rid}",
                     json=_play(speed=round(1.3 + i * 0.04, 2),
                                heard_seconds=300.0,
                                words_heard=int(5 * (250 + i * 6))))
    data = client.get("/api/history/stats?days=90").json()
    assert data["trend"] is not None
    t = data["trend"]
    assert t["wpm_late"] > t["wpm_early"]
    assert t["speed_late"] > t["speed_early"]
    assert t["wpm_per_day"] > 0
    assert data["reason"] == ""


def test_a_falling_trend_is_reported_as_falling(client, store):
    """The fit is not wired to say "better"."""
    ids = [_row(client) for _ in range(12)]
    _backdate(store)
    for i, rid in enumerate(ids):
        client.patch(f"/api/history/{rid}",
                     json=_play(heard_seconds=300.0,
                                words_heard=int(5 * (350 - i * 6))))
    t = client.get("/api/history/stats?days=90").json()["trend"]
    assert t["wpm_late"] < t["wpm_early"]
    assert t["wpm_per_day"] < 0


def test_daily_wpm_is_pooled_not_a_mean_of_means(client, store):
    """A 20-minute read and a 20-second one must not weigh the same.

    600 words in 300 s (120 wpm) and 20 words in 20 s (60 wpm) on one day:
    pooled is 620/320 s = 116.3 wpm, while a mean of the two rates is 90.
    """
    a, b = _row(client), _row(client)
    client.patch(f"/api/history/{a}", json=_play(heard_seconds=300.0, words_heard=600))
    client.patch(f"/api/history/{b}", json=_play(heard_seconds=20.0, words_heard=20))
    daily = client.get("/api/history/stats").json()["daily"]
    assert len(daily) == 1
    assert daily[0]["wpm"] == pytest.approx(116.3, abs=0.2)


def test_reads_come_back_oldest_first(client, store):
    """The chart draws them in order and does no sorting of its own."""
    ids = [_row(client) for _ in range(8)]
    _backdate(store)
    for rid in ids:
        client.patch(f"/api/history/{rid}", json=_play())
    reads = client.get("/api/history/stats?days=90").json()["reads"]
    assert [r["ts"] for r in reads] == sorted(r["ts"] for r in reads)


def test_days_window_excludes_older_rows(client, store):
    ids = [_row(client) for _ in range(8)]
    _backdate(store, days_apart=1.0, start_days_ago=60)
    for rid in ids:
        client.patch(f"/api/history/{rid}", json=_play())
    assert client.get("/api/history/stats?days=365").json()["totals"]["reads"] == 8
    assert client.get("/api/history/stats?days=7").json()["totals"]["reads"] == 0


def test_totals_count_finished_reads(client):
    a, b = _row(client), _row(client)
    client.patch(f"/api/history/{a}", json=_play(finished=True))
    client.patch(f"/api/history/{b}", json=_play(finished=False))
    assert client.get("/api/history/stats").json()["totals"]["finish_rate"] == 0.5


# ── (c) the page measures it ─────────────────────────────────────────

def test_the_listening_clock_is_the_ramp_clock():
    """One clock, not two. `P.rampHeard` already excludes a pause, a
    sentence gap and a wait for synthesis - which is exactly the denominator
    an honest words-per-minute needs."""
    start = HTML.index("function playbackReport() {")
    body = HTML[start:HTML.index("function reportPlayback(", start)]
    assert "heard_seconds: Math.round(P.rampHeard * 10) / 10" in body
    assert "words_heard: P.wordsHeard" in body


def test_words_are_counted_only_when_a_sentence_finishes():
    """A partial sentence is never counted, so the number under-reports and
    never over-reports - and jumping backwards cannot make it fall, which a
    "words up to P.idx" sum would."""
    start = HTML.index("function onSegmentEnded(e) {")
    body = HTML[start:HTML.index("AUD.forEach(el => el.addEventListener", start)]
    assert "P.wordsHeard += segWordCount(P.idx)" in body


def test_every_stopping_point_reports():
    """There is no single moment a read is over: a reader can pause and never
    come back, or close the window."""
    for fn in ("function pausePlayback() {", "function stopPlayback() {"):
        start = HTML.index(fn)
        assert "reportPlayback()" in HTML[start:start + 400], fn
    assert 'document.visibilityState === "hidden") reportPlayback()' in HTML
    assert 'window.addEventListener("pagehide", () => reportPlayback())' in HTML
    # And starting a NEW read must not throw the old one away.
    start = HTML.index("function resetPlayer() {")
    assert "reportPlayback()" in HTML[start:start + 400]


def test_the_report_survives_a_closing_window():
    start = HTML.index("function reportPlayback() {")
    body = HTML[start:HTML.index("/* A read that is paused", start)]
    assert "keepalive: true" in body
    assert 'method: "PATCH"' in body


def test_a_replay_attaches_its_listening_to_nothing():
    """`HIST_PENDING` is consumed by the read that adopts it, so a History
    replay - which posts no row - cannot attach its numbers to whichever row
    happened to be written last."""
    start = HTML.index("async function speakText(text, opts) {")
    body = HTML[start:start + 2500]
    assert "P.histId = HIST_PENDING;" in body
    assert "HIST_PENDING = null;" in body
    assert body.index("postSpeakHistory(histText)") < body.index("P.histId = HIST_PENDING")


def test_every_history_poster_remembers_its_row():
    """Speak posts its own row; Summarize posts the summarize row and only
    then calls speakAll(true), whose inner speak is deliberately silent; a
    replay posts a pointer row. All three go through the one poster, so all
    three can be measured."""
    assert HTML.count("histPostAndRemember(") == 4   # the definition + three callers
    for fn in ("function postSpeakHistory(text) {",
               "function postSummarizeHistory(original, data) {",
               "function postReplayHistory(it, field) {"):
        start = HTML.index(fn)
        assert "histPostAndRemember(" in HTML[start:start + 500]


def test_below_the_floor_the_page_sends_nothing():
    """Same floor as the server, so a click is not a listening session on
    either side."""
    assert "const LISTEN_FLOOR_SECONDS = 10;" in HTML
    start = HTML.index("function reportPlayback() {")
    assert "P.rampHeard < LISTEN_FLOOR_SECONDS) return;" in HTML[start:start + 400]
    assert app_module._LISTEN_FLOOR_SECONDS == 10.0


# ── (d) the panel draws it ───────────────────────────────────────────

def test_one_measure_per_chart_never_two_y_axes():
    """Words-per-minute and a speed multiplier share no scale. Two y-axes on
    one plot would invite a crossing point that means nothing."""
    start = HTML.index("function renderListening(data) {")
    body = HTML[start:HTML.index("async function loadListening()", start)]
    assert body.count("listenChart(") == 2
    assert 'unit: "wpm"' in body
    assert 'unit: "\\u00d7"' in body or "unit: \"×\"" in body


def test_chart_colours_are_defined_for_both_themes():
    """Not a flip of the light pair: re-stepped for the dark surface. Both
    pairs were run through the dataviz validator against this app's own
    surfaces."""
    assert HTML.count("--chart-a:") == 2
    assert HTML.count("--chart-b:") == 2
    assert "--chart-a: #3b5bfd" in HTML and "--chart-b: #16a34a" in HTML
    assert "--chart-a: #6b83ff" in HTML and "--chart-b: #33a865" in HTML


def _listening_js() -> str:
    """The panel's JavaScript, and only that.

    Anchored on `const SVG_NS` rather than the section comment, because the
    stylesheet above carries a comment with the same heading.
    """
    start = HTML.index("const SVG_NS =")
    return HTML[start:HTML.index('if ($("histSearch"))', start)]


def test_the_panel_never_computes_words_per_minute():
    """One definition, in Python, where a test reaches it. A second copy on
    the page would drift and nobody would notice.

    Formatting arithmetic is fine and unavoidable - seconds into "8m", a
    finish rate into a percentage. What must not appear is the metric: the
    page reads `wpm` off the response and never divides words by anything.
    """
    body = _listening_js()
    assert "words_heard /" not in body
    assert "/ (r.heard_seconds" not in body
    assert "r[key]" in body        # wpm and speed are read straight through
    assert "d.wpm" in body


def test_the_panel_builds_its_dom_not_its_html():
    """Dates, ids and counts are server data, and this panel is not an
    innerHTML sink for any of them."""
    body = _listening_js()
    assert "innerHTML" not in body
    assert "textContent" in body


def test_a_flat_series_does_not_divide_by_zero():
    start = HTML.index("function listenChart(title, points, opts) {")
    body = HTML[start:start + 3000]
    assert "if (y1 - y0 < 1e-9)" in body


def test_the_panel_has_a_table_view():
    """Identity and value are never available only as a picture."""
    assert 'sum.textContent = "Show the numbers"' in HTML
    assert '.ltable {' in HTML


def test_the_refusal_reads_like_a_sentence(client, store):
    """A reason a person reads should read like one. It used to say
    "1 measured read(s) over 0 day(s)", which is machine noise."""
    rid = _row(client)
    client.patch(f"/api/history/{rid}", json=_play())
    reason = client.get("/api/history/stats?days=90").json()["reason"]
    assert "(s)" not in reason
    assert reason.startswith("1 measured read on one day.")

    rid2 = _row(client)
    client.patch(f"/api/history/{rid2}", json=_play())
    _backdate(store, days_apart=1.0, start_days_ago=5)
    reason = client.get("/api/history/stats?days=90").json()["reason"]
    assert reason.startswith("2 measured reads over 2 days.")
