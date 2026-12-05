# -*- coding: utf-8 -*-
"""The reading card's text size and width, and the test card that proves them.

Three numbers now describe the card: `overlay_rows`, `overlay_font_size` and
`overlay_width`. Two of them are new, and the point of the change is that a
reader can see the card before pressing a hotkey - so every lane that carries
a row count has to carry the other two, or the settings screen would be
offering a size the reading card ignores.

The lanes, and what each is pinned for here:

| lane | why it is in this file |
|---|---|
| `overlay.clamp_size` / `clamp_width` | an old settings file is not an instruction |
| `overlay.CARD.show` | the numbers must survive the queue, coerced |
| `app.Settings` | the bounds are the same bounds, not nearly |
| `speak_clipboard` | the hotkey lane is the one that really draws it |
| `POST /api/overlay/test` | it must never be able to break the server |
"""

from __future__ import annotations

import json
import queue
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
import overlay
import speak_clipboard

try:
    import tkinter  # noqa: F401
    _HAS_TK = True
except Exception:                             # pragma: no cover - build guard
    _HAS_TK = False

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")


# --- the clamps ------------------------------------------------------------

@pytest.mark.parametrize("asked, want", [
    (13, 13), (9, 9), (28, 28),
    (8, overlay.SIZE_MIN), (0, overlay.SIZE_MIN), (-40, overlay.SIZE_MIN),
    (29, overlay.SIZE_MAX), (400, overlay.SIZE_MAX),
    ("14", 14), ("", overlay.SIZE), (None, overlay.SIZE),
    ("huge", overlay.SIZE), (17.8, 17),
])
def test_clamp_size_holds_the_range_and_never_raises(asked, want):
    """Same stance as `clamp_rows`: a bad value is a typo, never a crash.

    It is fed straight off `clipboard.json`, which the reader may have edited
    by hand, and a card is not worth a traceback on the reading thread.
    """
    assert overlay.clamp_size(asked) == want


@pytest.mark.parametrize("asked, want", [
    (760, 760), (400, 400), (1600, 1600),
    (399, overlay.WIDTH_MIN), (1, overlay.WIDTH_MIN), (-9, overlay.WIDTH_MIN),
    (1601, overlay.WIDTH_MAX), (99999, overlay.WIDTH_MAX),
    ("900", 900), ("", overlay.WIDTH), (None, overlay.WIDTH),
    ({}, overlay.WIDTH),
])
def test_clamp_width_holds_the_range_and_never_raises(asked, want):
    assert overlay.clamp_width(asked) == want


def test_the_defaults_are_inside_their_own_bounds():
    """A default outside its clamp would be a card nobody can ask for."""
    assert overlay.SIZE_MIN <= overlay.SIZE <= overlay.SIZE_MAX
    assert overlay.WIDTH_MIN <= overlay.WIDTH <= overlay.WIDTH_MAX
    assert overlay.ROWS_MIN <= overlay.ROWS <= overlay.ROWS_MAX


# --- the height arithmetic -------------------------------------------------

def test_card_height_is_the_chrome_plus_the_rows():
    """Written out longhand once, so the formula has a second reader."""
    got = overlay.card_height(3, 17, 11)
    want = (overlay.PAD_TOP + 11 + overlay.HEAD_GAP
            + 3 * (17 + overlay.GAP)
            + overlay.BAR_GAP + overlay.BAR_H + overlay.PAD_BOTTOM)
    assert got == want


def test_card_height_grows_by_exactly_one_row_pitch():
    """One more row costs one line plus one gap, and nothing else.

    The preview draws a box `rows * (line + GAP)` tall and the card sizes its
    Text widget the same way. If the height ever stopped being linear in the
    row count, the two would part company at some row count and agree at
    others - the worst kind of disagreement to find.
    """
    a = overlay.card_height(3, 21, 15)
    b = overlay.card_height(4, 21, 15)
    assert b - a == 21 + overlay.GAP


def test_card_height_clamps_the_row_count_like_everything_else():
    assert overlay.card_height(0, 17, 11) == overlay.card_height(1, 17, 11)
    assert overlay.card_height(900, 17, 11) == overlay.card_height(20, 17, 11)


# --- the queue door --------------------------------------------------------

class _Spy(overlay.Overlay):
    """An Overlay whose thread is never started, so the queue can be read.

    `_ensure()` is the only thing that opens a window, and a test that opened
    one would need a display. Everything this file cares about happens before
    it - the coercion in `_post` - so it is the one method replaced.
    """

    def _ensure(self) -> None:
        self._thread = object()          # "already running", nothing started


def _show_payload(**kw):
    o = _Spy()
    o._dead = False
    o.show(["one", "two"], **kw)
    verb, payload = o._q.get_nowait()
    assert verb == "show"
    return payload


def test_show_defaults_to_the_cards_own_size_and_width():
    """Every older caller still works, and that is what the defaults buy.

    `Reader._card()` passes all four today, but tests all over this suite stub
    `show` with three arguments, and the summarize lane's card is built from
    whatever settings dict it was handed.
    """
    _seg, _hl, _sp, rows, rich, size, width = _show_payload()
    assert (rows, rich, size, width) == (overlay.ROWS, False,
                                         overlay.SIZE, overlay.WIDTH)


def test_show_carries_the_two_new_numbers_through_the_queue():
    payload = _show_payload(rows=5, size=20, width=1200)
    assert payload[3] == 5
    assert payload[5] == 20
    assert payload[6] == 1200


def test_show_coerces_a_bad_size_inside_the_guard_not_on_the_caller():
    """A bad value must die in `_post`, never on the reading thread.

    This is the rule the speed argument already follows, and it is why the
    coercion lives inside `_post`'s try/except rather than in `show()`.
    """
    payload = _show_payload(size=999, width=3)
    assert payload[5] == overlay.SIZE_MAX
    assert payload[6] == overlay.WIDTH_MIN


def test_a_size_that_cannot_be_read_falls_back_instead_of_killing_the_card():
    """A junk size is a typo, not a broken card.

    `clamp_size` answers with the default rather than raising, so unlike the
    unindexable segments the `_post` guard exists for, this one costs the
    reader nothing at all - the card comes up at 13 pt and the read carries
    on. The guard is still what makes that true, which is why the card is
    checked for being alive afterwards and not just for the numbers.
    """
    o = _Spy()
    o._dead = False
    o.show(["one"], size=object(), width=object())
    assert o._dead is False
    payload = o._q.get_nowait()[1]
    assert payload[5] == overlay.SIZE
    assert payload[6] == overlay.WIDTH


# --- the settings model ----------------------------------------------------

def test_the_server_bounds_are_the_cards_bounds():
    """Repeated numbers, compared.

    `Settings` repeats them so a bad POST is a 422 with a sentence rather than
    a silently clamped value - but two copies that can drift are exactly what
    this file exists to stop.
    """
    f = app.Settings.model_fields
    size = {m.__class__.__name__: m for m in f["overlay_font_size"].metadata}
    width = {m.__class__.__name__: m for m in f["overlay_width"].metadata}
    assert size["Ge"].ge == overlay.SIZE_MIN
    assert size["Le"].le == overlay.SIZE_MAX
    assert width["Ge"].ge == overlay.WIDTH_MIN
    assert width["Le"].le == overlay.WIDTH_MAX
    assert f["overlay_font_size"].default == overlay.SIZE
    assert f["overlay_width"].default == overlay.WIDTH


def test_the_two_settings_ride_every_shared_save():
    """SHARED_KEYS is what puts a setting on the wire at all.

    A field in the model but not in this tuple is a setting the reader can
    change and the hotkey lane never hears about - which is the whole failure
    this feature is fixing, one level down.
    """
    assert "overlay_font_size" in app.SHARED_KEYS
    assert "overlay_width" in app.SHARED_KEYS


def test_the_defaults_dict_matches_the_model():
    assert app.SETTINGS_DEFAULTS["overlay_font_size"] == overlay.SIZE
    assert app.SETTINGS_DEFAULTS["overlay_width"] == overlay.WIDTH


@pytest.mark.parametrize("key, bad", [
    ("overlay_font_size", 8), ("overlay_font_size", 29),
    ("overlay_width", 399), ("overlay_width", 1601),
])
def test_a_value_outside_the_range_is_refused_not_clamped(key, bad):
    """422, with a sentence. A silently clamped save is a lie on the screen:
    the box would keep showing the number the reader typed."""
    body = dict(app.SETTINGS_DEFAULTS)
    body[key] = bad
    with pytest.raises(Exception):
        app.Settings(**body)


# --- the hotkey lane -------------------------------------------------------

def _cfg(monkeypatch, tmp_path, raw: dict) -> dict:
    """`load_config()` against a throwaway file.

    It reads `CONFIG_PATH` and, when that file is missing, WRITES the defaults
    to it. The first rule in CLAUDE.md is that nothing but the app writes the
    user's `clipboard.json`, so the path is redirected rather than the file
    being saved and put back.
    """
    f = tmp_path / "clipboard.json"
    f.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(speak_clipboard, "CONFIG_PATH", f)
    return speak_clipboard.load_config()


def test_load_config_clamps_both_new_numbers(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path,
               {"overlay_font_size": 900, "overlay_width": 2})
    assert cfg["overlay_font_size"] == overlay.SIZE_MAX
    assert cfg["overlay_width"] == overlay.WIDTH_MIN


def test_load_config_fills_them_in_for_an_older_settings_file(monkeypatch,
                                                              tmp_path):
    """A `clipboard.json` written before this feature still builds a card."""
    cfg = _cfg(monkeypatch, tmp_path, {})
    assert cfg["overlay_font_size"] == overlay.SIZE
    assert cfg["overlay_width"] == overlay.WIDTH


def test_the_defaults_dict_of_the_hotkey_lane_agrees_with_the_card():
    d = speak_clipboard.DEFAULTS
    assert d["overlay_font_size"] == overlay.SIZE
    assert d["overlay_width"] == overlay.WIDTH


def test_the_reader_hands_the_card_the_size_it_was_configured_with():
    """The one line that makes the setting real.

    `Reader._open_card()` is where the three numbers meet the window. A grep for
    the setting name would pass with the value read and then dropped, so the
    card is stubbed and the call is read.
    """
    seen = {}

    class _Card:
        def show(self, segments, **kw):
            seen.update(kw)

        def at(self, *a):
            pass

        def hide(self):
            pass

    r = speak_clipboard.Reader.__new__(speak_clipboard.Reader)
    r.live = {"overlay_enabled": True, "overlay_rich": False,
              "overlay_rows": 7, "overlay_font_size": 22,
              "overlay_width": 1000, "word_highlight": True, "speed": 1.8}
    old = overlay.CARD
    overlay.CARD = _Card()
    try:
        r._open_card(["a sentence", "another one"], [])
    finally:
        overlay.CARD = old
    assert seen["rows"] == 7
    assert seen["size"] == 22
    assert seen["width"] == 1000


# --- the test card ---------------------------------------------------------

def _client():
    return TestClient(app.app)


def test_the_test_card_asks_the_card_for_exactly_what_was_posted(monkeypatch):
    seen = {}

    class _Card:
        def show(self, segments, **kw):
            seen["segments"] = list(segments)
            seen.update(kw)

        def at(self, seg, frac):
            seen["at"] = (seg, frac)

        def hide(self):
            seen["hidden"] = True

    monkeypatch.setattr(overlay, "CARD", _Card())
    monkeypatch.delenv("SUPERTONIC_NO_OVERLAY", raising=False)
    r = _client().post("/api/overlay/test",
                       json={"rows": 6, "size": 18, "width": 900, "rich": True})
    assert r.status_code == 200, r.text
    assert r.json()["shown"] is True
    assert seen["rows"] == 6
    assert seen["size"] == 18
    assert seen["width"] == 900
    assert seen["rich"] is True
    # A tinted sentence and a red word, or the sample shows neither of the two
    # things the card does while it reads.
    assert seen["at"][0] == 1
    assert seen["segments"] == app.OVERLAY_SAMPLE


def test_the_test_card_refuses_a_size_outside_the_range(monkeypatch):
    monkeypatch.setattr(overlay, "CARD", object())      # must never be touched
    for body in ({"size": 99}, {"width": 5}, {"rows": 0}):
        r = _client().post("/api/overlay/test", json=body)
        assert r.status_code == 422, (body, r.status_code)


def test_the_test_card_says_nothing_happened_when_the_card_is_switched_off(
        monkeypatch):
    """`SUPERTONIC_NO_OVERLAY=1` is an off switch, and off is not a failure.

    Reporting success for a window that was never drawn would send the reader
    looking at their screen for something that cannot appear.
    """
    monkeypatch.setenv("SUPERTONIC_NO_OVERLAY", "1")
    r = _client().post("/api/overlay/test", json={})
    assert r.status_code == 200
    assert r.json()["shown"] is False
    assert "SUPERTONIC_NO_OVERLAY" in r.json()["reason"]


def test_a_second_press_replaces_the_first_timer(monkeypatch):
    """Two presses must not leave the first timer to hide the second card.

    The hide is on a wall clock, so without the cancel a reader who pressed
    twice would watch the new card vanish a moment after it opened - and read
    that as the card being broken.
    """
    class _Card:
        def show(self, *a, **k):
            pass

        def at(self, *a):
            pass

        def hide(self):
            pass

    monkeypatch.setattr(overlay, "CARD", _Card())
    monkeypatch.delenv("SUPERTONIC_NO_OVERLAY", raising=False)
    c = _client()
    c.post("/api/overlay/test", json={})
    first = app._overlay_test_timer
    c.post("/api/overlay/test", json={})
    second = app._overlay_test_timer
    assert first is not second
    assert not first.is_alive() or first.finished.is_set()
    second.cancel()


# --- the page --------------------------------------------------------------

def test_the_life_size_sample_shows_a_red_word_that_cannot_scroll_away():
    """The red word is half of what the sample is for.

    A card can be 400 px wide and the settings column is narrower than the
    sample at every width, so the sample scrolls sideways. A cursor placed in
    the middle of the sentence would be off the right edge on exactly the
    narrow cards a reader is checking.
    """
    assert "if (j === 1) {" in PAGE


def test_the_samples_top_line_is_the_one_the_card_really_writes():
    """`head_line()` is the card's; the preview must not invent a caption.

    It is the one row of the sample whose text the card decides entirely, so
    it is the one row where a difference is a plain mistake rather than a
    stand-in for whatever is being read.
    """
    assert overlay.head_line(1.0) == "Reading  ·  1x"
    assert '"Reading  \u00b7  1x"' in PAGE


def test_the_page_offers_both_numbers_and_the_test_button():
    for el in ('id="overlayFontSize"', 'id="overlayWidth"',
               'id="overlayTestBtn"', 'id="overlayTestHint"'):
        assert el in PAGE, el


def test_the_page_saves_both_numbers():
    """Counted, not grepped. There are TWO settings POSTs on this page and a
    key added to one of them only is a setting that saves from one screen and
    not the other."""
    assert PAGE.count("overlay_font_size: overlayNumValue(") == 2
    assert PAGE.count("overlay_width: overlayNumValue(") == 2


def test_the_page_loads_both_numbers():
    assert "st.overlay_font_size" in PAGE
    assert "st.overlay_width" in PAGE


def test_the_number_boxes_carry_the_real_bounds():
    """The HTML bounds and the server's, compared.

    A number box whose max is wider than the server's is a box that lets a
    reader type a value the save then refuses - and one 422 drops every other
    setting in the same POST.
    """
    assert ('min="%d" max="%d"' % (overlay.SIZE_MIN, overlay.SIZE_MAX)) in PAGE
    assert ('min="%d" max="%d"' % (overlay.WIDTH_MIN, overlay.WIDTH_MAX)) in PAGE


# --- the measurement the preview trusts ------------------------------------

class _MetricSpy(overlay.Overlay):
    """An Overlay whose "thread" answers the metrics verb by hand.

    `metrics()` blocks on a reply, so a test that only stubbed `_ensure` would
    sit out the whole timeout. This one drains the queue itself and runs the
    real `_Card._metrics` against a stand-in that owns nothing but a scale.
    """

    def __init__(self, k=1.0, broken=False):
        super().__init__()
        self._dead = False
        self.k = k
        self.broken = broken

    def _ensure(self) -> None:
        self._thread = object()

    def _answer(self):
        verb, payload = self._q.get_nowait()
        assert verb == "metrics"
        sizes, box = payload
        if self.broken:
            box.put_nowait({})
            return
        overlay._Card._metrics(self, sizes, box)


def _metrics(spy, sizes):
    import threading as _t
    out = {}

    def run():
        out["v"] = spy.metrics(sizes, timeout=4.0)

    t = _t.Thread(target=run)
    t.start()
    # the queue is filled by `metrics()` before it waits, so a short spin is
    # enough - and a spin beats a sleep, which would make this test slow on
    # purpose for no reason.
    for _ in range(4000):
        try:
            spy._answer()
            break
        except queue.Empty:
            pass
    t.join(5)
    return out.get("v")


@pytest.fixture
def tk_root():
    """A withdrawn Tk root, so `tkfont.Font` has somewhere to live.

    `_Card._metrics` measures a real font, and a font needs a root. The root
    is `withdraw()`n before anything else happens, so this opens no window -
    the same stance `_Card.__init__` itself takes, and the reason a card can
    answer a measurement without showing a pixel.

    Skipped rather than failed where there is no display: this whole file is
    about a window, and a machine that cannot make one has nothing to say
    about it.
    """
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
    except Exception as e:                    # pragma: no cover - display guard
        pytest.skip("no display for Tk: %s" % e)
    try:
        yield root
    finally:
        try:
            root.destroy()
        except Exception:
            pass


@pytest.mark.skipif(not _HAS_TK, reason="no tkinter on this machine")
def test_the_card_answers_a_row_height_for_every_size_it_allows(tk_root):
    """The preview asks for the whole range, so the whole range must answer.

    A gap in the middle is the worst shape this could take: the preview would
    silently fall back for one size and be exact for its neighbours, so the
    card would appear to jump when the reader nudged the slider past it.
    """
    spy = _MetricSpy()
    got = _metrics(spy, range(overlay.SIZE_MIN, overlay.SIZE_MAX + 1))
    for n in range(overlay.SIZE_MIN, overlay.SIZE_MAX + 1):
        assert str(n) in got, n
        assert got[str(n)] > 0
    assert got["head"] > 0
    assert got["scale"] > 0


@pytest.mark.skipif(not _HAS_TK, reason="no tkinter on this machine")
def test_a_bigger_size_is_never_a_shorter_row(tk_root):
    """Not a tautology: the whole preview rests on it.

    `card_height()` is linear in the row pitch, so a size that measured
    shorter than the one below it would draw a card that shrank as the text
    grew - and a reader would rightly stop believing the picture.
    """
    spy = _MetricSpy()
    got = _metrics(spy, range(overlay.SIZE_MIN, overlay.SIZE_MAX + 1))
    heights = [got[str(n)]
               for n in range(overlay.SIZE_MIN, overlay.SIZE_MAX + 1)]
    assert heights == sorted(heights)


@pytest.mark.skipif(not _HAS_TK, reason="no tkinter on this machine")
def test_the_answer_is_in_design_pixels_not_real_ones(tk_root):
    """A 150% display must not report a card half again too tall.

    `WIDTH`, `card_height()` and the page all work in design pixels, and a CSS
    pixel is one too. Handing back Tk's real pixels would make the preview
    correct at 100% and wrong everywhere else - the kind of fault that only
    shows up on somebody else's PC.
    """
    one = _metrics(_MetricSpy(k=1.0), [13])
    one_and_a_half = _metrics(_MetricSpy(k=1.5), [13])
    assert one["13"] == pytest.approx(one_and_a_half["13"] * 1.5)
    assert one_and_a_half["scale"] == 1.5


def test_a_card_that_cannot_measure_answers_nothing_and_stays_alive():
    """An empty answer means "measure it yourself", not "the card is broken".

    `_dead` is what stops a card being retried on every poll of a read. A
    measurement that did not come back says nothing about whether a card can
    be drawn, so it must not set it - the reader would lose the card itself
    over a question the settings screen asked.
    """
    spy = _MetricSpy(broken=True)
    assert _metrics(spy, [13]) == {}
    assert spy._dead is False


def test_a_dead_card_is_not_asked_at_all():
    o = overlay.Overlay()
    o._dead = True
    assert o.metrics([13]) == {}


def test_metrics_clamps_what_it_is_asked_for():
    """The range comes off the wire, and an unbounded one would be a font per
    value. It is the same clamp everything else uses."""
    spy = _MetricSpy()
    spy._ensure()
    spy._q.put(("metrics", ([1, 999], queue.Queue(maxsize=1))))
    spy._q.get_nowait()                       # drop it; the clamp is in metrics()
    import threading as _t
    out = {}
    t = _t.Thread(target=lambda: out.update(v=spy.metrics([1, 999, 13])))
    t.start()
    for _ in range(4000):
        try:
            verb, (sizes, box) = spy._q.get_nowait()
            box.put_nowait({str(n): 1.0 for n in sizes})
            break
        except queue.Empty:
            pass
    t.join(5)
    assert sorted(out["v"]) == sorted(
        {str(overlay.SIZE_MIN), str(overlay.SIZE_MAX), "13"})


@pytest.fixture
def card():
    """A real `_Card`, built and destroyed, with nothing on screen.

    It makes its OWN Tk root - withdrawn in `__init__`, and `_show` is never
    called - so it must not be handed the `tk_root` fixture as well. Two roots
    in one interpreter is not the arrangement this class is written for, and
    the widget defaults measured under the second one are not the card's.
    """
    try:
        c = overlay._Card(queue.Queue())
    except Exception as e:                    # pragma: no cover - display guard
        pytest.skip("no display for Tk: %s" % e)
    try:
        yield c
    finally:
        try:
            c.root.destroy()
        except Exception:
            pass


@pytest.mark.skipif(not _HAS_TK, reason="no tkinter on this machine")
def test_the_formula_is_the_real_widget_stack(card):
    """`card_height()` against the card Tk actually builds, at 16 sizes.

    This is the test the whole preview rests on. Everything else compares one
    arithmetic with another; this one compares the arithmetic with the window,
    by building the real `_Card` and asking Tk how tall it came out.

    It found six pixels. A `tk.Label` defaults to a 2-pixel border and 1 pixel
    of padding, so the meta line was `linespace + 6` - and those are REAL
    pixels, which Tk does not scale, so they were a different fraction of the
    card on every display. `bd=0, padx=0, pady=0` removed them; without that
    the preview would have been six pixels short here and four at 150%.

    A `_Card` is built and destroyed. It shows nothing: the root is withdrawn
    in `__init__` and `_show` is never called.
    """
    c = card
    for size in (overlay.SIZE_MIN, 13, 20, overlay.SIZE_MAX):
        for rows in (1, 3, 5, overlay.ROWS_MAX):
            c._set_size(size)
            c._set_rows(rows)
            c.root.update_idletasks()
            real = c.root.winfo_reqheight()
            want = overlay.card_height(
                rows,
                c.font.metrics("linespace") / c.k,
                c.headfont.metrics("linespace") / c.k) * c.k
            assert abs(real - want) < 0.5, (size, rows, real, want)


@pytest.mark.skipif(not _HAS_TK, reason="no tkinter on this machine")
def test_the_meta_line_carries_no_chrome_of_its_own(card):
    """The six pixels, named so they cannot come back.

    A later edit that drops `bd=0` from that Label would put them back, and
    the only symptom would be a preview quietly six pixels out - which is
    precisely the kind of fault nobody ever tracks down.
    """
    card.root.update_idletasks()
    assert card.head.winfo_reqheight() == card.headfont.metrics("linespace")


@pytest.mark.skipif(not _HAS_TK, reason="no tkinter on this machine")
def test_the_card_is_exactly_as_wide_as_it_was_asked_to_be(card):
    """`_place()` uses `self.width`, so the number on the slider is the width.

    Measured on screen too: a 760 px card came back 760 px wide. This is the
    part of the preview that needs no font at all, and it is checked here so
    the width cannot quietly go back to the old constant.
    """
    for asked in (overlay.WIDTH_MIN, 760, overlay.WIDTH_MAX):
        card.width = overlay.clamp_width(asked)
        card.root.deiconify()
        w, _h = card._place()
        assert w == card.px(asked)


# --- the endpoint the page calls -------------------------------------------

def test_the_metrics_endpoint_serves_the_cards_own_numbers(monkeypatch):
    monkeypatch.setattr(app, "_overlay_metrics_cache", {})

    class _Card:
        def metrics(self, sizes, timeout=4.0):
            return {str(n): 10.0 + n for n in sizes} | {"head": 13.0,
                                                        "scale": 1.0}

    monkeypatch.setattr(overlay, "CARD", _Card())
    j = _client().get("/api/overlay/metrics").json()
    assert j["source"] == "card"
    assert j["head"] == 13.0
    assert j["scale"] == 1.0
    assert j["line"][str(overlay.SIZE)] == 10.0 + overlay.SIZE
    # head and scale are NOT rows, and a row map with them in it would make
    # the page draw a card `head` pixels tall at some size.
    assert "head" not in j["line"]
    assert "scale" not in j["line"]


def test_a_card_that_cannot_measure_is_a_200_with_an_empty_map(monkeypatch):
    """Nothing is broken: the page measures for itself, as it did before.

    A 500 here would put an error on a settings screen over a preview that
    still draws perfectly well.
    """
    monkeypatch.setattr(app, "_overlay_metrics_cache", {})

    class _Card:
        def metrics(self, sizes, timeout=4.0):
            return {}

    monkeypatch.setattr(overlay, "CARD", _Card())
    r = _client().get("/api/overlay/metrics")
    assert r.status_code == 200
    assert r.json()["line"] == {}
    assert r.json()["source"] == "none"


def test_an_empty_answer_is_never_cached(monkeypatch):
    """A card asked too early must not be the answer for the whole run.

    The Tk thread can be slow to start, and a timeout on the first request is
    exactly when a reader has just opened the settings screen. Caching that
    would make the preview fall back for ever on a machine where it works.
    """
    monkeypatch.setattr(app, "_overlay_metrics_cache", {})
    calls = []

    class _Card:
        def metrics(self, sizes, timeout=4.0):
            calls.append(1)
            return {} if len(calls) == 1 else {"13": 23.0, "head": 13.0,
                                               "scale": 1.0}

    monkeypatch.setattr(overlay, "CARD", _Card())
    c = _client()
    assert c.get("/api/overlay/metrics").json()["source"] == "none"
    assert c.get("/api/overlay/metrics").json()["source"] == "card"
    # and the good one IS cached - the settings screen repaints on every nudge
    c.get("/api/overlay/metrics")
    assert len(calls) == 2


# --- the page's half -------------------------------------------------------

def test_the_page_asks_the_card_and_keeps_its_own_ruler_as_the_fallback():
    for name in ("ovpAskCardMetrics", "ovpRowLine", "ovpHeadLine",
                 "OVP_CARD_METRICS"):
        assert name in PAGE, name
    # the fallback is really reachable, not a comment about one
    assert "return ovpLineHeight(pt, false);" in PAGE
    assert "return ovpLineHeight(OVP.HEAD_SIZE, true);" in PAGE


def test_the_caption_says_which_measurement_is_on_screen():
    """A preview drawn from the fallback must not claim the card's own number.

    They differ by at most a pixel a row, which is exactly the size of
    difference nobody would ever track down.
    """
    assert "measured on the card itself" in PAGE
    assert "measured in this browser" in PAGE
