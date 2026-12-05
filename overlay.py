"""The reading card: three rows in front of whatever you were working in.

Ctrl+Alt+S and Ctrl+Alt+A have no screen. The web UI shows the text being
read, the sentence cursor and the word cursor; the hotkey lane showed a log
line in a window nobody has open. This draws the same three facts on a small
frameless card that floats over the window you were already using, and takes
itself away when the reading ends.

Four decisions that are the feature, not details:

- **It never touches the hotkey pump.** `GetMessageW` in
  `speak_clipboard.main()` is the only thing that hears a key, and a Tk
  mainloop on that thread would eat every hotkey including Stop. The card
  runs its own thread with its own mainloop, and every other thread posts to
  a queue instead of touching Tk - Tk is not thread safe, and the reading
  thread, the pump and this one all want to move the cursor.

- **Off costs nothing.** Off is not "a hidden window". `speak_clipboard`
  simply never calls `show()`, so tkinter is never imported, no thread ever
  starts and `player.where()` is never asked. That is the same stance
  `timings: False` already takes on the word rows, and it is why switching
  the card off restores today's behaviour byte for byte.

- **The word cursor needs no server rows.** It is guessed from the clip MCI
  is already playing, so the lane keeps sending `timings: False` on
  `/api/segments` **and** on `/api/speak`: no second phonemize, no aligner,
  no 317 MB model. The guess is not the browser's uniform split any more -
  see `word_share()` - because a uniform split runs measurably LATE.

- **Every failure lands on "no card", never on a broken read.** No tkinter,
  no display, a Tk that will not start, a paint that raises - each one sets
  `_dead` once and every later call is a no-op. The reading is never waiting
  on this window.

`SUPERTONIC_NO_OVERLAY=1` switches it off from the environment, the same
escape hatch `tabhook.py` has. Importing this module starts nothing, so
`pytest` collecting it never opens a window.
"""

from __future__ import annotations

import ctypes
import os
import queue
import re
import threading

# ---- look -----------------------------------------------------------------
# These are design pixels at 100% scaling. `_Card.px()` turns them into real
# ones, because a 150% display would otherwise get a card half again too big.

RADIUS = 18          # corner radius
WIDTH = 760          # card width
WIDTH_MIN = 400      # narrower than this and a sentence is all wrapping
WIDTH_MAX = 1600     # a card as wide as the screen is a banner, not a card
ROWS = 3             # the cap, when nothing asks for another: three rows
ROWS_MIN = 1         # one row is a ticker; it is still a legible card
ROWS_MAX = 20        # twenty rows is most of a screen, and that is the point
GAP = 7              # breathing room between two rows
SIZE = 13            # text size, in points
SIZE_MIN = 9         # below this the card is decoration, not something to read
SIZE_MAX = 28        # above this three rows already fill a short screen

# The chrome around the text, in design pixels. They are named because the
# page draws a preview of this card and has to arrive at the same height:
# `tests/test_overlay_preview_js.py` compares the two arithmetics row for row.
PAD_X = 22           # left and right padding
PAD_TOP = 16         # above the meta line
PAD_BOTTOM = 13      # below the progress bar
HEAD_SIZE = 8        # the meta line ("1.8x - 16 sentences"), in points
HEAD_GAP = 7         # between the meta line and the text box
BAR_H = 3            # the progress line
BAR_GAP = 11         # above the progress line
FROM_BOTTOM = 110    # gap between the card and the bottom of the screen
TICK_MS = 16         # how often the card drains its queue
QUEUE_CAP = 64       # a stalled card stops being told; it never queues a minute
ALPHA = 1.0          # solid; the fades below borrow this

THEME = {
    "card":      "#1b1d21",
    "text":      "#cdd3dc",
    "done":      "#666c76",
    "word":      "#ff4d4d",
    "word_bg":   "#3b2226",
    "seg_bg":    "#24272c",
    "bar":       "#ff4d4d",
    "bar_track": "#2b2e34",
    "meta":      "#767c86",
}

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080


#: How much of a clip is silence before the first word and after the last.
#: Supertonic pads both ends, and a uniform split spends real word-time on
#: that padding - so the cursor is behind before the sentence has begun.
#: Measured over 29 real sentence clips: lead 0.05 s, tail 0.15 s, together
#: a median 4.1% of the clip and up to 15% of a short one. The pair below is
#: the one that scored best against forced alignment, not the raw medians.
HEAD_TRIM = 0.02
TAIL_TRIM = 0.05

#: A word costs a fixed amount plus a part that grows with its length. The
#: constant is in characters, because the weight is.
WORD_BASE = 1.0

#: A word that ends a clause is followed by a breath, so it costs extra.
WORD_PAUSE = 3.0
PAUSE_ENDINGS = ",;:.!?-"


def word_share(word: str) -> float:
    """How long this word takes, relative to the others in its sentence.

    Longer words take longer to say. The old cursor ignored that and gave
    every word an equal slice of the clip, which reads as a cursor that is
    always a little behind the voice - measured, a mean error of 0.71 words
    and a bias of -0.60, i.e. BEHIND, never ahead.

    Characters plus a constant is the whole model. Measured against the MMS
    forced aligner on 13 real clips (8 English, 5 Slovak) made by the user's
    own voice at their own speed: mean error 0.19 words, bias -0.02. No
    audio is read, no model is loaded and no server row is fetched; the card
    already knows the words.
    """
    w = str(word)
    return len(w) + WORD_BASE + (WORD_PAUSE if w[-1:] in PAUSE_ENDINGS and w else 0.0)


def word_at_weighted(weights, frac: float) -> int:
    """Which word is being said, from how far through the clip we are.

    `weights` are `word_share()` values, one per word of THIS sentence.
    `frac` is the clip position MCI reports. The padding at both ends is
    taken off first, so the words share the part of the clip that has sound
    in it. Out-of-range answers are clamped rather than raised, for the same
    reason `word_at()` clamps.
    """
    n = len(weights)
    if n <= 0:
        return -1
    try:
        f = float(frac)
    except (TypeError, ValueError):
        return 0
    span = 1.0 - HEAD_TRIM - TAIL_TRIM
    f = (f - HEAD_TRIM) / span if span > 0 else f
    if f <= 0:
        return 0
    if f >= 1:
        return n - 1
    total = 0.0
    for w in weights:
        total += w
    if total <= 0:
        return word_at(n, f)
    want = f * total
    run = 0.0
    for i, w in enumerate(weights):
        run += w
        if want < run:
            return i
    return n - 1


def word_at(count: int, frac: float) -> int:
    """The plain uniform split: one step of `duration / words`.

    Kept because it is still the honest answer when nothing is known about
    the words themselves - `word_at_weighted()` falls back to it when every
    weight is zero. Out-of-range answers are clamped rather than raised:
    MCI reports a position past the end for a few milliseconds after a clip
    finishes, and a card is not worth a traceback.
    """
    if count <= 0:
        return -1
    try:
        i = int(float(frac) * count)
    except (TypeError, ValueError):
        return 0
    return max(0, min(count - 1, i))


def clamp_rows(n) -> int:
    """How many rows the card shows, held inside ROWS_MIN..ROWS_MAX.

    A card is a card. One row is a ticker and still reads; twenty is most of
    a short screen. Anything outside that is a typo or an older settings
    file, and a card that filled the display would hide the window the reader
    pressed the hotkey in - which is the one thing this window must not do.
    """
    try:
        n = int(n)
    except (TypeError, ValueError):
        return ROWS
    return max(ROWS_MIN, min(ROWS_MAX, n))


def clamp_size(n) -> int:
    """The text size in points, held inside SIZE_MIN..SIZE_MAX.

    Same stance as `clamp_rows`: a value outside the range is a typo or an
    older settings file, never an instruction. Below SIZE_MIN the card is
    decoration rather than something a reader can follow at a glance, and
    above SIZE_MAX three rows already fill a short screen - which is the one
    thing this window must not do.
    """
    try:
        n = int(n)
    except (TypeError, ValueError):
        return SIZE
    return max(SIZE_MIN, min(SIZE_MAX, n))


def clamp_width(n) -> int:
    """The card width in design pixels, held inside WIDTH_MIN..WIDTH_MAX.

    Design pixels, not real ones: `_Card.px()` scales this to the display, so
    the same number means the same apparent size at 100% and at 150%. A card
    wider than the screen is placed off-centre by `_place()`, so the ceiling
    is a real bound and not a nicety.
    """
    try:
        n = int(n)
    except (TypeError, ValueError):
        return WIDTH
    return max(WIDTH_MIN, min(WIDTH_MAX, n))


def card_height(rows: int, line: float, head: float) -> float:
    """The card's height in DESIGN pixels, from its two measured font metrics.

    `line` is the line height of the body font and `head` that of the meta
    line, both at 96 DPI. Everything else is the fixed chrome above.

    It is a free function taking measurements rather than a method reading
    them, because the page's preview has to reach the same number from the
    browser's own font metrics. One arithmetic, written once, checked against
    the other by `tests/test_overlay_preview_js.py`.
    """
    rows = clamp_rows(rows)
    return (PAD_TOP + head + HEAD_GAP
            + rows * (line + GAP)
            + BAR_GAP + BAR_H + PAD_BOTTOM)


# The same five inline rules the page's `mdLite()` applies, in the same order:
# `**b**`, `__b__`, backtick code, `*i*`, then a link reduced to its text. The
# order is not cosmetic - `*i*` must run after `**b**` or it eats one star of
# every bold run.
_INLINE = (
    (re.compile(r"\*\*([^*]+)\*\*"), "b"),
    (re.compile(r"__([^_]+)__"), "b"),
    (re.compile(r"`([^`]+)`"), "code"),
    (re.compile(r"\*([^*]+)\*"), "i"),
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), ""),   # a link reads as its text
)

_BLOCK_H = re.compile(r"^(#{1,6})\s*(.*)$")
_BLOCK_Q = re.compile(r"^>\s*(.*)$")
_BLOCK_LI = re.compile(r"^(?:[-*+]|\d+[.)])\s+(.*)$")


def md_runs(line: str) -> tuple[str, str, list[tuple[int, int, str]]]:
    """One display sentence, split into what to SAY and how to DRAW it.

    Returns `(plain, block, spans)`:

    * `plain` is the sentence with every marker removed, whitespace already
      collapsed to single spaces. The card inserts exactly this, so a span
      offset below is a character offset into the widget too.
    * `block` is `""`, `"h1"`..`"h6"`, `"li"` or `"quote"` - the one shape the
      whole line has.
    * `spans` are `(start, end, style)` over `plain`, style in `b`/`i`/`code`.

    It is a pure function on purpose. The markdown is user text arriving from
    `/api/segments`, the card has no test harness of its own, and a renderer
    that needs a window to prove is a renderer nobody proves. The block test
    runs LAST, on the already-stripped line, exactly as `mdLite()` does - so
    `# **Title**` is a heading whose words are also bold.
    """
    text = " ".join(str(line).split())
    spans: list[tuple[int, int, str]] = []

    # Inline first, one rule at a time over the whole string. Each pass
    # rewrites `text`, so the offsets it records are already final - a later
    # pass can only shorten text AFTER its own match, never before it, because
    # it scans left to right and we shift the spans it has already placed.
    for pattern, style in _INLINE:
        out, shifted, pos = [], [], 0
        for m in pattern.finditer(text):
            out.append(text[pos:m.start()])
            here = sum(len(p) for p in out)
            inner = m.group(1)
            out.append(inner)
            if style:
                shifted.append((here, here + len(inner), style))
            pos = m.end()
        if not shifted and pos == 0:
            continue                       # nothing matched; leave text alone
        out.append(text[pos:])
        moved = "".join(out)
        # Every span already found sits in the OLD string. Re-place it by
        # walking the same cuts: a span before the first cut does not move.
        spans = _reoffset(spans, text, moved, pattern)
        spans.extend(shifted)
        text = moved

    block = ""
    m = _BLOCK_H.match(text)
    if m:
        block, cut = "h%d" % len(m.group(1)), len(text) - len(m.group(2))
        text = m.group(2)
    else:
        m = _BLOCK_Q.match(text)
        if m:
            block, cut = "quote", len(text) - len(m.group(1))
            text = m.group(1)
        else:
            m = _BLOCK_LI.match(text)
            if m:
                block, cut = "li", len(text) - len(m.group(1))
                text = m.group(1)
            else:
                cut = 0
    if cut:
        spans = [(a - cut, b - cut, st) for a, b, st in spans if b - cut > 0]
        spans = [(max(0, a), b, st) for a, b, st in spans]

    n = len(text)
    spans = [(a, min(b, n), st) for a, b, st in spans if a < n and b > a]
    spans.sort()
    return text, block, spans


def _reoffset(spans, before: str, after: str, pattern):
    """Move spans found in *before* onto *after*, after *pattern* was applied.

    Each match of *pattern* deleted the same number of characters at a known
    place, so a span shifts by however much was deleted to its left. Nothing
    here can cross a match: the inline patterns never nest, which is why the
    page's `mdLite()` gets away with the same five flat passes.
    """
    if not spans:
        return spans
    cuts = []
    for m in pattern.finditer(before):
        cuts.append((m.start(), len(m.group(0)) - len(m.group(1))))
    if not cuts:
        return spans
    def shift(i: int) -> int:
        return i - sum(d for at, d in cuts if at < i)
    return [(shift(a), shift(b), st) for a, b, st in spans]


#: DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2. It is a HANDLE, not an int, so
#: it has to go through as a pointer or a 64-bit Windows reads half of it.
DPI_PER_MONITOR_V2 = -4


def _thread_dpi_aware() -> bool:
    """Make THIS thread scaling-aware. False = this Windows will not."""
    try:
        fn = ctypes.windll.user32.SetThreadDpiAwarenessContext
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_void_p]
        return bool(fn(ctypes.c_void_p(DPI_PER_MONITOR_V2)))
    except Exception:
        return False


def head_line(speed: float) -> str:
    """The small grey line above the text."""
    try:
        s = ("%.2f" % float(speed)).rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        s = "1"
    return "Reading  ·  %sx" % (s or "1")


class Overlay:
    """The thread-safe face of the card. Every method returns at once.

    Nothing here blocks the caller, because two of the callers must not be
    kept waiting: the reading thread polls MCI every 80 ms, and `stop()` runs
    straight off the hotkey pump.
    """

    def __init__(self) -> None:
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._dead = bool(os.environ.get("SUPERTONIC_NO_OVERLAY"))

    # ---- what the reader calls -----------------------------------------
    def show(self, segments, highlight: bool = True, speed: float = 1.0,
             rows: int = ROWS, rich: bool = False,
             size: int = SIZE, width: int = WIDTH) -> None:
        """Put the card up with this read's sentences already in it.

        `rows` is how tall the card is, in rows of text; `rich` asks for the
        markdown to be drawn rather than read out as characters; `size` is the
        text size in points and `width` the card width in design pixels. All
        four are keyword-defaulted, so every older caller - and every test that
        stubs this method with three arguments - still works unchanged.
        """
        # Raw args go to `_post` unbuilt: the coercion below used to run
        # here, before `_post`'s try/except, so a bad value from the caller
        # (a non-numeric speed, an unindexable segments) raised straight out
        # of show() and into the reading thread - exactly the failure this
        # class exists to swallow.
        self._post("show", (segments, highlight, speed, rows, rich, size, width))

    def at(self, seg: int, frac: float) -> None:
        """Sentence *seg*, *frac* of the way through its clip."""
        self._post("at", (int(seg), float(frac)))

    def hide(self) -> None:
        """Fade the card away. Safe to call when it was never shown."""
        self._post("hide", None)

    def metrics(self, sizes, timeout: float = 4.0) -> dict:
        """Ask Tk how tall a row really is, at each point size in `sizes`.

        The page draws a preview of this card and has to reach the same
        height. It can measure Segoe UI itself, and for the body text at 13 pt
        the two agree exactly - but not everywhere: measured on this PC, Tk
        and the browser disagree by up to 2 px a row at the larger sizes,
        because Tk's `linespace` is ascent plus descent while the browser's
        `line-height: normal` follows the font's own line gap. Two pixels a
        row is forty on a twenty-row card, and a preview that is forty pixels
        out is not the life-size sample it says it is.

        So the card answers for itself. The numbers come back in DESIGN
        pixels - divided by `self.k` - because that is the unit the page draws
        in and the unit `WIDTH` and `card_height()` are written in.

        It measures on the card's OWN thread and shows nothing. `_Card`
        builds its root withdrawn, so the answer costs a hidden window and no
        pixel on screen. A second Tk root somewhere else in the process would
        be the unsafe way to ask the same question.

        Every failure answers `{}` - no tkinter, no display, a card already
        marked dead, a thread that does not reply in `timeout`. The caller
        then measures for itself, which is what it did before this existed.
        """
        if self._dead:
            return {}
        try:
            want = sorted({clamp_size(n) for n in sizes})
            if not want:
                return {}
            box: "queue.Queue[dict]" = queue.Queue(maxsize=1)
            self._ensure()
            self._q.put(("metrics", (want, box)))
            return box.get(timeout=timeout)
        except Exception:
            # Not fatal, and deliberately NOT `_dead`: a measurement that did
            # not come back says nothing about whether a card can be drawn.
            return {}

    # ---- plumbing -------------------------------------------------------
    def _post(self, verb: str, payload) -> None:
        if self._dead:
            return
        try:
            if verb != "show" and self._thread is None:
                return                       # nothing to talk to yet
            if verb == "at" and self._q.qsize() > QUEUE_CAP:
                return                       # the card is stalled; do not pile on
            if verb == "show":
                self._ensure()
                # Coerced here, inside the guard, so a bad value from the
                # caller is one more thing that kills the card, never one
                # that reaches the reading thread.
                segments, highlight, speed, rows, rich, size, width = payload
                payload = (list(segments), bool(highlight), float(speed),
                          clamp_rows(rows), bool(rich),
                          clamp_size(size), clamp_width(width))
            self._q.put((verb, payload))
        except Exception:
            # One failure is enough. A card that cannot be drawn must never
            # be retried on every poll of a read that is going fine.
            self._dead = True

    def _ensure(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="overlay",
                                            daemon=True)
            self._thread.start()

    def _run(self) -> None:
        try:
            import tkinter                   # noqa: F401  - presence check
        except Exception:
            self._dead = True
            return
        try:
            _Card(self._q).run()
        except Exception:
            self._dead = True


class _Card:
    """The window itself. Only the overlay thread ever touches this."""

    def __init__(self, q: "queue.Queue[tuple]") -> None:
        import tkinter as tk
        import tkinter.font as tkfont

        # Tell Windows we handle scaling, BEFORE Tk measures the screen. A
        # display at 150% otherwise hands Tk fake pixels and the card comes
        # out half again too big, with blurry text.
        #
        # The THREAD call first, deliberately. The process-wide one may only
        # be made before the process owns any window, and by the time a read
        # starts `speak_clipboard` has long since registered its hotkeys - so
        # the process call can fail with nothing to be done about it. The
        # thread call has no such rule, and this window is the only thing
        # this thread will ever draw.
        if not _thread_dpi_aware():
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass

        self.tk = tk
        self.q = q
        self.words: list[tuple[str, int]] = []   # (word tag, sentence index)
        self.first: list[int] = []               # first word of each sentence
        self.share: list[float] = []             # `word_share()`, one per word
        self.highlight = True
        self.shown = False
        self._fade_gen = 0                       # bumped by every show()/hide()
        self.cur = -1                            # word the cursor is on
        self.cur_seg = -1                        # sentence the tint is on

        self.root = tk.Tk()
        self.root.withdraw()                     # nothing on screen until show
        self.root.overrideredirect(True)         # no title bar, no border
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.0)
        self.root.configure(bg=THEME["card"])

        self.k = self.root.winfo_fpixels("1i") / 96.0
        self.size = SIZE
        self.width = WIDTH
        self.font = tkfont.Font(family="Segoe UI", size=SIZE)
        self.gap = self.px(GAP)

        pad = tk.Frame(self.root, bg=THEME["card"])
        pad.pack(fill="both", expand=True,
                 padx=self.px(PAD_X), pady=(self.px(PAD_TOP), self.px(PAD_BOTTOM)))

        # `bd=0, pady=0` are not tidying. A tk.Label defaults to a 2-pixel
        # border and 1 pixel of padding, so its height was `linespace + 6` -
        # and those six pixels are REAL pixels, which Tk does not scale, so
        # they are a different fraction of the card on every display. The
        # preview draws this card from `card_height()`; six unexplained
        # pixels there would be a life-size sample that is not life size, and
        # worse at 150% than at 100%. With them gone the head is exactly its
        # own line height and the two heights agree at any scaling, which
        # `test_the_formula_is_the_real_widget_stack` measures.
        self.headfont = tkfont.Font(family="Segoe UI", size=HEAD_SIZE, weight="bold")
        self.head = tk.Label(pad, text="", anchor="w", bg=THEME["card"],
                             fg=THEME["meta"], font=self.headfont,
                             bd=0, padx=0, pady=0, highlightthickness=0)
        self.head.pack(fill="x", pady=(0, self.px(HEAD_GAP)))

        # A Text widget counts its `height` in rows but does NOT count the
        # space it puts between them, so `height=3` shows two rows and half of
        # a third. A box of exactly three rows tall settles it.
        self.rows = ROWS
        row = self.font.metrics("linespace") + self.gap
        self.box = box = tk.Frame(pad, bg=THEME["card"], height=row * ROWS)
        box.pack(fill="x")
        box.pack_propagate(False)

        self.text = tk.Text(box, width=1, wrap="word", bg=THEME["card"],
                            fg=THEME["text"], bd=0, highlightthickness=0,
                            padx=0, pady=0, spacing2=self.gap, cursor="arrow",
                            font=self.font)
        self.text.pack(fill="both", expand=True)

        self.bar = tk.Canvas(pad, height=self.px(BAR_H), bg=THEME["card"],
                             bd=0, highlightthickness=0)
        self.bar.pack(fill="x", pady=(self.px(BAR_GAP), 0))

        # The rich tags are configured FIRST on purpose. Tk breaks a tie by
        # creation order, so `done` and `now` below - the only two that carry
        # the reading cursor - win every colour argument against `quote`.
        # Nothing here sets a colour the cursor also sets except `quote`.
        # Every tag font is KEPT, not thrown away after `tag_configure`. A Tk
        # Font object is a live handle: reconfiguring its size moves every
        # widget and every tag that names it, which is the whole of
        # `_set_size`. Building fresh fonts per size change would leave the
        # old ones behind - Tk never collects a named font - and a reader who
        # nudges the size slider a dozen times would leak a dozen.
        # The offset from the body size is what makes a heading a heading, so
        # it is stored beside the font rather than baked into a number.
        self.tagfonts: dict[str, tuple[object, int]] = {}
        for lvl in range(1, 7):
            off = 3 if lvl == 1 else 2 if lvl == 2 else 1
            f = tkfont.Font(family="Segoe UI", size=SIZE + off, weight="bold")
            self.tagfonts["h%d" % lvl] = (f, off)
            self.text.tag_configure("h%d" % lvl, font=f)
        fb = tkfont.Font(family="Segoe UI", size=SIZE, weight="bold")
        self.tagfonts["b"] = (fb, 0)
        self.text.tag_configure("b", font=fb)
        fi = tkfont.Font(family="Segoe UI", size=SIZE, slant="italic")
        self.tagfonts["i"] = (fi, 0)
        self.text.tag_configure("i", font=fi)
        fc = tkfont.Font(family="Consolas", size=SIZE - 1)
        self.tagfonts["code"] = (fc, -1)
        self.text.tag_configure("code", font=fc)
        self.text.tag_configure("quote", foreground=THEME["meta"],
                                lmargin1=self.px(14), lmargin2=self.px(14))
        self.text.tag_configure("li", lmargin1=self.px(6), lmargin2=self.px(20))
        self.text.tag_configure("bullet", foreground=THEME["meta"])

        self.text.tag_configure("seg", background=THEME["seg_bg"])
        self.text.tag_configure("done", foreground=THEME["done"])
        self.text.tag_configure("now", foreground=THEME["word"],
                                background=THEME["word_bg"])
        self.text.tag_lower("seg")

        self.root.bind("<Button-1>", lambda e: self._hide())

    def px(self, n: int) -> int:
        """A design pixel, turned into a real one on this screen."""
        return max(1, int(round(n * self.k)))

    # ---- the queue ------------------------------------------------------
    def run(self) -> None:
        self.root.after(TICK_MS, self._drain)
        self.root.mainloop()

    def _drain(self) -> None:
        """Take everything waiting, but move the cursor only ONCE.

        The reading loop posts a position every 80 ms and does not care
        whether the last one was drawn. Applying each in turn makes the card
        replay history: it falls further behind every second and reads as
        frozen near the start, while the voice carries on. Only the newest
        position is a fact about now, so the older ones are dropped.
        """
        last_at = None
        try:
            while True:
                try:
                    verb, payload = self.q.get_nowait()
                except queue.Empty:
                    break
                if verb == "at":
                    last_at = payload
                elif verb == "show":
                    last_at = None           # a new read brings its own
                    self._show(*payload)
                elif verb == "hide":
                    last_at = None
                    self._hide()
                elif verb == "metrics":
                    # Not a drawing verb, so it does not touch `last_at`: a
                    # settings page asking how tall a row is must not drop
                    # the cursor position of a read going on behind it.
                    self._metrics(*payload)
            if last_at is not None:
                self._at(*last_at)
        except Exception:
            pass                             # a bad paint never stops the card
        self.root.after(TICK_MS, self._drain)

    # ---- drawing --------------------------------------------------------
    def _show(self, segments, highlight: bool, speed: float,
              rows: int = ROWS, rich: bool = False,
              size: int = SIZE, width: int = WIDTH) -> None:
        self.highlight = highlight
        self.head.configure(text=head_line(speed))
        self.width = clamp_width(width)
        self._set_size(size)
        self._set_rows(rows)
        self._fill(segments, rich)
        # On screen BEFORE anything is measured, with alpha still 0 so
        # nothing is seen yet. A withdrawn window has no real size, and
        # rounding the corners against that size clipped the card in half -
        # a hard straight edge down the middle, right through the text.
        if not self.shown:
            self.root.deiconify()
        self.shown = True
        w, h = self._place()
        self._shape(w, h)
        self._never_focus()
        self._fade_gen += 1
        self._fade(0.0, ALPHA, +0.09, gen=self._fade_gen)

    def _set_rows(self, rows: int) -> None:
        """Make the card `rows` rows tall.

        A Text widget counts `height` in rows but not the space between them,
        so the box is sized in pixels and `pack_propagate(False)` holds it.
        Doing nothing when the number has not moved keeps a re-`show()` of the
        same size free, and keeps `_place()` from re-measuring for nothing.

        A rich card with a heading in view can show a shade fewer rows than
        this asks for: a heading line is taller than a body line, and the box
        is a fixed height. That is the honest trade for a heading that looks
        like one, and it is why the number is a maximum, not a promise.
        """
        rows = clamp_rows(rows)
        if rows == self.rows:
            return
        self.rows = rows
        self._resize_box()

    def _resize_box(self) -> None:
        """Re-height the text box from the CURRENT row count and font.

        Split out of `_set_rows` because a size change moves the box too, and
        `_set_rows` returns early when the row count has not moved. With the
        arithmetic left inside it, raising the text size alone showed three
        rows' worth of bigger text inside a box still cut for the old one.
        """
        row = self.font.metrics("linespace") + self.gap
        self.box.configure(height=row * self.rows)

    def _metrics(self, sizes: list[int], box) -> None:
        """Measure a row at each size and answer on `box`, in design pixels.

        A temporary font per size, thrown away immediately: unlike the tag
        fonts this one draws nothing, so there is no handle worth keeping and
        a named font left behind would be the leak `_set_size` avoids.

        `self.k` turns real pixels into design ones - the unit `WIDTH`,
        `card_height()` and the page all use, so the answer means the same
        thing on a 150% display as on a 100% one.

        The answer is put even when the measuring fails, because the caller is
        blocked on it: an empty dict is "measure it yourself", and a caller
        left waiting out its timeout would stall the settings screen instead.
        """
        import tkinter.font as tkfont
        out: dict = {}
        try:
            for n in sizes:
                f = tkfont.Font(family="Segoe UI", size=n)
                out[str(n)] = f.metrics("linespace") / self.k
                del f
            h = tkfont.Font(family="Segoe UI", size=HEAD_SIZE, weight="bold")
            out["head"] = h.metrics("linespace") / self.k
            del h
            out["scale"] = self.k
        except Exception:
            out = {}
        try:
            box.put_nowait(out)
        except Exception:
            pass                             # nobody waiting any more

    def _set_size(self, size: int) -> None:
        """Make the text `size` points, and move every tag font with it.

        Reconfiguring the shared Font objects is the whole of it: the body
        widget, the bold, italic, code and six heading tags all name one of
        them, so none of the tag_configure calls has to be repeated. The
        heading offsets are kept from build time, so a heading stays a
        heading at every size.

        Doing nothing when the size has not moved keeps a re-`show()` free,
        exactly as `_set_rows` does.
        """
        size = clamp_size(size)
        if size == self.size:
            return
        self.size = size
        self.font.configure(size=size)
        for f, off in self.tagfonts.values():
            f.configure(size=max(1, size + off))
        self._resize_box()

    def _fill(self, segments, rich: bool = False) -> None:
        self.words = []
        self.first = []
        self.share = []
        self.cur = -1                    # the incremental paint starts over
        self.cur_seg = -1
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        prev_block = ""
        for si, sentence in enumerate(segments):
            # Plain mode is the old code exactly: no parse, no tags, one
            # string split on whitespace. Rich is the only thing that costs.
            if rich:
                try:
                    plain, block, spans = md_runs(sentence)
                except Exception:
                    plain, block, spans = str(sentence), "", []
            else:
                plain, block, spans = str(sentence), "", []
            if si:
                # Two plain sentences share a line, as they always have. A
                # heading, a bullet or a quote is a shape of its own, so it
                # opens a line - and so does the sentence after one.
                self.text.insert("end", "\n" if (block or prev_block) else "  ")
            prev_block = block
            self.first.append(len(self.words))
            head = self.text.index("end-1c")
            if block == "li":
                self.text.insert("end", "•  ", ("bullet",))
            body = self.text.index("end-1c")
            for wi, word in enumerate(plain.split()):
                tag = "w%d" % len(self.words)
                if wi:
                    self.text.insert("end", " ")
                self.text.insert("end", word, (tag, "s%d" % si))
                self.words.append((tag, si))
                self.share.append(word_share(word))
            tail = self.text.index("end-1c")
            if block:
                self.text.tag_add(block, head, tail)
            # `md_runs` collapsed the whitespace before it measured, and the
            # loop above re-joins on single spaces - so a span offset is a
            # character offset into the widget, with nothing to translate.
            for a, b, style in spans:
                self.text.tag_add(style, "%s + %dc" % (body, a),
                                  "%s + %dc" % (body, b))
        self.text.configure(state="disabled")
        self.text.yview_moveto(0.0)

    def _span(self, tag: str):
        r = self.text.tag_ranges(tag)
        return (r[0], r[-1]) if r else None

    def _at(self, seg: int, frac: float) -> None:
        """Move the cursor. Every step here is bounded, and that is the point.

        The first version repainted the whole widget on every move: both tags
        cleared over "1.0"-"end", `done` re-added from the very start, and the
        scroll counted display lines from the top. Measured at the size a
        clipboard read really is - 16 sentences, 350 words - that cost a
        MEDIAN of 185 ms against a budget of 80. So it now touches only what
        changed, and does nothing at all when nothing changed.
        """
        if not self.words or not (0 <= seg < len(self.first)):
            return
        start = self.first[seg]
        end = self.first[seg + 1] if seg + 1 < len(self.first) else len(self.words)
        # Highlight off still moves the card - by sentence, not by word. The
        # reader sees where the reading is without a cursor that drifts.
        step = word_at_weighted(self.share[start:end], frac) if self.highlight else 0
        i = min(len(self.words) - 1, start + max(0, step))
        if i == self.cur and seg == self.cur_seg:
            return                       # 12 polls a second, about 4 moves

        here = self._span(self.words[i][0])
        if here is None:
            return

        if seg != self.cur_seg:          # the sentence tint, only on a change
            if self.cur_seg >= 0:
                was = self._span("s%d" % self.cur_seg)
                if was:
                    self.text.tag_remove("seg", *was)
            span = self._span("s%d" % seg)
            if span:
                self.text.tag_add("seg", *span)
            self.cur_seg = seg

        if self.cur >= 0:                # the red word: off the old one
            was = self._span(self.words[self.cur][0])
            if was:
                self.text.tag_remove("now", *was)
        if self.highlight:
            self.text.tag_add("now", *here)

        # Grey behind: extend forward from where it already reaches. Only a
        # jump backwards - a new read, or Stop and go again - rebuilds it.
        if 0 <= self.cur <= i:
            was = self._span(self.words[self.cur][0])
            if was:
                self.text.tag_add("done", was[0], here[0])
        else:
            self.text.tag_remove("done", "1.0", "end")
            if i:
                self.text.tag_add("done", "1.0", here[0])
        self.cur = i
        self._scroll(here[0])

        done = (i + 1) / len(self.words)
        w, t = self.bar.winfo_width(), self.px(3)
        if w <= 1:
            return                       # not laid out yet; the next tick has it
        self.bar.delete("all")
        self.bar.create_rectangle(0, 0, w, t, fill=THEME["bar_track"], width=0)
        self.bar.create_rectangle(0, 0, w * done, t, fill=THEME["bar"], width=0)

    def _scroll(self, index) -> None:
        """Keep the live word on the middle row, not the bottom one.

        `see()` scrolls the least it can, which leaves the word on the BOTTOM
        row; one more line puts it in the middle. The obvious version -
        counting display lines from the top of the widget - is O(the whole
        text) on every single move, and was most of the 185 ms.
        """
        self.text.see(index)
        info = self.text.dlineinfo(index)
        if not info:
            return                       # not laid out; the next move has it
        y, h = info[1], info[3]
        if y + h + h // 2 >= self.text.winfo_height():
            self.text.yview_scroll(1, "units")

    # ---- geometry -------------------------------------------------------
    def _place(self) -> tuple[int, int]:
        self.root.update_idletasks()
        w = self.px(self.width)
        h = self.root.winfo_reqheight()
        x = (self.root.winfo_screenwidth() - w) // 2
        y = self.root.winfo_screenheight() - self.px(FROM_BOTTOM) - h
        self.root.geometry("%dx%d+%d+%d" % (w, h, x, y))
        self.root.update_idletasks()
        return w, h

    def _hwnd(self):
        u32 = ctypes.windll.user32
        return u32.GetParent(self.root.winfo_id()) or self.root.winfo_id()

    def _shape(self, w: int, h: int) -> None:
        """Round the corners, to the size `_place` just asked for.

        Windows 10 has no DWM corner setting, so the window is clipped to a
        rounded region instead. Hard edges, but genuinely round.

        The size is passed in rather than measured: a region built from a
        size Tk has not applied yet cuts the card off wherever the stale
        number ended.
        """
        r = self.px(RADIUS) * 2              # gdi wants the ellipse, not the radius
        rgn = ctypes.windll.gdi32.CreateRoundRectRgn(0, 0, w + 1, h + 1, r, r)
        ctypes.windll.user32.SetWindowRgn(self._hwnd(), rgn, True)

    def _never_focus(self) -> None:
        """The card must not take the focus from the window behind it.

        The whole point is that you pressed the hotkey in another program.
        A card that stole the focus would send your next keystroke here.
        """
        u32 = ctypes.windll.user32
        hwnd = self._hwnd()
        ex = u32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        u32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                           ex | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)

    # ---- leaving --------------------------------------------------------
    def _hide(self) -> None:
        if not self.shown:
            return
        self.shown = False
        self._fade_gen += 1
        self._fade(ALPHA, 0.0, -0.11, self.root.withdraw, gen=self._fade_gen)

    def _fade(self, a: float, target: float, step: float, then=None,
              gen: int = 0) -> None:
        """One tick of a fade, and a no-op once a later show()/hide() has run.

        A hide()'s fade-out and a show()'s fade-in are two independent
        `root.after` chains on the same window. Without this check, a fade-out
        started for the read that just ended can still be mid-chain when the
        NEXT read's show() starts its own fade-in - and the old chain's final
        `then` (`root.withdraw`) fires anyway, hiding the card the new read
        just opened. `gen` is the chain's own generation, captured once at the
        top; every step - including the final `then` - compares it against
        `self._fade_gen`, which only `_show`/`_hide` ever bump.
        """
        if gen != self._fade_gen:
            return                       # a later show()/hide() took over
        a += step
        over = a >= target if step > 0 else a <= target
        try:
            self.root.attributes("-alpha",
                                 max(0.0, min(1.0, target if over else a)))
        except Exception:
            return
        if over:
            if then is not None:
                self.root.after(1, self._fade_then, then, gen)
        else:
            self.root.after(16, self._fade, a, target, step, then, gen)

    def _fade_then(self, then, gen: int) -> None:
        """The chain's final callback - also gated, for the same reason."""
        if gen == self._fade_gen:
            then()


#: The one card. `speak_clipboard` reaches for this; nothing is started until
#: something calls `show()`, so importing this module opens no window.
CARD = Overlay()
