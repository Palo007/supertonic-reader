"""Does the reading card keep up with the voice?

    .venv/Scripts/python.exe scripts/bench_overlay_lag.py [sentences]

This opens a real card and drives it exactly as `Reader._play_loop` does - one
position every 80 ms - then reads back which word the card is really showing
and compares it with the word that was posted. **Lag in words** is the number,
because "stuck on the first word while the voice carries on" is a lag that
grows and never comes back.

Measured 2026-09-17, 45 sentences / 990 words, which is the 5000-character
limit `speak_clipboard` enforces:

| version                          | median | p90 | worst | recovers |
|----------------------------------|--------|-----|-------|----------|
| repaint the whole widget per move |  ~185 words and growing     | never |
| paint only what changed           |   0    |  0  |  18   | yes, <1 s |

The 18 is two sub-second hitches in a 44-second read: the first sentence and
the last, both the moment Tk lays out a region of the text for the first time.
They correct themselves on the next move, which the full-repaint version could
not do because its queue only ever grew.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import overlay                                          # noqa: E402

WORDS = ("the quick brown fox jumps over a lazy dog while the sun goes down "
         "behind a hill and nobody says anything at all about it").split()

LIVE = {}
_real = overlay._Card


class _Spy(_real):
    """The card, but reachable - `Overlay` keeps its own instance private."""

    def __init__(self, q):
        super().__init__(q)
        LIVE["card"] = self


def main(n_segs: int) -> int:
    segs = []
    for s in range(n_segs):
        n = 20 + (s % 5)
        segs.append(" ".join(WORDS[i % len(WORDS)] for i in range(s, s + n)) + ".")

    overlay._Card = _Spy
    overlay.CARD.show(segs, highlight=True, speed=1.75)
    time.sleep(1.2)                                   # let it come up
    card = LIVE.get("card")
    if card is None:
        print("the card never started")
        return 1

    first = list(card.first)
    lags = []
    want = 0
    started = time.perf_counter()
    for si, seg in enumerate(segs):
        words = len(seg.split())
        for k in range(12):                           # 12 posts a second
            frac = k / 12
            overlay.CARD.at(si, frac)
            time.sleep(0.08)
            want = first[si] + min(words - 1, int(frac * words))
            lags.append(want - card.cur)
    wall = time.perf_counter() - started

    # Against the LAST POSITION POSTED, not the last word of the text: the
    # final post is 11/12 of the way through its sentence, so the last word
    # was never asked for and the card is right not to be on it.
    time.sleep(1.0)                                   # does it catch up?
    settled = want - card.cur

    ranked = sorted(lags)
    behind = [n for n, lag in enumerate(lags) if lag]
    print("%d sentences, %d words, %d posts over %.0f s"
          % (n_segs, len(card.words), len(lags), wall))
    print("lag in words: median %d  p90 %d  worst %d"
          % (ranked[len(ranked) // 2], ranked[int(len(ranked) * 0.9)], ranked[-1]))
    print("posts behind: %d of %d" % (len(behind), len(lags)))
    print("after one quiet second, lag is %d" % settled)
    overlay.CARD.hide()
    time.sleep(0.6)
    return 0 if settled == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 45))
