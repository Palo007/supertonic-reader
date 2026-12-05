/* Its own scope, OUTSIDE the pinned markers: after an extension reload the
 * worker injects this file again into a page that already ran it, and a
 * second top-level `const WORD_HEAD_TRIM` in the same MAIN world would throw
 * and could stop paint.js from loading after it. */
(function () {
/* ==word-estimate-start== */
/* Fast mode has no server rows, so it guesses which word is being said from
   one number: how far the clip has played. The first guess was one equal
   slice per word, and that guess is LATE - not merely imprecise.

   Measured against the MMS forced aligner on 13 clips this app made (the
   reader's own voice at their own speed, 8 English and 5 Slovak): the equal
   split sat a mean 0.71 words from the truth with a bias of -0.60, i.e.
   BEHIND the voice, almost never ahead. Two reasons, and both are here:

     - a long word takes longer to say than a short one;
     - a clip is padded with silence at both ends (measured over 29 real
       clips: 0.05 s before, 0.15 s after, a median 4.1% of the clip), and
       the equal split spent real word-time on that padding.

   Characters plus a constant, over the un-padded part, scores a mean 0.19
   words and a bias of -0.02. `overlay.py` is the same three constants and
   the same arithmetic for the hotkey reading card, and
   `tests/test_word_estimate_js.py` runs THIS block under node against cases
   `overlay.py` generated - so the two cursors cannot drift apart. */
const WORD_HEAD_TRIM = 0.02;   // share of the clip before the first word
const WORD_TAIL_TRIM = 0.05;   // share of the clip after the last one
const WORD_PAUSE = 3.0;        // extra characters for a word ending in , ; : - . ! ?
const WORD_BASE = 1.0;         // the fixed part of a word, in characters

function wordShare(word) {
  const w = String(word == null ? "" : word);
  return w.length + WORD_BASE + (/[,;:.!?-]$/.test(w) ? WORD_PAUSE : 0);
}

function wordEstimateRows(words, dur) {
  /* `[{w, start, end}, ...]` over a clip `dur` seconds long, in the locked
     server-row shape: ms-rounded, monotonic, first start exactly 0 and last
     end exactly `dur`, so the clock map and `segWordMap` work unchanged.
     An empty word list, or a duration that is not a positive number, gives
     [] - never a row with NaN in it and never a divide by zero. */
  const list = Array.isArray(words) ? words : [];
  const d = Number(dur);
  if (!list.length || !isFinite(d) || d <= 0) return [];
  // `wordShare` is never zero - an empty string still costs WORD_BASE - so
  // `total` is always positive and there is nothing here to divide by zero.
  const shares = list.map(wordShare);
  let total = 0;
  for (const v of shares) total += v;
  const lo = d * WORD_HEAD_TRIM;
  const span = d * (1 - WORD_HEAD_TRIM - WORD_TAIL_TRIM);
  const ms = (x) => Math.round(x * 1000) / 1000;
  const rows = [];
  let run = 0, prev = 0;
  for (let k = 0; k < list.length; k++) {
    run += shares[k];
    const end = k === list.length - 1 ? d : ms(lo + span * (run / total));
    rows.push({ w: list[k], start: ms(prev), end: end });
    prev = end;
  }
  rows[0].start = 0;
  rows[rows.length - 1].end = d;
  return rows;
}
/* ==word-estimate-end== */

/* Published explicitly, OUTSIDE the pinned markers above, so the byte
 * comparison in tests/test_extension_word_estimate.py is untouched.
 * Chrome may wrap each content-script file in its own function scope, so a
 * bare top-level `function` here is not guaranteed to be visible to
 * paint.js. An explicit assignment to `window` is, in either case. */
window.__supertonicWordEstimateRows = wordEstimateRows;
window.__supertonicWordShare = wordShare;
})();
