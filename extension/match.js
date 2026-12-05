/* Pure text matching for paint.js. No DOM, no Chrome API: it works on plain
 * strings so `tests/test_extension_match_js.py` can run it under node.
 *
 * Loaded in the MAIN world before paint.js (see manifest.json) and published
 * on `window.__supertonicMatch`, the same way word-estimate.js publishes its
 * pair, because Chrome does not promise two content-script files share a scope.
 *
 * Three faults this file exists to prevent, all seen as "the highlight misses
 * a sentence or a word":
 *   - a short word ("a", "to", "the") was found INSIDE a longer one, so the
 *     cursor jumped ahead and every later sentence was searched too far on;
 *   - the first word of a sentence could match anywhere later on the page,
 *     which dragged the whole sentence - and the cursor - to a wrong copy;
 *   - a spoken word the page does not spell the same way ("24." read as
 *     "dvadsiateho štvrtého") got no place, and the word highlight vanished.
 */
(function () {
  const WORD_CHAR = /[\p{L}\p{N}]/u;
  const NOT_KEY = /[^\p{L}\p{N}]/gu;

  /* Most characters a found word may sit past the previous one. Beyond this
   * the hit is some later copy of the word, not this sentence's. Wide enough
   * for a URL or citation the spoken text dropped. */
  const MAX_WORD_GAP = 200;
  /* How far past the cursor a sentence may BEGIN. Wider than MAX_WORD_GAP,
   * because a skipped sentence leaves the cursor behind. */
  const MAX_START_GAP = 600;
  /* Page tokens a spoken word may look ahead for its partner. */
  const TOKEN_LOOKAHEAD = 12;
  const PIN_SLACK = 1;           // page tokens a filler pin may skip beyond the unpinned spoken words
  // Words a number expands into. Only these are held back from a far pin.
  const FILLERS = new Set(("and point a one hundred thousand million billion " +
    "percent dollars dollar euro euros cents").split(" "));

  function isWordChar(ch) {
    return ch !== undefined && ch !== "" && WORD_CHAR.test(ch);
  }

  /* indexOf that only accepts a hit on word edges: "a" is not found in "banana".
   * An edge is only demanded where the word itself ends in a letter or digit,
   * so "word," still matches "word," whatever follows. */
  function findWord(text, word, from) {
    if (!word) return -1;
    const first = word[0];
    const last = word[word.length - 1];
    let i = text.indexOf(word, from);
    while (i !== -1) {
      const before = i > 0 ? text[i - 1] : "";
      const after = text[i + word.length];
      const okBefore = !isWordChar(first) || !isWordChar(before);
      const okAfter = !isWordChar(last) || !isWordChar(after);
      if (okBefore && okAfter) return i;
      i = text.indexOf(word, i + 1);
    }
    return -1;
  }

  /* Same, but a word the page spells without the spoken punctuation still
   * counts: "word," in the speech, "word" on the page. Returns {idx, len}. */
  function findWordLoose(text, word, from) {
    let idx = findWord(text, word, from);
    if (idx !== -1) return { idx, len: word.length };
    const bare = word.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
    if (bare && bare !== word) {
      idx = findWord(text, bare, from);
      if (idx !== -1) return { idx, len: bare.length };
    }
    return null;
  }

  /* Whitespace-insensitive: split the sentence into words and find each one in
   * turn from `cursor`. A word that is not there is SKIPPED, not fatal: the
   * spoken text is normalised, so an all-or-nothing match lost every sentence
   * holding a number. `need` is the share of words that must be found. */
  function locateWords(text, sentence, cursor, startGap, need) {
    const words = String(sentence == null ? "" : sentence).split(/\s+/).filter(Boolean);
    if (!words.length) return null;
    let searchFrom = cursor;
    let start = -1;
    let end = -1;
    let found = 0;
    for (const word of words) {
      const hit = findWordLoose(text, word, searchFrom);
      if (!hit) continue;
      if (start === -1) {
        if (hit.idx - cursor > startGap) continue;
        start = hit.idx;
      } else if (hit.idx - searchFrom > MAX_WORD_GAP) {
        continue;
      }
      end = hit.idx + hit.len;
      searchFrom = end;
      found++;
    }
    if (start === -1 || found < Math.ceil(words.length * need)) return null;
    // The closing mark belongs to the sentence even when it was not a word.
    while (end < text.length && /[.!?…"'”’)\]»]/.test(text[end])) end++;
    return { start, end };
  }

  /* Near the cursor first. Only when that finds nothing is the whole rest of
   * the text searched, and then three words in four must agree. */
  function locateIn(text, sentence, cursor) {
    return locateWords(text, sentence, cursor, MAX_START_GAP, 0.5)
      || locateWords(text, sentence, cursor, Infinity, 0.75);
  }

  /* The display text still carries markdown markers; the page has none. */
  function stripMarkdown(text) {
    return String(text == null ? "" : text)
      .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
      .replace(/[*_`#>~|]+/g, " ");
  }

  /* Tries the display text (the words as written, so numbers and symbols match
   * the page) and the spoken text, and keeps the wider span: the server's
   * display alignment is fuzzy and can cover only part of a spoken sentence. */
  function locateSegment(text, spoken, display, cursor) {
    const a = display ? locateIn(text, stripMarkdown(display), cursor) : null;
    const b = locateIn(text, spoken, cursor);
    if (!a) return b;
    if (!b) return a;
    // Two spans that do not overlap name different places. Trust the display
    // text then: it is what the page shows.
    if (a.end <= b.start || b.end <= a.start) return a;
    return (b.end - b.start) > (a.end - a.start) ? b : a;
  }

  function key(s) {
    return String(s == null ? "" : s).toLowerCase().replace(NOT_KEY, "");
  }

  /* One span per spoken word, inside text[start, end). Every word gets a span:
   * words the page spells the same are pinned first, and the words between two
   * pinned ones are spread over the page tokens between them. So the word
   * highlight keeps moving through numbers and respellings instead of going
   * dark. Returns an array of nulls only if the span holds no word at all. */
  function alignWords(text, start, end, words) {
    const list = Array.isArray(words) ? words : [];
    const tokens = [];
    const re = /\S+/g;
    const slice = text.slice(start, end);
    let m;
    while ((m = re.exec(slice))) {
      const k = key(m[0]);
      if (k) tokens.push({ start: start + m.index, end: start + m.index + m[0].length, key: k });
    }
    const out = new Array(list.length).fill(null);
    if (!tokens.length || !list.length) return out;

    const tokenOf = new Array(list.length).fill(-1);
    let pj = 0;
    let gap = 0;                               // unpinned spoken words since the last pin
    for (let i = 0; i < list.length; i++) {
      const k = key(list[i]);
      if (!k) continue;
      const limit = Math.min(tokens.length, pj + TOKEN_LOOKAHEAD);
      let pinned = false;
      for (let j = pj; j < limit; j++) {
        if (tokens[j].key === k) {
          // While a digit token is being spoken as several words (gap > 0), a
          // filler such as "and" may not jump over more page tokens than those
          // words could stand in for: it must not land on a later page "and".
          // Every other word pins freely, so dropped URLs still re-pin.
          if (gap > 0 && FILLERS.has(k) && j - pj > gap + PIN_SLACK) break;
          tokenOf[i] = j;
          pj = j + 1;
          pinned = true;
          break;
        }
      }
      gap = pinned ? 0 : gap + 1;
    }

    let i = 0;
    while (i < list.length) {
      if (tokenOf[i] !== -1) { i++; continue; }
      let b = i;
      while (b + 1 < list.length && tokenOf[b + 1] === -1) b++;
      const left = i > 0 ? tokenOf[i - 1] : -1;
      const right = b + 1 < list.length ? tokenOf[b + 1] : tokens.length;
      const room = right - left - 1;           // page tokens strictly between
      const run = b - i + 1;
      for (let n = 0; n < run; n++) {
        let j;
        if (room > 0) j = left + 1 + Math.floor((n * room) / run);
        else j = left >= 0 ? left : right;     // nothing between: lean on a neighbour
        tokenOf[i + n] = Math.min(Math.max(j, 0), tokens.length - 1);
      }
      i = b + 1;
    }
    for (let n = 0; n < list.length; n++) {
      const t = tokens[tokenOf[n]];
      out[n] = { start: t.start, end: t.end };
    }
    return out;
  }

  const api = { findWord, locateSegment, alignWords };
  if (typeof window !== "undefined") window.__supertonicMatch = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
