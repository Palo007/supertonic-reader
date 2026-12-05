/* Paints the sentence and word the desktop app is reading, using the CSS
 * Custom Highlight API only. The DOM is never touched: no wrapping spans,
 * no mutation. This file runs in the page's MAIN world (see manifest.json)
 * because CSS.highlights registrations made from an extension's isolated
 * world never paint the page - only the MAIN world's highlight registry is
 * what the page renders from. `match.js` (pure text matching) and `word-estimate.js` (both loaded before this file,
 * same MAIN-world content script) supplies wordShare()/wordEstimateRows() -
 * the identical word cursor the desktop reading card uses, so the two never
 * disagree.
 *
 * Events arrive from `content.js` (isolated world) via window.postMessage,
 * since the two worlds share a window but not a JS heap. Every incoming
 * message is untrusted - a page can post to itself - so only messages from
 * this same window carrying the known marker and a recognised event shape
 * are ever acted on.
 */
(function () {
  if (typeof CSS === "undefined" || !CSS.highlights) {
    console.log("[Supertonic] CSS Custom Highlight API not available; in-page highlighting disabled.");
    return;
  }

  const SENTENCE_HIGHLIGHT = "supertonic-sentence";
  const WORD_HIGHLIGHT = "supertonic-word";
  const WORD_TICK_MS = 80;

  let flatText = "";
  let flatIndex = []; // [{node, nodeStart, textStart, length}]
  let segmentSpans = []; // per segment index: {start, end} in flatText, or null
  let currentSession = null;
  let wordTimer = null;

  /* The word cursor for the CURRENT segment, kept as WALL-CLOCK seconds taken
   * from the app's own timestamps, not from when an event happened to reach
   * this page. `segStartAt` is when the app started playing the sentence;
   * `pausedAt` is when it paused (null while playing). Elapsed time is
   * (pausedAt or now) - segStartAt, and a resume pushes `segStartAt` on by the
   * length of the pause. Transport delay in the event chain (app -> server ->
   * service worker -> page) therefore never shifts the word. The page and the
   * app run on one PC, so Date.now() and the app's time.time() are one clock.
   * `activeRows`/`activeWordSpans` are the word-estimate rows and located
   * spans for the sentence now playing; `lastRow` is the row last painted. */
  let segStartAt = null;
  let pausedAt = null;
  let activeRows = null;
  let activeWordSpans = null;
  let lastRow = -1;

  const M = window.__supertonicMatch;
  if (!M) {
    console.warn("[supertonic] match.js did not load - in-page highlighting disabled.");
    return;
  }

  /* Last non-empty selection, kept alive after the user clicks elsewhere and
   * collapses the live one - captured continuously, not just at `start`,
   * because by the time `start` arrives the user may already have clicked. */
  let cachedRange = null;
  let selectionDebounce = null;

  function cacheSelectionIfUseful() {
    let selection;
    try {
      selection = window.getSelection();
    } catch (err) {
      return;
    }
    if (!selection || selection.rangeCount === 0 || selection.isCollapsed) return;
    const text = selection.toString();
    if (text.length <= 20) return;
    try {
      cachedRange = selection.getRangeAt(0).cloneRange();
    } catch (err) {
      console.error("[supertonic] cache selection", err);
    }
  }

  document.addEventListener(
    "selectionchange",
    () => {
      if (selectionDebounce !== null) clearTimeout(selectionDebounce);
      selectionDebounce = setTimeout(() => {
        selectionDebounce = null;
        cacheSelectionIfUseful();
      }, 150);
    },
    true
  );
  document.addEventListener("mouseup", cacheSelectionIfUseful, true);

  function clearHighlights() {
    CSS.highlights.delete(SENTENCE_HIGHLIGHT);
    CSS.highlights.delete(WORD_HIGHLIGHT);
  }

  function stopWordTimer() {
    if (wordTimer !== null) {
      clearInterval(wordTimer);
      wordTimer = null;
    }
  }

  function resetState() {
    stopWordTimer();
    clearHighlights();
    flatText = "";
    flatIndex = [];
    segmentSpans = [];
    segStartAt = null;
    pausedAt = null;
    activeRows = null;
    activeWordSpans = null;
    lastRow = -1;
  }

  /* Paints the word at the current elapsed time. Repaints only when the word
   * changes. A no-op before any sentence has started. */
  function tick() {
    if (!activeRows || segStartAt === null) return;
    const nowSec = pausedAt !== null ? pausedAt : Date.now() / 1000;
    const elapsedSec = nowSec - segStartAt;
    let rowIdx = activeRows.length - 1;
    for (let i = 0; i < activeRows.length; i++) {
      if (elapsedSec < activeRows[i].end) {
        rowIdx = i;
        break;
      }
    }
    if (rowIdx === lastRow) return;
    const wspan = activeWordSpans[rowIdx];
    if (!wspan) return; // keep the last word lit rather than going dark
    const wordRange = rangeForSpan(wspan.start, wspan.end);
    if (!wordRange) return;
    lastRow = rowIdx;
    // Priority 1 so the word highlight wins where it overlaps the sentence
    // highlight - otherwise paint order is unspecified.
    const h = new Highlight(wordRange);
    h.priority = 1;
    CSS.highlights.set(WORD_HIGHLIGHT, h);
  }

  /* One Text-node walk over the captured range only - there is no search
   * across the whole page, because the read always starts from the user's
   * own selection. */
  function buildFlatIndex(range) {
    const text = [];
    const index = [];
    let flatPos = 0;
    let root = range.commonAncestorContainer;
    if (root.nodeType === Node.TEXT_NODE) root = root.parentNode || root;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node = walker.nextNode();
    while (node) {
      if (range.intersectsNode(node)) {
        const full = node.data;
        let sliceStart = 0;
        let sliceEnd = full.length;
        if (node === range.startContainer) sliceStart = range.startOffset;
        if (node === range.endContainer) sliceEnd = range.endOffset;
        if (sliceEnd > sliceStart) {
          const piece = full.slice(sliceStart, sliceEnd);
          index.push({ node, nodeStart: sliceStart, textStart: flatPos, length: piece.length });
          text.push(piece);
          flatPos += piece.length;
        }
      }
      node = walker.nextNode();
    }
    return { text: text.join(""), index };
  }

  function locateInIndex(flatOffset) {
    for (const entry of flatIndex) {
      if (flatOffset >= entry.textStart && flatOffset <= entry.textStart + entry.length) {
        return { node: entry.node, offset: entry.nodeStart + (flatOffset - entry.textStart) };
      }
    }
    if (flatIndex.length) {
      const last = flatIndex[flatIndex.length - 1];
      return { node: last.node, offset: last.nodeStart + last.length };
    }
    return null;
  }

  function rangeForSpan(start, end) {
    const from = locateInIndex(start);
    const to = locateInIndex(end);
    if (!from || !to) return null;
    const r = document.createRange();
    try {
      r.setStart(from.node, from.offset);
      r.setEnd(to.node, to.offset);
    } catch (err) {
      return null;
    }
    return r;
  }

  function scrollIntoViewIfNeeded(range) {
    let rect;
    try {
      rect = range.getBoundingClientRect();
    } catch (err) {
      return;
    }
    if (!rect || (rect.width === 0 && rect.height === 0)) return;
    const viewportHeight = window.innerHeight || document.documentElement.clientHeight;
    const inView = rect.top >= 0 && rect.bottom <= viewportHeight;
    if (inView) return;
    let container = range.startContainer;
    if (container.nodeType === Node.TEXT_NODE) container = container.parentElement;
    if (!container || typeof container.scrollIntoView !== "function") return;
    let reduceMotion = false;
    try {
      reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch (err) {
      // matchMedia unavailable - fall back to an instant scroll.
      reduceMotion = true;
    }
    container.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" });
  }

  /* Reports back to content.js (isolated world), which forwards this on to
   * the service worker for the popup's "Matched M of N sentences" line.
   * `currentSession` travels with it: content.js holds a report when its port
   * is down, and a report held across the end of one read and the start of the
   * next would otherwise be posted as if it belonged to the new one. */
  function reportMatch(segments, matched, url) {
    try {
      window.postMessage({ __supertonic: "match", segments, matched, url, session: currentSession }, window.location.origin);
    } catch (err) {
      console.error("[supertonic] report match", err);
    }
  }

  function handleStart(event) {
    resetState();
    currentSession = event.session != null ? event.session : null;

    let range = null;
    let liveSelection;
    try {
      liveSelection = window.getSelection();
    } catch (err) {
      liveSelection = null;
    }
    if (liveSelection && liveSelection.rangeCount > 0 && !liveSelection.isCollapsed) {
      range = liveSelection.getRangeAt(0).cloneRange();
    } else if (cachedRange) {
      range = cachedRange.cloneRange();
    }
    if (!range || range.collapsed) {
      // Report "found nothing" rather than saying nothing. To the desktop app
      // silence and zero look identical, so it waits out its whole grace
      // period before opening its own card - and the content script runs in
      // EVERY tab and every frame, so on any read most of them have no
      // selection and would each be a silent one. The worker keeps only the
      // best result per session, so a zero from an idle tab cannot overwrite
      // the real match from the tab the reader selected in.
      const segs = Array.isArray(event.segments) ? event.segments : [];
      reportMatch(segs.length, 0, location.href);
      return;
    }

    const built = buildFlatIndex(range);
    flatText = built.text;
    flatIndex = built.index;

    const segments = Array.isArray(event.segments) ? event.segments : [];
    const displays = Array.isArray(event.display) && event.display.length === segments.length
      ? event.display
      : [];
    let cursor = 0;
    segmentSpans = [];
    for (let i = 0; i < segments.length; i++) {
      const found = M.locateSegment(flatText, segments[i], displays[i], cursor);
      if (found) {
        segmentSpans.push(found);
        cursor = found.end;
      } else {
        // A missing sentence must never break the rest: record null and
        // keep searching later segments from the same cursor.
        segmentSpans.push(null);
      }
    }

    const matched = segmentSpans.reduce((n, s) => (s ? n + 1 : n), 0);
    // The browser's own selection paint sits on top of ::highlight() and hides
    // the sentence and word colours, so drop it once reading has latched on.
    // `range` is a clone, so the painted ranges do not depend on the selection.
    if (matched > 0 && liveSelection && !liveSelection.isCollapsed) {
      try {
        liveSelection.removeAllRanges();
      } catch (err) {
        console.error("[supertonic] clear selection", err);
      }
    }
    reportMatch(segments.length, matched, location.href);
  }

  /* The word rows for one `segment`: the app's forced-aligner rows when it
   * sent them and there is one per word, else the estimate. `null` when
   * neither is available. The tick reads only `.end`, so aligner rows (which
   * start a little after 0 and stop short of the clip) drop in as they are. */
  function segmentRows(event, words, duration) {
    const given = Array.isArray(event.rows) ? event.rows : [];
    if (given.length > 0 && given.length === words.length
        && given.every((r) => r && isFinite(Number(r.end)))) {
      return given;
    }
    // `word-estimate.js` is a sibling MAIN-world file, and Chrome does not
    // guarantee two content-script files share a scope. `typeof` on an
    // undeclared name never throws, so ask both ways and say so plainly
    // when neither answers - a missing cursor beats a thrown error that
    // would take the sentence highlight down with it.
    const rowsFn = (typeof wordEstimateRows === "function")
      ? wordEstimateRows
      : window.__supertonicWordEstimateRows;
    if (typeof rowsFn !== "function") {
      console.warn("[supertonic] word-estimate.js did not load - no word cursor.");
      return null;
    }
    return rowsFn(words, duration);
  }

  function handleSegment(event) {
    if (event.session !== currentSession) return;
    stopWordTimer();
    segStartAt = null;
    pausedAt = null;
    activeRows = null;
    activeWordSpans = null;
    lastRow = -1;

    const span = segmentSpans[event.index];
    if (!span) {
      clearHighlights();
      return;
    }
    const sentenceRange = rangeForSpan(span.start, span.end);
    if (!sentenceRange) {
      clearHighlights();
      return;
    }
    CSS.highlights.set(SENTENCE_HIGHLIGHT, new Highlight(sentenceRange));
    scrollIntoViewIfNeeded(sentenceRange);

    const words = Array.isArray(event.words) ? event.words : [];
    const duration = Number(event.duration);
    const rows = segmentRows(event, words, duration);
    if (!rows || !rows.length) {
      CSS.highlights.delete(WORD_HIGHLIGHT);
      return;
    }

    activeRows = rows;
    activeWordSpans = M.alignWords(flatText, span.start, span.end, words);
    // `at` is when the app started the sound. Use it, not the arrival time:
    // an event that took 200 ms to get here is already 200 ms into the
    // sentence. A stamp from the future (clock skew) is clamped to now.
    const nowSec = Date.now() / 1000;
    const serverAt = Number(event.at);
    segStartAt = isFinite(serverAt) && serverAt > 0 ? Math.min(serverAt, nowSec) : nowSec;

    tick();
    wordTimer = setInterval(tick, WORD_TICK_MS); // setInterval, not rAF: rAF freezes in a hidden window.
  }

  /* On `pause`, freeze the clock at the moment the app paused (its stamp when
   * it sent one) and stop the interval - but LEAVE both highlights where the
   * reader is looking: the word that is half-spoken. A second `pause` is a
   * no-op. */
  function handlePause(event) {
    if (event.session !== currentSession) return;
    if (pausedAt !== null) return;
    const at = Number(event.at);
    pausedAt = isFinite(at) && at > 0 ? Math.min(at, Date.now() / 1000) : Date.now() / 1000;
    stopWordTimer();
    tick(); // land exactly on the paused word
  }

  /* On `resume`, push the sentence start on by the length of the pause so the
   * clock carries on from the paused word. A `resume` that was never preceded
   * by a `pause` (or a duplicate) is a no-op. */
  function handleResume(event) {
    if (event.session !== currentSession) return;
    if (pausedAt === null) return;
    const at = Number(event.at);
    const nowSec = Date.now() / 1000;
    const resumeAt = isFinite(at) && at > 0 ? Math.min(at, nowSec) : nowSec;
    if (segStartAt !== null) segStartAt += Math.max(0, resumeAt - pausedAt);
    pausedAt = null;
    if (!activeRows) return;
    tick();
    stopWordTimer();
    wordTimer = setInterval(tick, WORD_TICK_MS);
  }

  function handleStop(event) {
    if (event && event.session != null && currentSession != null && event.session !== currentSession) {
      return;
    }
    resetState();
    currentSession = null;
  }

  /* Proves the paint path independently of the desktop app: highlights the
   * first ~12 words of the page's own visible text as the sentence, and the
   * first word as the word, then clears both after 3 seconds. Does not
   * touch session state - a real read in progress simply resumes painting
   * on its next segment/tick. */
  function isRenderedText(node) {
    // A TreeWalker over text nodes reaches the contents of <script> and
    // <style>, and anything the page has hidden. Highlighting those paints
    // nothing, which reads as "the highlight is broken" rather than "that
    // text is not on screen" - the exact wrong answer for a button whose
    // whole job is to tell those two apart. So ask the layout engine: a text
    // node with no client rect has no box to paint on.
    const parent = node.parentElement;
    if (!parent) return false;
    if (/^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|TITLE|HEAD)$/.test(parent.tagName)) {
      return false;
    }
    const probe = document.createRange();
    probe.selectNodeContents(node);
    const rects = probe.getClientRects();
    for (let i = 0; i < rects.length; i++) {
      if (rects[i].width > 0 && rects[i].height > 0) return true;
    }
    return false;
  }

  function handleSelftest() {
    stopWordTimer();
    const root = document.body;
    if (!root) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let target = null;
    let node = walker.nextNode();
    while (node) {
      if (node.data.replace(/\s+/g, "").length > 40 && isRenderedText(node)) {
        target = node;
        break;
      }
      node = walker.nextNode();
    }
    if (!target) return;

    const text = target.data;
    const words = (text.match(/\S+/g) || []).slice(0, 12);
    if (!words.length) return;

    let cursor = 0;
    let sentenceStart = -1;
    let sentenceEnd = -1;
    let firstWordStart = -1;
    let firstWordEnd = -1;
    for (let i = 0; i < words.length; i++) {
      const idx = text.indexOf(words[i], cursor);
      if (idx === -1) break;
      if (sentenceStart === -1) sentenceStart = idx;
      sentenceEnd = idx + words[i].length;
      if (i === 0) {
        firstWordStart = idx;
        firstWordEnd = sentenceEnd;
      }
      cursor = sentenceEnd;
    }
    if (sentenceStart === -1 || firstWordStart === -1) return;

    let sentenceRange;
    let wordRange;
    try {
      sentenceRange = document.createRange();
      sentenceRange.setStart(target, sentenceStart);
      sentenceRange.setEnd(target, sentenceEnd);
      wordRange = document.createRange();
      wordRange.setStart(target, firstWordStart);
      wordRange.setEnd(target, firstWordEnd);
    } catch (err) {
      return;
    }

    CSS.highlights.set(SENTENCE_HIGHLIGHT, new Highlight(sentenceRange));
    const h = new Highlight(wordRange);
    h.priority = 1;
    CSS.highlights.set(WORD_HIGHLIGHT, h);

    setTimeout(() => {
      clearHighlights();
    }, 3000);
  }

  /* Events arrive from content.js (isolated world) over window.postMessage.
   * Anything can post to this window, so every message is untrusted until
   * it passes all three checks: same-window origin, the marker, and a
   * recognised event type. Never eval, never innerHTML, never navigate on
   * the strength of a message. */
  /* One live painter per frame. After the extension is reloaded the worker
   * injects these files into tabs that were already open
   * (`injectIntoOpenTabs`), but Chrome never unloads a MAIN-world script, so
   * the old painter is still here. Each painter announces itself as it loads;
   * one that hears ANOTHER painter announce stands down, so the newest wins
   * and the page never runs two cursors. */
  const PAINTER_ID = Math.random().toString(36).slice(2) + Date.now().toString(36);

  function retire() {
    window.removeEventListener("message", onMessage);
    resetState();
  }

  function onMessage(event) {
    if (event.source !== window) return;
    const data = event.data;
    if (!data || typeof data !== "object") return;
    if (data.__supertonic === "painter") {
      if (data.id !== PAINTER_ID) retire();
      return;
    }
    if (data.__supertonic !== "event") return;
    const payload = data.payload;
    if (!payload || typeof payload !== "object" || typeof payload.event !== "string") return;

    switch (payload.event) {
      case "start":
        handleStart(payload);
        break;
      case "segment":
        handleSegment(payload);
        break;
      case "pause":
        handlePause(payload);
        break;
      case "resume":
        handleResume(payload);
        break;
      case "stop":
        handleStop(payload);
        break;
      case "selftest":
        handleSelftest();
        break;
      default:
        break;
    }
  }

  window.addEventListener("message", onMessage);
  try {
    window.postMessage({ __supertonic: "painter", id: PAINTER_ID }, window.location.origin);
  } catch (err) {
    console.error("[supertonic] announce painter", err);
  }
})();
