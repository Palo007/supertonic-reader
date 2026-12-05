/* Isolated-world plumbing only. This file never touches the DOM, the
 * selection, Ranges or the Custom Highlight registry - an extension's
 * isolated world has its own registry, so registrations made from here
 * never paint the page. All of that DOM-side work lives in `paint.js`,
 * which runs in the MAIN world. This file's only job is the long-lived
 * port to the service worker and relaying events to and from the painter.
 */
(function () {
  /* A content script may always connect to its own extension - no host
   * permission is involved, unlike sending to a tab from the worker side,
   * which needed permission for this tab's URL and silently failed on
   * every ordinary page. This port is the only channel now. */
  const PORT_NAME = "supertonic";
  const RECONNECT_INITIAL_MS = 500;
  const RECONNECT_MAX_MS = 10000;

  let port = null;
  let reconnectTimer = null;
  let reconnectDelay = RECONNECT_INITIAL_MS;

  /* Latest report not yet handed over. One slot, not a queue: the worker
   * only posts when `matched` IMPROVES for the session (`reportMatch`), so an
   * older count is dropped there anyway. */
  let pendingMatch = null;

  function sendToWorker(msg) {
    if (!port) {
      /* Holding, not dropping. A dropped report reads as "no report", and the
       * app answers that by opening the card (`_watch_for_match`) - so the
       * page highlights AND the card shows, the one outcome this prevents. */
      if (msg && msg.type === "lastMatch") pendingMatch = msg;
      return;
    }
    try {
      port.postMessage(msg);
    } catch (err) {
      console.error("[supertonic] port send", err);
    }
  }

  function flushPending() {
    if (!port || !pendingMatch) return;
    const msg = pendingMatch;
    pendingMatch = null;   // before the send, so a throw cannot replay forever
    try {
      port.postMessage(msg);
    } catch (err) {
      console.error("[supertonic] port send (pending)", err);
    }
  }

  /* Hand the event down to paint.js in the MAIN world. Scoped to this
   * page's own origin, never "*". */
  function postToPainter(payload) {
    try {
      window.postMessage({ __supertonic: "event", payload }, window.location.origin);
    } catch (err) {
      console.error("[supertonic] post to painter", err);
    }
  }

  /* The painter reports back how many sentences it matched. Anything can
   * post to this window (a page can post to itself), so treat every
   * incoming message as untrusted: require it to come from this same
   * window, carry the marker, and have the expected shape before it is
   * ever used. */
  window.addEventListener("message", (event) => {
    if (event.source !== window) return;
    const data = event.data;
    if (!data || typeof data !== "object" || data.__supertonic !== "match") return;
    if (typeof data.segments !== "number" || typeof data.matched !== "number") return;
    sendToWorker({
      type: "lastMatch",
      segments: data.segments,
      matched: data.matched,
      url: typeof data.url === "string" ? data.url : location.href,
      // Passed through unvalidated on purpose: the page can post anything to
      // itself, and only the worker knows the session ids. A non-string goes
      // as null, which it reads as "unstamped, cannot disprove".
      session: typeof data.session === "string" ? data.session : null,
    });
  });

  function scheduleReconnect() {
    if (reconnectTimer !== null) return;
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      connectPort();
    }, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, RECONNECT_MAX_MS);
  }

  function connectPort() {
    if (port) return;
    // The extension was reloaded and this copy is orphaned: it can never
    // connect again, and the worker has injected a fresh copy beside it.
    if (!chrome.runtime || !chrome.runtime.id) return;
    try {
      port = chrome.runtime.connect({ name: PORT_NAME });
    } catch (err) {
      console.error("[supertonic] connect", err);
      port = null;
      scheduleReconnect();
      return;
    }

    port.onMessage.addListener((event) => {
      if (!event || typeof event !== "object") return;
      reconnectDelay = RECONNECT_INITIAL_MS;
      postToPainter(event);
    });

    port.onDisconnect.addListener(() => {
      if (chrome.runtime.lastError) {
        console.error("[supertonic] port disconnected", chrome.runtime.lastError.message);
      }
      port = null;
      scheduleReconnect();
    });

    flushPending();
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && !port) {
      reconnectDelay = RECONNECT_INITIAL_MS;
      connectPort();
    }
  });

  connectPort();
})();
