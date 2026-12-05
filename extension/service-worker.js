/* Service worker: the ONLY place in this extension that talks to localhost.
 *
 * A content script's fetch carries the page's origin and gets CORS-checked
 * (and, on newer Chrome, blocked by Local Network Access) even with
 * host_permissions granted. A service worker with host_permissions is
 * exempt from both, so it is the one and only holder of the connection to
 * `GET http://127.0.0.1:7860/api/now-playing`.
 *
 * That connection is SSE, but EventSource is not used here: an in-flight
 * fetch() with a ReadableStream reader is what keeps an MV3 service worker
 * alive past its 30s idle timeout, so the frames are parsed by hand.
 *
 * Broadcasting to pages happens over long-lived `chrome.runtime.connect`
 * ports opened by content.js, never the tabs messaging API - sending to a
 * tab needs host permission for THAT TAB's URL (activeTab only applies
 * after an explicit user click on the action), so it silently failed for
 * every ordinary page. A content script connecting to its own extension
 * needs no permission at all.
 */

const NOW_PLAYING_URL = "http://127.0.0.1:7860/api/now-playing";
const PORT_NAME = "supertonic";
const ALARM_NAME = "supertonic-reconnect";
const INITIAL_BACKOFF_MS = 1000;
const MAX_BACKOFF_MS = 30000;

let backoffMs = INITIAL_BACKOFF_MS;
let loopRunning = false;
let isConnected = false;

/** Ports currently open from content scripts. */
const ports = new Set();

/** Replayed to a newly-connected port so it does not wait for the next
 * sentence - mirrors the server's own replay of the last start/segment to a
 * freshly-opened SSE connection, one hop further out. Cleared on stop. */
let lastStart = null;
let lastSegment = null;

/** The most recent `pause`/`resume` frame, replayed after `lastStart` and
 * `lastSegment` to a newly-connected port so a tab opened while a read is
 * paused does not start its cursor running. Cleared on `start` and `stop`,
 * same as the other two. */
let lastPauseResume = null;

/** Best `lastMatch` posted so far for the current session (see
 * reportMatch below). Several frames (all_frames content script) can each
 * report a match for the same read; only the highest `matched` for a given
 * session is posted, and only once per distinct value. */
let matchTracking = { session: null, best: -1, posted: null };

function logError(context, err) {
  console.error("[supertonic]", context, err && err.message ? err.message : err);
}

async function setStatus(patch) {
  try {
    const current = (await chrome.storage.session.get(["supertonicStatus"])).supertonicStatus || {};
    const next = Object.assign(
      {
        connected: false,
        lastEventAt: null,
        lastEvent: null,
        lastError: null,
      },
      current,
      patch
    );
    await chrome.storage.session.set({ supertonicStatus: next });
  } catch (err) {
    // storage.session can be unavailable very early during worker startup;
    // the next state change will retry.
    logError("setStatus", err);
  }
}

async function setConnected(connected) {
  isConnected = connected;
  await setStatus({ connected });
}

function broadcast(payload) {
  for (const port of ports) {
    try {
      port.postMessage(payload);
    } catch (err) {
      // Port is dead but onDisconnect has not fired yet - ignore, it will
      // be removed from the set when it does.
    }
  }
}

function handleFrame(frame) {
  const lines = frame.split("\n");
  const dataLines = [];
  for (const line of lines) {
    if (line.startsWith(":")) continue; // comment / keep-alive ping
    if (!line.startsWith("data:")) continue;
    dataLines.push(line.length > 5 && line[5] === " " ? line.slice(6) : line.slice(5));
  }
  if (!dataLines.length) return;
  let payload;
  try {
    payload = JSON.parse(dataLines.join("\n"));
  } catch (err) {
    logError("parse frame", err);
    return;
  }

  if (payload && payload.event === "start") {
    lastStart = payload;
    lastSegment = null;
    lastPauseResume = null;
  } else if (payload && payload.event === "segment") {
    lastSegment = payload;
  } else if (payload && payload.event === "pause") {
    lastPauseResume = payload;
  } else if (payload && payload.event === "resume") {
    lastPauseResume = payload;
  } else if (payload && payload.event === "stop") {
    lastStart = null;
    lastSegment = null;
    lastPauseResume = null;
  }

  setStatus({ lastEvent: payload && payload.event, lastEventAt: Date.now() });
  broadcast(payload);
}

/* Tell the server what the painter matched, so the desktop app can decide
 * whether to open its own reading card (see
 * .kilo/plans/overlay-skip-when-page-highlights.md). Attributed to the
 * session of the cached `start` - a match with no known session cannot be
 * attributed and the server would drop it anyway, so nothing is sent. Only
 * the best (highest `matched`) result seen per session is posted, and only
 * when it improves on the last thing posted for that session, so a page
 * that keeps reporting the same numbers - or an empty iframe reporting 0
 * after the main frame already reported a real match - never re-posts or
 * regresses the server's view. Every failure is swallowed and logged: a
 * dead desktop app must never break highlighting that already works. */
async function reportMatch(segmentsTotal, matched, reportedSession) {
  const session = lastStart && lastStart.session;
  if (!session) return;

  /* A stamped report belongs to the read its painter was watching. If that is
   * not the read running now, content.js held it across the end of one read
   * and the start of this one - posting it would let a finished read suppress
   * the card for this one, which is the one wrong this whole feature can do.
   * A null stamp means the painter never saw a start, so there is nothing to
   * compare it against and it stands. */
  if (reportedSession != null && reportedSession !== session) return;

  if (matchTracking.session !== session) {
    matchTracking = { session, best: -1, posted: null };
  }
  if (matched <= matchTracking.best) return;
  matchTracking.best = matched;

  const key = session + ":" + matched;
  if (matchTracking.posted === key) return;
  matchTracking.posted = key;

  try {
    const response = await fetch(NOW_PLAYING_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        event: "match",
        session,
        matched,
        segments_total: segmentsTotal,
      }),
    });
    if (!response.ok) {
      throw new Error("post match failed: " + response.status);
    }
  } catch (err) {
    logError("post match", err);
  }
}

async function connectOnce() {
  const response = await fetch(NOW_PLAYING_URL, {
    headers: { Accept: "text/event-stream" },
  });
  if (!response.ok || !response.body) {
    throw new Error("now-playing connect failed: " + (response && response.status));
  }
  await setConnected(true);
  backoffMs = INITIAL_BACKOFF_MS;

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");
      let sep;
      while ((sep = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        handleFrame(frame);
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch (err) {
      // already released
    }
  }
}

async function connectLoop() {
  while (true) {
    try {
      await connectOnce();
    } catch (err) {
      // Connection refused (app not running), dropped mid-stream, or a bad
      // response - all of these are the same case: back off and retry.
      logError("connect", err);
      await setStatus({ lastError: String(err && err.message ? err.message : err) });
    }
    await setConnected(false);
    await new Promise((resolve) => setTimeout(resolve, backoffMs));
    backoffMs = Math.min(backoffMs * 2, MAX_BACKOFF_MS);
  }
}

/* Idempotent: `connectLoop` never returns on its own (it is `while (true)`),
 * so once started `loopRunning` correctly stays true for the rest of this
 * worker's life and every later kick (alarm, onStartup, onInstalled, a new
 * port connecting) is a harmless no-op. If the worker was terminated (e.g.
 * mid setTimeout backoff, which does NOT keep it alive), this whole module
 * re-evaluates from scratch on the next wake, `loopRunning` starts false
 * again, and whichever event woke the worker restarts the loop. */
function kickStream() {
  if (loopRunning) return;
  loopRunning = true;
  connectLoop();
}

chrome.alarms.create(ALARM_NAME, { periodInMinutes: 1 });
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name !== ALARM_NAME) return;
  if (!isConnected) kickStream();
});

chrome.runtime.onStartup.addListener(kickStream);
chrome.runtime.onInstalled.addListener(kickStream);

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== PORT_NAME) return;
  ports.add(port);
  kickStream();

  if (lastStart) port.postMessage(lastStart);
  if (lastSegment) port.postMessage(lastSegment);
  if (lastPauseResume) port.postMessage(lastPauseResume);

  port.onDisconnect.addListener(() => {
    ports.delete(port);
    if (chrome.runtime.lastError) {
      logError("port disconnect", chrome.runtime.lastError);
    }
  });

  port.onMessage.addListener((msg) => {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "lastMatch") {
      chrome.storage.session
        .set({ supertonicLastMatch: { segments: msg.segments, matched: msg.matched, url: msg.url, at: Date.now() } })
        .catch((err) => logError("store lastMatch", err));
      reportMatch(msg.segments, msg.matched, msg.session);
    }
  });
});

// The popup's "Reconnect" button re-kicks the stream via an ordinary
// (non-port) runtime message.
chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "reconnect") {
    backoffMs = INITIAL_BACKOFF_MS;
    kickStream();
    return;
  }
  // The popup's "Test paint" button - broadcast straight to the connected
  // pages' painters, never to the server, so it proves the paint path
  // independently of the desktop app.
  if (msg.type === "selftest") {
    broadcast({ event: "selftest" });
  }
});

// --------------------------------------------------------------------------
// "Read this article": one action (shortcut, right-click menu or the popup
// button) finds the page's main text with Readability, selects it on the
// page so paint.js can follow it, and hands it to the desktop app. The app
// passes it to the hotkey lane, which reads it exactly like Ctrl+Alt+S.
// Every trigger is a user gesture, so activeTab covers the injection.
// --------------------------------------------------------------------------

const READ_TEXT_URL = "http://127.0.0.1:7860/api/read-text";
const MENU_ID = "supertonic-read-article";
const BADGE_CLEAR_MS = 4000;

async function badge(tabId, text, color, title) {
  try {
    await chrome.action.setBadgeText({ tabId, text });
    if (color) await chrome.action.setBadgeBackgroundColor({ tabId, color });
    await chrome.action.setTitle({ tabId, title: title || "" });
  } catch (err) {
    // The tab closed meanwhile; a badge on nothing is not worth a report.
  }
}

async function extractArticle(tabId) {
  let results;
  try {
    results = await chrome.scripting.executeScript({
      target: { tabId },
      files: ["Readability.js", "reader.js"],
    });
  } catch (err) {
    logError("inject reader", err);
    return { ok: false, reason: "Chrome does not let extensions read this page." };
  }
  const answer = results && results.length ? results[results.length - 1].result : null;
  return answer && typeof answer === "object"
    ? answer
    : { ok: false, reason: "The page gave no answer." };
}

async function sendToApp(article) {
  let response;
  try {
    response = await fetch(READ_TEXT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: article.text,
        html: article.html || "",
        title: article.title || "",
        url: article.url || "",
      }),
    });
  } catch (err) {
    return { ok: false, reason: "The Supertonic app is not running." };
  }
  if (response.ok) return { ok: true };
  let detail = "HTTP " + response.status;
  try {
    const body = await response.json();
    if (body && body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch (err) {
    // Not JSON; the status code is all there is.
  }
  if (response.status === 503) detail = "The hotkey reader is not running. " + detail;
  return { ok: false, reason: detail };
}

async function readArticle(tabId) {
  if (typeof tabId !== "number") {
    const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    tabId = tab && tab.id;
  }
  if (typeof tabId !== "number") return { ok: false, reason: "No page is open." };

  await badge(tabId, "...", "#666", "Supertonic: finding the article");
  const article = await extractArticle(tabId);
  let result = article;
  if (article.ok) {
    const sent = await sendToApp(article);
    result = sent.ok
      ? {
          ok: true,
          source: article.source,
          selected: article.selected,
          chars: article.text.length,
          title: article.title || "",
        }
      : sent;
  }

  const summary = result.ok
    ? "Reading " + result.chars + " characters" + (result.source === "selection" ? " of your selection." : " of the article.")
    : result.reason;
  await badge(tabId, result.ok ? "ON" : "!", result.ok ? "#2a7" : "#c33", "Supertonic: " + summary);
  setTimeout(() => badge(tabId, "", null, ""), result.ok ? BADGE_CLEAR_MS : BADGE_CLEAR_MS * 2);
  chrome.storage.session
    .set({ supertonicLastRead: { ok: result.ok, summary, at: Date.now() } })
    .catch((err) => logError("store lastRead", err));
  if (!result.ok) console.warn("[supertonic] read article:", result.reason);
  return Object.assign({}, result, { summary });
}

/* Chrome gives the manifest's content scripts only to pages loaded AFTER the
 * extension starts. When it is reloaded or updated, every tab already open
 * keeps the old scripts, and those are cut off: the old content.js has lost
 * its port, so its page never hears a read again and reports "matched 0" -
 * the card opens and nothing lights up until the page is reloaded by hand.
 * So hand the current scripts to every open tab ourselves. A page Chrome will
 * not let us touch (chrome://, the Web Store, a discarded tab) just throws and
 * is skipped; a discarded tab reloads with fresh scripts when it is shown.
 * The old painter left in the page stands down on its own (see paint.js). */
async function injectIntoOpenTabs() {
  const scripts = chrome.runtime.getManifest().content_scripts || [];
  let tabs;
  try {
    tabs = await chrome.tabs.query({});
  } catch (err) {
    logError("list tabs", err);
    return;
  }
  for (const tab of tabs) {
    if (tab.id == null || tab.discarded) continue;
    const target = { tabId: tab.id, allFrames: true };
    for (const cs of scripts) {
      try {
        if (cs.css && cs.css.length) await chrome.scripting.insertCSS({ target, files: cs.css });
        await chrome.scripting.executeScript({ target, files: cs.js, world: cs.world || "ISOLATED" });
      } catch (err) {
        break; // not a page we may script; the next tab
      }
    }
  }
}

chrome.runtime.onInstalled.addListener((details) => {
  // Not on a Chrome update: Chrome restarted, so every tab loaded afresh.
  if (details && details.reason === "chrome_update") return;
  injectIntoOpenTabs();
});

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_ID,
      title: "Read article with Supertonic",
      contexts: ["page", "selection"],
    });
  });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === MENU_ID) readArticle(tab && tab.id);
});

chrome.commands.onCommand.addListener((command, tab) => {
  if (command === "read-article") readArticle(tab && tab.id);
});

// The popup's "Read this page" button. A separate listener, because it
// answers asynchronously and the one above never answers at all.
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.type !== "readArticle") return false;
  readArticle(msg.tabId).then(sendResponse, (err) => {
    logError("read article", err);
    sendResponse({ ok: false, summary: String(err) });
  });
  return true;
});

// --------------------------------------------------------------------------
// Reading speed: the popup slider. It reads and writes the app's own `speed`
// setting, the same one the Quick tab sets. The hotkey reader re-reads
// settings for every sentence, so a new value applies from the next segment.
// POST /api/settings is a patch: sending only `speed` leaves the rest alone.
// --------------------------------------------------------------------------

const SETTINGS_URL = "http://127.0.0.1:7860/api/settings";

async function getSpeed() {
  try {
    const response = await fetch(SETTINGS_URL, { cache: "no-store" });
    if (!response.ok) return { ok: false, reason: "HTTP " + response.status };
    const data = await response.json();
    const speed = Number(data && data.speed);
    return Number.isFinite(speed) ? { ok: true, speed } : { ok: false, reason: "No speed in settings." };
  } catch (err) {
    return { ok: false, reason: "The Supertonic app is not running." };
  }
}

async function setSpeed(speed) {
  speed = Number(speed);
  if (!Number.isFinite(speed)) return { ok: false, reason: "Bad speed." };
  try {
    const response = await fetch(SETTINGS_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ speed }),
    });
    if (response.ok) return { ok: true, speed };
    return { ok: false, reason: "HTTP " + response.status };
  } catch (err) {
    return { ok: false, reason: "The Supertonic app is not running." };
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || (msg.type !== "getSpeed" && msg.type !== "setSpeed")) return false;
  const job = msg.type === "getSpeed" ? getSpeed() : setSpeed(msg.speed);
  job.then(sendResponse, (err) => {
    logError(msg.type, err);
    sendResponse({ ok: false, reason: String(err) });
  });
  return true;
});

// --------------------------------------------------------------------------
// Summary length: the popup's "Sentences / Percent of text" control. It reads
// and writes the app's own settings, so one change applies on every site and
// in the desktop app too. Same patch rule as speed: only these keys are sent.
// --------------------------------------------------------------------------

async function getSummaryLength() {
  try {
    const response = await fetch(SETTINGS_URL, { cache: "no-store" });
    if (!response.ok) return { ok: false, reason: "HTTP " + response.status };
    const data = (await response.json()) || {};
    return {
      ok: true,
      mode: data.summarize_length_mode === "percent" ? "percent" : "fixed",
      sentences: Number(data.summarize_sentences) || 3,
      ratio: Number(data.summarize_ratio) || 0.2,
    };
  } catch (err) {
    return { ok: false, reason: "The Supertonic app is not running." };
  }
}

async function setSummaryLength(msg) {
  const body = { summarize_length_mode: msg.mode === "percent" ? "percent" : "fixed" };
  if (body.summarize_length_mode === "percent") {
    const ratio = Number(msg.ratio);
    if (!Number.isFinite(ratio)) return { ok: false, reason: "Bad percent." };
    body.summarize_ratio = Math.max(0.05, Math.min(0.5, ratio));
  } else {
    const sentences = Math.round(Number(msg.sentences));
    if (!Number.isFinite(sentences)) return { ok: false, reason: "Bad sentence count." };
    body.summarize_sentences = Math.max(1, Math.min(10, sentences));
  }
  try {
    const response = await fetch(SETTINGS_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (response.ok) return { ok: true };
    return { ok: false, reason: "HTTP " + response.status };
  } catch (err) {
    return { ok: false, reason: "The Supertonic app is not running." };
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || (msg.type !== "getSummaryLength" && msg.type !== "setSummaryLength")) return false;
  const job = msg.type === "getSummaryLength" ? getSummaryLength() : setSummaryLength(msg);
  job.then(sendResponse, (err) => {
    logError(msg.type, err);
    sendResponse({ ok: false, reason: String(err) });
  });
  return true;
});

kickStream();
