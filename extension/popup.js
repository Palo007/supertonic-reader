/* Plain status readout. No framework, and no innerHTML from server data -
 * everything here is either a literal string or written with textContent. */
(function () {
  const statusEl = document.getElementById("status");
  const ageEl = document.getElementById("lastEventAge");
  const typeEl = document.getElementById("lastEventType");
  const matchEl = document.getElementById("lastMatch");
  const noteEl = document.getElementById("note");
  const reconnectEl = document.getElementById("reconnect");
  const selftestEl = document.getElementById("selftest");

  function render(status, lastMatch) {
    status = status || {};
    statusEl.textContent = status.connected ? "Connected" : "Not connected";

    if (status.lastEventAt) {
      const seconds = Math.max(0, Math.round((Date.now() - status.lastEventAt) / 1000));
      ageEl.textContent = "Last event: " + seconds + "s ago";
    } else {
      ageEl.textContent = "Last event: never";
    }

    typeEl.textContent = "Event type: " + (status.lastEvent || "none");

    if (lastMatch && typeof lastMatch.matched === "number" && typeof lastMatch.segments === "number") {
      matchEl.textContent = "Matched " + lastMatch.matched + " of " + lastMatch.segments + " sentences";
    } else {
      matchEl.textContent = "Matched: no data yet";
    }

    noteEl.textContent = "The Supertonic desktop app must be running on this machine.";
  }

  async function refresh() {
    try {
      const data = await chrome.storage.session.get(["supertonicStatus", "supertonicLastMatch"]);
      render(data.supertonicStatus, data.supertonicLastMatch);
    } catch (err) {
      console.error("[supertonic] popup refresh", err);
      render(null, null);
    }
  }

  refresh();

  try {
    chrome.storage.onChanged.addListener((changes, area) => {
      if (area !== "session") return;
      if (!changes.supertonicStatus && !changes.supertonicLastMatch) return;
      refresh();
    });
  } catch (err) {
    // storage.onChanged unavailable - the popup still shows the value from
    // the refresh() call above each time it is opened.
    console.error("[supertonic] popup storage listener", err);
  }

  reconnectEl.addEventListener("click", () => {
    try {
      chrome.runtime.sendMessage({ type: "reconnect" });
    } catch (err) {
      console.error("[supertonic] reconnect click", err);
    }
  });

  const readEl = document.getElementById("read");
  const readNoteEl = document.getElementById("readNote");

  // Show the shortcut Chrome really assigned - the suggested one is refused
  // silently when another extension already holds it.
  try {
    chrome.commands.getAll((commands) => {
      const cmd = (commands || []).find((c) => c.name === "read-article");
      readNoteEl.textContent = cmd && cmd.shortcut
        ? "Shortcut: " + cmd.shortcut
        : "No shortcut. Set one at chrome://extensions/shortcuts";
    });
  } catch (err) {
    console.error("[supertonic] popup commands", err);
  }

  readEl.addEventListener("click", async () => {
    readEl.disabled = true;
    readNoteEl.textContent = "Finding the article...";
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      const result = await chrome.runtime.sendMessage({ type: "readArticle", tabId: tab && tab.id });
      readNoteEl.textContent = (result && result.summary) || "No answer.";
    } catch (err) {
      console.error("[supertonic] read click", err);
      readNoteEl.textContent = "Failed: " + err.message;
    } finally {
      readEl.disabled = false;
    }
  });

  const speedEl = document.getElementById("speed");
  const speedValueEl = document.getElementById("speedValue");
  const speedNoteEl = document.getElementById("speedNote");

  function showSpeed(value) {
    speedValueEl.textContent = Number(value).toFixed(1) + "x";
  }

  // The slider stays disabled until the app answers, so it never shows a
  // made-up value.
  chrome.runtime.sendMessage({ type: "getSpeed" }).then((result) => {
    if (result && result.ok) {
      speedEl.value = result.speed;
      showSpeed(speedEl.value);
      speedEl.disabled = false;
    } else {
      speedNoteEl.textContent = (result && result.reason) || "No answer.";
    }
  }, (err) => {
    console.error("[supertonic] get speed", err);
    speedNoteEl.textContent = "Failed: " + err.message;
  });

  speedEl.addEventListener("input", () => showSpeed(speedEl.value));

  // Save on release, not on every tick of the drag.
  speedEl.addEventListener("change", async () => {
    try {
      const result = await chrome.runtime.sendMessage({ type: "setSpeed", speed: Number(speedEl.value) });
      speedNoteEl.textContent = result && result.ok
        ? "Saved. Applies from the next sentence."
        : "Not saved: " + ((result && result.reason) || "no answer");
    } catch (err) {
      console.error("[supertonic] set speed", err);
      speedNoteEl.textContent = "Not saved: " + err.message;
    }
  });

  // Summary length. Both numbers are kept, so flipping the mode shows the
  // value saved for that mode, not the other one's.
  const lenModeEl = document.getElementById("lenMode");
  const lenValueEl = document.getElementById("lenValue");
  const lenUnitEl = document.getElementById("lenUnit");
  const lenNoteEl = document.getElementById("lenNote");
  const len = { mode: "fixed", sentences: 3, ratio: 0.2 };

  function showLength() {
    lenModeEl.value = len.mode;
    if (len.mode === "percent") {
      lenValueEl.min = "5"; lenValueEl.max = "50"; lenValueEl.step = "5";
      lenValueEl.value = String(Math.round(len.ratio * 100));
      lenUnitEl.textContent = "%";
    } else {
      lenValueEl.min = "1"; lenValueEl.max = "10"; lenValueEl.step = "1";
      lenValueEl.value = String(len.sentences);
      lenUnitEl.textContent = "";
    }
  }

  chrome.runtime.sendMessage({ type: "getSummaryLength" }).then((result) => {
    if (result && result.ok) {
      len.mode = result.mode;
      len.sentences = result.sentences;
      len.ratio = result.ratio;
      showLength();
      lenModeEl.disabled = false;
      lenValueEl.disabled = false;
    } else {
      lenNoteEl.textContent = (result && result.reason) || "No answer.";
    }
  }, (err) => {
    console.error("[supertonic] get summary length", err);
    lenNoteEl.textContent = "Failed: " + err.message;
  });

  async function saveLength() {
    try {
      const result = await chrome.runtime.sendMessage({
        type: "setSummaryLength", mode: len.mode, sentences: len.sentences, ratio: len.ratio,
      });
      lenNoteEl.textContent = result && result.ok
        ? "Saved. Applies on every site."
        : "Not saved: " + ((result && result.reason) || "no answer");
    } catch (err) {
      console.error("[supertonic] set summary length", err);
      lenNoteEl.textContent = "Not saved: " + err.message;
    }
  }

  lenModeEl.addEventListener("change", () => {
    len.mode = lenModeEl.value === "percent" ? "percent" : "fixed";
    showLength();
    saveLength();
  });

  lenValueEl.addEventListener("change", () => {
    const n = Number(lenValueEl.value);
    if (!Number.isFinite(n)) { showLength(); return; }
    if (len.mode === "percent") len.ratio = Math.max(5, Math.min(50, Math.round(n))) / 100;
    else len.sentences = Math.max(1, Math.min(10, Math.round(n)));
    showLength();
    saveLength();
  });

  selftestEl.addEventListener("click", () => {
    try {
      chrome.runtime.sendMessage({ type: "selftest" });
    } catch (err) {
      console.error("[supertonic] selftest click", err);
    }
  });
})();
