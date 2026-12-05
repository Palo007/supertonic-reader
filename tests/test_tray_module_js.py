# -*- coding: utf-8 -*-
"""The tray module, run for real under node against a stubbed Neutralino.

Same arrangement as `tests/test_engine_chip_js.py`: the block between
`/* ==tray-start== */` and `/* ==tray-end== */` is extracted and executed, so
the hide/exit decisions cannot drift from what the page ships.

What these pin (plan todo 4, acceptance a+b):

- the block is marked and calls the documented v6.9.0 API by its literal
  names (`Neutralino.os.setTray`, the three `events.on(...)` names, live
  `.checked` reads);
- under node, with stubbed `Neutralino` + fake checkboxes: the close matrix
  (flag&&trayReady -> hide, else -> exit + POST /api/shutdown), the minimize
  matrix (flag&&trayReady -> hide, else -> no-op), the menu exactly
  [{id:"open"},{text:"-"},{id:"quit"}] with Quit also POSTing /api/shutdown
  before Neutralino.app.exit, dual registration (parse-time call +
  a `ready` echo that is idempotent), the unknown/missing menu ids do nothing,
  the start path creates the tray once and hides once (`startHandled` latch),
  a missing Neutralino (browser) is inert, and turning every flag off drops
  trayReady so the next X exits again;
- `hide()` for the start is NOT reachable from `loadSettings` - that function
  also runs on profile apply, where a re-hide would be a bug (Metis G2).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                   reason="node is not installed")


def _block() -> str:
    start = HTML.index("/* ==tray-start== */")
    return HTML[start:HTML.index("/* ==tray-end== */", start)]


def _loadsettings_body() -> str:
    start = HTML.index("async function loadSettings(")
    return HTML[start:HTML.index("let saveTimer = null;", start)]


def test_the_block_is_marked_and_calls_the_documented_api():
    block = _block()
    assert "/* ==tray-start== */" in HTML
    assert "/* ==tray-end== */" in HTML
    for needle in ("Neutralino.os.setTray",
                   'events.on("windowClose"',
                   'events.on("windowMinimize"',
                   'events.on("trayMenuItemClicked"',
                   ".checked",
                   "menuItems"):
        assert needle in block, needle
    assert "function trayStartHandle(" in block


def test_the_start_hide_is_not_reachable_from_loadsettings():
    """loadSettings re-runs on profile apply; a hide or a tray start there
    would hide the window every time a saved preset is applied."""
    body = _loadsettings_body()
    assert "trayStartHandle" not in body
    assert "trayEnsure" not in body
    assert "hide(" not in body


def test_init_runs_the_start_handler_after_the_first_settings_load():
    start = HTML.index("async function init()")
    end = HTML.index("async function loadSettings(", start)
    body = HTML[start:end]
    assert "trayStartHandle()" in body
    assert body.index("await loadSettings()") < body.index("trayStartHandle()")


def test_the_parse_block_wires_events_before_the_toggle_watchers():
    """A close clicked before `ready` must never be unhandled: the parse-time
    registration is the load-bearing one, the ready echo is the retry."""
    block = _block()
    assert block.index("trayWireEvents();") < block.index('b.addEventListener("change"')


_HARNESS = r"""
// ---- stubs: they MUST exist before the block, which self-wires at parse ----
const rec = { on: [], setTray: [], hide: 0, show: 0, unmin: 0, focus: 0, exit: 0, cleanup: 0, shutdown: 0 };
const boxes = {};
const mkBox = (id) => { boxes[id] = { id: id, checked: false, addEventListener: () => {} }; };
mkBox("minimizeToTray"); mkBox("closeToTray"); mkBox("startToTray");
global.document = { getElementById: (id) => boxes[id] || null };
global.fetch = (url, opts) => {
  if (String(url).indexOf("/api/shutdown") !== -1) {
    rec.shutdown += 1;
    return Promise.resolve({ ok: true, status: 200 });
  }
  return Promise.reject(new Error("unexpected fetch " + url));
};
const nlStub = {
  os: {
    setTray: (opts) => { rec.setTray.push(opts); return Promise.resolve({ success: true }); },
    cleanupTray: () => { rec.cleanup++; },
  },
  window: {
    hide: () => { rec.hide++; },
    show: () => { rec.show++; },
    unminimize: () => { rec.unmin++; },
    focus: () => { rec.focus++; },
  },
  app: { exit: () => { rec.exit++; } },
  events: { on: (name, fn) => { rec.on.push([name, fn]); } },
};
global.Neutralino = nlStub;

__BLOCK__

(async () => {
  const fail = [];
  let n = 0;
  const check = (name, ok, got) => { n++; if (!ok) fail.push(name + " got " + JSON.stringify(got)); };
  const reset = () => { rec.hide = 0; rec.show = 0; rec.unmin = 0; rec.focus = 0; rec.exit = 0; rec.shutdown = 0; };
  const settle = () => new Promise((r) => setTimeout(r, 20));
  const names = () => rec.on.map((p) => p[0]);

  // 1. parse-time registration: the three events exactly once + the ready echo
  check("parse_wires_three_events",
        names().filter((x) => x === "windowClose").length === 1 &&
        names().filter((x) => x === "windowMinimize").length === 1 &&
        names().filter((x) => x === "trayMenuItemClicked").length === 1, names());
  check("ready_echo_registered", names().filter((x) => x === "ready").length === 1, names());
  const readyFn = rec.on.find((p) => p[0] === "ready")[1];
  readyFn();
  check("ready_echo_is_idempotent", rec.on.length === 5, names());

  // 2. the menu: Open, separator, Quit - and the icon
  boxes.closeToTray.checked = true;
  await trayEnsure();
  const call = rec.setTray[0] || {};
  const menu = call.menuItems || [];
  const proj = menu.map((i) => i.id === undefined ? { text: i.text } : { id: i.id });
  check("setTray_called_once", rec.setTray.length === 1, rec.setTray.length);
  check("menu_shape_exact",
        JSON.stringify(proj) === JSON.stringify([{ id: "open" }, { text: "-" }, { id: "quit" }]), proj);
  check("menu_texts_present",
        menu.length === 3 && menu.every((i) => typeof i.text === "string" && i.text.length > 0), menu);
  check("tray_icon", call.icon === "/icon.png", call.icon);

  // 3. the close matrix
  reset();
  trayOnClose();                                   // flag ON + tray ready -> hide
  check("close_hides_when_flag_on_and_tray_ready", rec.hide === 1 && rec.exit === 0, rec);
  trayCleanup();                                   // tray gone (flag still ON)
  reset();
  trayOnClose();                                   // flag ON + no tray -> exit
  await settle();
  check("close_exits_when_tray_gone", rec.hide === 0 && rec.exit === 1, rec);
  check("close_also_shuts_down_python", rec.shutdown === 1, rec);
  boxes.closeToTray.checked = false;               // flag OFF + tray ready -> exit
  boxes.minimizeToTray.checked = true;
  await trayEnsure();
  reset();
  trayOnClose();
  await settle();
  check("close_exits_when_flag_off", rec.hide === 0 && rec.exit === 1, rec);
  check("close_flag_off_also_shuts_down_python", rec.shutdown === 1, rec);

  // 4. the minimize matrix
  reset();
  trayOnMinimize();                                // flag ON + tray ready -> hide
  check("minimize_hides_when_flag_on_and_tray_ready", rec.hide === 1 && rec.exit === 0, rec);
  trayCleanup();
  reset();
  trayOnMinimize();                                // flag ON + no tray -> no-op
  check("minimize_noop_when_tray_gone", rec.hide === 0 && rec.exit === 0, rec);
  boxes.minimizeToTray.checked = false;
  boxes.closeToTray.checked = true;
  await trayEnsure();
  reset();
  trayOnMinimize();                                // flag OFF + tray ready -> no-op
  check("minimize_noop_when_flag_off", rec.hide === 0 && rec.exit === 0, rec);

  // 5. the menu clicks
  reset();
  trayOnMenuItem({ detail: { id: "open" } });
  check("menu_open_restores", rec.show === 1 && rec.unmin === 1 && rec.focus === 1 && rec.exit === 0, rec);
  trayOnMenuItem({ detail: { id: "quit" } });
  await settle();
  check("menu_quit_exits", rec.exit === 1, rec);
  check("menu_quit_shuts_down_python", rec.shutdown === 1, rec);
  reset();
  trayOnMenuItem({ detail: { id: "nope" } });
  trayOnMenuItem({ detail: {} });
  trayOnMenuItem({});
  await settle();
  check("unknown_menu_ids_noop", rec.exit === 0 && rec.hide === 0 && rec.show === 0 && rec.shutdown === 0, rec);

  // 6. the start latch: create + hide once, ever
  boxes.closeToTray.checked = false;
  boxes.minimizeToTray.checked = false;
  boxes.startToTray.checked = true;
  trayCleanup();
  rec.setTray = [];
  reset();
  await trayStartHandle();
  check("start_creates_and_hides", rec.setTray.length === 1 && rec.hide === 1, rec);
  await trayStartHandle();                         // the startHandled latch
  check("start_runs_once", rec.setTray.length === 1 && rec.hide === 1, rec);

  // 7. a browser: everything inert
  const keep = global.Neutralino;
  delete global.Neutralino;
  reset();
  trayOnClose();                                   // startToTray is checked
  check("browser_close_is_inert", rec.hide === 0 && rec.exit === 0, rec);
  global.Neutralino = keep;

  // 8. all flags off -> a cleanup attempt; trayReady drops so X exits again
  boxes.startToTray.checked = false;
  boxes.closeToTray.checked = true;
  await trayEnsure();
  boxes.closeToTray.checked = false;
  rec.cleanup = 0;
  trayAfterToggle();
  check("all_off_cleans_up", rec.cleanup === 1, rec.cleanup);
  reset();
  trayOnClose();
  await settle();
  check("after_cleanup_close_exits", rec.exit === 1 && rec.hide === 0, rec);
  check("after_cleanup_close_shuts_down_python", rec.shutdown === 1, rec);

  // 9. the relink: the library's socket died (sleep/resume). serverOffline
  //    opens our own socket; tray clicks and X arrive on it and the native
  //    calls go out on it - never through the dead library.
  const sent = [];
  let sock = null;
  global.window = { NL_PORT: 5567, NL_TOKEN: "a.conn.c" };
  global.WebSocket = function (url) {
    sock = this; this.url = url; this.readyState = 1; this.h = {};
    this.addEventListener = (k, f) => { this.h[k] = f; };
    this.send = (s) => {
      const m = JSON.parse(s); sent.push(m);
      setTimeout(() => this.h.message({ data: JSON.stringify({ id: m.id, data: { success: true } }) }), 0);
    };
  };
  const offFn = rec.on.find((p) => p[0] === "serverOffline");
  check("relink_server_offline_registered", !!offFn, names());
  offFn[1]();
  await new Promise((r) => setTimeout(r, 600));
  check("relink_socket_opened", !!sock && sock.url === "ws://127.0.0.1:5567?connectToken=conn", sock && sock.url);
  reset();
  sock.h.message({ data: JSON.stringify({ event: "trayMenuItemClicked", data: { id: "open" } }) });
  await settle();
  check("relink_open_shows_over_link",
        sent.map((m) => m.method).join() === "window.show,window.unminimize,window.focus" &&
        sent.every((m) => m.accessToken === "a.conn.c") && rec.show === 0, sent);
  sent.length = 0;
  boxes.closeToTray.checked = true;
  await trayEnsure();
  check("relink_set_tray_over_link", trayReady && sent[0] && sent[0].method === "os.setTray", sent);
  sent.length = 0;
  reset();
  sock.h.message({ data: JSON.stringify({ event: "windowClose" }) });
  await settle();
  check("relink_close_hides_over_link",
        sent.map((m) => m.method).join() === "window.hide" && rec.hide === 0, sent);
  sock.readyState = 3;                             // link gone again -> library path
  reset();
  trayHide();
  check("relink_dead_falls_back_to_library", rec.hide === 1, rec);

  if (fail.length) { console.error("FAILED: " + fail.join(" | ")); process.exit(1); }
  console.log("ok " + n);
})();
"""


@requires_node
def test_the_tray_decisions_under_node(tmp_path):
    harness = tmp_path / "tray_harness.js"
    harness.write_text(_HARNESS.replace("__BLOCK__", _block()), encoding="utf-8")
    proc = subprocess.run([shutil.which("node"), str(harness)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, (
        "the tray module is wrong:\n" + proc.stderr + proc.stdout)
    assert re.match(r"ok \d+", proc.stdout.strip()), proc.stdout


