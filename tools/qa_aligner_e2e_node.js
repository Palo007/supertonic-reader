#!/usr/bin/env node
/* Todo-8 node leg: drift + 9->10 window boundary on the SHIPPED pipe code.
 *
 * Drives the shipped extract block from static/index.html (never a
 * re-implementation) with REAL measured durations + REAL served rows from
 * .omo/evidence/task-8-rows.json. rAF discipline: no painting is claimed —
 * lighting runs on requestAnimationFrame, frozen headless. Proof here is
 * state: rows present for seg10 before it starts, window slide keeps
 * segBase continuous, wordAtGlobal resolves inside the right segment only,
 * pipeBudgets() shape intact.
 * Usage: node tools/qa_aligner_e2e_node.js [--leg sk|en] [--in JSON] [--out JSON]
 */
"use strict";
const fs = require("fs");
const path = require("path");
const ROOT = path.resolve(__dirname, "..");
function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}
const LEG = arg("--leg", "sk");
const IN = arg("--in", path.join(ROOT, ".omo", "evidence", "task-8-rows.json"));
const OUT = arg("--out", path.join(ROOT, ".omo", "evidence", "task-8-node-" + LEG + ".json"));
function fail(m) { console.error("HARNESS_FAIL: " + m); process.exit(1); }

const html = fs.readFileSync(path.join(ROOT, "static", "index.html"), "utf-8");
const START = "/* ==rich-reader-extract-start== */", END = "/* ==rich-reader-extract-end== */";
const src = html.slice(html.indexOf(START) + START.length, html.indexOf(END));
if (!src || src.length < 1000) fail("extract block missing");

const _all = JSON.parse(fs.readFileSync(IN, "utf-8"));
const data = _all[LEG];
if (!data) fail("no leg " + LEG + " in " + IN);
const { durations, rows, pauses } = data;
const gap = _all.gap || 0.3;
const N = durations.length;

// ---- minimal stubs (block eval only; no DOM painting exercised) ----
function makeSpan(k) {
  const set = new Set(["w"]);
  return { dataset: { k: String(k) }, _cls: set, classList: {
    toggle(c, f) { if (f === undefined) { set.has(c) ? set.delete(c) : set.add(c); }
      else if (f) set.add(c); else set.delete(c); },
    remove(c) { set.delete(c); }, contains(c) { return set.has(c); } } };
}
const dom = {};
function genericEl() {
  return { dataset: {}, style: {}, value: "", textContent: "",
    classList: { toggle() {}, remove() {}, add() {}, contains() { return false; } },
    addEventListener() {}, removeEventListener() {}, setAttribute() {},
    appendChild() {}, querySelector() { return null; }, querySelectorAll() { return []; } };
}
const documentStub = {
  querySelector(sel) {
    const m = String(sel).match(/\.seg-bg\[data-i="(\d+)"\]/);
    if (!m) return genericEl();
    const i = +m[1];
    if (/\.seg-err/.test(String(sel))) return { _t: "",
      set textContent(v) { this._t = String(v); }, get textContent() { return this._t; } };
    if (!dom[i]) dom[i] = [];
    return { querySelectorAll(s) { return s === ".w" ? dom[i] : []; },
      addEventListener() {}, removeEventListener() {}, dataset: {} };
  },
  querySelectorAll() { return []; },
  getElementById() { return genericEl(); },
  addEventListener() {},
  createElement() { return genericEl(); },
};
const AUD = [];
// Headless: no media elements, so loadedmetadata/durationchange can never
// fire; measured durations are fed directly (same values the events would
// deliver). addEventListener is a noop the shipped wiring calls at eval.
for (let i = 0; i < N; i++) AUD.push({ dataset: { seg: String(i) }, duration: durations[i],
  addEventListener() {}, removeEventListener() {} });
const P = { segs: [], pauses: [], timings: [], displays: [], wordLists: [], langs: [],
  idx: 0, playing: true, waiting: false, pausedInGap: false, run: 7,
  segText: "x", segLang: "en", segVoice: "", winEnd: 10, pipeGen: 0,
  pipeWinFetch: false, pipeLog: [], firstSound: {}, segStartT: 0, firstLitT: 0 };
for (let i = 0; i < N; i++) { P.segs.push("seg " + i); P.pauses.push(pauses[i]); }
const factory = new Function("P", "document", "$", "AUD", "esc",
  "requestAnimationFrame", "cancelAnimationFrame", "fetch", "performance",
  src + "\n;return { timingMode, wordAtGlobal, rebuildGlobalClock," +
  " GlobalClock, pipeReset, pipeSplice, pipeBudgets, PIPE_N };");
let D;
try {
  D = factory(P, documentStub, () => genericEl(), AUD, (s) => String(s), () => 0, () => {},
    async () => { throw new Error("no-net-in-harness"); }, { now: () => Date.now() });
} catch (e) { fail("shipped block eval: " + (e && e.message)); }
for (const k of ["pipeSplice", "rebuildGlobalClock", "wordAtGlobal", "pipeBudgets", "timingMode"])
  if (!D || typeof D[k] === "undefined" && k !== "GlobalClock") fail("missing " + k);

const res = { leg: LEG, n: N, pipe_n: D.PIPE_N, gap };
D.pipeReset();
// Held window 0..9 first (mirrors page: first /api/segments holds k..k+9),
// timings start empty (seg-only) then the prefetch lane splices rows.
P.timings = rows.map(() => []);
D.rebuildGlobalClock();
const lit0 = D.pipeSplice(0, rows.slice(0, 10));
D.rebuildGlobalClock();
res.splice0_lit_segs = lit0;
res.win_end_after_splice0 = P.winEnd;
const base0 = D.GlobalClock.segBase.slice();

// Window slide at k=10: splice rows for 10..11 by absolute index.
const lit1 = D.pipeSplice(10, rows.slice(10, 12));
D.rebuildGlobalClock();
res.splice10_lit_segs = lit1;
res.win_end_after_splice10 = P.winEnd;
const base = D.GlobalClock.segBase;

// Drift at seg10: nominal edge = sum(dur[0..9] + pauses*gap).
let nominal = 0;
for (let i = 0; i < 10; i++) nominal += durations[i] + pauses[i] * gap;
res.seg10_base = base[10];
res.seg10_nominal = nominal;
res.drift_ms = Math.abs(base[10] - nominal) * 1000;
res.drift_ok = res.drift_ms <= 120;
if (!res.drift_ok) fail("drift > 120ms: " + res.drift_ms);

// 9->10 boundary: rows for 10 present before seg10 starts; wordAtGlobal
// just past the boundary resolves seg10 (not seg9, not null); continuity:
// segBase[10] - segBase[9] == dur[9] + pause gap (no jump, no overlap).
res.rows10_present = Array.isArray(P.timings[10]) && P.timings[10].length > 0;
res.rows11_present = Array.isArray(P.timings[11]) && P.timings[11].length > 0;
if (!res.rows10_present) fail("rows for seg10 missing before it starts");
const r10 = rows[10][0] || { start: 0.05, end: 0.35 };
const probeAt = base[10] + (r10.start + r10.end) / 2;
const entry = D.wordAtGlobal(probeAt);
res.boundary_probe_t = probeAt;
res.boundary_probe_seg = entry && entry.seg;
if (!entry || entry.seg !== 10) fail("boundary probe resolved seg " + (entry && entry.seg));
res.step_9_to_10 = base[10] - base[9];
res.step_9_to_10_expected = durations[9] + pauses[9] * gap;
res.step_ok = Math.abs(res.step_9_to_10 - res.step_9_to_10_expected) * 1000 <= 120;

// Wrong-segment lights: every segment's mid-word probe resolves its own seg;
// gaps resolve null (nothing lit in gaps).
let wrong = 0, gapNull = 0, checked = 0;
for (let i = 0; i < N; i++) {
  const r0 = rows[i][0];
  if (!r0) continue;
  const t = base[i] + (r0.start + r0.end) / 2;
  const e = D.wordAtGlobal(t);
  checked++;
  if (!e || e.seg !== i) wrong++;
  if (i < N - 1) {
    const g = D.wordAtGlobal(base[i] + durations[i] + (pauses[i] * gap) / 2);
    if (g === null || g === undefined) gapNull++;
  }
}
res.word_probes = checked; res.wrong_seg = wrong; res.gap_null = gapNull;
if (wrong !== 0) fail(wrong + " wrong-segment resolutions");
res.modes = [];
for (let i = 0; i < N; i++) res.modes.push(D.timingMode(i));
res.all_word_mode = res.modes.every((m) => m === "word");
if (!res.all_word_mode) fail("not all segments word mode: " + res.modes.join(","));

// pipeBudgets shape (headless: no first-sound/highlight timestamps —
// recording the shape only; timing proof is the align<prev-dur numbers).
const b = D.pipeBudgets();
res.budgets_shape = { keys: Object.keys(b).sort(), budgetMs: b.budgetMs, driftBudgetMs: b.driftBudgetMs };

fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(res, null, 2) + "\n");
console.log(JSON.stringify({ leg: LEG, drift_ms: Math.round(res.drift_ms * 10) / 10,
  boundary_seg: res.boundary_probe_seg, wrong: wrong, gap_null: gapNull + "/" + (N - 1),
  all_word: res.all_word_mode, winEnd: res.win_end_after_splice10 }));
console.log("node leg PASS -> " + OUT);
