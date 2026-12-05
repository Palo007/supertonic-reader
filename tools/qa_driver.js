#!/usr/bin/env node
/* 50-probe unit harness for the todo-8 C4 highlight driver
   (plan `.omo/plans/rich-text-input-continuous-reader.md:120-126`).
   Cycle-6 fix: node owns driver probes, Python owns schedule replay —
   this file exercises the SHIPPED JS driver (marker-extracted from
   static/index.html), never a re-implementation. A tools/qa_driver.py
   re-implementation is FORBIDDEN: it would pass without touching the
   shipped driver. Playwright tools/qa_timed_reader.py is the e2e path,
   never "Python through JS".
   Usage: node tools/qa_driver.js --probes 50 [--out <json>]
   Engine provenance (kokoro-timestamped=native via measured divisor 600
   vs supertonic/piper/standard-kokoro=aligner) is a BUILD-time input read
   from tests/fixtures/timing_decision.json below — it decides which path
   produces timings[], never a runtime branch in the driver. */
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}
const EXPECTED = parseInt(arg("--probes", "50"), 10);
const OUT = arg("--out", path.join(ROOT, ".omo", "evidence",
  "task-8-rich-text-input-continuous-reader.json"));

function fail(msg) { console.error("qa_driver: FAILED: " + msg); process.exit(1); }

// ---- 1. extract the shipped driver block (only inside the markers) ----
const htmlPath = path.join(ROOT, "static", "index.html");
const html = fs.readFileSync(htmlPath, "utf-8");
const START = "/* ==rich-reader-extract-start== */";
const END = "/* ==rich-reader-extract-end== */";
const si = html.indexOf(START), ei = html.indexOf(END);
if (si < 0 || ei < 0 || ei <= si) fail("extract markers missing");
const src = html.slice(si + START.length, ei);

// ---- 2. BUILD-time provenance input (never a runtime branch) ----
const decPath = path.join(ROOT, "tests", "fixtures", "timing_decision.json");
const dec = JSON.parse(fs.readFileSync(decPath, "utf-8"));
const kokoro = dec.kokoro_verdict || {};
const aligner = dec.aligner_choice || {};

// ---- 3. minimal DOM stub: spoken .w spans vs display-only chrome ----
function makeSpan(k, cls) {
  const set = new Set(String(cls).split(" ").filter(Boolean));
  return {
    dataset: { k: String(k) },
    _cls: set,
    classList: {
      toggle(c, force) {
        if (force === undefined) { if (set.has(c)) set.delete(c); else set.add(c); }
        else if (force) set.add(c); else set.delete(c);
      },
      remove(c) { set.delete(c); },
      contains(c) { return set.has(c); },
    },
  };
}
// rows[i] = { spoken: [...], chrome: [...] }; querySelectorAll(".w") only
// ever returns spoken spans — chrome carries no .w class (exclusion map).
const rows = {};
function setRow(i, nSpoken, nChrome) {
  const spoken = [], chrome = [];
  for (let k = 0; k < nSpoken; k++) spoken.push(makeSpan(k, "w"));
  for (let c = 0; c < nChrome; c++) chrome.push(makeSpan("c" + c, "seg-lang"));
  rows[i] = { spoken, chrome };
}
const documentStub = {
  querySelector(sel) {
    const m = String(sel).match(/\.seg-bg\[data-i="(\d+)"\]/);
    if (!m) return null;
    const r = rows[+m[1]];
    if (!r) return null;
    return { querySelectorAll(s) { return s === ".w" ? r.spoken : []; } };
  },
  querySelectorAll(sel) {
    if (sel !== ".w.w-on") return [];
    const out = [];
    for (const k of Object.keys(rows))
      for (const s of rows[k].spoken) if (s._cls.has("w-on")) out.push(s);
    return out;
  },
  createElement() { fail("createElement must not run in driver probes"); },
};
const dollarStub = () => null; // $("text") guard at block top-level
const escStub = (s) => String(s).replace(/&/g, "&amp;")
  .replace(/</g, "&lt;").replace(/>/g, "&gt;");
const AUD = []; // measured durations, pushed per scenario
const P = { segs: [], pauses: [], timings: [], displays: [], wordLists: [],
  idx: 0, playing: true, waiting: false, pausedInGap: false, run: 7 };

// ---- 4. load the shipped block + export its hooks ----
const factory = new Function("P", "document", "$", "AUD", "esc",
  "requestAnimationFrame", "cancelAnimationFrame",
  src + "\n;return { timingMode, on_word, onGlobalTime, setWordMark," +
  " clearWordMarks, wordAtGlobal, rebuildGlobalClock, displayHTML, GlobalClock };");
let D;
try {
  D = factory(P, documentStub, dollarStub, AUD, escStub, () => 0, () => {});
} catch (e) { fail("shipped block eval: " + (e && e.message)); }
if (!D || typeof D.on_word !== "function" || typeof D.timingMode !== "function" ||
    typeof D.onGlobalTime !== "function")
  fail("single on_word path missing (timingMode/on_word/onGlobalTime)");

function litCount() { return documentStub.querySelectorAll(".w.w-on").length; }
function litK(i) {
  const r = rows[i]; if (!r) return [];
  return r.spoken.filter(s => s._cls.has("w-on")).map(s => +s.dataset.k);
}
function chromeLit() {
  let n = 0;
  for (const k of Object.keys(rows))
    for (const s of rows[k].chrome) if (s._cls.has("w-on")) n++;
  return n;
}
// wordAtGlobal returns entry or null; tests call the single path onGlobalTime.
function at(t) { D.onGlobalTime(t); }
function entryAt(t) {
  const map = D.GlobalClock.map;
  for (let j = 0; j < map.length; j++)
    if (t >= map[j].gStart && t < map[j].gEnd) return map[j];
  return null;
}

// ---- 5. scenario A: word path (kokoro-native synthetic, divisor-600 math
// note: synthetic spans only — measured 600 lives in engine code, todo-2) +
// seg-only middle segment (aligner NO-GO shape: timings[1] = []) ----
function scenarioA() {
  for (const k of Object.keys(rows)) delete rows[k];
  AUD.length = 0;
  AUD.push({ dataset: { seg: "0" }, duration: 1.0 },
           { dataset: { seg: "1" }, duration: 0.5 },
           { dataset: { seg: "2" }, duration: 0.8 });
  P.segs = ["Alpha beta gamma", "plain segment", "delta eps"];
  P.pauses = [1, 1, 1];
  P.timings = [
    [{ w: "Alpha", start: 0, end: 0.3 }, { w: "beta", start: 0.3, end: 0.7 },
     { w: "gamma", start: 0.7, end: 1.0 }],
    [],
    [{ w: "delta", start: 0.1, end: 0.4 }, { w: "eps", start: 0.4, end: 0.9 }],
  ];
  setRow(0, 3, 2); setRow(1, 2, 1); setRow(2, 2, 1);
  D.rebuildGlobalClock();
  // segBase = [0, 1.3, 2.1] (measured durs + 1x0.3 gap); globals seg0:
  // [0,0.3) [0.3,0.7) [0.7,1.0); seg2: [2.2,2.5) [2.5,3.0).
}
scenarioA(); // routing probes below assume the word-path scenario is loaded

// ---- 6. the 50 probes ----
const probes = [];
function t(name, fn) { probes.push({ name, fn }); }
function eq(a, b) {
  return JSON.stringify(a) === JSON.stringify(b);
}
function assert(c, why) { if (!c) throw new Error(why); }

// routing (4)
t("timingMode(0)==word", () => assert(D.timingMode(0) === "word", "seg0"));
t("timingMode(1)==seg", () => assert(D.timingMode(1) === "seg", "seg1"));
t("timingMode(2)==word", () => assert(D.timingMode(2) === "word", "seg2"));
t("timingMode(9)==seg-no-throw", () => assert(D.timingMode(9) === "seg", "oob"));
// seg0 boundaries (10) — happy: clock exactly on start lights starting word
t("t=0.0 lights (0,0)", () => { scenarioA(); at(0.0);
  assert(eq(litK(0), [0]) && litCount() === 1, "start"); });
t("t=0.15 holds (0,0)", () => { at(0.15); assert(eq(litK(0), [0]), "mid0"); });
t("t=0.2999 holds (0,0)", () => { at(0.2999); assert(eq(litK(0), [0]), "edge"); });
t("t=0.3 lights (0,1)", () => { at(0.3); assert(eq(litK(0), [1]), "b1"); });
t("t=0.5 holds (0,1)", () => { at(0.5); assert(eq(litK(0), [1]), "mid1"); });
t("t=0.6999 holds (0,1)", () => { at(0.6999); assert(eq(litK(0), [1]), "edge1"); });
t("t=0.7 lights (0,2)", () => { at(0.7); assert(eq(litK(0), [2]), "b2"); });
t("t=0.85 holds (0,2)", () => { at(0.85); assert(eq(litK(0), [2]), "mid2"); });
t("t=0.9999 holds (0,2)", () => { at(0.9999); assert(eq(litK(0), [2]), "edge2"); });
t("t=1.0 end-exclusive null", () => { assert(entryAt(1.0) === null, "end"); at(1.0);
  assert(litCount() === 0, "cleared"); });
// seg-only seg1 (5)
t("t=1.3 seg null", () => { assert(entryAt(1.3) === null, "s1"); });
t("t=1.55 seg null", () => { assert(entryAt(1.55) === null, "s1mid"); });
t("onGlobalTime(1.55) zero-lit", () => { at(1.55); assert(litCount() === 0, "lit"); });
t("seg1 row never lit", () => { at(1.7); assert(eq(litK(1), []), "row1"); });
t("row1 chrome never lit", () => { assert(chromeLit() === 0, "chrome1"); });
// seg2 incl. lead-in unknown (8)
t("t=2.2 lights (2,0)", () => { at(2.2); assert(eq(litK(2), [0]), "s2"); });
t("t=2.35 holds (2,0)", () => { at(2.35); assert(eq(litK(2), [0]), "s2m"); });
t("t=2.4999 holds (2,0)", () => { at(2.4999); assert(eq(litK(2), [0]), "s2e"); });
t("t=2.5 lights (2,1)", () => { at(2.5); assert(eq(litK(2), [1]), "s2b"); });
t("t=2.75 holds (2,1)", () => { at(2.75); assert(eq(litK(2), [1]), "s2m1"); });
t("t=2.9999 holds (2,1)", () => { at(2.9999); assert(eq(litK(2), [1]), "s2e1"); });
t("t=3.0 null", () => { assert(entryAt(3.0) === null, "s2end"); });
t("t=2.15 lead-in null-never-guess", () => { assert(entryAt(2.15) === null, "lead");
  at(2.15); assert(litCount() === 0, "leadlit"); });
// gaps + unknown (6)
t("gap t=1.05 null", () => { assert(entryAt(1.05) === null, "gap"); });
t("on_word(null) clears lit word", () => { at(0.0);
  assert(litCount() === 1, "pre"); D.on_word(null); assert(litCount() === 0, "clr"); });
t("t=999 unknown null", () => { assert(entryAt(999) === null, "far"); at(999);
  assert(litCount() === 0, "farlit"); });
t("t=-0.5 unknown null", () => { assert(entryAt(-0.5) === null, "neg"); at(-0.5);
  assert(litCount() === 0, "neglit"); });
t("seg-mode entry rejected", () => { at(0.0); D.on_word({ seg: 1, k: 0 });
  assert(litCount() === 0, "segrej"); });
t("valid entry lights (0,1)", () => { D.on_word({ seg: 0, k: 1 });
  assert(eq(litK(0), [1]) && litK(2).length === 0, "single"); });
// chrome exclusion (5)
t("chrome never w-on", () => { at(0.0); assert(chromeLit() === 0, "chrome"); });
t(".w set == spoken count", () => {
  assert(documentStub.querySelector('.seg-bg[data-i="0"]').querySelectorAll(".w").length === 3, "wset"); });
t("displayHTML wraps spoken words", () => { P.displays[7] = "Hello, world!";
  const out = D.displayHTML(7);
  assert((out.match(/class="w"/g) || []).length === 2, "dhtml:" + out); });
t("displayHTML heading marker not a word", () => { P.displays[7] = "# Title";
  const out = D.displayHTML(7);
  assert((out.match(/class="w"/g) || []).length === 1, "head:" + out); });
t("displayHTML bullet not a word", () => { P.displays[7] = "- item one";
  const out = D.displayHTML(7);
  assert((out.match(/class="w"/g) || []).length === 2, "bul:" + out); });
// NO-GO empty timings[] (6) — LIVE path: seg bg only, zero lit, no exception
t("empty rebuild map empty", () => { P.timings = []; D.rebuildGlobalClock();
  assert(D.GlobalClock.map.length === 0, "map"); });
t("empty timingMode seg", () => { assert(D.timingMode(0) === "seg" &&
  D.timingMode(2) === "seg", "modes"); });
t("empty t=0.0 zero-lit", () => { at(0.0); assert(litCount() === 0, "e0"); });
t("empty t=0.5 zero-lit", () => { at(0.5); assert(litCount() === 0, "e5"); });
t("empty tick-guard skips path", () => { assert(D.GlobalClock.map.length === 0, "g");
  at(2.5); assert(litCount() === 0, "glit"); });
t("restore scenario map==5", () => { scenarioA();
  assert(D.GlobalClock.map.length === 5, "map5"); });
// provenance + shape + single-path API (6)
t("kokoro SWAP divisor 600", () => {
  assert(kokoro.verdict === "SWAP" && /600/.test(kokoro.reason || ""), "kokoro"); });
t("aligner NO-GO recorded", () => { assert(aligner.verdict === "NO-GO", "align"); });
t("todo-5 locked shape", () => { scenarioA();
  for (const list of P.timings) for (const e of list)
    assert(typeof e.w === "string" && isFinite(+e.start) && isFinite(+e.end) &&
      +e.end >= +e.start, "shape"); });
t("no ratio fallback in block", () => {
  const code = src.replace(/\/\*[\s\S]*?\*\//g, ""); // history comments excluded
  assert(!/stepWordClock|startWordClock|cancelWordClock/.test(code), "banned");
  assert(!/currentTime\s*\//.test(code), "ratio"); });
t("single-path API present", () => {
  assert(typeof D.on_word === "function" && typeof D.timingMode === "function" &&
    typeof D.onGlobalTime === "function", "api"); });
t("no cross-seg leak", () => { scenarioA(); at(0.3);
  assert(eq(litK(0), [1]) && litK(2).length === 0 && chromeLit() === 0, "leak"); });

// ---- 7. run ----
if (probes.length !== EXPECTED)
  fail("probe count " + probes.length + " != --probes " + EXPECTED);
let passed = 0; const failures = [];
for (const p of probes) {
  try { p.fn(); passed++; console.log("ok - " + p.name); }
  catch (e) { failures.push(p.name + ": " + (e && e.message)); console.log("FAIL - " + p.name); }
}
const evidence = {
  task: "todo-8 C4 highlight driver",
  at: new Date().toISOString(),
  probes: probes.length, passed, failed: failures.length, failures,
  boundary: "clock exactly on start lights starting word ([start,end) intervals)",
  empty_timings: "seg-only, zero .w-on, no exception (aligner NO-GO live path)",
  provenance_build_time: { kokoro_verdict: kokoro.verdict,
    kokoro_divisor_note: "600 (never 80)", aligner_verdict: aligner.verdict },
  exclusion_map: "seg chrome (.seg-bg/.seg-lang/.seg-err/.on/.ready), mdLite " +
    "shells (.md-h/.md-q/.md-li), flow shells (article/ul/blockquote/h/p), " +
    "server-stripped noise (fences/bullets/tables/urls/paths) — never .w",
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(evidence, null, 2) + "\n");
console.log("qa_driver: " + passed + "/" + probes.length + " probes, evidence " + OUT);
process.exit(failures.length ? 1 : 0);
