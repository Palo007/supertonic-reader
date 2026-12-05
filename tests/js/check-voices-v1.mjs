// Todo 1 behavioural check - runs the REAL scope logic lifted out of
// static/index.html against a measured-shape fixture. Verifies the three
// states' row counts, that the catalogue half excludes installed Piper packs
// (176 - 5 = 171), the three-way pack filter, and the localStorage round-trip
// including the third value, which is the one a two-value restore drops.
//
// LOGIC and REAL_PACKS_FILTER are substituted by the python test that extracts
// them from the served HTML, so this harness never re-implements the code it
// is checking.
'use strict';
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)   // require.cache busting per scope

// The python test extracts the REAL functions out of static/index.html and
// writes them to a JSON file, so this harness can never drift from the app.
const SRC = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const LOGIC = SRC.logic;
const GRID_LOGIC = SRC.grid;
const PACKS_LOGIC = SRC.packs;

function makeDom(saved) {
  const store = {};
  if (saved !== undefined) store['tts.voiceScope'] = saved;
  const el = { value: saved === undefined ? 'installed' : saved };
  const out = {};                              // what the real code wrote
  const dom = {
    store,
    out,
    get grid() { return out.grid; },
    get count() { return out.count; },
    get packsList() { return out.packsList; },
    get chips() { return out.chips; },
    $: (id) => {
      if (id === 'vScope') return el;
      if (id === 'vCount') return { set textContent(v) { out.count = v; } };
      if (id === 'voiceGrid') return {
        // The button objects are built ONCE per render and handed out again on
        // every later querySelectorAll: the real code wires onclick during the
        // render, and the harness clicks afterwards. Returning fresh objects
        // each call would hand the harness a button nobody ever wired.
        set innerHTML(v) {
          out.grid = v;
          out.buttons = [];
          const re = /data-act="vgroup-toggle"[^>]*?data-group="([^"]+)"/g;
          let m;
          while ((m = re.exec(String(v))) !== null) {
            out.buttons.push({ dataset: { group: m[1] }, onclick: null });
          }
        },
        // NOT [] for the group toggles: the real code wires onclick on every
        // [data-act="vgroup-toggle"] it finds, and the harness clicks the button
        // it finds. An empty list would let a broken wiring pass, because
        // nothing would ever be attached to click.
        querySelectorAll: (sel) => (
          String(sel).indexOf('vgroup-toggle') < 0 ? [] : (out.buttons || [])
        ),
      };
      if (id === 'packsMeta') return { set innerHTML(v) { out.packsMeta = v; } };
      if (id === 'packsList') return {
        set innerHTML(v) { out.packsList = v; },
        querySelectorAll: () => [],
      };
      // every other element the real renderVoiceGrid touches. `fields` are
      // STABLE objects: the harness sets vSearch and calls renderVoiceGrid again
      // to prove a folded group survives a re-render caused by another filter,
      // which needs the value to still be there on the second render.
      if (id === 'vSearch' || id === 'vEngine' || id === 'vSort') {
        if (!dom.fields) dom.fields = {};
        if (!(id in dom.fields)) dom.fields[id] = { value: '' };
        return dom.fields[id];
      }
      // todo 4: the Quick-tab voice box, the sort's tier 0. It is STABLE across
      // renders for the same reason vSearch is: the real one is a <select> whose
      // value survives the Voices tab being re-rendered underneath it, and a
      // fresh {} per call would make tier 0 empty on every render after the
      // first. Default is the measured `voice` in clipboard.json.
      if (id === 'voice') {
        if (!dom.fields) dom.fields = {};
        if (!('voice' in dom.fields))
          dom.fields[id] = { value: 'kokoro:af_sarah' };
        return dom.fields[id];
      }
      // todo 3: the hidden <input> that holds the selected language. Stable
      // across renders, exactly like the real one - it is the single value the
      // chips write and renderVoiceGrid reads.
      if (id === 'vLang') {
        if (!dom.fields) dom.fields = {};
        if (!(id in dom.fields)) dom.fields[id] = { value: '' };
        return dom.fields[id];
      }
      if (id === 'vLangChips') {
        return {
          set innerHTML(v) {
            out.chips = v;
            out.chipButtons = [];
            const re = /data-act="vlang-chip"[^>]*?data-lang="([^"]*)"/g;
            let m;
            while ((m = re.exec(String(v))) !== null) {
              // `focus` is here because setVoiceLang calls it after a re-render:
              // the real code is putting the caret back on the chip the user just
              // pressed, and a stub without focus() would throw instead of
              // letting the rest of the assertion run.
              out.chipButtons.push({ dataset: { lang: m[1] }, onclick: null, focus() {} });
            }
          },
          // NOT []: the real code wires onclick on every chip it draws, and the
          // harness clicks the chips it finds. An empty list would let a broken
          // wiring pass, because nothing would ever be attached to click.
          querySelectorAll: (sel) => (
            String(sel).indexOf('vlang-chip') < 0 ? [] : (out.chipButtons || [])
          ),
        };
      }
      return { value: '', addEventListener: () => {}, style: {},
               querySelectorAll: () => [], classList: { add: () => {} } };
    },
    localStorage: {
      setItem: (k, v) => { store[k] = v; },
      getItem: (k) => (k in store ? store[k] : null),
    },
  };
  return dom;
}

// todo 4 replaced the invented `k0..k53` voice ids with the MEASURED ones. That
// is not cosmetic: the harness's own `VOICES` stub claimed the in-use voice was
// `kokoro:af_sarah`, a row that did not exist in the fixture, so every "recently
// used" assertion would have passed against a row that was never on the page.
// The real ids also keep the older assertions' NUMBERS intact - the old search
// "k1" matched k1,k10..k19 (11 rows, all English, all Kokoro) and the real
// "af_" matches af_alloy..af_sky, also 11 English Kokoro rows.
//
// todo 3: the per-voice `languages` are the MEASURED ones, not a placeholder,
// because the chip counts are only worth asserting if they come out of real
// data. The distribution reproduces the live inventory exactly:
//   supertonic 12 voices x the same 31 languages, piper 4 en + 1 sk,
//   kokoro 28 en / 8 zh / 5 ja / 4 hi / 3 es / 3 pt / 2 it / 1 fr
// which yields en 44, ja 17, hi 16, es 15, pt 15, it 14, fr 13, sk 13 ... and
// 32 languages in total - the numbers the plan's acceptance names.
// todo 4: Kokoro's 54 rows are listed explicitly rather than generated from a
// distribution, because a GENERATED list would put the languages in a
// convenient-but-fake order and the Language sort would then be asserting
// against an artefact of the generator rather than against the real order.
// todo 5: the card body is real, so the fixture voices now carry the fields the
// card READS. Without them the card rendered hollow - no licence rows, no
// badges, no mix - and every todo 5 assertion would have passed against a card
// that could not exist. All of it is measured off the running app's
// /api/config (2026-09-26), not invented:
//   * KOKORO  54 rows, all `Apache-2.0 / Apache-2.0` weights+voice, redistributable.
//   * SUPER   12 rows, all `unknown / unknown` weights+voice and therefore
//     redistributable:false - which is why the "check licence" badge is REAL
//     here and not a hypothetical. The 2 mixes carry their recipe.
//   * PIPER    5 rows, `MIT / public domain`; lessac-high and lessac-medium are
//     `MIT / custom` and so redistributable:false, the other three are not.
// The licence note strings are kept verbatim because the acceptance is that the
// codes, urls and tooltips are byte-identical to what the card showed before.
const LIC_KOKORO = {
  app: { code: 'see LICENSE', url: '', notes: '' },
  runtime: { code: 'MIT', url: 'https://github.com/thewh1teagle/kokoro-onnx',
             notes: 'kokoro-onnx; onnxruntime underneath it is MIT' },
  weights: { code: 'Apache-2.0', url: 'https://huggingface.co/hexgrad/Kokoro-82M',
             notes: 'Kokoro-82M' },
  voice: { code: 'Apache-2.0', url: 'https://huggingface.co/hexgrad/Kokoro-82M',
           notes: 'no separate voice packs; all 54 ship in one file' },
};
const LIC_SUPER = {
  app: { code: 'see LICENSE', url: '', notes: '' },
  runtime: { code: 'MIT', url: 'https://github.com/microsoft/onnxruntime',
             notes: 'onnxruntime' },
  weights: { code: 'unknown', url: 'https://github.com/supertone-inc/supertonic',
             notes: 'verify before item 12 offers this for download' },
  voice: { code: 'unknown', url: 'https://github.com/supertone-inc/supertonic',
           notes: 'ships with the weights; no separate voice pack' },
};
const LIC_PIPER = {
  app: { code: 'see LICENSE', url: '', notes: '' },
  runtime: { code: 'GPL-3.0-or-later', url: 'https://github.com/OHF-Voice/piper1-gpl',
             notes: 'piper-tts; onnxruntime underneath it is MIT' },
  weights: { code: 'MIT', url: 'https://huggingface.co/rhasspy/piper-voices',
             notes: 'the Piper checkpoint; the training data has its own licence, see voice' },
  voice: { code: 'public domain', url: '',
           notes: 'dataset licence, from the voice\'s MODEL_CARD' },
};
// The two Piper rows whose Voice licence is `custom`, not `public domain` - so
// `redistributable` is false for them and for nothing else in Piper. Measured:
// 14 of the 71 are false, 12 Supertonic + these 2.
const LIC_PIPER_CUSTOM = Object.assign({}, LIC_PIPER, {
  voice: { code: 'custom', url: '',
           notes: 'dataset licence, from the voice\'s MODEL_CARD' },
});
const MIX_RECIPES = {
  'M5+F1@30': { a: 'M5', b: 'F1', pct: 30 },   // label "test1"
  'M2+F1@30': { a: 'M2', b: 'F1', pct: 30 },   // label "aa" - the in-use Slovak voice
};
const KOKORO = [
  ['af_alloy', 'Alloy (American en, female)', 'en'],
  ['af_aoede', 'Aoede (American en, female)', 'en'],
  ['af_bella', 'Bella (American en, female)', 'en'],
  ['af_heart', 'Heart (American en, female)', 'en'],
  ['af_jessica', 'Jessica (American en, female)', 'en'],
  ['af_kore', 'Kore (American en, female)', 'en'],
  ['af_nicole', 'Nicole (American en, female)', 'en'],
  ['af_nova', 'Nova (American en, female)', 'en'],
  ['af_river', 'River (American en, female)', 'en'],
  ['af_sarah', 'Sarah (American en, female)', 'en'],
  ['af_sky', 'Sky (American en, female)', 'en'],
  ['am_adam', 'Adam (American en, male)', 'en'],
  ['am_echo', 'Echo (American en, male)', 'en'],
  ['am_eric', 'Eric (American en, male)', 'en'],
  ['am_fenrir', 'Fenrir (American en, male)', 'en'],
  ['am_liam', 'Liam (American en, male)', 'en'],
  ['am_michael', 'Michael (American en, male)', 'en'],
  ['am_onyx', 'Onyx (American en, male)', 'en'],
  ['am_puck', 'Puck (American en, male)', 'en'],
  ['am_santa', 'Santa (American en, male)', 'en'],
  ['bf_alice', 'Alice (British en, female)', 'en'],
  ['bf_emma', 'Emma (British en, female)', 'en'],
  ['bf_isabella', 'Isabella (British en, female)', 'en'],
  ['bf_lily', 'Lily (British en, female)', 'en'],
  ['bm_daniel', 'Daniel (British en, male)', 'en'],
  ['bm_fable', 'Fable (British en, male)', 'en'],
  ['bm_george', 'George (British en, male)', 'en'],
  ['bm_lewis', 'Lewis (British en, male)', 'en'],
  ['ef_dora', 'Dora (es, female)', 'es'],
  ['em_alex', 'Alex (es, male)', 'es'],
  ['em_santa', 'Santa (es, male)', 'es'],
  ['ff_siwis', 'Siwis (fr, female)', 'fr'],
  ['hf_alpha', 'Alpha (hi, female)', 'hi'],
  ['hf_beta', 'Beta (hi, female)', 'hi'],
  ['hm_omega', 'Omega (hi, male)', 'hi'],
  ['hm_psi', 'Psi (hi, male)', 'hi'],
  ['if_sara', 'Sara (it, female)', 'it'],
  ['im_nicola', 'Nicola (it, male)', 'it'],
  ['jf_alpha', 'Alpha (ja, female)', 'ja'],
  ['jf_gongitsune', 'Gongitsune (ja, female)', 'ja'],
  ['jf_nezumi', 'Nezumi (ja, female)', 'ja'],
  ['jf_tebukuro', 'Tebukuro (ja, female)', 'ja'],
  ['jm_kumo', 'Kumo (ja, male)', 'ja'],
  ['pf_dora', 'Dora (Brazilian pt, female)', 'pt'],
  ['pm_alex', 'Alex (Brazilian pt, male)', 'pt'],
  ['pm_santa', 'Santa (Brazilian pt, male)', 'pt'],
  ['zf_xiaobei', 'Xiaobei (zh, female)', 'zh'],
  ['zf_xiaoni', 'Xiaoni (zh, female)', 'zh'],
  ['zf_xiaoxiao', 'Xiaoxiao (zh, female)', 'zh'],
  ['zf_xiaoyi', 'Xiaoyi (zh, female)', 'zh'],
  ['zm_yunjian', 'Yunjian (zh, male)', 'zh'],
  ['zm_yunxi', 'Yunxi (zh, male)', 'zh'],
  ['zm_yunxia', 'Yunxia (zh, male)', 'zh'],
  ['zm_yunyang', 'Yunyang (zh, male)', 'zh'],
];
// The 12 Supertonic rows as measured, including the two saved mixes. Note the
// two mix LABELS - "test1" and "aa" - are user-chosen and sort nowhere near
// their ids (M5+F1@30, M2+F1@30), which is exactly why A-Z sorts the label.
const SUPER = [
  ['M1', 'Male 1'], ['M2', 'Male 2'], ['M3', 'Male 3'], ['M4', 'Male 4'],
  ['M5', 'Male 5'], ['F1', 'Female 1'], ['F2', 'Female 2'], ['F3', 'Female 3'],
  ['F4', 'Female 4'], ['F5', 'Female 5'],
  ['M5+F1@30', 'test1'], ['M2+F1@30', 'aa'],
];
// The 5 Piper rows with their real per-voice last_used. The two never-used
// ones keep "" on purpose: a never-used pack must sort LAST, not first.
const PIPER = [
  ['en_US-john-medium', 'john (English, medium)', 'en', ''],
  ['en_US-kathleen-low', 'kathleen (English, low)', 'en', ''],
  ['en_US-lessac-high', 'lessac (English, high)', 'en', '2026-09-19T11:27:49+00:00'],
  ['en_US-lessac-medium', 'lessac (English, medium)', 'en', '2026-09-20T09:23:56+00:00'],
  ['sk_SK-lili-medium', 'lili (Slovak, medium)', 'sk', '2026-09-26T18:26:03+00:00'],
];
const SUPER_LANGS = ['sk','cs','en','de','pl','hu','uk','ru','ar','bg','da','el',
  'es','et','fi','fr','hi','hr','id','it','ja','ko','lt','lv','nl','pt','ro',
  'sl','sv','tr','vi'];
const ENGINES = [
  { id: 'kokoro', label: 'Kokoro', version: '1.0', ready: true, loaded: true,
    capabilities: {},
    // gender/sample_rate are the measured per-voice values for Kokoro; the label
    // already carries the human name and gender ("Alloy (American en, female)"),
    // so gender is read back out of it rather than invented a second time.
    voices: KOKORO.map(([id, label, lang]) =>
      ({ id, name: 'kokoro:' + id, label, languages: [lang],
         gender: /female/.test(label) ? 'female' : 'male',
         sample_rate: 24000, licences: LIC_KOKORO, redistributable: true })) },
  { id: 'supertonic', label: 'Supertonic', version: '2.0', ready: true, loaded: true,
    capabilities: {},
    voices: SUPER.map(([id, label]) =>
      ({ id, name: 'supertonic:' + id, label, languages: SUPER_LANGS.slice(),
         gender: 'male', sample_rate: 44100, licences: LIC_SUPER,
         redistributable: false,
         // A mix is one of these cards, with its own recipe. Only the two saved
         // mixes carry one - the other ten rows are plain voices.
         mix: MIX_RECIPES[id] || null })) },
  { id: 'piper', label: 'Piper', version: '1.0', ready: true, loaded: true,
    capabilities: {},
    voices: PIPER.map(([id, label, lang]) =>
      ({ id, name: 'piper:' + id, label, languages: [lang],
         gender: 'unknown', sample_rate: 22050,
         // Measured: lessac-high and lessac-medium carry a `custom` dataset
         // licence, so those two - and only those two - are redistributable:false.
         licences: /lessac-(high|medium)/.test(id) ? LIC_PIPER_CUSTOM : LIC_PIPER,
         redistributable: !/lessac-(high|medium)/.test(id),
         mix: null })) },
];
// The 171 MISSING catalogue packs, spread over the real 52-language manifest so
// the catalogue half's chip numbers are meaningful too. These are the measured
// counts for state != "installed" - note there is NO `sk` in this map, and that
// is not an omission: the one Slovak Piper pack (sk_SK-lili-medium) is already
// installed, so "Not installed" really does have nothing in Slovak. A chip set
// that invented an sk row here would be promising a download that cannot exist.
const PACK_LANGS = { en: 34, de: 10, nl: 10, es: 9, fr: 7, fa: 5, pl: 5, pt: 5,
  uk: 5, is: 4, it: 4, ru: 4, zh: 4, ca: 3, cs: 3, el: 3, hi: 3, hu: 3, kk: 3,
  ne: 3, sv: 3, te: 3, vi: 3, ar: 2, cy: 2, eu: 2, fi: 2, ml: 2, no: 2, ur: 2,
  bg: 1, bn: 1, da: 1, et: 1, he: 1, hy: 1, id: 1, ja: 1, ka: 1, ko: 1, ku: 1,
  lb: 1, lv: 1, mr: 1, ro: 1, sl: 1, sq: 1, sr: 1, sw: 1, th: 1, tr: 1 };
// todo 4: the first language this map is written in. The catalogue rows are
// generated in that order, so it is what the catalogue's OWN order starts with -
// and an A-Z by label would start with "ar" instead. Recorded as a value rather
// than hard-coded in the assertion so the assertion cannot drift from the map.
const PACK_LANGS_FIRST = Object.keys(PACK_LANGS)[0];
const MISSING_PACKS = [];
for (const [lang, n] of Object.entries(PACK_LANGS))
  for (let i = 0; i < n; i++)
    MISSING_PACKS.push({ id: `cat-${lang}-${i}`, kind: 'voice', state: 'missing',
      engine: 'piper', label: `Piper - ${lang} ${i}`, voices: [`${lang}_${i}`],
      languages: [lang] });
// todo 4: the pack fixture now carries the pack ids AND `last_used` the sort
// reads. Two shapes, both measured off /api/packs:
//   * the two BUILT-IN engines are `kind: "engine"` packs whose id is the bare
//     engine id, and every one of their voices shares that single timestamp -
//     which is exactly the caveat the sort's comment has to state out loud;
//   * each Piper voice is its own `kind: "voice"` pack whose id is byte-equal to
//     the voice's `name`, so a Piper voice can be dated exactly.
// The two never-used Piper packs keep last_used: "" so the "never sorts last"
// rule is exercised rather than assumed. The engine timestamps are ordered
// supertonic > kokoro > the newest Piper voice, so a "recent" assertion that
// only ever saw one engine could not tell the tiers apart.
const PACKS = {
  packs: [
    { id: 'supertonic', kind: 'engine', state: 'installed', engine: 'supertonic',
      languages: SUPER_LANGS.slice(), last_used: '2026-09-26T18:30:35+00:00' },
    { id: 'kokoro', kind: 'engine', state: 'installed', engine: 'kokoro',
      languages: ['en'], last_used: '2026-09-26T18:30:11+00:00' },
    ...PIPER.map(([id, , lang, lastUsed]) => ({
      id: 'piper:' + id, kind: 'voice', state: 'installed', engine: 'piper',
      languages: [lang], last_used: lastUsed })),
    ...MISSING_PACKS,
    { id: 'llm-a', kind: 'model', state: 'missing', engine: 'local-llm', languages: [] },
    { id: 'llm-b', kind: 'model', state: 'partial', engine: 'local-llm', languages: [] },
  ],
  offline: false, busy: false,
};

const STUBS = `
  const ENGINES = ${JSON.stringify(ENGINES)};
  const PACKS = ${JSON.stringify(PACKS)};
  const MODELS = null;
  const VOICES_CFG = { engines: ENGINES };
  // todo 3: the in-use languages, from clipboard.json's \`voices\` map - the real
  // app holds this in the module-level VOICES (static/index.html:2068), and it is
  // what guarantees an in-use language is reachable without being in the widest 12.
  const VOICES = { en: 'kokoro:af_sarah', sk: 'supertonic:M2+F1@30' };
  const esc = (s) => String(s);
  const fmtBytes = (n) => n + ' B';
  const engineCapsSummary = () => '';
  // todo 5: voiceCardHtml and licRow used to be stubs here, and the harness
  // counted cards without ever looking inside one - which is precisely where
  // this todo's acceptance lives (the four rows behind the disclosure, and the
  // in-use badges). Both are now EXTRACTED REAL from the served page by
  // tests/test_voices_tab_v1.py::_extracted_sources, together with isMixVoice,
  // fmtKHz, voiceInUseLangs and voiceInUseBadge, so a stub can no longer answer
  // a question about the card. "esc" stays the trivial String() the earlier
  // todos used: the harness asserts STRUCTURE, and the escaping itself is
  // pinned by the static tests and by the file's own sink audit.
  // The real renderVoiceGrid body references engineIsOnePack, packMatchesFilters,
  // voiceMatchesFilters, voiceCardHtml, cataloguePackCardHtml, esc, licRow and
  // engineCapsSummary. Their real definitions come from the same extraction
  // where they are reachable; the ones below are only the ones that would
  // otherwise be missing, and each is deliberately trivial - this harness
  // counts what renderVoiceGrid DRAWS, it does not re-test card contents.
  const engineIsOnePackIn = () => false;
  const cataloguePackCardHtml = (p) => '<div class="vcard" data-pack="' + esc(p.id) + '"></div>';
  const PACK_STATE_WORDS = {};
  function renderPacks() {}
  function renderModels() {}
`;

// Markup readers. The acceptance is about the DOM, so the harness counts the
// markup renderVoiceGrid actually produced rather than trusting a return value.
// todo 5: `cardsIn` had to change from an exact `class="vcard"` to a prefix
// match. The real card emits `class="vcard ismix"` for a mix, and an exact match
// would have silently dropped the 2 saved mixes from the count - 69 instead of
// 71, on the very todo whose subject is the card.
function cardsIn(html) { return (String(html).match(/class="vcard[ "]/g) || []).length; }
function groupOf(html, groupId) {
  const m = String(html).match(
    new RegExp('data-vgroup="' + groupId + '"[\\s\\S]*?(?=<div class="engine-group"|$)'));
  return m ? m[0] : '';
}
function headerOf(html, groupId) {
  const m = groupOf(html, groupId).match(/<button class="vgroup"[\s\S]*?<\/button>/);
  return m ? m[0] : '';
}
function isFolded(html, groupId) {
  return /data-open="0"/.test(groupOf(html, groupId));
}

// todo 4: the ORDER of the cards inside one group, read out of the markup in the
// order the real code emitted them. The regex is the stub's own
// `data-voice="<id>"` attribute, so this is the rendered order and not a return
// value the harness could have got wrong on the way out.
//
// todo 5: the card body is REAL now, so `data-voice` appears on the Play/Use
// BUTTONS rather than once on the card root - a plain global scan would return
// every id two or four times over (Edit/Delete add two more on a mix) and the
// order assertions would compare a list of repeats. One id per CARD is what
// todo 4 actually meant, so the scan is now card-by-card: split on the card
// root and take the first `data-voice` inside each.
//
// The real card also puts the voice's NAME in `data-voice` ("kokoro:af_sarah"),
// where the stub put the bare id ("af_sarah"). The id is what every todo 4
// assertion is written against, so the name is translated back through the SAME
// fixture the page was rendered from rather than by stripping the engine prefix
// - a name that is not in the fixture is passed through verbatim, so a card the
// fixture cannot account for shows up in the failure text instead of quietly
// becoming a wrong-but-plausible id.
const NAME_TO_ID = {};
for (const e of ENGINES) for (const v of e.voices) NAME_TO_ID[v.name] = v.id;
function orderIn(html, groupId) {
  const g = groupOf(html, groupId);
  const out = [];
  const cards = g.split(/<div class="vcard[ "]/).slice(1);
  for (const card of cards) {
    const m = card.match(/data-voice="([^"]*)"/);
    if (!m) { out.push('?'); continue; }
    out.push(NAME_TO_ID[m[1]] === undefined ? m[1] : NAME_TO_ID[m[1]]);
  }
  return out;
}
// The catalogue group's cards carry data-pack, not data-voice.
function packOrderIn(html, groupId) {
  const g = groupOf(html, groupId);
  const out = [];
  const re = /data-pack="([^"]*)"/g;
  let m;
  while ((m = re.exec(g)) !== null) out.push(m[1]);
  return out;
}


function build(scope, sort, quickVoice) {
  // The DOM stub is injected INTO the generated module, because the real
  // renderVoiceGrid() body closes over `$` and writes through it.
  const src = [
    'const VOICE_SCOPE_KEY = "tts.voiceScope";',
    'const dom = ' + makeDom.toString() + '(' + JSON.stringify(scope) + ');',
    // todo 4: the harness chooses the sort the way a user would - by writing the
    // control - rather than by poking a global, so the REAL voiceSort() reads
    // the REAL control on every assertion.
    'dom.$("vSort").value = ' + JSON.stringify(sort === undefined ? 'recent' : sort) + ';',
    'if (' + JSON.stringify(quickVoice !== undefined) + ') dom.$("voice").value = '
      + JSON.stringify(quickVoice === undefined ? '' : quickVoice) + ';',
    'const $ = dom.$;',
    STUBS,
    LOGIC,
    GRID_LOGIC,
    'function packRows() {',
    '  const rows = PACKS.packs;',
    '  // the REAL three-way filter below declares its own `scope`',
    PACKS_LOGIC,
    '  return shown;',
    '}',
    'module.exports = { voiceScope, voiceScopeShowsInstalled, voiceScopeShowsCatalogue,'
      + ' catalogueVoicePacks, VOICE_SCOPES, packRows, dom, renderVoiceGrid,'
      + ' toggleVoiceGroup, voiceGroupFolded, VOICE_GROUP_FOLDED,'
      + ' voiceLangPool, voiceLangTally, voiceLangChipsHtml, renderVoiceLangChips,'
      + ' setVoiceLang, VOICE_CHIP_WIDTH, VOICE_SORTS, voiceSort, voiceQuickName,'
      + ' voiceInUseNames, voicePackLastUsed, voiceUsedMs, voiceRecentRank,'
      + ' voiceCompareByName, voiceCompareByLang, voiceCompareByRecent,'
      + ' sortVoiceRows, VOICES_CFG, PACKS,'
      // todo 5: the real card, so the harness can assert on what a card SAYS and
      // not only on how many there are.
      + ' voiceCardHtml, licRow, isMixVoice, fmtKHz, voiceInUseLangs, voiceInUseBadge };',
  ].join('\n');
  // The filename must be UNIQUE per build: node's require cache would otherwise
  // hand back the previous scope's already-executed module, and the harness
  // would silently assert against the wrong state.
  const p = path.join(os.tmpdir(), `voices-v1-${scope}-${Date.now()}-${counter++}.js`);
  fs.writeFileSync(p, src);
  const m = require(p);
  m.renderVoiceGrid();        // the REAL function, against the stubbed DOM
  fs.unlinkSync(p);
  return m;
}
let counter = 0;

let failures = 0;
function ok(name, cond, detail) {
  if (cond) { console.log('  PASS  ' + name); }
  else { failures++; console.log('  FAIL  ' + name + (detail ? '  <- ' + detail : '')); }
}

console.log('installed = 71 voice cards, 0 catalogue rows');
{
  const m = build('installed');
  ok('shows the installed half, hides the catalogue',
     m.voiceScopeShowsInstalled() && !m.voiceScopeShowsCatalogue());
  ok('71 voice cards, 0 catalogue rows', m.dom.count === '71 of 71 voices', m.dom.count);
  ok('the engine groups are on the page', /class="vgroup"/.test(m.dom.grid));
  ok('the catalogue group is NOT on the page',
     !/Available to download/.test(m.dom.grid));
  ok('catalogueVoicePacks() returns 171 (176 - 5 installed)',
     m.catalogueVoicePacks().length === 171, String(m.catalogueVoicePacks().length));
}

console.log('notInstalled = 0 voice cards, 171 catalogue rows');
{
  const m = build('notInstalled');
  ok('shows the catalogue half, hides the installed half',
     m.voiceScopeShowsCatalogue() && !m.voiceScopeShowsInstalled());
  ok('the grid is the catalogue only - no ENGINE header survives',
     /Available to download/.test(m.dom.grid) && !/<span>Kokoro<\/span>/.test(m.dom.grid),
     String(m.dom.grid).slice(0, 90));
  ok('exactly one group is drawn, and it is the catalogue',
     (String(m.dom.grid).match(/class="engine-group"/g) || []).length === 1,
     String((String(m.dom.grid).match(/class="engine-group"/g) || []).length));
  ok('the count is 171, not 242', m.dom.count === '171 of 171 voices', m.dom.count);
}

console.log('all = 71 voice cards + 171 catalogue rows');
{
  const m = build('all');
  ok('shows both halves', m.voiceScopeShowsInstalled() && m.voiceScopeShowsCatalogue());
  ok('the grid has the engine heads AND the catalogue',
     /class="vgroup"/.test(m.dom.grid) && /Available to download/.test(m.dom.grid));
  ok('the count is 71 + 171 = 242', m.dom.count === '242 of 242 voices', m.dom.count);
}

console.log('the pack card follows the switch (three-way, not a negation)');
{
  // setVoiceScope drives the REAL filter, so packRows() exercises the extracted
  // code rather than a re-implementation of it
  const inst = [];
  for (const s of ['installed', 'notInstalled', 'all']) {
    const m = build(s);
    inst.push([s, m.packRows()]);
  }
  const [instRows, notInstRows, allRows] = inst.map(x => x[1]);
  // todo 4: the Installed row is 8, not 6. The fixture gained the two REAL
  // `kind: "engine"` packs (/api/packs returns `supertonic` and `kokoro` with
  // kind "engine" and voice_count 10 / 54) - they are what gives the sort its
  // tier-2 timestamps, and they are legitimately "installed". So 5 Piper
  // voices + 2 engines + the partial model = 8.
  ok('Installed hides the 171 missing, keeps the 5 Piper + 2 engines + the partial',
     instRows.length === 8 && instRows.every(p => p.state !== 'missing'),
     JSON.stringify(instRows.map(p => p.state)));
  ok('Not installed drops the 7 installed packs, keeps 171 missing voices + 2 models',
     notInstRows.length === 173 && notInstRows.every(p => p.state !== 'installed'),
     JSON.stringify(notInstRows.map(p => p.state).reduce((a, s) => (a[s] = (a[s] || 0) + 1, a), {})));
  ok('All keeps every pack (180 = 171 missing + 7 installed + 2 models)',
     allRows.length === 180, String(allRows.length));
  ok('the partial pack is visible under BOTH installed and notInstalled',
     instRows.some(p => p.state === 'partial') && notInstRows.some(p => p.state === 'partial'));
}

console.log('localStorage round-trip accepts all three, rejects junk');
{
  for (const v of ['installed', 'notInstalled', 'all']) {
    const got = build(v).voiceScope();
    ok(`"${v}" survives a reload`, got === v, got);
  }
  ok('a stored junk value falls back to "installed"',
     build('somethingElse').voiceScope() === 'installed');
  ok('the three states are exactly VOICE_SCOPES',
     JSON.stringify(build('installed').VOICE_SCOPES)
       === JSON.stringify(['installed', 'notInstalled', 'all']));
}

console.log('');
console.log('todo 2: groups collapse, and a folded header keeps its count');
{
  const m = build('installed');
  // every group is open on arrival - 71 cards, three headers
  ok('all three engine groups start open',
     !isFolded(m.dom.grid, 'kokoro') && !isFolded(m.dom.grid, 'supertonic')
     && !isFolded(m.dom.grid, 'piper'));
  ok('the catalogue is not drawn under Installed',
     groupOf(m.dom.grid, 'catalogue') === '');
  ok('Kokoro header reads "Kokoro · 54 voices" while OPEN',
     /Kokoro/.test(headerOf(m.dom.grid, 'kokoro'))
     && /54 voices/.test(headerOf(m.dom.grid, 'kokoro')),
     headerOf(m.dom.grid, 'kokoro'));
  ok('the header keeps the version/status text beside the count',
     /v1\.0/.test(headerOf(m.dom.grid, 'kokoro'))
     && /ready/.test(headerOf(m.dom.grid, 'kokoro'))
     && /loaded/.test(headerOf(m.dom.grid, 'kokoro')),
     headerOf(m.dom.grid, 'kokoro'));

  // Click the real button the real code wired, rather than calling the helper
  // directly: a broken wiring (a selector that matches nothing) must go red.
  const btns = m.dom.$('voiceGrid').querySelectorAll('[data-act="vgroup-toggle"]');
  ok('three toggle buttons are wired', btns.length === 3, String(btns.length));
  const kokoroBtn = btns.find(b => b.dataset.group === 'kokoro');
  ok('the kokoro toggle is wired to a handler', !!(kokoroBtn && kokoroBtn.onclick));
  kokoroBtn.onclick();

  ok('kokoro is now folded', isFolded(m.dom.grid, 'kokoro'));
  ok('collapsing Kokoro removes its 54 cards - 71 - 54 = 17 remain',
     cardsIn(m.dom.grid) === 17, String(cardsIn(m.dom.grid)));
  ok('a FOLDED header still reads "Kokoro · 54 voices"',
     /Kokoro/.test(headerOf(m.dom.grid, 'kokoro'))
     && /54 voices/.test(headerOf(m.dom.grid, 'kokoro')),
     headerOf(m.dom.grid, 'kokoro'));
  ok('a folded header still carries the version/status text',
     /v1\.0/.test(headerOf(m.dom.grid, 'kokoro'))
     && /ready/.test(headerOf(m.dom.grid, 'kokoro')));
  ok('a folded group is aria-expanded=false, not merely hidden',
     /aria-expanded="false"/.test(headerOf(m.dom.grid, 'kokoro')));
  ok('the other two groups are untouched by folding one',
     !isFolded(m.dom.grid, 'supertonic') && !isFolded(m.dom.grid, 'piper'));
  // The plan's fail clause: "expands itself on an unrelated filter change".
  // "af_" matches 11 of Kokoro's 54 (af_alloy..af_sky) and nothing in the other
  // two engines, and Kokoro is the folded one - so the grid must draw 0 cards
  // while the fold holds, which also proves the search really did take effect.
  m.dom.$('vSearch').value = 'af_';
  m.renderVoiceGrid();
  ok('a folded group STAYS folded across a re-render from another filter',
     isFolded(m.dom.grid, 'kokoro'));
  ok('and the search really did re-render (11 matched, all inside the folded group)',
     cardsIn(m.dom.grid) === 0, String(cardsIn(m.dom.grid)));

  // the count must follow the filters, or a header can disagree with the DOM
  const kokHead = headerOf(m.dom.grid, 'kokoro');
  ok('the folded header count follows the search (af_ leaves 11 of Kokoro\'s 54)',
     /11 voices/.test(kokHead) && !/54 voices/.test(kokHead), kokHead);
  m.dom.$('vSearch').value = '';
  m.renderVoiceGrid();
  ok('clearing the search restores the 54 in the folded header',
     /54 voices/.test(headerOf(m.dom.grid, 'kokoro')));
  ok('and the grid is back to 17 cards', cardsIn(m.dom.grid) === 17,
     String(cardsIn(m.dom.grid)));

  // unfolding brings the cards back
  m.dom.$('voiceGrid').querySelectorAll('[data-act="vgroup-toggle"]')
    .find(b => b.dataset.group === 'kokoro').onclick();
  ok('unfolding restores all 71 cards', cardsIn(m.dom.grid) === 71,
     String(cardsIn(m.dom.grid)));
}

console.log('todo 2: the catalogue group folds too, and is separate');
{
  const m = build('notInstalled');
  ok('the catalogue group exists and starts open',
     !isFolded(m.dom.grid, 'catalogue') && cardsIn(m.dom.grid) === 171,
     String(cardsIn(m.dom.grid)));
  ok('its header says 171 voices',
     /171 voices/.test(headerOf(m.dom.grid, 'catalogue')),
     headerOf(m.dom.grid, 'catalogue'));
  ok('it still explains why the group exists',
     /none of them on disk/.test(headerOf(m.dom.grid, 'catalogue')));
  m.dom.$('voiceGrid').querySelectorAll('[data-act="vgroup-toggle"]')[0].onclick();
  ok('folding the catalogue removes all 171 rows',
     cardsIn(m.dom.grid) === 0 && isFolded(m.dom.grid, 'catalogue'),
     String(cardsIn(m.dom.grid)));
  ok('its header still says 171 voices while folded',
     /171 voices/.test(headerOf(m.dom.grid, 'catalogue')));
  // folding the catalogue must not disturb the engine groups' own state
  const both = build('all');
  both.dom.$('voiceGrid').querySelectorAll('[data-act="vgroup-toggle"]')
    .find(b => b.dataset.group === 'catalogue').onclick();
  ok('folding the catalogue leaves the three engine groups open',
     !isFolded(both.dom.grid, 'kokoro') && !isFolded(both.dom.grid, 'supertonic')
     && !isFolded(both.dom.grid, 'piper'));
  ok('and the grid keeps the 71 installed cards', cardsIn(both.dom.grid) === 71,
     String(cardsIn(both.dom.grid)));
}

console.log('todo 3: the language chips carry the MEASURED counts');
{
  const m = build('installed');
  const t = m.voiceLangTally();
  // The plan's acceptance numbers, straight out of the live inventory: the
  // 71 installed voices claim en 44, ja 17, hi 16, es 15, pt 15, it 14, fr 13,
  // sk 13 ... The fixture reproduces that distribution, so these are the same
  // numbers the real tab shows.
  ok('the installed pool tallies en 44 and sk 13',
     t.size.en === 44 && t.size.sk === 13, `en=${t.size.en} sk=${t.size.sk}`);
  ok('and the rest of the measured head: ja 17, hi 16, zh 8',
     t.size.ja === 17 && t.size.hi === 16 && t.size.zh === 8,
     `ja=${t.size.ja} hi=${t.size.hi} zh=${t.size.zh}`);
  ok('the pool is 71 rows in 32 languages',
     t.rows === 71 && Object.keys(t.size).length === 32,
     `${t.rows} rows / ${Object.keys(t.size).length} langs`);
  ok('"all" starts selected and reads 71',
     /data-lang="" aria-pressed="true">all<span class="n">71</.test(m.dom.chips),
     m.dom.chips.slice(0, 120));
  ok('the sk chip reads 13, the en chip reads 44',
     />sk<span class="n">13</.test(m.dom.chips) && />en<span class="n">44</.test(m.dom.chips),
     m.dom.chips.slice(0, 200));
  ok('the chips are the widest 12 plus the in-use languages, so 13 is the cap',
     (m.dom.chips.match(/data-act="vlang-chip"/g) || []).length === 1 + 12,
     String((m.dom.chips.match(/data-act="vlang-chip"/g) || []).length));
  // en (44) and sk (13) are both in the widest 12 already, so the in-use rule is
  // not what put them there. `ro` is 12 rows - below the 12th place - so it also
  // proves the cap is real and the set is not simply "all 32".
  ok('a language outside the widest 12 is NOT offered',
     !/data-lang="ro"/.test(m.dom.chips));
}

console.log('todo 3: clicking a chip filters the grid AND the catalogue');
{
  const m = build('all');
  m.dom.$('vLangChips').querySelectorAll('[data-act="vlang-chip"]')
    .find(c => c.dataset.lang === 'sk').onclick();
  ok('the click wrote the hidden input the grid reads',
     m.dom.$('vLang').value === 'sk', m.dom.$('vLang').value);
  // 13 installed (12 supertonic + piper's lili) + 0 catalogue, because the only
  // Slovak Piper pack is the installed one. The count line must agree.
  ok('sk leaves 13 of 242 rows - 13 installed + 0 not installed',
     m.dom.count === '13 of 242 voices', m.dom.count);
  ok('the grid really is 13 cards', cardsIn(m.dom.grid) === 13,
     String(cardsIn(m.dom.grid)));
  ok('the catalogue group is emptied by the same filter',
     /<span class="count">0 voices<\/span>/.test(headerOf(m.dom.grid, 'catalogue')),
     headerOf(m.dom.grid, 'catalogue'));
  ok('the sk chip is now pressed and the "all" chip is not',
     /data-lang="sk" aria-pressed="true"/.test(m.dom.chips)
     && /data-lang="" aria-pressed="false"/.test(m.dom.chips));
  ok('the pressed chip is NOT disabled - a live filter must stay clickable',
     !/data-lang="sk"[^>]*disabled/.test(m.dom.chips));

  // clicking the SAME chip again clears it: a toggle, not a one-way door
  m.dom.$('vLangChips').querySelectorAll('[data-act="vlang-chip"]')
    .find(c => c.dataset.lang === 'sk').onclick();
  ok('clicking the selected chip again clears the filter',
     m.dom.$('vLang').value === '' && m.dom.count === '242 of 242 voices',
     `${m.dom.$('vLang').value} / ${m.dom.count}`);
  ok('and "all" is pressed again', /data-lang="" aria-pressed="true"/.test(m.dom.chips));

  // the "all" chip clears a selection made any other way
  m.setVoiceLang('en');
  // 44 installed English + 34 MISSING English packs. Not 38: the catalogue half
  // excludes the 4 English Piper voices already on disk, and counting them twice
  // is the same double-count catalogueVoicePacks() exists to prevent.
  ok('setVoiceLang(en) filters to the 78 English rows (44 + 34)',
     m.dom.$('vLang').value === 'en' && m.dom.count === '78 of 242 voices',
     `${m.dom.$('vLang').value} / ${m.dom.count}`);
  m.dom.$('vLangChips').querySelectorAll('[data-act="vlang-chip"]')
    .find(c => c.dataset.lang === '').onclick();
  ok('the "all" chip clears it', m.dom.$('vLang').value === ''
     && m.dom.count === '242 of 242 voices', m.dom.count);
}

console.log('todo 3: a chip count follows the search, a chip SET does not');
{
  const m = build('installed');
  const chipsBefore = (m.dom.chips.match(/data-act="vlang-chip"/g) || []).length;
  // "af_" matches 11 of Kokoro's 54 (af_alloy..af_sky), all English. The en chip
  // must fall to 11 and the sk chip to 0 - while BOTH stay on the row.
  m.dom.$('vSearch').value = 'af_';
  m.renderVoiceGrid();
  ok('the en chip count follows the search down to 11',
     />en<span class="n">11</.test(m.dom.chips), m.dom.chips.slice(0, 160));
  ok('the sk chip is still ON the row, reading 0',
     /data-lang="sk"[^>]*>sk<span class="n">0</.test(m.dom.chips),
     m.dom.chips.slice(0, 400));
  ok('a chip with nothing behind it is disabled, not removed',
     /data-lang="sk"[^>]*disabled/.test(m.dom.chips));
  ok('the SET of offered languages is unchanged by the search',
     (m.dom.chips.match(/data-act="vlang-chip"/g) || []).length === chipsBefore,
     'a chip vanished mid-keystroke');
  // the selected chip is exempt from the disabled rule, or a live filter would
  // be a dead end with no way back
  m.setVoiceLang('sk');
  m.dom.$('vSearch').value = 'af_';
  m.renderVoiceGrid();
  ok('the SELECTED chip is never disabled, even at 0',
     /data-lang="sk" aria-pressed="true"[^>]*>sk<span class="n">0</.test(m.dom.chips)
     && !/data-lang="sk"[^>]*disabled/.test(m.dom.chips),
     m.dom.chips.slice(0, 400));
}

console.log('todo 3: the catalogue half gets its own honest counts');
{
  const m = build('notInstalled');
  const t = m.voiceLangTally();
  ok('the catalogue pool is 171 rows', t.rows === 171, String(t.rows));
  ok('en is 34 of the 171 missing (38 in the manifest, 4 already installed)',
     t.size.en === 34, String(t.size.en));
  ok('NO sk chip at all - nothing Slovak is missing, so nothing to offer',
     !/data-lang="sk"/.test(m.dom.chips));
  ok('"all" reads 171, matching the grid',
     />all<span class="n">171</.test(m.dom.chips) && m.dom.count === '171 of 171 voices',
     m.dom.chips.slice(0, 120));
  // clicking en in the catalogue view leaves 34 rows
  m.dom.$('vLangChips').querySelectorAll('[data-act="vlang-chip"]')
    .find(c => c.dataset.lang === 'en').onclick();
  ok('clicking en in "Not installed" leaves 34 of 171',
     m.dom.count === '34 of 171 voices' && cardsIn(m.dom.grid) === 34,
     `${m.dom.count} / ${cardsIn(m.dom.grid)}`);
}

console.log('todo 3: the engine filter narrows the counts too');
{
  const m = build('installed');
  // Kokoro alone claims 28 of the 44 English rows. Piper's 5 voices are 4 en + 1 sk.
  m.dom.$('vEngine').value = 'piper';
  m.renderVoiceGrid();
  ok('under Piper the en chip reads 4 and sk reads 1',
     />en<span class="n">4</.test(m.dom.chips) && />sk<span class="n">1</.test(m.dom.chips),
     m.dom.chips.slice(0, 200));
  ok('and "all" reads 5, the whole Piper engine',
     />all<span class="n">5</.test(m.dom.chips), m.dom.chips.slice(0, 120));
}

console.log('');
console.log('todo 4: the three sorts, and what each one may claim');
{
  const m = build('installed');
  ok('the three modes are named in ONE place',
     JSON.stringify(m.VOICE_SORTS) === JSON.stringify(['recent', 'name', 'lang']),
     JSON.stringify(m.VOICE_SORTS));
  ok('"recent" is the default - the sort is not a no-op on arrival',
     m.voiceSort() === 'recent', m.voiceSort());
  ok('a junk stored sort degrades to "recent" rather than blanking the grid',
     build('installed', 'somethingElse').voiceSort() === 'recent');
  ok('"name" and "lang" are read back as themselves',
     build('installed', 'name').voiceSort() === 'name'
     && build('installed', 'lang').voiceSort() === 'lang');
}

console.log('todo 4: "Recently used" - Quick voice, then in-use, then the pack');
{
  const m = build('installed', 'recent');
  // D3's three tiers, each read off the real helpers rather than the markup, so
  // a wrong tier function cannot be masked by a coincidence in the card order.
  ok('tier 0 is the Quick-tab voice, tier 1 the other in-use voice, tier 2 the rest',
     m.voiceQuickName() === 'kokoro:af_sarah'
     && m.voiceRecentRank({ id: 'kokoro' }, { name: 'kokoro:af_sarah' }) === 0
     && m.voiceRecentRank({ id: 'supertonic' }, { name: 'supertonic:M2+F1@30' }) === 1
     && m.voiceRecentRank({ id: 'supertonic' }, { name: 'supertonic:M1' }) === 2,
     `${m.voiceQuickName()} / ${JSON.stringify(m.voiceInUseNames())}`);
  ok('the Quick voice leads the Kokoro group', orderIn(m.dom.grid, 'kokoro')[0] === 'af_sarah',
     orderIn(m.dom.grid, 'kokoro').slice(0, 3).join(' '));
  ok('the other in-use voice leads the Supertonic group',
     orderIn(m.dom.grid, 'supertonic')[0] === 'M2+F1@30',
     orderIn(m.dom.grid, 'supertonic').slice(0, 3).join(' '));
  // Piper is the only engine whose voices can be dated individually, and the
  // only one whose pack timestamps all differ - so it is the only place the
  // tier-2 rule is observable in the rendered card order at all.
  ok('Piper is ordered by its OWN pack timestamps, newest first',
     JSON.stringify(orderIn(m.dom.grid, 'piper')) === JSON.stringify([
       'sk_SK-lili-medium', 'en_US-lessac-medium', 'en_US-lessac-high',
       'en_US-john-medium', 'en_US-kathleen-low']),
     orderIn(m.dom.grid, 'piper').join(' '));
  ok('the two NEVER-used Piper voices land LAST, not first',
     m.voiceUsedMs({ id: 'piper' }, { name: 'piper:en_US-john-medium' }) === -1
     && orderIn(m.dom.grid, 'piper').slice(3).join(' ')
       === 'en_US-john-medium en_US-kathleen-low',
     orderIn(m.dom.grid, 'piper').join(' '));
  ok('a Piper voice is dated by the pack whose id equals its own name',
     m.voicePackLastUsed({ id: 'piper' }, { name: 'piper:sk_SK-lili-medium' })
       === '2026-09-26T18:26:03+00:00',
     m.voicePackLastUsed({ id: 'piper' }, { name: 'piper:sk_SK-lili-medium' }));
  ok('a Kokoro voice falls back to its ENGINE pack - all 54 share one timestamp',
     m.voicePackLastUsed({ id: 'kokoro' }, { name: 'kokoro:af_sarah' })
       === '2026-09-26T18:30:11+00:00'
     && m.voiceUsedMs({ id: 'kokoro' }, { name: 'kokoro:af_alloy' })
       === m.voiceUsedMs({ id: 'kokoro' }, { name: 'kokoro:zm_yunyang' }));
  // The honesty caveat, made into an assertion: 53 Kokoro rows cannot be
  // separated by recency, so they must not be presented as if they could be -
  // they fall through to A-Z, which is a different promise, and a true one.
  ok('the 53 tied Kokoro rows fall through to A-Z, not to an arbitrary order',
     orderIn(m.dom.grid, 'kokoro').slice(1).join(' ') === (() => {
       const rest = m.VOICES_CFG.engines[0].voices
         .filter(v => v.name !== 'kokoro:af_sarah').slice()
         .sort((a, b) => m.voiceCompareByName(a, b));
       return rest.map(v => v.id).join(' ');
     })(),
     orderIn(m.dom.grid, 'kokoro').slice(1, 4).join(' '));
}

console.log('todo 4: A-Z and Language are stable, case-insensitive, id-tiebroken');
{
  const byName = build('installed', 'name');
  const byLang = build('installed', 'lang');
  const m = byName;
  const koLang = (id) => byLang.VOICES_CFG.engines[0].voices
    .find(v => v.id === id).languages[0];
  // The control has to be able to UNDO the recent sort, or it is decoration.
  ok('A-Z does NOT leave the Quick voice on top - the sort really reorders',
     orderIn(byName.dom.grid, 'kokoro')[0] !== 'af_sarah',
     orderIn(byName.dom.grid, 'kokoro')[0]);
  ok('A-Z leads with "Adam", i.e. it sorted the LABEL and not the id',
     orderIn(byName.dom.grid, 'kokoro')[0] === 'am_adam'
     && orderIn(byName.dom.grid, 'kokoro')[1] === 'pm_alex',
     orderIn(byName.dom.grid, 'kokoro').slice(0, 4).join(' '));
  // CASE-INSENSITIVITY IS LOAD-BEARING HERE, and this row proves it. The saved
  // mix is labelled "aa" - lower case. A case-SENSITIVE sort would put the
  // capitalised "Female 1".."Female 5" and "Male 1".."Male 5" ahead of it and
  // land "aa" ninth; case-insensitively "aa" leads. Delete the .toLowerCase()
  // from voiceLabelKey and this goes red.
  ok('A-Z is case-INSENSITIVE: the lowercase mix label "aa" leads Supertonic',
     orderIn(byName.dom.grid, 'supertonic')[0] === 'M2+F1@30',
     orderIn(byName.dom.grid, 'supertonic').slice(0, 4).join(' '));
  // "Alex (Brazilian pt, male)" before "Alex (es, male)": the tie on the first
  // word is broken INSIDE the label, because the ids would break it the other
  // way (em_ < pm_).
  ok('A-Z orders the two Alex labels by their full text, not by id',
     orderIn(byName.dom.grid, 'kokoro').indexOf('pm_alex')
       < orderIn(byName.dom.grid, 'kokoro').indexOf('em_alex'),
     `${orderIn(byName.dom.grid, 'kokoro').indexOf('pm_alex')} vs `
     + orderIn(byName.dom.grid, 'kokoro').indexOf('em_alex'));
  // Language: Kokoro's 54 rows are en 28, es 3, fr 1, hi 4, it 2, ja 5, pt 3,
  // zh 8 - the exact measured distribution - so the first language change
  // happens precisely at row 28.
  const ko = orderIn(byLang.dom.grid, 'kokoro');
  ok('Language groups Kokoro by first language: 28 en, then 3 es, 1 fr, 4 hi',
     ko.slice(0, 28).every(i => koLang(i) === 'en')
     && ko.slice(28, 31).every(i => koLang(i) === 'es')
     && koLang(ko[31]) === 'fr' && koLang(ko[32]) === 'hi',
     `${koLang(ko[27])}/${koLang(ko[28])}/${koLang(ko[31])}/${koLang(ko[32])}`);
  ok('Language puts Piper\'s 4 English before its 1 Slovak',
     orderIn(byLang.dom.grid, 'piper').slice(0, 4).join(' ') ===
       'en_US-john-medium en_US-kathleen-low en_US-lessac-high en_US-lessac-medium'
     && orderIn(byLang.dom.grid, 'piper')[4] === 'sk_SK-lili-medium',
     orderIn(byLang.dom.grid, 'piper').join(' '));
  // TIE-BREAK: shuffling the input must not move a single position, or the order
  // is an artefact of how /api/config happened to serialise the voices.
  for (const mode of ['recent', 'name', 'lang']) {
    const mod = build('installed', mode);
    const eng = mod.VOICES_CFG.engines[0];
    const once = mod.sortVoiceRows(eng, eng.voices.slice().reverse())
      .map(v => v.id).join(' ');
    const twice = mod.sortVoiceRows(eng, eng.voices.slice())
      .map(v => v.id).join(' ');
    ok(`${mode}: the order is independent of the input order`,
       once === twice && once === orderIn(mod.dom.grid, 'kokoro').join(' '),
       `${once.slice(0, 34)} vs ${orderIn(mod.dom.grid, 'kokoro').join(' ').slice(0, 34)}`);
  }
}

console.log('todo 4: the sort loses nothing and lies about nothing');
{
  for (const mode of ['recent', 'name', 'lang']) {
    const m = build('installed', mode);
    ok(`${mode}: 54 + 12 + 5 = 71 cards, none lost`,
       orderIn(m.dom.grid, 'kokoro').length === 54
       && orderIn(m.dom.grid, 'supertonic').length === 12
       && orderIn(m.dom.grid, 'piper').length === 5
       && cardsIn(m.dom.grid) === 71, String(cardsIn(m.dom.grid)));
    // The plan's fail clause: a sort that changed what the count line reports
    // would put a number on screen that no longer matches the cards beneath it.
    ok(`${mode}: the "N of M" line still agrees with the cards`,
       m.dom.count === '71 of 71 voices', m.dom.count);
  }
  // The plan's acceptance, verbatim: the catalogue's own alphabetical group
  // order is unaffected by the sort.
  const cat = ['recent', 'name', 'lang']
    .map(mode => packOrderIn(build('all', mode).dom.grid, 'catalogue').join(' '));
  ok('the catalogue order is byte-identical under all three sorts',
     cat[0] === cat[1] && cat[1] === cat[2] && cat[0].length > 0);
  // ...and it is still the CATALOGUE's own order rather than an A-Z of it. The
  // fixture generates cat-<lang>-<i> in PACK_LANGS order, which begins `en`
  // (34 of them); an A-Z by label would begin "Piper - ar 0". So seeing cat-en-0
  // first is positive proof the sort never touched this list.
  ok('and the catalogue is in the catalogue\'s own order, not a sorted one',
     packOrderIn(build('all', 'name').dom.grid, 'catalogue').slice(0, 3).join(' ')
       === 'cat-en-0 cat-en-1 cat-en-2'
     && PACK_LANGS_FIRST === 'en'
     && build('installed', 'name').PACKS.packs
       .some(p => p.id === 'cat-ar-0'),
     packOrderIn(build('all', 'name').dom.grid, 'catalogue').slice(0, 3).join(' '));
}

console.log('todo 4: the sort must not disturb the language chips (D8)');
{
  // problems.md carries this forward from todo 3 as an explicit warning: if the
  // sort ever rebuilt voiceLangPool()'s order, the chip row would reorder with
  // it and "the offered set does not move while you type" would break silently.
  // A sort must therefore be a no-op on the chips, in every direction.
  const base = build('installed', 'recent');
  const baseChips = base.dom.chips;
  const poolOf = (m) => m.voiceLangPool()
    .map(r => (r.v ? r.v.name : r.p.id)).join(' ');
  const basePool = poolOf(base);
  for (const mode of ['name', 'lang', 'recent']) {
    const m = build('installed', mode);
    ok(`${mode}: the chip row is byte-identical to the unsorted render`,
       m.dom.chips === baseChips, m.dom.chips.slice(0, 90));
    ok(`${mode}: voiceLangPool() is untouched, in the same order`,
       poolOf(m) === basePool);
  }
  // The strong form: sorting must not MUTATE the array it was handed. If it
  // did, the second sort could not reorder - the plan's own fail clause.
  const m = build('installed', 'name');
  const eng = m.VOICES_CFG.engines[0];
  const before = eng.voices.map(v => v.id).join(' ');
  m.sortVoiceRows(eng, eng.voices);
  ok('sortVoiceRows does not mutate the config array it was handed',
     eng.voices.map(v => v.id).join(' ') === before);
  m.dom.$('vSort').value = 'lang';
  m.renderVoiceGrid();
  const afterLang = orderIn(m.dom.grid, 'kokoro').join(' ');
  m.dom.$('vSort').value = 'name';
  m.renderVoiceGrid();
  ok('a second sort can still reorder - the first one left no residue',
     afterLang !== orderIn(m.dom.grid, 'kokoro').join(' '));
}

console.log('todo 4: the tie-break is load-bearing, not dead code');
{
  const m = build('installed', 'name');
  // No two MEASURED voices share a label, so against the fixture alone the
  // tie-break would be untested dead code - and the mutation check proved it:
  // deleting it entirely left every assertion green. These two rows are
  // identical except for their ids, which is exactly what renaming a mix twice
  // produces, and the order must come from the id rather than from whichever
  // way round the server happened to send them.
  const twinZ = { id: 'zz_twin', name: 'supertonic:zz_twin', label: 'Same Name' };
  const twinA = { id: 'aa_twin', name: 'supertonic:aa_twin', label: 'Same Name' };
  ok('two rows with the SAME label are separated by their id',
     m.voiceCompareByName(twinA, twinZ) < 0 && m.voiceCompareByName(twinZ, twinA) > 0,
     String(m.voiceCompareByName(twinA, twinZ)));
  const eng = m.VOICES_CFG.engines[0];
  const fwd = m.sortVoiceRows(eng, [twinZ, twinA]).map(v => v.id).join(' ');
  const rev = m.sortVoiceRows(eng, [twinA, twinZ]).map(v => v.id).join(' ');
  ok('...so the sorted result is identical whichever order they arrive in',
     fwd === rev && fwd.indexOf('aa_twin') < fwd.indexOf('zz_twin'), `${fwd} / ${rev}`);
  // And when even the ids tie, the name is the last word - otherwise the
  // comparator returns 0 and the row's position is whatever it was.
  const nB = { id: 'same', name: 'kokoro:bbb', label: 'L' };
  const nA = { id: 'same', name: 'kokoro:aaa', label: 'L' };
  ok('when even the ids tie, the name decides',
     m.voiceCompareByName(nA, nB) < 0 && m.voiceCompareByName(nB, nA) > 0,
     String(m.voiceCompareByName(nA, nB)));
  // The recent sort reaches the same tie-break through the name comparator.
  ok('the recent sort inherits the same tie-break for tied rows',
     m.voiceCompareByRecent(eng, twinA, twinZ) < 0
     && m.voiceCompareByRecent(eng, twinZ, twinA) > 0,
     String(m.voiceCompareByRecent(eng, twinA, twinZ)));
}

console.log('todo 5: the four licence rows sit behind ONE disclosure');
{
  const m = build('installed', 'recent');
  const V = (e, id) => m.VOICES_CFG.engines[e].voices.find(v => v.id === id);
  // The summary line, and the count on it, are the whole claim: four rows went
  // in, four rows are behind the click, and the number on the line is the number
  // of rows actually emitted rather than a literal nobody maintains.
  const kok = m.voiceCardHtml(V(0, 'af_sarah'));
  ok('the card carries a one-line licences (4) summary',
     /<summary>licences \(4\)<\/summary>/.test(kok), kok.slice(0, 200));
  ok('all four rows are behind that summary',
     (kok.match(/class="lic-row"/g) || []).length === 4,
     String((kok.match(/class="lic-row"/g) || []).length));
  ok('the four rows are in the order App, Runtime, Weights, Voice',
     kok.indexOf('>App<') < kok.indexOf('>Runtime<')
     && kok.indexOf('>Runtime<') < kok.indexOf('>Weights<')
     && kok.indexOf('>Weights<') < kok.indexOf('>Voice<'));
  // The acceptance is that opening it shows the SAME codes, links and tooltips
  // as before - so codes, hrefs and title attributes are each asserted at their
  // measured values, not merely counted.
  ok('the codes are the measured ones - see LICENSE, MIT, Apache-2.0 twice',
     kok.indexOf('>see LICENSE<') > 0 && kok.indexOf('>MIT<') > 0
     && (kok.match(/>Apache-2.0</g) || []).length === 2, kok.slice(0, 120));
  ok('the licence links survive, with rel=noopener on each',
     (kok.match(/href="https:\/\/huggingface\.co\/hexgrad\/Kokoro-82M" target="_blank" rel="noopener noreferrer"/g) || []).length === 2
     && kok.indexOf('href="https://github.com/thewh1teagle/kokoro-onnx"') > 0);
  ok('the tooltips survive verbatim',
     kok.indexOf('title="Kokoro-82M"') > 0
     && kok.indexOf('title="no separate voice packs; all 54 ship in one file"') > 0,
     kok.slice(200, 420));
  // A Piper card is the interesting one: its Voice licence is `public domain`
  // and has no url, so the row must render as bare text with no <a> at all. If
  // the disclosure ever rebuilt the rows instead of calling licRow, this is the
  // row that would lose its shape.
  const pip = m.voiceCardHtml(V(2, 'sk_SK-lili-medium'));
  ok('a Piper card shows its four rows too, public domain unlinked',
     (pip.match(/class="lic-row"/g) || []).length === 4
     && pip.indexOf('>public domain<') > 0
     && !/public domain<\/a>/.test(pip));
  ok('and the two custom-licence Piper rows warn',
     /badge-warn/.test(m.voiceCardHtml(V(2, 'en_US-lessac-high')))
     && /custom</.test(m.voiceCardHtml(V(2, 'en_US-lessac-high')))
     && !/badge-warn/.test(m.voiceCardHtml(V(2, 'sk_SK-lili-medium'))));
  ok('the buttons and their data-act values are untouched by the disclosure',
     /data-act="play"[^>]*data-voice="kokoro:af_sarah"/.test(kok)
     && /data-act="use"[^>]*data-voice="kokoro:af_sarah"/.test(kok));
  ok('the title, qname and meta line are all still on the card',
     /<h4>Sarah \(American en, female\)<\/h4>/.test(kok)
     && /<span class="qname">kokoro:af_sarah<\/span>/.test(kok)
     && /<span>24 kHz<\/span>/.test(kok));
  // A card whose licences are missing entirely must still draw four rows, each
  // falling back to "unknown" - the count is the number of rows, not the number
  // that happened to have data. This is the row that breaks if the count counts
  // non-empty licences.
  const bare = m.voiceCardHtml({ id: 'bare', name: 'kokoro:bare', label: 'Bare' });
  ok('a voice with no licences still says (4), all four "unknown"',
     /<summary>licences \(4\)<\/summary>/.test(bare)
     && (bare.match(/class="lic-row"/g) || []).length === 4
     && (bare.match(/>unknown</g) || []).length === 4, bare.slice(0, 200));
}

console.log('todo 5: the in-use badges read the same map the sort reads');
{
  const m = build('installed', 'recent');
  // D12: the Quick voice is the stronger claim and is checked FIRST, so a card
  // that is both the Quick voice and voices.en says it ONCE. The measured data
  // makes this the normal case, not an edge case - af_sarah is both.
  const quick = m.voiceInUseBadge({ name: 'kokoro:af_sarah' });
  ok('the Quick voice is badged "in use now", and NOT also "in use - en"',
     /in use now/.test(quick) && !/in use ·/.test(quick)
     && /is-quick/.test(quick), quick);
  const sk = m.voiceInUseBadge({ name: 'supertonic:M2+F1@30' });
  ok('the other in-use voice is badged "in use - sk", naming its language',
     /in use · sk/.test(sk) && !/is-quick/.test(sk), sk);
  // The acceptance's fail clause: a badge on a voice that is not in the map.
  // 69 of the 71 are in no language at all, and the Slovak Piper voice is in
  // neither, so the unbadged case is overwhelmingly the common one.
  const plain = m.voiceInUseBadge({ name: 'kokoro:am_adam' });
  const lili = m.voiceInUseBadge({ name: 'piper:sk_SK-lili-medium' });
  ok('a voice absent from the map gets NO badge at all',
     plain === '' && lili === '', `${plain}|${lili}`);
  ok('a nameless row gets no badge rather than matching a blank',
     m.voiceInUseBadge({}) === '' && m.voiceInUseBadge(null) === '');
  // The badge and the sort must not be able to disagree about "in use": both
  // read the module-level VOICES, so the badged set IS the set the sort
  // promotes. Asserted through the real helpers, not by re-listing them.
  ok('the badged set and the sort tier-1 set are the same set',
     m.voiceInUseLangs('kokoro:af_sarah').join(',') === 'en'
     && m.voiceInUseLangs('supertonic:M2+F1@30').join(',') === 'sk'
     && m.voiceInUseLangs('kokoro:am_adam').length === 0);
  // A Quick voice that is NOT in the map is still in use - "not in the map" must
  // never read as "not in use", or picking a voice by hand would un-badge it.
  const offMap = build('installed', 'recent', 'piper:en_US-john-medium');
  ok('a Quick voice outside the map still gets "in use now"',
     /in use now/.test(offMap.voiceInUseBadge({ name: 'piper:en_US-john-medium' })));
  // The badge must be ON the card, not merely computable.
  const card = m.voiceCardHtml(m.VOICES_CFG.engines[0].voices.find(v => v.id === 'af_sarah'));
  const mixCard = m.voiceCardHtml(m.VOICES_CFG.engines[1].voices.find(v => v.id === 'M2+F1@30'));
  const plainCard = m.voiceCardHtml(m.VOICES_CFG.engines[0].voices.find(v => v.id === 'am_adam'));
  ok('the badge is rendered on the card that earns it',
     /badge-use/.test(card) && /badge-use/.test(mixCard) && !/badge-use/.test(plainCard));
  // And the mix card keeps BOTH of its pre-existing marks beside the new one.
  ok('a mix card still shows its mix badge and its check-licence warning',
     /badge-mix/.test(mixCard) && /badge-warn/.test(mixCard)
     && /data-act="mix-edit"/.test(mixCard) && /data-act="mix-delete"/.test(mixCard));
  ok('the mix badge tooltip still names the recipe',
     /title="70% M2, 30% F1"/.test(mixCard), mixCard.slice(0, 160));
}

console.log('todo 5: the disclosure is a real <details>, not a button over a div');
{
  const m = build('installed', 'recent');
  const kok = m.voiceCardHtml(m.VOICES_CFG.engines[0].voices.find(v => v.id === 'af_sarah'));
  ok('it is a <details class="vcard-lics">, closed by default',
     /<details class="vcard-lics">/.test(kok) && !/<details class="vcard-lics" open/.test(kok),
     kok.slice(150, 260));
  ok('and it closes itself, so a fresh render cannot leave it stuck open',
     /<\/details>/.test(kok) && kok.indexOf('</details>') < kok.indexOf('badge-use'));
  // A disclosure wired by hand is a disclosure that can be wired wrongly;
  // <details> needs no listener, and therefore no new data-act - which is what
  // keeps this todo inside the plan's Scope-OUT on data-act values.
  ok('no data-act was invented for it - the native element needs no wiring',
     !/data-act="[a-z-]*lic/.test(kok) && !/data-act="[a-z-]*disclos/.test(kok));
}

console.log('');
console.log(failures ? `FAILED: ${failures}` : 'ALL PASS');
process.exit(failures ? 1 : 0);
