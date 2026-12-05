"""The strict front door of the Slovak pronunciation tester: RIGHT, WRONG or CANNOT_TELL, nothing else.

    python -m tools.sk_diff.verdict "<word or sentence>" [--json] [--gate SPELLING]
    python -m tools.sk_diff.verdict --selftest | --build-canary | --recheck-staged [--write]

Per word and per site whose truth is decided (status auto) the class rule of data/sk_diff_trust.json applies:

    both-agree   the two listeners the trust table names for the class hear the SAME clips of the live app chain
                 (SOFT: phones + probe; VOICE: phones + letters; the table is the authority, not this text; the
                 three gold.py carriers for a word, the sentence itself for a sentence; voices x takes as
                 check.py). Each listener's right-fraction is the share of clips its calibrated threshold decides
                 as the expected pole; fraction >= 0.75 = right, <= 0.25 = wrong, between = unstable. The
                 fraction band is the ONLY abstention: the acoustic probe has no per-clip dead band (it was fitted
                 to 0.0, coverage 1.0), so it answers on every clip.
                 both right = RIGHT, both wrong = WRONG, otherwise CANNOT_TELL.
    cannot-tell  (or a class not in the table) = CANNOT_TELL(class-untrusted)

Reason codes (fixed): no-truth, class-untrusted, listeners-disagree, unstable, selftest-failed, listener-missing
(a listener of the class has no model on this machine, e.g. the letters model for VOICE; the other classes work).
Word: WRONG if any site WRONG; RIGHT if >= 1 site judged, all judged sites RIGHT and no site CANNOT_TELL for a
reason other than class-untrusted (those sites are listed as `unchecked`); else CANNOT_TELL.
Exit codes: 0 all words RIGHT, 1 any WRONG, 2 some CANNOT_TELL and none WRONG, 3 self-test failed.

`gate(word, spelling)` is the one door for fixes (D14): the spelling WITHOUT the row under test (raw/app spelling)
measured WRONG, the candidate word verdict RIGHT with no candidate site WRONG, every WRONG site RIGHT and no RIGHT site
lost, and the side-effect guard passing.

The self-test replays the held-out calibration clips (data/sk_diff_canary.json) through the listeners; a changed
model, thresholds file, trust table or probe weights, or a drifting listener makes every verdict
CANNOT_TELL(selftest-failed). A listener whose model is absent is reported as missing and skipped.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold, hear, labels  # noqa: E402

ENGINE = "supertonic"
VOICES = ("F1", "M1")
TAKES = 3
CARRIER_SLOT = (0, 3, 4)
LOW, HIGH = 0.25, 0.75
RIGHT, WRONG, CANNOT_TELL = "RIGHT", "WRONG", "CANNOT_TELL"
R_NO_TRUTH, R_UNTRUSTED, R_DISAGREE = "no-truth", "class-untrusted", "listeners-disagree"
R_UNSTABLE, R_SELFTEST = "unstable", "selftest-failed"
R_MISSING = "listener-missing"
REASON_ORDER = (R_SELFTEST, R_MISSING, R_NO_TRUTH, R_DISAGREE, R_UNSTABLE, R_UNTRUSTED)
NOT_HEARD = ("cannot-hear", "unjudgeable")
POLES = {"SOFT": ("soft", "hard"), "VOICE": ("voiced", "voiceless"), "LENGTH": ("long", "short"),
         "HIATUS": ("hiatus", "diph")}
TRUST_PATH = ROOT / "data" / "sk_diff_trust.json"
CANARY_PATH = ROOT / "data" / "sk_diff_canary.json"
THRESH = {"phones": ROOT / "data" / "sk_diff_thresholds.json",
          "letters": ROOT / "data" / "sk_diff_thresholds.letters.json",
          "duration": ROOT / "data" / "sk_diff_thresholds.duration.json"}
PROBE_WEIGHTS = ROOT / "data" / "sk_diff_probe.json"
SELFTEST_PATH = ROOT / "out" / "sk-diff" / "selftest.json"
SHA_MEMO = ROOT / "out" / "sk-diff" / "sha-memo.json"
LIVE_FILE = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.json"
STAGED = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.staged.json"
RECHECK_OUT = ROOT / "docs" / "evidence" / "sk-diff-recheck-staged.json"
GOLD_OUT = ROOT / "docs" / "evidence" / "sk-diff-verdict-gold.json"
CANARY_PER_POLE = 10
NEAR_PER_POLE = 2                # near-threshold items per pole (4 for VOICE); see near_items
NEAR_POOL_PER_POLE = 40          # extra clips examined per pole to find them


# ------------------------------------------------------------------ small helpers
def load_trust(path: Path | None = None) -> dict:
    return json.loads(Path(path or TRUST_PATH).read_text(encoding="utf-8"))


def rule_of(trust: dict, cls: str) -> dict | None:
    """The both-agree entry of a class, or None (cannot-tell, or a class the table does not list)."""
    c = (trust.get("classes") or {}).get(cls)
    return c if c and c.get("rule") == "both-agree" and c.get("listeners") else None


def untrusted_site(rule: dict, site: dict) -> bool:
    """True when the class rule lists `untrusted_vowels` and the site's letters end in one of them (SOFT t/d/n/l + e/é:
    the held-out word cells before e failed the gate, and loanword sites cannot be told from native ones)."""
    vs = rule.get("untrusted_vowels") or ()
    letters = site.get("letters") or ""
    return bool(vs) and bool(letters) and letters[-1].lower() in vs


def fraction(heard: list, expected) -> tuple[float | None, int]:
    """(share of the judged clips decided as `expected`, number of judged clips)."""
    judged = [h for h in heard if h is not None and h not in NOT_HEARD]
    if not judged or expected is None:
        return None, 0
    return sum(h == expected for h in judged) / len(judged), len(judged)


def decide_site(fracs: dict) -> tuple[str, str | None]:
    """{listener: right-fraction or None} -> (verdict, reason). Fixed vocabulary only."""
    if not fracs or any(f is None for f in fracs.values()):
        return CANNOT_TELL, R_DISAGREE                      # a listener gave no answer
    if any(LOW < f < HIGH for f in fracs.values()):
        return CANNOT_TELL, R_UNSTABLE
    right = [f >= HIGH for f in fracs.values()]
    if all(right):
        return RIGHT, None
    if not any(right):
        return WRONG, None
    return CANNOT_TELL, R_DISAGREE


def word_verdict(sites: list[dict], selftest_ok: bool = True) -> tuple[str, str | None, list[str]]:
    """-> (verdict, reason, unchecked) from site dicts with `verdict`, `reason`, `class`, `letters`."""
    unchecked = [f"{s['class']}:{s['letters']}" for s in sites if s["reason"] == R_UNTRUSTED]
    if not selftest_ok:
        return CANNOT_TELL, R_SELFTEST, unchecked
    if not sites:
        return CANNOT_TELL, R_NO_TRUTH, unchecked
    if any(s["verdict"] == WRONG for s in sites):
        return WRONG, None, unchecked
    judged = [s for s in sites if s["verdict"] in (RIGHT, WRONG)]
    blocking = [s["reason"] for s in sites if s["verdict"] == CANNOT_TELL and s["reason"] != R_UNTRUSTED]
    if judged and not blocking:
        return RIGHT, None, unchecked
    reasons = blocking or [R_UNTRUSTED]
    return CANNOT_TELL, min(reasons, key=REASON_ORDER.index), unchecked


def exit_code(words: list[dict], selftest_ok: bool = True) -> int:
    if not selftest_ok:
        return 3
    if any(w["verdict"] == WRONG for w in words):
        return 1
    return 0 if words and all(w["verdict"] == RIGHT for w in words) else 2


# ------------------------------------------------------------------ the ear: the two listeners on one clip
def _clip_of(item: dict) -> "Clip":
    return Clip(item["sentence"], item["word_index"], item["voice"], item["take"], item["text"], item["key"])


@dataclass
class Clip:
    sentence: str
    index: int
    voice: str
    take: int
    text: str                    # the final engine string
    key: str = ""


def letters_heard(margin, entry, cls) -> str | None:
    """The letters listener's decision exactly as its calibrated threshold line defines it."""
    if margin is None or not entry or cls not in POLES:
        return None
    pos, neg = POLES[cls]
    return pos if (margin > entry["thr"]) == (entry.get("dir", 1) > 0) else neg


def occ_keys(items: list[dict]) -> list[tuple]:
    """(class, letters, occurrence) per item, items already in site order (as check.py counts them)."""
    seen, out = Counter(), []
    for s in items:
        out.append((s["class"], s["letters"], seen[(s["class"], s["letters"])]))
        seen[(s["class"], s["letters"])] += 1
    return out


class RealEar:
    """hear(clip) -> {(class, letters, occ): {"expected", "heard": {"phones", "letters"}}} or None (no render).

    Phones = hear.hear_word on the phoneme model's log-probs; letters = CTC margin between the spelling pair on the
    letters model's log-probs. Renders and log-probs come from the content-hash caches of out/sk-diff/."""

    def __init__(self, truth=None, vocab=None, thresholds=None, letters_thresholds=None, judge=None, lt=None,
                 engine=None, cache_dir=None, letter_classes=("SOFT", "VOICE"), probe_classes=(), probe=None):
        self._truth, self._vocab, self._thr, self._lthr = truth, vocab, thresholds, letters_thresholds
        self._judge, self._lt, self.engine, self.cache_dir = judge, lt, engine, cache_dir
        self.letter_classes = set(letter_classes)
        self.probe_classes = set(probe_classes)      # classes whose trust-table listeners include "probe" (SOFT only)
        self._probe = probe

    @property
    def truth(self):
        if self._truth is None:
            self._truth = hear.default_truth()
        return self._truth

    @property
    def vocab(self):
        if self._vocab is None:
            self._vocab = labels.load_vocab()
        return self._vocab

    @property
    def thr(self):
        if self._thr is None:
            self._thr = hear.load_thresholds()
        return self._thr

    @property
    def lthr(self) -> dict:
        if self._lthr is None:
            self._lthr = json.loads(THRESH["letters"].read_text(encoding="utf-8"))
        return self._lthr

    @property
    def judge(self):
        if self._judge is None:
            from tools.sk_diff.check import _LazyJudge
            self._judge = _LazyJudge()
        return self._judge

    def available(self, listener: str) -> bool:
        """False when the listener's model is not on this machine (letters model for VOICE; probe weights for SOFT)."""
        if listener == "letters":
            if self._lt is not None:
                return True
            from tools.sk_diff import letters as L
            return all(p.exists() for p in (L.MODEL_DIR / "model.onnx", L.MODEL_DIR / "model.onnx.data"))
        if listener == "probe":
            return self._probe is not None or PROBE_WEIGHTS.exists()
        return True

    @property
    def probe(self):
        if self._probe is None:
            from tools.sk_diff import probe as PR
            self._probe = PR.Probe()
        return self._probe

    def _probe_heard(self, clip: Clip, wav: Path, plp, r: dict, tgt: dict) -> str | None:
        """The acoustic probe's decision (soft / hard / None) for one SOFT site of the clip."""
        if r["class"] not in self.probe_classes or r["class"] != "SOFT" or r.get("expected") in (None, "w"):
            return None
        site = next((s for s in tgt["sites"] if s["index"] == r["index"]), None)
        if site is None:
            return None
        import soundfile as sf
        from tools.sk_diff import probe as PR
        spans, flat = PR.site_spans(self.truth, clip.sentence, clip.index)
        a = spans.get(site["span"][0])
        if a is None:
            return None
        wavd, sr = sf.read(wav, dtype="float32")
        return self.probe.hear(wavd, sr, plp, flat, a, self.vocab, self.vocab.get("<pad>", 0))

    @property
    def lt(self):
        if self._lt is None:
            from tools.sk_diff import letters as L
            self._lt = L.Letters(cache_dir=self.cache_dir)
        return self._lt

    def _logps(self, clip: Clip):
        r = cache.render(ENGINE, clip.voice, "sk", clip.text, clip.take, None, engine=self.engine,
                         cache_dir=self.cache_dir)
        if r is None:
            return None
        key = cache.key_of(ENGINE, clip.voice, "sk", clip.text, clip.take, None)
        plp = cache.logits(self.judge, key, r[0], r[1], cache_dir=self.cache_dir)
        wav = cache.clip_path(key, self.cache_dir)
        return plp, wav

    def _letters_margin(self, clip: Clip, wav: Path, word: str, tgt: dict, r: dict, lp_box: list):
        """(margin soft-minus-hard / pos-minus-neg of the letter pair, entry, cls) or None."""
        from tools.sk_diff import letters as L, truth as T
        cls = r["class"]
        if cls not in self.letter_classes or r.get("expected") in (None, "w") or not self.available("letters"):
            return None
        entry = self._letters_entry(cls, r.get("subtype"))
        site = next((s for s in tgt["sites"] if s["index"] == r["index"]), None)
        units = T.parse_units(word)
        if not (site and entry and units):
            return None
        k = next((i for i, u in enumerate(units) if u.start == site["span"][0]), None)
        texts = [u.text for u in units]
        if k is None or "".join(texts) != word:
            return None
        pair = L.pair_for(cls, texts, k, self.lthr.get("soft_e_contrast", "A"))
        if pair is None:
            return None
        try:
            ids_p = self.lt.ids(L.replace_slot(clip.sentence, clip.index, pair[0]))
            ids_n = self.lt.ids(L.replace_slot(clip.sentence, clip.index, pair[1]))
        except (L.LetterError, IndexError):
            return None
        if not lp_box:
            lp_box.append(self.lt.logprobs(wav))
        m = self.lt.ctc(lp_box[0], ids_p) - self.lt.ctc(lp_box[0], ids_n)
        return (None if m != m else float(m)), entry, cls

    def _letters(self, clip: Clip, wav: Path, word: str, tgt: dict, r: dict, lp_box: list):
        got = self._letters_margin(clip, wav, word, tgt, r, lp_box)
        return None if got is None else letters_heard(got[0], got[1], got[2])

    def _letters_entry(self, cls: str, kind):
        ent = (self.lthr.get("thresholds") or {}).get(cls) or {}
        return (ent.get("kinds") or {}).get(kind) or ent.get("line")

    @property
    def anchored_classes(self) -> set:
        """Classes whose letters decision is the ANCHORED one (SOFT_anchored block of the letters thresholds, trusted)."""
        blk = self.lthr.get("SOFT_anchored")
        return {"SOFT"} if blk and blk.get("status") == "trusted" and "SOFT" in self.letter_classes else set()

    def anchored_site(self, word: str, site: dict, clips: list) -> dict:
        """Anchored soft/hard decision of the letters listener for one SOFT site from the clips under test.
        Anchors are rendered in the same carriers, voices and (offset) takes; see letters.anchored."""
        from tools.sk_diff import letters as L, truth as T
        blk = self.lthr["SOFT_anchored"]
        units = T.parse_units(word)
        texts = [u.text for u in units]
        k = next((i for i, u in enumerate(units) if u.start == site["span"][0]), None)
        if k is None or "".join(texts) != word:
            return {"decision": None, "reason": "no-site"}
        pr = L.pair_for("SOFT", texts, k, blk.get("contrast", "A"))
        if pr is None:
            return {"decision": None, "reason": "no-pair"}
        memo: dict = {}

        def lp_of(clip):
            if clip.key not in memo:
                r = cache.render(ENGINE, clip.voice, "sk", clip.text, clip.take, None, engine=self.engine,
                                 cache_dir=self.cache_dir)
                wav = cache.clip_path(clip.key, self.cache_dir)
                memo[clip.key] = self.lt.logprobs(wav) if r is not None and wav.exists() else None
            return memo[clip.key]

        def margin_of(clip):
            lp = lp_of(clip)
            if lp is None:
                return None
            try:
                a = self.lt.ctc(lp, self.lt.ids(L.replace_slot(clip.sentence, clip.index, pr[0])))
                b = self.lt.ctc(lp, self.lt.ids(L.replace_slot(clip.sentence, clip.index, pr[1])))
            except (L.LetterError, IndexError):
                return None
            return L.hs_margin(a - b)

        def anchor_clip_of(clip, spell):
            text = L.engine_with_token(clip.sentence, clip.index, spell)
            if text is None:
                return None
            take = clip.take + L.ANCHOR_TAKE_OFFSET
            return Clip(clip.sentence, clip.index, clip.voice, take, text, cache.key_of(ENGINE, clip.voice, "sk", text, take, None))

        return L.anchored(word, {"units": texts, "k": k}, clips, blk, margin_of=margin_of, anchor_clip_of=anchor_clip_of)

    def decide_item(self, item: dict) -> dict:
        """A canary item through both listeners at calibration level (the site is given, not looked up in truth)."""
        self.last_letters_dist = None            # |margin - threshold| of the letters listener on this item
        got = self._logps(_clip_of(item))
        if got is None:
            return {"phones": None, "letters": None}
        plp, wav = got
        cls, flat = item["class"], item["flat"]
        a, b = item["site"]
        out = {"phones": None, "letters": None, "probe": None}
        try:
            spec = hear.spec_for(cls, item["letters"], flat[a:b], self.vocab)
            sc = hear.score_sites(plp, flat, [{"start": a, "end": b, "readings": spec["readings"]}], self.vocab,
                                  self.vocab.get("<pad>", 0))
            out["phones"] = hear.verdict(spec, hear.margins_of(spec["space"], sc[0]["best"]), hear._block(self.thr))
        except (hear.Unjudgeable, labels.UnknownLabel):
            pass
        if cls == "SOFT" and "SOFT" in self.probe_classes and self.available("probe"):
            import soundfile as sf
            try:
                wavd, sr = sf.read(wav, dtype="float32")
                out["probe"] = self.probe.hear(wavd, sr, plp, flat, a, self.vocab, self.vocab.get("<pad>", 0))
            except Exception:
                pass
        pair = item.get("pair")
        if pair and self.available("letters"):
            from tools.sk_diff import letters as L
            try:
                lp = self.lt.logprobs(wav)
                m = self.lt.ctc(lp, self.lt.ids(pair[0])) - self.lt.ctc(lp, self.lt.ids(pair[1]))
                ent = self._letters_entry(cls, item.get("kind"))
                out["letters"] = letters_heard(None if m != m else float(m), ent, cls)
                if m == m and ent:
                    self.last_letters_dist = abs(float(m) - ent["thr"])
            except L.LetterError:
                pass
        return out

    def hear(self, clip: Clip):
        got = self._logps(clip)
        if got is None:
            return None
        plp, wav = got
        from tools.sk_diff.check import _expected
        res = hear.hear_word(plp, clip.sentence, clip.index, vocab=self.vocab, thresholds=self.thr, truth=self.truth)
        word = hear.sentence_words(clip.sentence)[clip.index][0]
        tgt = _expected(self.truth, clip.sentence, clip.index)
        box: list = []
        out = {}
        for k, r in zip(occ_keys(res), res):
            site = next((x for x in tgt["sites"] if x["index"] == r["index"]), None)
            lm = self._letters_margin(clip, wav, word, tgt, r, box)
            out[k] = {"expected": r.get("expected"), "status": r["status"], "start": site["span"][0] if site else None,
                      "letters_margin": None if lm is None else lm[0],
                      "heard": {"phones": r["heard"], "letters": None if lm is None else letters_heard(*lm)}}
            if self.probe_classes and self.available("probe"):
                out[k]["heard"]["probe"] = self._probe_heard(clip, wav, plp, r, tgt)
        return out


# ------------------------------------------------------------------ context and plan
def default_text_fn(sentence: str, ci: int | None, spell: str | None) -> str:
    if spell is None or ci is None:
        return cache.pipeline_text(sentence)
    from tools.sk_diff import fixsearch as F
    return F.engine_string(sentence, ci, spell)


@dataclass
class Ctx:
    truth: object = None
    trust: dict = None
    ear: object = None
    text_fn: object = default_text_fn
    selftest_fn: object = None          # () -> {"ok": bool, ...}; None = run the real self-test
    guard_fn: object = None             # (word, spell) -> {"verdict": ...}
    _extra: dict = field(default_factory=dict)

    def real(self) -> "Ctx":
        if self.truth is None:
            self.truth = hear.default_truth()
        if self.trust is None:
            self.trust = load_trust()
        if self.ear is None:
            def uses(name):          # the listener list comes from the trust table: no code change to swap a listener
                return [c for c in POLES if (rule_of(self.trust, c) or {}).get("listeners") and
                        name in rule_of(self.trust, c)["listeners"]]
            self.ear = RealEar(truth=self.truth, letter_classes=uses("letters"), probe_classes=uses("probe"))
        if self.selftest_fn is None:
            self.selftest_fn = lambda: ensure_selftest(self)
        return self


def is_single_word(text: str) -> bool:
    t = text.strip()
    return bool(t) and t.isalpha()


def plan(text: str, ctx: Ctx) -> dict:
    """{"mode", "entries":[{word, sentences:[(sentence, index, carrier index|None)], display:(sentence, index)}]}"""
    from tools.sk_diff.check import _expected
    text = text.strip()
    if is_single_word(text):
        w = text.lower()
        sents = gold.carrier_sentences(w)
        return {"mode": "word", "no_sites": [],
                "entries": [{"word": w, "sentences": [(s, i, c) for c, (s, i) in enumerate(zip(sents, CARRIER_SLOT))],
                             "display": (sents[1], CARRIER_SLOT[1])}]}
    ws = hear.sentence_words(text)
    entries, no_sites = [], []
    for i, (w, _b, _a) in enumerate(ws):
        if _expected(ctx.truth, text, i)["sites"]:
            entries.append({"word": w, "sentences": [(text, i, None)], "display": (text, i)})
        else:
            no_sites.append(w)
    return {"mode": "sentence", "entries": entries, "no_sites": no_sites}


def truth_sites(ctx: Ctx, display: tuple) -> list[dict]:
    from tools.sk_diff.check import _expected
    exp = _expected(ctx.truth, *display)
    sites = sorted(exp["sites"], key=lambda s: s["index"])
    return [{**s, "key": k} for s, k in zip(sites, occ_keys(sites))]


# ------------------------------------------------------------------ the verdict
def verdict(text: str, takes: int = TAKES, voices=VOICES, *, spell: str | None = None, ctx: Ctx | None = None) -> dict:
    ctx = (ctx or Ctx()).real()
    st = ctx.selftest_fn()
    st_ok = bool(st.get("ok"))
    pl = plan(text, ctx)
    words = []
    for e in pl["entries"]:
        sites = truth_sites(ctx, e["display"])
        rows, need = [], []
        for s in sites:
            rule = rule_of(ctx.trust, s["class"])
            row = {"class": s["class"], "letters": s["letters"], "occ": s["key"][2], "status": s["status"],
                   "expected": None, "verdict": CANNOT_TELL, "reason": None, "listeners": {}}
            # trust first: a site the tester may never judge (LENGTH ú in manikúra) is `unchecked` whether or not
            # its truth is settled - as no-truth it would block every word that holds one (2026-11-17)
            if rule is None or untrusted_site(rule, s):
                row["reason"] = R_UNTRUSTED
            elif s["status"] != "auto":
                row["reason"] = R_NO_TRUTH
            elif any(not _available(ctx.ear, ln) for ln in rule["listeners"]):
                row["reason"] = R_MISSING
            else:
                need.append((row, s, rule["listeners"]))
            rows.append(row)
        if need and st_ok:
            heard: dict = {}
            clips: list = []
            for sentence, index, ci in e["sentences"]:
                for v in voices:
                    for t in range(takes):
                        clip_text = ctx.text_fn(sentence, ci, spell)
                        clip = Clip(sentence, index, v, t, clip_text,
                                    cache.key_of(ENGINE, v, "sk", clip_text, t, None))
                        clips.append(clip)
                        for k, r in (ctx.ear.hear(clip) or {}).items():
                            h = heard.setdefault(k, {"expected": None, "phones": [], "letters": []})
                            if r.get("expected") is not None:
                                h["expected"] = r["expected"]
                            for lname, val in r["heard"].items():
                                h.setdefault(lname, []).append(val)
            for row, s, listeners in need:
                h = heard.get(s["key"], {"expected": None})
                row["expected"] = h["expected"]
                fracs = {}
                anch = row["class"] in getattr(ctx.ear, "anchored_classes", ())
                for ln in listeners:
                    if ln == "letters" and anch:
                        a = ctx.ear.anchored_site(e["word"], s, clips)
                        f = None if a.get("decision") is None or h["expected"] is None else float(a["decision"] == h["expected"])
                        n = len(h.get(ln, []))
                        fracs[ln] = f
                        row["listeners"][ln] = {"right_fraction": f, "n": n, "anchored": {
                            k2: a.get(k2) for k2 in ("decision", "p", "sep", "reason") if k2 in a}}
                        continue
                    f, n = fraction(h.get(ln, []), h["expected"])
                    fracs[ln] = f
                    row["listeners"][ln] = {"right_fraction": None if f is None else round(f, 3), "n": n}
                row["verdict"], row["reason"] = decide_site(fracs)
        elif need:                                   # self-test failed: no listening at all
            for row, _s, _l in need:
                row["reason"] = R_SELFTEST
        wv, why, unchecked = word_verdict(rows, st_ok)
        words.append({"word": e["word"], "verdict": wv, "reason": why, "unchecked": unchecked, "sites": rows})
    out = {"input": text.strip(), "mode": pl["mode"], "spell": spell, "takes": takes, "voices": list(voices),
           "selftest": {k: st.get(k) for k in ("ok", "match", "n", "why", "missing") if k in st},
           "words": words, "no_sites": pl["no_sites"], "exit": exit_code(words, st_ok)}
    if not words:
        out["words"] = [{"word": text.strip(), "verdict": CANNOT_TELL, "reason": R_NO_TRUTH if st_ok else R_SELFTEST,
                         "unchecked": [], "sites": []}] if pl["mode"] == "word" else []
        out["exit"] = exit_code(out["words"], st_ok)
    return out


def _available(ear, listener: str) -> bool:
    f = getattr(ear, "available", None)
    return True if f is None else bool(f(listener))


def site_str(s: dict) -> str:
    v = s["verdict"] + (f"({s['reason']})" if s["reason"] else "")
    return f"{s['class']}:{s['letters']}={v}"


def format_lines(res: dict) -> list[str]:
    lines = []
    for w in res["words"]:
        lines.append(f"{w['word']} | {w['verdict']} | {w['reason'] or '-'} | "
                     + (" ".join(site_str(s) for s in w["sites"]) or "-"))
    if res.get("no_sites"):
        lines.append(f"no sites: {len(res['no_sites'])} words")
    return lines


# ------------------------------------------------------------------ the gate
def _site_map(res: dict) -> dict:
    w = res["words"][0] if res["words"] else {"sites": []}
    return {(s["class"], s["letters"], s["occ"]): s for s in w["sites"]}


@contextlib.contextmanager
def without_live_row(word: str, engine: str | None = None):
    """Inside the block slovak's merged fix table lacks the row(s) of `word` (key or `from` equal to the word or its
    softened form), so the "live" chain is the raw/app spelling and an already-live row is judged against it,
    not against itself. In-process only; nothing on disk changes."""
    import re
    import slovak
    engine = engine or ENGINE
    orig = slovak._load_fixes
    hide = {word.lower(), slovak.soften(word).lower()}

    def patched(eng):
        table, pat = orig(eng)
        if eng != engine or not (hide & set(table)):
            return table, pat
        t = {k: v for k, v in table.items() if k not in hide}
        pat = re.compile(r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(t, key=len, reverse=True)) + r")(?!\w)",
                         re.IGNORECASE) if t else None
        return t, pat

    slovak._load_fixes = patched
    try:
        yield
    finally:
        slovak._load_fixes = orig


def gate_detail(word: str, candidate: str, *, takes: int = TAKES, voices=VOICES, ctx: Ctx | None = None,
                verdict_fn=None, guard_fn=None) -> dict:
    """{ok, reasons, before, after, guard}: before/after are the word verdicts of the raw (row removed) and candidate
    spelling. Refused when (a) the raw spelling is not measured WRONG, (b) a WRONG site is not RIGHT in the candidate
    or a RIGHT site is not, (c) any candidate site is WRONG, a site that was RIGHT or CANNOT_TELL turned WRONG, or the
    candidate WORD verdict is not RIGHT (trust.json fix_requires; untrusted-class sites are `unchecked`, as in the
    word verdict), (d) the guard does not pass."""
    word = word.lower()
    ctx = (ctx or Ctx()).real() if verdict_fn is None else (ctx or Ctx())
    vf = verdict_fn or (lambda w, spell=None: verdict(w, takes, voices, spell=spell, ctx=ctx))
    with without_live_row(word):
        live, cand = vf(word, None), vf(word, candidate)
    lw = live["words"][0] if live["words"] else {"verdict": CANNOT_TELL, "reason": R_NO_TRUTH}
    cw = cand["words"][0] if cand["words"] else {"verdict": CANNOT_TELL, "reason": R_NO_TRUTH}
    reasons = []
    if lw["verdict"] != WRONG:
        reasons.append(f"(a) live spelling not measured WRONG ({lw['verdict']}"
                       + (f", {lw['reason']}" if lw.get("reason") else "") + ")")
    lm, cm = _site_map(live), _site_map(cand)
    for k, s in lm.items():
        c = cm.get(k)
        cv = c["verdict"] if c else "missing"
        if s["verdict"] == WRONG and cv != RIGHT:
            reasons.append(f"(b) site {k[0]}:{k[1]} was WRONG, candidate {cv}")
        if s["verdict"] == RIGHT and cv != RIGHT:
            reasons.append(f"(b) site {k[0]}:{k[1]} was RIGHT, candidate {cv}")
        if s["verdict"] == CANNOT_TELL and cv == WRONG:
            reasons.append(f"(b) site {k[0]}:{k[1]} was CANNOT_TELL, candidate WRONG")
    for k, c in cm.items():
        if c["verdict"] == WRONG:
            reasons.append(f"(c) candidate site {k[0]}:{k[1]} is WRONG")
    if cw["verdict"] != RIGHT:
        reasons.append(f"(c) candidate word verdict {cw['verdict']}"
                       + (f" ({cw['reason']})" if cw.get("reason") else "") + ", fix_requires RIGHT")
    g = None
    try:
        gf = guard_fn or ctx.guard_fn or _default_guard(ctx)
        g = (gf(word, candidate) or {}).get("verdict")
    except Exception as e:                                          # no renders, no judge ...
        g = f"error:{type(e).__name__}"
    if g != "pass":
        reasons.append(f"(d) guard {g}")
    return {"ok": not reasons, "reasons": reasons, "before": lw["verdict"], "after": cw["verdict"], "guard": g}


_GUARD_RENDERS: dict = {}


def _default_guard(ctx: Ctx):
    from tools.sk_diff import guard as G
    if "r" not in _GUARD_RENDERS:
        _GUARD_RENDERS["r"] = G.CacheRenders()
    return lambda w, s: G.check(w, s, renders=_GUARD_RENDERS["r"], truth=ctx.truth)


_GATE_MEMO: dict = {}


def gate_inputs_sig() -> str:
    """sha of everything a gate answer depends on besides (word, candidate): the live and staged fix files, the
    trust table, thresholds, probe weights, canary, every data/sk_diff_*.json (votes ...), the hard-word table and
    the truth and grammar sources. A changed input gives a new memo key."""
    ps = [LIVE_FILE, STAGED, TRUST_PATH, PROBE_WEIGHTS, CANARY_PATH, *THRESH.values(),
          ROOT / "data" / "sk_hard_words.json", ROOT / "tools" / "sk_diff" / "truth.py",
          ROOT / "tools" / "sk_diff" / "grammar.py"]
    ps += sorted((ROOT / "data").glob("sk_diff_*.json"))
    seen = dict.fromkeys(str(p) for p in ps)
    return hashlib.sha256("|".join(f"{p}:{file_sha(Path(p))}" for p in seen).encode()).hexdigest()[:16]


def gate(word: str, candidate: str, **kw) -> tuple[bool, list[str]]:
    """The one gate for fixes -> (ok, reasons). Memoised per process for the default (real) listeners, keyed on the
    sha of the live file, the staged file and the truth inputs as well as (word, candidate)."""
    if not kw:
        k = (word.lower(), candidate, gate_inputs_sig())
        if k not in _GATE_MEMO:
            d = gate_detail(word, candidate)
            _GATE_MEMO[k] = (d["ok"], d["reasons"])
        return _GATE_MEMO[k]
    d = gate_detail(word, candidate, **kw)
    return d["ok"], d["reasons"]


def filter_rows(rows: dict, path=None, gate_fn=None) -> tuple[dict, list[dict]]:
    """Split {word: row} into (rows the gate lets through, [{word, say, reasons}]). gate_fn None = the real gate;
    tests inject a fake. The path plays no part: a file name never switches the gate off."""
    gf = gate_fn or gate
    kept, bad = {}, []
    for w, r in rows.items():
        ok, why = gf(w, r.get("say"))
        if ok:
            kept[w] = r
        else:
            bad.append({"word": w, "say": r.get("say"), "reasons": why})
    return kept, bad


# ------------------------------------------------------------------ shas, canary, self-test
def _stat_sig(p: Path) -> str:
    st = p.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def file_sha(p: Path, memo_path: Path | None = None, n: int = 12) -> str | None:
    """sha256 prefix of a file; big model files are re-hashed only when size or mtime changed."""
    p = Path(p)
    if not p.exists():
        return None
    mp = Path(memo_path or SHA_MEMO)
    try:
        memo = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        memo = {}
    sig = _stat_sig(p)
    ent = memo.get(str(p.resolve()))
    if ent and ent.get("sig") == sig:
        return ent["sha"][:n]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    memo[str(p.resolve())] = {"sig": sig, "sha": h.hexdigest()}
    try:
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(memo), encoding="utf-8")
    except OSError:
        pass
    return h.hexdigest()[:n]


def current_shas(trust_path: Path | None = None, thresholds: dict | None = None, models: dict | None = None) -> dict:
    """Both model files, the three thresholds files and the trust table."""
    if models is None:
        from tools.sk_loop import judge as J
        from tools.sk_diff import letters as L
        models = {"phones_model": [J.JUDGE_DIR / J.MODEL_FILE],
                  "letters_model": [L.MODEL_DIR / "model.onnx", L.MODEL_DIR / "model.onnx.data"]}
    out = {}
    for name, files in models.items():
        out[name] = "+".join(str(file_sha(f)) for f in files)
    out["thresholds"] = {k: file_sha(p) for k, p in (thresholds or THRESH).items()}
    out["trust"] = file_sha(trust_path or TRUST_PATH)
    out["probe_weights"] = file_sha(PROBE_WEIGHTS)
    return out


def selftest(ear, canary: dict, shas: dict, min_match: float = 0.9) -> dict:
    """Replay the canary clips: pass = match >= min_match per listener the canary carries (phones, letters, probe)
    and the sha of the thresholds files, the trust table, the probe weights (when the canary recorded them) and BOTH
    listener models equal the canary's (--build-canary re-pins after a deliberate change). A listener whose model is
    absent (ear.available(...) False) is reported in `missing` and skipped: its sha and match do not count."""
    items = canary.get("items", [])
    want = canary.get("shas", {})
    missing = [ln for ln in ("letters", "probe") if not _available(ear, ln)]
    keys = ["phones_model", "thresholds", "trust"] + ([] if "letters" in missing else ["letters_model"]) + \
        (["probe_weights"] if "probe_weights" in want and "probe" not in missing else [])
    changed = [k for k in keys if shas.get(k) != want.get(k)]
    models_equal = not [k for k in changed if k.endswith("_model") or k == "probe_weights"]
    ok_count, n_ln = Counter(), Counter()
    for it in items:
        got = ear.decide_item(it)
        for ln, exp in it["expected"].items():
            if ln in missing:
                continue
            n_ln[ln] += 1
            ok_count[ln] += got.get(ln) == exp
    n = len(items)
    lns = [ln for ln in ("phones", "letters", "probe") if ln not in missing and (n_ln[ln] or ln == "phones")]
    match = {ln: round(ok_count[ln] / n_ln[ln], 3) if n_ln[ln] else 0.0 for ln in lns}
    ok = bool(n) and not changed and all(m >= min_match for m in match.values())
    why = ([f"sha changed: {', '.join(changed)}"] if changed else []) + \
        [f"{ln} match {m} < {min_match}" for ln, m in match.items() if m < min_match] + ([] if n else ["empty canary"])
    return {"ok": ok, "match": match, "n": n, "models_equal": models_equal,
            "thresholds_equal": shas.get("thresholds") == want.get("thresholds"),
            "trust_equal": shas.get("trust") == want.get("trust"),
            "missing": [f"{ln}:{R_MISSING}" for ln in missing], "why": why}


def ensure_selftest(ctx: Ctx, *, canary_path: Path | None = None, cache_path: Path | None = None,
                    shas_fn=None) -> dict:
    """The self-test, replayed only when no fresh pass exists for the current sha set."""
    cp, sp = Path(canary_path or CANARY_PATH), Path(cache_path or SELFTEST_PATH)
    if not cp.exists():
        return {"ok": False, "why": ["no canary file; run --build-canary"]}
    shas = (shas_fn or current_shas)()
    key = hashlib.sha256((json.dumps(shas, sort_keys=True) + file_sha(cp)).encode()).hexdigest()[:16]
    try:
        old = json.loads(sp.read_text(encoding="utf-8"))
        if old.get("ok") and old.get("key") == key:
            return old
    except (OSError, ValueError):
        pass
    canary = json.loads(cp.read_text(encoding="utf-8"))
    min_match = load_trust(TRUST_PATH if ctx.trust is None else None).get("selftest", {}).get("min_match", 0.9) \
        if ctx.trust is None else ctx.trust.get("selftest", {}).get("min_match", 0.9)
    res = {**selftest(ctx.ear, canary, shas, min_match), "key": key, "date": dt.date.today().isoformat()}
    try:
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
    return res


def near_items(pool: dict, taken: set, per_pole: int = NEAR_PER_POLE) -> list[dict]:
    """Items whose letters margin lies in the SECOND QUARTILE of the distance to the threshold (closer than the median
    clip but not the closest quarter), per pole, still labelled by their pole. pool: (cls, label) ->
    [(distance, item, got)]. Fewer or none when the pool is too small."""
    out, used = [], set(taken)
    for k in sorted(pool):
        rows = sorted(pool[k], key=lambda r: r[0])
        n = len(rows)
        if n < 8:
            continue
        band = rows[n // 4: n // 2]
        words = set()
        for dist, item, got in band:
            if len(words) >= per_pole:
                break
            if item["key"] in used or item["word"] in words:
                continue
            words.add(item["word"])
            used.add(item["key"])
            out.append({**item, "near_threshold": round(dist, 4),
                        "expected": {k2: v2 for k2, v2 in got.items() if v2 is not None}})
    return out


def build_canary(ear, path: Path | None = None, log=print) -> dict:
    """40 held-out calibration clips (voices F3, M3; 10 per pole of SOFT and VOICE) whose current decisions of
    BOTH listeners equal the label. Each item carries what the replay needs (sentence phones, site span,
    spelling pair), so the replay does not depend on the truth tables. A clip missing from the cache is
    re-rendered through cache.render when the item is replayed."""
    from tools.sk_diff import calibrate as C, letters as L, truth as T
    trust = load_trust()
    ctrl = C.select_controls(T.load_wikipron(T.SRC / "slk_latn_broad.tsv"), C.load_freq(), set(gold.GOLD),
                             labels.load_vocab())
    words = ctrl["words"]
    contrast = ear.lthr.get("soft_e_contrast", "A")
    jobs = C.render_plan(C.triples(sorted(words)), C.HELD_VOICES)
    picked: dict = {}
    pool: dict = {}                          # (cls, label) -> [(distance to the letters threshold, item, got)]
    pool_seen: Counter = Counter()
    seen_words: Counter = Counter()
    per_voice: Counter = Counter()           # the canary is spread over the held-out voices
    for s, v, t, final in jobs:
        if t != 0:
            continue
        toks = [m.group().lower() for m in hear.WORD_RE.finditer(s["sentence"])]
        flat, offs = [], []
        for w in toks:
            offs.append(len(flat))
            flat += words[w]["phones"] if w in words and w in s["words"] else C.espeak_phones(w)
        for si, w in enumerate(s["words"]):
            idx = C.SLOTS[s["frame"]][si]
            units = T.parse_units(w)
            al = T.align(units, words[w]["phones"]) if units else None
            texts = [u.text for u in units] if units else []
            for st in words[w]["sites"]:
                cls, label = st["cls"], st["truth"]
                if cls not in ("SOFT", "VOICE") or not rule_of(trust, cls):
                    continue
                full = len(picked.setdefault((cls, label), [])) >= CANARY_PER_POLE or seen_words[(cls, label, w)] \
                    or per_voice[(cls, label, v)] >= -(-CANARY_PER_POLE // len(C.HELD_VOICES))
                if full and not (cls == "VOICE" and pool_seen[(cls, label)] < NEAR_POOL_PER_POLE
                                 and not seen_words[(cls, label, w)]):
                    continue
                k = next((i for i, (a, b, _) in enumerate(al or []) if a == st["start"] and b == st["end"]
                          and texts[i] == st["letters"]), None)
                pr = L.pair_for(cls, texts, k, contrast) if k is not None else None
                if pr is None:
                    continue
                item = {"key": cache.key_of(ENGINE, v, "sk", final, t, None), "sentence": s["sentence"],
                        "word_index": idx, "word": w, "voice": v, "take": t, "text": final, "class": cls,
                        "letters": st["letters"], "kind": st["kind"], "label": label, "flat": flat,
                        "site": [offs[idx] + st["start"], offs[idx] + st["end"]],
                        "pair": [L.replace_slot(s["sentence"], idx, pr[0]), L.replace_slot(s["sentence"], idx, pr[1])]}
                got = ear.decide_item(item)
                if got["phones"] != label or got["letters"] != label:
                    continue
                if cls == "SOFT" and "SOFT" in ear.probe_classes and got.get("probe") != label:
                    continue
                dist = getattr(ear, "last_letters_dist", None)
                if full:                     # beyond the cap: only a candidate for the near-threshold items
                    pool_seen[(cls, label)] += 1
                    if dist is not None:
                        pool.setdefault((cls, label), []).append((dist, item, got))
                    continue
                if dist is not None:
                    pool.setdefault((cls, label), []).append((dist, item, got))
                per_voice[(cls, label, v)] += 1
                picked[(cls, label)].append({**item, "expected": {k2: v2 for k2, v2 in got.items() if v2 is not None}})
                seen_words[(cls, label, w)] += 1
    items = [it for k in sorted(picked) for it in picked[k]]
    near = near_items(pool, {it["key"] for it in items})
    items += near
    log(f"canary: {dict(Counter((i['class'], i['label']) for i in items))} near-threshold: {len(near)}")
    doc = {"version": 1, "date": dt.date.today().isoformat(), "shas": current_shas(),
           "note": "held-out calibration clips (voices F3, M3); expected = the decisions of both listeners that "
                   "match the label. Built by tools.sk_diff.verdict --build-canary; never edit by hand.",
           "items": items}
    Path(path or CANARY_PATH).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ recheck of the staged file
def recheck_staged(staged: Path | None = None, live: Path | None = None, *, write: bool = False,
                   detail_fn=None, out_path: Path | None = None, log=None) -> dict:
    """Run the gate on every staged row that is not already identical in the live file."""
    sp, lp = Path(staged or STAGED), Path(live or LIVE_FILE)
    doc = json.loads(sp.read_text(encoding="utf-8"))
    live_rows = json.loads(lp.read_text(encoding="utf-8")).get("words", {}) if lp.exists() else {}
    detail_fn = detail_fn or (lambda w, s: gate_detail(w, s))
    table, keep = [], {}
    for w, r in doc.get("words", {}).items():
        lr = live_rows.get(w)
        if lr and lr.get("from") == r.get("from") and lr.get("say") == r.get("say"):
            keep[w] = r
            continue
        d = detail_fn(w, r["say"])
        ok, mode = d["ok"], "gate"
        if not ok and str(r.get("source", "")).startswith("ear"):       # D18: judged as promote judges them
            from tools.sk_diff.apply import classify_gate
            ok, mode, _why = classify_gate(d, r["source"])
        row = {"word": w, "spelling": r["say"], "before": d["before"], "after": d["after"], "guard": d["guard"],
               "decision": "keep" if ok else "drop", "reasons": [] if ok and mode != "gate" else d["reasons"]}
        if mode != "gate" and ok:
            row["mode"] = mode
        table.append(row)
        if log:
            log(line_of_recheck(row))
        if ok:
            keep[w] = r
    dropped = [t for t in table if t["decision"] == "drop"]
    res = {"date": dt.date.today().isoformat(), "staged_file": str(sp.name), "written": bool(write),
           "checked": len(table), "kept": len(table) - len(dropped), "dropped": dropped, "table": table}
    if write and dropped:
        doc["words"] = keep
        sp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    op = Path(out_path or RECHECK_OUT)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def line_of_recheck(r: dict) -> str:
    return (f"{r['word']} | {r['spelling']} | {r['before']} | {r['after']} | {r['guard']} | {r['decision']}"
            + (f" ({'; '.join(r['reasons'])})" if r["reasons"] else ""))


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.verdict")
    ap.add_argument("text", nargs="?", help="a word, or a sentence in quotes")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--takes", type=int, default=TAKES)
    ap.add_argument("--voices", nargs="+", default=list(VOICES))
    ap.add_argument("--gate", metavar="SPELLING", help="run the fix gate on this candidate spelling")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build-canary", action="store_true")
    ap.add_argument("--recheck-staged", action="store_true")
    ap.add_argument("--write", action="store_true", help="with --recheck-staged: remove the dropped rows")
    a = ap.parse_args(argv)
    ctx = Ctx().real()
    if a.build_canary:
        doc = build_canary(ctx.ear)
        print(f"canary: {len(doc['items'])} items -> {CANARY_PATH.name}")
        return 0
    if a.selftest:
        cp = Path(CANARY_PATH)
        if not cp.exists():
            print("selftest: FAILED (no canary file)")
            return 3
        res = selftest(ctx.ear, json.loads(cp.read_text(encoding="utf-8")), current_shas(),
                       ctx.trust.get("selftest", {}).get("min_match", 0.9))
        print(f"selftest: {'PASS' if res['ok'] else 'FAILED'} match={res['match']} n={res['n']} "
              f"models_equal={res['models_equal']} thresholds_equal={res['thresholds_equal']} "
              f"trust_equal={res['trust_equal']} missing={res['missing']} {'; '.join(res['why'])}")
        if res["ok"]:
            ensure_selftest(ctx)          # leaves the fresh pass in out/sk-diff/selftest.json
        return 0 if res["ok"] else 3
    if a.recheck_staged:
        res = recheck_staged(write=a.write, log=print)
        print(f"checked {res['checked']} kept {res['kept']} dropped {len(res['dropped'])} "
              f"written={res['written']} -> {RECHECK_OUT.name}")
        return 0
    if not a.text:
        ap.error("give a word or sentence")
    if a.gate:
        d = gate_detail(a.text.strip().lower(), a.gate, takes=a.takes, voices=a.voices, ctx=ctx)
        print(json.dumps(d, ensure_ascii=False, indent=1) if a.json else
              f"{a.text} | {a.gate} | {'OK' if d['ok'] else 'REFUSED'} | before {d['before']} after {d['after']} "
              f"guard {d['guard']}" + ("" if d["ok"] else " | " + "; ".join(d["reasons"])))
        return 0 if d["ok"] else 1
    res = verdict(a.text, a.takes, a.voices, ctx=ctx)
    print(json.dumps(res, ensure_ascii=False, indent=1) if a.json else "\n".join(format_lines(res)))
    return res["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
