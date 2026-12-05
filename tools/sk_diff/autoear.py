"""An automatic listening check, end to end: one scripted decision per word, nobody listens.

    python -m tools.sk_diff.autoear <words...> [--from-held] [--out docs/evidence/sk-diff-autoear.json] [--no-stage]

Per word (decide()):
  a. truth.expected: a SOFT / VOICE site at conflict or hold-ear and no L vote -> `needs-annotation`
     (never a guess; see tools.sk_diff.annotate).
  b. hear the LIVE pipeline rendering (3 carriers x F1, M1 x 5 takes, cached) with hear_word.
  c. every auto site of a trusted class heard as expected in >= 80 % of the renders -> `ok-as-is`
     (or `keep-ear-row` when the main file holds an ear row for the word).
  d. otherwise candidates from LETTER levers only, at the wrong sites: hard y/ý before i/í, è before e,
     an inner capital consonant, the raw spelling (when soften() is what makes it wrong), and for VOICE
     faults the letter that writes the expected sound on top of those. No inserted h, no break marks,
     no doubled consonants. At most 8; all measured with 12 renders, the best two with 30.
  e. accepted only if ALL hold: every checked site heard as expected in >= 80 % of the 30 renders; no site
     that was right in the live rendering got worse (tolerance 0.15); guard.check passes; the e-score of
     the vowel is not worse than raw's where it applies. The best accepted -> `fix` (a staged row), none ->
     `stuck` with every candidate's numbers.
  f. An existing main-file row whose source contains "ear" is replaced only by a `fix` that beats the live
     rendering by >= 0.30 (the row then carries overrides_ear); otherwise `keep-ear-row`.
Rows are ADDED to data/sk_fixes.supertonic.diff.staged.json; nothing else under data/ is written.

Everything that touches the engine, the judge, the truth or the guard lives in `Env`, so tests run on fakes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold, hear, labels  # noqa: E402

ENGINE = "supertonic"
VOICES = ("F1", "M1")
SLOT = (0, 3, 4)
LIVE_TAKES, STAGE1_TAKES, STAGE2_TAKES = 5, 2, 5
CAP = 8
TOP_N = 2
PASS_FRAC = 0.80
TOL = 0.15
MIN_N2 = 24
MAX_E_DROP = 3.0
EAR_MARGIN = 0.30
SOURCE = "sk_diff.autoear"
STAGED = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.staged.json"
MAIN = ROOT / "data" / f"sk_fixes.{ENGINE}.json"
DIFF = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.json"
HELD = ROOT / "docs" / "evidence" / "sk-diff-sweep-held.json"
OUT = ROOT / "docs" / "evidence" / "sk-diff-autoear.json"
LEVER_VOWEL = {"i": "y", "í": "ý", "e": "è"}
TO_VOICELESS = {"v": "f", "b": "p", "d": "t", "ď": "ť", "g": "k", "z": "s", "ž": "š"}
TO_VOICED = {v: k for k, v in TO_VOICELESS.items()}


# ---------------------------------------------------------------- candidates (letter levers only)
def _lever_at(word: str, starts: list[int]) -> str | None:
    chars = list(word)
    for i in starts:
        rep = LEVER_VOWEL.get(word[i + 1:i + 2])
        if rep is None:
            return None
        chars[i + 1] = rep
    return "".join(chars)


def _cap_at(word: str, starts: list[int]) -> str | None:
    if not starts or any(i == 0 for i in starts):
        return None
    chars = list(word)
    for i in starts:
        chars[i] = chars[i].upper()
    return "".join(chars)


def _voice_at(spell: str, fixes: list[tuple[int, str]]) -> str | None:
    """fixes: (letter index in the RAW word, 'voiced' | 'voiceless'); indices stay valid: lengths do not change."""
    chars = list(spell)
    changed = False
    for i, want in fixes:
        c = chars[i].lower()
        rep = (TO_VOICELESS if want == "voiceless" else TO_VOICED).get(c)
        if rep:
            chars[i] = rep
            changed = True
    return "".join(chars) if changed else None


def lever_candidates(word: str, soft_starts: list[int], voice_fixes: list[tuple[int, str]],
                     cap: int = CAP, skip: set[str] = frozenset()) -> list[dict]:
    """[{label, spell}] raw first; only letter levers (no inserted letter, no break mark, no doubling)."""
    out, seen = [], set(skip)

    def add(label, spell):
        if spell and spell not in seen and len(out) < cap:
            seen.add(spell)
            out.append({"label": label, "spell": spell})

    add("raw", word)
    lev, cp = _lever_at(word, soft_starts) if soft_starts else None, _cap_at(word, soft_starts)
    add("lever", lev)
    add("cap", cp)
    if len(soft_starts) > 1:                      # mixes of lever / cap per site
        for combo in itertools.product(("lever", "cap"), repeat=len(soft_starts)):
            if len(set(combo)) < 2:
                continue
            chars = list(word)
            ok = True
            for i, how in zip(soft_starts, combo):
                if how == "lever" and word[i + 1:i + 2] in LEVER_VOWEL:
                    chars[i + 1] = LEVER_VOWEL[word[i + 1]]
                elif how == "cap" and i > 0:
                    chars[i] = chars[i].upper()
                else:
                    ok = False
            if ok:
                add("+".join(combo), "".join(chars))
    if voice_fixes:
        for label, base in (("raw", word), ("lever", lev), ("cap", cp)):
            if base:
                add(f"{label}+voice", _voice_at(base, voice_fixes))
    return out


# ---------------------------------------------------------------- the decision
def _key(s: dict):
    return (s["class"], s["letters"], s.get("occ", 0))


def _checked(meas: dict) -> list[dict]:
    return [s for s in meas["sites"] if s.get("checked")]


def _all_right(meas: dict) -> float | None:
    return meas.get("all_right_frac")


def judge_candidate(cand: dict, live: dict, ref_e, guard_res: dict | None) -> dict:
    """Acceptance (e): returns {accepted, reasons}."""
    m = cand["m"]
    why = []
    if (m.get("n") or 0) < MIN_N2:
        why.append(f"only {m.get('n')} renders")
    live_by = {_key(s): s for s in live["sites"]}
    for s in _checked(live):
        c = next((x for x in m["sites"] if _key(x) == _key(s)), None)
        if c is None or c.get("right_frac") is None:
            why.append(f"site {s['class']}:{s['letters']} not judged")
        elif c["right_frac"] < PASS_FRAC:
            why.append(f"site {s['class']}:{s['letters']} right {c['right_frac']:.2f} < {PASS_FRAC}")
    for c in m["sites"]:
        o = live_by.get(_key(c))
        if o is None or o.get("right_frac") is None or c.get("right_frac") is None:
            continue
        if o["right_frac"] >= 0.5 and c["right_frac"] < o["right_frac"] - TOL:
            why.append(f"site {c['class']}:{c['letters']} worse than live ({o['right_frac']:.2f} -> {c['right_frac']:.2f})")
    e = m.get("e_mean")
    if e is not None and ref_e is not None and e < ref_e - MAX_E_DROP:
        why.append(f"vowel e-score {e:.1f} < raw {ref_e:.1f} - {MAX_E_DROP}")
    if guard_res is None or guard_res.get("verdict") != "pass":
        why.append(f"guard {None if guard_res is None else guard_res.get('verdict')}")
    return {"accepted": not why, "reasons": why}


def _site_start(exp: dict, cls: str, letters: str, occ: int):
    n = 0
    for s in sorted(exp["sites"], key=lambda s: s["span"][0]):
        if s["class"] == cls and s["letters"] == letters:
            if n == occ:
                return s["span"][0]
            n += 1
    return None


def decide(word: str, env, *, cap: int = CAP) -> dict:
    word = word.lower()
    exp = env.expected(word)
    res: dict = {"word": word, "decision": None, "spelling": None, "right_frac": None, "n": None, "guard": None}
    open_ = [s for s in exp["sites"] if s["class"] in ("SOFT", "VOICE") and s["status"] != "auto"]
    if open_ and not exp.get("l", {}).get("vote"):
        res.update(decision="needs-annotation",
                   sites=[{"class": s["class"], "letters": s["letters"], "status": s["status"]} for s in open_])
        return res
    live = env.measure(word, None, LIVE_TAKES)
    res["live"] = _slim(live)
    ear = env.ear_row(word)
    checked = _checked(live)
    if not checked:
        res["decision"] = "no-checkable-site"
        return res
    wrong = [s for s in checked if s["right_frac"] < PASS_FRAC]
    res["right_frac"], res["n"] = _all_right(live), live.get("n")
    if not wrong:
        res["decision"] = "keep-ear-row" if ear else "ok-as-is"
        res["spelling"] = ear["say"] if ear else None
        return res
    soft, voice = [], []
    for s in wrong:
        st = _site_start(exp, s["class"], s["letters"], s.get("occ", 0))
        if st is None:
            continue
        if s["class"] == "SOFT":
            soft.append(st)
        elif s["class"] == "VOICE" and len(s["letters"]) == 1:
            voice.append((st, "voiceless" if s["expected"] in ("voiceless", "f") else "voiced"))
    frm, why = env.soften_from(word)
    cands = lever_candidates(word, sorted(set(soft)), voice, cap, skip={frm} if frm else set())
    if not cands:
        res.update(decision="stuck", reason="no letter lever for the wrong sites", candidates=[])
        return res
    for c in cands:
        c["m"] = env.measure(word, c["spell"], STAGE1_TAKES)
    ranked = sorted(cands, key=lambda c: (-(_all_right(c["m"]) or 0), -sum(
        s["right_frac"] or 0 for s in _checked(c["m"]))))
    top = ranked[:TOP_N]
    for c in top:
        c["m"] = env.measure(word, c["spell"], STAGE2_TAKES)
    top.sort(key=lambda c: -(_all_right(c["m"]) or 0))
    raw_c = next((c for c in cands if c["spell"] == word), None)
    ref_e = (raw_c or {"m": live})["m"].get("e_mean")
    for c in top:
        c["guard"] = env.guard(word, c["spell"])
        c["judged"] = judge_candidate(c, live, ref_e, c["guard"])
    res["candidates"] = [{"label": c["label"], "spell": c["spell"], "n": c["m"].get("n"),
                          "right_frac": _all_right(c["m"]), "guard": (c.get("guard") or {}).get("verdict"),
                          "accepted": (c.get("judged") or {}).get("accepted"),
                          "reasons": (c.get("judged") or {}).get("reasons"),
                          "sites": _slim(c["m"])["sites"]} for c in ranked]
    best = next((c for c in top if c["judged"]["accepted"]), None)
    if best is None:
        b = top[0]
        res.update(decision="keep-ear-row" if ear else "stuck", spelling=ear["say"] if ear else None,
                   best_spell=b["spell"], right_frac=_all_right(b["m"]), n=b["m"].get("n"),
                   guard=(b.get("guard") or {}).get("verdict"))
        return res
    gain = (_all_right(best["m"]) or 0) - (_all_right(live) or 0)
    res.update(spelling=best["spell"], right_frac=_all_right(best["m"]), n=best["m"].get("n"),
               guard=best["guard"]["verdict"], gain_over_live=round(gain, 3))
    if ear and gain < EAR_MARGIN:
        res["decision"] = "keep-ear-row"
        res["spelling"] = ear["say"]
        res["reason"] = f"best {best['spell']} beats the live rendering by {gain:.2f} < {EAR_MARGIN}"
        return res
    if frm is None:
        res.update(decision="stuck", reason=f"no stable `from`: {why}")
        return res
    clash = env.collision(word, frm)
    if clash:
        res.update(decision="stuck", reason=clash)
        return res
    gate_fn = getattr(env, "gate", None)           # the one front door for fixes (tools.sk_diff.verdict.gate)
    if gate_fn is not None:
        g_ok, g_why = gate_fn(word, best["spell"])
        if not g_ok:
            res.update(decision="stuck", reason="verdict gate: " + "; ".join(g_why))
            return res
    row = {"from": frm, "say": best["spell"], "class": "SOFT_OVER", "lemma": word, "lever": env.lever_type(word, best["spell"]),
           "renders": best["m"].get("n"), "right_frac": _all_right(best["m"]), "before": _all_right(live),
           "after": _all_right(best["m"]), "guard": best["guard"]["verdict"], "source": SOURCE,
           "date": dt.date.today().isoformat()}
    if ear:
        row["overrides_ear"] = True
    res.update(decision="fix", row=row)
    return res


def _slim(m: dict) -> dict:
    return {"n": m.get("n"), "all_right_frac": m.get("all_right_frac"), "e_mean": m.get("e_mean"),
            "sites": [{k: s.get(k) for k in ("class", "letters", "occ", "status", "expected", "right_frac", "n", "checked")}
                      for s in m["sites"]]}


# ---------------------------------------------------------------- the real environment
class Env:
    """Engine, judge, truth, thresholds, guard and the fix files. Every method is replaceable in tests."""

    def __init__(self, engine=None, judge=None, truth=None, vocab=None, thresholds=None, cache_dir=None,
                 vowel_fn=None, guard_fn=None, main_path=MAIN, diff_path=DIFF, staged_path=STAGED, voices=VOICES):
        self.engine, self.cache_dir, self.voices = engine, cache_dir, tuple(voices)
        self._judge, self._truth, self._vocab = judge, truth, vocab
        self.thresholds = thresholds if thresholds is not None else hear.load_thresholds()
        self.block = hear._block(self.thresholds)
        self.vowel_fn, self.guard_fn = vowel_fn, guard_fn
        self.paths = (Path(main_path), Path(diff_path), Path(staged_path))
        self.renders = self.failed = 0
        self._scorer = None

    # -- lazies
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

    def _old_scorer(self):
        if self._scorer is None:
            from tools.sk_diff import fixsearch as F
            self._scorer = F.JudgeScorer(self._judge)
            self._judge = self._judge or self._scorer.judge
        return self._scorer

    @property
    def judge(self):
        if self._judge is None:
            self._old_scorer()
        return self._judge

    def _vowel(self, lp, sentence, word, slot):
        try:
            if self.vowel_fn:
                return self.vowel_fn(lp, sentence, word, slot)
            return self._old_scorer().vowel(lp, sentence, word, slot)
        except Exception:
            return None

    # -- rows
    def _rows(self, i: int) -> dict:
        p = self.paths[i]
        return json.loads(p.read_text(encoding="utf-8")).get("words", {}) if p.exists() else {}

    def ear_row(self, word: str):
        r = self._rows(0).get(word)
        return r if r and "ear" in str(r.get("source", "")) else None

    def soften_from(self, word: str):
        from tools.sk_diff import apply as A
        return A.soften_from(word)

    def lever_type(self, word, spell):
        from tools.sk_diff import apply as A
        return A.lever_type(word, spell)

    def collision(self, word: str, frm: str):
        from tools.sk_diff import apply as A
        _ok, bad = A.split_collisions([{"key": word, "from": frm}], self._rows(0), {**self._rows(1), **self._rows(2)})
        return bad[0]["reason"] if bad else None

    # -- truth / hearing
    def expected(self, word: str) -> dict:
        return self.truth.expected(word)

    def measure(self, word: str, spell: str | None, takes: int) -> dict:
        """Hear `spell` (None = the live pipeline) in the three carriers, F1 + M1, `takes` takes."""
        agg: dict = {}
        n = 0
        all_ok = all_n = 0
        es = []
        sents = gold.carrier_sentences(word)
        from tools.sk_diff import fixsearch as F
        for ci, sent in enumerate(sents):
            text = F.engine_string(sent, ci, spell)
            for v in self.voices:
                for t in range(takes):
                    self.renders += 1
                    r = cache.render(ENGINE, v, "sk", text, t, None, engine=self.engine, cache_dir=self.cache_dir)
                    if r is None:
                        self.failed += 1
                        continue
                    key = cache.key_of(ENGINE, v, "sk", text, t, None)
                    lp = cache.logits(self.judge, key, r[0], r[1], cache_dir=self.cache_dir)
                    n += 1
                    seen = Counter()
                    flags = []
                    for s in hear.hear_word(lp, sent, SLOT[ci], vocab=self.vocab, thresholds=self.thresholds,
                                            truth=self.truth):
                        k = (s["class"], s["letters"], seen[(s["class"], s["letters"])])
                        seen[(s["class"], s["letters"])] += 1
                        a = agg.setdefault(k, {"class": s["class"], "letters": s["letters"], "occ": k[2],
                                               "status": s["status"], "expected": s.get("expected"),
                                               "ok": 0, "n": 0, "heard": Counter()})
                        a["heard"][s["heard"]] += 1
                        if s["heard"] not in ("cannot-hear", "unjudgeable") and s.get("expected") is not None:
                            a["n"] += 1
                            a["ok"] += s["heard"] == s["expected"]
                            if s["status"] == "auto" and self.block.get(s["class"], {}).get("status") == "trusted":
                                flags.append(s["heard"] == s["expected"])
                    if flags:
                        all_n += 1
                        all_ok += all(flags)
                    e = self._vowel(lp, sent, word, SLOT[ci])
                    if e is not None:
                        es.append(e)
        sites = []
        for a in sorted(agg.values(), key=lambda a: (a["class"], a["letters"], a["occ"])):
            trusted = self.block.get(a["class"], {}).get("status") == "trusted"
            frac = a["ok"] / a["n"] if a["n"] else None
            sites.append({**{k: a[k] for k in ("class", "letters", "occ", "status", "expected")},
                          "n": a["n"], "right_frac": frac, "trusted": trusted, "heard": dict(a["heard"]),
                          "checked": a["status"] == "auto" and trusted and frac is not None})
        return {"n": n, "sites": sites, "all_right_frac": (all_ok / all_n if all_n else None),
                "e_mean": (sum(es) / len(es) if es else None)}

    def gate(self, word: str, spell: str):
        from tools.sk_diff import verdict as V
        return V.gate(word, spell)

    def guard(self, word: str, spell: str) -> dict:
        if self.guard_fn:
            return self.guard_fn(word, spell)
        from tools.sk_diff import guard as G
        if not hasattr(self, "_renders"):
            self._renders = G.CacheRenders(engine=self.engine, judge=self.judge, cache_dir=self.cache_dir)
        return G.check(word, spell, renders=self._renders, truth=self.truth, vocab=self.vocab)


# ---------------------------------------------------------------- staging and CLI
def stage_rows(rows: dict, path: Path = STAGED, gate_fn=None) -> int:
    """ADD rows to the staged file (existing rows and fields kept); -> row count."""
    path = Path(path)
    if path.name == DIFF.name:
        raise SystemExit("refusing to write the live fix file")
    from tools.sk_diff import verdict as V
    rows, _refused = V.filter_rows(rows, path, gate_fn)      # the real staged file takes only gated rows
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"version": 1, "engine": ENGINE, "words": {}}
    doc.setdefault("words", {}).update(rows)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(doc["words"])


def held_words(path: Path = HELD) -> list[str]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(d.get("rows", {})) + list(d.get("rows_unproven_need", {}))


def line_of(r: dict) -> str:
    fr = "-" if r.get("right_frac") is None else f"{r['right_frac']:.2f} (n={r.get('n')})"
    return f"{r['word']} | {r['decision']} | {r.get('spelling') or r.get('best_spell') or '-'} | {fr} | {r.get('guard') or '-'}"


def run(words: list[str], env, *, stage: bool = True, staged_path: Path = STAGED, log=None) -> list[dict]:
    out = []
    for w in words:
        r = decide(w, env)
        out.append(r)
        if log:
            log(line_of(r))
    rows = {r["word"]: r["row"] for r in out if r["decision"] == "fix"}
    if stage and rows:
        stage_rows(rows, staged_path)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.autoear")
    ap.add_argument("words", nargs="*")
    ap.add_argument("--from-held", action="store_true", help="also take the words of docs/evidence/sk-diff-sweep-held.json")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-stage", action="store_true")
    a = ap.parse_args(argv)
    words = [w.lower() for w in a.words] + (held_words() if a.from_held else [])
    words = list(dict.fromkeys(words))
    if not words:
        ap.error("give words or --from-held")
    env = Env()
    res = run(words, env, stage=not a.no_stage, log=lambda m: print(m, file=sys.stderr, flush=True))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"date": dt.date.today().isoformat(), "renders": env.renders,
                                       "failed": env.failed, "words": res}, ensure_ascii=False, indent=1,
                                      default=float), encoding="utf-8")
    print("\n".join(line_of(r) for r in res[:19]))
    print(f"renders {env.renders} failed {env.failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
