"""From measured respellings to fix rows, staged apart from the live fix file.

    python -m tools.sk_diff.apply [--stage] [--promote] [--stage-ear [--dry-run] [--no-siblings]]

--stage   pick a respelling per reported word (choose / DECISIONS), expand it to
          the word's other forms, measure each form by ear (the fixsearch judge),
          and write ONLY verified rows to data/sk_fixes.supertonic.diff.staged.json
          plus docs/evidence/sk-diff-apply.json and the opt-in Dictionary export.
--promote gates every staged row that differs from the live file (verdict.gate) and,
          only if all pass, writes data/sk_fixes.supertonic.diff.json - the file
          slovak._load_fixes reads - with its own note. It refuses to drop a live row
          unless --allow-drop is given. --stage MERGES into the staged file.
          Nothing here ever writes the main fix file or pronunciation.json.
--stage-ear turns the user's blind ear verdicts (ear2/ear3) into staged rows, source "ear", plus the same lever at the
          same site for the lemma's other forms (source "ear-sibling"); see classify_gate for what lets a row in.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import difflib
import json
import queue
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ENGINE = "supertonic"
FIXSEARCH_JSON = ROOT / "docs" / "evidence" / "sk-diff-fixsearch-soft.json"
FREQ = ROOT / "data" / "sources" / "sk_freq_2018.txt"
MAIN_FILE = ROOT / "data" / f"sk_fixes.{ENGINE}.json"
DIFF_FILE = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.json"
STAGED = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.staged.json"
EVIDENCE = ROOT / "docs" / "evidence" / "sk-diff-apply.json"
DICT_EXPORT = ROOT / "docs" / "evidence" / "sk-diff-dictionary-export.json"

MIN_N = 30
VERIFY_FRAC = 0.8
FORM_TAKES, N30_TAKES = 2, 5            # x 3 carriers x 2 voices = 12 / 30 renders

# lever types, best first; a candidate counts as its worst lever
LEVER_ORDER = ("y", "è", "ä", "cap", "h", "break", "other")
NEEDS_EAR_LEVERS = ("h", "break")
BREAK_MARKS = ("'", "-", "·", "​")

# the orchestrator's pins (spelling is what the engine is given)
DECISIONS: dict[str, str] = {
    "tunika": "tunyka", "tunike": "tunyke", "paniky": "panyky", "panike": "panyke",
    "tunel": "tunèl", "tunela": "tunèla", "nekropoly": "nèkropoly", "teurg": "tèurg",
    "kredencov": "kredèncov",
    "vtedy": "vtedhy", "odvtedy": "odvtedhy",
}
NEEDS_N30 = {"kredencov"}               # only measured at n=12 in the search
NEEDS_EAR = {"vtedy", "odvtedy"}        # inserted h: a human must confirm; never a row

# lemma stem -> index of the judged consonant inside the stem
LEMMAS: dict[str, int] = {"tunel": 2, "tunik": 2, "panik": 2, "nekropol": 0,
                          "kredenc": 3, "teurg": 0}
# endings that make stem+ending an inflection of the noun (anything else is
# another word: adjective, verb, agent noun, Latin form)
ENDINGS = {"", "a", "e", "i", "u", "y", "om", "ov", "ou", "och", "mi", "ami",
           "ám", "ách", "ach"}
LEVER_VOWEL = {"i": "y", "í": "ý", "e": "è"}


# --------------------------------------------------------------------------
# choosing
# --------------------------------------------------------------------------
def levers_of(raw: str, spell: str) -> list[str]:
    """The kinds of change that turn `raw` into `spell`, in order of appearance."""
    out: list[str] = []
    sm = difflib.SequenceMatcher(None, raw, spell, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        a, b = raw[i1:i2], spell[j1:j2]
        if op == "insert":
            out += ["h" if c == "h" else "break" if c in BREAK_MARKS else "other" for c in b]
        elif op == "replace" and len(a) == len(b):
            for x, y in zip(a, b):
                if x.lower() == y.lower():
                    out.append("cap")
                elif (x, y) in (("i", "y"), ("í", "ý")):
                    out.append("y")
                elif (x, y) == ("e", "è"):
                    out.append("è")
                elif (x, y) == ("e", "ä"):
                    out.append("ä")
                else:
                    out.append("other")
        else:
            out.append("other")
    return out


def lever_type(raw: str, spell: str) -> str:
    ls = levers_of(raw, spell)
    return max(ls, key=LEVER_ORDER.index) if ls else "none"


def choose(rec: dict, raw: str | None = None) -> dict | None:
    """Best passing candidate of a fixsearch word record, or None (stuck).

    Only measured candidates (pass, n >= 30, a real respelling) count; the lever
    type decides (LEVER_ORDER), the right fraction breaks ties inside a type.
    The result is the candidate plus `lever`, `levers` and `needs_ear`.
    """
    final = rec.get("final", [])
    if raw is None:
        raw = next((c["spell"] for c in final if c.get("label") == "raw"), None)
    if raw is None:
        return None
    best = None
    for c in final:
        if c.get("label") in ("raw", "live") or not c.get("spell") or not c.get("pass"):
            continue
        st = c.get("stats") or {}
        if (st.get("n") or 0) < MIN_N:
            continue
        lt = lever_type(raw, c["spell"])
        if lt == "none":
            continue
        key = (LEVER_ORDER.index(lt), -(st.get("right_frac") or 0.0))
        if best is None or key < best[0]:
            best = (key, c, lt)
    if best is None:
        return None
    _, c, lt = best
    return {**c, "lever": lt, "levers": levers_of(raw, c["spell"]),
            "needs_ear": lt in NEEDS_EAR_LEVERS}


# --------------------------------------------------------------------------
# paradigm expansion
# --------------------------------------------------------------------------
def collect_forms(lines, stem: str, endings=None) -> tuple[list[str], list[dict]]:
    """-> (kept forms, dropped [{form, reason}]) from freq-file lines."""
    endings = ENDINGS if endings is None else endings
    kept: list[str] = []
    dropped: list[dict] = []
    seen = set()
    for line in lines:
        parts = line.split()
        if len(parts) != 2 or not parts[0].startswith(stem) or parts[0] in seen:
            continue
        form = parts[0]
        seen.add(form)
        suffix = form[len(stem):]
        if not form.isalpha():
            dropped.append({"form": form, "reason": "punctuation / not a clean token"})
        elif len(suffix) > 4:
            dropped.append({"form": form, "reason": "ending longer than 4 letters"})
        elif suffix not in endings:
            dropped.append({"form": form, "reason": "not a noun inflection (derived word)"})
        else:
            kept.append(form)
    return kept, dropped


def respell_form(form: str, said: str, idx: int) -> tuple[str, str] | tuple[None, str]:
    """-> (say, lever) or (None, reason). `said` is soften(form)."""
    if len(said) != len(form):
        return None, "soften() changed the word length"
    nxt = form[idx + 1] if idx + 1 < len(form) else ""
    if nxt == "é":
        return None, "unsupported: é after the judged consonant"
    if nxt in LEVER_VOWEL:
        say = said[:idx] + form[idx] + LEVER_VOWEL[nxt] + said[idx + 2:]
        return say, "y" if nxt in "ií" else "è"
    if said != form:
        return None, "no lever for this vowel"
    return None, "no site: nothing softened and no e/i after the consonant"


def split_collisions(rows: list[dict], main_rows: dict, diff_rows: dict | None = None):
    """-> (ok rows, [{key, from, reason}]).

    Rejected: a `from` shared with another row (this batch, the main file or an
    existing diff file) under a different key, or a key that the main file
    already holds with an ear source.
    """
    others = {}
    for src in (main_rows, diff_rows or {}):
        for k, r in src.items():
            others.setdefault(r["from"].lower(), set()).add(k)
    batch: dict[str, list[str]] = {}
    for r in rows:
        batch.setdefault(r["from"].lower(), []).append(r["key"])
    ok, bad = [], []
    for r in rows:
        f = r["from"].lower()
        why = None
        if len(batch[f]) > 1:
            why = f"`from` shared inside the batch: {batch[f]}"
        elif others.get(f, set()) - {r["key"]}:
            why = f"`from` already used by {sorted(others[f] - {r['key']})}"
        elif "ear" in str((main_rows.get(r["key"]) or {}).get("source", "")):
            why = "key already in the main file with an ear source"
        if why:
            bad.append({"key": r["key"], "from": r["from"], "reason": why})
        else:
            ok.append(r)
    return ok, bad


# --------------------------------------------------------------------------
# soften()'s spelling of a word, checked on the three carriers
# --------------------------------------------------------------------------
def soften_from(word: str) -> tuple[str | None, str]:
    import slovak
    from tools.sk_diff import gold
    from tools.sk_diff.fixsearch import SLOT
    seen = set()
    for ci, sent in enumerate(gold.carrier_sentences(word)):
        toks = slovak.soften(sent).split()
        if len(toks) <= SLOT[ci]:
            return None, "soften() changed the word count"
        seen.add(re.sub(r"^\W+|\W+$", "", toks[SLOT[ci]]).lower())
    if len(seen) != 1:
        return None, f"`from` differs between carriers: {sorted(seen)}"
    return seen.pop(), ""


# --------------------------------------------------------------------------
# measuring a form by ear (stem site only)
# --------------------------------------------------------------------------
class SiteMeasurer:
    def __init__(self, scorer_factory=None, judges: int = 2, voices=None,
                 engine=None, cache_dir=None, log=None):
        from tools.sk_diff import fixsearch as F
        self.F = F
        self.voices = list(voices or F.VOICES)
        self.engine, self.cache_dir = engine, cache_dir
        self.log = log or (lambda m: None)
        self.judges = judges
        self.pool: queue.Queue = queue.Queue()
        for _ in range(judges):
            self.pool.put(scorer_factory() if scorer_factory else F.JudgeScorer())
        self.renders = 0
        self.failed = 0

    def _score(self, sc, key, wav, sr, sent, form, ci, idx):
        F = self.F
        lp = F.cache.logits(sc.judge, key, wav, sr, cache_dir=self.cache_dir)
        groups, pos = sc._groups(sent, form, F.SLOT[ci])
        sites = F.sites(form)
        if len(sites) != len(pos):
            raise F.PositionMismatch(f"{form}: {len(pos)} judged vs {len(sites)} letter sites")
        k = next(n for n, s in enumerate(sites) if s[0] == idx)
        p = pos[k]
        m = float(sc.judge.margin(lp, groups, p))
        return m > sc.th[p.base], m

    def measure(self, form: str, say: str, idx: int, takes: int) -> dict:
        """Hard at the stem site is right. -> {n, right, right_frac, failed, margin_mean}."""
        F = self.F
        from tools.sk_diff import gold
        jobs = []
        for ci, sent in enumerate(gold.carrier_sentences(form)):
            for v in self.voices:
                for t in range(takes):
                    jobs.append((ci, sent, v, t))
        # position check first, so a mismatch costs no renders
        sc = self.pool.get()
        try:
            for ci, sent in enumerate(gold.carrier_sentences(form)):
                _g, pos = sc._groups(sent, form, F.SLOT[ci])
                if len(pos) != len(F.sites(form)):
                    return dict(n=0, right=0, right_frac=None, failed=0,
                                error=f"position mismatch in carrier {ci}")
        finally:
            self.pool.put(sc)

        def work(job, key, wav, sr):
            ci, sent, v, t = job
            sc = self.pool.get()
            try:
                return self._score(sc, key, wav, sr, sent, form, ci, idx)
            finally:
                self.pool.put(sc)

        res, failed = [], 0
        with ThreadPoolExecutor(max_workers=self.judges) as ex:
            futs = []
            for job in jobs:
                ci, sent, v, t = job
                text = F.engine_string(sent, ci, say)
                r = F.cache.render(F.ENGINE, v, "sk", text, t, None, engine=self.engine,
                                   cache_dir=self.cache_dir)
                self.renders += 1
                if r is None:
                    self.failed += 1
                    failed += 1
                    continue
                key = F.cache.key_of(F.ENGINE, v, "sk", text, t, None)
                futs.append(ex.submit(work, job, key, r[0], r[1]))
            for f in futs:
                res.append(f.result())
        n = len(res)
        right = sum(1 for soft, _m in res if not soft)
        return dict(n=n, right=right, right_frac=(right / n if n else None), failed=failed,
                    margin_mean=(sum(m for _s, m in res) / n if n else None))


# --------------------------------------------------------------------------
# the whole staging run
# --------------------------------------------------------------------------
def _lemma_of(word: str) -> str | None:
    return next((s for s in LEMMAS if word.startswith(s)), None)


def _row(key, frm, say, lemma, lever, date, stats, before=None):
    row = {"from": frm, "say": say, "class": "SOFT_OVER", "lemma": lemma, "lever": lever,
           "source": "sk_diff", "date": date}
    if before is not None:
        row["before"] = before
        row["after"] = stats["right_frac"]
    if stats:
        row["renders"] = stats["n"]
        row["right_frac"] = stats["right_frac"]
    return row


def stage(measurer=None, fixsearch_path=None, freq_path=None, main_path=None,
          diff_path=None, log=None, guard_fn=None) -> dict:
    """Do the whole job except writing; -> {rows, report}."""
    log = log or (lambda m: None)
    date = datetime.date.today().isoformat()
    data = json.loads(Path(fixsearch_path or FIXSEARCH_JSON).read_text(encoding="utf-8"))["words"]
    mp, dp = Path(main_path or MAIN_FILE), Path(diff_path or DIFF_FILE)
    main_rows = json.loads(mp.read_text(encoding="utf-8")).get("words", {}) if mp.exists() else {}
    diff_rows = json.loads(dp.read_text(encoding="utf-8")).get("words", {}) if dp.exists() else {}
    rep: dict = dict(chosen=[], needs_ear=[], stuck=[], unsupported=[], dropped={},
                     collisions=[], unverified=[], pin_disagrees=[], per_lemma={})

    # 1. one respelling per reported word
    cands: list[dict] = []          # rows still to build: {key, spell, lemma, stats|None}
    for w, rec in data.items():
        if rec.get("guard"):
            continue
        auto = choose(rec, w)
        if w in NEEDS_EAR:
            rep["needs_ear"].append({"word": w, "spell": DECISIONS[w],
                                     "reason": "inserted h: needs an ear check"})
            continue
        if w in DECISIONS:
            spell = DECISIONS[w]
            hit = next((c for c in rec["final"] if c["spell"] == spell), None)
            stats = hit["stats"] if hit else next(
                (c["stage1"] for c in rec["screened"] if c["spell"] == spell), None)
            if auto and auto["spell"] != spell:
                rep["pin_disagrees"].append({"word": w, "pinned": spell, "choose": auto["spell"]})
        elif auto is None:
            rep["stuck"].append({"word": w, "status": "stuck"})
            continue
        elif auto["needs_ear"]:
            rep["needs_ear"].append({"word": w, "spell": auto["spell"], "reason": auto["lever"]})
            continue
        else:
            spell, stats = auto["spell"], auto["stats"]
        raw_frac = next((c["stats"]["right_frac"] for c in rec["final"]
                         if c["label"] == "raw"), None)
        needs30 = w in NEEDS_N30 or not stats or (stats.get("n") or 0) < MIN_N
        rep["chosen"].append({"word": w, "spell": spell, "lever": lever_type(w, spell),
                              "n": (stats or {}).get("n"), "right_frac": (stats or {}).get("right_frac"),
                              "remeasure_n30": needs30})
        cands.append(dict(key=w, spell=spell, lemma=_lemma_of(w), stats=None if needs30 else stats,
                          takes=N30_TAKES if needs30 else None, before=raw_frac,
                          idx=LEMMAS[_lemma_of(w)] if _lemma_of(w) else None))

    # 2. paradigms
    freq_lines = Path(freq_path or FREQ).read_text(encoding="utf-8").splitlines()
    have = {c["key"] for c in cands}
    for stem, idx in LEMMAS.items():
        kept, dropped = collect_forms(freq_lines, stem)
        rep["dropped"][stem] = dropped
        pinned = [k for k in have if _lemma_of(k) == stem]
        rep["per_lemma"][stem] = dict(found=len(set(kept) | set(pinned)), verified=0,
                                      unverified=0, dropped=len(dropped))
        for form in kept:
            if form in have:
                continue
            cands.append(dict(key=form, spell=None, lemma=stem, stats=None,
                              takes=FORM_TAKES, before=None, idx=idx))
    # 3. engine spelling per form (from = soften() of the form)
    built: list[dict] = []
    for c in cands:
        frm, why = soften_from(c["key"])
        if frm is None:
            rep["unsupported"].append({"form": c["key"], "reason": why})
            continue
        if c["spell"] is None:
            say, lever = respell_form(c["key"], frm, c["idx"])
            if say is None:
                rep["unsupported"].append({"form": c["key"], "reason": lever})
                continue
            c = {**c, "spell": say, "lever": lever}
        else:
            c = {**c, "lever": lever_type(c["key"], c["spell"])}
        built.append({**c, "from": frm})

    # 4. collisions (before any render is spent)
    rows_in = [dict(key=c["key"], **{"from": c["from"]}) for c in built]
    ok, bad = split_collisions(rows_in, main_rows, diff_rows)
    rep["collisions"] = bad
    okkeys = {r["key"] for r in ok}
    built = [c for c in built if c["key"] in okkeys]

    # 5. audio check of every row that has no n >= 30 measurement yet
    rows: dict[str, dict] = {}
    for c in built:
        stats = c["stats"]
        if stats is None:
            if c["idx"] is None:
                rep["unverified"].append({"form": c["key"], "reason": "no judged site"})
                continue
            stats = measurer.measure(c["key"], c["spell"], c["idx"], c["takes"])
            log(f"{c['key']} -> {c['spell']}: n={stats['n']} frac={stats['right_frac']}")
            c["measured"] = stats
        lemma = c["lemma"]
        frac = stats.get("right_frac")
        if frac is not None and frac >= VERIFY_FRAC and guard_fn is not None:
            g = guard_fn(c["key"], c["spell"])            # a row is staged only if the guard passes it
            if g.get("verdict") != "pass":
                frac, stats = None, {**stats, "error": f"guard {g.get('verdict')}"}
        if frac is not None and frac >= VERIFY_FRAC:
            rows[c["key"]] = _row(c["key"], c["from"], c["spell"], lemma, c["lever"], date,
                                  stats, c["before"])
            if lemma:
                rep["per_lemma"][lemma]["verified"] += 1
        else:
            rep["unverified"].append({"form": c["key"], "say": c["spell"], "n": stats.get("n"),
                                      "right_frac": frac, "error": stats.get("error")})
            if lemma:
                rep["per_lemma"][lemma]["unverified"] += 1
    for r in rep["chosen"]:
        if r["remeasure_n30"]:
            m = next((c.get("measured") for c in built if c["key"] == r["word"]), None)
            if m:
                r.update(n=m["n"], right_frac=m["right_frac"])
    return dict(rows=rows, report=rep)


LIVE_NOTE = ("sk_diff: measured respellings for soft-for-hard loanwords and their forms; read by "
             "slovak._load_fixes. Written by tools.sk_diff.apply --promote after the verdict gate passed every "
             "row that differs from the previous live file.")
STAGED_NOTE = ("sk_diff: measured respellings for soft-for-hard loanwords and their forms; "
               "staged, not read by the app until promoted to sk_fixes.supertonic.diff.json")


class PromoteRefused(Exception):
    """promote() found a row the gate refuses or a live row it would drop; nothing was written."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def _read_words(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("words", {})
    except (OSError, ValueError, AttributeError):
        return {}


def write_staged(rows: dict, path: Path, gate_fn=None) -> None:
    """Gate `rows` (the real verdict gate unless a gate_fn is injected) and MERGE them into the rows already staged
    at `path`: staging a new sweep never drops what earlier sweeps, checks or promotions left there."""
    from tools.sk_diff import verdict as V
    rows, refused = V.filter_rows(rows, path, gate_fn)       # only gated rows are staged
    for r in refused:
        print(f"refused by the verdict gate: {r['word']} -> {r['say']}: {'; '.join(r['reasons'])}", file=sys.stderr)
    path = Path(path)
    doc = {"version": 1, "engine": ENGINE, "note": STAGED_NOTE, "words": {**_read_words(path), **rows}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def promote(staged: Path = None, target: Path = None, gate_fn=None, allow_drop: bool = False) -> Path:
    """Copy the staged rows to the live fix file, after the gate passed every row not identical in live.

    Refuses (PromoteRefused, nothing written) when any such row fails the gate, or when a live row is missing from
    the staged file and `allow_drop` is not given. The live file gets its own note, not the staged one."""
    staged, target = Path(staged or STAGED), Path(target or DIFF_FILE)
    if not staged.exists():
        raise FileNotFoundError(f"nothing staged at {staged}")
    sdoc = json.loads(staged.read_text(encoding="utf-8"))
    rows = sdoc["words"]                                          # must be a valid fix file
    live = _read_words(target)
    gf = gate_fn
    if gf is None:
        from tools.sk_diff import verdict as V
        gf = V.gate
    problems = []
    for w, r in rows.items():
        lr = live.get(w)
        if lr and lr.get("from") == r.get("from") and lr.get("say") == r.get("say"):
            continue                                              # identical to the live row
        if gate_fn is None and str(r.get("source", "")).startswith("ear"):
            ok, _mode, why = ear_gate(w, r["say"], r["source"])     # D16/D17: the ear is the judge for these rows
        else:
            ok, why = gf(w, r["say"])
        if not ok:
            problems.append(f"gate refuses {w} -> {r['say']}: {'; '.join(why)}")
    dropped = sorted(set(live) - set(rows))
    if dropped and not allow_drop:
        problems.append(f"would remove {len(dropped)} live rows ({', '.join(dropped[:8])}"
                        f"{' ...' if len(dropped) > 8 else ''}); give --allow-drop to do that")
    if problems:
        raise PromoteRefused(problems)
    doc = {"version": sdoc.get("version", 1), "engine": sdoc.get("engine", ENGINE), "note": LIVE_NOTE, "words": rows}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return target


# --------------------------------------------------------------------------
# ear-confirmed rows (D16/D17): the user's blind verdicts become staged rows
# --------------------------------------------------------------------------
EAR_PAGES = (("ear2", ROOT / "docs" / "evidence" / "sk-diff-ear2-verdicts.json", ROOT / "out" / "sk-diff" / "ear2" / "key.json"),
             ("ear3", ROOT / "docs" / "evidence" / "sk-diff-ear3-verdicts.json", ROOT / "out" / "sk-diff" / "ear3" / "key.json"),
             ("ear4", ROOT / "docs" / "evidence" / "sk-diff-ear4-verdicts.json", ROOT / "out" / "sk-diff" / "ear4" / "key.json"))
EAR_CARRIER = "Dnes čítam slovo {w} veľmi pomaly."
EAR_EVIDENCE = ROOT / "docs" / "evidence" / "sk-diff-ear-stage.json"
# labels that are not a respelling of one word: current/raw spellings, rule levers (D16 a/b), answers
# "hard": a context twin (vzdelaní ľudia) - a row would fire in every context, so it is a rule question
NOT_RESPELLING = {"hard", "live", "raw", "plain", "current", "lever", "y-spelling", "same", "bad", "yes", "no", "unsure"}
# display word -> (lemma, stem for siblings or None); siblings only where the owner listed them
EAR_LEMMAS = {
    "satelity": ("satelit", "satelit"), "konštelácie": ("konštelácia", "konštelác"),
    "notebooky": ("notebook", "notebook"), "panikou": ("panika", "panik"),
    "techniky": ("technika", None),
}
EAR_ENDINGS = ENDINGS | {"ia", "ie", "iu", "ii", "ií", "iám", "iách", "iami"}
_UNLENGTHEN_RE = re.compile("ííí|aá|éé|ýý|úú|óó")
_UNLENGTHEN = {"ííí": "í", "aá": "á", "éé": "é", "ýý": "ý", "úú": "ú", "óó": "ó"}


def unlengthen(text: str) -> str:
    """Undo slovak's supertonic length doubling (aá, éé, ííí ...): Rule A adds it again later, so a row must not."""
    return _UNLENGTHEN_RE.sub(lambda m: _UNLENGTHEN[m.group(0)], text)


def _ear_sentences() -> dict:
    """{"ear3:02": sentence} of the ear3 cases (ear2 items use the carrier sentence)."""
    from tools.sk_diff import ear3, ear4
    out = {f"ear3:{iid}": sent for iid, sent, word, _lv, _q in ear3.CASES if word}
    out.update({f"ear4:{iid}": sent for iid, sent, word, _lv, _q in ear4.CASES if word})
    return out


def _resolve_word(title: str, sentence: str | None) -> tuple[str, str]:
    """-> (display word, soften() spelling of it) for a listening item whose title is `title`."""
    import slovak
    base = unlengthen(title.split()[0]).lower()
    if sentence is None:
        return base, slovak.soften(base).lower()
    for tok in re.findall(r"\w+", sentence):
        if slovak.soften(tok).lower() == base:
            return tok.lower(), base
    raise ValueError(f"no word of {sentence!r} is softened to {base!r}")


def ear_rows(pages=None, sentences: dict | None = None, date: str | None = None) -> tuple[dict, list[dict]]:
    """Decode the blind verdicts into rows {word: row} (source "ear") and a list of skipped items with the reason.

    An item gives a row when the chosen option is a respelling of one word: not live/raw/plain/current/same/bad, not a
    rule lever (length doubling, prefix d), and not an adjective ending the D17 rule already hardens. `from` is what
    soften() writes (the lookup key of engine_fixes), `say` the clip's spelling without the length doubling, and
    `clip` what the ear clip held."""
    import slovak
    date = date or datetime.date.today().isoformat()
    sentences = _ear_sentences() if sentences is None else sentences
    rows, skipped = {}, []
    for page, vpath, kpath in (pages or EAR_PAGES):
        items = json.loads(Path(vpath).read_text(encoding="utf-8")).get("items", {})
        key = json.loads(Path(kpath).read_text(encoding="utf-8"))
        for iid in sorted(items):
            it, tag = items[iid], f"{page}:{iid}"
            label, spell = it.get("label"), it.get("spell")
            if not label or not spell or " " in spell.strip():
                skipped.append({"item": tag, "title": it.get("title"), "reason": f"no respelling chosen ({it.get('choice')})"})
                continue
            if label in NOT_RESPELLING or label.startswith("cand"):
                skipped.append({"item": tag, "title": it["title"], "reason": f"chose {label}: not a one-word respelling (rule or unchanged)"})
                continue
            sentence = sentences.get(tag)
            try:
                word, frm = _resolve_word(it["title"], sentence)
            except ValueError as e:
                skipped.append({"item": tag, "title": it["title"], "reason": str(e)})
                continue
            if slovak._ADJ_HARD_E_RE.fullmatch(word):
                skipped.append({"item": tag, "title": it["title"], "reason": "adjective ending: D17 rule already hardens it"})
                continue
            say = unlengthen(spell)
            clip = key.get(iid, {}).get(it["choice"], {})
            rows[word] = {"from": frm, "say": say, "class": "SOFT_OVER", "lemma": (EAR_LEMMAS.get(word) or (word,))[0],
                          "lever": label, "source": "ear", "ear_item": tag, "clip": spell, "date": date,
                          "sentence": sentence or EAR_CARRIER.format(w=word)}
            if clip.get("text") is not None:
                rows[word]["clip_text"] = clip["text"]
    return rows, skipped


@contextlib.contextmanager
def with_rows(rows: dict, engine: str = ENGINE):
    """In-process only: slovak's merged fix table also holds `rows` (staged, not yet live)."""
    import slovak
    orig = slovak._load_fixes

    def patched(eng):
        table, pat = orig(eng)
        if eng != engine:
            return table, pat
        t = {**table, **{r["from"].lower(): r["say"] for r in rows.values()}}
        return t, re.compile(r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(t, key=len, reverse=True)) + r")(?!\w)",
                             re.IGNORECASE)

    slovak._load_fixes = patched
    try:
        yield
    finally:
        slovak._load_fixes = orig


def _bare(tok: str) -> str:
    return re.sub(r"^\W+|\W+$", "", tok)


def verify_engine_text(rows: dict, engine: str = ENGINE) -> list[dict]:
    """For every row with a clip text: slovak.engine_fixes(slovak.soften(sentence)) with the row must give the clip's
    word. -> [{word, engine_word, clip_word, equal}]."""
    import slovak
    out = []
    with with_rows(rows, engine):
        for w, r in rows.items():
            clip = r.get("clip_text")
            if not clip:
                continue
            toks = slovak.engine_fixes(slovak.soften(r["sentence"]), engine).split()
            ctoks = clip.split()
            idx = next((i for i, t in enumerate(ctoks) if _bare(t).lower() == r["clip"].lower()), None)
            ew = _bare(toks[idx]) if idx is not None and len(toks) == len(ctoks) else None
            cw = _bare(ctoks[idx]) if idx is not None else None
            out.append({"word": w, "engine_word": ew, "clip_word": cw, "equal": ew is not None and ew == cw})
    return out


def edit_end(frm: str, say: str) -> int | None:
    """Index just after the last letter `say` changes in `frm` (same length), else None."""
    if len(frm) != len(say):
        return None
    d = [i for i, (a, b) in enumerate(zip(frm, say)) if a != b]
    return d[-1] + 1 if d else None


def tdn_before_e(frm: str, say: str) -> bool:
    """True when the edit sits on a t/d/n (or ť ď ň) followed by e/é/è: the listeners are not trusted there
    (held-out soft_e/hard_e fail the gate), so such a sibling needs an ear, not a gate."""
    q = edit_end(frm, say)
    if q is None:
        return False
    first = next(i for i, (a, b) in enumerate(zip(frm, say)) if a != b)
    return any(frm[j].lower() in "tdnťďň" and frm[j + 1].lower() in "eéè" for j in range(max(0, first - 1), min(q, len(frm) - 1)))


def sibling_rows(ear: dict, freq_lines, taken_from: dict, date: str | None = None) -> tuple[dict, list[dict]]:
    """Same lever at the same site for the inflected forms of an ear-confirmed word's lemma (D15).

    A form is `stem + ending` (EAR_ENDINGS); its soften() spelling must start with the ear row's `from` up to the edited
    letter, and then the row's `say` prefix is put in front of the rest. `taken_from` is {from: say} of rows that already
    exist anywhere (live, staged, main): such a form is reported, not restaged. -> ({form: row}, report)."""
    date = date or datetime.date.today().isoformat()
    out, rep = {}, []
    for word, r in ear.items():
        lemma_stem = EAR_LEMMAS.get(word)
        if not lemma_stem or not lemma_stem[1]:
            continue
        lemma, stem = lemma_stem
        q = edit_end(r["from"], r["say"])
        if q is None:
            rep.append({"of": word, "form": None, "status": "skipped", "reason": "row is not a same-length edit"})
            continue
        kept, dropped = collect_forms(freq_lines, stem, EAR_ENDINGS)
        for d in dropped:
            rep.append({"of": word, "form": d["form"], "status": "dropped", "reason": d["reason"]})
        for form in kept:
            if form == word:
                continue
            frm, why = soften_from(form)
            if frm is None:
                rep.append({"of": word, "form": form, "status": "skipped", "reason": why})
            elif frm[:q] != r["from"][:q]:
                rep.append({"of": word, "form": form, "status": "skipped", "reason": f"soften() gives {frm}: stem differs from {r['from']}"})
            elif frm in taken_from:
                rep.append({"of": word, "form": form, "status": "already-present", "reason": f"from {frm} -> {taken_from[frm]}"})
            elif tdn_before_e(r["from"], r["say"]):
                rep.append({"of": word, "form": form, "status": "needs-ear",
                            "reason": f"t/d/n before e: listeners untrusted; proposed {frm} -> {r['say'][:q] + frm[q:]}"})
            else:
                out[form] = {"from": frm, "say": r["say"][:q] + frm[q:], "class": "SOFT_OVER", "lemma": lemma,
                             "lever": r["lever"], "source": "ear-sibling", "sibling_of": word, "ear_item": r["ear_item"],
                             "date": date}
                rep.append({"of": word, "form": form, "status": "candidate", "reason": f"{frm} -> {out[form]['say']}"})
    return out, rep


_RELAXED_OK = (re.compile(r"^\(a\)"), re.compile(r"^\(c\) candidate word verdict CANNOT_TELL \(listeners-disagree\)"),
               re.compile(r"^\(b\) site \S+ was WRONG, candidate CANNOT_TELL"), re.compile(r"^\(d\)"))


def classify_gate(d: dict, source: str) -> tuple[bool, str, list[str]]:
    """-> (ok, mode, reasons). `d` is verdict.gate_detail(). The strict gate decides for everything but ear rows:
    `ear` (a human heard the clip, D16/D17) needs only the guard; `ear-sibling` passes the strict gate, or the gate
    says CANNOT_TELL with reason listeners-disagree while the guard passes and no site got worse (every other
    reason - a RIGHT site lost, a site WRONG - refuses)."""
    if d.get("ok"):
        return True, "gate", []
    if source == "ear":
        ok = d.get("guard") == "pass"
        return ok, "ear" if ok else "refused", [] if ok else list(d.get("reasons", []))
    if source == "ear-sibling":
        reasons = d.get("reasons", [])
        disagree = (d.get("after") == "CANNOT_TELL" and d.get("before") in ("WRONG", "CANNOT_TELL")
                    and any("listeners-disagree" in r for r in reasons)
                    and all(any(p.match(r) for p in _RELAXED_OK) for r in reasons))
        if disagree and d.get("guard") == "pass":
            return True, "listeners-disagree", []
    return False, "refused", list(d.get("reasons", []))


#: D19: words where the owner explicitly chose the ear over a failing guard (word -> why). Only exact ear rows.
EAR_OVERRIDE = {"panikou": "D19 2026-11-17: user chose paNikou (ear4:06) and approved ear over the guard"}


def ear_gate(word: str, say: str, source: str, detail_fn=None) -> tuple[bool, str, list[str]]:
    if source == "ear" and word.lower() in EAR_OVERRIDE:
        return True, "ear-override", []
    from tools.sk_diff import verdict as V
    d = (detail_fn or V.gate_detail)(word.lower(), say)
    return classify_gate(d, source)


def stage_ear(pages=None, sentences=None, freq_path=None, staged_path=None, main_path=None, diff_path=None,
              detail_fn=None, siblings: bool = True, write: bool = True, log=None) -> dict:
    """Ear rows, then their lemma siblings, each through ear_gate, merged into the STAGED file only."""
    log = log or (lambda m: None)
    sp, mp, dp = Path(staged_path or STAGED), Path(main_path or MAIN_FILE), Path(diff_path or DIFF_FILE)
    if sp.name == DIFF_FILE.name:
        raise ValueError("refusing to write the live fix file")
    ear, skipped = ear_rows(pages, sentences)
    rep: dict = dict(skipped=skipped, ear=[], siblings=[], refused=[], engine_text=verify_engine_text(ear))
    staged_rows, live_rows, main_rows = _read_words(sp), _read_words(dp), _read_words(mp)
    taken = {r["from"].lower(): r["say"] for src in (staged_rows, live_rows, main_rows) for r in src.values()}
    for k in list(ear):                                    # an ear row may replace its own earlier staged row
        taken.pop(ear[k]["from"].lower(), None)
    sib, sib_rep = {}, []
    if siblings:
        lines = Path(freq_path or FREQ).read_text(encoding="utf-8").splitlines()
        sib, sib_rep = sibling_rows(ear, lines, taken)
    rep["sibling_report"] = sib_rep
    rep["needs_ear"] = [{"form": x["form"], "of": x["of"], "proposal": x["reason"]} for x in sib_rep if x["status"] == "needs-ear"]
    ok_rows: dict = {}
    for w, r in {**ear, **sib}.items():
        good, mode, why = ear_gate(w, r["say"], r["source"], detail_fn)
        row = {k: v for k, v in r.items() if k not in ("sentence", "clip_text")}
        if good:
            row["gate"] = mode
            ok_rows[w] = row
            log(f"{w} -> {r['say']} [{r['source']}] ok ({mode})")
        else:
            rep["refused"].append({"word": w, "say": r["say"], "source": r["source"], "reasons": why})
            log(f"{w} -> {r['say']} [{r['source']}] REFUSED: {'; '.join(why)}")
    rep["ear"] = [w for w in ok_rows if ok_rows[w]["source"] == "ear"]
    rep["siblings"] = [w for w in ok_rows if ok_rows[w]["source"] == "ear-sibling"]
    ok, bad = split_collisions([{"key": k, "from": r["from"]} for k, r in ok_rows.items()], main_rows,
                               {k: r for k, r in {**staged_rows, **live_rows}.items() if k not in ok_rows})
    rep["collisions"] = bad
    final = {r["key"]: ok_rows[r["key"]] for r in ok}
    if write and final:
        doc = {"version": 1, "engine": ENGINE, "note": STAGED_NOTE, "words": {**staged_rows, **final}}
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    rep["staged"] = final
    return rep


def _main_stage_ear(a) -> int:
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if a.dry_run:
        ear, skipped = ear_rows()
        for w, r in ear.items():
            print(f"{w}: from {r['from']} say {r['say']} clip {r['clip']} lever {r['lever']} ({r['ear_item']})")
        for s_ in skipped:
            print(f"skip {s_['item']} {s_['title']}: {s_['reason']}")
        for v in verify_engine_text(ear):
            print(f"engine text {v['word']}: engine {v['engine_word']} clip {v['clip_word']} equal {v['equal']}")
        if not a.no_siblings:
            taken = {r["from"].lower(): r["say"] for p in (STAGED, DIFF_FILE, MAIN_FILE) for r in _read_words(p).values()}
            _sib, rp = sibling_rows(ear, FREQ.read_text(encoding="utf-8").splitlines(), taken)
            for x in rp:
                print(f"sibling {x['of']} {x['form']} {x['status']} {x['reason']}")
        return 0
    rep = stage_ear(siblings=not a.no_siblings, log=lambda s: print(s, file=sys.stderr, flush=True))
    EAR_EVIDENCE.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"staged ear {len(rep['ear'])} siblings {len(rep['siblings'])} refused {len(rep['refused'])} "
          f"collisions {len(rep['collisions'])} -> {STAGED.name}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--stage-ear", action="store_true",
                    help="stage the ear-confirmed rows (ear2/ear3 verdicts) and their lemma siblings; audio gate")
    ap.add_argument("--no-siblings", action="store_true", help="with --stage-ear: ear rows only")
    ap.add_argument("--dry-run", action="store_true", help="with --stage-ear: print rows and checks, no audio, no writes")
    ap.add_argument("--allow-drop", action="store_true", help="with --promote: let live rows missing from the staged file go")
    a = ap.parse_args(argv)
    if not (a.stage or a.promote or a.stage_ear):
        ap.error("give --stage, --promote and/or --stage-ear")
    if a.stage_ear:
        return _main_stage_ear(a)
    if a.stage:
        t0 = time.time()
        m = SiteMeasurer(log=lambda s: print(s, file=sys.stderr, flush=True))
        from tools.sk_diff import guard as G
        _renders = G.CacheRenders(engine=m.engine, cache_dir=m.cache_dir)
        out = stage(m, log=lambda s: print(s, file=sys.stderr, flush=True),
                    guard_fn=lambda w, sp: G.check(w, sp, renders=_renders))
        rows, rep = out["rows"], out["report"]
        rep["totals"] = dict(rows=len(rows), renders=m.renders, failed=m.failed,
                             seconds=round(time.time() - t0))
        write_staged(rows, STAGED)
        EVIDENCE.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        DICT_EXPORT.write_text(json.dumps({k: r["say"] for k, r in rows.items()},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"staged {len(rows)} rows -> {STAGED.name}; renders {m.renders} failed {m.failed}")
        for lem, d in rep["per_lemma"].items():
            print(f"{lem}: found {d['found']} verified {d['verified']} "
                  f"unverified {d['unverified']} dropped {d['dropped']}")
        print(f"needs_ear {[x['word'] for x in rep['needs_ear']]} "
              f"stuck {[x['word'] for x in rep['stuck']]} collisions {len(rep['collisions'])} "
              f"unsupported {len(rep['unsupported'])} unverified {len(rep['unverified'])}")
    if a.promote:
        try:
            print(f"promoted -> {promote(allow_drop=a.allow_drop)}")
        except PromoteRefused as e:
            for line in e.problems:
                print(f"promote refused: {line}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
