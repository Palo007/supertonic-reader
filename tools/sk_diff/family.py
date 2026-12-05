"""Group fixer: the owner reports ONE misread word; the same fault is fixed in the whole group of words that share it.

    python -m tools.sk_diff.family "<word>" [--sentence "<sentence>"] [--stage] [--max-forms N]

1. diagnose the word (verdict; in the sentence if given): the WRONG sites, their class, letters, position
   (stem-internal | stem-final+ending | prefix-boundary | ending);
2. expand the GROUP: inflected forms of the same stem that have the same site at the same place, and derived words
   whose shared stem contains the site (stem-internal sites only). Never another lemma, never a word whose truth
   differs from the truth of the reported site;
3. each member: truth (status auto?) and verdict of the live spelling. no-truth members are listed, never acted on;
4. ONE lever (the one the search or the live row of the reported word shows) is transferred to the same site of every
   WRONG member; each member is judged by verdict.gate_detail (the gate staging uses). A member whose gate fails gets
   ONE member-specific autoear search; still failing -> refused. Only gated rows reach the staged file, and only
   with --stage (otherwise a dry run). Nothing here touches the live fix file or promotes.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "evidence"
MIN_FREE = 1.5 * 1024 ** 3
SEARCH_CAP = 6               # candidates per member search (autoear default is 8)
SEARCH_TIMEOUT = 600.0       # seconds per member search
SOURCE = "sk_diff.family"
ENDINGS = ("ami", "ách", "och", "mi", "ov", "om", "ou", "y", "i", "e", "a", "u", "ám", "ím", "í", "o", "ej", "ie")
ALT = {"k": ("c", "č"), "h": ("z", "ž"), "ch": ("š",), "g": ("dz",), "r": ("ř",)}   # palatalisation of a stem-final consonant
PREFIXES = ("od", "pod", "nad", "pred", "roz", "bez")
VOWELS = "aeiouyáéíóúýäô"
LEVER_VOWEL = {"i": "y", "í": "ý", "e": "è"}
# status words of the table
STAGED, WOULD, REFUSED, NOTRUTH, RIGHT_ALREADY, CANNOT, TIMEOUT = (
    "staged", "would-stage", "refused", "no-truth", "already-right", "cannot-tell", "search-timeout")


# ------------------------------------------------------------------ stems and positions
def guess_stem(word: str, lemmas: list[str] = ()) -> str:
    """The stem the forms of a word share: a known lemma minus its vowel ending, else the word minus the longest
    paradigm ending (D15's paradigm guess), never below 4 letters."""
    for lem in lemmas:
        if lem:
            return lem[:-1] if len(lem) >= 5 and lem[-1] in "aeouyi" else lem
    for e in sorted(ENDINGS, key=len, reverse=True):
        if word.endswith(e) and len(word) - len(e) >= 4:
            return word[:-len(e)]
    return word


def position(word: str, stem: str, span) -> str:
    start, end = span
    for p in PREFIXES:
        if word.startswith(p) and start == len(p) - 1 and end > len(p) and stem.startswith(p):
            return "prefix-boundary"
    if end <= len(stem):
        return "stem-internal"
    if start < len(stem):
        return "stem-final+ending"
    return "ending"


# ------------------------------------------------------------------ levers
def lever_kinds(word: str, spell: str, sites: list[dict]) -> dict:
    """{(class, letters): kind} read off how `spell` differs from `word` at each tracked site:
    'lever' (vowel after the consonant changed: i->y, e->è ...), 'cap' (consonant capital), 'voice' (consonant swapped)."""
    out = {}
    if len(spell) != len(word):
        return out
    for s in sites:
        a, b = s["span"]
        for i in range(a, b):
            if spell[i] == word[i]:
                continue
            if i == a and spell[i] == word[i].upper() and spell[i] != word[i]:
                out[(s["class"], s["letters"])] = "cap"
            elif i > a and word[i] in LEVER_VOWEL and spell[i] == LEVER_VOWEL[word[i]]:
                out[(s["class"], s["letters"])] = "lever"
            elif s["class"] == "VOICE":
                out[(s["class"], s["letters"])] = "voice"
    return out


def kind_label(kinds: dict, word: str, spell: str, sites: list[dict]) -> str:
    if not kinds:
        return "-"
    bits = []
    for s in sites:
        k = kinds.get((s["class"], s["letters"]))
        if not k:
            continue
        a, b = s["span"]
        bits.append(f"{k}:{word[a:b]}>{spell[a:b]}")
    return ",".join(bits) or "-"


def transfer(member: str, member_sites: list[dict], kinds_by_tracked: dict, tracked: list[dict]) -> str | None:
    """Apply the reported word's lever to the same site(s) of `member`. member_sites[i] matches tracked[i] (or None)."""
    chars = list(member)
    changed = False
    for t, ms in zip(tracked, member_sites):
        kind = kinds_by_tracked.get((t["class"], t["letters"]))
        if ms is None or not kind:
            continue
        a, b = ms["span"]
        if kind == "cap":
            if a == 0:
                continue
            chars[a] = chars[a].upper()
            changed = True
        elif kind == "lever":
            v = chars[b - 1]
            if v in LEVER_VOWEL:
                chars[b - 1] = LEVER_VOWEL[v]
                changed = True
        elif kind == "voice":
            from tools.sk_diff.autoear import TO_VOICED, TO_VOICELESS
            want = "voiceless" if str(ms.get("agreed")) in ("voiceless", "f") else "voiced"
            rep = (TO_VOICELESS if want == "voiceless" else TO_VOICED).get(chars[a].lower())
            if rep:
                chars[a] = rep
                changed = True
    out = "".join(chars)
    return out if changed and out != member else None


# ------------------------------------------------------------------ diagnosis
def word_entry(res: dict, word: str) -> dict | None:
    return next((w for w in res.get("words", []) if w["word"] == word), None)


def diagnose(env, word: str, sentence: str | None = None) -> dict:
    """{word, verdict, reason, tracked:[site...], stem, lemmas, row, entry}"""
    res = env.verdict(sentence or word)
    ent = word_entry(res, word)
    sites = env.site_list(word)
    lemmas = env.lemma_of(word)
    stem = guess_stem(word, lemmas)
    row = env.live_row(word)
    vmap = {}
    if ent:
        for s in ent["sites"]:
            vmap[(s["class"], s["letters"], s["occ"])] = s
    for s in sites:
        v = vmap.get(s["key"], {})
        s["verdict"], s["reason"] = v.get("verdict", "CANNOT_TELL"), v.get("reason")
        s["pos"] = position(word, stem, s["span"])
        s["_w"] = word
    tracked = [s for s in sites if s["verdict"] == "WRONG"]
    if not tracked and row:
        ch = {i for i, (x, y) in enumerate(zip(word, row)) if x != y} if len(row) == len(word) else set()
        tracked = [s for s in sites if ch & set(range(*s["span"]))]
    if not tracked:
        tracked = [s for s in sites if s["verdict"] == "CANNOT_TELL" and s["reason"] != "class-untrusted"]
    # the GROUP is built from the lemma: the tracked sites plus every other stem-internal SOFT/VOICE site of the word
    group = list(tracked) + [s for s in sites if s not in tracked and s["pos"] == "stem-internal"
                             and s["class"] in ("SOFT", "VOICE") and s["status"] == "auto"]
    return {"word": word, "group": group, "verdict": ent["verdict"] if ent else "CANNOT_TELL", "reason": ent.get("reason") if ent else "no-truth",
            "tracked": tracked, "sites": sites, "stem": stem, "lemmas": lemmas, "row": row}


# ------------------------------------------------------------------ the group
def _fits(env, member: str, tracked: list[dict], stem: str, derived: bool, alt_stem: str | None) -> list | None:
    """member sites matching each tracked site (same class, letters, start, same position kind), else None.
    At least one tracked site must be present; for derived words every matched site must be stem-internal."""
    msites = env.site_list(member)
    mstem = stem
    out, hit = [], False
    for t in tracked:
        m = next((s for s in msites if s["class"] == t["class"] and s["letters"] == t["letters"]
                  and s["span"][0] == t["span"][0]), None)
        if m is not None:
            pos = position(member, mstem, m["span"])
            m = {**m, "pos": pos}
            lim = len(alt_stem) if (derived and alt_stem) else len(stem)
            if derived:
                ok = t["pos"] == "stem-internal" and m["span"][1] <= lim and member[:m["span"][1]] == t["_w"][:m["span"][1]]
            else:
                ok = pos == t["pos"]
            if not ok:
                m = None
        out.append(m)
        hit = hit or m is not None
    return out if hit else None


def expand(env, diag: dict, max_forms: int = 12) -> tuple[list[dict], dict]:
    """-> (members [{word, kind, sites}], info). The reported word is always member 0."""
    word, stem, tracked = diag["word"], diag["stem"], diag["group"]
    info = {"stem": stem, "lemmas": diag["lemmas"], "excluded_other_truth": 0, "truncated": 0}
    members = [{"word": word, "kind": "reported", "sites": [t for t in tracked]}]
    if not diag["tracked"]:
        return members, info
    if not tracked:
        return members, info
    known = env.sorted_words()
    seen = {word}
    cand_infl, cand_der = [], []
    lo = bisect.bisect_left(known, stem)
    alts = [stem[:-1] + a for a in ALT.get(stem[-1:], ())] + ([stem[:-2] + a for a in ALT["ch"]] if stem.endswith("ch") else [])
    prefixes = [stem] + alts
    pool = set(env.forms_of_lemmas(diag["lemmas"]))
    for p in prefixes:
        lo = bisect.bisect_left(known, p)
        i = lo
        while i < len(known) and known[i].startswith(p):
            pool.add(known[i])
            i += 1
    for w in pool:
        if w in seen:
            continue
        if w.startswith(stem) and (w[len(stem):] in ENDINGS or w == stem):
            cand_infl.append(w)
        elif any(w.startswith(p) for p in prefixes) and len(w) >= len(stem) + 2:
            cand_der.append(w)
    keyf = lambda w: (env.rank(w), w)
    plist = [("inflected", w) for w in sorted(cand_infl, key=keyf)] + [("derived", w) for w in sorted(cand_der, key=keyf)]
    ref = {(t["class"], t["letters"]): str(t.get("agreed")) for t in tracked}
    for kind, w in plist:
        lems = env.lemma_of(w)
        if lems and not any(l.startswith(stem[:-1]) for l in lems):          # another lemma with another stem
            continue
        if kind == "derived" and lems and not any(any(l.startswith(p) for p in prefixes) for l in lems):
            continue
        fit = _fits(env, w, tracked, stem, kind == "derived", stem[:-1] if alts else None)
        if fit is None:
            continue
        if any(m is not None and m.get("status") == "auto" and str(m.get("agreed")) != ref.get((m["class"], m["letters"]))
               for m in fit):
            info["excluded_other_truth"] += 1                 # truth settles it differently: not the same fault
            continue
        if len(members) - 1 >= max_forms:
            info["truncated"] += 1
            continue
        members.append({"word": w, "kind": kind, "sites": fit})
    return members, info


# ------------------------------------------------------------------ one member
def _site_str(sites) -> str:
    return "+".join(f"{s['class']}:{s['letters']}@{s['pos']}" if "pos" in s else f"{s['class']}:{s['letters']}"
                    for s in sites if s)


def judge_member(env, m: dict, diag: dict, kinds: dict, spell0: str | None, search0: dict | None, log) -> dict:
    w = m["word"]
    row = {"member": w, "kind": m["kind"], "site": _site_str(m["sites"]), "live": None, "lever": "-",
           "candidate": None, "cand_verdict": "-", "guard": "-", "status": None, "reasons": []}
    env.check_disk()
    res = env.verdict(w)
    ent = word_entry(res, w) or {"verdict": "CANNOT_TELL", "reason": "no-truth", "sites": []}
    row["live"] = ent["verdict"] + (f"({ent['reason']})" if ent.get("reason") else "")
    present = [s for s in m["sites"] if s]
    if ent["verdict"] == "RIGHT":
        row["status"] = RIGHT_ALREADY
        return row
    if all(s.get("status") != "auto" for s in present) or ent.get("reason") == "no-truth":
        row["status"] = NOTRUTH
        return row
    if ent["verdict"] != "WRONG":
        row["status"] = CANNOT
        row["reasons"].append(f"live verdict {row['live']}")
        return row
    cand, lever_label = None, "-"
    if m["kind"] == "reported" and spell0:
        cand = spell0
        lever_label = kind_label(kinds, w, cand, present) if kinds else "search"
    elif kinds:
        cand = transfer(w, m["sites"], kinds, diag["group"])
        lever_label = kind_label(kinds, diag["word"], spell0 or cand or "", diag["group"]) if cand else "-"
    if cand and diag.get("borrowed_from") and not spell0:
        lever_label = f"borrowed({diag['borrowed_from']}):" + (lever_label if lever_label != "-" else "lever")
    if cand:
        d = env.gate_detail(w, cand)
        row.update(candidate=cand, cand_verdict=d["after"], guard=d["guard"], lever=lever_label)
        if d["ok"]:
            row["status"] = WOULD
            row["_row"] = env.make_row(w, cand, d)
            return row
        row["reasons"] += ["transfer: " + r for r in d["reasons"]]
    # member-specific search, once (the reported word's own search already ran: do not repeat it)
    if m["kind"] == "reported":
        row["status"] = REFUSED
        if not cand and search0 and search0.get("decision") == "search-timeout":
            row["status"] = TIMEOUT
        if not cand and search0:
            row["reasons"].append(f"search: {search0.get('decision')}" + (f" ({search0['reason']})" if search0.get("reason") else ""))
        return row
    log(f"  search {w}")
    dec = env.search(w)
    if dec.get("decision") == "fix":
        r = dec["row"]
        row.update(candidate=r["say"], cand_verdict="RIGHT", guard=dec.get("guard") or "-", lever="search")
        row["status"] = WOULD
        row["_row"] = r
        row["reasons"] = []
    else:
        row["status"] = TIMEOUT if dec.get("decision") == "search-timeout" else REFUSED
        row["reasons"].append(f"search: {dec.get('decision')}" + (f" ({dec['reason']})" if dec.get("reason") else ""))
    return row


# ------------------------------------------------------------------ the run
def run(word: str, env, *, sentence: str | None = None, stage: bool = False, max_forms: int = 12, log=print) -> dict:
    word = word.strip().lower()
    env.check_disk()
    log(f"diagnose {word}")
    diag = diagnose(env, word, sentence)
    members, info = expand(env, diag, max_forms)
    log(f"group: {len(members)} members (stem {info['stem']}, tracked {_site_str(diag['tracked']) or '-'})")
    kinds, spell0, search0 = {}, None, None
    if diag["verdict"] == "WRONG":
        search0 = env.search(word)
        if search0.get("decision") == "fix":
            spell0 = search0["row"]["say"]
        elif search0.get("best_spell"):
            search0["_note"] = "best candidate was not accepted"
    elif diag["row"]:
        spell0 = diag["row"]
    if spell0:
        kinds = lever_kinds(word, spell0, diag["group"])
    else:                       # no lever of its own: borrow the one a sibling's live row shows (gated before any search)
        for m in members[1:]:
            row_say = env.live_row(m["word"])
            if row_say:
                k = lever_kinds(m["word"], row_say, [s for s in m["sites"] if s])
                if k:
                    kinds, diag["borrowed_from"] = k, m["word"]
                    log(f"lever borrowed from {m['word']} -> {row_say}")
                    break
    rows = []
    for m in members:
        r = judge_member(env, m, diag, kinds, spell0, search0, log)
        log(table_line(r))
        rows.append(r)
    stage_rows = {r["member"]: r.pop("_row") for r in rows if "_row" in r and r["status"] == WOULD}
    for r in rows:
        r.pop("_row", None)
    if stage and stage_rows:
        env.stage(stage_rows)
        for r in rows:
            if r["status"] == WOULD and r["member"] in stage_rows:
                r["status"] = STAGED
    counts: dict = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    out = {"word": word, "sentence": sentence, "date": dt.date.today().isoformat(), "stage": stage,
           "diagnosis": {"verdict": diag["verdict"], "reason": diag["reason"], "stem": diag["stem"], "lemmas": diag["lemmas"],
                         "live_row": diag["row"],
                         "tracked": [{"class": t["class"], "letters": t["letters"], "pos": t["pos"], "span": t["span"],
                                      "verdict": t["verdict"], "agreed": str(t.get("agreed"))} for t in diag["tracked"]]},
           "lever_from": spell0, "borrowed_from": diag.get("borrowed_from"), "lever_kinds": {"|".join(map(str, k)): v for k, v in kinds.items()},
           "group": info, "members": rows, "counts": counts}
    return out


def table_line(r: dict) -> str:
    return " | ".join([r["member"], r["site"] or "-", r["live"] or "-", r["lever"], r["candidate"] or "-",
                       r["cand_verdict"], r["guard"], r["status"]]) + (f"  [{'; '.join(r['reasons'])[:200]}]" if r["reasons"] else "")


def format_table(res: dict) -> list[str]:
    lines = ["member | site | live verdict | lever | candidate | candidate verdict | guard | status"]
    lines += [table_line(r) for r in res["members"]]
    lines.append("counts: " + ", ".join(f"{k}={v}" for k, v in sorted(res["counts"].items())) +
                 f" | excluded(other truth)={res['group']['excluded_other_truth']} truncated={res['group']['truncated']}"
                 + ("" if res["stage"] else " | DRY RUN (use --stage to stage gated rows)"))
    return lines


class SearchTimeout(Exception):
    pass


def run_with_deadline(fn, env, seconds: float, clock) -> dict:
    """Run fn() (an autoear decision); every env.measure / env.guard call first checks the deadline. -> the decision,
    or {"decision": "search-timeout"} when the clock ran out. The env's methods are restored afterwards."""
    end = clock() + seconds
    orig = {n: getattr(env, n) for n in ("measure", "guard") if hasattr(env, n)}

    def wrap(f):
        def inner(*a, **k):
            if clock() > end:
                raise SearchTimeout()
            return f(*a, **k)
        return inner

    for n, f in orig.items():
        setattr(env, n, wrap(f))
    try:
        return fn()
    except SearchTimeout:
        return {"decision": "search-timeout", "reason": f"no answer within {seconds:.0f} s"}
    finally:
        for n, f in orig.items():
            setattr(env, n, f)


# ------------------------------------------------------------------ the real environment
class RealEnv:
    def __init__(self, search_cap: int = SEARCH_CAP, search_timeout: float = SEARCH_TIMEOUT):
        from tools.sk_diff import autoear
        self.search_cap, self.search_timeout = search_cap, search_timeout
        from tools.sk_diff import verdict as V
        self.V = V
        self.ctx = V.Ctx().real()
        self.ae = autoear.Env(truth=self.ctx.truth)
        self._sorted = None
        self._rank = None
        self._rev = None
        self._rec: dict = {}

    def check_disk(self):
        free = shutil.disk_usage(Path(ROOT).anchor or "C:\\").free
        if free < MIN_FREE:
            raise SystemExit(f"stop: only {free / 1024 ** 3:.2f} GB free on the drive (< 1.5 GB)")

    def verdict(self, text: str) -> dict:
        return self.V.verdict(text, ctx=self.ctx)

    def site_list(self, w: str) -> list[dict]:
        pl = self.V.plan(w, self.ctx)
        if not pl["entries"]:
            return []
        out = []
        for s in self.V.truth_sites(self.ctx, pl["entries"][0]["display"]):
            out.append({"class": s["class"], "letters": s["letters"], "span": tuple(s["span"]), "status": s["status"],
                        "agreed": s.get("agreed"), "key": s["key"]})
        return out

    def lemma_of(self, w: str) -> list[str]:
        t = self.ctx.truth
        out = [x for x in [t.lemma.get(w)] + list(t.forms.get(w, [])) if x and x != w]
        return list(dict.fromkeys(out))

    def _reverse(self):
        if self._rev is None:
            t = self.ctx.truth
            rev: dict = {}
            for f, l in t.lemma.items():
                rev.setdefault(l, set()).add(f)
            for f, ls in t.forms.items():
                for l in ls:
                    rev.setdefault(l, set()).add(f)
            self._rev = rev
        return self._rev

    def forms_of_lemmas(self, lemmas) -> list[str]:
        rev = self._reverse()
        out = set()
        for l in lemmas:
            out.add(l)
            out |= rev.get(l, set())
        return [x for x in out if x.isalpha()]

    def sorted_words(self) -> list[str]:
        if self._sorted is None:
            t = self.ctx.truth
            ws = set(t.lemma) | set(t.lemma.values()) | set(t.forms) | set(t.w) | set(self.rank_map())
            for p in (self.V.LIVE_FILE, self.V.STAGED):
                if Path(p).exists():
                    ws |= set(json.loads(Path(p).read_text(encoding="utf-8")).get("words", {}))
            self._sorted = sorted(w for w in ws if w.isalpha() and w == w.lower())
        return self._sorted

    def rank_map(self) -> dict:
        if self._rank is None:
            self._rank = {}
            p = ROOT / "data" / "sources" / "sk_freq_2018.txt"
            if p.exists():
                for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
                    w = line.split(" ")[0].strip().lower()
                    if w and w not in self._rank:
                        self._rank[w] = i
        return self._rank

    def rank(self, w: str) -> int:
        return self.rank_map().get(w, 10 ** 9)

    def live_row(self, w: str):
        p = Path(self.V.LIVE_FILE)
        rows = json.loads(p.read_text(encoding="utf-8")).get("words", {}) if p.exists() else {}
        r = rows.get(w)
        return r.get("say") if r else None

    def gate_detail(self, w: str, cand: str) -> dict:
        d = self.V.gate_detail(w, cand, ctx=self.ctx)
        self._rec[(w, cand)] = (d["ok"], d["reasons"])
        return d

    def search(self, w: str) -> dict:
        """autoear.decide with a candidate cap and a wall-clock timeout (checked before every measure / guard)."""
        import time
        from tools.sk_diff import autoear
        return run_with_deadline(lambda: autoear.decide(w, self.ae, cap=self.search_cap), self.ae, self.search_timeout,
                                 time.monotonic)

    def make_row(self, w: str, cand: str, d: dict) -> dict:
        frm, why = self.ae.soften_from(w)
        if frm is None:
            return {"_refuse": f"no stable from: {why}"}
        return {"from": frm, "say": cand, "class": "SOFT_OVER", "lemma": w, "lever": self.ae.lever_type(w, cand),
                "guard": d["guard"], "source": SOURCE, "date": dt.date.today().isoformat()}

    def stage(self, rows: dict) -> int:
        from tools.sk_diff import autoear
        rec = self._rec
        ok_rows = {}
        for w, r in rows.items():
            if "_refuse" in r:
                continue
            clash = self.ae.collision(w, r["from"])
            if clash:
                continue
            ok_rows[w] = r

        def replay(w, say):                       # the gate result already computed for exactly this (word, spelling)
            return rec.get((w, say)) or self.V.gate(w, say)

        return autoear.stage_rows(ok_rows, autoear.STAGED, gate_fn=replay)


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.family")
    ap.add_argument("word")
    ap.add_argument("--sentence")
    ap.add_argument("--stage", action="store_true", help="stage the gated rows (default: dry run)")
    ap.add_argument("--max-forms", type=int, default=12)
    ap.add_argument("--search-cap", type=int, default=SEARCH_CAP, help="candidates per member search")
    ap.add_argument("--search-timeout", type=float, default=SEARCH_TIMEOUT, help="seconds per member search")
    a = ap.parse_args(argv)
    env = RealEnv(a.search_cap, a.search_timeout)
    res = run(a.word, env, sentence=a.sentence, stage=a.stage, max_forms=a.max_forms,
              log=lambda m: print(m, file=sys.stderr, flush=True))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"sk-diff-family-{res['word']}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(format_table(res)))
    print(f"-> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
