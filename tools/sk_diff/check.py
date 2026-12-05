"""One command for a new bad word or sentence: what the app sends, what is heard, what is wrong.

    python -m tools.sk_diff.check <word or sentence> [--takes 3] [--voices F1 M1] [--fix] [--json out.json]
    python -m tools.sk_diff.check <word> --stage <say>        # stage one measured row (never the live file)

A word is put into the three carriers of gold.py; a sentence is used as is and every
word with at least one judgeable site is checked (words whose sites are all in
cannot-hear classes are listed, not judged). Per site the verdict is

    ok            heard == expected (or the listed value at a conflict / hold-ear site)
    WRONG         trusted class, truth status auto, heard != expected in the majority
    check by ear  heard != the listed value at a conflict / hold-ear site
    cannot hear   the class is not trusted (data/sk_diff_thresholds.json)
    unjudgeable   the recognizer lacks a label, or the site does not align

`--fix` runs the fixsearch machinery on every word with a WRONG SOFT site, with the
expectation (hard / soft per t/d/n site) taken from truth, and prints the row that
would be added. Nothing is written unless --stage is given, and --stage only writes
the staged file; data/sk_fixes.supertonic.diff.json changes only through
`python -m tools.sk_diff.apply --promote`.

Engine, judge, truth, thresholds and vocab are injectable; renders are sequential
and both caches (out/sk-diff/) are reused.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, gold, hear, labels  # noqa: E402

ENGINE = "supertonic"
VOICES = ("F1", "M1")
TAKES = 3
CARRIER_SLOT = (0, 3, 4)       # word index of the target in each gold.py carrier
LINE_CAP = 20                  # stdout lines for a single word
TOP_CANDIDATES = 5
STAGED = ROOT / "data" / f"sk_fixes.{ENGINE}.diff.staged.json"
NOT_HEARD = ("cannot-hear", "unjudgeable")


class _LazyJudge:
    """The phoneme judge is loaded only when a render is not in the logits cache."""

    def __init__(self):
        self._j = None

    def logprobs(self, wav, sr):
        if self._j is None:
            from tools.sk_loop import judge as J
            self._j = J.Judge(threads=4)
        return self._j.logprobs(wav, sr)


# ------------------------------------------------------------------ planning
def is_single_word(text: str) -> bool:
    t = text.strip()
    return bool(t) and t.isalpha()


def _expected(truth, sentence: str, index: int) -> dict:
    ws = hear.sentence_words(sentence)
    w, before, after = ws[index]
    prev = None if before else ws[index - 1][0]
    nxt = None if after else ws[index + 1][0]
    ctx = None
    if len(ws) > 1 and w.endswith("e") and re.search(r"[dtn]e$", w) and len(w) > 4:        # D12: an -e form needs the sentence (adjective or adverb?)
        ms = list(hear.WORD_RE.finditer(sentence))
        toks = re.findall(r"\w+|[^\w\s]", sentence, flags=re.UNICODE)
        pos_ = [m.start() for m in re.finditer(r"\w+|[^\w\s]", sentence, flags=re.UNICODE)]
        if index < len(ms) and ms[index].start() in pos_:
            ctx = (toks, pos_.index(ms[index].start()))
    return hear._expected(truth, w, prev, nxt, ctx)


def plan(text: str, truth, block: dict) -> dict:
    """{"mode", "entries":[{word, sentences:[(sentence, index)], display:(sentence, index)}],
    "skipped":[{word, classes}], "no_sites":[word]}"""
    text = text.strip()
    if is_single_word(text):
        w = text.lower()
        sents = gold.carrier_sentences(w)
        return {"mode": "word", "skipped": [], "no_sites": [],
                "entries": [{"word": w, "sentences": list(zip(sents, CARRIER_SLOT)),
                             "display": (sents[1], CARRIER_SLOT[1])}]}
    ws = hear.sentence_words(text)
    entries, skipped, no_sites = [], [], []
    for i, (w, _b, _a) in enumerate(ws):
        sites = _expected(truth, text, i)["sites"]
        if not sites:
            no_sites.append(w)
            continue
        classes = sorted({s["class"] for s in sites})
        if not any(block.get(c, {}).get("status") == "trusted" for c in classes):
            skipped.append({"word": w, "classes": classes})
            continue
        entries.append({"word": w, "sentences": [(text, i)], "display": (text, i)})
    return {"mode": "sentence", "entries": entries, "skipped": skipped, "no_sites": no_sites}


# ------------------------------------------------------------------ verdicts
def verdict_of(heard: Counter, expected, status: str) -> dict:
    """{"verdict", "heard", "n", "k"}: majority over the renders that could be judged."""
    judged = {h: c for h, c in heard.items() if h not in NOT_HEARD}
    n = sum(judged.values())
    if not n:
        v = "cannot hear" if heard.get("cannot-hear") else "unjudgeable"
        return {"verdict": v, "heard": None, "n": 0, "k": 0}
    top = max(judged, key=lambda h: (judged[h], h == expected))
    if top == expected:
        v = "ok"
    else:
        v = "WRONG" if status == "auto" else "check by ear"
    return {"verdict": v, "heard": top, "n": n, "k": judged[top]}


def check_entry(entry: dict, keys: dict, vocab, thresholds, truth) -> dict:
    """Aggregate hear_word over every render of the entry (keys: [(sentence, index, logp)])."""
    agg: dict = {}
    renders = 0
    for sentence, index, logp in keys:
        renders += 1
        seen = Counter()
        for s in hear.hear_word(logp, sentence, index, vocab=vocab, thresholds=thresholds, truth=truth):
            k = (s["class"], s["letters"], seen[(s["class"], s["letters"])])
            seen[(s["class"], s["letters"])] += 1
            a = agg.setdefault(k, {"class": s["class"], "letters": s["letters"], "heard": Counter(),
                                   "expected": None, "status": s["status"], "subtype": None,
                                   "index": s["index"], "reasons": Counter(), "margins": []})
            a["heard"][s["heard"]] += 1
            if s.get("expected") is not None:
                a["expected"], a["subtype"] = s["expected"], s["subtype"]
            if s.get("reason"):
                a["reasons"][s["reason"]] += 1
            if s["margins"].get("m") is not None:
                a["margins"].append(s["margins"]["m"])
    sites = []
    for a in sorted(agg.values(), key=lambda a: a["index"]):
        v = verdict_of(a["heard"], a["expected"], a["status"])
        sites.append({"class": a["class"], "letters": a["letters"], "subtype": a["subtype"],
                      "status": a["status"], "expected": a["expected"], **v,
                      "all": dict(a["heard"]),
                      "reason": a["reasons"].most_common(1)[0][0] if a["reasons"] else None,
                      "mean_margin": round(sum(a["margins"]) / len(a["margins"]), 2) if a["margins"] else None})
    return {"sites": sites, "renders": renders}


# ------------------------------------------------------------------ the run
def _sent_as(text_fn, sentence: str, index: int, word: str) -> str:
    final = text_fn(sentence)
    parts = final.split()
    if len(parts) == len(sentence.split()):
        return parts[index].strip(".,;:!?…\"'()")
    return final


def run(text: str, *, voices=VOICES, takes=TAKES, engine=None, judge=None, truth=None,
        thresholds=None, vocab=None, text_fn=None, cache_dir=None, fix=False, fix_runner=None) -> dict:
    truth = truth or hear.default_truth()
    thresholds = thresholds if thresholds is not None else hear.load_thresholds()
    block = hear._block(thresholds)
    vocab = vocab if vocab is not None else labels.load_vocab()
    text_fn = text_fn or cache.pipeline_text
    judge = judge or _LazyJudge()
    pl = plan(text, truth, block)
    out_words, failed = [], 0
    logp_memo: dict = {}

    def logp_of(sentence, voice, take):
        nonlocal failed
        final = text_fn(sentence)
        k = (final, voice, take)
        if k not in logp_memo:
            r = cache.render(ENGINE, voice, "sk", final, take, None, engine=engine, cache_dir=cache_dir)
            if r is None:
                failed += 1
                logp_memo[k] = None
            else:
                key = cache.key_of(ENGINE, voice, "sk", final, take, None)
                logp_memo[k] = cache.logits(judge, key, r[0], r[1], cache_dir=cache_dir)
        return logp_memo[k]

    for e in pl["entries"]:
        keys = []
        for sentence, index in e["sentences"]:
            for v in voices:
                for t in range(takes):
                    lp = logp_of(sentence, v, t)
                    if lp is not None:
                        keys.append((sentence, index, lp))
        res = check_entry(e, keys, vocab, thresholds, truth)
        ds, di = e["display"]
        exp = _expected(truth, ds, di)
        out_words.append({"word": e["word"], "sent_as": _sent_as(text_fn, ds, di, e["word"]),
                          "phones": exp["phones"], "loan": exp.get("loan"), **res})
    result = {"input": text, "mode": pl["mode"], "voices": list(voices), "takes": takes,
              "failed_renders": failed, "words": out_words,
              "skipped": pl["skipped"], "no_sites": pl["no_sites"]}
    if fix:
        result["fix"] = {w["word"]: fix_word(w, voices, engine, fix_runner) for w in out_words
                         if any(s["class"] == "SOFT" and s["verdict"] == "WRONG" for s in w["sites"])}
    return result


# ------------------------------------------------------------------ fix search
def _autoear_runner(word: str, voices, engine):
    """The default fix runner: autoear's decision (same acceptance incl. the guard)."""
    from tools.sk_diff import autoear
    return autoear.decide(word, autoear.Env(engine=engine, voices=voices))


def fix_word(word_res: dict, voices, engine, runner=None) -> dict:
    """`--fix`: one autoear decision for the word; nothing is written."""
    word = word_res["word"]
    try:
        d = (runner or (lambda w: _autoear_runner(w, voices, engine)))(word)
    except Exception as e:     # missing judge, truth data ...
        return {"status": "not-wired", "reason": f"{type(e).__name__}: {e}"}
    cands = [{"label": c["label"], "spell": c["spell"], "right_frac": c.get("right_frac"), "n": c.get("n"),
              "pass": bool(c.get("accepted")), "guard": c.get("guard")} for c in d.get("candidates", [])]
    row = None
    if d["decision"] == "fix":
        r = d["row"]
        row = {"key": word, "from": r["from"], "say": r["say"], "lever": r.get("lever"),
               "needs_ear": False}
    status = {"fix": "found", "stuck": "stuck"}.get(d["decision"], d["decision"])
    return {"status": status, "decision": d["decision"], "candidates": cands, "row": row,
            "reason": d.get("reason")}


def stage_row(word: str, from_: str, say: str, path: Path | None = None, gate_fn=None) -> Path:
    """Add one row to the STAGED file (never the live fix file). The row carries no
    measurement of its own: run --fix first."""
    from tools.sk_diff import apply as A
    path = Path(path or STAGED)
    if path.name == A.DIFF_FILE.name:
        raise SystemExit("refusing to write the live fix file")
    from tools.sk_diff import verdict as V
    _kept, refused = V.filter_rows({word: {"say": say}}, path, gate_fn)   # the real staged file takes only gated rows
    if refused:
        raise SystemExit(f"refused by the verdict gate: {word} -> {say}: " + "; ".join(refused[0]["reasons"]))
    doc = {"version": 1, "engine": ENGINE, "words": {}}
    if path.exists():
        doc = json.loads(path.read_text(encoding="utf-8"))
    doc["words"][word] = {"from": from_, "say": say, "class": "SOFT_OVER", "lemma": word,
                          "lever": A.lever_type(word, say), "source": "sk_diff.check",
                          "date": dt.date.today().isoformat()}
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


# ------------------------------------------------------------------ output
def _site_line(s: dict) -> str:
    cls = s["class"]
    if s["verdict"] == "cannot hear":
        return f"  {cls:<6} {s['letters']:<4} cannot hear (class not trusted)"
    if s["verdict"] == "unjudgeable":
        return f"  {cls:<6} {s['letters']:<4} unjudgeable ({s.get('reason') or '?'})"
    mark = "" if s["status"] == "auto" else f" [{s['status']}]"
    return (f"  {cls:<6} {s['letters']:<4} expect {s['expected']:<7} heard {s['heard']:<7} "
            f"{s['k']}/{s['n']}  {s['verdict']}{mark}")


def fix_lines(word: str, f: dict) -> list[str]:
    if f["status"] == "not-wired":
        return [f"  fix search for {word}: not wired ({f['reason'][:70]})"]
    if f["status"] not in ("found", "stuck"):
        return [f"  fix {word}: {f['decision']}" + (f" ({f['reason']})" if f.get("reason") else "")]
    lines = [f"  fix {word}: " + ("candidates by right-fraction" if f["candidates"] else "no candidates")]
    for c in f["candidates"][:TOP_CANDIDATES]:
        frac = "-" if c["right_frac"] is None else f"{c['right_frac']:.2f}"
        lines.append(f"    {(c['spell'] or c['label']):<12} {c['label']:<10} {frac} n={c['n']} "
                     f"guard={c.get('guard') or '-'} {'pass' if c['pass'] else 'fail'}")
    r = f.get("row")
    if r:
        lines.append(f"  row: \"{r['key']}\": {{\"from\": \"{r['from']}\", \"say\": \"{r['say']}\"}}"
                     + ("  (needs an ear check)" if r.get("needs_ear") else ""))
        lines.append(f"  stage: python -m tools.sk_diff.check {r['key']} --stage {r['say']}")
    else:
        lines.append("  no candidate passed: stuck")
    return lines


def format_lines(res: dict, cap: int | None = LINE_CAP) -> list[str]:
    lines = []
    for w in res["words"]:
        lines.append(f"{w['word']}: app sends {w['sent_as']} | expected {' '.join(w['phones'])}")
        lines += [_site_line(s) for s in w["sites"]]
        if not w["sites"]:
            lines.append("  no sites")
        if res.get("fix") and w["word"] in res["fix"]:
            lines += fix_lines(w["word"], res["fix"][w["word"]])
    if res["skipped"]:
        lines.append("cannot hear only: " + ", ".join(f"{x['word']}({'/'.join(x['classes'])})" for x in res["skipped"]))
    if res["mode"] == "sentence" and res["no_sites"]:
        lines.append(f"no sites: {len(res['no_sites'])} words")
    if res["failed_renders"]:
        lines.append(f"failed renders: {res['failed_renders']}")
    if cap and len(lines) > cap:
        lines = lines[:cap - 1] + [f"... {len(lines) - cap + 1} more lines (use --json)"]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.check")
    ap.add_argument("text", help="a word, or a sentence in quotes")
    ap.add_argument("--takes", type=int, default=TAKES)
    ap.add_argument("--voices", nargs="+", default=list(VOICES))
    ap.add_argument("--fix", action="store_true", help="search respellings for WRONG SOFT sites (prints, writes nothing)")
    ap.add_argument("--stage", metavar="SAY", help="stage one row for this word in the staged file")
    ap.add_argument("--json", metavar="OUT")
    a = ap.parse_args(argv)
    if a.stage:
        if not is_single_word(a.text):
            ap.error("--stage takes a single word")
        w = a.text.strip().lower()
        sent_as = _sent_as(cache.pipeline_text, gold.carrier_sentences(w)[1], 3, w)
        print(f"staged {w}: {sent_as} -> {a.stage} in {stage_row(w, sent_as, a.stage)}")
        print("promote with: python -m tools.sk_diff.apply --promote")
        return 0
    res = run(a.text, voices=a.voices, takes=a.takes, fix=a.fix)
    print("\n".join(format_lines(res, LINE_CAP if res["mode"] == "word" else None)))
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
