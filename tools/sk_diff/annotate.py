"""Family L bookkeeping: which words need a model vote, and merging the votes back.

    python -m tools.sk_diff.annotate --pending <word | sentence | several words>
    python -m tools.sk_diff.annotate --add votes.json

--pending prints one compact request block per word that has a SOFT / HIATUS / LENGTH / VOICE
site left at `conflict` or `hold-ear`, has no L vote yet and is not listed under `skipped`
in data/sk_diff_llm_votes.json, followed by the exact JSON shape to fill in. A cheap model can
answer the whole batch in one go.

--add validates every vote (each phone must pass labels.strict_ids; the word's letters must
align with the phones; `loan` must be true or false) and merges the valid ones into the votes
file. One bad entry rejects the whole file: nothing is written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import labels, truth as T  # noqa: E402
from tools.sk_diff.hear import WORD_RE  # noqa: E402

VOTES = T.LLM_VOTES
OPEN = ("conflict", "hold-ear")
SHAPE = {"words": {"<word>": {"phones": "space separated labels, one per sound, e.g. t e r o r i s t u",
                              "loan": "true | false (a foreign word whose t/d/n stay hard before e/i)",
                              "notes": "one short line",
                              "annotator": "<your model id>", "date": "YYYY-MM-DD"}}}


class BadVote(ValueError):
    pass


def read_votes(path: Path | None = None) -> dict:
    p = Path(path or VOTES)
    if not p.exists():
        return {"version": 1, "note": "", "words": {}, "skipped": {}}
    d = json.loads(p.read_text(encoding="utf-8"))
    d.setdefault("words", {})
    d.setdefault("skipped", {})
    return d


def write_votes(doc: dict, path: Path | None = None) -> None:
    """Same layout as the hand-made file: one line per word."""
    p = Path(path or VOTES)
    one = lambda v: json.dumps(v, ensure_ascii=False)          # noqa: E731
    lines = ["{", f' "version": {one(doc.get("version", 1))},', f' "note": {one(doc.get("note", ""))},']
    if "accepted_annotators" in doc:                               # D13: keep the allow-list and the rejected votes
        lines.append(f' "accepted_annotators": {one(doc["accepted_annotators"])},')
    lines.append(' "words": {')
    items = list(doc["words"].items())
    for i, (w, e) in enumerate(items):
        lines.append(f"  {one(w)}: {one(e)}" + ("," if i < len(items) - 1 else ""))
    lines.append(" },")
    if doc.get("rejected"):
        lines.append(f' "rejected": {one(doc["rejected"])},')
    sk = list(doc.get("skipped", {}).items())
    lines.append(' "skipped": {')
    for i, (w, why) in enumerate(sk):
        lines.append(f"  {one(w)}: {one(why)}" + ("," if i < len(sk) - 1 else ""))
    lines.append(" }")
    lines.append("}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- validation
def validate_vote(word: str, entry: dict, vocab: dict) -> list[str]:
    """The phone list of a vote; raises BadVote with the reason."""
    if not isinstance(entry, dict):
        raise BadVote(f"{word}: entry is not an object")
    ph = entry.get("phones")
    if isinstance(ph, str):
        ph = ph.split()
    if not isinstance(ph, list) or not ph:
        raise BadVote(f"{word}: no phones")
    try:
        labels.strict_ids(ph, vocab)
    except labels.UnknownLabel as e:
        raise BadVote(f"{word}: unknown label {e.token!r}") from None
    if not isinstance(entry.get("loan"), bool):
        raise BadVote(f"{word}: `loan` must be true or false")
    units = T.parse_units(word.lower())
    if not units or T.align(units, ph) is None:
        raise BadVote(f"{word}: the phones {' '.join(ph)!r} do not align with the letters")
    return ph


def add_votes(new: dict, votes_path: Path | None, vocab: dict, *, replace: bool = False) -> dict:
    """Validate every entry of `new` ({word: entry} or {"words": {...}}), merge, write.
    -> {"added": [...], "replaced": [...], "kept": [...]}; raises BadVote and writes nothing on any error."""
    words = new.get("words", new) if isinstance(new, dict) else None
    if not isinstance(words, dict) or not words:
        raise BadVote("no words in the file")
    doc = read_votes(votes_path)
    problems, clean = [], {}
    for w, e in words.items():
        try:
            ph = validate_vote(w, e, vocab)
        except BadVote as ex:
            problems.append(str(ex))
            continue
        clean[w.lower()] = {**e, "phones": " ".join(ph)}
    if problems:
        raise BadVote("; ".join(problems))
    out = {"added": [], "replaced": [], "kept": []}
    for w, e in clean.items():
        e.setdefault("date", dt.date.today().isoformat())
        if w in doc["words"] and not replace:
            out["kept"].append(w)
            continue
        out["replaced" if w in doc["words"] else "added"].append(w)
        doc["words"][w] = e
        doc["skipped"].pop(w, None)
    write_votes(doc, votes_path)
    return out


# ---------------------------------------------------------------- pending
def words_of(text: str) -> list[str]:
    seen, out = set(), []
    for m in (x.group().lower() for x in WORD_RE.finditer(text)):
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def pending(words: list[str], truth, votes: dict | None = None) -> list[dict]:
    """[{word, e_phones, loan, sites:[{class, letters, status, values}]}] for the words that need a vote."""
    votes = votes if votes is not None else read_votes()
    have = {k.lower() for k in votes.get("words", {})} | {k.lower() for k in votes.get("skipped", {})}
    out = []
    for w in words:
        if w in have:
            continue
        r = truth.expected(w)
        sites = [s for s in r["sites"] if s["status"] in OPEN]
        if not sites:
            continue
        out.append({"word": w, "e_phones": r["e_phones"], "loan_score": r["loan_score"], "loan": r["loan"],
                    "sites": [{"class": s["class"], "letters": s["letters"], "status": s["status"],
                               "values": s["values"], "abstained": s.get("abstained")} for s in sites]})
    return out


def render_request(items: list[dict]) -> str:
    lines = ["Give, for each word below, the way a careful Slovak speaker says it, as space separated",
             "phone labels of the recognizer (espeak IPA: e i o u a, ɟ c ɲ ʎ for soft ď ť ň ľ, ʃ ʒ tʃ dʒ ts, x h,",
             "long vowels with ː, j and w as glides, final voiced stops devoiced). `loan` is true for a foreign",
             "word whose t/d/n stay hard before e/i. Add nothing else; answer with the JSON shape at the end.", ""]
    for it in items:
        def one(s):
            vals = dict(s["values"])
            for f, v in (s.get("abstained") or {}).items():
                if f != "abstained":
                    vals[f + "?"] = v                  # E? / C? = abstained, shown for information
            return f"{s['class']} '{s['letters']}' " + " ".join(f"{f}={v}" for f, v in vals.items()) + f" [{s['status']}]"
        sites = "; ".join(one(s) for s in it["sites"])
        lines.append(f"- {it['word']} | espeak: {' '.join(it['e_phones'])} | loan-score {it['loan_score']} | {sites}")
    lines += ["", "JSON shape (one entry per word above):", json.dumps(SHAPE, ensure_ascii=False, indent=1)]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def main(argv=None, *, truth=None, vocab=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.annotate")
    ap.add_argument("--pending", nargs="+", metavar="WORD")
    ap.add_argument("--add", metavar="FILE.json")
    ap.add_argument("--replace", action="store_true", help="with --add: overwrite an existing vote")
    ap.add_argument("--votes", default=None, help="votes file (default data/sk_diff_llm_votes.json)")
    ap.add_argument("--vocab", default=None, help="label vocabulary (default: the recognizer's vocab.json)")
    a = ap.parse_args(argv)
    vpath = Path(a.votes) if a.votes else VOTES
    if a.pending:
        tr = truth or T.Truth.default()
        items = pending(words_of(" ".join(a.pending)), tr, read_votes(vpath))
        print(render_request(items) if items else "nothing pending: every word is settled, voted or skipped")
        return 0
    if a.add:
        voc = vocab or labels.load_vocab(Path(a.vocab) if a.vocab else labels.VOCAB_PATH)
        try:
            res = add_votes(json.loads(Path(a.add).read_text(encoding="utf-8")), vpath, voc, replace=a.replace)
        except BadVote as e:
            print(f"rejected, nothing written: {e}", file=sys.stderr)
            return 2
        print(f"added {len(res['added'])}, replaced {len(res['replaced'])}, kept {len(res['kept'])} existing: "
              + ", ".join(res["added"] + res["replaced"]))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
