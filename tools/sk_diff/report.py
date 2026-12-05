"""The listening loop's results as one static page: docs/evidence/sk-diff-report-20261116.html.

    python -m tools.sk_diff.report

Every number comes from the evidence JSONs (docs/evidence/sk-diff-*.json) and the
shipped fix file; the only prose is fixed template strings. A missing file gives a
"not measured" line, never a crash. A .docx copy is written only when python-docx
is already importable.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import gold  # noqa: E402

EVIDENCE = ROOT / "docs" / "evidence"
FIXES = ROOT / "data" / "sk_fixes.supertonic.diff.json"
OUT = EVIDENCE / "sk-diff-report-20261116.html"
SOURCES = {
    "calibration": "sk-diff-calibration.json", "gold": "sk-diff-gold.json",
    "baseline": "sk-diff-baseline.json", "after": "sk-diff-baseline-after.json",
    "fixsearch": "sk-diff-fixsearch-soft.json", "extra": "sk-diff-fixsearch-extra.json",
    "apply": "sk-diff-apply.json", "truth": "sk-diff-truth-gold.json",
}
CLASSES = ("SOFT", "VOICE", "LENGTH", "HIATUS")
STATUSES = ("fixed", "held for ear", "stuck", "cannot hear", "not fixed", "not measured")
NOT_MEASURED = "not measured"


def load(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pct(v, none: str = NOT_MEASURED) -> str:
    return f"{v:.0%}" if isinstance(v, (int, float)) else none


def fracs(rec) -> str:
    """heard-soft fraction per judged position of a baseline word record."""
    ps = (rec or {}).get("positions") or []
    return " / ".join(pct(p.get("frac_soft")) for p in ps) if ps else NOT_MEASURED


def sent_as(rec) -> str:
    sa = (rec or {}).get("sent_as") or []
    return ", ".join(sa) if sa else NOT_MEASURED


# ------------------------------------------------------------------ the model
def status_of(word: str, fixes: dict, apply_, gold_) -> str:
    if word in fixes:
        return "fixed"
    stuck = {x["word"] for x in (apply_ or {}).get("stuck", [])}
    ear = {x["word"] for x in (apply_ or {}).get("needs_ear", [])}
    if word in stuck:
        return "stuck"
    if word in ear:
        return "held for ear"
    verdict = ((gold_ or {}).get("words", {}).get(word) or {}).get("verdict")
    if verdict == "needs-ear":
        return "held for ear"
    if verdict == "not-detected":
        return "cannot hear"
    if verdict == "DETECTED":
        return "not fixed"
    return "not measured"


def levers_tried(word: str, *searches) -> str:
    """label and right-fraction of every respelling the searches measured (raw/live left out)."""
    seen: dict = {}
    for s in searches:
        for c in (((s or {}).get("words") or {}).get(word) or {}).get("final", []):
            if c.get("label") in ("raw", "live"):
                continue
            rf = (c.get("stats") or {}).get("right_frac")
            key = c.get("spell") or c["label"]
            if key not in seen or (rf or 0) > (seen[key][1] or 0):
                seen[key] = (c["label"], rf)
    if not seen:
        return NOT_MEASURED
    return ", ".join(f"{k} ({lab}) {pct(rf)}" for k, (lab, rf) in
                     sorted(seen.items(), key=lambda kv: -(kv[1][1] or 0)))


def build_model(evidence_dir: Path = EVIDENCE, fixes_file: Path = FIXES, words=None,
                today: str | None = None) -> dict:
    d = {k: load(Path(evidence_dir) / v) for k, v in SOURCES.items()}
    fx = load(fixes_file)
    fixes = (fx or {}).get("words", {})
    words = list(words if words is not None else gold.GOLD)
    missing = [SOURCES[k] for k, v in d.items() if v is None] + ([] if fx is not None else [Path(fixes_file).name])
    model: dict = {"date": today or dt.date.today().isoformat(), "missing": missing, "sections": []}

    # 1 calibration
    cal = d["calibration"]
    rows = []
    for c in CLASSES:
        ev = (((cal or {}).get("classes") or {}).get(c) or {})
        h = ev.get("heldout") or {}
        if not h:
            rows.append([c, NOT_MEASURED, "", "", ""])
            continue
        lo, hi = (h.get("ci95") or [None, None])
        rows.append([c, str(h.get("n", "")), pct(h.get("overall")),
                     f"{pct(lo)} to {pct(hi)}" if lo is not None else "", ev.get("status", "")])
    model["sections"].append({
        "title": "Calibration per class",
        "note": "Held-out voices (F3, M3), unit = a control word (majority of its renders). "
                "Trusted needs agreement of at least 90% and a Wilson lower bound of at least 80%.",
        "headers": ["Class", "n (words)", "Held-out agreement", "95% CI", "Status"], "rows": rows,
        "empty": cal is None})

    # 2 reported words
    before, after = (d["baseline"] or {}).get("words", {}), (d["after"] or {}).get("words", {})
    rows, counts = [], {s: 0 for s in STATUSES}
    for w in words:
        st = status_of(w, fixes, d["apply"], d["gold"])
        counts[st] += 1
        note = ""
        if st == "stuck":
            note = levers_tried(w, d["fixsearch"], d["extra"])
        elif st == "held for ear":
            ne = next((x for x in (d["apply"] or {}).get("needs_ear", []) if x["word"] == w), None)
            note = f"{ne['spell']}: {ne['reason']}" if ne else "heard differently at a site that is not auto"
        elif st == "cannot hear":
            note = "the judge hears nothing wrong here"
        row = fixes.get(w)
        rows.append([w, sent_as(before.get(w)), fracs(before.get(w)), row["say"] if row else "-",
                     fracs(after.get(w)) if after.get(w) else NOT_MEASURED, st, note])
    model["sections"].append({
        "title": "The reported words",
        "note": "Heard-soft fraction: share of renders (F1, M1, 3 carriers, 5 takes) in which the old judge "
                "heard the t/d/n soft; one value per judged position. Before = the app as it was, after = the app now.",
        "headers": ["Word", "Sent as before", "Heard soft before", "Shipped spelling", "Heard soft after",
                    "Status", "Levers tried / note"], "rows": rows, "empty": False})

    # 3 counts
    gw = (d["gold"] or {}).get("words", {})
    detected = sum(1 for v in gw.values() if v.get("verdict") == "DETECTED")
    model["counts"] = counts
    model["detected"] = (detected, len(gw)) if d["gold"] else None
    model["sections"].append({
        "title": "Counts per status", "note": "", "headers": ["Status", "Words"],
        "rows": [[s, str(counts[s])] for s in STATUSES]
                + ([["detected by the judge", f"{detected} of {len(gw)}"]] if d["gold"] else []),
        "empty": False})

    # 4 shipped rows by lemma
    by: dict = {}
    for w, r in sorted(fixes.items()):
        by.setdefault(r.get("lemma", "-"), []).append((w, r))
    rows = []
    for lem in sorted(by):
        for w, r in by[lem]:
            rows.append([lem, w, r.get("from", ""), r.get("say", ""), r.get("lever", ""),
                         pct(r.get("before"), "-"), pct(r.get("after"), "-")])
    model["sections"].append({
        "title": "Shipped rows by lemma",
        "note": "data/sk_fixes.supertonic.diff.json; before and after are the share of renders heard hard.",
        "headers": ["Lemma", "Word", "App said", "Now says", "Lever", "Before", "After"],
        "rows": rows, "empty": fx is None})
    model["rows_shipped"] = len(fixes)

    # 5 false alarms
    fa = (cal or {}).get("false_alarms")
    rows, flagged = [], []
    if fa:
        for c in CLASSES:
            p = (fa.get("per_class") or {}).get(c) or {}
            rows.append([c, f"{p.get('n_flagged', 0)} of {p.get('of', fa.get('n_words', 0))}",
                         str(p.get("words_with_auto_site", 0)),
                         "trusted" if c in fa.get("trusted_classes", []) else "not judged"])
            flagged += [f"{x['word']} ({c} {x['site']}, {pct(x['heard_different_fraction'])})"
                        for x in p.get("flagged", [])]
    model["sections"].append({
        "title": "False alarms on frequent native words",
        "note": (f"{fa.get('n_words')} words, voices {', '.join(fa.get('voices', []))}, {fa.get('takes')} takes."
                 if fa else ""),
        "headers": ["Class", "Flagged", "Words with an auto site", "Judge"], "rows": rows,
        "empty": fa is None, "after": ("Flagged: " + "; ".join(flagged)) if fa and flagged
        else ("Flagged: none" if fa else "")})
    return model


# ------------------------------------------------------------------ html
CSS = """:root { --bg:#fbfbf9; --fg:#1d1d1b; --muted:#6b6b66; --line:#e2e2dc; --accent:#2f6f4f; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#a3a39c; --line:#33332f; --accent:#7cc39c; } }
body { background:var(--bg); color:var(--fg); font:16px/1.55 system-ui, sans-serif; margin:0; padding:24px 16px; }
main { max-width:980px; margin:0 auto; }
h1 { font-size:1.6rem; margin:0 0 4px; } h2 { font-size:1.15rem; margin:32px 0 8px; }
.sub { color:var(--muted); margin:0 0 24px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:12px; }
.tile { border:1px solid var(--line); border-radius:8px; padding:12px; }
.tile b { display:block; font-size:1.5rem; color:var(--accent); }
table { width:100%; border-collapse:collapse; font-size:.93rem; }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:600; }
.wrap { overflow-x:auto; } p { max-width:75ch; } .nm { color:var(--muted); }
"""


def _table(sec: dict, e) -> str:
    if sec["empty"] or not sec["rows"]:
        return f'<p class="nm">{NOT_MEASURED}</p>'
    head = "".join(f"<th>{e(h)}</th>" for h in sec["headers"])
    body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in sec["rows"])
    return f'<div class="wrap"><table><tr>{head}</tr>{body}</table></div>'


def render_html(model: dict) -> str:
    e = html.escape
    c = model["counts"]
    tiles = "".join(f'<div class="tile"><b>{c[s]}</b>{e(s)}</div>' for s in STATUSES[:5])
    det = model.get("detected")
    tiles += f'<div class="tile"><b>{model["rows_shipped"]}</b>rows shipped</div>'
    if det:
        tiles += f'<div class="tile"><b>{det[0]} of {det[1]}</b>detected by the judge</div>'
    parts = []
    for sec in model["sections"]:
        parts.append(f"<h2>{e(sec['title'])}</h2>")
        if sec["note"]:
            parts.append(f"<p>{e(sec['note'])}</p>")
        parts.append(_table(sec, e))
        if sec.get("after"):
            parts.append(f"<p>{e(sec['after'])}</p>")
    miss = ("<p class=\"nm\">Not found: " + e(", ".join(model["missing"])) + "</p>") if model["missing"] else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slovak Pronunciation Diff Loop</title>
<style>
{CSS}</style></head><body><main>
<h1>Slovak Pronunciation Diff Loop</h1>
<p class="sub">Supertonic · reported words, a per-class judge, measured respellings · {e(model['date'])}</p>
<div class="tiles">{tiles}</div>
{''.join(parts)}
{miss}
</main></body></html>"""


# ------------------------------------------------------------------ docx
def write_docx(model: dict, path: Path) -> bool:
    """True when written; False when python-docx is not importable."""
    try:
        import docx
    except ImportError:
        return False
    doc = docx.Document()
    doc.add_heading("Slovak Pronunciation Diff Loop", 0)
    doc.add_paragraph(model["date"])
    for sec in model["sections"]:
        doc.add_heading(sec["title"], 1)
        if sec["note"]:
            doc.add_paragraph(sec["note"])
        if sec["empty"] or not sec["rows"]:
            doc.add_paragraph(NOT_MEASURED)
            continue
        t = doc.add_table(rows=1, cols=len(sec["headers"]))
        t.style = "Table Grid"
        for i, h in enumerate(sec["headers"]):
            t.rows[0].cells[i].text = h
        for r in sec["rows"]:
            cells = t.add_row().cells
            for i, v in enumerate(r):
                cells[i].text = str(v)
        if sec.get("after"):
            doc.add_paragraph(sec["after"])
    doc.save(str(path))
    return True


def build(evidence_dir: Path = EVIDENCE, fixes_file: Path = FIXES, out: Path = OUT, words=None) -> dict:
    model = build_model(evidence_dir, fixes_file, words)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(model), encoding="utf-8")
    docx_ok = write_docx(model, out.with_suffix(".docx"))
    return {"model": model, "html": out, "docx": docx_ok}


def main() -> int:
    r = build()
    m = r["model"]
    print(r["html"], "counts", m["counts"], "rows_shipped", m["rows_shipped"], "detected", m["detected"])
    if m["missing"]:
        print("not found:", ", ".join(m["missing"]))
    print(f"docx written: {r['html'].with_suffix('.docx')}" if r["docx"]
          else "docx skipped: python-docx not installed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
