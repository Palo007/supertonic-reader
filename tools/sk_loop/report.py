"""Write the loop's results as one HTML page: docs/evidence/sk-loop-report.html."""
from __future__ import annotations

import datetime as dt
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import loop as L  # noqa: E402

OUT = ROOT / "docs" / "evidence" / "sk-loop-report.html"


def main() -> int:
    state = L.load(L.STATE, {})
    fixes = L.load(L.FIXES, {"words": {}})["words"]
    cal = L.load(ROOT / "data" / "sk_judge_thresholds.json", {})
    real = L.load(ROOT / "docs" / "evidence" / "sk-loop-real-sentences.json", {})
    judged = {w: r for w, r in state.items() if r["renders"]}
    ok = [w for w, r in judged.items() if L.good(r["right"], r.get("worst_frame", 1.0))]
    held = [w for w, r in judged.items() if r.get("vote") == "held"]
    stuck = [w for w, r in judged.items()
             if w not in ok and w not in held and w not in fixes]
    e = html.escape

    def soft(v):
        return " ".join("soft" if x else "hard" for x in v)

    def pct(v, source=None):
        # ear-sitting fixes carry no judge score; the user's verdict stands in for it
        return f"{v:.0%}" if isinstance(v, (int, float)) else ("ear" if source == "ear" else "-")

    fix_rows = "".join(
        f"<tr><td>{e(w)}</td><td>{e(r['from'])}</td><td><b>{e(r['say'])}</b></td>"
        f"<td>{pct(r.get('before'))}</td><td>{pct(r.get('after'), r.get('source'))}</td>"
        f"<td>{real.get(w, {}).get('sentences', 0)}</td></tr>" for w, r in sorted(fixes.items()))
    held_rows = "".join(
        f"<tr><td>{e(w)}</td><td>{e(judged[w]['spoken'])}</td><td>{soft(judged[w]['truth'])}</td>"
        f"<td>{judged[w]['right']:.0%}</td><td>{e(judged[w].get('held', '-'))}</td></tr>"
        for w in sorted(held))
    stuck_rows = "".join(
        f"<tr><td>{e(w)}</td><td>{e(judged[w]['spoken'])}</td><td>{soft(judged[w]['truth'])}</td>"
        f"<td>{judged[w]['right']:.0%}</td></tr>" for w in sorted(stuck))
    agree = cal.get("agreement", [0, 1])
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slovak Listening Loop</title>
<style>
:root {{ --bg:#fbfbf9; --fg:#1d1d1b; --muted:#6b6b66; --line:#e2e2dc; --accent:#2f6f4f; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161615; --fg:#ececea; --muted:#a3a39c; --line:#33332f; --accent:#7cc39c; }} }}
body {{ background:var(--bg); color:var(--fg); font:16px/1.55 system-ui, sans-serif; margin:0; padding:24px 16px; }}
main {{ max-width:860px; margin:0 auto; }}
h1 {{ font-size:1.6rem; margin:0 0 4px; }} h2 {{ font-size:1.15rem; margin:32px 0 8px; }}
.sub {{ color:var(--muted); margin:0 0 24px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }}
.tile {{ border:1px solid var(--line); border-radius:8px; padding:12px; }}
.tile b {{ display:block; font-size:1.5rem; color:var(--accent); }}
table {{ width:100%; border-collapse:collapse; font-size:.93rem; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }}
th {{ color:var(--muted); font-weight:600; }}
.wrap {{ overflow-x:auto; }} p {{ max-width:70ch; }}
</style></head><body><main>
<h1>Slovak Listening Loop</h1>
<p class="sub">Supertonic · hard/soft t, d, n before e/i · {dt.date.today().isoformat()}</p>
<div class="tiles">
<div class="tile"><b>{len(judged)}</b>words heard</div>
<div class="tile"><b>{len(ok)}</b>right already</div>
<div class="tile"><b>{len(fixes)}</b>fixed</div>
<div class="tile"><b>{len(held)}</b>held for the ear</div>
<div class="tile"><b>{len(stuck)}</b>wrong, no fix found</div>
</div>
<h2>How it works</h2>
<p>A phoneme model (wav2vec2-xlsr-53-espeak-cv-ft, int8 ONNX, CPU) listens to each word in four
sentence frames and two voices. For each t/d/n it compares a soft and a hard reading of the
same sentence and picks the better one. Calibration on voices it was not tuned on:
{agree[0]}/{agree[1]} right ({agree[0] / max(1, agree[1]):.1%}); t, d, n about 99-100 %.
It cannot hear l vs ľ, so l is not touched.</p>
<p>A fix is kept only when it is right in at least 75 % of the recordings and in every frame,
when two sources agree on the truth, when its vowel still sounds like e, and when it does not
lose in real sentences from the UD Slovak treebank.</p>
<h2>Fixes in data/sk_fixes.supertonic.json</h2>
<div class="wrap"><table><tr><th>Word</th><th>App said</th><th>Now says</th><th>Before</th><th>After</th><th>Real sentences</th></tr>{fix_rows}</table></div>
<h2>Held for the ear</h2>
<p>The truth list (WikiPron) and the app disagree, and no second source settles it. Nothing is
changed for these words. "Would fix" is a spelling that worked in the recordings.</p>
<div class="wrap"><table><tr><th>Word</th><th>App says</th><th>WikiPron truth</th><th>Right now</th><th>Would fix</th></tr>{held_rows}</table></div>
<h2>Wrong, no spelling helped</h2>
<div class="wrap"><table><tr><th>Word</th><th>App says</th><th>Truth</th><th>Right</th></tr>{stuck_rows}</table></div>
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(OUT, len(judged), len(ok), len(fixes), len(held), len(stuck))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
