"""A blind listening page for the items only a human ear can settle.

    python -m tools.sk_diff.ear --build                    # render + write out/sk-diff/ear/index.html
    python -m tools.sk_diff.ear --read verdicts.json       # decode the downloaded verdicts

Page: a single static HTML file plus wav clips under out/sk-diff/ear/ (no server;
open the file). Each item shows the word, the sentence and two or three players
A/B/C in a per-item shuffled order; the letter -> spelling mapping lives only in
key.json. "Save verdicts" downloads {item id: choice} through a Blob link; the
page writes nothing under data/. `--read` decodes through key.json and writes
docs/evidence/sk-diff-ear-verdicts.json (data/sk_ear_verdicts.json stays a manual step).

Not built on tools/sk_loop/ear_sitting.py or tools/ab_render.py: that page is
served from 127.0.0.1, posts verdicts to the server and its builders import the
loop (live data paths) at module level, so this is a small self-contained builder.

Clips: Supertonic F1, take 0, the middle carrier sentence; renders come from the
tools/sk_diff/cache.py cache when that exact text was rendered before.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_diff import cache, fixsearch  # noqa: E402

EAR_DIR = ROOT / "out" / "sk-diff" / "ear"
VERDICTS_OUT = ROOT / "docs" / "evidence" / "sk-diff-ear-verdicts.json"
EXTRA_JSON = ROOT / "docs" / "evidence" / "sk-diff-fixsearch-extra.json"
CARRIER = "Dnes čítam slovo {w} veľmi pomaly."
VOICE, TAKE = "F1", 0
MAX_ITEMS = 20
LIVE, BEST = None, "@best"      # LIVE: what the app sends today; BEST: best Part A candidate

# (id, word, [(label, spelling)])  engine spellings
ITEMS: list[tuple[str, str, list[tuple[str, str | None]]]] = [
    ("01", "vtedy", [("live", LIVE), ("vtedhy", "vtedhy"), ("raw", "vtedy")]),
    ("02", "odvtedy", [("live", LIVE), ("odvtedhy", "odvtedhy"), ("odftedy", "odftedy")]),
    ("03", "podíde", [("raw", "podíde"), ("podýde", "podýde"), ("best", BEST)]),
    ("04", "audienciu", [("raw", "audienciu"), ("audyenciu", "audyenciu"), ("best", BEST)]),
    ("05", "audienciu", [("raw", "audienciu"), ("audijenciu", "audijenciu"),
                         ("audijenciju", "audijenciju")]),
    ("06", "beštie", [("live", LIVE), ("beštije", "beštije")]),
    ("07", "diaľnicu", [("live", LIVE), ("ďjaľnicu", "ďjaľnicu"), ("dyaľnicu", "dyaľnicu")]),
    ("08", "zvláštne", [("live", LIVE), ("zvláštňe", "zvláštňe"), ("zvlášňe", "zvlášňe")]),
    ("09", "teurg", [("tèurg", "tèurg"), ("tèurk", "tèurk"), ("tè-urg", "tè-urg")]),
    ("10", "tunel", [("old", "tuňel"), ("new", "tunèl")]),
    ("11", "tunika", [("old", "tuňika"), ("new", "tunyka")]),
    ("12", "paniky", [("old", "paňiky"), ("new", "panyky")]),
    ("13", "nekropoly", [("old", "ňekropoly"), ("new", "nèkropoly")]),
    ("14", "kredencov", [("old", "kreďencov"), ("new", "kredèncov"), ("new2", "kreDencov")]),
    ("15", "tunike", [("old", "tuňike"), ("new", "tunyke")]),
]


def best_extra(word: str, path: Path = EXTRA_JSON, exclude=()) -> str | None:
    """Best non-raw, non-live candidate of the Part A run for `word` (not in `exclude`)."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))["words"][word]
    except (OSError, KeyError, ValueError):
        return None
    ranked = sorted((c for c in d["final"] if c["label"] not in ("raw", "live") and c["spell"]),
                    key=fixsearch._order)
    for c in ranked:
        if c["spell"] not in exclude:
            return c["spell"]
    return None


def item_text(word: str, spell: str | None) -> str:
    return fixsearch.engine_string(CARRIER.format(w=word), 1, spell)


def default_renderer(engine=None):
    def render(text):
        return cache.render(fixsearch.ENGINE, VOICE, "sk", text, TAKE, None, engine=engine, full=True)
    return render


def default_validator(engine=None):
    def validate(text):
        eng = engine or cache._default_engine()
        ok, bad = eng.validate_text(text)
        return ok, list(bad)
    return validate


def resolve(items, extra_path=EXTRA_JSON, validate=None):
    """-> (resolved items, dropped). Each resolved option: label, spell, text."""
    dropped, out = [], []
    for iid, word, opts in items:
        seen_text, ro = {}, []
        taken = {s for _l, s in opts if s and s != BEST}
        for label, spell in opts:
            if spell == BEST:
                spell = best_extra(word, extra_path, exclude=taken)
                if spell is None:
                    dropped.append(f"{iid} {word}: {label}: no Part A candidate")
                    continue
            text = item_text(word, spell)
            if text in seen_text:
                dropped.append(f"{iid} {word}: {label} duplicates {seen_text[text]}")
                continue
            if validate is not None:
                ok, bad = validate(text)
                if not ok:
                    dropped.append(f"{iid} {word}: {label} {spell!r} invalid {bad}")
                    continue
            seen_text[text] = label
            ro.append({"label": label, "spell": spell, "text": text})
        if len(ro) < 2:
            dropped.append(f"{iid} {word}: fewer than two options left, item skipped")
            continue
        out.append({"id": iid, "word": word, "sentence": CARRIER.format(w=word), "options": ro})
    return out, dropped


def clip_name(iid: str, text: str) -> str:
    return f"i{iid}-{hashlib.sha1((iid + text).encode('utf-8')).hexdigest()[:8]}.wav"


def build(items=ITEMS, out_dir: Path = EAR_DIR, renderer=None, validate=None,
          extra_path: Path = EXTRA_JSON, log=print) -> dict:
    """Write index.html, key.json and clips/*.wav under out_dir. -> summary dict."""
    import soundfile as sf
    if len(items) > MAX_ITEMS:
        raise ValueError(f"{len(items)} items; the ear page holds at most {MAX_ITEMS}")
    out_dir = Path(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    renderer = renderer or default_renderer()
    resolved, dropped = resolve(items, extra_path, validate)
    page_items, key, clips = [], {}, 0
    for it in resolved:
        order = list(it["options"])
        random.Random(f"ear-{it['id']}").shuffle(order)
        page_clips, kmap = [], {}
        for letter, o in zip("ABC", order):
            r = renderer(o["text"])
            if r is None:
                dropped.append(f"{it['id']} {it['word']}: {o['label']} render failed")
                continue
            name = clip_name(it["id"], o["text"])
            sf.write(out_dir / "clips" / name, r[0], int(r[1]), subtype="PCM_16")
            page_clips.append({"letter": letter, "file": f"clips/{name}"})
            kmap[letter] = {"label": o["label"], "spell": o["spell"], "text": o["text"]}
            clips += 1
        if len(page_clips) < 2:
            dropped.append(f"{it['id']} {it['word']}: fewer than two clips, item skipped")
            continue
        page_items.append({"id": it["id"], "word": it["word"], "sentence": it["sentence"],
                           "clips": page_clips})
        key[it["id"]] = {"word": it["word"], **kmap}
    (out_dir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "index.html").write_text(render_page(page_items), encoding="utf-8")
    for d in dropped:
        log("dropped: " + d)
    return {"items": len(page_items), "clips": clips, "dropped": dropped,
            "html": str(out_dir / "index.html")}


CHOICES = ("A", "B", "C", "fine", "wrong", "unsure")

PAGE = """<!doctype html>
<html lang="sk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ear sitting</title>
<style>
:root{--bg:#fff;--fg:#1b1b1f;--mut:#666;--card:#f4f4f7;--acc:#2255cc}
@media (prefers-color-scheme:dark){:root{--bg:#16161a;--fg:#e8e8ec;--mut:#9a9aa5;--card:#22222a;--acc:#7aa2ff}}
body{background:var(--bg);color:var(--fg);font:16px/1.4 system-ui,sans-serif;max-width:46rem;margin:0 auto;padding:1rem 16px 5rem}
.item{background:var(--card);border-radius:10px;padding:.8rem 1rem;margin:1rem 0}
.w{font-size:1.3rem;font-weight:600}.s{color:var(--mut);margin:.2rem 0 .6rem}
.row{display:flex;align-items:center;gap:.6rem;margin:.3rem 0;flex-wrap:wrap}
.row b{width:1.4rem}audio{height:34px;max-width:100%}
.pick{display:flex;flex-wrap:wrap;gap:.3rem 1rem;margin-top:.5rem}
button{font:inherit;padding:.5rem 1rem;border-radius:8px;border:0;background:var(--acc);color:#fff;cursor:pointer}
#bar{position:fixed;left:0;right:0;bottom:0;background:var(--bg);border-top:1px solid var(--card);padding:.6rem 16px}
</style></head><body>
<h1>Ear sitting</h1>
<p>Play each clip, then pick the one that sounds right. Nothing is saved until you press Save verdicts.</p>
<div id="items"></div>
<div id="bar"><button id="save">Save verdicts</button> <span id="n"></span></div>
<script>
const ITEMS = __ITEMS__;
const LABELS = {fine: "both fine", wrong: "both wrong", unsure: "cannot tell"};
const root = document.getElementById("items");
for (const it of ITEMS) {
  const d = document.createElement("div"); d.className = "item";
  const w = document.createElement("div"); w.className = "w"; w.textContent = it.id + ". " + it.word;
  const s = document.createElement("div"); s.className = "s"; s.textContent = it.sentence;
  d.append(w, s);
  for (const c of it.clips) {
    const r = document.createElement("div"); r.className = "row";
    const b = document.createElement("b"); b.textContent = c.letter;
    const a = document.createElement("audio"); a.controls = true; a.preload = "none"; a.src = c.file;
    r.append(b, a); d.append(r);
  }
  const p = document.createElement("div"); p.className = "pick";
  const opts = it.clips.map(c => [c.letter, c.letter + " sounds right"])
    .concat([["fine", LABELS.fine], ["wrong", LABELS.wrong], ["unsure", LABELS.unsure]]);
  for (const [v, t] of opts) {
    const l = document.createElement("label");
    const i = document.createElement("input"); i.type = "radio"; i.name = "v" + it.id; i.value = v;
    i.addEventListener("change", count);
    l.append(i, " " + t); p.append(l);
  }
  d.append(p); root.append(d);
}
function collect() {
  const out = {};
  for (const it of ITEMS) {
    const c = document.querySelector('input[name="v' + it.id + '"]:checked');
    if (c) out[it.id] = c.value;
  }
  return out;
}
function count() { document.getElementById("n").textContent = Object.keys(collect()).length + " / " + ITEMS.length + " marked"; }
count();
document.getElementById("save").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(collect(), null, 1)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "sk-diff-ear-verdicts.json";
  document.body.append(a); a.click(); a.remove();
});
</script></body></html>
"""


def render_page(page_items: list[dict]) -> str:
    data = json.dumps(page_items, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("__ITEMS__", data)


def read(verdicts_path: Path, key_path: Path = EAR_DIR / "key.json",
         out_path: Path = VERDICTS_OUT) -> tuple[dict, list[str]]:
    """Decode {item id: choice} through key.json -> (decoded, summary lines <= 20)."""
    verdicts = json.loads(Path(verdicts_path).read_text(encoding="utf-8"))
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    decoded, lines, tally = {}, [], {}
    for iid in sorted(key):
        k = key[iid]
        c = verdicts.get(iid)
        if c in ("A", "B", "C"):
            o = k.get(c)
            if o is None:
                decoded[iid] = {"word": k["word"], "choice": c, "error": "no such clip"}
                continue
            decoded[iid] = {"word": k["word"], "choice": c, "label": o["label"], "spell": o["spell"],
                            "text": o["text"]}
            what = f"{o['label']} ({o['spell'] or 'live'})"
        elif c in ("fine", "wrong", "unsure"):
            decoded[iid] = {"word": k["word"], "choice": c}
            what = {"fine": "both fine", "wrong": "both wrong", "unsure": "cannot tell"}[c]
        else:
            decoded[iid] = {"word": k["word"], "choice": None}
            what = "unmarked"
        tally[what] = tally.get(what, 0) + 1
        lines.append(f"{iid} {k['word']}: {what}")
    lines = lines[:MAX_ITEMS]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"source": Path(verdicts_path).name, "items": decoded},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    return decoded, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--read", metavar="VERDICTS_JSON")
    ap.add_argument("--dir", default=str(EAR_DIR), help="ear folder (index.html, key.json, clips/)")
    ap.add_argument("--out", default=str(VERDICTS_OUT), help="--read: decoded verdicts file")
    a = ap.parse_args(argv)
    if a.build:
        s = build(out_dir=Path(a.dir), validate=default_validator())
        print(f"items={s['items']} clips={s['clips']} dropped={len(s['dropped'])}")
        print(s["html"])
        return 0
    _decoded, lines = read(Path(a.read), Path(a.dir) / "key.json", Path(a.out))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
