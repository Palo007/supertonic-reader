"""Second listening page: only the A/B pairs a machine could not settle.

    python -m tools.sk_diff.ear2 --build                 # render + write out/sk-diff/ear2/{index.html,key.json,clips/}
    python -m tools.sk_diff.ear2 --read verdicts.json    # decode the downloaded verdicts through key.json

Same idea and the same "Save verdicts" Blob download as tools/sk_diff/ear.py, but items carry their own
question and answer choices and may hold up to 5 clips (ear.py is fixed to A/B/C + three answers).
No server; the page is a static file.  Clips: Supertonic F1, take 0, the raw carrier "Dnes čítam slovo {w}
veľmi pomaly." unless the item names its own sentence ("live" = what the app sends today).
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

from tools.sk_diff import cache, ear  # noqa: E402

EAR2_DIR = ROOT / "out" / "sk-diff" / "ear2"
VERDICTS_OUT = ROOT / "docs" / "evidence" / "sk-diff-ear2-verdicts.json"
CARRIER = "Dnes čítam slovo {w} veľmi pomaly."
VOICE, TAKE = "F1", 0
LETTERS = "ABCDE"
Q_LONG = "Which sounds like a proper long vowel?"
CH_AB = [("same", "same"), ("bad", "both bad")]
CH_YN = [("yes", "yes"), ("no", "no"), ("unsure", "cannot tell")]


def lever_pairs(best: dict, dev: dict | None = None) -> list[tuple[str, str, str]]:
    """[(vowel, word, lever spelling)] two dev words per long vowel, with that vowel's best lever."""
    from tools.sk_diff import lengthen as Lg
    pick = {"á": ["pán", "tráva"], "é": ["téma", "dlhé"], "í": ["víno", "čítam"], "ó": ["nóta", "tón"],
            "ú": ["múdry", "dúha"], "ý": ["dobrý", "býk"]}
    out = []
    for V, ws in pick.items():
        lv = (best.get(V) or {}).get("lever")
        for w in ws:
            out.append((V, w, Lg.spell(w, lv) if lv else None))
    return out


def build_items(best: dict, podide: list[str], panikou_best: str | None = None) -> list[dict]:
    """Item dicts: id, title, question, sentence-or-carrier, options [{label, text|spell}], choices."""
    items = []
    n = 0
    for V, w, sp in lever_pairs(best):
        if not sp:
            continue
        n += 1
        items.append({"id": f"{n:02d}", "title": f"{w}  (long {V})", "question": Q_LONG,
                      "options": [{"label": "plain", "spell": w}, {"label": "lever", "spell": sp}], "choices": CH_AB})
    n += 1
    items.append({"id": f"{n:02d}", "title": "podíde: is the d hard (pod + íde) and the í long?",
                  "question": "Which has a hard d, as in pod-íde?",
                  "options": [{"label": "current", "spell": "@live:podíde"}] + [{"label": f"cand{i + 1}", "spell": s} for i, s in enumerate(podide[:3])],
                  "choices": CH_AB})
    # prefix d + í: the acoustic listener hears ý as hard d, the phone listener does not (lengthen_b run)
    for plain, y in (("podídem", "podýdem"), ("odísť", "odýsť")):
        n += 1
        items.append({"id": f"{n:02d}", "title": f"{plain}: hard d after the prefix?",
                      "question": f"Which has a hard d ({plain.replace('í', '-í', 1)})?",
                      "options": [{"label": "plain", "spell": plain}, {"label": "y-spelling", "spell": y}],
                      "choices": CH_AB})
    n += 1
    items.append({"id": f"{n:02d}", "title": "panikou", "question": "Which is a hard n (pa-ni-kou, not pa-ňi-kou)?",
                  "options": [{"label": "paňikou", "spell": "paňikou"}, {"label": "raw", "spell": "panikou"},
                              {"label": "panykou", "spell": "panykou"}], "choices": CH_AB})
    n += 1
    items.append({"id": f"{n:02d}", "title": "techniky", "question": "Which has a hard n (tech-ni-ky)?",
                  "options": [{"label": "raw", "spell": "techniky"}, {"label": "technyky", "spell": "technyky"}], "choices": CH_AB})
    n += 1
    items.append({"id": f"{n:02d}", "title": "zvláštne (adverb)", "question": "Does zvláštne sound right here (soft ň before e, as an adverb needs)?",
                  "sentence": "Správa sa zvláštne.", "options": [{"label": "live", "spell": "@live"}], "choices": CH_YN})
    n += 1
    items.append({"id": f"{n:02d}", "title": "beštie (current fixed output)", "question": "Are two syllables i-e clearly audible (beš-ti-e)?",
                  "options": [{"label": "live", "spell": "@live:beštie"}], "choices": CH_YN})
    return items


def option_text(item: dict, o: dict) -> str:
    if "text" in o:                     # a fully written engine text (ear3 sentence items)
        return o["text"]
    sp = o["spell"]
    if sp.startswith("@live"):
        word = sp.split(":", 1)[1] if ":" in sp else None
        sentence = item.get("sentence") or CARRIER.format(w=word)
        return cache.pipeline_text(sentence)
    return CARRIER.format(w=sp)


def clip_name(iid: str, text: str) -> str:
    return f"e{iid}-{hashlib.sha1((iid + text).encode('utf-8')).hexdigest()[:8]}.wav"


def build(items: list[dict], out_dir: Path = EAR2_DIR, renderer=None, log=print) -> dict:
    import soundfile as sf
    out_dir = Path(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    renderer = renderer or (lambda t: cache.render("supertonic", VOICE, "sk", t, TAKE, None, full=True))
    page, key, clips, dropped = [], {}, 0, []
    for it in items:
        opts = list(it["options"])
        random.Random(f"ear2-{it['id']}").shuffle(opts)
        pc, km = [], {}
        for letter, o in zip(LETTERS, opts):
            text = option_text(it, o)
            r = renderer(text)
            if r is None:
                dropped.append(f"{it['id']} {o['label']} render failed")
                continue
            name = clip_name(it["id"], text)
            sf.write(out_dir / "clips" / name, r[0], int(r[1]), subtype="PCM_16")
            pc.append({"letter": letter, "file": f"clips/{name}"})
            km[letter] = {"label": o["label"], "spell": o["spell"], "text": text}
            clips += 1
        if not pc:
            continue
        sentence = it.get("sentence") or CARRIER.format(w=it["title"].split()[0])
        page.append({"id": it["id"], "title": it["title"], "sentence": sentence, "question": it["question"],
                     "clips": pc, "choices": [[c[0], c[1]] for c in it["choices"]]})
        key[it["id"]] = {"title": it["title"], **km}
    (out_dir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "index.html").write_text(render_page(page), encoding="utf-8")
    for d in dropped:
        log("dropped: " + d)
    return {"items": len(page), "clips": clips, "dropped": dropped, "html": str(out_dir / "index.html")}


PAGE = ear.PAGE
PAGE = (PAGE.replace("<title>Ear sitting</title>", "<title>Ear sitting 2</title>")
        .replace("<h1>Ear sitting</h1>", "<h1>Ear sitting 2</h1>")
        .replace("Play each clip, then pick the one that sounds right.", "Play each clip, then answer the question of the item.")
        .replace('w.textContent = it.id + ". " + it.word;', 'w.textContent = it.id + ". " + it.title;')
        .replace('s.textContent = it.sentence;', 's.textContent = it.sentence + "  -  " + it.question;'))
_old = PAGE[PAGE.index("  const opts = it.clips.map"):PAGE.index("  for (const [v, t] of opts)")]
PAGE = PAGE.replace(_old, '  const opts = it.clips.map(c => [c.letter, c.letter + " is better"]).concat(it.choices.map(c => [c[0], c[1]]));\n')
PAGE = PAGE.replace("a.download = \"sk-diff-ear-verdicts.json\"", "a.download = \"sk-diff-ear2-verdicts.json\"")


def render_page(page_items: list[dict]) -> str:
    data = json.dumps(page_items, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("__ITEMS__", data)


def read(verdicts_path: Path, key_path: Path = EAR2_DIR / "key.json", out_path: Path = VERDICTS_OUT):
    v = json.loads(Path(verdicts_path).read_text(encoding="utf-8"))
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    dec, lines = {}, []
    for iid in sorted(key):
        k, c = key[iid], v.get(iid)
        if c in LETTERS and c in k:
            dec[iid] = {"title": k["title"], "choice": c, "label": k[c]["label"], "spell": k[c]["spell"]}
            lines.append(f"{iid} {k['title']}: {k[c]['label']} ({k[c]['spell']})")
        else:
            dec[iid] = {"title": k["title"], "choice": c}
            lines.append(f"{iid} {k['title']}: {c or 'unmarked'}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"source": Path(verdicts_path).name, "items": dec}, ensure_ascii=False, indent=1), encoding="utf-8")
    return dec, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--read", metavar="VERDICTS_JSON")
    ap.add_argument("--podide", nargs="*", default=["podýde", "poDíde", "pod-íde"], help="3 candidate spellings of podíde")
    a = ap.parse_args(argv)
    if a.build:
        best = json.loads((ROOT / "out" / "sk-diff" / "lengthen" / "best.json").read_text(encoding="utf-8"))
        s = build(build_items(best, a.podide))
        print(f"items={s['items']} clips={s['clips']} dropped={len(s['dropped'])}")
        print(s["html"])
        return 0
    _d, lines = read(Path(a.read))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
