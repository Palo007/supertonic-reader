"""The words the loop held: put them to the ear, then apply what it says.

    .venv\\Scripts\\python -m tools.sk_loop.ear_sitting            # render + serve
    .venv\\Scripts\\python -m tools.sk_loop.ear_sitting --apply    # after the sitting

A word is held when WikiPron and the app disagree and no second source
settles it (`truth.vote`). Each gets one real sentence from the UD treebank
(or a plain frame), in two clips on Supertonic F1:

    A  the sentence as the app says it now
    B  the same sentence with the word spelled the way WikiPron says it

The page, the clip naming and the 127.0.0.1 server are `tools/ab_render.py`'s,
unchanged. Each clip is marked right or wrong on its own. Two controls point
opposite ways; a wrong control makes `--apply` refuse the whole sitting.

`--apply` writes only the loop's own files: a B-right/A-wrong word becomes a
fix in `data/sk_fixes.supertonic.json` (source "ear"); an A-right word is
recorded in out/sk-loop/state.json as "ear_refused", so WikiPron's answer for
it is never used again.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import loop as L  # noqa: E402
from tools.sk_loop import truth as T  # noqa: E402

OUT = ROOT / "out" / "sk-ab-loop-held"
RENDER_THREADS = 2          # one GPU session, two callers: the next clip starts while one is written
VOICE = "supertonic:F1"
FRAME = "Teraz poviem slovo {w} a potom ďalšie."
# (word, sentence, right side). deti must stay soft (A = ďeťi right);
# teraz must stay hard (B = teraz right against a forced ťeraz).
CONTROLS = (("deti", "Deti sa hrajú na dvore.", "a"),
            ("teraz", "Teraz už musím ísť domov.", "b"))
# One spelling, two words: "pečený" is right for the adjective (pečení holubi)
# but wrong for the noun (pri pečení), and a fix swaps every occurrence.
MEANING_RISK = {"pečení"}
# (word, sentence, spelling without the fix, spelling with it). A is without,
# B is with; --apply adds the fix on B-only and removes it on A-only.
# tretej: the ear said plain is fine once, the judge heard it soft 16 of 16.
# dezertér: the loop's fix "dezerter" also shortens the é.
EXTRAS = (("tretej", "Stretneme sa na tretej zastávke.", "tretej", "tretèj"),
          ("dezertér", "Dezertér utiekol z armády.", "dezertér", "dezerter"))


def truth_spelling(word: str, spoken: str, want: list[bool]) -> str:
    """The word written so Supertonic says what WikiPron says."""
    sl = T.slots(word)
    s = spoken
    for k in sorted(range(len(sl)), reverse=True):
        i, base = sl[k]
        v = s[i + 1]
        if want[k]:
            s = s[:i] + L.SOFT_OF[base] + s[i + 1:]
        elif v.lower() in L.HARD_I:
            s = s[:i] + base + L.HARD_I[v.lower()] + s[i + 2:]
        elif v.lower() in "eé":
            s = s[:i] + base + ("è" if v == "e" else v) + s[i + 2:]
        else:
            s = s[:i] + base + s[i + 1:]
    return s[:1].upper() + s[1:] if word[:1].isupper() else s


def swap(text: str, old: str, new: str) -> str:
    pat = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)", re.IGNORECASE)
    return pat.sub(lambda m: new[:1].upper() + new[1:] if m.group(0)[:1].isupper() else new,
                   text, count=1)


_WIKIPRON: dict[str, str] = {}


def sounds(word: str) -> str:
    """'espeak /…/ · WikiPron /…/' for a row title, so an unknown word can still be judged."""
    import slovak
    if not _WIKIPRON:
        for line in (ROOT / "data" / "sources" / "slk_latn_broad.tsv").read_text(encoding="utf-8").splitlines():
            w, _, ipa = line.partition("\t")
            _WIKIPRON.setdefault(w.lower(), ipa.replace(" ", ""))
    es = slovak._get_backend().phonemize([word])[0].strip()
    wp = _WIKIPRON.get(word.lower())
    return f"espeak /{es}/" + (f" · WikiPron /{wp}/" if wp else "")


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def clean(sentence: str) -> str:
    """Drop quotes and brackets: Supertonic refuses „ and friends outright."""
    return re.sub(r"\s+", " ", re.sub(r"[„“”\"«»‚‘’()\[\]]", "", sentence)).strip()


def rows(top: int | None = None) -> list[dict]:
    import slovak
    from tools.sk_loop.verify_real import pick, ud_sentences
    state = L.load(L.STATE, {})
    freq = T.frequency()
    # A word already put to the ear keeps its verdict; never ask twice.
    done = L.load(L.FIXES, {"words": {}})["words"]
    held = sorted((w for w, r in state.items() if r.get("vote") == "held" and "ear" not in r
                   and w not in done and w not in MEANING_RISK),
                  key=lambda w: -freq.get(w, 0))
    sents = ud_sentences()
    out = []
    for n, w in enumerate(held):
        r = state[w]
        found = pick(sents, w)
        sentence = clean(found[0]) if found else FRAME.format(w=w)
        a = slovak.engine_fixes(slovak.soften(sentence), "supertonic")
        if not re.search(rf"(?<!\w){re.escape(r['spoken'])}(?!\w)", a, re.IGNORECASE):
            sentence = FRAME.format(w=w)
            a = slovak.engine_fixes(slovak.soften(sentence), "supertonic")
        b = swap(a, r["spoken"], truth_spelling(w, r["spoken"], r["truth"]))
        if a == b:
            continue
        out.append({"id": f"held-{n:03d}", "word": f"{w}   {sounds(w)}", "target": w, "kind": "held",
                    "a": a, "b": b, "voice": VOICE, "expect": None,
                    "spoken": r["spoken"], "truth_spelling": truth_spelling(w, r["spoken"], r["truth"])})
        if top and len(out) >= top:
            break
    for k, (w, sentence, without, with_fix) in enumerate(EXTRAS):
        base = slovak.engine_fixes(slovak.soften(sentence), "supertonic")
        for x in (without, with_fix):
            base = swap(base, x, "XQX") if re.search(rf"(?<!\w){re.escape(x)}(?!\w)", base, re.I) else base
        out.append({"id": f"extra-{k:03d}", "word": f"{w}   {sounds(w)}", "target": w, "kind": "extra",
                    "a": cap(base.replace("XQX", without)), "b": cap(base.replace("XQX", with_fix)),
                    "voice": VOICE, "expect": None, "spoken": without, "truth_spelling": with_fix})
    for k, (w, sentence, right) in enumerate(CONTROLS):
        a = slovak.engine_fixes(slovak.soften(sentence), "supertonic")
        spoken = slovak.soften(w)
        other = truth_spelling(w, spoken, [not x for x in T.truth(w)])
        b = swap(a, spoken, other)
        if right == "b":                      # the forced-wrong spelling goes to A
            a, b = b, a
        out.append({"id": f"control-{k:03d}", "word": w, "target": w, "kind": "control",
                    "a": a, "b": b, "voice": VOICE, "expect": right})
    return out


def render_all(trials: list[dict]) -> None:
    import slovak
    from tools import ab_render as AB
    OUT.mkdir(parents=True, exist_ok=True)
    AB.name_clips(trials)
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for t in trials:
        for side in ("a", "b"):
            # The text is final already. Seeding every word to itself makes
            # soften() a no-op for the whole sentence, not just for a key
            # that equals the whole text (soften caches per word).
            for w in re.findall(r"\w+", t[side]):
                slovak._cache[w] = w
            path = OUT / t[f"{side}_file"]
            if not path.exists():
                jobs.append((t[side], t["voice"], path))
    with ThreadPoolExecutor(RENDER_THREADS) as pool:
        for i, _ in enumerate(pool.map(lambda j: AB.render(*j), jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} clips", flush=True)
    AB.sweep(OUT, trials)
    (OUT / "index.html").write_text(AB.PAGE.replace("__TRIALS__", json.dumps(trials, ensure_ascii=False)),
                                    encoding="utf-8")
    (OUT / "trials.json").write_text(json.dumps(trials, ensure_ascii=False, indent=1), encoding="utf-8")


def apply() -> int:
    """Read verdicts.json (the page's rows, each with a_verdict/b_verdict "ok"/"bad")."""
    rows = json.loads((OUT / "verdicts.json").read_text(encoding="utf-8"))
    for t in rows:
        if t["kind"] == "control" and t.get(f"{t['expect']}_verdict") != "ok":
            print(f"control {t['word']} came back wrong or unmarked - nothing applied")
            return 1
    state = L.load(L.STATE, {})
    fixes = L.load(L.FIXES, {"version": 1, "engine": "supertonic", "words": {}})
    tally = {"fixed": 0, "refused": 0, "both": 0, "neither": 0, "unmarked": 0}
    for t in rows:
        if t["kind"] not in ("held", "extra"):
            continue
        a, b = t.get("a_verdict"), t.get("b_verdict")
        if not a or not b:
            tally["unmarked"] += 1
            continue
        w = t["target"]          # "word" is the title, with the sounds
        if t["kind"] == "extra":
            if b == "ok" and a == "bad":
                fixes["words"][w] = {"from": __import__("slovak").soften(w), "say": t["truth_spelling"], "source": "ear",
                                     "date": dt.date.today().isoformat()}
                tally["fixed"] += 1
            elif a == "ok" and b == "bad":
                fixes["words"].pop(w, None)
                tally["refused"] += 1
            else:
                tally["both" if a == "ok" else "neither"] += 1
            continue
        if b == "ok" and a == "bad":
            fixes["words"][w] = {"from": __import__("slovak").soften(w), "say": t["truth_spelling"], "source": "ear",
                                 "date": dt.date.today().isoformat()}
            state[w]["ear"] = "b"
            tally["fixed"] += 1
        elif a == "ok" and b == "bad":
            state[w]["ear"] = "ear_refused"
            tally["refused"] += 1
        else:
            state[w]["ear"] = "both" if a == "ok" else "neither"
            tally["both" if a == "ok" else "neither"] += 1
    L.save(L.FIXES, fixes)
    L.save(L.STATE, state)
    print(tally)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-serve", action="store_true")
    ap.add_argument("--top", type=int, default=None, help="only the N most common held words")
    ap.add_argument("--out", default=None, help="sitting folder under out/ (keeps old verdicts)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = ROOT / "out" / a.out
    if a.apply:
        return apply()
    trials = rows(a.top)
    print(f"{len(trials)} trials")
    render_all(trials)
    print(f"open http://127.0.0.1:7862/")
    if not a.no_serve:
        from tools import ab_render as AB
        AB.serve(OUT, AB.SERVE_PORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
