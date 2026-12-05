"""Many words, one new spelling each: judge them in parallel, then A/B them for the ear.

    .venv\\Scripts\\python -m tools.sk_loop.probe_ab out/sk-loop/tries-tick.json
    .venv\\Scripts\\python -m tools.sk_loop.probe_ab out/sk-loop/tries-tick.json --apply

The tries file is {word: [spelling, ...]}. Each word gets a real UD sentence
(or a loop frame). A is the sentence as the app says it now, B the same with
the new spelling. Before the page is built, every spelling is rendered in
that sentence and one loop frame on F1 and M1 through `pipe.run` (the GPU
renders while two judges score), and the judge's softest t/d/n slot is
averaged: the margin to the line, below 0 = hard, lower = harder.

Words the file marks as whole-word respellings ("whole": [...]) always get a
row; the others only when B is at least GAIN nats harder than A, since a
spelling the judge cannot tell apart is not worth the ear's time.

`--apply`: B right and A wrong -> a fix (source "ear").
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

from tools.sk_loop import ear_sitting as E  # noqa: E402
from tools.sk_loop import judge as J  # noqa: E402
from tools.sk_loop import loop as L  # noqa: E402
from tools.sk_loop import pipe  # noqa: E402

GAIN = 1.0          # --gain overrides: how many nats harder B must be than A


def context(words: list[str]) -> dict[str, tuple[str, str]]:
    """{word: (sentence with XQX where the word goes, the app's spelling of it)}."""
    import slovak
    from tools.sk_loop.verify_real import pick, ud_sentences
    sents = ud_sentences()
    out = {}
    for w in words:
        spoken = slovak.engine_fixes(slovak.soften(w), "supertonic")
        for s in pick(sents, w)[:1] + [E.FRAME.format(w=w)]:
            a = slovak.engine_fixes(slovak.soften(E.clean(s)), "supertonic")
            if re.search(rf"(?<!\w){re.escape(spoken)}(?!\w)", a, re.IGNORECASE):
                out[w] = (E.swap(a, spoken, "XQX"), spoken)
                break
    return out


def judge_all(tries: dict[str, list[str]], ctx: dict) -> dict[tuple[str, str], float]:
    """{(word, spelling): mean margin of the softest t/d/n slot, minus its line}."""
    import slovak
    ear = L.Ear(["F1", "M1"], threads=4, judges=2)
    frame = E.cap(L.FRAMES[0].format(a="XQX", b="XQX", c="XQX"))
    plan, jobs = {}, []
    for w, spells in tries.items():
        if w not in ctx:
            continue
        for s in [ctx[w][1]] + spells:
            for fi, base in enumerate((E.cap(ctx[w][0]), frame)):
                text = E.cap(base.replace("XQX", s))
                ref = E.cap(base.replace("XQX", w))
                for x in re.findall(r"\w+", text):
                    slovak._cache[x] = x
                groups = J.phones(ref)
                wis = [i for i, x in enumerate(J.words(ref)) if x.lower() == w.lower()]
                plan[(w, s, fi)] = (groups, wis)
                jobs += [((w, s, fi), text, v) for v in ear.voices]

    def consume(n, key, syn):
        groups, wis = plan[key]
        judge = ear.judges[n]
        lp = judge.logprobs(syn.wav, syn.sample_rate)
        ps = [p for p in J.positions(groups) if p.word in wis and p.base in "tdn"]
        return max(judge.margin(lp, groups, p) - ear.th[p.base] for p in ps) if ps else None

    res = pipe.run(jobs, lambda text, v: ear.eng.synthesize(text, v, "sk"), consume, consumers=2)
    acc: dict = {}
    for (w, s, _fi), got in res.items():
        acc.setdefault((w, s), []).extend(g for g in got if g is not None)
    return {k: round(sum(v) / len(v), 2) for k, v in acc.items() if v}


def render(out: Path, rows: list[dict]) -> None:
    import slovak
    from concurrent.futures import ThreadPoolExecutor
    from tools import ab_render as AB
    AB.name_clips(rows)
    jobs = []
    for t in rows:
        for side in ("a", "b"):
            for x in re.findall(r"\w+", t[side]):
                slovak._cache[x] = x
            if not (out / t[f"{side}_file"]).exists():
                jobs.append((t[side], t["voice"], out / t[f"{side}_file"]))
    with ThreadPoolExecutor(E.RENDER_THREADS) as pool:
        for i, _ in enumerate(pool.map(lambda j: AB.render(*j), jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} clips", flush=True)
    AB.sweep(out, rows)
    (out / "index.html").write_text(AB.PAGE.replace("__TRIALS__", json.dumps(rows, ensure_ascii=False)),
                                    encoding="utf-8")
    (out / "trials.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tries")
    ap.add_argument("--out", default="sk-ab-probe-ab")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--gain", type=float, default=GAIN,
                    help="row only when B is this many nats harder than A (negative: 'about as hard')")
    a = ap.parse_args()
    out = ROOT / "out" / a.out
    if a.apply:
        return apply(out)
    data = json.loads(Path(a.tries).read_text(encoding="utf-8"))
    whole = set(data.pop("whole", []))
    ctx = context(list(data))
    scores = judge_all(data, ctx)
    rows = []
    for w, spells in data.items():
        if w not in ctx:
            print(f"{w:20s} no sentence keeps the word - skipped", flush=True)
            continue
        base, spoken = ctx[w]
        ja = scores.get((w, spoken))
        for s in spells:
            jb = scores.get((w, s))
            gain = (ja - jb) if ja is not None and jb is not None else None
            keep = w in whole or (gain is not None and gain >= a.gain)
            print(f"{w:20s} {s:20s} A {ja}  B {jb}  {'row' if keep else '-'}", flush=True)
            if not keep:
                continue
            title = f"{w}: A {spoken} / B {s}"
            if ja is not None and jb is not None:
                title += f"  (judge A {ja:+.1f} / B {jb:+.1f}, lower = harder)"
            title += f"   {E.sounds(w)}"
            rows.append({"id": f"pab-{len(rows):03d}", "word": title, "target": w, "kind": "probe",
                         "a": E.cap(base.replace("XQX", spoken)), "b": E.cap(base.replace("XQX", s)),
                         "voice": E.VOICE, "expect": None, "plain": w, "spoken": spoken,
                         "spelling": s, "judge_a": ja, "judge_b": jb})
    for k, (w, sentence, right) in enumerate(E.CONTROLS):   # same two controls as the sittings
        import slovak
        ca = slovak.engine_fixes(slovak.soften(sentence), "supertonic")
        sp = slovak.soften(w)
        cb = E.swap(ca, sp, E.truth_spelling(w, sp, [not x for x in E.T.truth(w)]))
        if right == "b":
            ca, cb = cb, ca
        rows.append({"id": f"control-{k:03d}", "word": w, "target": w, "kind": "control",
                     "a": ca, "b": cb, "voice": E.VOICE, "expect": right})
    print(f"{len(rows)} rows", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    render(out, rows)
    from tools import ab_render as AB
    print("open http://127.0.0.1:7862/", flush=True)
    AB.serve(out, AB.SERVE_PORT)
    return 0


def apply(out: Path) -> int:
    rows = json.loads((out / "verdicts.json").read_text(encoding="utf-8"))
    for t in rows:
        if t["kind"] == "control" and t.get(f"{t['expect']}_verdict") != "ok":
            print(f"control {t['word']} came back wrong or unmarked - nothing applied")
            return 1
    fixes = L.load(L.FIXES, {"version": 1, "engine": "supertonic", "words": {}})
    tally = {"fixed": 0, "refused": 0, "both": 0, "neither": 0, "unmarked": 0}
    for t in rows:
        if t["kind"] != "probe":
            continue
        a, b = t.get("a_verdict"), t.get("b_verdict")
        if not a or not b:
            tally["unmarked"] += 1
        elif b == "ok" and a == "bad":
            # "spoken" may already carry an older fix; engine_fixes matches soften()'s output
            import slovak
            fixes["words"][t["plain"]] = {"from": slovak.soften(t["plain"]), "say": t["spelling"], "source": "ear",
                                          "judge": [t["judge_a"], t["judge_b"]],
                                          "date": dt.date.today().isoformat()}
            tally["fixed"] += 1
        else:
            tally["refused" if a == "ok" and b == "bad" else ("both" if a == "ok" else "neither")] += 1
    L.save(L.FIXES, fixes)
    print(tally)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
