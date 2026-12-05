"""Listen, judge, fix, listen again - Slovak hard/soft for Supertonic.

    .venv\\Scripts\\python -m tools.sk_loop.loop --limit 300          # listen + fix
    .venv\\Scripts\\python -m tools.sk_loop.loop --limit 300 --no-fix # listen only

For every word with a known truth (`truth.py`) the loop

1. says it the way the app would (`slovak.soften`, then this engine's fix
   file) inside two carrier sentences, in two voices - three words per
   sentence, so one render judges three words;
2. asks the judge (`judge.py`) whether each t/d/n slot came out soft or hard,
   against the per-consonant line `calibrate.py` measured;
3. for a word the voice gets wrong, tries other spellings of the wrong
   slots, re-renders, re-judges, and keeps the best one only if it is right
   in at least `ACCEPT` of the renders and better than what the app says now;
4. writes kept spellings to `data/sk_fixes.supertonic.json`, which
   `slovak.engine_fixes()` applies after `soften()`.

Never touches pronunciation.json (the user's Dictionary) or sk_hard_words.json.
State lives in out/sk-loop/state.json, so a killed run continues where it
stopped. l/ľ is not judged: calibration showed the judge cannot hear it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import judge as J  # noqa: E402
from tools.sk_loop import truth as T  # noqa: E402

STATE = ROOT / "out" / "sk-loop" / "state.json"
FIXES = ROOT / "data" / "sk_fixes.supertonic.json"
# The same word can come out right in one sentence and wrong in the next, so
# every word is heard in four: in the middle, first, last, and after small words.
FRAMES = ("Čítam slová {a}, {b} a {c} pomaly.",
          "{a}, {b}, {c}, to sú slová.",
          "Na konci vety stoja slová {a}, {b} a {c}.",
          "Povedal som to: {a}, potom {b} a nakoniec {c}.")


def slot_index(frame: str) -> list[int]:
    """Word index of {a}, {b}, {c} in the frame."""
    ws = [w.lower() for w in J.words(frame.format(a="xqa", b="xqb", c="xqc"))]
    return [ws.index(k) for k in ("xqa", "xqb", "xqc")]
ACCEPT = 0.75
SOFT_OF = {"t": "ť", "d": "ď", "n": "ň"}
# Ways to ask for a HARD consonant before a vowel. Before i/í Slovak spelling
# has y/ý; before e it has nothing, so the loop lets the judge try a few.
HARD_I = {"i": "y", "í": "ý"}
HARD_E_TRIES = ("{c}e", "{c}è", "{c}h{v}")   # ë measured SOFT (piatëj +1.4..+3.0)


def spoken_form(word: str) -> str:
    import slovak
    return slovak.engine_fixes(slovak.soften(word), "supertonic")


def spellings(word: str, spoken: str, want: list[bool], wrong: list[int]) -> list[str]:
    """Other ways to write `spoken` that ask for `want` at the wrong slots."""
    sl = T.slots(word)
    options = [spoken]
    for k in sorted(wrong, reverse=True):   # right to left keeps indices valid
        i, base = sl[k]
        nxt = []
        for s in options:
            v = s[i + 1]
            if want[k]:
                nxt.append(s[:i] + SOFT_OF[base] + s[i + 1:])
            elif v.lower() in HARD_I:
                nxt.append(s[:i] + base + HARD_I[v.lower()] + s[i + 2:])
            elif v.lower() in "yý":
                nxt.append(s)                # already the hardest spelling there is
            else:
                for pat in HARD_E_TRIES:
                    nxt.append(s[:i] + pat.format(c=base, v=v) + s[i + 2:])
        options = nxt
    out = []
    for s in options:
        if s[:1].isupper() != word[:1].isupper():
            s = s[:1].upper() + s[1:] if word[:1].isupper() else s[:1].lower() + s[1:]
        if s != spoken and s not in out:
            out.append(s)
    return out[:6]


class Ear:
    def __init__(self, voices: list[str], threads: int | None = 4, judges: int = 2):
        from engines.supertonic import SupertonicEngine
        # One judge per consumer thread: a shared session serialises on its lock.
        self.judges = [J.Judge(threads=threads) for _ in range(max(1, judges))]
        self.judge = self.judges[0]
        self.eng = SupertonicEngine()
        self.voices = voices
        self.th = J.thresholds()
        if not all(b in self.th for b in "tdn"):
            raise SystemExit("no calibration - run tools.sk_loop.calibrate first")
        self.renders = 0

    def listen(self, items: list[tuple[str, str]]) -> dict[str, list[tuple[int, list[bool]]]]:
        """{spelling: [(frame, soft? per slot)] per render} for up to three (word, spelling).

        Renders go through `pipe.run`, so the GPU speaks the next sentence
        while the CPU judges this one.
        """
        from tools.sk_loop import pipe
        heard = {s: [] for _, s in items}
        pad = items + [items[-1]] * (3 - len(items))
        plan = {}
        jobs = []
        for fi, frame in enumerate(FRAMES):
            text = frame.format(a=pad[0][1], b=pad[1][1], c=pad[2][1])
            text = text[0].upper() + text[1:]
            plan[fi] = (J.words(text), J.phones(text), slot_index(frame))
            jobs += [(fi, text, v) for v in self.voices]

        def consume(n, fi, syn):
            ws, groups, idx = plan[fi]
            judge = self.judges[n]
            lp = judge.logprobs(syn.wav, syn.sample_rate)
            got = []
            for (word, spelled), wi in zip(pad[:3], idx):
                if wi >= len(ws) or ws[wi].lower() != spelled.lower():
                    continue
                ps = [p for p in J.positions(groups) if p.word == wi and p.base in "tdn"]
                if len(ps) != len(T.slots(word)):
                    continue
                got.append((spelled, [judge.margin(lp, groups, p) > self.th[p.base] for p in ps]))
            return got

        results = pipe.run(jobs, lambda text, v: self.eng.synthesize(text, v, "sk"),
                           consume, consumers=len(self.judges))
        for fi, per_render in results.items():
            for got in per_render:
                self.renders += 1
                for spelled, verdict in got:
                    heard[spelled].append((fi, verdict))
        return heard   # a padded duplicate simply counts as extra renders


def score(renders: list[tuple[int, list[bool]]], want: list[bool]) -> tuple[float, list[float], float]:
    """Share of renders fully right, per-slot share heard soft, and the worst frame's share."""
    if not renders:
        return 0.0, [], 0.0
    full = sum(r == want for _, r in renders) / len(renders)
    per = [sum(r[k] for _, r in renders) / len(renders) for k in range(len(want))]
    frames = {}
    for fi, r in renders:
        frames.setdefault(fi, []).append(r == want)
    worst = min(sum(v) / len(v) for v in frames.values())
    return full, per, worst


def good(full: float, worst: float) -> bool:
    """Right often enough, and no sentence frame where it is always wrong."""
    return full >= ACCEPT and worst > 0


def load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def shard_paths(k: int) -> tuple[Path, Path]:
    return STATE.with_name(f"state.shard{k}.json"), STATE.with_name(f"fixes.shard{k}.json")


def merge() -> None:
    """Fold every shard's state and fixes into the one state and fix file, then drop the shards.

    Shards write only their own files, so parallel runs never race on one
    JSON file; this is the single place that writes the shared ones.
    """
    state = load(STATE, {})
    fixes = load(FIXES, {"version": 1, "engine": "supertonic",
                         "note": "written by tools/sk_loop/loop.py - do not hand-edit",
                         "words": {}})
    shards = sorted(STATE.parent.glob("state.shard*.json"))
    for sp in shards:
        state.update(load(sp, {}))
        fp = sp.with_name(sp.name.replace("state.", "fixes."))
        fixes["words"].update(load(fp, {"words": {}})["words"])
    save(STATE, state)
    save(FIXES, fixes)
    for sp in shards:
        sp.unlink()
        sp.with_name(sp.name.replace("state.", "fixes.")).unlink(missing_ok=True)
    print(f"merged {len(shards)} shard(s): {len(state)} words, {len(fixes['words'])} fixes")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="take every Nth word starting at K; writes its own state/fix files")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per judge")
    ap.add_argument("--judges", type=int, default=2,
                    help="judge threads that overlap with rendering (measured best: 2 x 4 threads, 1.8x)")
    ap.add_argument("--merge", action="store_true", help="fold shard files into the main ones and stop")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--voices", nargs="+", default=["F1", "M1"])
    ap.add_argument("--no-fix", action="store_true")
    ap.add_argument("--try-held", action="store_true",
                    help="also search spellings for words whose sources disagree (kept as 'held', never applied)")
    ap.add_argument("--recheck", action="store_true", help="listen again to words already done")
    a = ap.parse_args()
    if a.merge:
        merge()
        return 0

    state_path, fixes_path = STATE, FIXES
    done = set(load(STATE, {}))
    k = n_shards = None
    if a.shard:
        k, n_shards = (int(x) for x in a.shard.split("/"))
        state_path, fixes_path = shard_paths(k)
        for sp in STATE.parent.glob("state.shard*.json"):
            done |= set(load(sp, {}))
    state = load(state_path, {})
    fixes = load(fixes_path, {"version": 1, "engine": "supertonic",
                              "note": "written by tools/sk_loop/loop.py - do not hand-edit",
                              "words": {}})
    words = [w for w in T.candidates(a.limit) if a.recheck or w not in done]
    if a.shard:
        words = words[k::n_shards]
    print(f"{len(words)} words to listen to", flush=True)
    ear = Ear(a.voices, a.threads, a.judges)
    t0 = time.time()

    for n in range(0, len(words), 3):
        batch = words[n:n + 3]
        items = [(w, spoken_form(w)) for w in batch]
        heard = ear.listen(items)
        for w, s in items:
            want = T.truth(w)
            full, per, worst = score(heard[s], want)
            row = {"spoken": s, "truth": want, "right": round(full, 2), "worst_frame": round(worst, 2),
                   "soft_share": [round(x, 2) for x in per], "renders": len(heard[s]),
                   "text_wrong": [s[i] in "ťďň" for i, _ in T.slots(w)] != want}
            if heard[s] and not good(full, worst) and not a.no_fix and T.vote(w, s, want) == "held" \
                    and not a.try_held:
                row["vote"] = "held"             # sources disagree: do not even try
            elif heard[s] and not good(full, worst) and not a.no_fix:
                wrong = [k for k, x in enumerate(per) if (x >= 0.5) != want[k]] or list(range(len(want)))
                tries = spellings(w, s, want, wrong)
                results = {}
                for m in range(0, len(tries), 3):
                    chunk = [(w, t) for t in tries[m:m + 3]]
                    got = ear.listen(chunk)
                    for _, t in chunk:
                        f, _, wf = score(got[t], want)
                        results[t] = f if wf >= 0.5 else 0.0   # must work in every frame
                row["tried"] = {t: round(x, 2) for t, x in results.items()}
                best = max(results, key=results.get) if results else None
                row["vote"] = T.vote(w, s, want)
                if best and results[best] >= ACCEPT and results[best] > full \
                        and row["vote"] == "held":
                    row["held"] = best           # proven to work, not proven right
                elif best and results[best] >= ACCEPT and results[best] > full:
                    fixes["words"][w] = {"from": s, "say": best, "before": round(full, 2),
                                         "after": round(results[best], 2),
                                         "date": dt.date.today().isoformat()}
                    row["fixed"] = best
                    save(fixes_path, fixes)
            state[w] = row
        save(state_path, state)
        done = min(n + 3, len(words))
        rate = (time.time() - t0) / done
        print(f"{done}/{len(words)}  {rate:4.1f}s/word  renders={ear.renders}  "
              + "  ".join(f"{w}:{state[w]['right']}" + (f"->{state[w]['fixed']}" if 'fixed' in state[w] else "")
                          for w in batch), flush=True)

    judged = [r for r in state.values() if r["renders"]]
    ok = sum(good(r["right"], r.get("worst_frame", 1.0)) for r in judged)
    held = sum(r.get("vote") == "held" for r in judged)
    print(f"\nright as the app says it now: {ok}/{len(judged)}; fixes kept: {len(fixes['words'])}; "
          f"held for the ear: {held}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
