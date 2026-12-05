"""The held words, with espeak as the target: find a spelling Supertonic says the espeak way.

    .venv\\Scripts\\python -m tools.sk_loop.espeak_pass --workers 2     # all held words, 2 shards
    .venv\\Scripts\\python -m tools.sk_loop.espeak_pass --report        # merge the shards, print the result

A held word is one where WikiPron and the app disagree and no ear has
decided yet. Here the target is espeak's own sound for the word (what the
app means to say); WikiPron is recorded beside it, never used as the target.

Per word:
  1. The app's spelling is heard in the four loop frames on F1 and M1, three
     words per sentence. Each t/d/n slot is judged hard/soft against espeak,
     and the whole word gets a closeness score: log P(espeak's phones for the
     sentence | audio), which also drops when a vowel or a letter comes out wrong.
  2. If a slot misses, spellings are tried: the loop's own (y, e/è, h+vowel),
     é, h+y, v->f before a hard t (vtedy -> ftedy), and a "sound spelling"
     written letter by letter from espeak's phones (melbourne -> melbourn).
  3. A spelling wins when it is right in >= 75 % of renders, never always
     wrong in a frame, and beats the app's spelling; ties go to closeness.

Nothing is applied: the rule is two sources or the ear. Winners go to
out/sk-loop/espeak-pass.json for an ear page (`--page`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.sk_loop import ear_sitting as E  # noqa: E402
from tools.sk_loop import judge as J  # noqa: E402
from tools.sk_loop import loop as L  # noqa: E402
from tools.sk_loop import pipe  # noqa: E402
from tools.sk_loop import truth as T  # noqa: E402

OUT = ROOT / "out" / "sk-loop"
RESULT = OUT / "espeak-pass.json"
MAX_TRIES = 9

# espeak phone -> Slovak letters, longest first. Hard t/d/n before i/e are
# handled after the map, where the next letter is known.
_IPA = [("tʃ", "č"), ("dʒ", "dž"), ("ts", "c"), ("dz", "dz"), ("tʲ", "ť"), ("dʲ", "ď"), ("nʲ", "ň"),
        ("lʲ", "ľ"), ("ʃ", "š"), ("ʒ", "ž"), ("x", "ch"), ("ɲ", "ň"), ("ʎ", "ľ"), ("c", "ť"), ("ɟ", "ď"),
        ("ɦ", "h"), ("ɛ", "e"), ("ɔ", "o"), ("ʊ", "u"), ("ɪ", "i"), ("ŋ", "n"), ("ɡ", "g"), ("æ", "ä"),
        ("ə", "e"), ("w", "u"), ("ɾ", "r"), ("ʋ", "v"), ("oʊ", "ou"), ("aʊ", "au"), ("eɪ", "ej")]
_LONG = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú", "y": "ý", "r": "ŕ", "l": "ĺ"}


def sound_spelling(word: str) -> str | None:
    """The word written back from espeak's phones, hard t/d/n marked (ty, tè)."""
    import slovak
    ph = slovak._get_backend().phonemize([word])[0].strip().replace("ˈ", "").replace("ˌ", "")
    out, i = "", 0
    while i < len(ph):
        for a, b in sorted(_IPA, key=lambda x: -len(x[0])):
            if ph.startswith(a, i):
                out += b
                i += len(a)
                break
        else:
            ch = ph[i]
            if ch == "ː" and out and out[-1] in _LONG:
                out = out[:-1] + _LONG[out[-1]]
            elif ch.isalpha():
                out += ch
            i += 1
    # A hard t/d/n written plain before i/e would be softened again: mark it.
    hard_next = {"i": "y", "í": "ý", "e": "è"}
    res, k = "", 0
    while k < len(out):
        ch, nxt = out[k], out[k + 1] if k + 1 < len(out) else ""
        if ch in "tdn" and nxt in hard_next:
            res += ch + hard_next[nxt]
            k += 2
        else:
            res += ch
            k += 1
    return res if res and res != word.lower() else None


def creative(word: str, spoken: str, want: list[bool], wrong: list[int]) -> list[str]:
    tries = L.spellings(word, spoken, want, wrong)
    sl = T.slots(word)
    for k in wrong:
        i, base = sl[k]
        v = spoken[i + 1]
        if want[k]:
            continue
        if v.lower() == "e":
            tries.append(spoken[:i] + base + "é" + spoken[i + 2:])
        if v.lower() in "ií":
            tries.append(spoken[:i] + base + "h" + ("y" if v.lower() == "i" else "ý") + spoken[i + 2:])
        if base == "t" and i > 0 and spoken[i - 1].lower() == "v":
            f = "F" if spoken[i - 1] == "V" else "f"
            tries.append(spoken[:i - 1] + f + spoken[i:])
    s = sound_spelling(word)
    if s:
        tries.append(E.cap(s) if word[:1].isupper() else s)
    out = []
    for t in tries:
        if t != spoken and t not in out:
            out.append(t)
    return out[:MAX_TRIES]


class Ear:
    """Judges t/d/n slots against espeak and scores whole-word closeness, three words a sentence."""

    def __init__(self, threads: int, judges: int):
        from engines.supertonic import SupertonicEngine
        self.judges = [J.Judge(threads=threads) for _ in range(judges)]
        self.eng = SupertonicEngine()
        self.th = J.thresholds()
        self.voices = ["F1", "M1"]
        self.renders = 0

    def listen(self, items: list[tuple[str, str]]) -> dict[str, list[tuple[int, list[bool], float]]]:
        """{spelling: [(frame, soft per slot, closeness)]} for up to three (word, spelling)."""
        import re
        import slovak
        pad = items + [items[-1]] * (3 - len(items))
        plan, jobs = {}, []
        for fi, frame in enumerate(L.FRAMES):
            text = E.cap(frame.format(a=pad[0][1], b=pad[1][1], c=pad[2][1]))
            ref = E.cap(frame.format(a=pad[0][0], b=pad[1][0], c=pad[2][0]))   # espeak's own words
            for x in re.findall(r"\w+", text):
                slovak._cache[x] = x
            groups = J.phones(ref)
            flat = [p for g in groups for p in g]
            plan[fi] = (groups, flat, L.slot_index(frame))
            jobs += [(fi, text, v) for v in self.voices]

        def consume(n, fi, syn):
            groups, flat, idx = plan[fi]
            judge = self.judges[n]
            lp = judge.logprobs(syn.wav, syn.sample_rate)
            close = judge.ctc(lp, judge.ids(flat)) / max(1, lp.shape[0])
            got = []
            for (word, spelled), wi in zip(pad[:3], idx):
                ps = [p for p in J.positions(groups) if p.word == wi and p.base in "tdn"]
                if len(ps) != len(T.slots(word)):
                    continue
                got.append((spelled, [judge.margin(lp, groups, p) > self.th[p.base] for p in ps], close))
            return got

        heard = {s: [] for _, s in items}
        res = pipe.run(jobs, lambda text, v: self.eng.synthesize(text, v, "sk"), consume,
                       consumers=len(self.judges))
        for fi, per in res.items():
            for got in per:
                self.renders += 1
                seen = set()
                for spelled, verdict, close in got:
                    if spelled in seen:          # a padded duplicate: count once per render
                        continue
                    seen.add(spelled)
                    heard[spelled].append((fi, verdict, close))
        return heard


def target(word: str) -> list[bool] | None:
    """espeak's soft/hard per slot for the word said on its own."""
    groups = J.phones(word)
    ps = [p for p in J.positions(groups) if p.word == 0 and p.base in "tdn"]
    return [p.espeak_soft for p in ps] if len(ps) == len(T.slots(word)) else None


def rate(renders, want):
    full, per, worst = L.score([(f, v) for f, v, _ in renders], want)
    close = sum(c for _, _, c in renders) / len(renders) if renders else float("-inf")
    return full, per, worst, close


def held_words() -> list[str]:
    state = L.load(L.STATE, {})
    fixes = L.load(L.FIXES, {"words": {}})["words"]
    freq = T.frequency()
    ws = [w for w, r in state.items() if r.get("vote") == "held" and "ear" not in r
          and w not in fixes and w not in E.MEANING_RISK]
    return sorted(ws, key=lambda w: -freq.get(w, 0))


def worker(k: int, n: int, threads: int, judges: int) -> int:
    path = OUT / f"espeak-pass.shard{k}.json"
    done = L.load(path, {})
    words = [w for w in held_words()[k::n] if w not in done]
    print(f"{len(words)} words", flush=True)
    ear = Ear(threads, judges)
    t0 = time.time()
    todo = [(w, L.spoken_form(w), target(w)) for w in words]
    for w, _, want in todo:
        if want is None:
            done[w] = {"status": "no_target"}
    todo = [x for x in todo if x[2] is not None]
    for m in range(0, len(todo), 3):
        batch = todo[m:m + 3]
        heard = ear.listen([(w, s) for w, s, _ in batch])
        for w, s, want in batch:
            full, per, worst, close = rate(heard[s], want)
            row = {"spoken": s, "espeak": want, "wikipron": T.truth(w), "sounds": E.sounds(w),
                   "right": round(full, 2), "worst_frame": round(worst, 2), "close": round(close, 3)}
            if L.good(full, worst):
                row["status"] = "espeak_ok"      # Supertonic already says it the espeak way
            else:
                wrong = [i for i, x in enumerate(per) if (x >= 0.5) != want[i]] or list(range(len(want)))
                tries = creative(w, s, want, wrong)
                results = {}
                for q in range(0, len(tries), 3):
                    chunk = [(w, t) for t in tries[q:q + 3]]
                    got = ear.listen(chunk)
                    for _, t in chunk:
                        f, _, wf, c = rate(got[t], want)
                        results[t] = {"right": round(f, 2), "worst_frame": round(wf, 2),
                                      "close": round(c, 3)}
                row["tried"] = results
                ok = [t for t, r in results.items()
                      if r["right"] >= L.ACCEPT and r["worst_frame"] >= 0.5 and r["right"] > full]
                if ok:
                    best = max(ok, key=lambda t: (results[t]["right"], results[t]["close"]))
                    row.update(status="found", best=best)
                else:
                    row["status"] = "none"
            done[w] = row
        L.save(path, done)
        n_done = min(m + 3, len(todo))
        print(f"{n_done}/{len(todo)}  {(time.time() - t0) / n_done:4.1f}s/word  renders={ear.renders}  "
              + "  ".join(f"{w}:{done[w]['status']}" + (f"->{done[w]['best']}" if "best" in done[w] else "")
                          for w, _, _ in batch), flush=True)
    return 0


def report() -> int:
    merged = L.load(RESULT, {})
    for p in sorted(OUT.glob("espeak-pass.shard*.json")):
        merged.update(L.load(p, {}))
    L.save(RESULT, merged)
    from collections import Counter
    c = Counter(r["status"] for r in merged.values())
    print(f"{len(merged)} words: {dict(c)}")
    agree = sum(1 for r in merged.values() if r.get("espeak") is not None and r["espeak"] == r.get("wikipron"))
    print(f"espeak and WikiPron agree on {agree}")
    for w, r in merged.items():
        if r["status"] == "found":
            print(f"  {w:18s} {r['spoken']:18s} -> {r['best']:18s} "
                  f"{r['right']:.0%} -> {r['tried'][r['best']]['right']:.0%}   {r['sounds']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--judges", type=int, default=2)
    ap.add_argument("--shard", default=None, metavar="K/N")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    threads = a.threads or max(1, (os.cpu_count() or 8) // (a.workers * a.judges))
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        return worker(k, n, threads, a.judges)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    procs = []
    for k in range(a.workers):
        log = open(OUT / f"espeak-pass.worker{k}.log", "w", encoding="utf-8")
        procs.append((subprocess.Popen(
            [sys.executable, "-u", "-m", "tools.sk_loop.espeak_pass", "--shard", f"{k}/{a.workers}",
             "--threads", str(threads), "--judges", str(a.judges)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(20)
    codes = [p.wait() for p, _ in procs]
    for _, log in procs:
        log.close()
    print("workers finished:", codes, flush=True)
    return report() if not any(codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
