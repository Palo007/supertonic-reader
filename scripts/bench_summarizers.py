"""Compare local summarizer models on real texts, with numbers instead of vibes.

Every model claim in `docs/local-summarization-investigation.md` came from this
harness. Re-run it whenever a new small model shows up, instead of reading
another leaderboard.

    .venv/Scripts/python.exe scripts/bench_summarizers.py \
        --texts tests/fixtures/summarize --models qwen3:1.7b,hf.co/openbmb/MiniCPM5-2B-GGUF

What it measures, per model, averaged over every text:

    wall      seconds end to end
    words     length of the summary (the prompt asks for under 100)
    copy%     share of the summary's 8-word runs found verbatim in the source.
              High means it is selecting sentences, not summarizing. This is
              the number that exposed granite4:350m reproducing a 10 KB source.
    traps     inversions caught by the per-text trap file (see below)

A trap file sits next to each text as `<name>.traps.json`:

    {"must_match": ["\\\\b(held|maintained|kept)\\\\b"],
     "must_not_match": ["\\\\b(lowered|raised|cut)\\\\b[^.]{0,40}rate"]}

Traps are the point. Every model tested here produced fluent, plausible,
confident text; the only ones that failed did so by inverting a fact, and
reading the output never caught it. Write the traps for the facts a wrong
summary would get backwards.

Needs a server on 127.0.0.1:11434 (Ollama) or :8099 (llama-server, --openai).
Nothing here writes to pronunciation.json, clipboard.json or history.jsonl.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from summarize_nim import build_prompt  # noqa: E402  the app's own prompt, not a new one


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def copy_rate(summary: str, source: str, n: int = 8) -> float:
    """Share of the summary's n-word runs that appear verbatim in the source."""
    out, src = _words(summary), _words(source)
    if len(out) < n:
        return 0.0
    seen = {tuple(src[i:i + n]) for i in range(len(src) - n + 1)}
    runs = [tuple(out[i:i + n]) for i in range(len(out) - n + 1)]
    return 100.0 * sum(r in seen for r in runs) / len(runs)


def summarize(model, text, lang, port, openai, sentences, timeout=1800):
    prompt = build_prompt(lang, sentences) + "\n\n<source_text>\n" + text + "\n</source_text>"
    if openai:
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.3,
                "max_tokens": 400, "stream": False, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        pick = lambda d: d["choices"][0]["message"]["content"]
    else:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "stream": False, "think": False,
                "options": {"temperature": 0.3, "num_predict": 400,
                            "num_ctx": 8192, "num_thread": 16}}
        url = f"http://127.0.0.1:{port}/api/chat"
        pick = lambda d: d["message"]["content"]
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return time.time() - started, pick(data).strip()


def load_cases(folder: Path):
    cases = []
    for txt in sorted(folder.glob("*.txt")):
        traps = txt.with_suffix(".traps.json")
        spec = json.loads(traps.read_text("utf-8")) if traps.exists() else {}
        cases.append({
            "name": txt.stem,
            "text": txt.read_text("utf-8"),
            "lang": spec.get("lang", "en"),
            "must": [re.compile(p, re.I) for p in spec.get("must_match", [])],
            "must_not": [re.compile(p, re.I) for p in spec.get("must_not_match", [])],
        })
    return cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True, help="folder of .txt files (+ optional .traps.json)")
    ap.add_argument("--models", required=True, help="comma-separated model names")
    ap.add_argument("--runs", type=int, default=3, help="runs per text (default 3)")
    ap.add_argument("--sentences", type=int, default=4)
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--openai", action="store_true", help="talk to llama-server, not Ollama")
    ap.add_argument("--show", action="store_true", help="print one sample summary per model")
    args = ap.parse_args()

    cases = load_cases(Path(args.texts))
    if not cases:
        print("no .txt files in", args.texts)
        return 1
    print(f"{len(cases)} text(s), {args.runs} run(s) each\n")
    print("%-40s %6s %6s %7s %9s  %s" % ("model", "wall", "words", "copy%", "traps", "failures"))

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        walls, lengths, copies, failures = [], [], [], []
        passed = total = 0
        sample = ""
        for case in cases:
            for _ in range(args.runs):
                try:
                    wall, out = summarize(model, case["text"], case["lang"],
                                          args.port, args.openai, args.sentences)
                except Exception as exc:  # a model that errors is a result too
                    failures.append(f"{case['name']}:ERROR {exc}"[:48])
                    continue
                walls.append(wall)
                lengths.append(len(out.split()))
                copies.append(copy_rate(out, case["text"]))
                sample = sample or out
                total += 1
                ok = True
                for rx in case["must"]:
                    if not rx.search(out):
                        failures.append(f"{case['name']}:missing /{rx.pattern[:20]}/")
                        ok = False
                for rx in case["must_not"]:
                    hit = rx.search(out)
                    if hit:
                        failures.append(f"{case['name']}:'{hit.group(0)[:26]}'")
                        ok = False
                passed += ok
        n = max(len(walls), 1)
        print("%-40s %5.0fs %6.0f %6.1f%% %6d/%-3d %s" % (
            model[:40], sum(walls) / n, sum(lengths) / n, sum(copies) / n,
            passed, total, "; ".join(dict.fromkeys(failures))[:70] or "clean"))
        if args.show and sample:
            print("    " + sample[:300].replace("\n", " ") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
