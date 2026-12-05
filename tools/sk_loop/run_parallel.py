"""The whole loop in one command, with several workers side by side.

    .venv\\Scripts\\python -m tools.sk_loop.run_parallel --limit 3686            # 2 workers x 2 judges x 4 threads

Inside a worker, `pipe.run` already overlaps GPU speech with CPU judging:
2 judges x 4 threads took a render from 1.37 s to 0.75 s (measured). More
workers add a second GPU stream; keep workers x judges x threads <= 16.
Each worker takes every Nth word and writes its own shard files;
when all are done the shards are merged and the checks and report run.

A killed run is safe to start again: shards resume, and merged words are skipped.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def run(*args: str) -> int:
    return subprocess.call([PY, "-u", "-m", *args], cwd=ROOT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3686)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--judges", type=int, default=2, help="judge threads per worker")
    a = ap.parse_args()

    threads = max(1, (os.cpu_count() or 8) // (a.workers * a.judges))
    logs = ROOT / "out" / "sk-loop"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    procs = []
    for k in range(a.workers):
        log = open(logs / f"worker{k}.log", "w", encoding="utf-8")
        procs.append((subprocess.Popen(
            [PY, "-u", "-m", "tools.sk_loop.loop", "--limit", str(a.limit),
             "--shard", f"{k}/{a.workers}", "--threads", str(threads),
             "--judges", str(a.judges)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(20)       # let each load its models before the next starts
    print(f"{a.workers} workers x {a.judges} judges x {threads} threads; "
          f"progress in out/sk-loop/worker*.log", flush=True)
    codes = [p.wait() for p, _ in procs]
    for _, log in procs:
        log.close()
    print("workers finished:", codes, flush=True)
    if any(codes):
        print("a worker failed - see its log; start this again to resume")
        return 1
    for step in (("tools.sk_loop.loop", "--merge"), ("tools.sk_loop.verify_vowels",),
                 ("tools.sk_loop.verify_real",), ("tools.sk_loop.report",)):
        if run(*step):
            print("step failed:", " ".join(step))
            return 1
    print("done - see docs/evidence/sk-loop-report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
