"""Keep the GPU and the CPU busy at the same time.

Measured per sentence on this machine: Supertonic 0.9 s on the iGPU
(DirectML), the judge 0.8 s on the CPU. Done one after the other, each side
waits half the time. Here one thread renders and hands the audio to a queue;
judge threads take from it while the next sentence is already being spoken.

onnxruntime releases the GIL inside `run`, so plain threads overlap for real.
Each judge thread gets its own `Judge` (one session each), because a shared
session serialises on its lock.
"""
from __future__ import annotations

import queue
import threading
from typing import Callable, Iterable

_DONE = object()


def run(jobs: Iterable[tuple[object, str, str]], synthesize: Callable,
        consume: Callable[[int, object, object], object], consumers: int = 1) -> dict:
    """Render every (key, text, voice) job and pass (worker, key, synth) to `consume`.

    Returns {key: [results]} in no particular order. `synthesize(text, voice)`
    runs on one thread; `consume` runs on `consumers` threads, and gets the
    worker number so it can use that worker's own judge. A job whose render
    raises ValueError (a letter the engine refuses) is skipped.
    """
    q: queue.Queue = queue.Queue(maxsize=4)
    out: dict = {}
    lock = threading.Lock()
    errors: list[BaseException] = []

    def producer():
        try:
            for key, text, voice in jobs:
                try:
                    syn = synthesize(text, voice)
                except ValueError as e:
                    print("  refused:", text, "-", e, flush=True)
                    continue
                q.put((key, syn))
        except BaseException as e:            # surface it, never hang the consumers
            errors.append(e)
        finally:
            for _ in range(consumers):
                q.put(_DONE)

    def consumer(n: int):
        while True:
            item = q.get()
            if item is _DONE:
                return
            key, syn = item
            try:
                r = consume(n, key, syn)
            except BaseException as e:
                errors.append(e)
                continue
            with lock:
                out.setdefault(key, []).append(r)

    threads = [threading.Thread(target=producer, daemon=True)]
    threads += [threading.Thread(target=consumer, args=(n,), daemon=True) for n in range(consumers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out
