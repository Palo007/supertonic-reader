# -*- coding: utf-8 -*-
"""Build the todo-3 alignment acceptance fixtures.

Constructs 6-word English and 10-word Slovak clips from separately
synthesized (piper) words, strips each word's lead/tail fluff with a tighter
threshold than the app's (piper leaves near-silence above TRIM_FLOOR that
survives the app trim), concatenates with measured silence gaps, and writes
tests/fixtures/align/{words_en,words_sk}.{npy,json} with the tokens and the
exact known word-start boundaries.

Piper synthesis is NOT deterministic (verified 2026-09-10: two runs of the
same word differ), so the acceptance test must run against the FROZEN bytes
this builder produces once — verified <=80 ms at build time — not against a
live re-synthesis.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SUPERTONIC_OFFLINE", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import aligner  # noqa: E402
from engines.piper import PiperEngine  # noqa: E402

GAP_S = 0.15
STRIP_FLOOR = 0.08
STRIP_KEEP_S = 0.03
OUT = ROOT / "tests" / "fixtures" / "align"

EN_WORDS = ["brown", "fox", "jumps", "lazy", "cat", "fish"]
SK_WORDS = ["deti", "sa", "hraju", "vonku", "dnes", "dobre",
            "mama", "otec", "sestra", "brat"]


def strip(word_wav, rate):
    data = np.asarray(word_wav, dtype=np.float32).squeeze()
    strong = np.flatnonzero(np.abs(data) > STRIP_FLOOR)
    if strong.size == 0:
        return data
    keep = int(STRIP_KEEP_S * rate)
    return data[max(0, int(strong[0]) - keep):
                min(data.size, int(strong[-1]) + keep + 1)]


def build(eng, words, voice, lang):
    syns = [eng.synthesize(w, voice, lang, speed=1.0) for w in words]
    rate = int(syns[0].sample_rate)
    assert all(int(s.sample_rate) == rate for s in syns)
    stripped = [strip(s.wav, rate) for s in syns]
    gap = np.zeros(int(GAP_S * rate), dtype=np.float32)
    pieces, known, cursor = [], [], 0.0
    for i, t in enumerate(stripped):
        if i:
            pieces.append(gap)
            cursor += GAP_S
        known.append(round(cursor, 4))
        pieces.append(t)
        cursor += len(t) / rate
    wav = np.concatenate(pieces)
    return wav, rate, known


def main() -> int:
    if not aligner.is_ready():
        print("SKIP: aligner weights absent", flush=True)
        return 0
    eng = PiperEngine()
    voices = {v.id for v in eng.list_voices()}
    if "en_US-lessac-medium" not in voices or "sk_SK-lili-medium" not in voices:
        print("SKIP: piper voices absent", flush=True)
        return 0

    specs = [
        ("words_en", EN_WORDS, "en_US-lessac-medium", "en"),
        ("words_sk", SK_WORDS, "sk_SK-lili-medium", "sk"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, words, voice, lang in specs:
        wav, rate, known = build(eng, words, voice, lang)
        np.save(OUT / f"{name}.npy", wav)
        meta = {
            "words": words,
            "voice": voice,
            "lang": lang,
            "sample_rate": rate,
            "gap_s": GAP_S,
            "strip_floor": STRIP_FLOOR,
            "strip_keep_s": STRIP_KEEP_S,
            "known_start_s": known,
            "clip_s": round(float(len(wav) / rate), 4),
        }
        (OUT / f"{name}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        spans = aligner.align(wav, rate, words)
        print(f"== {name} ==", flush=True)
        print(f"  clip {len(wav) / rate:.2f}s {len(words)} words, "
              f"rate {rate}", flush=True)
        if len(spans) != len(words):
            print(f"  ALIGN: {len(spans)} spans (gate/degrade)", flush=True)
        else:
            for (s, e), uk, w in zip(spans, known, words):
                err = (s - uk) * 1000
                print(f"  {w:6s} start {s:.3f} known {uk:.3f} "
                      f"err {err:+6.0f} ms", flush=True)
        print(f"  -> {name}.npy / {name}.json", flush=True)
    print("WROTE", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())