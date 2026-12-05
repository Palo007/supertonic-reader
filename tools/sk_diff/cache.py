"""Content-hash caches for renders and recognizer log-probs (out/sk-diff/)."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "out" / "sk-diff"
_lock = threading.Lock()
_engines: dict = {}


ENGINE_JSON = CACHE_DIR / "engine.json"
_ns_memo: dict = {}


def _engine_files() -> list[Path]:
    """The Supertonic model files (found through the package the engine adapter wraps), [] when absent."""
    try:
        from supertonic import config as cfg
        d = cfg.get_model_cache_dir(cfg.DEFAULT_MODEL)
        files = [Path(d) / p for p in (cfg.DP_ONNX_REL_PATH, cfg.TEXT_ENC_ONNX_REL_PATH,
                                       cfg.VECTOR_EST_ONNX_REL_PATH, cfg.VOCODER_ONNX_REL_PATH)]
    except Exception:
        return []
    return files if all(f.exists() for f in files) else []


def engine_sha(files: list[Path] | None = None, doc_path: Path | None = None) -> str | None:
    """Short sha of the engine's model files; re-hashed only when a size or mtime changed (kept in engine.json)."""
    files = _engine_files() if files is None else files
    if not files:
        return None
    sig = [[str(f), f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    dp = Path(doc_path or ENGINE_JSON)
    try:
        doc = json.loads(dp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {}
    if doc.get("sig") == sig and doc.get("current"):
        return doc["current"]
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()[:12]


def engine_namespace(files: list[Path] | None = None, doc_path: Path | None = None) -> str:
    """"" while the engine is the one that rendered the existing cache, else its short sha.

    The first run stamps the existing cache (out/sk-diff/engine.json) as rendered by the current engine, so the
    old clips keep their keys. A later engine update gives a new namespace: old audio is never replayed for it."""
    files = _engine_files() if files is None else files
    cur = engine_sha(files, doc_path)
    if cur is None:
        return ""
    dp = Path(doc_path or ENGINE_JSON)
    with _lock:
        try:
            doc = json.loads(dp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        sig = [[str(f), f.stat().st_size, f.stat().st_mtime_ns] for f in files]
        if not doc.get("sha"):
            doc = {"sha": cur, "stamped": time.strftime("%Y-%m-%d"),
                   "note": "the engine that rendered the clips in wav/ when this file was created"}
        if doc.get("sig") != sig or doc.get("current") != cur:
            doc.update(sig=sig, current=cur)
            try:
                dp.parent.mkdir(parents=True, exist_ok=True)
                dp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            except OSError:
                pass
        return "" if doc["sha"] == cur else cur


def _namespace(engine_name: str) -> str:
    if engine_name != "supertonic":
        return ""
    if "ns" not in _ns_memo:
        _ns_memo["ns"] = engine_namespace()
    return _ns_memo["ns"]


def key_of(engine_name: str, voice: str, lang: str, text: str, take: int, steps) -> str:
    raw = json.dumps([engine_name, voice, lang, text, int(take), steps], ensure_ascii=False)
    key = hashlib.sha1(raw.encode("utf-8")).hexdigest()
    ns = _namespace(engine_name)
    return f"{ns}-{key}" if ns else key


def pipeline_text(sentence: str) -> str:
    """The final string the app would send to Supertonic."""
    import slovak
    return slovak.engine_fixes(slovak.soften(sentence), "supertonic")


def raw_text(sentence: str) -> str:
    """The sentence exactly as written: no soften(), no engine_fixes(), no Dictionary."""
    return sentence


def dict_text(sentence: str) -> str:
    """Dictionary ON (read-only: apply_respelling_detailed never saves), then the live chain."""
    import respelling
    return pipeline_text(respelling.apply_respelling_detailed(sentence, "sk")[0])


CONDITIONS = {"live": pipeline_text, "raw": raw_text, "dict": dict_text}


def _default_engine():
    with _lock:
        if "supertonic" not in _engines:
            from engines.supertonic import SupertonicEngine
            _engines["supertonic"] = SupertonicEngine()
        return _engines["supertonic"]


def _append(cache_dir: Path, rec: dict) -> None:
    with _lock:
        with open(cache_dir / "index.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


CLIP_RATE = 16000   # what every listener resamples to before it listens (aligner._resample_mono)
#: The rate new clips are stored at. None = the engine's own rate, lossless FLAC (the same samples the old 16-bit
#: .wav held, about a third of the size). 16000 = the listeners' rate (about a seventh), which the held-out word
#: test on 2026-11-19 showed is NOT neutral: the hard_y cell fell below its gate (coverage 0.63 -> 0.56, Wilson low
#: 0.816 -> 0.796). Change it only together with new held-out evidence.
STORE_RATE: int | None = None


def clip_path(key: str, cache_dir: Path | None = None) -> Path:
    """The stored clip of a render key: the .wav where one is kept (old clips, listening pages, canary), else the
    .flac. The returned path may not exist (not rendered yet)."""
    d = Path(cache_dir or CACHE_DIR) / "wav"
    w = d / f"{key}.wav"
    return w if w.exists() else d / f"{key}.flac"


def to_clip_rate(wav: np.ndarray, sr: int) -> np.ndarray:
    """The 16 kHz signal the listeners hear, made with their own resampler."""
    from aligner import _resample_mono
    return np.asarray(_resample_mono(np.asarray(wav, dtype=np.float32), int(sr), CLIP_RATE), dtype=np.float32)


def render(engine_name, voice, lang, text, take, steps=None, *, engine=None,
           cache_dir: Path | None = None, full: bool = False):
    """-> (wav float32 mono, sr) or None. `text` is the final engine string.

    `take` stands in for the missing seed: it only changes the key, so the
    stochastic engine is sampled once per take and then replayed from disk.
    Failures are cached too (a .fail.json record) and never raised.

    Storage: a new clip is kept as FLAC at STORE_RATE (lossless at the engine's rate by default), and the call
    returns the stored signal, so a first render and every replay give the listeners the same input.
    `full=True` (listening pages) always keeps a new clip as a full-rate .wav. A clip that already exists is
    returned as stored.
    """
    import soundfile as sf
    cd = Path(cache_dir or CACHE_DIR)
    (cd / "wav").mkdir(parents=True, exist_ok=True)
    key = key_of(engine_name, voice, lang, text, take, steps)
    wp, flp, fp = cd / "wav" / f"{key}.wav", cd / "wav" / f"{key}.flac", cd / "wav" / f"{key}.fail.json"
    for p in (wp, flp):
        if p.exists():
            wav, sr = sf.read(p, dtype="float32")
            return wav, int(sr)
    if fp.exists():
        return None
    eng = engine or _default_engine()
    rec = {"key": key, "engine": engine_name, "voice": voice, "lang": lang,
           "text": text, "take": take, "steps": steps}
    try:
        ok, bad = eng.validate_text(text)
        if not ok:
            raise ValueError(f"validate_text refused: {bad}")
        syn = eng.synthesize(text, voice, lang, total_steps=steps)
        wav = np.asarray(syn.wav, dtype=np.float32)
        wav = np.squeeze(wav)
        if wav.ndim > 1:   # (channels, n) or (n, channels): average the short axis
            wav = wav.mean(axis=int(np.argmin(wav.shape)))
        sr = int(syn.sample_rate)
        if full:
            sf.write(wp, wav, sr, subtype="PCM_16")
            _append(cd, {**rec, "ok": True, "sr": sr})
            return wav, sr
        if STORE_RATE and STORE_RATE != sr:          # only None or CLIP_RATE are meant to be used
            wav, sr = to_clip_rate(wav, sr), CLIP_RATE
        sf.write(flp, np.clip(wav, -1.0, 1.0), sr, format="FLAC", subtype="PCM_16")
        _append(cd, {**rec, "ok": True, "sr": sr, "stored": "flac"})
        wav, sr = sf.read(flp, dtype="float32")
        return wav, int(sr)
    except Exception as e:  # cached failure
        fp.write_text(json.dumps({**rec, "error": repr(e)}, ensure_ascii=False), encoding="utf-8")
        _append(cd, {**rec, "ok": False, "error": repr(e)})
        return None


def logits(judge, key: str, wav, sr, *, cache_dir: Path | None = None) -> np.ndarray:
    """Frame log-probs of the clip, cached by render key; the judge only runs on a miss."""
    cd = Path(cache_dir or CACHE_DIR)
    p = cd / "logp" / f"{key}.npz"
    if p.exists():
        with np.load(p) as z:
            return z["logp"].astype(np.float32)
    lp = np.asarray(judge.logprobs(wav, sr))
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, logp=lp.astype(np.float16))
    return lp


# ---------------------------------------------------------------- the clip folder at 16 kHz FLAC (2026-11-19)
LISTEN_VOICE, LISTEN_TAKE = "F1", 0      # ear.py / ear2.py render their pages with this voice and take


def keep_full_keys(cache_dir: Path | None = None, canary_path: Path | None = None) -> set[str]:
    """Clips that stay full-quality .wav: the self-test canary clips, and every clip a listening page
    (out/sk-diff/ear*/key.json) was built from, so a rebuilt page still sounds full."""
    keys: set[str] = set()
    cp = Path(canary_path or ROOT / "data" / "sk_diff_canary.json")
    try:
        keys |= {it["key"] for it in json.loads(cp.read_text(encoding="utf-8")).get("items", []) if it.get("key")}
    except (OSError, ValueError):
        pass
    for kp in Path(cache_dir or CACHE_DIR).glob("ear*/key.json"):
        try:
            doc = json.loads(kp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in (doc.values() if isinstance(doc, dict) else doc):
            if isinstance(item, dict):
                for v in item.values():
                    if isinstance(v, dict) and isinstance(v.get("text"), str):
                        keys.add(key_of("supertonic", LISTEN_VOICE, "sk", v["text"], LISTEN_TAKE, None))
    return keys


def _convert_one(p: Path, rate: int | None = None) -> tuple[str, str, int, int]:
    """One .wav -> .flac, verified sample by sample before the .wav is removed. rate None keeps the clip's own rate
    and is lossless: a 16-bit clip is copied exactly, a 32-bit float clip goes to 24-bit (error < 2^-23)."""
    import soundfile as sf
    try:
        if sf.info(str(p)).frames == 0:      # an empty render (header only): FLAC cannot hold it, leave the .wav
            return "empty", p.name, 0, 0
        return _convert_one_checked(p, rate)
    except Exception as e:                    # one unreadable clip must not stop the other 24,000
        for t in (p.with_suffix(".flac.tmp"),):
            t.unlink(missing_ok=True)
        return "bad", f"{p.name}: {e!r}"[:200], 0, 0


def _convert_one_checked(p: Path, rate: int | None) -> tuple[str, str, int, int]:
    import os
    import soundfile as sf
    info = sf.info(str(p))
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if rate and rate != sr:
        x, out_sr, sub, tol = np.clip(to_clip_rate(w, sr), -1.0, 1.0), rate, "PCM_16", 2.0 / 32768
    elif info.subtype == "PCM_16":
        x, out_sr, sub, tol = w, sr, "PCM_16", 0.0
    else:
        x, out_sr, sub, tol = np.clip(w, -1.0, 1.0), sr, "PCM_24", 2.0 / 2 ** 23
    out, tmp = p.with_suffix(".flac"), p.with_suffix(".flac.tmp")
    sf.write(tmp, x, out_sr, format="FLAC", subtype=sub)
    back, bsr = sf.read(tmp, dtype="float32")
    if bsr != out_sr or len(back) != len(x) or float(np.abs(back - x).max(initial=0.0)) > tol:
        tmp.unlink()
        return "bad", p.name, 0, 0
    os.replace(tmp, out)
    a, b = p.stat().st_size, out.stat().st_size
    p.unlink()
    return "ok", p.name, a, b


def convert_to_flac(cache_dir: Path | None = None, keep: set[str] | None = None, dry: bool = False,
                    workers: int = 4, rate: int | None = None, log=print) -> dict:
    """Move every cached .wav except `keep` to a verified .flac (lossless at the clip's own rate unless `rate` is
    given). Listener caches (logp/) are left as they are; at rate None they match the clips exactly."""
    from functools import partial
    from concurrent.futures import ThreadPoolExecutor
    d = Path(cache_dir or CACHE_DIR) / "wav"
    keep = keep_full_keys(cache_dir) if keep is None else keep
    wavs = sorted(d.glob("*.wav"))
    todo = [p for p in wavs if p.stem not in keep]
    res = {"rate": rate or "own (lossless)", "wav_before": len(wavs), "kept_full": len(wavs) - len(todo), "keep_list": len(keep),
           "to_convert": len(todo), "bytes_before": sum(p.stat().st_size for p in todo)}
    if dry:
        res["dry_run"] = True
        return res
    ok = bad = empty = 0
    a_tot = b_tot = 0
    bad_names = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, (st, name, a, b) in enumerate(ex.map(partial(_convert_one, rate=rate), todo), 1):
            if st == "ok":
                ok += 1
                a_tot += a
                b_tot += b
            elif st == "empty":
                empty += 1
            else:
                bad += 1
                bad_names.append(name)
            if i % 1000 == 0:
                log(f"{i}/{len(todo)} converted, {a_tot / 2**20:,.0f} MB -> {b_tot / 2**20:,.0f} MB")
    res.update(converted=ok, empty_left_as_wav=empty, failed=bad, failed_names=bad_names[:20], bytes_wav=a_tot,
               bytes_flac=b_tot)
    return res


def main(argv=None) -> int:
    import argparse
    import datetime as dt
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.cache")
    ap.add_argument("--to-flac", action="store_true", help="move cached .wav clips to verified FLAC")
    ap.add_argument("--rate", type=int, default=None, help="resample to this rate (default: keep, lossless)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if not a.to_flac:
        ap.print_help()
        return 2
    res = convert_to_flac(dry=a.dry_run, workers=a.workers, rate=a.rate)
    res["date"] = dt.date.today().isoformat()
    print(json.dumps(res, indent=1))
    if not a.dry_run:
        out = ROOT / "docs" / "evidence" / "sk-diff-cache-flac.json"
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"-> {out.relative_to(ROOT)}")
    return 0 if not res.get("failed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
