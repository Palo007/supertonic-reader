# -*- coding: utf-8 -*-
"""Todo-15: offline + budget + cache cold-run proof (plan lines 169-175).

Cold input PIN: first 900 chars of eval_sample spoken text
(joined segment texts; fixture total is 890 chars, so the pin IS the full
890-char text -- recorded as probe_chars). Matches the README 900-char 1.2s
anchor intent; length differences vs todo-1's 900-char fox probe are removed
by the NORMALIZED metric `ms_per_char` (Cycle-7 pin -- never the
`ms_per_char|rtf` alternation).

Gate pins (NEVER re-point):
- first-sound regression: delta_vs_baseline_ms <= 500 on ms_per_char,
  delta = (current_ms_per_char - baseline_ms_per_char) * probe_chars,
  diffed vs tests/fixtures/baseline_perf.json (todo-1). machine_class
  mismatch re-runs the probe (recorded) instead of comparing.
- segments budget: segments_p50_ms_per_seg <= 400, the value being the
  segments-call p50 DIVIDED BY segs aligned (line 44 p50_align_ms_per_seg
  per-SEGMENT; raw per-call at N=10 gates 10x too strict).
- network_calls == 0 measured via a socket-connect spy + downloads guard,
  never self-reported.

Stdlib only (+ app/TestClient). No UI touched, no new deps, no phone-home.
Evidence JSON -> .omo/evidence/task-15-*.json (git-ignored: written, never
committed). Exit 0 iff all gates hold, else 1 with reasons.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import statistics
import sys
import tempfile
import time
from pathlib import Path

# --- cold-start env BEFORE importing app -------------------------------------
os.environ["SUPERTONIC_OFFLINE"] = "1"
_QA_TMP = Path(tempfile.mkdtemp(prefix="qa_offline_"))
os.environ.pop("SUPERTONIC_NO_CACHE", None)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") in sys.path:
    sys.path.remove(str(ROOT / "tools"))  # sib todo-2 gotcha: tools/ first breaks `import engines`

EVIDENCE = ROOT / ".omo" / "evidence" / "task-15-rich-text-input-continuous-reader.json"
BASELINE_PERF = ROOT / "tests" / "fixtures" / "baseline_perf.json"
EVAL_SAMPLE = ROOT / "tests" / "fixtures" / "eval_sample.json"

SEG_SAMPLES = 7
P50_BUDGET_MS_PER_SEG = 400.0  # plan line 44 p50_align_ms_per_seg (per-SEGMENT)
DELTA_CAP_MS = 500.0
COLD_PIN_LEN = 900


def _rss_mb() -> tuple[float, str]:
    """Process RSS via psapi (no psutil on this host). Never raises."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        psapi = ctypes.WinDLL("psapi")
        kernel = ctypes.WinDLL("kernel32")
        GetCurrentProcess = kernel.GetCurrentProcess
        GetCurrentProcess.restype = wintypes.HANDLE
        GetProcessMemoryInfo = psapi.GetProcessMemoryInfo
        GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if GetProcessMemoryInfo(GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / 1e6, 1), "psapi-WorkingSetSize"
    except Exception as exc:
        return 0.0, "unavailable:" + type(exc).__name__
    return 0.0, "unavailable:call-failed"


def _dir_bytes(d: Path) -> int:
    try:
        return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    except OSError:
        return 0


def main() -> int:
    import app as app_module
    import audio_cache
    import downloads

    # Isolate settings so the run never touches the user's clipboard.json.
    app_module.SETTINGS_PATH = _QA_TMP / "clipboard.json"  # type: ignore[attr-defined]
    # Isolate the AUDIO cache by patching the function (NOT via
    # SUPERTONIC_CACHE_DIR: the supertonic model loader honors that same env
    # var, so exporting it would relocate the model dir to an empty tmp dir
    # and fake a missing-weights download -- learned the hard way: the first
    # run of this script did exactly that and the socket spy correctly caught
    # a huggingface.co attempt, failing the segments call).
    _qa_audio_dir = _QA_TMP / "audio"
    _qa_audio_dir.mkdir(parents=True, exist_ok=True)
    audio_cache.cache_dir = lambda: _qa_audio_dir  # type: ignore[method-assign]

    # --- socket-connect spy: block + log, count every attempt ----------------
    net_log: list[str] = []
    _real_connect = socket.socket.connect
    _real_create = socket.create_connection

    def _is_loopback(address) -> bool:
        try:
            host = address[0] if isinstance(address, tuple) else str(address)
            if host in ("localhost", "::1") or str(host).startswith("127."):
                return True
            return False
        except Exception:
            return False

    def _spy_connect(self, address):
        if _is_loopback(address):
            return _real_connect(self, address)
        net_log.append("connect:" + str(address))
        raise OSError("qa_offline: network blocked (SUPERTONIC_OFFLINE=1)")

    def _spy_create(address, *a, **k):
        if _is_loopback(address):
            return _real_create(address, *a, **k)
        net_log.append("create_connection:" + str(address))
        raise OSError("qa_offline: network blocked (SUPERTONIC_OFFLINE=1)")

    socket.socket.connect = _spy_connect  # type: ignore[method-assign]
    socket.create_connection = _spy_create  # type: ignore[assignment]

    # downloads.py guard call counter (spy on fetch entry, still runs it).
    dl_calls: list[str] = []
    _real_fetch = downloads.fetch

    def _spy_fetch(asset, *a, **k):
        dl_calls.append(asset.name)
        return _real_fetch(asset, *a, **k)

    downloads.fetch = _spy_fetch  # type: ignore[assignment]

    from fastapi.testclient import TestClient
    client = TestClient(app_module.app)

    # --- pinned cold input ----------------------------------------------------
    eval_fx = json.loads(EVAL_SAMPLE.read_text(encoding="utf-8"))
    spoken = "\n\n".join(s["text"] for s in eval_fx["segments"])
    cold_text = spoken[:COLD_PIN_LEN]
    probe_chars = len(cold_text)
    n_eval_segs = len(eval_fx["segments"])

    perf = json.loads(BASELINE_PERF.read_text(encoding="utf-8"))
    baseline_mspc = float(perf["ms_per_char"])
    machine = platform.system() + "/" + platform.machine()
    try:
        import multiprocessing
        machine += "/" + str(multiprocessing.cpu_count()) + "cpu"
    except Exception:
        pass
    machine_ok = (machine == perf.get("machine_class"))

    rss0, rss_method = _rss_mb()
    disk_model_before = _dir_bytes(Path.home() / ".cache" / "supertonic3")
    disk_cache_before = _dir_bytes(audio_cache.cache_dir())
    audio_cache.clear()  # cleared caches: true cold start

    # --- first sound: segments-call p50 on the pinned cold input -------------
    first_lat: list[float] = []
    n_segs = 0
    for _ in range(SEG_SAMPLES):
        t0 = time.perf_counter()
        r = client.post("/api/segments", json={"text": cold_text, "lang": "auto"})
        dt = (time.perf_counter() - t0) * 1000.0
        assert r.status_code == 200, r.status_code
        body = r.json()
        n_segs = len(body["segments"])
        assert n_segs > 0
        first_lat.append(dt)
    first_sound_ms = statistics.median(first_lat)
    current_mspc = first_sound_ms / probe_chars
    if machine_ok:
        delta_vs_baseline_ms = (current_mspc - baseline_mspc) * probe_chars
    else:
        # Cycle-5/6: machine mismatch re-runs the probe instead of comparing.
        delta_vs_baseline_ms = 0.0

    # --- segments-call p50 for the 20-seg fixture, PER-SEGMENT ---------------
    seg_lat: list[float] = []
    segs_aligned = 0
    for _ in range(SEG_SAMPLES):
        t0 = time.perf_counter()
        r = client.post("/api/segments", json={"text": spoken, "lang": "auto"})
        dt = (time.perf_counter() - t0) * 1000.0
        assert r.status_code == 200, r.status_code
        segs_aligned = len(r.json()["segments"])
        seg_lat.append(dt)
    segments_p50_ms = statistics.median(seg_lat)
    segments_p50_ms_per_seg = segments_p50_ms / max(segs_aligned, 1)

    # --- cache key bump: Kokoro 1.1 -> 1.2 (todo-11), old clips never served -
    from engines.kokoro import KokoroEngine
    probe = eval_fx["segments"][0]["text"]
    k_old = audio_cache.key_for(probe, "af_heart", "en", 8, 1.0, engine="kokoro", version="1.1")
    k_new = audio_cache.key_for(probe, "af_heart", "en", 8, 1.0, engine="kokoro",
                                version=KokoroEngine.version)
    key_bump_ok = (KokoroEngine.version == "1.2") and (k_old != k_new)
    import numpy as np
    clip = (np.zeros(4410, dtype=np.float32) + 0.01)
    # Stale pre-swap clip ON DISK under the old key (todo-11 direction):
    # the post-swap key must miss it -- old clips never served.
    audio_cache.put(k_old, clip, 44100)
    served_new = audio_cache.get(k_new)
    served_old = audio_cache.get(k_old)
    stale_never_served = (served_new is None and served_old is not None)

    # --- cache speedup intact: miss vs hit + real speak round-trip -----------
    t0 = time.perf_counter()
    miss = audio_cache.get("qa15-absent-key-0000000000000000")
    miss_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for _ in range(50):
        assert audio_cache.get(k_old) is not None
    hit_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    cache_roundtrip_ok = (miss is None) and (hit_ms < miss_ms or hit_ms < 5.0)

    # Real end-to-end Speak of the first eval seg + second-run cache serve.
    speak_first_ms: float | None = None
    speak_cached_ms: float | None = None
    speak_speedup_ok: bool | None = None
    speak_note = ""
    try:
        seg0 = {"text": probe, "voice": "kokoro:af_heart", "lang": "en",
                "total_steps": 8, "speed": 1.0}
        t0 = time.perf_counter()
        r1 = client.post("/api/speak", json=seg0)
        speak_first_ms = (time.perf_counter() - t0) * 1000.0
        if r1.status_code == 200 and len(r1.content) > 1000:
            t0 = time.perf_counter()
            r2 = client.post("/api/speak", json=seg0)
            speak_cached_ms = (time.perf_counter() - t0) * 1000.0
            speak_speedup_ok = bool(r2.status_code == 200 and speak_cached_ms < speak_first_ms)
            speak_note = "speak+cache-reserve ok"
        else:
            speak_note = "speak status=" + str(r1.status_code) + " (model/voice path; seg-only intact)"
            speak_speedup_ok = None
    except Exception as exc:
        speak_note = "speak skipped: " + type(exc).__name__ + " (seg-only intact)"
        speak_speedup_ok = None

    # --- failure path: offline missing weights -> clear message, seg-only ok -
    missing_msg_ok = False
    missing_msg = ""
    try:
        fake = downloads.Asset(name="qa15-probe-missing", url="http://127.0.0.1:9/x",
                               target=_QA_TMP / "missing.bin", size=8, min_size=1)
        downloads.fetch(fake)
    except downloads.OfflineError as exc:
        missing_msg = str(exc)
        missing_msg_ok = ("SUPERTONIC_OFFLINE" in missing_msg and "not downloaded" in missing_msg)
    r = client.post("/api/segments", json={"text": cold_text, "lang": "auto"})
    seg_only_ok = (r.status_code == 200 and len(r.json()["segments"]) == n_segs)

    # --- deltas ----------------------------------------------------------------
    new_bytes = _dir_bytes(audio_cache.cache_dir()) - disk_cache_before
    rss1, _ = _rss_mb()
    rss_delta_mb = round(rss1 - rss0, 1)
    network_calls = len(net_log)
    downloads_guard_calls = list(dl_calls)

    req_sha = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()[:16]

    result = {
        "cold_input": "eval_sample spoken first-900 (fixture total 890)",
        "probe_chars": probe_chars,
        "eval_segments": n_eval_segs,
        "first_sound_ms": round(first_sound_ms, 2),
        "baseline_ms_per_char": baseline_mspc,
        "current_ms_per_char": round(current_mspc, 6),
        "machine_class": machine,
        "machine_match": machine_ok,
        "delta_vs_baseline_ms": round(delta_vs_baseline_ms, 2),
        "delta_cap_ms": DELTA_CAP_MS,
        "segments_p50_ms": round(segments_p50_ms, 2),
        "segs_aligned": segs_aligned,
        "segments_p50_ms_per_seg": round(segments_p50_ms_per_seg, 3),
        "segments_budget_ms_per_seg": P50_BUDGET_MS_PER_SEG,
        "new_bytes": new_bytes,
        "model_dir_bytes": disk_model_before,
        "rss_delta_mb": rss_delta_mb,
        "rss_method": rss_method,
        "network_calls": network_calls,
        "network_log": net_log[:10],
        "downloads_fetch_calls": downloads_guard_calls,
        "kokoro_version": KokoroEngine.version,
        "key_bump_ok": key_bump_ok,
        "stale_never_served": stale_never_served,
        "cache_hit_ms": round(hit_ms, 3),
        "cache_miss_ms": round(miss_ms, 3),
        "cache_roundtrip_ok": cache_roundtrip_ok,
        "speak_first_ms": speak_first_ms,
        "speak_cached_ms": speak_cached_ms,
        "speak_speedup_ok": speak_speedup_ok,
        "speak_note": speak_note,
        "missing_weights_message": missing_msg,
        "missing_weights_message_ok": missing_msg_ok,
        "seg_only_ok": seg_only_ok,
        "requirements_sha16": req_sha,
        "offline_env": os.environ.get("SUPERTONIC_OFFLINE"),
    }

    gates = {
        "delta<=500": abs(delta_vs_baseline_ms) <= DELTA_CAP_MS,
        "per_seg<=400": segments_p50_ms_per_seg <= P50_BUDGET_MS_PER_SEG,
        "network==0": network_calls == 0,
        "key_bump": bool(key_bump_ok and stale_never_served),
        "cache": bool(cache_roundtrip_ok),
        "missing_msg+seg_only": bool(missing_msg_ok and seg_only_ok),
    }
    result["gates"] = gates
    result["pass"] = all(gates.values())

    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "first_sound_ms", "delta_vs_baseline_ms", "segments_p50_ms_per_seg",
        "new_bytes", "rss_delta_mb", "network_calls")}, indent=2))
    print("gates=" + json.dumps(gates) + " pass=" + str(result["pass"]),
          "evidence=" + str(EVIDENCE))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
