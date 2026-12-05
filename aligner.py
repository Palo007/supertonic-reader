# -*- coding: utf-8 -*-
"""Shared forced-aligner weights: one download, every engine's timings.

Todo 2 of `forced-aligner-word-timings`. The decision (WHICH aligner) is
todo 1's, recorded in `docs/evidence/task-1-forced-aligner-word-timings.txt`;
this file is the pin: the exact bytes to fetch, the licence they carry, and
the `downloads.Asset` record that makes the fetch resumable, checksummed,
disk-space-checked and `SUPERTONIC_OFFLINE=1`-refusable — the same contract
every engine asset honours (`downloads.py`, item 13).

UPSTREAM LINEAGE (the plan's shorthand id was wrong — verified todo 1):
  pretrain  facebook/mms-300m  (CC-BY-NC; HF tags carry sk+en)
    -> torchaudio forced-alignment fine-tune (1130 languages)
    -> HF conversion  MahmoudAshraf/mms-300m-1130-forced-aligner
         commit 49402e9577b1158620820667c218cd494cc44486
    -> community ONNX export  onnx-community/mms-300m-1130-forced-aligner-ONNX
         commit 2100fb247d8e43962eef24491597fbeb8b469531  <- the pin below

WHY QUANTIZED: the export's canonical dynamic-quantized artifact —
317,341,762 B against 1,262,408,964 B for fp32 (romara export, todo 1), a
quarter of the bytes for alignment-grade precision. The sibling
`onnx/model_int8.onnx` is 98 B smaller (317,341,664 B) and equivalent;
quantized is the community default name, so it is pinned (user-approved
2026-09-10). The romara `model.q8` (356,289,622 B) is a DIFFERENT recipe,
not rot — never "correct" one size toward the other.

NO UPSTREAM CHECKSUM EXISTS: HF publishes no .sha256, so the sha256 below is
MEASURED — downloaded 2026-09-10 through `downloads.fetch` against the
pinned-commit URL (18.4 s, 317,341,762 B, Range answered 206), hashed with
`downloads.sha256_of`, re-verified by an already-present no-network re-run.
`Asset.present()` + `verify()` enforce it: corrupt/truncated is never
installed (tests/test_aligner_assets.py).

LICENCE (D2 — read before re-typing the code): weights are CC-BY-NC 4.0
(repo README `license: cc-by-nc-4.0`; fairseq tree: "code and model weights
... CC-BY-NC 4.0"). `Licences.redistributable()` only blocks ("unknown",
"custom", "") — a literal "cc-by-nc-4.0" code reads as REDISTRIBUTABLE on a
full record (verified 2026-09-10: True). So the weights code is "custom"
with the terms named in URL + notes, and the trap has a unit test.
"""

from __future__ import annotations

from pathlib import Path

from engines.base import Licence, Licences

#: The export repo + the immutable commit — `main` moves, this hash is the
#: version pin. URL pattern mirrors the adapters (`engines/kokoro.py`
#: RELEASE + FILES): commit in the path, filename fixed.
HF_REPO = "onnx-community/mms-300m-1130-forced-aligner-ONNX"
HF_COMMIT = "2100fb247d8e43962eef24491597fbeb8b469531"
ONNX_PATH = "onnx/model_quantized.onnx"
MODEL_FILE = "mms-300m-1130-forced-aligner-quantized.onnx"
MODEL_URL = f"https://huggingface.co/{HF_REPO}/resolve/{HF_COMMIT}/{ONNX_PATH}"

#: Measured 2026-09-10 (see docstring); enforced by present()/verify().
MODEL_SHA256 = "dc79e3bd48bffa9b4fb850d6195710d4eeb13e2fdf1f521eccbca512ab530254"
MODEL_SIZE = 317341762

#: Sibling int8 export, measured but NOT pinned (98 B smaller, equivalent).
INT8_SIZE = 317341664

#: One file serves Supertonic, Piper and (non-EN fallback) Kokoro alike —
#: beside the engine dirs, not inside one of them.
ALIGNER_DIR = Path.home() / ".cache" / "supertonic3" / "aligner"

#: Vendored from the pinned repo's vocab.json (same mapping as the upstream
#: compact form). Todo 3 reads this, never the network, for the uroman fold:
#: the 31-id export consumes UROMANIZED text, not raw Slovak (D1).
VOCAB: dict[str, int] = {
    "<blank>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
    "a": 4, "i": 5, "e": 6, "n": 7, "o": 8, "u": 9, "t": 10,
    "s": 11, "r": 12, "m": 13, "k": 14, "l": 15, "d": 16,
    "g": 17, "h": 18, "y": 19, "b": 20, "p": 21, "w": 22,
    "c": 23, "v": 24, "j": 25, "z": 26, "f": 27, "'": 28,
    "q": 29, "x": 30,
}

#: sha256 of the pinned repo's pretty vocab.json bytes (351 B, 2026-09-10) —
#: provenance for the vendoring above, not a download checksum (the map
#: ships inline here, so there is nothing to fetch or verify).
VOCAB_SHA256 = "0ff83fc9d044537f7c72d92db15b04917f1e50cada799957963bca61e4305971"

#: D2, recorded honestly: CC-BY-NC 4.0 is NOT clearly free, so the code is
#: "custom" (the only honest bucket `redistributable()` blocks) with the
#: terms named in the URL + notes. `redistributable()` is False by design.
ALIGNER_LICENCE = Licence(
    "custom",
    f"https://huggingface.co/{HF_REPO}/blob/{HF_COMMIT}/README.md",
    "CC-BY-NC 4.0: MMS forced-aligner weights — local use only, "
    "no redistribution without reading the terms",
)

LICENCES = Licences(
    app=Licence("see LICENSE"),
    runtime=Licence("MIT", "https://github.com/microsoft/onnxruntime",
                    "onnxruntime — the aligner's only runtime (torch-free)"),
    weights=ALIGNER_LICENCE,
    voice=Licence("custom", f"https://huggingface.co/{HF_REPO}",
                  "no separate voice pack; reuse governed by the "
                  "weights' CC-BY-NC 4.0 above"),
)


def assets(model_dir: Path | None = None):
    """The aligner weights as a `downloads.Asset` record.

    Same shape as the engine adapters (`engines/kokoro.py`, `engines/piper.py`):
    pinned URL + sha256 + size, resumable `.part` + `Range`, disk-space
    checked, `SUPERTONIC_OFFLINE=1` refused — all inside `downloads.fetch`,
    none of it re-implemented here. `app.py` registers this beside the
    engine assets, so `/api/models` lists it and
    `POST /api/models/download {"engine": "aligner"}` fetches it.
    """
    from downloads import Asset

    d = Path(model_dir) if model_dir else ALIGNER_DIR
    return [
        Asset(MODEL_FILE, MODEL_URL, d / MODEL_FILE,
              MODEL_SHA256, MODEL_SIZE, min_size=MODEL_SIZE,
              engine="aligner",
              notes=("MMS forced-aligner ONNX (quantized). Upstream weights "
                     "CC-BY-NC 4.0 — not redistributable, see "
                     "ALIGNER_LICENCE.")),
    ]


def is_ready(model_dir: Path | None = None) -> bool:
    """True when the pinned weights are on disk and pass the cheap checks."""
    return assets(model_dir)[0].present()


# ---------------------------------------------------------------------------
# Todo 3: torch-free ONNX CTC forced alignment.
#
# The model (pinned above) is the MMS forced-aligner export: wav2vec2 frontend
# embedded in the graph, so the ONLY input is a raw 16 kHz mono float32
# waveform, and the ONLY output is CTC logits. Everything after the session is
# numpy — no torch, no librosa, no whisper (plan D1).
#
# Empirically measured 2026-09-10 (probe-mms-aligner.sample-time-bin.py):
#   - input_values -> logits[1, T', 31]; 2.0 s of 16 kHz silence -> 99 frames
#     (~49.5 fps; the wav2vec2 conv stride is 320 samples = 20 ms per frame).
#   - class 0 IS the CTC blank: silence argmaxes to class 0 100% of frames.
#   - classes 4..30 are "abcdefghijklmnopqrstuvwxyz'"; real Slovak speech
#     argmaxes to real letters mid-utterance (blank share ~0.76 overall).
#   - frame n -> n * 0.02 s (torchaudio's forced_align convention; the
#     receptive-field centre offset is inside the model's trained timing).
# ---------------------------------------------------------------------------

import re
import subprocess
import threading
import time
import unicodedata

import numpy as np

_TARGET_RATE = 16000
_FRAME_STEP_S = 0.02          # 320 samples @16k; the wav2vec2 conv stride
_NON_ALPHABET = re.compile(r"[^a-z']+")   # the only symbols the model can emit

#: One ONNX session, loaded once under `_load_lock`, run once under `_run_lock`
#: — the same "one session, one lock" idiom as every engine in this repo
#: (engines/kokoro.py:170, engines/supertonic.py:171). CPU only: DirectML is
#: not used for the same reason Kokoro avoids it (Kokoro's ConvTranspose fault
#: is the plan's precedent — a 300 M-param quantized aligner needs no GPU).
_sess = None
_load_lock = threading.Lock()
_run_lock = threading.Lock()

#: M8: the router's CPU-lane arbitration, INJECTED by app.py so this module
#: still never imports it — the same trick `jobs.py` uses for its own lane.
#: `_run_lock` only stops two aligns colliding; it says nothing about the
#: preview synthesis that shares this machine's CPU. Without this gate a
#: prefetch-lane align competed with the very previews whose 500 ms
#: first-sound budget D4 is measured against.
cpu_lane_open = None
JOB_CPU = "job-cpu"     # the gated role, spelled as app.py spells it
LANE_RECHECK = 0.05     # seconds between re-checks while the lane is closed
LANE_MAX_WAIT = 1.5     # give up waiting and run anyway; a row late is fine,
                        # a row never is not


def _wait_for_cpu_lane(role: str) -> None:
    """Hold off a gated align while a preview is using the CPU.

    An ONNX call cannot be handed back once it is running, so NOT STARTING one
    is the only way to yield — exactly `jobs._run_lane`'s reasoning. The wait
    is capped: this lane is the prefetch lane, so being late is acceptable and
    never arriving is not.
    """
    if role != JOB_CPU or cpu_lane_open is None:
        return
    deadline = time.monotonic() + LANE_MAX_WAIT
    while time.monotonic() < deadline:
        try:
            if cpu_lane_open():
                return
        except Exception:
            return          # a broken hook must never block alignment
        time.sleep(LANE_RECHECK)


#: LATIN SCRIPT ONLY — the documented limit of this aligner (M6, option b).
#:
#: `_fold_token` is NFKD plus `encode("ascii", "ignore")`. That IS the
#: romanisation for Latin-script languages: Slovak `ďeťi` decomposes and the
#: combining marks are dropped, leaving `deti`, which is what the uromanized
#: training data says. It is NOT uroman. Real uroman TRANSLITERATES Cyrillic,
#: Greek, CJK and the rest; ascii-ignore DELETES them, so every token of a
#: Russian or Greek sentence folds to the empty string and the whole segment
#: degrades to [].
#:
#: Vendoring a uroman table for the scripts Supertonic serves is the real fix
#: and is a separate item: it is a data-vendoring job with its own licence
#: question. Until then the behaviour is documented, not silent — `align()`
#: says which script it could not read, and the page says the same beside the
#: accurate-timing checkbox. See docs/roadmap.html.
_LATIN_SCRIPT_ONLY = True


def _fold_token(token: str) -> str:
    """uroman-light fold into the model's 31-id alphabet. LATIN SCRIPT ONLY.

    The export consumed UROMANIZED text for training (todo-1 key finding):
    Slovak `ďeťi` is spoken with the same phones the model writes `deti`.
    For `sk` and `en` stripping diacritics IS the romanisation (š->s, č->c,
    ď->d, ...), and English is already ASCII. Anything the vocab cannot
    speak (digits, punctuation) is dropped — `covid19` -> `covid` — and a
    token that folds to nothing (a pure digit run such as `1234567890`) is
    unalignable: `align()` degrades that whole segment to [] rather than
    guess (the caller's span-count == token-count check would reject it
    anyway).

    A non-Latin script folds to nothing for a different reason — see
    `_LATIN_SCRIPT_ONLY` above — and `align()` reports that case separately,
    because "we cannot read this script" and "this word was digits" are not
    the same answer.
    """
    folded = unicodedata.normalize("NFKD", token)
    folded = folded.encode("ascii", "ignore").decode("ascii").lower()
    return _NON_ALPHABET.sub("", folded)


def _letter_ids(token: str) -> list[int]:
    """Fold a spoken token into the vocab id stream the model can emit."""
    return [VOCAB[ch] for ch in _fold_token(token)]


#: Enough of each script to name it in the degrade line. Ranges, not an
#: exhaustive table: the point is to tell the user WHICH script was refused,
#: not to classify every codepoint.
_SCRIPT_RANGES = (
    ("Cyrillic", 0x0400, 0x052F),
    ("Greek", 0x0370, 0x03FF),
    ("Hebrew", 0x0590, 0x05FF),
    ("Arabic", 0x0600, 0x06FF),
    ("Devanagari", 0x0900, 0x097F),
    ("Hangul", 0xAC00, 0xD7AF),
    ("Hiragana/Katakana", 0x3040, 0x30FF),
    ("CJK", 0x4E00, 0x9FFF),
)


def script_name(text: str) -> str:
    """Name the first non-Latin script in `text`, or "" when it is Latin.

    Used only for the degrade message, so a best guess beats an exact answer.
    """
    for ch in text:
        cp = ord(ch)
        if cp < 0x0250:                      # Latin + Latin Extended
            continue
        for name, lo, hi in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                return name
    return ""


def is_alignable_script(tokens: list[str]) -> bool:
    """True when at least one token survives the Latin fold.

    A segment where EVERY token folds empty carries no letters this model can
    emit. That is the non-Latin case (see `_LATIN_SCRIPT_ONLY`), and it is
    reported as such rather than as a silent [].
    """
    return any(_fold_token(t) for t in tokens if t)


def _build_states(token_ids: list[list[int]]):
    """CTC state chain for force alignment (torchaudio's construction).

    States = [leading blank, (letter..., blank, letter...) per word, blank]
    with a blank between consecutive words: a pause between words is spoken
    blank, and the path needs a state it can dwell on there instead of
    stretching the previous word's letter-span over the gap (measured
    fix 2026-09-10 — without the inter-word blank, spans tiled the whole
    clip and trailing words drifted ~250 ms early). Repeated letters
    ("hello") must pass through the mandatory blank between the two l's.

    Returns (states, token_ranges) where token_ranges[i] = (start, end) state
    indices holding word i's letters (never the inter-word blanks).
    """
    states: list[int] = [0]
    token_ranges: list[tuple[int, int]] = []
    for wi, tid in enumerate(token_ids):
        start = len(states)
        for i, code in enumerate(tid):
            if i:
                states.append(0)
            states.append(code)
        token_ranges.append((start, len(states)))
        if wi < len(token_ids) - 1:
            states.append(0)   # inter-word blank: a spoken pause has a home
    states.append(0)  # trailing blank
    return np.asarray(states, dtype=np.int32), token_ranges


def _viterbi(logprobs: np.ndarray, token_ids: list[list[int]]):
    """Force-align one utterance. Returns the per-frame state path or None.

    `logprobs` is (T, 31) log-softmax. Infeasible (T too small for the token
    states to fit) returns None — the "never spread N tokens across fewer
    words" safety net: a caller-visible [] rather than a forced-but-nonsense
    alignment.
    """
    if not token_ids:
        return None
    states, _ = _build_states(token_ids)
    S = states.size
    T = logprobs.shape[0]
    if T == 0:
        return None
    NEG = -np.inf
    dp = np.full(S, NEG)
    dp[0] = logprobs[0, states[0]]
    back = np.zeros((T, S), dtype=np.int64)
    stay_from = np.arange(S, dtype=np.int64)
    prev_from = np.arange(S, dtype=np.int64) - 1
    skip_from = np.arange(S, dtype=np.int64) - 2
    for t in range(1, T):
        lp = logprobs[t, states]
        stay = dp
        prev = np.full(S, NEG)
        prev[1:] = dp[:-1]
        skip = np.full(S, NEG)
        skip[2:] = dp[:-2]
        # skip the blank at state-1 only when the flanking labels differ —
        # doubled letters must pass THROUGH their blank.
        skip[2:] = np.where(states[2:] != states[:-2], skip[2:], NEG)
        cand = np.stack([stay, prev, skip])
        best = cand.max(axis=0)
        arg = cand.argmax(axis=0)
        origins = np.stack([stay_from, prev_from, skip_from])
        back[t] = origins[arg, np.arange(S)]   # the actual previous state
        dp = best + lp
    if not np.isfinite(dp[S - 1]):
        return None
    path = np.empty(T, dtype=np.int64)
    path[-1] = S - 1
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _token_spans(path: np.ndarray, token_ids: list[list[int]]) -> list[tuple[float, float]]:
    """Frame path -> per-token (start, end) seconds on the 20 ms grid."""
    states, token_ranges = _build_states(token_ids)
    state_token = np.full(states.size, -1, dtype=np.int32)
    for i, (a, b) in enumerate(token_ranges):
        state_token[a:b] = i
    frame_token = state_token[path]
    out: list[tuple[float, float]] = []
    for i in range(len(token_ids)):
        idx = np.flatnonzero(frame_token == i)
        if idx.size == 0:
            out.append((0.0, 0.0))   # callers reject via span-count mismatch
            continue
        start_s = float(idx.min()) * _FRAME_STEP_S
        end_s = float(idx.max() + 1) * _FRAME_STEP_S
        out.append((round(start_s, 3), round(end_s, 3)))
    return out


def _confidence(logprobs: np.ndarray, path: np.ndarray,
                token_ids: list[list[int]]) -> tuple[float, float, float]:
    """Alignment quality: (letter_hit, mean_letter_logp, letter_frame_share).

    `letter_hit` is the decisive gate metric: the fraction of forced-letter
    frames where the model's own argmax IS the forced letter. Genuine speech
    scores high (the model emits the letters it hears); a forced mismatch
    lands letters on frames the model says are blank or another letter, and
    silence never emits letters at all — so silence and cross-text mismatch
    both collapse this number while mean log-prob alone cannot separate them.
    """
    states, _ = _build_states(token_ids)
    letter = states[path] != 0
    if not letter.any():
        return 0.0, -np.inf, 0.0
    forced = states[path][letter]
    frame_idx = np.flatnonzero(letter)
    argmax = logprobs.argmax(axis=-1)[frame_idx]
    letter_hit = float((argmax == forced).mean())
    mean_letter_logp = float(logprobs[frame_idx, forced].mean())
    share = float(letter.mean())
    return letter_hit, mean_letter_logp, share


#: Calibrated 2026-09-10 (calib-mms-aligner.py, real piper sk synthesis,
#: 4 runs, after the inter-word-blank grammar fix). Genuine 6-word match
#: letter_hit 0.40-0.52; forced 10-token-on-3-word mismatch 0.10-0.21;
#: silence 0.0. 0.3 sits mid-gap: +0.10 above the best rejecting case,
#: -0.10 below the worst genuine run.
_MIN_LETTER_HIT = 0.3


def _resample_mono(data: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """16 kHz mono float32, the model's only accepted input.

    Mirrors the app's ffmpeg pass (`app._faster`, app.py:172-205): same
    f32le pipe, same CREATE_NO_WINDOW, same resolved-path discipline — the
    `<app>\\bin` -> shared cache -> PATH -> known-install-spots order
    `app._resolve_ffmpeg()` implements, imported deferred at call time the
    same way `_session()` imports `_AlignerUnavailable` (app is fully loaded
    before any call to `align`). A plain numpy linear resample is the
    fallback when ffmpeg is missing or fails, so the aligner stays usable
    offline (the ~20 ms frame grid makes the interpolation error
    irrelevant).
    """
    data = np.asarray(data, dtype=np.float32)
    if src_rate == dst_rate:
        return data
    ffmpeg = _app_attr("_resolve_ffmpeg")()
    io_args = ["-f", "f32le", "-ar", str(src_rate), "-ac", "1"]
    try:
        out = subprocess.run(
            [ffmpeg, "-v", "error", *io_args, "-i", "pipe:0",
             "-f", "f32le", "-ar", str(dst_rate), "-ac", "1", "pipe:1"],
            input=data.tobytes(), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        return np.frombuffer(out, dtype=np.float32)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[aligner] ffmpeg resample failed ({exc}); numpy fallback",
              flush=True)
        n_out = int(round(len(data) * dst_rate / src_rate))
        idx = np.arange(n_out) * (len(data) - 1) / max(1, n_out - 1)
        lo = idx.astype(np.int64)
        hi = np.minimum(lo + 1, len(data) - 1)
        frac = idx - lo
        return (data[lo] * (1 - frac) + data[hi] * frac).astype(np.float32)


def _app_attr(name: str):
    """`name` from the running `app` module, however the server was started.

    `python app.py` makes the server module `__main__`, so a plain
    `from app import x` would load app.py a SECOND time as `app`. Prefer the
    module that is already there; import only when none is (tests, tools).
    """
    import sys
    for mod in (sys.modules.get("app"), sys.modules.get("__main__")):
        got = getattr(mod, name, None)
        if got is not None:
            return got
    from importlib import import_module
    app = import_module("app")
    return getattr(app, name)


def is_loaded() -> bool:
    """True while the ONNX session is resident (see `unload`)."""
    return _sess is not None


def unload() -> bool:
    """Drop the ONNX session and free its ~300 MB. Returns True if one went.

    m2: `_sess` is a process-lifetime global, so one align left ~300 MB
    resident for the life of the app even after accurate mode was turned off.
    A resident session is right while the feature is in USE — reloading it per
    segment would blow the prefetch budget — but there was no way to give the
    memory back at all, which is the actual finding.

    Safe to call at any time: the next `align()` reloads on demand. Takes
    `_run_lock`, so it can never pull the session out from under a running
    align; it waits for that align to finish first.
    """
    global _sess
    with _load_lock:
        with _run_lock:
            had = _sess is not None
            _sess = None
    return had


def _session(model_dir: Path | None = None):
    """The pinned ONNX session, loaded once. Raises `_AlignerUnavailable`
    (imported from app at call time — never redefined; app is fully loaded
    before any call to `align`) when the weights are missing or unreadable.
    """
    global _sess
    if _sess is None:
        with _load_lock:
            if _sess is None:
                _Unavailable = _app_attr("_AlignerUnavailable")

                target = assets(model_dir)[0].target
                if not target.exists():
                    raise _Unavailable(
                        f"ALIGNER-UNAVAILABLE: weights not installed at {target}")
                try:
                    import onnxruntime as ort
                    print("Loading MMS forced-aligner on "
                          "CPUExecutionProvider ...", flush=True)
                    # Two intra-op threads, not ORT's default of one per
                    # core: measured on a 16-thread CPU, the default burns
                    # ~7 cores per call (spin-wait) for a 1.9x speedup over
                    # one thread, and slows a concurrent synthesis by a
                    # third. Two cost ~0.9 CPU-s per 2 s clip and ~11 %.
                    so = ort.SessionOptions()
                    so.intra_op_num_threads = 2
                    _sess = ort.InferenceSession(
                        str(target), so,
                        providers=["CPUExecutionProvider"])
                except Exception as exc:
                    raise _Unavailable(
                        f"ALIGNER-UNAVAILABLE: session failed ({type(exc).__name__}: {exc})")
    return _sess


def align(wav, sample_rate: int, tokens: list[str], *,
          role: str = "job") -> list[tuple[float, float]]:
    """Force-align `tokens` (spoken words) to `wav`; spans in seconds.

    `role` joins the router's CPU-lane arbitration (M8). "job-cpu" — what the
    /api/timings prefetch lane passes — waits for the lane before starting the
    ONNX run, so it does not compete for CPU with the preview synthesis whose
    first-sound budget this feature is measured against. Every other role runs
    straight away, so no existing caller changes behaviour.

    Spans are relative to the clip handed in — frame 0 = sample 0 of `wav` —
    on the model's 20 ms frame grid (callers who need served-relative times
    trim first, exactly as `app._supertonic_word_timings` does). Raises
    `_AlignerUnavailable` when the weights are missing (the callers catch it
    and degrade to segment-only); returns [] — never a guess — when the audio
    cannot honestly carry the tokens (infeasible, low confidence, or tokens
    that fold to no letters).
    """
    tokens = [t for t in tokens if t]
    if not tokens:
        return []
    # M6: name the real reason. A segment whose tokens ALL fold empty is not
    # "a few odd words" — it is a script this aligner cannot read at all, and
    # saying so is the difference between a documented limit and silence.
    if not is_alignable_script(tokens):
        script = script_name(" ".join(tokens)) or "no letters (digits/punctuation only)"
        print("[aligner] %s script — this aligner is LATIN SCRIPT ONLY "
              "(uroman-light fold, see _LATIN_SCRIPT_ONLY); segment-only "
              "degrade, timings []" % script, flush=True)
        return []
    # m4: ONE unalignable token must not cost the whole segment its rows.
    # `1.2.3`, or the `3.` that normalize.py deliberately keeps as digits,
    # folds to no model letters. Dropping the segment for that threw away
    # every other word's real timing. Instead, align the tokens that DO carry
    # letters and give each unalignable token a zero-width span pinned to the
    # boundary beside it — honest (no invented duration, so the highlight
    # never dwells on a word the model never heard) and positionally exact, so
    # the caller's span-count == token-count check still holds.
    all_ids = [_letter_ids(t) for t in tokens]
    keep = [i for i, tid in enumerate(all_ids) if tid]
    skipped = [i for i, tid in enumerate(all_ids) if not tid]
    if skipped:
        print("[aligner] %d token(s) fold to no model letters "
              "(e.g. pure digit runs: %s) — zero-width span each, the rest "
              "aligned normally"
              % (len(skipped), ", ".join(repr(tokens[i]) for i in skipped[:3])),
              flush=True)
    token_ids = [all_ids[i] for i in keep]

    data = np.asarray(wav, dtype=np.float32).squeeze()
    if data.ndim > 1:
        data = data.mean(axis=1)
    mono = _resample_mono(data, sample_rate, _TARGET_RATE)
    if mono.size < 320:
        return []                       # shorter than one frame: nothing to align

    sess = _session()
    _wait_for_cpu_lane(role)
    with _run_lock:
        logits = sess.run(None, {sess.get_inputs()[0].name: mono[None, :]})[0][0]
    if logits.shape[0] == 0:
        return []

    m = logits.max(axis=-1, keepdims=True)
    logp = logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))

    path = _viterbi(logp, token_ids)
    if path is None:
        print("[aligner] token sequence cannot fit the audio — "
              "segment-only degrade, timings []", flush=True)
        return []
    hit, mean_lp, share = _confidence(logp, path, token_ids)
    if hit < _MIN_LETTER_HIT:
        print(f"[aligner] low-confidence alignment (letter hit "
              f"{hit:.2f} < {_MIN_LETTER_HIT}, mean letter logp "
              f"{mean_lp:.2f}, letter frames {share:.0%}) — "
              "segment-only degrade, timings []", flush=True)
        return []
    spans = _token_spans(path, token_ids)
    if not skipped:
        return spans
    # m4: put the zero-width placeholders back at their original positions.
    # Each sits at the end of the previous aligned word, so the row order and
    # the token order still match one for one.
    out: list[tuple[float, float]] = []
    nxt = 0
    at = spans[0][0] if spans else 0.0
    for i in range(len(tokens)):
        if nxt < len(keep) and keep[nxt] == i:
            span = spans[nxt]
            out.append(span)
            at = span[1]
            nxt += 1
        else:
            out.append((at, at))
    return out
