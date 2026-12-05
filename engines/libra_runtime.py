# -*- coding: utf-8 -*-
"""Batched CPU runner for Libra-TTS (the P0 "bench6" runner, cleaned up).

Why not `libra_tts.LibraTTS(backend="onnx")`: that backend runs one utterance at
a time with one session thread pool per graph, ~0.5x real time. This runner

  * keeps every utterance's talker KV cache in one preallocated block and steps
    all utterances of a group in lockstep (one talker call per frame, B rows),
  * runs the residual predictor for all rows in one batched call,
  * decodes each utterance on its own thread while the next frames are made,
  * splits a chunk of up to 8 utterances into 2 groups that run in parallel.

It reuses libra_tts only for config, tokenizer, front end, prompt and seeded
sampling, so a seed means what it means upstream. It needs the model folder
built by tools/libra/build_model.py (talker.onnx prefill, talker_step.onnx step,
predictor.onnx batched, decoder.onnx).

Measured (P0, 8-core CPU): ~2.0x real time on a long text, ~1.3x on one sentence.
Speed is the only thing that differs from upstream; wave quality was checked by
word-error rate against the original int4 build.
"""

from __future__ import annotations

import ctypes
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

#: session thread counts. "long": several utterances, two groups in parallel.
#: "single": one utterance, so the decoder (which is the tail) gets the cores.
NATIVE_LONG, NATIVE_SINGLE = 2, 4   # C predictor threads per group (measured)
NATIVE_SPIN_US = 2000   # idle workers spin this long before sleeping
#: "predictor" sizes the onnxruntime fallback, "native" the C predictor (threads per group).
PROFILES = {
    "long": dict(groups=2, talker=2, predictor=4, native=NATIVE_LONG, decoder=3, prefill=1),
    "single": dict(groups=1, talker=2, predictor=2, native=NATIVE_SINGLE, decoder=4, prefill=1),
}
MAX_BATCH = 8          # utterances generated together
CHUNK = 8              # decoder frames per call
PAUSE_SECONDS = 0.3    # silence between utterances
UTT_SECONDS = 6.0      # longest utterance. libra_tts packs sentences up to 20 s, which leaves a long
                       # text as 2-3 big utterances (two groups cannot share them, 1.6x); one
                       # sentence each fills the batch (2.4x)

_M32 = 0xFFFFFFFF


def _hash_uniform_rows(S, seeds, frames, group: int, n: int) -> np.ndarray:
    """libra_tts.sampling.hash_uniform for B rows at once: float32 [B, n] in (0, 1)."""
    with np.errstate(over="ignore"):
        h = np.array([(int(sd) * S.K_SEED + int(f) * S.K_STEP + group * S.K_GROUP) & _M32
                      for sd, f in zip(seeds, frames)], np.uint32)[:, None]
        h = S._fmix32(h)
        h = S._fmix32(h ^ (np.arange(n, dtype=np.uint32)[None] * np.uint32(S.K_TOK)))
        h = S._fmix32(h + np.uint32(0x6A09E667))
    return ((h >> np.uint32(8)).astype(np.float32) + 0.5) / float(1 << 24)


def _sample_residual_rows(S, logits, seeds, frames, group: int, s) -> np.ndarray:
    """Top-k + Gumbel pick per row. Only the top-k candidates get a hash and two logs (the rest are
    -inf and can never win); codes are identical to the full-row version, ties included."""
    x = logits.astype(np.float32) / s.sub_temperature
    k = s.sub_top_k
    B, n = x.shape
    if 0 < k < n:
        kth = np.partition(x, -k, axis=-1)[:, -k][:, None]
        r, c = np.nonzero(x >= kth)               # row-major: columns ascend within each row
        with np.errstate(over="ignore"):
            h = np.array([(int(sd) * S.K_SEED + int(f) * S.K_STEP + group * S.K_GROUP) & _M32
                          for sd, f in zip(seeds, frames)], np.uint32)
            h = S._fmix32(h)[r]
            h = S._fmix32(h ^ (c.astype(np.uint32) * np.uint32(S.K_TOK)))
            h = S._fmix32(h + np.uint32(0x6A09E667))
        u = ((h >> np.uint32(8)).astype(np.float32) + 0.5) / float(1 << 24)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = x[r, c] - np.log(-np.log(u))
        y = np.where(np.isnan(y), -np.inf, y)
        cut = np.searchsorted(r, np.arange(B + 1))
        return np.array([c[cut[i] + np.argmax(y[cut[i]:cut[i + 1]])] for i in range(B)], np.int64)
    return _sample_full_rows(S, x, seeds, frames, group)


def _sample_full_rows(S, x, seeds, frames, group: int) -> np.ndarray:
    """The plain Gumbel pick over the whole row (top-k off)."""
    u = _hash_uniform_rows(S, seeds, frames, group, x.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        y = x - np.log(-np.log(u))
    return np.argmax(np.where(np.isnan(y), -np.inf, y), axis=-1)


class _Native:
    """The C predictor (tools/libra/native/npred.c): one call makes a whole frame, 16 predictor
    steps plus the top-k Gumbel picks, bit-identical to _sample_residual_rows. The DLL holds the
    weights once per process; every concurrent group needs its own context (KV cache + threads)."""

    _dll = None

    @classmethod
    def open(cls, folder: Path, threads: int, groups: int) -> "_Native | None":
        dll, bin_ = folder / "npred.dll", folder / "pred.bin"
        if os.name != "nt" or not (dll.exists() and bin_.exists()):
            return None
        if not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):   # PF_AVX2_INSTRUCTIONS_AVAILABLE
            return None                                                # (DLL is built for x86-64-v3)
        try:
            if cls._dll is None:
                for d in os.environ.get("PATH", "").split(os.pathsep):    # mingw runtime, if not static
                    if d and os.path.isdir(d) and os.path.exists(os.path.join(d, "libwinpthread-1.dll")):
                        os.add_dll_directory(d)
                lib, vp = ctypes.CDLL(str(dll)), ctypes.c_void_p
                lib.npred_load.argtypes = [ctypes.c_char_p]
                lib.npred_ctx_new.restype = vp
                lib.npred_ctx_new.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.npred_ctx_free.argtypes = [vp]
                lib.npred_frame.argtypes = [vp, ctypes.c_int, vp, vp, vp, vp, ctypes.c_float,
                                            ctypes.c_int, vp]
                if lib.npred_load(str(bin_).encode()) != 0:
                    return None
                cls._dll = lib
            return cls(cls._dll, threads, groups)
        except (OSError, AttributeError):
            return None

    def __init__(self, lib, threads: int, groups: int):
        self.lib, self.free = lib, queue.Queue()
        self.ctxs = [lib.npred_ctx_new(threads, NATIVE_SPIN_US) for _ in range(groups)]
        for c in self.ctxs:
            self.free.put(c)

    def acquire(self):
        return self.free.get()

    def release(self, ctx) -> None:
        self.free.put(ctx)

    def frame(self, ctx, h, code0, seeds, frames, s) -> np.ndarray:
        """int64 [B, 16]: code0 and the 15 residual codes of one frame."""
        h = np.ascontiguousarray(h, np.float32)
        c0 = np.ascontiguousarray(code0, np.int64)
        sd = np.array([int(x) & _M32 for x in seeds], np.int64)     # the hash only sees them mod 2^32
        fr = np.array([int(x) & _M32 for x in frames], np.int64)
        out = np.empty((len(c0), 16), np.int64)
        if self.lib.npred_frame(ctx, len(c0), h.ctypes.data, c0.ctypes.data, sd.ctypes.data,
                                fr.ctypes.data, s.sub_temperature, s.sub_top_k, out.ctypes.data):
            raise RuntimeError("npred_frame failed")
        return out

    def close(self) -> None:
        for c in self.ctxs:
            self.lib.npred_ctx_free(c)
        self.ctxs = []

    __del__ = close


class _Row:
    """One utterance in flight."""


class _Rig:
    """The four sessions of one thread profile, plus the batched talker cache logic."""

    def __init__(self, cfg, model_dir: Path, prof: dict, share: "_Rig | None" = None):
        import onnxruntime as ort

        def sess(name: str, threads: int, custom_ops: "Path | None" = None):
            o = ort.SessionOptions()
            o.intra_op_num_threads = threads
            o.log_severity_level = 3          # the step graph's unused-initializer notice is harmless
            o.add_session_config_entry("session.intra_op.allow_spinning", "1")
            if custom_ops is not None:
                o.register_custom_ops_library(str(custom_ops))
            return ort.InferenceSession(str(model_dir / "onnx" / name), o,
                                        providers=["CPUExecutionProvider"])

        self.cfg = cfg
        self.groups = prof["groups"]
        if share is not None:
            # the talker graphs are ~0.65 GB in RAM and ~5 s to load and use the same threads in
            # both profiles, so a second profile reuses them. The predictor (~90 MB) and decoder
            # are loaded per profile: their thread counts differ, and a shared 4-thread predictor
            # cost one sentence ~4% (measured 2026-12-04)
            self.pre, self.step = share.pre, share.step
        else:
            self.pre = sess("talker.onnx", prof["prefill"])
            self.step = sess("talker_step.onnx", prof["talker"])
        self.nat = None
        if os.environ.get("LIBRA_NATIVE") != "0" and prof.get("native"):
            self.nat = _Native.open(model_dir / "native", prof["native"], prof["groups"])
        self.pred = None if self.nat else sess("predictor.onnx", prof["predictor"])
        self.dec = None
        snake = model_dir / "native" / "snake.dll"
        if (os.name == "nt" and os.environ.get("LIBRA_NATIVE") != "0" and os.environ.get("LIBRA_SNAKE") != "0"
                and snake.exists() and (model_dir / "onnx" / "decoder_snake.onnx").exists()
                and ctypes.windll.kernel32.IsProcessorFeaturePresent(40)):     # DLL is built for x86-64-v3
            try:                  # the vocoder's Snake activations as one threaded AVX2 custom op
                self.dec = sess("decoder_snake.onnx", prof["decoder"], snake)
            except Exception:     # older onnxruntime than the DLL's API level, blocked DLL ...
                self.dec = None
        if self.dec is None:
            self.dec = sess("decoder.onnx", prof["decoder"])
        t, p = cfg.talker, cfg.predictor
        self.nl, self.kvh, self.hd = t["layers"], t["kv_heads"], t["head_dim"]
        self.kp = (p["layers"], 0, p["kv_heads"], 0, p["head_dim"])
        self.ng = cfg.num_groups
        self.dec_state = [(i.name, i.shape) for i in self.dec.get_inputs()
                          if i.name not in ("codes", "start")]
        self.dec_out = ["wave"] + ["new_" + n for n, _ in self.dec_state]
        self.ok = [f"past_k{i}" for i in range(self.nl)]
        self.ov = [f"past_v{i}" for i in range(self.nl)]

    # -- talker ------------------------------------------------------------

    def prefill(self, prompt):
        P = len(prompt)
        z = np.zeros((self.nl, 1, self.kvh, 0, self.hd), np.float32)
        bias = np.triu(np.full((P, P), -np.inf, np.float32), 1)[None, None]
        feed = {"text_ids": prompt.text_ids.astype(np.int64)[None],
                "text_mask": prompt.text_mask.astype(np.float32)[None],
                "codec_ids": prompt.codec_ids.astype(np.int64)[None],
                "codec_mask": prompt.codec_mask.astype(np.float32)[None],
                "codes": np.zeros((1, 0, self.ng), np.int64), "past_k": z, "past_v": z,
                "pos": np.arange(P, dtype=np.int64)[None], "bias": bias}
        return self.pre.run(None, feed)          # h, logits, k [l,1,h,P,d], v

    def new_cache(self, pres, grow: int = 64):
        lens = np.array([k.shape[3] for k, _ in pres], np.int64)
        cap = int(lens.max()) + grow
        B = len(pres)
        KB = np.zeros((self.nl, B, self.kvh, cap, self.hd), np.float32)
        VB = np.zeros_like(KB)
        for i, (k, v) in enumerate(pres):
            KB[:, i:i + 1, :, :k.shape[3]] = k
            VB[:, i:i + 1, :, :k.shape[3]] = v
        return [KB, VB, lens]

    @staticmethod
    def select(c, keep):
        return [np.ascontiguousarray(c[0][:, keep]), np.ascontiguousarray(c[1][:, keep]), c[2][keep]]

    def step_talker(self, codes, c):
        KB, VB, lens = c
        B, cap = codes.shape[0], KB.shape[3]
        if lens.max() + 1 > cap:
            ext = np.zeros(KB.shape[:3] + (64, KB.shape[4]), np.float32)
            KB = np.concatenate([KB, ext], 3)
            VB = np.concatenate([VB, ext], 3)
            cap += 64
            c[0], c[1] = KB, VB
        bias = np.zeros((B, 1, 1, cap + 1), np.float32)
        bias[:, 0, 0, :cap][np.arange(cap)[None] >= lens[:, None]] = -np.inf
        feed = {"text_ids": np.zeros((B, 0), np.int64), "text_mask": np.zeros((B, 0), np.float32),
                "codec_ids": np.zeros((B, 0), np.int64), "codec_mask": np.zeros((B, 0), np.float32),
                "codes": codes[:, None, :].astype(np.int64), "pos": lens[:, None], "bias": bias}
        for i in range(self.nl):
            feed[self.ok[i]] = KB[i]
            feed[self.ov[i]] = VB[i]
        r = self.step.run(None, feed)
        ar = np.arange(B)
        for i in range(self.nl):
            KB[i][ar, :, lens] = r[2 + 2 * i][:, :, 0]
            VB[i][ar, :, lens] = r[3 + 2 * i][:, :, 0]
        c[2] = lens + 1
        return r[0], r[1]                        # h [B,D], logits [B,V]


class LibraRuntime:
    """Text runs in, 24 kHz float32 out. Sessions load on first use, per thread profile."""

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self._cfg = self._tok = self._front = None
        self._rigs: dict[str, _Rig] = {}
        self._lock = threading.Lock()
        self._ex: ThreadPoolExecutor | None = None

    # -- loading -----------------------------------------------------------

    def _frontend(self):
        if self._cfg is None:
            from libra_tts.config import Config
            from libra_tts.frontend import FrontEnd
            from libra_tts.prompt import Tokenizer
            cfg = Config(str(self.model_dir))
            tok = Tokenizer(cfg)
            self._tok, self._front, self._cfg = tok, FrontEnd(cfg, tok), cfg
        return self._cfg, self._tok, self._front

    @property
    def cfg(self):
        return self._frontend()[0]

    def is_loaded(self) -> bool:
        return bool(self._rigs)

    def load(self, profile: str = "long") -> None:
        self._frontend()
        self._rig(profile)

    def _rig(self, profile: str) -> _Rig:
        rig = self._rigs.get(profile)
        if rig is None:
            with self._lock:
                rig = self._rigs.get(profile)
                if rig is None:
                    share = next(iter(self._rigs.values()), None)
                    rig = _Rig(self._frontend()[0], self.model_dir, PROFILES[profile], share)
                    self._rigs[profile] = rig
                    if self._ex is None:
                        self._ex = ThreadPoolExecutor(16)
        return rig

    # -- the work ----------------------------------------------------------

    @staticmethod
    def _utterances(front, cfg, text: str, lg: str) -> list:
        """front.utterances() with a shorter packing limit (same tag and text handling)."""
        import re
        import libra_tts.frontend as fe
        if lg in ("ja", "zh"):
            return front.utterances(text, lg)
        text = re.sub(r"(<[^<>]{1,40}>)(?=\S)", r"\1 ", text)
        cps = cfg.language(lg)["chars_per_second"]
        out = fe.split_utterances(" ".join(text.split()), cps, UTT_SECONDS)
        return [front.en.apply(u) if lg == "en" else u for u in out]

    def synthesize(self, runs: Sequence[tuple[str, str]], voice: str, seed: int = 0,
                   style: str | None = None, pace: str | None = None,
                   gap: float = PAUSE_SECONDS) -> np.ndarray:
        """`runs`: [(text, lang), ...], lang an ISO code Libra speaks. Each text is cut
        into utterances by libra_tts' front end; utterances are read in order,
        `gap` seconds apart. Returns float32 samples at `cfg.sample_rate`."""
        from libra_tts.api import end_run_on
        from libra_tts.prompt import build_prompt

        cfg, tok, front = self._frontend()
        utts = [(lg, u) for text, lg in runs for u in self._utterances(front, cfg, text, lg)]
        if not utts:
            return np.zeros(0, np.float32)
        instruction = cfg.style_text(style, pace)
        style_ids = tok.encode_style(instruction) if instruction else None
        prompts = [build_prompt(cfg, front.encode(u, lg), voice, lg, style_ids) for lg, u in utts]
        est = [len(u) / cfg.language(lg)["chars_per_second"] * cfg.frame_rate for lg, u in utts]
        caps = [min(cfg.max_frames, int(e * 2.5) + 75) for e in est]
        seeds = [(seed * 1000003 + 7919 * i) & 0x7FFFFFFF for i in range(len(utts))]
        rig = self._rig("single" if len(utts) == 1 else "long")

        waves: list = []
        for a in range(0, len(utts), MAX_BATCH):
            P, S_, C = prompts[a:a + MAX_BATCH], seeds[a:a + MAX_BATCH], caps[a:a + MAX_BATCH]
            if rig.groups == 1 or len(P) == 1:
                waves += self._generate(rig, P, S_, C)
                continue
            # longest first, dealt round-robin, so both groups carry similar work
            order = sorted(range(len(P)), key=lambda i: -C[i])
            gs = [order[g::rig.groups] for g in range(rig.groups) if order[g::rig.groups]]
            with ThreadPoolExecutor(len(gs)) as ex2:
                outs = list(ex2.map(lambda g: self._generate(
                    rig, [P[i] for i in g], [S_[i] for i in g], [C[i] for i in g]), gs))
            tmp = [None] * len(P)
            for g, o in zip(gs, outs):
                for i, w in zip(g, o):
                    tmp[i] = w
            waves += tmp

        pause = np.zeros(int(gap * cfg.sample_rate), np.float32)
        parts: list = []
        for w, e in zip(waves, est):
            parts += [end_run_on(w, e, cfg.sample_rate, cfg.frame_rate), pause]
        return np.concatenate(parts[:-1]).astype(np.float32, copy=False)

    @staticmethod
    def _frame_ort(S, rig: _Rig, H, c0s, alive, s) -> np.ndarray:
        """One frame through onnxruntime: 16 predictor calls, codes sampled in numpy."""
        B = len(alive)
        k = v = np.zeros((rig.kp[0], B, rig.kp[2], 0, rig.kp[4]), np.float32)
        code = np.array(c0s, np.int64)
        # position 0 (talker hidden) primes the predictor; position g gives code g
        _, k, v = rig.pred.run(None, {"h": H, "code": code, "past_k": k, "past_v": v})
        cols, sd, fr = [code], [r.seed for r in alive], [r.f for r in alive]
        for g in range(1, rig.ng):
            lg, k, v = rig.pred.run(None, {"h": H, "code": code, "past_k": k, "past_v": v})
            code = _sample_residual_rows(S, lg, sd, fr, g, s).astype(np.int64)
            cols.append(code)
        return np.stack(cols, 1)

    def _generate(self, rig: _Rig, prompts, seeds, caps) -> list:
        """Waveforms for a group of utterances generated in lockstep."""
        import libra_tts.sampling as S

        cfg = self._cfg
        s = cfg.sampling
        eos, NG = cfg.codec_ids["eos"], cfg.num_groups

        def start(i):
            r = _Row()
            r.seed, r.cap, r.f = seeds[i], caps[i], 0
            r.h, r.lg, r.k, r.v = rig.prefill(prompts[i])
            r.seen = np.zeros(r.lg.shape[-1], bool)
            r.buf, r.res, r.Q, r.err = [], [], queue.Queue(), None

            def work():
                state = {nm: np.zeros(sh, np.float32) for nm, sh in rig.dec_state}
                st = 0
                try:
                    while True:
                        c = r.Q.get()
                        if c is None:
                            break
                        o = rig.dec.run(rig.dec_out, {"codes": c[None],
                                                      "start": np.array([st], np.int64), **state})
                        st += c.shape[0]
                        r.res.append(o[0][0])
                        state = dict(zip((nm for nm, _ in rig.dec_state), o[1:]))
                except BaseException as e:        # surfaced after the join
                    r.err = e
                    while r.Q.get() is not None:   # keep draining so the producer never blocks
                        pass

            r.th = threading.Thread(target=work, daemon=True)
            r.th.start()
            return r

        rows = list(self._ex.map(start, range(len(prompts))))
        nat = rig.nat.acquire() if rig.nat else None
        try:
            alive = list(rows)
            cache = rig.new_cache([(r.k, r.v) for r in rows])
            H = np.concatenate([r.h for r in rows], 0)
            LG = np.concatenate([r.lg for r in rows], 0)
            for r in rows:
                r.k = r.v = None
            while alive:
                c0s, keep = [], []
                for j, r in enumerate(alive):
                    c0 = S.sample(S.first_code(LG[j], r.seen, r.f, s, eos, cfg.suppressed), r.seed, r.f, 0)
                    if c0 == eos or r.f >= r.cap:
                        if r.buf:
                            r.Q.put(np.clip(np.array(r.buf, np.int64), 0, None))
                            r.buf = []
                        r.Q.put(None)
                        r.done = True
                        continue
                    r.seen[c0] = True
                    c0s.append(c0)
                    keep.append(j)
                if not keep:
                    alive = []
                    break
                if len(keep) < len(alive):
                    cache = rig.select(cache, keep)
                    H = H[keep]
                    alive = [alive[j] for j in keep]
                B = len(alive)
                if nat is not None:
                    Cc = rig.nat.frame(nat, H, c0s, [r.seed for r in alive], [r.f for r in alive], s)
                else:
                    Cc = self._frame_ort(S, rig, H, c0s, alive, s)
                for j, r in enumerate(alive):
                    r.buf.append(Cc[j])
                    r.f += 1
                    if len(r.buf) == CHUNK:
                        r.Q.put(np.clip(np.array(r.buf, np.int64), 0, None))
                        r.buf = []
                H, LG = rig.step_talker(Cc, cache)
        finally:
            if nat is not None:
                rig.nat.release(nat)
            for r in rows:                         # an error above must not strand a decoder thread
                if not getattr(r, "done", False):
                    r.Q.put(None)
            for r in rows:
                r.th.join()
        for r in rows:
            if r.err is not None:
                raise r.err
        return [np.concatenate(r.res).astype(np.float32) if r.res else np.zeros(0, np.float32)
                for r in rows]
