# -*- coding: utf-8 -*-
"""The preview lane: a preview must never queue behind a long-text job.

One lock used to guard every call into the ONNX session, so while a job
synthesized a segment the Quick tab could not speak at all - up to about 32
seconds for a 1500-character segment. The lock now lives on the `Engine`, and
`synthesize(role=...)` decides who waits:

* `JOB` takes the GPU lock and blocks on it.
* `PREVIEW` takes the GPU lock only if it is free, and runs on the CPU engine
  instead of queueing.

Nothing here needs a GPU or the real model: `Engine`, `audio_cache` and
`using_gpu` are all replaced with stand-ins on the Supertonic adapter, which
owns them since roadmap item 7. The locks under test are real.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module

# How long a stand-in job holds the GPU. Long enough that "the preview waited"
# and "the preview did not wait" cannot be confused, short enough to be a test.
HOLD = 2.0
# Every blocking wait in this file is bounded, so a real deadlock fails the
# test instead of hanging the suite.
PATIENCE = 10.0


class FakeEngine:
    """An Engine-shaped stand-in with a real lock and no model.

    Its `synthesize` asserts it is running under *this* engine's lock, which
    is what turns "took the wrong lock" from a silent bug into a failure.
    """

    def __init__(self, name: str):
        self.name = name
        self.lock = threading.Lock()
        self.calls: list[str] = []
        self.fail: Exception | None = None
        # The adapter measures each piece's unicode-id count through
        # tts.model.text_processor before speaking it (the attention-window
        # guard), so the stand-in carries a char-level processor like the
        # real one: one id per character.
        self.tts = SimpleNamespace(
            model=SimpleNamespace(text_processor=self._ids),
            synthesize=self._synthesize)

    def _ids(self, texts, lang):
        n = max(0, len(texts[0]))
        return np.zeros((1, n), dtype="int64"), np.ones((1, 1, n), dtype="float32")

    def style(self, voice: str):
        return object()

    def _synthesize(self, text, voice_style=None, lang=None,
                    total_steps=None, speed=None):
        assert self.lock.locked(), f"{self.name} synthesized without its own lock"
        if self.fail is not None:
            raise self.fail
        self.calls.append(text)
        return np.zeros(4410, dtype="float32"), 0.1


class NoCache:
    """A cache that always misses, so every call reaches an engine."""

    def key_for(self, *args, **kwargs):
        return "test-key"

    def get(self, key):
        return None

    def put(self, key, wav, rate):
        return None


@pytest.fixture
def lanes(monkeypatch):
    """Two stand-in engines wired into app.py, with the GPU switched on."""
    gpu = FakeEngine("GPU (DirectML)")
    cpu = FakeEngine("CPU")
    # The sessions, the lock choice and the failure count belong to the
    # Supertonic adapter now, so that is what has to be stood in for. The
    # cache is still the app's, because the router owns it.
    eng = app_module._supertonic
    monkeypatch.setattr(eng, "session", lambda: gpu)
    monkeypatch.setattr(eng, "cpu_session", lambda: cpu)
    monkeypatch.setattr(eng, "using_gpu", lambda: True)
    # the adapter counts GPU failures on itself; keep it per-test.
    monkeypatch.setattr(eng, "gpu_failures", 0)
    monkeypatch.setattr(app_module, "audio_cache", NoCache())
    return gpu, cpu


@contextlib.contextmanager
def busy(engine: FakeEngine):
    """Hold `engine`'s lock from another thread, the way a job would."""
    holding = threading.Event()
    release = threading.Event()

    def hold():
        with engine.lock:
            holding.set()
            release.wait(PATIENCE)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holding.wait(PATIENCE), "the holder thread never took the lock"
    try:
        yield
    finally:
        release.set()
        thread.join(PATIENCE)


def speak(role: str, text: str = "ahoj"):
    return app_module.synthesize(text, "M4", "sk", 16, 1.0, role=role)


def call_in_thread(role: str):
    """Start `synthesize` on its own thread; return (thread, done, result)."""
    done = threading.Event()
    result: dict = {}

    def run():
        try:
            result["value"] = speak(role)
        except BaseException as exc:            # a failure must not hang the test
            result["error"] = exc
        finally:
            done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, done, result


# --------------------------------------------------------------------------
# 3. The one that proves the feature.
# --------------------------------------------------------------------------

def test_preview_runs_on_the_cpu_while_a_job_holds_the_gpu(lanes):
    gpu, cpu = lanes

    with busy(gpu):
        t0 = time.time()
        _wav, _dur, _elapsed, backend = speak(app_module.PREVIEW)
        waited = time.time() - t0

    assert backend == "CPU"
    assert cpu.calls == ["ahoj"]
    assert gpu.calls == [], "the preview queued for the GPU instead of diverting"
    assert waited < HOLD / 2, f"the preview waited {waited:.2f}s for the holder"


# --------------------------------------------------------------------------
# 1, 2, 4, 6, 7.
# --------------------------------------------------------------------------

def test_every_session_has_its_own_lock(monkeypatch):
    """A lock per session, not one global. Built without loading a model.

    `Engine` became `engines.supertonic.Session` at roadmap item 7. The rule
    it enforces did not change: one lock each, or a preview could never run on
    the CPU while a job holds the GPU.
    """
    import engines.supertonic as st

    monkeypatch.setattr(st, "TTS", lambda **kw: object())

    gpu = st.Session(["DmlExecutionProvider"])
    cpu = st.Session(["CPUExecutionProvider"])

    assert gpu.lock is not cpu.lock
    for module in (app_module, st):
        assert not hasattr(module, "_infer_lock"), (
            "a shared inference lock is back; the preview lane needs one per session")

    # Holding one must leave the other free, or a preview could never divert.
    with gpu.lock:
        assert cpu.lock.acquire(blocking=False)
        cpu.lock.release()


def test_preview_uses_the_gpu_when_it_is_free(lanes):
    gpu, cpu = lanes

    _wav, _dur, _elapsed, backend = speak(app_module.PREVIEW)

    assert backend == "GPU (DirectML)"
    assert gpu.calls == ["ahoj"]
    assert cpu.calls == [], "a free GPU was skipped; previews would be 2x slower"


def test_a_job_waits_for_the_gpu_and_never_diverts(lanes):
    gpu, cpu = lanes

    with busy(gpu):
        thread, done, result = call_in_thread(app_module.JOB)
        # Still blocked: a job must not answer while the lock is held.
        assert not done.wait(0.5), "the job did not wait for the GPU"
        assert cpu.calls == [], "the job diverted to the CPU"

    assert done.wait(PATIENCE), "the job never finished after the GPU was freed"
    thread.join(PATIENCE)
    assert "error" not in result, result.get("error")
    assert result["value"][3] == "GPU (DirectML)"
    assert gpu.calls == ["ahoj"]
    assert cpu.calls == []


def test_gpu_failure_falls_back_under_the_cpu_engines_lock(lanes):
    gpu, cpu = lanes
    gpu.fail = RuntimeError("the parameter is incorrect")

    _wav, _dur, _elapsed, backend = speak(app_module.JOB)

    assert backend == "CPU"
    assert cpu.calls == ["ahoj"]        # FakeEngine asserted its own lock was held
    assert app_module._supertonic.gpu_failures == 1
    assert not gpu.lock.locked(), "the GPU lock was not released after the failure"


def test_no_deadlock_once_the_gpu_is_disabled(lanes, monkeypatch):
    """Both lanes share the CPU engine then. Degraded, but it must not lock up."""
    _gpu, cpu = lanes
    monkeypatch.setattr(app_module._supertonic, "using_gpu", lambda: False)

    runs = [call_in_thread(role) for role in
            (app_module.PREVIEW, app_module.JOB, app_module.PREVIEW)]

    for thread, done, result in runs:
        assert done.wait(PATIENCE), "a lane never finished: deadlock or starvation"
        thread.join(PATIENCE)
        assert "error" not in result, result.get("error")
        assert result["value"][3] == "CPU"

    assert len(cpu.calls) == 3
    assert not cpu.lock.locked()


# --------------------------------------------------------------------------
# 5. Both call sites, because a rule wired into one of two is this repo's
#    known failure mode.
# --------------------------------------------------------------------------

@pytest.fixture
def captured_role(monkeypatch):
    """Replace synthesize() and record the `role` each caller passed."""
    seen: list = []

    def fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        seen.append(role)
        return np.zeros(4410, dtype="float32"), 0.1, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", fake)
    # clean_text reaches into the real engine's text validator; not under test.
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    # and the warm-up would load a real CPU model in the background.
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)
    return seen


def test_speak_route_asks_for_the_preview_lane(captured_role, tmp_path, monkeypatch,
                                               isolated_dict):
    settings = tmp_path / "clipboard.json"
    settings.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)

    client = TestClient(app_module.app)
    resp = client.post("/api/speak",
                       json={"text": "ahoj", "voice": "M4", "lang": "sk"})

    assert resp.status_code == 200, resp.text
    assert captured_role == [app_module.PREVIEW]


def test_job_synth_keeps_the_job_lane(captured_role):
    app_module._synth_for_job("ahoj", "M4", "sk", 16, 1.0)

    assert captured_role == [app_module.JOB], (
        "a job asked for the preview lane; it would divert to the CPU")


def test_a_running_job_warms_the_cpu_engine(monkeypatch):
    """The first diverted preview must not also pay the 1.7s model load."""
    built = threading.Event()

    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    monkeypatch.setattr(
        app_module, "synthesize",
        lambda *a, **kw: (np.zeros(4410, dtype="float32"), 0.1, 0.01, "CPU"))
    monkeypatch.setattr(app_module, "_cpu_warmed", False)
    monkeypatch.setattr(app_module, "cpu_engine", built.set)

    app_module._synth_for_job("ahoj", "M4", "sk", 16, 1.0)

    assert built.wait(PATIENCE), "a running job did not warm the CPU engine"


# --------------------------------------------------------------------------
# The job's second lane, and the gate that keeps it polite.
# --------------------------------------------------------------------------

def test_the_second_job_lane_never_touches_the_gpu(lanes):
    """JOB_CPU skips the GPU even when it is completely free.

    Lane one is already on the GPU. If lane two took it too, the two lanes
    would just queue on one session and the whole point would be lost.
    """
    gpu, cpu = lanes

    _wav, _dur, _elapsed, backend = speak(app_module.JOB_CPU)

    assert backend == "CPU"
    assert cpu.calls == ["ahoj"]
    assert gpu.calls == [], "the second lane took the GPU from the first one"


def test_the_second_lane_does_not_count_gpu_failures(lanes):
    """It never calls the GPU, so it can never blame it."""
    gpu, _cpu = lanes
    gpu.fail = RuntimeError("should never be reached")

    speak(app_module.JOB_CPU)

    assert app_module._supertonic.gpu_failures == 0


def test_the_gate_shuts_for_a_preview_and_opens_again(monkeypatch):
    """cpu_lane_open() is the whole politeness mechanism. Prove both edges."""
    monkeypatch.setattr(app_module, "_last_preview", 0.0)
    monkeypatch.setattr(app_module, "PREVIEW_QUIET", 0.2)

    assert app_module.cpu_lane_open(), "with no preview yet the lane may run"

    app_module.note_preview()
    assert not app_module.cpu_lane_open(), "the lane kept the CPU during a preview"

    time.sleep(0.3)
    assert app_module.cpu_lane_open(), "the lane never got the CPU back"


def test_the_speak_route_shuts_the_gate(captured_role, tmp_path, monkeypatch,
                                        isolated_dict):
    settings = tmp_path / "clipboard.json"
    settings.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(app_module, "SETTINGS_PATH", settings)
    monkeypatch.setattr(app_module, "_last_preview", 0.0)
    monkeypatch.setattr(app_module, "PREVIEW_QUIET", 60.0)

    client = TestClient(app_module.app)
    resp = client.post("/api/speak",
                       json={"text": "ahoj", "voice": "M4", "lang": "sk"})

    assert resp.status_code == 200, resp.text
    assert not app_module.cpu_lane_open(), \
        "a preview must push a running job off the CPU engine"


def test_the_second_lane_callback_asks_for_the_right_role(monkeypatch):
    seen: list = []

    def fake(text, voice, lang, total_steps, speed, role=app_module.JOB, **_kw):
        seen.append(role)
        return np.zeros(4410, dtype="float32"), 0.1, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", fake)
    monkeypatch.setattr(app_module, "clean_text", lambda text, eng=None: (text, []))
    monkeypatch.setattr(app_module, "warm_cpu_engine", lambda: None)

    app_module._synth_for_job_cpu("ahoj", "M4", "sk", 16, 1.0)
    app_module._synth_for_job("ahoj", "M4", "sk", 16, 1.0)

    assert seen == [app_module.JOB_CPU, app_module.JOB], \
        "the two job lanes must ask for different engines"


def test_the_job_manager_is_wired_with_both_lanes(monkeypatch):
    """The manager the app builds must actually have a second lane and a gate."""
    import jobs as jobs_module

    built: dict = {}

    class FakeManager:
        def __init__(self, synth, synth_cpu=None, cpu_lane_open=None,
                     rate_for=None, one_lane_for=None):
            built["synth"] = synth
            built["synth_cpu"] = synth_cpu
            built["gate"] = cpu_lane_open
            built["rate_for"] = rate_for

    monkeypatch.setattr(app_module, "JobManager", FakeManager)
    monkeypatch.setattr(app_module, "_jobs", None)
    monkeypatch.setattr(jobs_module, "MP3_AVAILABLE", True, raising=False)

    app_module.jobs()

    assert built["synth"] is app_module._synth_for_job
    assert built["synth_cpu"] is app_module._synth_for_job_cpu, \
        "the app built a one-lane job manager; long text would not use the CPU"
    assert built["gate"] is app_module.cpu_lane_open, \
        "the second lane has no gate; previews would queue behind it"
    assert built["rate_for"] is app_module.rate_for, (
        "the job manager has no rate hook; a 22050 Hz Piper job would be "
        "written at 44100 and come out sounding like a chipmunk")
