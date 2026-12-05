# -*- coding: utf-8 -*-
"""A long job runs two segments at once, one per engine.

One ONNX session is not safe for parallel use, but the GPU session and the CPU
session are independent. So a job drives both: lane one on the GPU, lane two
on the CPU. Measured per 1500-character segment: ~32s on the GPU and ~62s on
the CPU, so running both is worth about 1.5x on throughput.

The cost is preview latency, and that is what `cpu_lane_open` is for. An ONNX
call cannot be handed back once it has started, so the only way for lane two
to yield the CPU engine is to not *start* a segment. The gate is asked before
every segment.

`JobManager` takes both as optional callbacks, so a manager built the old way
still runs exactly one lane.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import jobs as jobs_module

# Long enough to prove two lanes overlap, short enough to be a test.
SYNTH = 0.3
PATIENCE = 20.0


class Lane:
    """A synth callback that records what it did and when."""

    def __init__(self, name: str, delay: float = SYNTH):
        self.name = name
        self.delay = delay
        self.texts: list[str] = []
        self.busy = 0
        # Which segment a lane gets depends on thread timing, so a lane that
        # is meant to fail fails on whatever it is handed.
        self.always_fails = False
        self._lock = threading.Lock()

    def __call__(self, text, voice=None, lang=None, total_steps=None, speed=None):
        with self._lock:
            self.busy += 1
        try:
            time.sleep(self.delay)
            if self.always_fails:
                raise RuntimeError(f"{self.name} failed on {text}")
            with self._lock:
                self.texts.append(text)
            return np.zeros(4410, dtype="float32"), 0.5
        finally:
            with self._lock:
                self.busy -= 1


def watch_overlap(a: Lane, b: Lane, stop: threading.Event) -> list[int]:
    """Sample how many lanes are mid-synth, so overlap is observed, not assumed."""
    seen: list[int] = []

    def poll():
        while not stop.is_set():
            seen.append(a.busy + b.busy)
            time.sleep(0.02)

    threading.Thread(target=poll, daemon=True).start()
    return seen


@pytest.fixture
def manager(tmp_path, monkeypatch):
    """Build a JobManager against an isolated jobs dir. Real jobs/ untouched."""
    isolated = tmp_path / "jobs"
    isolated.mkdir()
    monkeypatch.setattr(jobs_module, "JOBS_DIR", isolated)
    assert "pytest" in str(jobs_module.JOBS_DIR).lower()

    def build(**kw):
        return jobs_module.JobManager(**kw)

    return build


def make_job(n: int, ident: str = "twolane01"):
    job = jobs_module.Job(
        id=ident, name="two lanes", lang="en", voice="F1",
        total_steps=8, speed=1.0,
        segments=[f"segment {i}." for i in range(n)],
    )
    job.parts_dir.mkdir(parents=True, exist_ok=True)
    job.save()
    return job


# --------------------------------------------------------------------------
# The one that proves the feature.
# --------------------------------------------------------------------------

def test_both_lanes_synthesize_at_the_same_time(manager):
    gpu, cpu = Lane("gpu"), Lane("cpu")
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=lambda: True)
    job = make_job(6)

    stop = threading.Event()
    samples = watch_overlap(gpu, cpu, stop)
    t0 = time.time()
    mgr._process(job)
    wall = time.time() - t0
    stop.set()

    assert job.status == "done"
    assert max(samples) == 2, "the lanes never overlapped; this is still one lane"
    assert cpu.texts, "the second lane did no work at all"
    assert gpu.texts, "the first lane did no work at all"
    # 6 segments x 0.3s = 1.8s on one lane. Two lanes must beat that clearly.
    assert wall < 6 * SYNTH * 0.8, f"two lanes were no faster: {wall:.2f}s"


def test_every_segment_is_done_exactly_once(manager):
    gpu, cpu = Lane("gpu"), Lane("cpu")
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=lambda: True)
    job = make_job(8)

    mgr._process(job)

    both = gpu.texts + cpu.texts
    assert sorted(both) == sorted(job.segments), "a segment was skipped or doubled"
    assert len(both) == len(set(both)), "a segment was synthesized twice"
    assert job.done == 8
    assert all(jobs_module._part_ok(job.part_path(i)) for i in range(8))


# --------------------------------------------------------------------------
# The gate: lane two yields the CPU engine to previews.
# --------------------------------------------------------------------------

def test_a_closed_gate_keeps_the_second_lane_off_the_cpu(manager):
    gpu, cpu = Lane("gpu"), Lane("cpu")
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=lambda: False)
    job = make_job(4)

    mgr._process(job)

    assert job.status == "done"
    assert cpu.texts == [], "the second lane took the CPU while the gate was shut"
    assert sorted(gpu.texts) == sorted(job.segments), "lane one must carry all of it"


def test_the_second_lane_comes_back_when_the_gate_reopens(manager, monkeypatch):
    monkeypatch.setattr(jobs_module, "LANE_RECHECK", 0.05)
    gpu, cpu = Lane("gpu"), Lane("cpu")
    open_gate = threading.Event()
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=open_gate.is_set)
    job = make_job(10)

    def reopen():
        time.sleep(SYNTH * 1.5)
        open_gate.set()

    threading.Thread(target=reopen, daemon=True).start()
    mgr._process(job)

    assert job.status == "done"
    assert cpu.texts, "the second lane never restarted after the gate reopened"
    assert sorted(gpu.texts + cpu.texts) == sorted(job.segments)


def test_no_gate_means_the_lane_always_runs(manager):
    """cpu_lane_open=None is 'no politeness needed', not 'never run'."""
    gpu, cpu = Lane("gpu"), Lane("cpu")
    mgr = manager(synth=gpu, synth_cpu=cpu)
    job = make_job(6)

    mgr._process(job)

    assert cpu.texts, "with no gate the second lane must still run"


# --------------------------------------------------------------------------
# The old shape still works, and failures still surface.
# --------------------------------------------------------------------------

def test_one_lane_by_default(manager):
    """A manager built the old way must behave exactly as before: no overlap."""
    gpu = Lane("gpu")
    mgr = manager(synth=gpu)
    job = make_job(4)

    stop = threading.Event()
    samples = watch_overlap(gpu, Lane("unused"), stop)
    mgr._process(job)
    stop.set()

    assert job.status == "done"
    assert max(samples) == 1, "a second lane appeared without being asked for"
    assert sorted(gpu.texts) == sorted(job.segments)


def test_a_failure_in_the_second_lane_reaches_the_job(manager):
    # A slow first lane guarantees the second one gets a segment to fail on.
    gpu, cpu = Lane("gpu", delay=SYNTH * 3), Lane("cpu", delay=0.02)
    cpu.always_fails = True
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=lambda: True)
    job = make_job(6)

    with pytest.raises(RuntimeError, match="cpu failed"):
        mgr._process(job)

    assert job.status != "done", "a failed lane must not leave the job done"


def test_the_first_lane_stops_when_the_second_one_fails(manager):
    """Neither lane keeps grinding after the other has given up."""
    gpu, cpu = Lane("gpu", delay=SYNTH), Lane("cpu", delay=0.02)
    cpu.always_fails = True
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=lambda: True)
    job = make_job(20)

    with pytest.raises(RuntimeError):
        mgr._process(job)

    # 20 segments; both lanes must have abandoned the rest, not finished them.
    assert len(gpu.texts) + len(cpu.texts) < 20


def test_cancel_pauses_both_lanes(manager):
    gpu, cpu = Lane("gpu"), Lane("cpu")
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=lambda: True)
    job = make_job(20)
    mgr._jobs[job.id] = job
    mgr._cancel.add(job.id)

    mgr._process(job)

    assert job.status == "paused"
    assert len(gpu.texts) + len(cpu.texts) < 20, "a lane ignored the cancel"


def test_resume_racing_pause_finalisation_is_not_overwritten(manager):
    """resume() can land while `_process` is still blocked in `helper.join()`
    waiting for the other lane's in-flight segment. The resume must win: the
    job must not be left "paused" with nothing queued to run it again.
    """
    gpu_gate = threading.Event()
    cpu_gate = threading.Event()
    calls: list[str] = []
    calls_lock = threading.Lock()

    def gpu_synth(text, **kw):
        with calls_lock:
            calls.append("gpu:" + text)
        gpu_gate.wait(PATIENCE)
        return np.zeros(4410, dtype="float32"), 0.5

    def cpu_synth(text, **kw):
        with calls_lock:
            calls.append("cpu:" + text)
        cpu_gate.wait(PATIENCE)
        return np.zeros(4410, dtype="float32"), 0.5

    mgr = manager(synth=gpu_synth, synth_cpu=cpu_synth, cpu_lane_open=lambda: True)
    job = make_job(4)
    mgr._jobs[job.id] = job

    def race():
        deadline = time.time() + PATIENCE
        while len(calls) < 2 and time.time() < deadline:
            time.sleep(0.01)
        mgr.cancel(job.id)
        gpu_gate.set()           # gpu notices the cancel, pauses, joins
        time.sleep(0.1)          # let _process reach helper.join()
        mgr.resume(job.id)       # races the still-blocked cpu lane's finish
        cpu_gate.set()           # let cpu's in-flight segment finish

    threading.Thread(target=race, daemon=True).start()
    mgr._process(job)

    assert job.status != "paused", "resume() was overwritten; job is orphaned"


def test_a_resumed_job_only_redoes_the_missing_parts(manager):
    gpu, cpu = Lane("gpu"), Lane("cpu")
    mgr = manager(synth=gpu, synth_cpu=cpu, cpu_lane_open=lambda: True)
    job = make_job(6)

    mgr._process(job)
    assert job.status == "done"

    # Throw two parts away and run it again.
    job.part_path(2).unlink()
    job.part_path(4).unlink()
    gpu.texts.clear()
    cpu.texts.clear()
    mgr._process(job)

    assert sorted(gpu.texts + cpu.texts) == ["segment 2.", "segment 4."]
    assert job.done == 6
