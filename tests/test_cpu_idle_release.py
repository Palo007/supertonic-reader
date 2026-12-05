# -*- coding: utf-8 -*-
"""The spare CPU copy of supertonic-3 is freed after it sits unused.

It costs ~400 MB of RAM and reloads in ~1.4s. These tests pin when it may go:
only while the GPU is the main lane, only after the idle limit, never while
a synth holds it - and the app is told, so the next job warms it again.
"""

from __future__ import annotations

import time

from tests.test_supertonic_window import FakeSession, FakeTTS, make_engine

GPU = ("DmlExecutionProvider", "CPUExecutionProvider")


def idle(eng, seconds=10_000):
    eng._cpu_used = time.monotonic() - seconds


def test_an_idle_cpu_copy_is_freed_when_the_gpu_leads():
    eng = make_engine(GPU)
    told = []
    eng.on_cpu_release = lambda: told.append(True)
    idle(eng)

    assert eng.release_idle_cpu(600) is True
    assert eng._cpu is None
    assert told == [True]


def test_a_recently_used_copy_stays():
    eng = make_engine(GPU)
    eng._cpu_used = time.monotonic()

    assert eng.release_idle_cpu(600) is False
    assert eng._cpu is not None


def test_a_busy_copy_stays_even_when_old():
    eng = make_engine(GPU)
    idle(eng)
    eng._cpu.lock.acquire()
    try:
        assert eng.release_idle_cpu(600) is False
        assert eng._cpu is not None
    finally:
        eng._cpu.lock.release()


def test_cpu_only_mode_never_frees_its_only_lane():
    eng = make_engine(("CPUExecutionProvider",))
    idle(eng)

    assert eng.release_idle_cpu(600) is False
    assert eng._cpu is not None


def test_after_gpu_failures_the_cpu_is_the_main_lane_and_stays():
    eng = make_engine(GPU)
    eng.gpu_failures = 99
    idle(eng)

    assert eng.release_idle_cpu(600) is False


def test_a_cpu_synth_resets_the_idle_clock():
    eng = make_engine(GPU)
    idle(eng)
    eng.gpu_failures = 99          # force the CPU path
    eng.synthesize("ahoj svet", "F1", "sk")
    eng.gpu_failures = 0

    assert eng.release_idle_cpu(600) is False


def test_the_app_warms_again_after_a_release(monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "_cpu_warmed", True)
    app_module._supertonic.on_cpu_release()

    assert app_module._cpu_warmed is False
