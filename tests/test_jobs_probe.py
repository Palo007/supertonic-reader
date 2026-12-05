"""Task 2: startup MP3 capability probe tests.

Forced-missing path monkeypatches `sf.available_subtypes` to omit
`MPEG_LAYER_III` BEFORE the first `JobManager()` so the lazy-once probe
reports False with an actionable message and never surfaces a raw
System/libsndfile error.
"""

from __future__ import annotations

import numpy as np


def _dummy_synth(*args, **kwargs):
    return np.zeros(16, dtype="float32"), 0.0


def test_probe_forced_missing_mp3_reports_false(isolated_jobs, monkeypatch):
    import soundfile as sf

    import jobs

    # Reset the lazy-once flag (auto-reverted by monkeypatch teardown).
    monkeypatch.setattr(jobs, "MP3_AVAILABLE", None, raising=False)

    real_subtypes = sf.available_subtypes

    def fake_subtypes(fmt):
        if fmt == "MP3":
            # Omit MPEG_LAYER_III -> encoder missing on this host.
            return {"MPEG_LAYER_I": "MPEG Layer I"}
        return real_subtypes(fmt)

    monkeypatch.setattr(sf, "available_subtypes", fake_subtypes)

    mgr = jobs.JobManager(_dummy_synth)

    assert jobs.MP3_AVAILABLE is False
    # Job creation must not be blocked and must not raise a raw
    # System/libsndfile error even when MP3 is unavailable (Todo 5
    # fallback consumes this flag later).
    job = mgr.create("Hello world.", name="probe", lang="en",
                     voice="F1", total_steps=8, speed=1.0)
    assert job.id
    try:
        assert "System error" not in (job.error or "")
    finally:
        mgr.delete(job.id)
