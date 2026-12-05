# -*- coding: utf-8 -*-
"""`/api/config`'s `setting_defaults` must never drift from the `Settings` model.

It is built as `Settings().model_dump()` in `app.py` - never a hand-written
copy, because a hand-written copy drifts. This test is the thing that would
catch that drift: it asserts the endpoint's keys are exactly the model's field
names, and that each value equals the model default.

The second test does the same job for `clipboard.default.json`, which the app
seeds a fresh `clipboard.json` from (see `seed_runtime_files()`): every field
the model can write must have a seed value, or a fresh checkout starts missing
one.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parent.parent


def test_config_setting_defaults_are_exactly_the_model_fields():
    client = TestClient(app_module.app)
    body = client.get("/api/config").json()
    assert "setting_defaults" in body
    defaults = body["setting_defaults"]
    field_names = set(app_module.Settings.model_fields.keys())
    assert set(defaults.keys()) == field_names


def test_config_setting_defaults_equal_the_model_defaults():
    client = TestClient(app_module.app)
    defaults = client.get("/api/config").json()["setting_defaults"]
    model_defaults = app_module.Settings().model_dump()
    assert defaults == model_defaults


def test_clipboard_default_json_carries_every_settings_field():
    data = json.loads((ROOT / "clipboard.default.json").read_text(encoding="utf-8"))
    field_names = set(app_module.Settings.model_fields.keys())
    missing = field_names - set(data.keys())
    assert not missing, f"clipboard.default.json is missing: {sorted(missing)}"
