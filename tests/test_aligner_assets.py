# -*- coding: utf-8 -*-
"""Todo-2 pin tests: the aligner asset, its licence trap, and its wiring.

Plan `forced-aligner-word-timings` todo 2. NO REAL NETWORK ACCESS: every
test here reads constants, writes throwaway bytes under `tmp_path`, or reads
the real cache read-only (the one real-file test skips when the weights are
absent). The fake-download style mirrors `tests/test_downloads.py`.
"""

from __future__ import annotations

import string

import pytest

import aligner
import downloads
from downloads import Downloads, OfflineError


def test_pin_names_the_pinned_commit_and_file():
    assert aligner.HF_REPO == "onnx-community/mms-300m-1130-forced-aligner-ONNX"
    assert len(aligner.HF_COMMIT) == 40 and int(aligner.HF_COMMIT, 16) >= 0
    assert aligner.HF_COMMIT == "2100fb247d8e43962eef24491597fbeb8b469531"
    assert aligner.ONNX_PATH == "onnx/model_quantized.onnx"
    assert aligner.HF_COMMIT in aligner.MODEL_URL
    assert aligner.MODEL_URL.endswith("/" + aligner.ONNX_PATH)


def test_pin_size_and_sha_are_measured_not_placeholders():
    assert aligner.MODEL_SIZE == 317341762
    assert len(aligner.MODEL_SHA256) == 64
    int(aligner.MODEL_SHA256, 16)  # hex, not a sentence
    assert aligner.MODEL_SHA256 == (
        "dc79e3bd48bffa9b4fb850d6195710d4eeb13e2fdf1f521eccbca512ab530254")


def test_licence_trap_weights_are_custom_not_a_literal_code():
    """D2: a literal "cc-by-nc-4.0" code would pass redistributable().

    `Licences.redistributable()` only blocks ("unknown", "custom", ""), so
    the weights MUST use code "custom" with the terms named alongside —
    and this test, not a comment, is what keeps it that way.
    """
    lic = aligner.ALIGNER_LICENCE
    assert lic.code == "custom"
    assert lic.code != "cc-by-nc-4.0"
    assert "cc-by-nc" in (lic.url + " " + lic.notes).lower()
    assert aligner.LICENCES.weights.code == "custom"
    assert aligner.LICENCES.redistributable() is False


def test_vocab_is_the_31_id_ascii_map_todo3_reads():
    """The uroman handoff, pinned: 4 specials + 26 lowercase + apostrophe."""
    assert len(aligner.VOCAB) == 31
    assert aligner.VOCAB["<blank>"] == 0
    assert aligner.VOCAB["<pad>"] == 1
    assert aligner.VOCAB["</s>"] == 2
    assert aligner.VOCAB["<unk>"] == 3
    letters = {k: v for k, v in aligner.VOCAB.items() if not k.startswith("<")}
    assert set(letters) == set(string.ascii_lowercase) | {"'"}
    assert sorted(letters.values()) == list(range(4, 31))
    assert all(len(k) == 1 and ord(k) < 128 for k in letters)  # uroman in


def test_assets_record_shape_and_engine_tag(tmp_path):
    (a,) = aligner.assets(tmp_path)
    assert a.name == aligner.MODEL_FILE
    assert a.url == aligner.MODEL_URL
    assert a.target.parent == tmp_path
    assert a.sha256 == aligner.MODEL_SHA256
    assert a.size == aligner.MODEL_SIZE
    assert a.min_size == aligner.MODEL_SIZE
    assert a.engine == "aligner"
    assert "CC-BY-NC" in a.notes


def test_missing_asset_is_not_present_and_unverified(tmp_path):
    (a,) = aligner.assets(tmp_path)
    assert a.present() is False
    (row,) = downloads.verify([a])
    assert row["present"] is False
    assert row["pinned"] is True       # pin present even when the file is not
    assert row["verified"] is False
    assert row["resumable"] is False   # no .part staged


def test_corrupt_bytes_are_never_installed(tmp_path):
    (a,) = aligner.assets(tmp_path)
    bad = bytearray(b"aligner weights (test bytes) " * 100)
    bad[100] ^= 0xFF
    a.target.write_bytes(bytes(bad))
    assert a.present() is False
    (row,) = downloads.verify([a])
    assert row["present"] is False and row["verified"] is False


def test_truncated_file_is_never_installed(tmp_path):
    (a,) = aligner.assets(tmp_path)
    a.target.write_bytes(b"half a model" * 100)
    assert a.present() is False


def test_real_cache_file_verifies_when_present():
    weights = aligner.assets()[0].target
    if not aligner.is_ready():
        pytest.skip(f"aligner weights absent at {weights}")
    (a,) = aligner.assets()
    assert a.present() is True
    (row,) = downloads.verify([a])
    assert row["pinned"] is True and row["verified"] is True
    assert row["bytes"] == aligner.MODEL_SIZE


def test_offline_mode_refuses_a_missing_asset(tmp_path, monkeypatch):
    dl = Downloads()
    dl.register(aligner.assets(tmp_path)[0])
    monkeypatch.setenv(downloads.OFFLINE_ENV, "1")
    assert downloads.offline() is True
    with pytest.raises(OfflineError):
        dl.start([aligner.MODEL_FILE])


def test_app_registers_the_aligner_asset_beside_the_engines():
    import app as app_module

    names = [a.name for a in app_module._downloads.assets("aligner")]
    assert names == [aligner.MODEL_FILE]
    assert aligner.MODEL_FILE in [a.name for a in app_module._downloads.assets()]
