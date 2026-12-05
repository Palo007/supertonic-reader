"""Regression test: NFKC-folded caps output still passes validate_text.

Stylized mathematical bold caps normalize (via NFKC) to plain ASCII by
normalize_caps; the result must be accepted by the engine's text validator.
Marked slow: triggers the full model load (~20 s, ~400 MB first download).
"""

import pytest

from caps import normalize_caps


@pytest.mark.slow
def test_nfkc_output_passes_validate_text():
    from app import engine

    text = "\U0001d407\U0001d404\U0001d40b\U0001d40b\U0001d40e"  # math bold HELLO
    out, _ = normalize_caps(text, 'en')
    ok, _unsupported = engine().tts.model.text_processor.validate_text(out)
    assert ok  # truthy, not `is True` - may be numpy.bool_
