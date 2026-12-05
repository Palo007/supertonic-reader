# -*- coding: utf-8 -*-
"""The extension's copy of the word cursor must not drift from the page's.

`extension/word-estimate.js` is a verbatim copy of the block between
`==word-estimate-start==` / `==word-estimate-end==` in `static/index.html`
(see `tests/test_word_estimate_js.py`, which runs that block under node
against cases `overlay.py` generated). This test only guards the copy: byte
for byte, so a hand-edit to one and not the other fails here instead of
leaving three cursors that can disagree.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")
EXTENSION = (HERE / "extension" / "word-estimate.js").read_text(encoding="utf-8")


def _block(text: str) -> str:
    start = text.index("/* ==word-estimate-start== */")
    end = text.index("/* ==word-estimate-end== */")
    return text[start:end]


def test_the_extension_marks_the_block_for_extraction():
    block = _block(EXTENSION)
    for fn in ("wordShare", "wordEstimateRows"):
        assert f"function {fn}(" in block
    for name in ("WORD_HEAD_TRIM", "WORD_TAIL_TRIM", "WORD_BASE"):
        assert name in block


def test_the_extension_copy_is_byte_identical_to_the_page():
    assert _block(EXTENSION) == _block(PAGE)
