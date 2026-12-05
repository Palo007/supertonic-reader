"""Long text: the Gemini limit line (pure helper run in node, plus wiring)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).parent.parent / "static" / "index.html").read_text(encoding="utf-8")
requires_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

USAGE = {"day": "2026-11-08", "limit": 10,
         "used": {"lite": 3, "flash": 10},
         "models": [{"id": "lite", "label": "3.8 Flash Lite (cheaper)"},
                    {"id": "flash", "label": "3.8 Flash (best)"}]}


def _run(tmp_path, *args):
    start = HTML.index("const GEM_CHARS_PER_REQUEST")
    end = HTML.index("function gemTextChars()")
    js = HTML[start:end] + f"\nconsole.log(JSON.stringify(gemQuotaText(...{json.dumps(list(args))})));"
    f = tmp_path / "h.js"
    f.write_text(js, encoding="utf-8")
    r = subprocess.run([shutil.which("node"), str(f)], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@requires_node
def test_line_counts_left_requests_and_text_needs(tmp_path):
    s = _run(tmp_path, USAGE, 20000, "lite", True)
    assert "3.8 Flash Lite 3 of 10 · 3.8 Flash 10 of 10" in s
    assert "Left: 7" in s
    assert "about 3 requests" in s and "Not enough" not in s


@requires_node
def test_line_warns_when_today_is_not_enough(tmp_path):
    s = _run(tmp_path, USAGE, 70000, "lite", True)
    assert "Not enough for today" in s and "9:00" in s


@requires_node
def test_no_fallback_counts_only_the_first_model(tmp_path):
    s = _run(tmp_path, USAGE, 0, "flash", False)
    assert "Left: 0" in s and "This text" not in s


def test_line_is_hidden_unless_a_gemini_voice_is_picked():
    assert '<div id="gemLongBox" hidden>' in HTML
    box = HTML[HTML.index('<div id="gemLongBox" hidden>'):]
    box = box[:box.index("\n      </div>\n")]
    # the model, the fallback and the reading style live in Long text now
    for el in ('id="gemQuotaLine"', 'id="gemTtsModel"', 'id="gemTtsFallback"', 'id="gemTtsStyle"'):
        assert el in box
    body = HTML[HTML.index("function showGeminiQuotaLine()"):]
    body = body[:body.index("\n}\n")]
    assert re.search(r'startsWith\("gemini:"\)\) \{ box\.hidden = true; return; \}', body)
    assert '$("lvoice").addEventListener("change", refreshGeminiQuotaLine);' in HTML
