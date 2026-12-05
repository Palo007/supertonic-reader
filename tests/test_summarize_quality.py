"""The free extractive lane must keep a floor share of the must-keep facts.

Fixtures: tests/fixtures/tech_news (English) and tech_news_sk (Slovak), each
article with a .facts.json of regexes. Skipped when the fixtures are absent
(they are saved third-party articles and are not always checked in).
"""
import json
import re
from pathlib import Path

import pytest

from summarize import summarize_text

ROOT = Path(__file__).parent / "fixtures"


def _recall(folder, lang, algo, ratio):
    got = tot = 0
    for txt in sorted((ROOT / folder).glob("*.txt")):
        if txt.name.startswith("README"):
            continue
        body = txt.read_text(encoding="utf-8").partition("\n")[2].strip()
        facts = json.loads(txt.with_suffix(".facts.json").read_text(encoding="utf-8"))["facts"]
        summary = summarize_text(body, lang=lang, algorithm=algo, ratio=ratio, sentences=3)
        got += sum(any(re.search(p, summary, re.I) for p in f["any"]) for f in facts)
        tot += len(facts)
    if not tot:
        # The article texts are third-party and git-ignored; only README + facts ship.
        pytest.skip(f"no article texts in fixtures/{folder} (see its README)")
    return got / tot


# Frozen floors, set a few points under what the centroid scores today. Live LSA is
# not a reference: its output changes with PYTHONHASHSEED.
FLOORS = {"tech_news": 0.50, "tech_news_sk": 0.42, "tech_news_v2": 0.28, "tech_news_sk_v2": 0.33}


@pytest.mark.parametrize("folder,lang", [("tech_news", "en"), ("tech_news_sk", "sk"), ("tech_news_v2", "en"), ("tech_news_sk_v2", "sk")])
def test_centroid_keeps_must_keep_facts(folder, lang):
    if not (ROOT / folder).exists():
        pytest.skip(f"{folder} fixtures not present")
    centroid = _recall(folder, lang, "centroid", 0.3)
    print(f"{folder}: centroid {centroid:.1%}")
    assert centroid >= FLOORS[folder]


def test_centroid_ignores_trailing_punctuation_in_terms():
    from summarize import _CentroidSummarizer

    assert _CentroidSummarizer()._terms("Profits, profits. profits") == ["profits"] * 3


def test_centroid_short_text_passes_through():
    assert summarize_text("Short.", algorithm="centroid") == "Short."
