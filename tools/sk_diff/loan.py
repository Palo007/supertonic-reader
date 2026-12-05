"""Is this word a loan (so t/d/n before e/i stays hard)? Pure functions, no model."""
from __future__ import annotations

import re

THRESHOLD = 0.5

# weight 0.5: endings / stems that are essentially always foreign (inflection ending allowed)
STRONG_SUFFIX_EXACT = re.compile(r"(ik(a|y|e|u|ou|ám|ách|ami)|izmus|izm(u|om|e)|ist(a|u|y|ov|ami)|úr(a|y|e|u|ou)|"
                                 r"áci(a|e|u|í|ou)|enci(a|e|u|i|ou)|ológ|urg)$")
# weight 0.55: prefixes/stems
STRONG_PREFIX = re.compile(r"^(neo|auto|tele|nekro|anti|bio|geo|mikro|makro|poly|pseudo|mono|inter)")
# weight 0.3: weaker pointers
WEAK_SUFFIX = re.compile(r"(el|ela|ele|elu|elom|elmi|ia|iu|iou|ien|ium|enc(ov|e|i|a|u|om|ami)?)$")
FOREIGN_CLUSTER = re.compile(r"(eu|au|ph|th|qu|x|w|sch|kc|ct|pt|gn|ps)")
NATIVE_ALTERNATION = re.compile(r"(ť|ď|ň|ľ|ô|ä|dz|dž)")


def loan_score(word: str, czech_hard: bool | None = None) -> float:
    """0..1; czech_hard = the same spelling is in the Czech table with a hard
    t/d/n before e/i (True), is there but soft (False) or is not there (None)."""
    w = word.lower()
    s = 0.0
    if STRONG_PREFIX.search(w):
        s += 0.55
    if STRONG_SUFFIX_EXACT.search(w):
        s += 0.5
    if WEAK_SUFFIX.search(w):
        s += 0.3
    if FOREIGN_CLUSTER.search(w):
        s += 0.3
    if czech_hard:
        s += 0.3
    if NATIVE_ALTERNATION.search(w):
        s -= 0.3
    return max(0.0, min(1.0, s))


def is_loan(word: str, czech_hard: bool | None = None, threshold: float = THRESHOLD) -> bool:
    return loan_score(word, czech_hard) >= threshold
