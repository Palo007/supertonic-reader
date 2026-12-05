"""All-caps normalization — deterministic two-layer logic.

Layer 1: NFKC fold on the token core (stylized math-font caps → ASCII).
Layer 2: Per-token len rule on punctuation-stripped core:
  - digit in core → preserve verbatim
  - len(cased) >= 5 → lowercase
  - len(cased) 2–4 → preserve

Word lists are static attribution data only — this module does NOT load them.
The len rule is list-independent; caps decisions are deterministic regardless
of word-list contents.

Public API:
    normalize_caps(text, lang) -> (text, count)

Thread-safe, no side effects, no runtime dependencies beyond stdlib.
"""

from __future__ import annotations

import re
import unicodedata


# Leading/trailing punctuation characters stripped to find the token core.
# This covers common sentence-terminators, quotes, and brackets.
_LEAD_PUNCT = re.compile(r"^[^\w]+", re.UNICODE)
_TRAIL_PUNCT = re.compile(r"[^\w]+$", re.UNICODE)

# Splits on runs of whitespace while keeping the runs themselves, so any
# whitespace (not only " ") separates tokens and the pipeline's own \n pause
# carrier survives the round trip untouched.
_WHITESPACE_RE = re.compile(r"(\s+)")


def _split_core(token: str) -> tuple[str, str, str]:
    """Split a whitespace token into (prefix, core, suffix).

    core = first maximal contiguous run of Unicode letters/digits
    after stripping leading/trailing punctuation.  Any trailing
    non-punctuation content after the first run becomes part of suffix.
    """
    # Strip leading punctuation
    m_lead = _LEAD_PUNCT.match(token)
    prefix = token[: m_lead.end()] if m_lead else ""
    rest = token[m_lead.end():] if m_lead else token

    # Find the first maximal run of letters/digits
    i = 0
    while i < len(rest) and rest[i].isalnum():
        i += 1

    if i == 0:
        # No alphanumeric content — core is empty, return entire token as prefix
        return (token, "", "")

    core = rest[:i]
    suffix = rest[i:]
    return (prefix, core, suffix)


def normalize_caps(text: str, lang: str) -> tuple[str, int]:
    """Normalize ALL-CAPS tokens using deterministic two-layer logic.

    Args:
        text: Input text (may contain stylized Unicode caps).
        lang: Language code (accepted but the len rule is language-agnostic).

    Returns:
        (normalized_text, count) where count is the number of whitespace
        tokens whose output surface differs from the input surface.
    """
    if not text:
        return (text, 0)

    tokens = _WHITESPACE_RE.split(text)
    result: list[str] = []
    count = 0

    for token in tokens:
        if not token or token.isspace():
            # Whitespace run (or the empty split artifact at either end) —
            # pass through byte-identical, never a candidate token.
            result.append(token)
            continue

        prefix, core, suffix = _split_core(token)

        if not core:
            # No alphanumeric core — pass through unchanged
            result.append(token)
            continue

        # --- Step 1: NFKC fold ---
        folded = unicodedata.normalize("NFKC", core)
        nfkc_changed = folded != core
        if nfkc_changed:
            core = folded

        # --- Step 2: ALL-CAPS test ---
        cased = [c for c in core if c.isalpha()]
        all_caps = len(cased) >= 2 and all(c.isupper() for c in cased)

        if not all_caps:
            # Non-ALL-CAPS token
            if nfkc_changed:
                # NFKC changed the core — emit folded form, count 1
                output = prefix + core + suffix
                result.append(output)
                if output != token:
                    count += 1
            else:
                # No change
                result.append(token)
            continue

        # --- Step 3: ALL-CAPS branch — explicit precedence ---
        # 0. Digit rule (precedes all len checks)
        if any(c.isdigit() for c in core):
            # Preserve verbatim, no count
            result.append(token)
            continue

        # a. len(cased) >= 5 → lowercase
        if len(cased) >= 5:
            lowered = core.lower()
            output = prefix + lowered + suffix
            result.append(output)
            if output != token:
                count += 1
            continue

        # b. len(cased) 2–4 → preserve verbatim
        # Count only if nfkc_changed
        if nfkc_changed:
            output = prefix + core + suffix
            result.append(output)
            if output != token:
                count += 1
        else:
            result.append(token)

    return ("".join(result), count)
