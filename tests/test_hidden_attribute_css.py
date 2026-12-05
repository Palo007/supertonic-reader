# -*- coding: utf-8 -*-
"""A `hidden` element that a class rule puts back on screen.

The browser hides `<div hidden>` with a UA rule, `[hidden] { display: none }`.
An author rule naming a class — `.speed-cap { display: flex }` — has higher
specificity and simply wins, so the element stays visible and every
`el.hidden = true` in the page quietly does nothing.

It cost a real fault: the speed-cap notice sat on screen, EMPTY, with only
its buttons in it, on a PC where ffmpeg worked perfectly. `.set-drawer[hidden]`
in the same file exists because the settings drawer hit it first.

Nothing about it looks wrong in the source, which is why it needs a test
rather than care. This one is page-wide: any class that both sets `display`
and lands on an element written with `hidden` must carry a `[hidden]` escape.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PAGE = (HERE / "static" / "index.html").read_text(encoding="utf-8")

_TAG = re.compile(r"<(\w+)(\s[^>]*)>", re.I)
_CLASS = re.compile(r'class="([^"]*)"')
#: The BOOLEAN attribute, on its own. Not `style="overflow:hidden"`, which is
#: the same seven letters and means nothing like it.
_HIDDEN_ATTR = re.compile(r'(?:^|\s)hidden(?=[\s>/=]|$)')


def _hidden_classes() -> set[str]:
    """Every class that appears on an element written with `hidden`."""
    out: set[str] = set()
    for _tag, attrs in _TAG.findall(PAGE):
        if not _HIDDEN_ATTR.search(attrs):
            continue
        found = _CLASS.search(attrs)
        if found:
            out.update(found.group(1).split())
    return out


def _classes_that_set_display() -> dict[str, str]:
    """`{class: the selector that sets display on it}`.

    A selector's SUBJECT is its last compound, and only the subject is styled:
    `.hist-actions .mini` sets display on the `.mini` inside, and can never
    put `.hist-actions` itself back on screen.
    """
    # Only the stylesheet, and with its comments taken out: a `/* ... */` that
    # quotes a rule (this file has one) carries braces, and a naive brace
    # scan desynchronises on it and silently stops finding anything.
    css = "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", PAGE, re.S))
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    out: dict[str, str] = {}
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if not re.search(r"(^|[;\s])display\s*:", body):
            continue
        for part in selector.split(","):
            part = part.strip()
            words = re.split(r"[\s>+~]+", part)
            subject = words[-1] if words else ""
            if "[hidden]" in subject:
                continue
            for name in re.findall(r"\.([A-Za-z_][\w-]*)", subject):
                out.setdefault(name, part)
    return out


def _has_hidden_escape(name: str) -> bool:
    return bool(re.search(r"\.%s\b[^{,]*\[hidden\]" % re.escape(name), PAGE)
                or re.search(r"\[hidden\][^{,]*\.%s\b" % re.escape(name), PAGE))


def test_no_class_rule_outranks_the_hidden_attribute():
    offenders = []
    display_rules = _classes_that_set_display()
    for name in sorted(_hidden_classes()):
        if name in display_rules and not _has_hidden_escape(name):
            offenders.append("%s (set by `%s`)" % (name, display_rules[name]))
    assert not offenders, (
        "these classes set `display` and sit on an element written with "
        "`hidden`, so hiding it does nothing. Add `.<class>[hidden] "
        "{ display: none }`:\n  " + "\n  ".join(offenders))


def test_the_speed_cap_notice_is_the_case_this_was_written_for():
    """Kept by name: it is the one that shipped broken."""
    assert '<div class="speed-cap" id="speedCapHint" hidden>' in PAGE
    assert ".speed-cap[hidden] { display: none; }" in PAGE


def test_the_checker_can_still_see_a_breakage():
    """A guard that cannot fail is not a guard."""
    assert "speed-cap" in _hidden_classes()
    assert "speed-cap" in _classes_that_set_display()
