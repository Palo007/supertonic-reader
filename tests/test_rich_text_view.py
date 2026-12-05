"""Reading-view display fields: additive `display`+`words` on /api/segments.

The spoken `segments` bytes are frozen; the response carries parallel
`display` (markdown-kept slice aligned to each spoken segment) and `words`
(whitespace tokens of the spoken segment, for the word clock) arrays on BOTH
return branches — explicit lang and ``lang="auto"`` (which goes through
``_no_store``).

Conventions copied from tests/test_preprocess_wiring.py: ``app.SETTINGS_PATH``
monkeypatched to a tmp file, TestClient against the real app.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app as app_module
from preprocess import display_text

RAW = (
    "# Title\n"
    "Some **bold** text with `code`, and *italic*.\n"
    "\n"
    "\n"
    "- first bullet\n"
    "- second bullet with __under__\n"
    "\n"
    "See https://example.com/very/long/path and C:\\src\\app.py\n"
    "\n"
    "| a | b |\n"
    "| --- | --- |\n"
    "| 1 | 2 |\n"
    "\n"
    "```\n"
    "code = 1\n"
    "```\n"
    "\n"
    "@@ -1,2 +1,2 @@\n"
    "-old line\n"
    "+new line\n"
)

_METALESS = {
    "**", "__", "`", "@@", "```",
}
_META_PREFIXES = ("#", "- ", "* ", "+ ")


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """Point app.SETTINGS_PATH at a tmp file; yields the tmp path."""
    p = tmp_path / "clipboard.json"
    monkeypatch.setattr(app_module, "SETTINGS_PATH", p)
    return p


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _assert_parallel_arrays(body: dict) -> None:
    """The response contract Todo 1 pins, shared by both branches."""
    segs = body["segments"]
    assert len(body["display"]) == len(segs)
    assert len(body["words"]) == len(segs)
    assert body["words"] == [s.split() for s in segs]


def _assert_no_spoken_meta(segs: list[str]) -> None:
    for s in segs:
        for marker in _METALESS:
            assert marker not in s, f"spoken segment carries {marker!r}: {s!r}"
        for line in s.splitlines():
            assert not line.lstrip().startswith(_META_PREFIXES), (
                f"spoken segment starts a line with a meta prefix: {s!r}"
            )


def test_both_branches_carry_aligned_display_and_words(isolated_settings, client):
    for lang in ("en", "auto"):
        r = client.post("/api/segments", json={"text": RAW, "lang": lang})
        assert r.status_code == 200, r.text
        body = r.json()
        _assert_parallel_arrays(body)
        _assert_no_spoken_meta(body["segments"])


def test_display_keeps_markdown_markers(isolated_settings, client):
    body = client.post("/api/segments", json={"text": RAW, "lang": "en"}).json()
    display = body["display"]
    # the heading survives as a rich slice, not as plain "Title"
    title_i = next(i for i, s in enumerate(display) if "Title" in s)
    assert display[title_i].lstrip().startswith("# "), display
    # bold and backticks are kept for the client renderer, not spoken
    assert any("**bold**" in s for s in display), display
    assert any("`code`" in s for s in display), display
    assert any("__under__" in s for s in display), display
    # the spoken twins lost the same markers
    for s in body["segments"]:
        assert "**" not in s and "__" not in s and "`" not in s


def test_old_client_fields_unchanged(isolated_settings, client):
    body = client.post("/api/segments", json={"text": RAW, "lang": "en"}).json()
    for key in ("segments", "pauses", "langs", "removed",
                "respelling_applied", "respelling_replacements",
                "caps_normalized"):
        assert key in body, key
    auto = client.post("/api/segments", json={"text": RAW, "lang": "auto"}).json()
    assert "detected_lang" in auto
    assert len(auto["langs"]) == len(auto["segments"])


def test_segments_bytes_unchanged_for_a_pinned_respell_case(isolated_settings, client):
    """The byte-freeze pin: this exact expectation predates display fields."""
    j = client.post("/api/segments",
                    json={"text": "ahoj atd. ahoj", "lang": "sk"}).json()
    assert j["segments"] == ["ahoj a tak ďalej ahoj"]
    _assert_parallel_arrays(j)
    # display cannot recover the respelled words from the rich slice, so it
    # falls back to the spoken text — markdown-free and safe
    assert j["display"] == j["segments"]


def test_display_falls_back_to_spoken_text_when_unaligned():
    parts = ["completely different", "words here"]
    rich = ["unrelated tokens entirely"]
    aligned = app_module._align_display(parts, rich)
    assert aligned == parts


def test_align_matches_and_skips_over_extra_rich_parts():
    parts = ["a b", "c d"]
    rich = ["a b", "x y", "c d"]
    assert app_module._align_display(parts, rich) == ["a b", "c d"]


def test_align_handles_rich_shorter_than_spoken():
    parts = ["one two", "three four"]
    rich = ["one two"]
    aligned = app_module._align_display(parts, rich)
    assert len(aligned) == len(parts)
    assert aligned[0] == "one two"
    assert aligned[1] == "three four"          # exhausted rich -> fallback


def test_display_text_keeps_inline_markdown_only():
    src = "# Title\n\n**bold** and `code` and - bullet and C:\\src\\app.py"
    kept = display_text(src)
    assert kept.startswith("# Title")
    assert "**bold**" in kept
    assert "`code`" in kept
    assert "- bullet" in kept
    assert "app.py" in kept                     # basename rule still applies
    assert display_text(src, enabled=False) == src


def test_read_settings_not_touched(isolated_settings, client):
    """The new fields never read or write settings beyond the existing path."""
    r = client.get("/api/settings")
    assert r.status_code == 200
    assert "display" not in r.json()


# ── Task 8: invariants lockdown (todo-8 extension) ───────────────────
# rule f (preprocess._strip_inline_markdown, preprocess.py:184-191) stays
# READ-ONLY (owner 2026-09-09): test-only extension, the rule itself is
# byte-pinned below and unchanged. This block extends the Task-4 input-scope
# pins to the full todo-8 surface:
#
#   * converter output shapes (prosemirror-markdown primary +
#     editorHTMLToMarkdown fallback: `**bold**`, `__under__`, `# H`,
#     `` `code` ``, `- item`, `[sel](https://…)` links) plus the new
#     toolbar HTML (TipTap editor commands — bold/italic/code/heading/
#     list/quote/link — whose serialized markdown is the same shapes)
#     never leak hard meta (`**`/`__`/backticks, line-anchored `#`,
#     link URLs) into spoken segments;
#   * known remnants stay PINNED AS-IS (single-`*ital*`, line-start
#     `> quote`, `[x]()` bracket shell — see
#     test_spoken_side_remnants_pinned_not_hidden): asserting their
#     absence would fail against the frozen rule and would need a product
#     change (forbidden — MUST NOT weaken rule f, MUST NOT extend it
#     either).
#
# ast-grep re-audit (creation-time sink enumerations from todos 2 & 5):
# `grep -n innerHTML static/index.html` == 19 assignments, identical set to
# the todo-5 audit (see tests/test_rich_text_view_js.py::_EXPECTED_SINKS);
# todos 6 (transport/keyboard/aria) and 7 (history wiring) added ZERO
# innerHTML sinks (verified in .omo/evidence/task-6-*.txt and
# task-7-*.txt — transport guard/focus hunks + summarize hardening only).
# The single insertHTML sink (mdInsertLink, todo-8 fix: esc(url) inside
# the http(s)-only gate) is enumerated in test_single_paste.py, not here.

_RULE_F_PIN = (
    'def _strip_inline_markdown(text: str) -> str:\n'
    '    """Rule f: strip inline markers, keep words."""\n'
    '    text = _HEADING_RE.sub("", text)\n'
    '    text = _HEADING_TRAIL_RE.sub("", text)\n'
    '    text = _BULLET_RE.sub("", text)\n'
    '    text = _ORDERED_RE.sub("", text)\n'
    # Added when the reading card learned to draw a quote: `clipboard_rich`
    # turns a pasted <blockquote> into "> line", and rule f is the only step
    # that takes a marker back off before the engine says it. Without this
    # the app read the arrow out loud - in the web lane too, for any pasted
    # markdown quote.
    '    text = _QUOTE_RE.sub("", text)\n'
    '    text = text.replace("**", "").replace("__", "")\n'
    '    return text.replace("`", "")\n'
)


def test_rule_f_source_bytes_pinned():
    """Rule f is byte-identical to the pin above; any drift fails here.

    The pin has moved exactly once, for `_QUOTE_RE` - see the comment inside
    it. It is still a byte pin: the point was never that rule f can never
    change, it is that it can never change by accident.
    """
    from pathlib import Path
    src = Path(__file__).resolve().parent.parent.joinpath(
        "preprocess.py").read_text(encoding="utf-8")
    start = src.index("def _strip_inline_markdown")
    end = src.index("def _sup_repl")
    assert src[start:end] == _RULE_F_PIN + "\n\n"


# Converter-output shapes: every fully-stripped inline form the submit-edge
# converter can emit (incl. the new toolbar's serialized HTML commands).
_CONVERTER_CASES = [
    ("**bold**", ("bold",)),
    ("__under__", ("under",)),
    ("# H", ("H",)),
    ("### Deep", ("Deep",)),
    ("`code`", ("code",)),
    ("- item", ("item",)),
    ("1. ordered", ("ordered",)),
    ("[sel](https://example.com/x)", ("sel",)),
    ("See [docs](https://example.com/x) now", ("See", "docs", "now")),
]


@pytest.mark.parametrize("shape,words", _CONVERTER_CASES)
def test_converter_shape_speaks_only_words(isolated_settings, client, shape, words):
    """Converter/toolbar output: zero hard meta, words kept, URLs gone."""
    body = _post_segments(client, shape)
    joined = " ".join(body["segments"])
    for marker in ("**", "__", "`"):
        assert marker not in joined, f"{shape!r} leaks {marker!r}: {joined!r}"
    assert "http" not in joined, f"{shape!r} leaks a URL: {joined!r}"
    assert not any(
        ln.lstrip().startswith(("#", "- ")) for ln in joined.splitlines()
    ), f"{shape!r} leaks a line-anchored marker: {joined!r}"
    for w in words:
        assert w in joined, (shape, joined)
    _assert_parallel_arrays(body)


def test_converter_combined_doc_zero_hard_meta(isolated_settings, client):
    """All converter shapes together (as getEditorMarkdown emits them)."""
    doc = ("**bold**\n# H\n`code`\n- item\n__under__\n## Sub\n"
           "See [docs](https://example.com/x) now\n1. ordered\n")
    body = _post_segments(client, doc)
    joined = " ".join(body["segments"])
    for marker in ("**", "__", "`"):
        assert marker not in joined, f"leaks {marker!r}: {joined!r}"
    assert "http" not in joined, joined
    assert not any(
        ln.lstrip().startswith(("#", "- ")) for ln in joined.splitlines()
    ), joined
    for w in ("bold", "H", "code", "item", "under", "Sub",
              "docs", "now", "ordered"):
        assert w in joined, joined
    _assert_parallel_arrays(body)


def test_display_keeps_what_speech_strips_for_converter_output(
    isolated_settings, client,
):
    """display_text keeps markers/links while spoken segments lose them."""
    doc = "**bold**\n# H\n[sel](https://example.com/x)\n`code`\n"
    kept = display_text(doc)
    assert "**bold**" in kept and "# H" in kept and "`code`" in kept
    assert "[sel]()" in kept  # link shell kept, URL stripped (rule d)
    assert "https" not in kept  # rule d strips URLs in display too
    body = _post_segments(client, doc)
    joined = " ".join(body["segments"])
    assert "**" not in joined and "`" not in joined and "http" not in joined
    for w in ("bold", "H", "sel", "code"):
        assert w in joined, joined


def test_bypass_respelling_still_strips_converter_links(
    isolated_settings, client,
):
    """bypass_respelling=1 skips caps+respell only; links still die."""
    body = _post_segments(
        client, "See [docs](https://example.com/x) and **bold**",
        bypass_respelling=True,
    )
    joined = " ".join(body["segments"])
    assert "**" not in joined and "http" not in joined, joined
    for w in ("See", "docs", "bold"):
        assert w in joined, joined


# ── Task 4: invariants lockdown (input scope) ──────────────────────────
# rule f (preprocess._strip_inline_markdown, preprocess.py:184-191) is
# READ-ONLY here (owner 2026-09-09): test-only extension, the rule itself is
# unchanged. These tests pin what the frozen spoken pipeline guarantees for
# every toolbar output shape (toolbar ops only ever emit line-anchored
# `# `/`- `/`> ` prefixes via mdCycleHeading/mdPrefixLines, and inline
# `**`/`*`/backtick/`[sel](https://)` via mdWrap/mdInsertLink).
#
# Explicit no-meta list for segments: `**`, `__`, `#`, backticks, `[x]()`,
# single-`*`, `>` markers. What the frozen pipeline ACTUALLY strips: `**`,
# `__`, backticks, line-anchored `# `/`- ` prefixes, and bare URLs (rule d).
# Three remnants survive rule f by design and are PINNED AS-IS below (not
# asserted absent — that would fail and would require a product change,
# which is out of scope): single-`*ital*`, line-start `> quote`, and the
# `[x]()` bracket shell (rule d takes the URL, the shell stays). Link
# unwrapping to bare text is the preview-side mdLite job, already pinned in
# test_paste_roundtrip — not re-litigated here.

# (shape, words that must survive, hard-meta markers that must be gone)
_TOOLBAR_CASES = [
    ("**bold**", ("bold",), ("**", "__", "`")),
    ("__under__", ("under",), ("**", "__", "`")),
    ("# H", ("H",), ("**", "__", "`", "#")),
    ("## H", ("H",), ("**", "__", "`", "#")),
    ("`code`", ("code",), ("**", "__", "`")),
    ("- list", ("list",), ("**", "__", "`")),
]


def _post_segments(client, text, **kw):
    r = client.post("/api/segments", json={"text": text, "lang": "en", **kw})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("shape,words,gone", _TOOLBAR_CASES)
def test_toolbar_shape_speaks_only_words(isolated_settings, client, shape, words, gone):
    """Each fully-stripped toolbar shape: zero hard meta, words kept."""
    body = _post_segments(client, shape)
    joined = " ".join(body["segments"])
    for w in words:
        assert w in joined, (shape, joined)
    for marker in gone:
        assert marker not in joined, f"{shape!r} leaks {marker!r}: {joined!r}"
    _assert_parallel_arrays(body)


def test_toolbar_combined_doc_zero_hard_meta(isolated_settings, client):
    """All toolbar shapes on their own lines (as the toolbar emits them)."""
    doc = "**bold**\n# H\n`code`\n- item\n__under__\n## Sub\n"
    body = _post_segments(client, doc)
    joined = " ".join(body["segments"])
    for marker in ("**", "__", "`"):
        assert marker not in joined, f"leaks {marker!r}: {joined!r}"
    assert not any(
        ln.lstrip().startswith(("#", "- ")) for ln in joined.splitlines()
    ), joined
    for w in ("bold", "H", "code", "item", "under", "Sub"):
        assert w in joined, joined
    _assert_parallel_arrays(body)


def test_task4_one_line_toolbar_string(isolated_settings, client):
    """The exact Task 4 string: hard meta gone, words kept.

    Caveat pinned, not hidden: mid-line `#` is NOT a heading (mdLite and
    rule f are both line-anchored), so `#` and the `[x]()` shell survive
    this one-liner — same as they would for hand-typed text. The toolbar
    itself always puts `# ` at a line start (mdCycleHeading), where the
    combined-doc test above shows it stripped.
    """
    body = _post_segments(client, "**bold** # H [x](http://y) `code`")
    joined = " ".join(body["segments"])
    for marker in ("**", "__", "`"):
        assert marker not in joined, f"leaks {marker!r}: {joined!r}"
    assert "http" not in joined, joined  # rule d takes the URL
    for w in ("bold", "H", "x", "code"):
        assert w in joined, joined
    assert "[x]()" in joined  # bracket shell remnant: pinned, rule f frozen


def test_spoken_side_remnants_pinned_not_hidden(isolated_settings, client):
    """Single-`*` and `[x]()` survive rule f - pinned explicitly.

    `> quote` used to be on this list, and this is the later plan the old
    docstring pointed at: the reading card draws a quote, `clipboard_rich`
    writes "> line" to say so, and an arrow the engine reads out loud is not
    a shape - it is a word nobody typed. So rule f takes it off now.

    The single `*` stays, and must: `2 * 3 and 4 * 5` would lose its stars to
    a paired-emphasis rule. That is why `clipboard_rich` never emits italic.
    """
    body = _post_segments(client, "*ital*\n> quote\n[x](http://y)")
    joined = " ".join(body["segments"])
    assert "*ital*" in joined, joined
    assert ">" not in joined, joined            # the arrow is gone
    assert "quote" in joined, joined            # the word it carried is not
    assert "[x]()" in joined and "http" not in joined, joined
    for w in ("ital", "quote", "x"):
        assert w in joined, joined


def test_bypass_respelling_still_filters_editor_markdown(isolated_settings, client):
    """bypass_respelling=1 skips caps/respell but NOT markdown cleanup."""
    doc = "**bold**\n# H\n[x](http://y)\n`code`\n- item\n"
    body = _post_segments(client, doc, bypass_respelling=True)
    joined = " ".join(body["segments"])
    assert "**" not in joined and "`" not in joined, joined
    assert "http" not in joined, joined
    for w in ("bold", "H", "x", "code", "item"):
        assert w in joined, joined


def test_speak_bypass_still_filters_editor_markdown(
    isolated_settings, client, monkeypatch
):
    """Editor output path end-to-end: segments -> /api/speak?bypass=1."""
    import numpy as np

    captured: dict = {}

    def _fake_synth(text, voice, lang, total_steps, speed, role="job", **_kw):
        captured["text"] = text
        return np.zeros(4410, dtype="float32"), 0.1, 0.01, "CPU"

    monkeypatch.setattr(app_module, "synthesize", _fake_synth)
    r = client.post(
        "/api/speak",
        json={
            "text": "**bold**\n# H\n[x](http://y)\n`code`\n- item\n",
            "lang": "en",
            "bypass_respelling": True,
        },
    )
    assert r.status_code == 200, r.text
    spoken = captured["text"]
    assert "**" not in spoken and "`" not in spoken, spoken
    assert "http" not in spoken, spoken
    for w in ("bold", "H", "x", "code", "item"):
        assert w in spoken, spoken


# ── Task 13: invariants lockdown (todo-13 extension) ──────────────────
# EXACT checkbox (plan lines 155-161):
# `- [ ] 13. Invariants lockdown: no-meta-spoken + escape-then-render
# on reader paths`
#
# Spoken half of the invariant: timings[].w lives in spoken-token space
# (app._segment_timings docstring: `w` = post-normalize+respell+SK-fixup
# tokens sent to synthesize; join key = positional index). The tokens come
# from app._piper_spoken_tokens / app._supertonic_spoken_tokens, both thin
# wrappers over app._word_tokens (`re.findall(r"\w+", lowered)`), so
# markdown chrome (`**`/`__`/backticks/`#`/bullets/brackets/parens/slashes)
# can never BE a token — and URLs never reach the tokenizers because rule d
# strips them in preprocess before /api/segments cuts `parts`.
#
# These tests pin the whole chain end-to-end (raw markdown -> spoken
# segments -> BOTH tokenizers -> fake-GO timings rows in the todo-5/9
# locked shape [[{w,start,end}]]) for the QA strings, incl. the exact happy
# one-liner `**bold** # H [x](http://y) `code`` and the bypass=1 failure
# path. If a later todo fills real timings (GO backend), the universal
# served-timings test below becomes live without edits.
#
# Caveats pinned, not hidden (same remnants as Tasks 4/8): mid-line `#`
# and the `[x]()` shell survive rule f, but neither survives _word_tokens
# (`#`/`[`/`]`/`(`/`)` are not \w), so w-level is STRICTER than segments.
# Single-`*ital*`/`> quote` likewise reduce to bare words here.

import re as _re13

_TIMINGS_QA_DOCS = [
    "**bold** # H [x](http://y) `code`",          # exact QA happy one-liner
    ("**bold**\n# H\n`code`\n- item\n__under__\n## Sub\n"
     "See [docs](https://example.com/x) now\n1. ordered\n"),  # combined
    "See [docs](https://example.com/x) now",      # link shape (todo-5/9 w)
    "# Heading only",                             # lang-tag-adjacent heading
    "Some `code` and **bold** words",             # inline mix
]


def _assert_w_clean(rows: list[list[dict]], where: str) -> None:
    """Every served-or-synthetic timings w: word-chars only, no chrome."""
    for seg_rows in rows:
        for k, row in enumerate(seg_rows):
            w = row["w"]
            assert _re13.fullmatch(r"\w+", w, _re13.UNICODE), (
                f"{where}: timings w not a bare word: {w!r}"
            )
            assert "http" not in w, f"{where}: timings w leaks a URL: {w!r}"


def _spoken_token_chain(client, text, **kw):
    """Post raw markdown; return (body, per-seg {piper, supertonic} tokens).

    Tokens are drawn from the SPOKEN segments (post-preprocess parts), the
    same input _segment_timings feeds the aligners — never from raw text.
    """
    body = _post_segments(client, text, **kw)
    per_seg = []
    for seg, lang in zip(body["segments"], body["langs"]):
        per_seg.append({
            "piper": app_module._piper_spoken_tokens(seg),
            "supertonic": app_module._supertonic_spoken_tokens(
                seg, lang, "supertonic:F1"),
        })
    return body, per_seg


def _assert_chain_clean(body, per_seg, where: str) -> None:
    _assert_parallel_arrays(body)
    for i, toks in enumerate(per_seg):
        for lane in ("piper", "supertonic"):
            assert toks[lane], f"{where} seg {i}: empty {lane} tokens"
            rows = [[{"w": t, "start": k * 0.2, "end": k * 0.2 + 0.18}
                     for k, t in enumerate(toks[lane])]]
            # positional join key (todo-5/9 shape): row k IS token k
            for k, row in enumerate(rows[0]):
                assert row["w"] == toks[lane][k], (where, i, lane, k)
            _assert_w_clean(rows, f"{where} seg {i} {lane}")
            # every displayed word's pieces survive in the token stream
            for word in body["words"][i]:
                for piece in _re13.findall(r"\w+", word.lower()):
                    # supertonic doubles long vowels (D16): collapse for the check
                    have = toks[lane] if lane != "supertonic" else [
                        _re13.sub(r"([áéíýúó])\1+", r"\1", t).replace("aá", "á")
                        for t in toks[lane]]
                    assert piece in have, (where, i, lane, word)


@pytest.mark.parametrize("doc", _TIMINGS_QA_DOCS)
def test_timings_w_never_carries_markdown_chrome(
    isolated_settings, client, doc,
):
    """QA happy (+shapes): timings w's are bare words, URLs gone."""
    body, per_seg = _spoken_token_chain(client, doc)
    _assert_chain_clean(body, per_seg, repr(doc))
    joined = " ".join(" ".join(t["piper"]) for t in per_seg)
    assert "http" not in joined, joined


def test_timings_w_single_token_codes(isolated_settings, client):
    """Todo-5/9 w shape: 9-digit+ runs/codes stay ONE token, chrome-free."""
    body, per_seg = _spoken_token_chain(
        client, "call 1234567890 now COVID19 A4")
    _assert_chain_clean(body, per_seg, "codes")
    flat = [t for toks in per_seg for t in toks["piper"]]
    assert "1234567890" in flat, flat       # one token, never per-digit
    assert "covid19" in flat and "a4" in flat, flat  # lowered word tokens


def test_timings_w_sk_fixup_path_clean(isolated_settings, client):
    """SK diacritic path (slovak.soften fixup) keeps w's chrome-free."""
    body, per_seg = _spoken_token_chain(
        client, "**tučný** kôň `kód` [x](http://y)", lang="sk")
    _assert_chain_clean(body, per_seg, "sk-fixup")


def test_timings_w_bypass_still_filters(isolated_settings, client):
    """Failure path: bypass_respelling=1 still filters markdown from w's."""
    for doc in (_TIMINGS_QA_DOCS[0], _TIMINGS_QA_DOCS[1]):
        body, per_seg = _spoken_token_chain(
            client, doc, bypass_respelling=True)
        _assert_chain_clean(body, per_seg, f"bypass {doc!r}")
        joined = " ".join(" ".join(t["piper"]) for t in per_seg)
        assert "http" not in joined, joined


def test_served_timings_w_clean_or_empty(isolated_settings, client):
    """Universal served-timings pin: [] on NO-GO degrade, else w-clean.

    LIVE today: todo-3 NO-GO -> _segment_timings serves `timings: []`
    (gate vacated). Vacuous now; becomes a LIVE w-chrome check the day a
    GO backend fills per-segment lists — no edit needed then.
    """
    for doc in _TIMINGS_QA_DOCS:
        body = _post_segments(client, doc)
        timings = body["timings"]
        if not timings:
            assert timings == [], body  # NO-GO degrade pin (today)
            continue
        assert len(timings) == len(body["segments"]), body
        for seg_rows in timings:
            _assert_w_clean([seg_rows], repr(doc))


def test_align_cuts_one_display_sentence_shared_by_two_spoken_parts():
    # Speech splits a long sentence after a comma, and written-out numbers make
    # it longer; the display sentence must be cut, not claimed by the first part.
    head = ("The activity is said to have begun on July 1, 2026, initially at a low "
            "volume before it spiked on July 24 and 25, 2026,")
    tail = "to 16,000 attempted requests using a relevant extraction pattern from over 4,000 users."
    rich = [head + " " + tail]
    parts = [("The activity is said to have begun on July one, two thousand and twenty-six, "
              "initially at a low volume before it spiked on July twenty-four and "
              "twenty-five, two thousand and twenty-six,"),
             "to sixteen thousand attempted requests using a relevant extraction pattern "
             "from over four thousand users."]
    aligned = app_module._align_display(parts, rich)
    assert aligned == [head, tail]


def test_align_one_spoken_part_spanning_two_rich_parts():
    rich = ["Toto je dlhá veta, ktorá sa delí, a preto ho oslavujeme každý rok v celom meste.",
            "Druhá veta je krátka."]
    parts = ["Toto je dlhá veta, ktorá sa delí,",
             "a preto ho oslavujeme každý rok v celom meste. Druhá veta je krátka."]
    aligned = app_module._align_display(parts, rich)
    assert aligned == ["Toto je dlhá veta, ktorá sa delí,",
                       "a preto ho oslavujeme každý rok v celom meste. Druhá veta je krátka."]


def test_align_fallback_part_joins_the_rich_sentence_claimed_after_it():
    rich = ["Yes. No. Maybe so. It was 2026. Fine. Okay then. The end of it all came."]
    parts = ["Yes. No. Maybe so. It was two thousand and twenty-six. Fine.",
             "Okay then. The end of it all came."]
    aligned = app_module._align_display(parts, rich)
    assert aligned == ["Yes. No. Maybe so. It was 2026. Fine.",
                       "Okay then. The end of it all came."]


def test_align_comma_inside_expanded_number_still_cuts_the_sentence():
    rich = ["We reviewed 1500 applications from the regional offices during the long spring season."]
    parts = ["We reviewed one thousand,",
             "five hundred applications from the regional offices during the long spring season."]
    aligned = app_module._align_display(parts, rich)
    assert " ".join(aligned) == rich[0]
    assert len(aligned) == 2 and aligned[0] != rich[0]


def test_align_number_dense_sentences_match_despite_expansion():
    rich = ["- Revenue grew 12% in 2025, reaching $4.5 million for the year, driven by renewals."]
    parts = ["Revenue grew twelve percent in two thousand and twenty-five, reaching "
             "four point five dollars million for the year, driven by renewals."]
    assert app_module._align_display(parts, rich) == rich


def test_align_similar_but_different_sentences_stay_separate():
    parts = ["The board approved the plan last week.", "The board rejected the plan this week."]
    rich = ["The board approved the plan last week.", "The board rejected the plan this week."]
    assert app_module._align_display(parts, rich) == rich


def test_align_original_three_sentence_regression():
    text = ("The activity is said to have begun on July 1, 2026, initially at a low volume "
            "before it spiked on July 24 and 25, 2026, to 16,000 attempted requests using a "
            "relevant extraction pattern from over 4,000 users. Upon further investigation, "
            "the company said it identified related \"prompt-pattern activity\" across more "
            "than 15,000 users. The campaign was fully disrupted on July 28, 2026.")
    rich = ["The activity is said to have begun on July 1, 2026, initially at a low volume "
            "before it spiked on July 24 and 25, 2026, to 16,000 attempted requests using a "
            "relevant extraction pattern from over 4,000 users.",
            "Upon further investigation, the company said it identified related "
            "\"prompt-pattern activity\" across more than 15,000 users.",
            "The campaign was fully disrupted on July 28, 2026."]
    parts = ["The activity is said to have begun on July one, two thousand and twenty-six, "
             "initially at a low volume before it spiked on July twenty-four and "
             "twenty-five, two thousand and twenty-six,",
             "to sixteen thousand attempted requests using a relevant extraction pattern "
             "from over four thousand users.",
             "Upon further investigation, the company said it identified related "
             "prompt-pattern activity across more than fifteen thousand users.",
             "The campaign was fully disrupted on July twenty-eight, two thousand and twenty-six."]
    aligned = app_module._align_display(parts, rich)
    assert aligned[0].endswith("25, 2026,") and aligned[1].startswith("to 16,000")
    assert aligned[2:] == rich[1:]


def test_align_number_words_stripped_from_page_side_and_earliest_wins():
    rich = ["In 2019 the city had 12 parks.",
            "In 2020 the city had 15 parks and the river was clean.",
            "The city parks and the river were clean in the end."]
    parts = ["In two thousand and nineteen the city had twelve parks.",
             "In two thousand and twenty the city had fifteen parks and the river was clean.",
             "The city parks and the river were clean in the end."]
    assert app_module._align_display(parts, rich) == rich
    s, r = app_module._score_tokens(app_module._word_tokens(parts[0]),
                                    app_module._word_tokens(rich[0]))
    assert s == r == ["in", "the", "city", "had", "parks"]


def test_align_grouping_ignores_number_expansion_and_cuts_at_sentence_end():
    rich = ["The event runs on July 24, 2026. The event ends on July 25, 2026."]
    parts = ["The event runs on July twenty-four, two thousand and twenty-six.",
             "The event ends on July twenty-five, two thousand and twenty-six."]
    assert app_module._align_display(parts, rich) == [
        "The event runs on July 24, 2026.", "The event ends on July 25, 2026."]


def test_align_boundary_inside_a_page_part_cuts_it():
    rich = ["The council approved the new budget for the coming year after a long debate. "
            "The mayor thanked everyone.",
            "Several residents from distant neighbourhoods eventually praised proposed "
            "transport upgrades alongside revised library opening hours."]
    parts = ["The council approved the new budget for the coming year after a long debate.",
             "The mayor thanked everyone. Several residents from distant neighbourhoods "
             "eventually praised proposed transport upgrades alongside revised library "
             "opening hours."]
    aligned = app_module._align_display(parts, rich)
    assert aligned == [
        "The council approved the new budget for the coming year after a long debate.",
        "The mayor thanked everyone. Several residents from distant neighbourhoods "
        "eventually praised proposed transport upgrades alongside revised library "
        "opening hours."]


def test_align_slovak_number_words_with_diacritics_are_stripped():
    s, r = app_module._score_tokens(["štyri", "tisíc", "ľudí"], ["4", "ľudí"])
    assert s == ["ľudí"] and r == ["ľudí"]


def test_align_short_number_sentence_matches_after_expansion():
    rich = ["It was 2026."]
    parts = ["It was two thousand and twenty-six."]
    assert app_module._match_score(app_module._word_tokens(parts[0]),
                                   app_module._word_tokens(rich[0])) >= 0.5
    assert app_module._align_display(parts, rich) == rich


def test_align_cut_skips_abbreviations():
    rich = "We met Dr. Smith in the U.S. office. Then we left."
    out = app_module._cut_display(rich, ["We met Dr. Smith in the U.S. office.", "Then we left."])
    assert out == ["We met Dr. Smith in the U.S. office.", "Then we left."]
    out = app_module._cut_display("Ask Dr. Smith. Go home now.", ["Ask Dr.", "Smith. Go home now."])
    assert out[0] != "Ask Dr."


def test_align_property_random_documents_keep_length_and_no_empty_piece():
    import random
    rng = random.Random(7)
    vocab = "alpha beta gamma delta 12 2026 Dr. U.S. epsilon zeta eta theta two thousand".split()
    for _ in range(300):
        def sent():
            return " ".join(rng.choice(vocab) for _ in range(rng.randint(2, 12))) + rng.choice([".", ",", "!"])
        rich = [" ".join(sent() for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
        words = " ".join(rich).split()
        parts, k = [], 0
        while k < len(words):
            m = rng.randint(1, 14)
            parts.append(" ".join(words[k:k + m]))
            k += m
        out = app_module._align_display(parts, rich)
        assert len(out) == len(parts)
        assert all(o.strip() for o in out)
