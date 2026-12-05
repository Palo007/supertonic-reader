"""Tests for caps.py — deterministic two-layer caps normalization."""

from __future__ import annotations

from caps import normalize_caps


# ── NFKC stylized caps ────────────────────────────────────────────────

def test_nfkc_stylized_hello():
    """Math-bold 𝐇𝐄𝐋𝐋𝐎 folds to HELLO via NFKC, then len>=5 → lowercase."""
    out, n = normalize_caps("𝐇𝐄𝐋𝐋𝐎", "en")
    assert out == "hello"
    assert n == 1


def test_nfkc_stylized_single_char():
    """Double-struck ℍ folds to H via NFKC; 1 cased char → not ALL-CAPS."""
    out, n = normalize_caps("\u210d", "en")
    assert out == "H"
    assert n == 1


# ── Diacritics ────────────────────────────────────────────────────────

def test_vencek_with_diacritics():
    """VENČEK: cased chars = [V,E,N,Č,E,K] len 6 >=5 → lowercase."""
    out, n = normalize_caps("VENČEK", "sk")
    assert out == "venček"
    assert n == 1


def test_vencek_without_diacritics():
    """VENCEK: all ASCII cased, len 6 >=5 → lowercase."""
    out, n = normalize_caps("VENCEK", "sk")
    assert out == "vencek"
    assert n == 1


# ── Acronyms / codes (len 2–4) ────────────────────────────────────────

def test_nasa_preserved():
    out, n = normalize_caps("NASA", "en")
    assert out == "NASA"
    assert n == 0


def test_usa_preserved():
    out, n = normalize_caps("USA", "en")
    assert out == "USA"
    assert n == 0


def test_faq_preserved():
    out, n = normalize_caps("FAQ", "en")
    assert out == "FAQ"
    assert n == 0


def test_multi_acronym_preserved():
    out, n = normalize_caps("NASA USA FAQ", "en")
    assert out == "NASA USA FAQ"
    assert n == 0


# ── Digit rule (precedes len check) ───────────────────────────────────

def test_b2b_preserved_via_digit():
    out, n = normalize_caps("B2B", "en")
    assert out == "B2B"
    assert n == 0


def test_prm423gddml_preserved_via_digit():
    out, n = normalize_caps("PRM423GDDML2354", "en")
    assert out == "PRM423GDDML2354"
    assert n == 0


def test_mixed_digit_code():
    """A1B2: digit present → preserve."""
    out, n = normalize_caps("A1B2", "en")
    assert out == "A1B2"
    assert n == 0


# ── Punctuation-attached tokens ───────────────────────────────────────

def test_hello_bang():
    out, n = normalize_caps("HELLO!", "sk")
    assert out == "hello!"
    assert n == 1


def test_world_question():
    out, n = normalize_caps("WORLD?", "sk")
    assert out == "world?"
    assert n == 1


def test_hello_bang_world_question():
    out, n = normalize_caps("HELLO! WORLD?", "sk")
    assert out == "hello! world?"
    assert n == 2


def test_punctuation_both_sides():
    """\"HELLO\" → \"hello\" with leading+trailing quotes stripped."""
    out, n = normalize_caps('\u201cHELLO\u201d', "en")
    assert out == '\u201chello\u201d'
    assert n == 1


# ── len >= 5 lowercasing ──────────────────────────────────────────────

def test_smallest_lowercased():
    out, n = normalize_caps("SMALLEST", "sk")
    assert out == "smallest"
    assert n == 1


def test_unesco_lowercased():
    """UNESCO len 5 → lowercased (accepted trade-off per plan)."""
    out, n = normalize_caps("UNESCO", "en")
    assert out == "unesco"
    assert n == 1


def test_combined():
    """SMALLEST NASA VENCEK → smallest NASA vencek, count 2."""
    out, n = normalize_caps("SMALLEST NASA VENCEK", "sk")
    assert out == "smallest NASA vencek"
    assert n == 2


# ── Mixed content ─────────────────────────────────────────────────────

def test_mixed_case_not_modified():
    """Hello is mixed-case → not ALL-CAPS → pass through."""
    out, n = normalize_caps("Hello world", "en")
    assert out == "Hello world"
    assert n == 0


def test_single_uppercase_not_modified():
    """Single uppercase letter: not ALL-CAPS (needs >=2 cased)."""
    out, n = normalize_caps("A", "en")
    assert out == "A"
    assert n == 0


def test_digit_only_token():
    """Digit-only core is not ALL-CAPS (no cased chars) → pass through."""
    out, n = normalize_caps("12345", "en")
    assert out == "12345"
    assert n == 0


# ── Empty / whitespace ────────────────────────────────────────────────

def test_empty_input():
    out, n = normalize_caps("", "en")
    assert out == ""
    assert n == 0


def test_whitespace_only():
    out, n = normalize_caps("   ", "en")
    assert out == "   "
    assert n == 0


# ── Newline-separated tokens (the pipeline's own pause carrier) ────────

def test_all_caps_word_after_newline_is_lowered():
    """A shouted word starting a new line has no literal space before it —
    it must still be found and lowered, not glued to the prior token."""
    text = "This is a normal line.\nSHOUTING starts a new line and should be lowered."
    out, n = normalize_caps(text, "en")
    assert out == "This is a normal line.\nshouting starts a new line and should be lowered."
    assert n == 1


def test_newline_runs_survive_byte_identical():
    """Newlines are the pipeline's pause carrier (1 = line break, 2 = blank
    line) — normalize_caps must not collapse or alter whitespace runs."""
    text = "SMALLEST\n\nNASA\nVENCEK"
    out, n = normalize_caps(text, "sk")
    assert out == "smallest\n\nNASA\nvencek"
    assert n == 2


# ── Idempotency ───────────────────────────────────────────────────────

def test_idempotency_smallest():
    t1, n1 = normalize_caps("SMALLEST", "en")
    t2, n2 = normalize_caps(t1, "en")
    assert n2 == 0
    assert t2 == t1


def test_idempotency_hello_bang():
    t1, n1 = normalize_caps("HELLO!", "en")
    t2, n2 = normalize_caps(t1, "en")
    assert n2 == 0
    assert t2 == t1


def test_idempotency_combined():
    text = "SMALLEST NASA VENCEK HELLO! WORLD?"
    t1, n1 = normalize_caps(text, "sk")
    t2, n2 = normalize_caps(t1, "sk")
    assert n2 == 0
    assert t2 == t1


def test_idempotency_nfkc():
    t1, n1 = normalize_caps("𝐇𝐄𝐋𝐋𝐎", "en")
    t2, n2 = normalize_caps(t1, "en")
    assert n2 == 0
    assert t2 == t1


# ── Language-agnostic ─────────────────────────────────────────────────

def test_lang_agnostic():
    """Same text, different lang tag → same result (len rule is agnostic)."""
    for lang in ("sk", "en", "de", "fr", "xx"):
        t1, n1 = normalize_caps("SMALLEST", lang)
        t2, n2 = normalize_caps("NASA", lang)
        assert t1 == "smallest"
        assert n1 == 1
        assert t2 == "NASA"
        assert n2 == 0
