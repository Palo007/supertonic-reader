"""Language detection — heuristic auto-detect for Slovak vs English.

Deterministic, offline, no new dependencies beyond stdlib.

Detection strategy (weighted scoring):
  1. Slovak diacritics (áäčďéíĺľňóôŕšťúýž) → strong SK signal (+10,
     scaled by density).  Requires at least 2 diacritic hits, so a single
     loanword like "café" in English text cannot flip the verdict.
  2. Slovak and English stopwords (ASCII-normalized) → symmetric weight,
     each side's hit-rate × 8 (normalized by word count).
  3. Empty/whitespace → "en" (safe default)

All stopword matching strips diacritics via NFD before lookup, so both
"veľmi" and "velmi" match the same entry.  Stopwords are stored in plain
ASCII form only — no duplication needed.

Tie-break: "en" (conservative default for ambiguous input).

Public API:
    detect_lang(text) -> "sk" | "en"
    detect_lang_detailed(text) -> (lang, score, debug_info)
    detect_lang_runs(segments, default=None) -> one lang per segment, sticky
        across segments too short to score confidently
    dominant_lang(segments, langs) -> the lang covering the most characters

Thread-safe, no side effects, no runtime dependencies beyond stdlib.
"""

from __future__ import annotations

import re
import unicodedata

# --------------------------------------------------------------------------
# Slovak diacritics — presence of any is a strong SK signal
# --------------------------------------------------------------------------

_SK_DIACRITICS: set[str] = set("áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ")

# --------------------------------------------------------------------------
# Diacritics stripping — NFD decomposition + drop combining marks
# Used for stopword matching so "veľmi" → "velmi", "ďakujem" → "dakujem"
# --------------------------------------------------------------------------

_COMBINING_RE = re.compile(r"[\u0300-\u036f]")


def _strip_diacritics(text: str) -> str:
    """Strip diacritics via NFD decomposition.  ASCII-safe: no change."""
    nfd = unicodedata.normalize("NFD", text)
    return _COMBINING_RE.sub("", nfd)


# --------------------------------------------------------------------------
# Stopwords — plain ASCII only; NFD-strip input before matching.
# --------------------------------------------------------------------------

_SK_STOPWORDS: frozenset[str] = frozenset({
    # ── Single-letter / very short (highest frequency) ──
    "a", "aj", "az", "k", "o", "s", "u", "v", "z",
    # ── Core function words ──
    "aby", "ale", "alebo", "ani", "asi", "atd",
    "bez", "bol", "bola", "bolo", "boli", "by", "byt",
    "co", "da", "dat", "do", "dnes",
    "este", "hej", "ho", "hoj", "hoci",
    "ja", "je", "jeho", "jej", "jemu",
    "kam", "kazdy", "kde", "kedy", "kto", "ku", "ako", "lebo",
    "ma", "mat", "mi", "mne", "mnou", "moja", "moje", "moj",
    "mu", "mam", "mas",
    "nad", "nam", "nas", "na", "nich", "nie", "nic", "no", "nuz",
    "od", "on", "ona", "ono", "oni", "ony",
    "po", "pod", "pre", "preco", "preto", "pri", "prave", "prosim",
    "sa", "si", "som", "sme", "ste", "su", "svoje", "svoj",
    "ta", "tak", "tam", "ten", "tento", "tato", "toto", "tie",
    "to", "toho", "tom", "tu", "ty",
    "uz",
    "ved", "velmi", "viac",
    "za", "ze", "zo",
    # ── Common full words (top frequency, plain ASCII) ──
    "potom", "teraz", "nikdy", "vsetko", "vzdy",
    "aky", "ake", "aka", "taky", "take", "taka",
    "prvy", "prva", "druhy", "druha", "treti", "sty", "piaty",
    "maly", "mlady", "stary", "velky", "dlhy", "hlavny", "hlavne",
    "raz", "den", "rok", "cas", "miesto", "svet",
    "praca", "skola", "hrad", "dom",
    # ── Common verbs (infinitives + frequent forms, plain ASCII) ──
    "pracujem", "pracujes", "pracuje", "pracujeme", "pracujete", "pracuju",
    "pracovat", "pracoval", "pracovala", "pracovalo", "pracovali",
    "bydlim", "byvam", "byvas", "byva", "byvame", "byvate", "byvaju",
    "byvat", "byval", "byvala", "byvalo", "byvali",
    "vidiet", "vidim", "vidis", "vidi", "vidime", "vidia",
    "videl", "videla", "videlo", "videli",
    "pocut", "pocujem", "pocujes", "pocuje",
    "pisat", "pisem", "pises", "pise", "piseme", "pisete", "pisu",
    "pisal", "pisala", "pisalo", "pisali",
    "citat", "cim", "cita", "citas", "citam",
    "hovorit", "hovorim", "hovoris", "hovori", "hovoria",
    "hovoril", "hovorila", "hovorilo", "hovorili",
    "mysliet", "myslim", "myslis", "mysli", "myslia",
    "myslel", "myslela", "myslelo", "mysleli",
    "vediet", "viem", "vies", "vie", "vieme", "viete", "vedia",
    "vedel", "vedela", "vedelo", "vedeli",
    "stat", "stojim", "stojis", "stoji", "stoja",
    "stal", "stala", "stalo", "stali",
    "ist", "idem", "ides", "ide", "ideme", "idete", "idu",
    "isiel", "isla", "islo", "isli",
    "prist", "pridem", "prides", "pride", "prideme", "pridete", "pridu",
    "prisiel", "prisla", "prislo", "prisli",
    "niest", "nesiem", "nesies", "nesie", "nesieme", "nesiete", "nesu",
    "niesol", "niesla", "nieslo", "niesli",
    "viest", "vediem", "vedies", "vedie", "vedieme", "vediete", "vedu",
    "viedol", "viedla", "viedlo", "viedli",
    "jest", "jem", "jes", "jeme", "jete", "jedia",
    "jedol", "jedla", "jedlo", "jedli",
    "pit", "pijem", "pijes", "pije", "pijeme", "pijete", "piju",
    "pil", "pila", "pilo", "pili",
    "spat", "spim", "spis", "spi", "spime", "spite", "spia",
    "spal", "spala", "spalo", "spali",
    "zit", "zijem", "zijes", "zije", "zijeme", "zijete", "ziju",
    "zil", "zila", "zilo", "zili",
    "dam", "das", "dame", "date", "daju",
    "dal", "dala", "dalo", "dali",
    "brat", "beriem", "beries", "berie", "berieme", "beriete", "beru",
    "bral", "brala", "bralo", "brali",
    # ── Common nouns (frequent, plain ASCII) ──
    "skole", "skolu", "skoly", "skolach",
    "pracu", "pracou", "pracach",
    "domu", "domov", "domoch",
    "sveta", "svete", "svetu",
    "clovek", "ludia", "chlap", "zena", "deti", "dieta",
    "robot", "peniaze",
    "casu", "casom",
    "miesta", "mieste", "miestach",
    "rokoch", "roku", "roky",
    "dnisa", "dnom", "dni",
    # ── Common adjectives (plain ASCII) ──
    "dobry", "dobre", "dobra", "dobru", "dobrim",
    "zle", "zla", "zlu", "zlom",
    "lepse", "lepsi", "lepsia", "lepsie", "lepsiu",
    "najlepsie", "najlepsi", "najlepsia",
    "pekny", "pekna", "pekne", "peknu",
    "novy", "nova", "nove", "novu", "novom",
    "stara", "stare", "staru", "starych",
    "velka", "velke", "velku", "velkom",
    "mala", "male", "malu", "malom",
    "dlha", "dlhe", "dlhu", "dlhom",
    "kratky", "kratka", "kratke", "kratku",
    "hlavna", "hlavnu",
    "prve", "prvu", "prvom",
    "druhe", "druhu",
    "tretia", "tretie", "tretiu",
    "mlada", "mlade", "mladu",
    # ── Greetings / politeness (plain ASCII) ──
    "ano", "dakujem", "ahoj",
    "cau", "nazdar",
})

_EN_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "between", "both", "but", "by",
    "can", "could",
    "did", "do", "does", "doing", "down", "during",
    "each",
    "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself",
    "just",
    "let",
    "me", "might", "more", "most", "my", "myself",
    "no", "nor", "not", "now",
    "of", "off", "on", "once", "one", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own",
    "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "us",
    "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would",
    "you", "your", "yours", "yourself", "yourselves",
})

# Compiled word-boundary pattern for fast matching
_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


# --------------------------------------------------------------------------
# Core detection
# --------------------------------------------------------------------------

def _count_diacritics(text: str) -> int:
    """Count Slovak diacritic characters in text."""
    return sum(1 for ch in text if ch in _SK_DIACRITICS)


def _count_stopwords(text: str, stopwords: frozenset[str]) -> int:
    """Count how many words in text are in the given stopword set.

    Words are lowercased AND diacritics-stripped before matching,
    so both "veľmi" and "velmi" match the same plain-ASCII entry.
    """
    words = _WORD_RE.findall(text.lower())
    return sum(1 for w in words if _strip_diacritics(w) in stopwords)


def detect_lang_detailed(text: str) -> tuple[str, float, dict]:
    """Detect language with score and debug information.

    Args:
        text: Input text to classify.

    Returns:
        (lang, score, debug_info) where:
        - lang: "sk" or "en"
        - score: SK score (positive = Slovak, negative = English)
        - debug_info: dict with counts and intermediate values
    """
    debug: dict = {}

    # Empty or whitespace-only → default "en"
    if not text or not text.strip():
        debug["reason"] = "empty_or_whitespace"
        return ("en", 0.0, debug)

    text_stripped = text.strip()
    diacritics = _count_diacritics(text_stripped)
    debug["diacritics"] = diacritics

    # Word count is needed by the diacritic bonus below, so it is computed
    # here rather than down by the stopword block that used to be its only
    # consumer.
    words = _WORD_RE.findall(text_stripped.lower())
    word_count = max(len(words), 1)
    debug["word_count"] = word_count

    # Strong SK signal from diacritics
    sk_score = 0.0
    en_score = 0.0

    # How much of the text is accented, not how many marks it holds. A flat
    # bonus made two accented characters outrank every English stopword, so
    # English prose quoting a few Slovak words was read as Slovak.
    dia_words = sum(1 for w in words if any(ch in _SK_DIACRITICS for ch in w))
    debug["diacritic_words"] = dia_words
    if diacritics >= 2:
        share = dia_words / word_count
        sk_score += min(12.0, 24.0 * share)
        debug["diacritic_bonus"] = sk_score

    # Stopword matching
    sk_sw = _count_stopwords(text_stripped, _SK_STOPWORDS)
    en_sw = _count_stopwords(text_stripped, _EN_STOPWORDS)
    debug["sk_stopwords"] = sk_sw
    debug["en_stopwords"] = en_sw

    sk_score += (sk_sw / word_count) * 8.0
    en_score += (en_sw / word_count) * 8.0

    debug["sk_score"] = sk_score
    debug["en_score"] = en_score

    # Decision: SK wins if score is higher; tie → "en" (conservative default)
    lang = "sk" if sk_score > en_score else "en"
    debug["decision"] = lang

    return (lang, sk_score - en_score, debug)


def detect_lang(text: str) -> str:
    """Detect language: returns "sk" or "en".

    Defaults to "en" for empty, whitespace, or ambiguous input.
    """
    lang, _score, _debug = detect_lang_detailed(text)
    return lang


CONFIDENCE_FLOOR = 1.0


def detect_lang_runs(segments: list[str], default: str | None = None) -> list[str]:
    """One language per segment, sticky when a segment is too short to tell.

    A short segment ("Yes.", "OK") scores near zero either way, and letting it
    flip the voice mid-paragraph sounds worse than being wrong. So a segment
    only changes the language when its score clears CONFIDENCE_FLOOR;
    otherwise it inherits the language already running.
    """
    if not segments:
        return []

    running = default if default is not None else detect_lang(" ".join(segments))
    out: list[str] = []
    for seg in segments:
        lang, score, _debug = detect_lang_detailed(seg)
        if abs(score) >= CONFIDENCE_FLOOR:
            running = lang
        out.append(running)
    return out


def split_spans(text: str) -> list[str]:
    """Cut text into rough language-sized pieces without losing a character.

    ``"".join(split_spans(t)) == t`` is the whole contract. This is not the
    sentence split the player uses - it only has to be good enough to guess a
    language from a piece. A cut that lands in the wrong place (mid-
    abbreviation, mid-word) is harmless here: the caller respells each piece
    in its own language and glues the results straight back together, so a
    wrong cut costs nothing as long as no character is dropped or reordered.
    """
    if not text:
        return []
    # capturing the separator interleaves it back into the split() result as
    # its own element, so every other item is the punctuation/newline run
    # that followed the preceding chunk (or "" past the last one).
    pieces = re.split(r"([.!?]+\s+|\n+)", text)
    spans = [pieces[i] + (pieces[i + 1] if i + 1 < len(pieces) else "")
              for i in range(0, len(pieces), 2)]
    return [s for s in spans if s]


def dominant_lang(segments: list[str], langs: list[str]) -> str:
    """The language that covers the most characters. Tie -> "en"."""
    totals: dict[str, int] = {}
    for seg, lang in zip(segments, langs):
        totals[lang] = totals.get(lang, 0) + len(seg)

    # detect_lang_detailed only ever answers "sk" or "en", so a plain
    # comparison of the two totals is enough; "en" wins ties by default.
    return "sk" if totals.get("sk", 0) > totals.get("en", 0) else "en"
