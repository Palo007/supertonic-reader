"""Text summarization — pure module, sumy LSA pipeline.

Public API:
    summarize_text(text, lang="sk", algorithm="lsa", ratio=0.2, sentences=3) -> str
    target_sentences(text, mode="fixed", ratio=0.2, sentences=3) -> int
    AVAILABLE_ALGORITHMS: set[str]

Pure module: no side effects on import, stays pure and isolated,
punkt_tab only (never punkt pickle), lazy nltk download, ImportError guard.
"""

from __future__ import annotations

AVAILABLE_ALGORITHMS: set[str] = {
    "lsa",
    "lex-rank",
    "lexrank",
    "text-rank",
    "textrank",
    "text_rank",
    "luhn",
    "edmundson",
    "sum-basic",
    "sumbasic",
    "kl",
    "kl-sum",
    "reduction",
    "centroid",
}

_MAX_CHARS = 5000

#: How the summary length is chosen. "fixed" uses the Sentences setting as is.
#: "percent" takes the Ratio setting as a share of the source's sentences, so a
#: long text gets a long summary and a short text a short one.
LENGTH_MODES = ("fixed", "percent")
#: Upper bound in percent mode. 20 % of a 300-sentence article is 60 sentences,
#: more than an AI lane's token budget can write and too long to be a summary.
PERCENT_MAX_SENTENCES = 30

_SENTENCE_END = None


def count_sentences(text: str) -> int:
    """Rough sentence count: ends at . ! ? … or a blank line. No nltk needed."""
    global _SENTENCE_END
    import re

    if _SENTENCE_END is None:
        _SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n\s*\n")
    if not isinstance(text, str) or not text.strip():
        return 0
    return sum(1 for part in _SENTENCE_END.split(text.strip()) if part.strip())


def clamp_length_mode(value) -> str:
    v = str(value or "").strip().lower()
    return v if v in LENGTH_MODES else "fixed"


def target_sentences(text: str, mode: str = "fixed", ratio: float = 0.2,
                     sentences: int = 3) -> int:
    """The sentence count to ask every summarizer for.

    fixed:   `sentences`.
    percent: `ratio` of the source's sentences, rounded, at least 1 and at
             most PERCENT_MAX_SENTENCES. 10 sentences at 20 % gives 2.
    """
    try:
        fixed = max(1, int(sentences))
    except Exception:
        fixed = 3
    if clamp_length_mode(mode) != "percent":
        return fixed
    try:
        r = max(0.05, min(0.5, float(ratio)))
    except Exception:
        r = 0.2
    n = count_sentences(text)
    return max(1, min(PERCENT_MAX_SENTENCES, int(n * r + 0.5)))


def _truncate(text: str, limit: int = _MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # sentence-boundary first
    best = -1
    for sep in (". ", "? ", "! ", ".\n", "?\n", "!\n"):
        idx = cut.rfind(sep)
        if idx > best:
            best = idx
    if best != -1:
        # include the terminator character
        return cut[: best + 1].strip()
    # word-boundary fallback
    ws = cut.rfind(" ")
    if ws != -1 and ws > limit * 0.5:
        return cut[:ws].strip()
    return cut.strip()[:limit]


class _CentroidSummarizer:
    """Sentences closest to the article's TF-IDF centroid, minus redundancy.

    Score = 0.5 * cosine(sentence, centroid) + 0.1 * exp(-0.1 * position)
            + 0.05 * number density - 1.0 * (highest cosine to a sentence already picked).
    Weights come from 5-fold cross-validation on 54 English + 54 Slovak news
    articles (14 + 14 tuned earlier, 40 + 40 held out and written blind), on the
    mean of "all facts kept" and "facts without digits kept" (scripts/bench_final.py).
    Honest result: about 44% against 42% for LSA and 41% for random picks, i.e. a
    small gain that is not statistically significant; it keeps far more of the
    headline facts than LSA (62-68% vs 45-48%) because of the position prior.
    Earlier weights (number density 0.3, no position) fell to random level on the
    held-out articles.
    """

    stop_words: frozenset = frozenset()

    def __init__(self, stemmer=None):
        self._stem = stemmer or (lambda w: w)

    def _terms(self, text):
        import re

        out = []
        for w in re.findall(r"[\w$%][\w.,'$%-]*", text.lower()):
            w = w.strip(".,'-")  # strip BEFORE stemming: "profits," and "profits" must be one term
            if w and w not in self.stop_words:
                out.append(self._stem(w))
        return out

    def __call__(self, document, count):
        import math
        import re
        from collections import Counter

        sents = list(document.sentences)
        n = len(sents)
        terms = [self._terms(str(x)) for x in sents]
        df = Counter(t for ts in terms for t in set(ts))
        idf = {t: math.log((n + 1) / (c + 0.5)) + 1 for t, c in df.items()}

        def unit(v):
            norm = math.sqrt(sum(x * x for x in v.values()))
            return {k: x / norm for k, x in v.items()} if norm else {}

        vecs = [unit({t: (1 + math.log(v)) * idf[t] for t, v in Counter(ts).items()}) for ts in terms]
        total = Counter()
        for v in vecs:
            total.update(v)
        centroid = unit(total)

        def cos(a, b):  # both sides are unit vectors
            if len(a) > len(b):
                a, b = b, a
            return sum(x * b.get(k, 0.0) for k, x in a.items())

        base = []
        for pos, (x, v) in enumerate(zip(sents, vecs)):
            text = str(x)
            dens = len(re.findall(r"\d", text)) / max(1, len(text.split()))
            base.append(0.5 * cos(v, centroid) + 0.1 * math.exp(-0.1 * pos) + 0.05 * min(1.0, dens * 8))
        # greedy pick; maxsim[i] = highest similarity of sentence i to anything already picked
        maxsim = [0.0] * n
        left, picked, chars = set(range(n)), [], 0
        while left and len(picked) < count and chars < _MAX_CHARS:
            best = max(left, key=lambda i: base[i] - maxsim[i])
            picked.append(best)
            left.discard(best)
            chars += len(str(sents[best]))
            for i in left:
                sim = cos(vecs[i], vecs[best])
                if sim > maxsim[i]:
                    maxsim[i] = sim
        return tuple(sents[i] for i in sorted(picked))


def summarize_text(
    text: str,
    lang: str = "sk",
    algorithm: str = "lsa",
    ratio: float = 0.2,
    sentences: int = 3,
) -> str:
    try:
        stripped = text.strip() if isinstance(text, str) else ""
        if not stripped:
            return ""

        # (a) lang normalize
        norm_raw = lang.strip().lower() if isinstance(lang, str) else "en"
        if norm_raw == "auto":
            norm_raw = "en"
        if norm_raw in ("sk", "sk-sk", "slovak"):
            lang_norm = "slovak"
        elif norm_raw in ("en", "english"):
            lang_norm = "english"
        elif norm_raw in ("cs", "czech"):
            lang_norm = "czech"
        else:
            lang_norm = "english"
        lang_alias = "czech" if lang_norm == "slovak" else lang_norm

        from sumy.parsers.plaintext import PlaintextParser
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.nlp.stemmers import Stemmer
        from sumy.utils import get_stop_words

        # (b) punkt_tab lazy on single Tokenizer instance
        try:
            tok = Tokenizer(lang_alias)
            parser = PlaintextParser.from_string(stripped, tok)
            sents = list(parser.document.sentences)
        except LookupError:
            import nltk

            nltk.download("punkt_tab", quiet=True)
            try:
                tok = Tokenizer(lang_alias)
                parser = PlaintextParser.from_string(stripped, tok)
                sents = list(parser.document.sentences)
            except LookupError:
                return stripped

        n = len(sents)
        # (c) empty/whitespace handled above; short passthrough via same tok
        if n < 3 or len(stripped) < 300:
            return stripped

        # (d) algorithm dispatch
        algo = algorithm.strip().lower() if isinstance(algorithm, str) else "lsa"

        # clamp ratio and sentences
        try:
            r = float(ratio)
        except Exception:
            r = 0.2
        r = max(0.05, min(0.5, r))
        try:
            s_min = int(sentences)
        except Exception:
            s_min = 3
        s_min = max(1, s_min)

        # count = max(s_min, max(1, int(n*r)) ) capped to n
        count = max(s_min, max(1, int(n * r)))
        if count > n:
            count = n

        # stemmer — fallback to english if lang unsupported
        try:
            stemmer = Stemmer(lang_norm)
        except Exception:
            try:
                stemmer = Stemmer("english")
            except Exception:
                stemmer = None  # type: ignore[assignment]

        summarizer = None  # type: ignore[assignment]
        if algo in ("lsa",):
            from sumy.summarizers.lsa import LsaSummarizer

            summarizer = LsaSummarizer(stemmer) if stemmer else LsaSummarizer()
        elif algo in ("lex-rank", "lexrank"):
            from sumy.summarizers.lex_rank import LexRankSummarizer

            summarizer = LexRankSummarizer(stemmer) if stemmer else LexRankSummarizer()
        elif algo in ("text-rank", "textrank", "text_rank"):
            from sumy.summarizers.text_rank import TextRankSummarizer

            summarizer = TextRankSummarizer(stemmer) if stemmer else TextRankSummarizer()
        elif algo == "luhn":
            from sumy.summarizers.luhn import LuhnSummarizer

            summarizer = LuhnSummarizer(stemmer) if stemmer else LuhnSummarizer()
        elif algo == "edmundson":
            from sumy.summarizers.edmundson import EdmundsonSummarizer

            summarizer = EdmundsonSummarizer(stemmer) if stemmer else EdmundsonSummarizer()
            # bonus/stigma/null via parser. bonus_words and stigma_words used
            # to both be "every word in the document", so _rate_sentence's
            # (bonus_count - stigma_count) netted to 0 for every sentence and
            # the cue method was a silent no-op. stigma is the stop-word list
            # (already needed for null_words below); bonus is the document's
            # content words — the ones stigma leaves out.
            try:
                stop = get_stop_words(lang_norm)
            except Exception:
                stop = frozenset()
            try:
                doc_words = parser.document.words  # type: ignore[attr-defined]
                content_words = [w for w in doc_words if w.lower() not in stop]
                summarizer.bonus_words = content_words or doc_words  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                summarizer.stigma_words = stop  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                summarizer.null_words = stop  # type: ignore[attr-defined]
            except Exception:
                pass
        elif algo == "centroid":
            summarizer = _CentroidSummarizer(stemmer.__call__ if stemmer else None)
        elif algo in ("sum-basic", "sumbasic"):
            from sumy.summarizers.sum_basic import SumBasicSummarizer

            summarizer = SumBasicSummarizer(stemmer) if stemmer else SumBasicSummarizer()
        elif algo in ("kl", "kl-sum"):
            from sumy.summarizers.kl import KLSummarizer

            summarizer = KLSummarizer(stemmer) if stemmer else KLSummarizer()
        elif algo == "reduction":
            from sumy.summarizers.reduction import ReductionSummarizer

            summarizer = ReductionSummarizer(stemmer) if stemmer else ReductionSummarizer()
        else:
            from sumy.summarizers.lsa import LsaSummarizer

            summarizer = LsaSummarizer(stemmer) if stemmer else LsaSummarizer()

        try:
            summarizer.stop_words = get_stop_words(lang_norm)  # type: ignore[attr-defined]
        except Exception:
            pass

        # (e) join
        try:
            result = " ".join(str(s) for s in summarizer(parser.document, count))
        except Exception:
            return stripped
        if not result.strip():
            return stripped

        # (f) truncate to 5000 at sentence-boundary first then word-boundary fallback
        result = result.strip()
        if len(result) > _MAX_CHARS:
            result = _truncate(result, _MAX_CHARS)
        return result

    except ImportError:
        return text.strip() if isinstance(text, str) else ""
