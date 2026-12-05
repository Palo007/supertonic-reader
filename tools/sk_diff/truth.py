"""How should this Slovak word sound: expected phones per word, with provenance.

Families (independence is by family, not by source):
  E espeak word by word (judge.phones; slovak.to_ipa belongs here too)
  W Wiktionary: WikiPron slk_latn_broad.tsv + kaikki - ONE family
  C Czech table - votes only on hard/soft t/d/n before e/i, only for loans
  R own rules: loan detector, prefix boundary, sentence post-rules
  U ear: data/sk_ear_verdicts.json (+ the user's reports, which only flag)
  L stored votes of a language model: data/sk_diff_llm_votes.json (phones + loan flag)
A site is `auto` when >= 2 families agree and none disagrees (R counts only
together with C or U), `conflict` when families disagree, else `hold-ear`.
L never decides alone (D13, restoring D4): it makes a site `auto` only together with W, C or U
(never with R alone, never with G alone), and none of W, C, U, R, G may disagree (a dissent from E
alone is recorded in `dissent`, not blocking: espeak softens loans and compounds).
L's loan flag may only make E abstain at a SOFT site; it never creates a loan decision (C, R,
prefix rules keep using the detector). A site that was `auto` without L stays `auto` whatever L says.
Votes of an annotator that is not in the file's "accepted_annotators" are ignored with a warning.
  G grammar (decision D12): the d/t/n before the shortened ending -eho/-emu/-ej/-e of an adjective after a long
    syllable is HARD. It votes only on that one SOFT site and only when the adjective lexicon
    (data/sk_adjectives.json) confirms a lemma in SHORT -y (krasny; never -y with acute: uplny -> uplne is
    the adverb); for -e also when pos.decide() on the sentence context says ADJ. For -eho/-emu/-ej G is one
    ordinary family: it needs one more agreeing family to make a site auto. For the -e adjective/adverb
    homograph G never makes a site auto; it can only turn a conflict into `hold-ear`.
  I lemma inheritance (decision D15): see Truth._inherit.
"""
from __future__ import annotations

import argparse
import bisect
import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import labels, loan, postrules

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "sources"
CACHE = ROOT / "out" / "sk-diff"
FAMILIES = ("E", "W", "C", "R", "U", "L", "G", "I")
LLM_VOTES = ROOT / "data" / "sk_diff_llm_votes.json"
USER_REPORTED = frozenset({
    "tunika", "tunike", "vtedy", "beštie", "teurg", "podíde", "odvtedy", "tunela", "paniky",
    "tunel", "panike", "kredencov", "diaľnicu", "nekropoly", "zvláštne", "audienciu"})
PREFIXES = ("od", "pod", "nad", "pred", "roz", "bez")
PARADIGM_ENDINGS = ("ami", "ách", "och", "mi", "ov", "om", "ou", "y", "i", "e", "a", "u")   # D15 lemma guess
SUFFIX_PREFIXES = PREFIXES + ("do", "na", "za", "po", "vy", "pri", "pre", "u", "s", "z", "v")

# ---------------------------------------------------------------- spelling -> units
_V = {"a": {"a"}, "á": {"aː", "a"}, "ä": {"e"}, "e": {"e"}, "é": {"eː", "e"}, "i": {"i"}, "í": {"iː", "i"},
      "y": {"i"}, "ý": {"iː", "i"}, "o": {"o"}, "ó": {"oː", "o"}, "u": {"u"}, "ú": {"uː", "u"}}
_C = {"b": ["b", "p"], "c": ["ts"], "č": ["tʃ", "dʒ"], "d": ["d", "t", "ɟ", "c"], "ď": ["ɟ", "c", "d"],
      "f": ["f", "v"], "g": ["ɡ", "k"], "h": ["h", "x"], "k": ["k", "ɡ"], "l": ["l", "ʎ"],
      "ĺ": ["l", "lː"], "ľ": ["ʎ", "l"], "m": ["m"], "n": ["n", "ɲ", "ŋ", "m"], "ň": ["ɲ", "n"],
      "p": ["p", "b"], "r": ["r"], "ŕ": ["r"], "s": ["s", "z"], "š": ["ʃ", "ʒ"],
      "t": ["t", "d", "c", "ɟ"], "ť": ["c", "t", "ɟ"], "v": ["v", "f", "w"], "z": ["z", "s"],
      "ž": ["ʒ", "ʃ"], "j": ["j"], "w": ["v", "w"], "q": ["k"]}
VOICED_L = {"b", "d", "ď", "g", "h", "z", "ž", "dz", "dž"}
VOICELESS_L = {"p", "t", "ť", "k", "ch", "f", "s", "š", "c", "č"}
GLIDE_LABELS = {"j", "ja", "ju", "ia", "ie", "iu"}


def _S(*xs):
    return frozenset(xs)


def _glide(second) -> list:
    """options for i + vowel written together"""
    sec = _S(*second)
    opts = [(_S("j"), sec), (_S("i"), sec), (_S("i"), _S("j"), sec)]
    if len(second) == 1:
        v = next(iter(second))
        opts.insert(0, (_S("i" + v),))
        opts.insert(1, (_S("j" + v),))
    return opts


_DIGRAPH = {
    "ia": _glide({"a"}), "ie": _glide({"e"}), "iu": _glide({"u"}), "io": _glide({"o"}),
    "iá": _glide({"aː", "a"}), "ié": _glide({"eː", "e"}), "iú": _glide({"uː", "u"}),
    "au": [(_S("au"),), (_S("a"), _S("u")), (_S("a"), _S("w"))],
    "eu": [(_S("eʊ"),), (_S("e"), _S("u")), (_S("e"), _S("w"))],
    "ou": [(_S("o"), _S("u")), (_S("o"), _S("w"))],
    "ô": [(_S("uo"),), (_S("u"), _S("o")), (_S("w"), _S("o")), (_S("o"),)],
    "dz": [(_S("d"), _S("z")), (_S("t"), _S("s")), (_S("ts"),), (_S("d"),)],
    "dž": [(_S("dʒ"),), (_S("tʃ"),), (_S("d"), _S("ʒ"))],
    "ch": [(_S("x"),), (_S("h"),)],
    "x": [(_S("k"), _S("s"))],
}


@dataclass
class Unit:
    text: str
    start: int
    end: int
    options: list


def parse_units(word: str) -> list[Unit]:
    w = word.lower()
    out: list[Unit] = []
    i = 0
    while i < len(w):
        two = w[i:i + 2]
        if two in _DIGRAPH:
            out.append(Unit(two, i, i + 2, _DIGRAPH[two])); i += 2
        elif w[i] in _DIGRAPH:                              # ô, x
            out.append(Unit(w[i], i, i + 1, _DIGRAPH[w[i]])); i += 1
        elif w[i] in _V:
            out.append(Unit(w[i], i, i + 1, [(_S(*_V[w[i]]),)])); i += 1
        elif w[i] in _C:
            s = _S(*_C[w[i]])
            if len(two) == 2 and two[1] == w[i]:            # doubled consonant
                out.append(Unit(two, i, i + 2, [(s, s), (s,)])); i += 2
            else:
                out.append(Unit(w[i], i, i + 1, [(s,)])); i += 1
        else:
            return []                                         # a letter we cannot align
    return out


def align(units: list[Unit], ph: list[str]):
    """[(j0, j1, option_index)] per unit, consuming all of ph; or None."""
    n, m = len(units), len(ph)
    memo: dict = {}

    def go(k, j):
        if k == n:
            return [] if j == m else None
        key = (k, j)
        if key in memo:
            return memo[key]
        res = None
        for oi, opt in enumerate(units[k].options):
            if j + len(opt) > m:
                continue
            if all(ph[j + t] in opt[t] for t in range(len(opt))):
                rest = go(k + 1, j + len(opt))
                if rest is not None:
                    res = [(j, j + len(opt), oi)] + rest
                    break
        memo[key] = res
        return res

    return go(0, 0)


# ---------------------------------------------------------------- sites
@dataclass
class Site:
    cls: str
    start: int
    end: int
    unit: int
    text: str

    @property
    def key(self):
        return (self.cls, self.start)


def _vclass(text: str):
    if text in VOICED_L:
        return "voiced"
    if text in VOICELESS_L:
        return "voiceless"
    return None


def sites_of(units: list[Unit]) -> list[Site]:
    out: list[Site] = []
    n = len(units)
    for k, u in enumerate(units):
        t = u.text
        if t in ("t", "d", "n") and k + 1 < n and units[k + 1].text[0] in "eéií":
            out.append(Site("SOFT", u.start, units[k + 1].end, k, t))
        if t in ("ia", "ie", "iu", "io", "iá", "ié", "iú", "au", "eu"):
            out.append(Site("HIATUS", u.start, u.end, k, t))
        if t in ("á", "é", "í", "ó", "ú", "ý"):
            out.append(Site("LENGTH", u.start, u.end, k, t))
        vc = _vclass(t)
        if vc:
            prev = _vclass(units[k - 1].text) if k else None
            nxt = _vclass(units[k + 1].text) if k + 1 < n else None
            if (prev and prev != vc) or (nxt and nxt != vc) or (k == n - 1 and vc == "voiced"):
                out.append(Site("VOICE", u.start, u.end, k, t))
        if t == "v":
            nxt = _vclass(units[k + 1].text) if k + 1 < n else None
            if k == n - 1 or nxt == "voiceless":
                out.append(Site("VOICE", u.start, u.end, k, t))
    return out


def value_of(cls: str, unit: Unit, sl: list[str]):
    if not sl:
        return None
    if cls == "SOFT":
        p = sl[0]
        return "soft" if p in ("c", "ɟ", "ɲ") else "hard" if p in ("t", "d", "n") else None
    if cls == "HIATUS":
        if unit.text in ("au", "eu"):
            return "diph" if len(sl) == 1 else "two"
        return "glide" if any(p in GLIDE_LABELS for p in sl) else "plain"
    if cls == "LENGTH":
        return "long" if sl[0].endswith("ː") else "short"
    if cls == "VOICE":
        p = sl[-1]
        if unit.text == "v":
            return p if p in ("v", "f", "w") else None
        if p in postrules.VOICED:
            return "voiced"
        if p in postrules.VOICELESS or p in ("ts", "f"):
            return "voiceless"
        return None
    return None


def _site_values(w: str, ph: list[str]):
    """{(cls,start): value} of a phone list for the sites of w; None if it does not align."""
    units = parse_units(w)
    al = align(units, ph) if units else None
    if al is None:
        return None
    vals = {}
    for s in sites_of(units):
        j0, j1, _ = al[s.unit]
        vals[s.key] = value_of(s.cls, units[s.unit], ph[j0:j1])
    return vals


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---------------------------------------------------------------- source tables
def load_wikipron(path: Path) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        w, p = line.split("\t", 1)
        out.setdefault(w.lower(), []).append(labels.normalize(p.split()))
    return out


def kaikki_index(path: Path | None = None, cache: Path | None = None) -> dict[str, list[str]]:
    """word -> IPA strings from kaikki (streamed once, cached)."""
    path = path or SRC / "kaikki.org-dictionary-Slovak.jsonl"
    cache = cache or CACHE / "kaikki_ipa.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    idx: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"ipa"' not in line:
                continue
            d = json.loads(line)
            w = d.get("word", "")
            if not w or " " in w:
                continue
            for s in d.get("sounds", []):
                ipa = s.get("ipa")
                if ipa and ipa not in idx.setdefault(w.lower(), []):
                    idx[w.lower()].append(ipa)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    return idx


def load_kaikki(idx: dict[str, list[str]]) -> dict[str, list[list[str]]]:
    out = {}
    for w, ipas in idx.items():
        seen = []
        for ipa in ipas:
            ph = labels.normalize(labels.tokenize_ipa(ipa))
            if ph and ph not in seen:
                seen.append(ph)
        if seen:
            out[w] = seen
    return out


def merge_w(*tables) -> dict[str, list[list[str]]]:
    """WikiPron and kaikki are both Wiktionary: one table, one family."""
    out: dict[str, list[list[str]]] = {}
    for t in tables:
        for w, vs in t.items():
            for v in vs:
                if v not in out.setdefault(w, []):
                    out[w].append(v)
    return out


def lemma_index(paths=None, cache: Path | None = None) -> dict[str, str]:
    """form -> lemma (lowercase, most frequent) from the UD conllu files."""
    cache = cache or CACHE / "ud_lemma.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from collections import Counter, defaultdict
    cnt: dict = defaultdict(Counter)
    for p in paths or sorted(SRC.glob("sk_snk-ud-*.conllu")):
        for line in open(p, encoding="utf-8"):
            if not line[:1].isdigit():
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) > 2 and c[0].isdigit() and c[2].isalpha():
                cnt[c[1].lower()][c[2].lower()] += 1
    idx = {f: cs.most_common(1)[0][0] for f, cs in cnt.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    return idx


def kaikki_lemma_index(path: Path | None = None, cache: Path | None = None) -> dict[str, list[str]]:
    """form -> [lemma] from the kaikki "forms" tables of lemma entries (streamed once, cached)."""
    path = path or SRC / "kaikki.org-dictionary-Slovak.jsonl"
    cache = cache or CACHE / "kaikki_lemma.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    idx: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"forms"' not in line:
                continue
            d = json.loads(line)
            lem = (d.get("word") or "").lower()
            if not lem or " " in lem or any("form_of" in s or "alt_of" in s for s in d.get("senses", [])):
                continue
            for it in d.get("forms") or []:
                fm = (it.get("form") or "").lower()
                if fm and fm != lem and fm.isalpha() and lem not in idx.setdefault(fm, []):
                    idx[fm].append(lem)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    return idx


@lru_cache(maxsize=None)
def _espeak_word(w: str) -> tuple[str, ...]:
    from tools.sk_loop import judge
    return tuple(labels.normalize(judge.phones(w)[0]))


def load_llm_votes(path: Path | None = None) -> dict:
    """data/sk_diff_llm_votes.json -> {word: entry} (empty when the file is missing).

    D13: only votes whose "annotator" is in the file's "accepted_annotators" are kept; the others are
    ignored with a warning (a file without the list accepts nothing)."""
    try:
        doc = json.loads(Path(path or LLM_VOTES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    words = doc.get("words", {}) if isinstance(doc, dict) else {}
    ok = doc.get("accepted_annotators") if isinstance(doc, dict) else None
    ok = set(ok) if isinstance(ok, list) else set()
    out = {}
    for w, e in words.items():
        who = e.get("annotator") if isinstance(e, dict) else None
        if who in ok:
            out[w] = e
        else:
            warnings.warn(f"L vote for {w!r} ignored: annotator {who!r} is not in accepted_annotators (D13)")
    return out


def _swap_soft(p: str, to: str) -> str:
    soft = {"t": "c", "d": "ɟ", "n": "ɲ"}
    hard = {v: k for k, v in soft.items()}
    return soft.get(p, p) if to == "soft" else hard.get(p, p)


def _rewrite(cls: str, unit: Unit, sl: list[str], to: str) -> list[str]:
    if cls == "LENGTH":
        p = sl[0].rstrip("ː")
        return [p + "ː" if to == "long" else p] + sl[1:]
    if cls == "HIATUS":
        if unit.text in ("au", "eu"):
            return [{"au": "au", "eu": "eʊ"}[unit.text]] if to == "diph" else [unit.text[0], "u"]
        v = sl[-1]
        if len(sl) == 1 and len(v) == 2 and v[0] in "ij":
            v = v[1]
        return ["i", "j", v] if to == "glide" else ["i", v]
    if cls == "VOICE":
        if unit.text == "v":
            return [to]
        p = sl[-1]
        q = postrules.VOICED.get(p, p) if to == "voiceless" else postrules.VOICELESS.get(p, p)
        return sl[:-1] + [q]
    return sl


class Truth:
    def __init__(self, e_fn=None, w=None, cz=None, lemma=None, ear=None, user_reported=USER_REPORTED,
                 loan_threshold: float = loan.THRESHOLD, llm=None, vocab=None, forms=None):
        self.e_fn = e_fn or (lambda word: list(_espeak_word(word)))
        self.w = w or {}
        self.cz = cz or {}
        self.lemma = lemma or {}
        self.forms = {k.lower(): list(v) for k, v in (forms or {}).items()}   # kaikki form -> [lemma]
        self.ear = ear or {}
        self.llm = {k.lower(): v for k, v in (llm or {}).items()}
        self.vocab = vocab
        self.user_reported = {x.lower() for x in user_reported}
        self.threshold = loan_threshold
        self._cz_sorted = sorted(self.cz)
        self._w_sorted = sorted(self.w)

    @classmethod
    def default(cls):
        w = merge_w(load_wikipron(SRC / "slk_latn_broad.tsv"), load_kaikki(kaikki_index()))
        ear = json.loads((ROOT / "data" / "sk_ear_verdicts.json").read_text(encoding="utf-8")).get("words", {})
        try:
            vocab = labels.load_vocab()
        except (OSError, ValueError):
            vocab = None
        return cls(w=w, cz=load_wikipron(SRC / "ces_latn_narrow.tsv"), lemma=lemma_index(), ear=ear,
                   llm=load_llm_votes(), vocab=vocab, forms=kaikki_lemma_index())

    # -- family L
    def _l_phones(self, entry):
        """(phone list or None, reason) of an L entry: label alphabet checked when a vocab is known."""
        ph = entry.get("phones") if isinstance(entry, dict) else None
        if isinstance(ph, str):
            ph = ph.split()
        if not isinstance(ph, list) or not ph or not all(isinstance(x, str) and x for x in ph):
            return None, "no-phones"
        if self.vocab is not None:
            try:
                labels.strict_ids(ph, self.vocab)
            except labels.UnknownLabel as e:
                return None, f"unknown-label {e.token}"
        return list(ph), None

    # -- loans
    def _cz_stem(self, w: str):
        """The Czech word sharing the longest prefix (>= 5 letters) with w: (word, prefix length)."""
        if len(w) < 5:
            return None
        i = bisect.bisect_left(self._cz_sorted, w[:5])
        best = None
        while i < len(self._cz_sorted) and self._cz_sorted[i].startswith(w[:5]):
            c = self._cz_sorted[i]
            cp = _common_prefix(w, c)
            if best is None or cp > best[1] or (cp == best[1] and len(c) < len(best[0])):
                best = (c, cp)
            i += 1
        return best

    def _w_prefix(self, w: str):
        if len(w) < 4:
            return None
        i = bisect.bisect_left(self._w_sorted, w[:4])
        best = None
        while i < len(self._w_sorted) and self._w_sorted[i].startswith(w[:4]):
            c = self._w_sorted[i]
            cp = _common_prefix(w, c)
            if c != w and len(c) - cp <= 2 and len(w) - cp <= 4 and (best is None or cp > best[1] or (cp == best[1] and len(c) < len(best[0]))):
                best = (c, cp)
            i += 1
        return best

    def czech_hard(self, w: str):
        """True: Czech has the word (or a >= 5-letter stem of it) with hard t/d/n before e/i."""
        cand = w if w in self.cz else (self._cz_stem(w) or (None,))[0]
        for ph in self.cz.get(cand, []):
            vals = _site_values(cand, ph)
            soft = [v for (c, _), v in (vals or {}).items() if c == "SOFT" and v]
            if soft:
                return all(v == "hard" for v in soft)
        return None

    def loan_score(self, w: str) -> float:
        return loan.loan_score(w, self.czech_hard(w))

    # -- per-family site votes
    def _fam_votes(self, w: str, table: dict, sites: list[Site], only=None, prefix_skip_soft=False):
        """Votes of one table for the sites of w -> {key: (value, derived)}."""
        votes: dict = {}

        def pack(vs):
            return vs[0] if len(set(vs)) == 1 else "split:" + "/".join(sorted(set(vs)))

        if table.get(w):
            per = [_site_values(w, p) for p in table[w]]
            for s in sites:
                if only and s.cls not in only:
                    continue
                vs = [p.get(s.key) for p in per if p is not None and p.get(s.key)]
                if vs:
                    votes[s.key] = (pack(vs), None)
            return votes
        cands = []                      # (word in the table, common prefix length)
        lem = self.lemma.get(w)
        if lem and lem != w and lem in table:
            cands.append((lem, _common_prefix(w, lem)))
        if table is self.cz:
            best = self._cz_stem(w)
            if best:
                cands.append(best)
        for cand, cp in cands:
            if table is self.cz and cp < 5:
                continue
            csites = {s.key: s for s in sites_of(parse_units(cand))}
            per = [_site_values(cand, p) for p in table.get(cand, [])]
            for s in sites:
                if s.key in votes or s.key not in csites or (only and s.cls not in only):
                    continue
                if s.end > cp or csites[s.key].end > cp:      # the site must lie inside the common prefix
                    continue
                vs = [p.get(s.key) for p in per if p is not None and p.get(s.key)]
                if vs:
                    votes[s.key] = (pack(vs), "derived")
        if table is self.w:        # fallback lemma guess: the W entry with the longest common prefix (>= 4)
            best = self._w_prefix(w)
            if best:
                cand, cp = best
                csites = {s.key: s for s in sites_of(parse_units(cand))}
                per = [_site_values(cand, p) for p in table.get(cand, [])]
                for s in sites:
                    if s.key in votes or s.key not in csites or (only and s.cls not in only):
                        continue
                    if prefix_skip_soft and s.cls == "SOFT":    # a native look-alike says nothing about a loan
                        continue
                    if s.end > cp or csites[s.key].end > cp:
                        continue
                    vs = [p.get(s.key) for p in per if p is not None and p.get(s.key)]
                    if vs:
                        votes[s.key] = (pack(vs), "derived-prefix")
        return votes

    def _g_site(self, w: str, context):
        """D12: start index of the consonant whose SOFT site is hard by the rhythmic law, else None."""
        from tools.sk_diff import grammar
        if not grammar.candidate(w):
            return None
        tokens, i = context if context else ([w], 0)
        if w.endswith("e") and not w.endswith(("eho", "emu", "ej")) and not context:
            return None                                  # -e needs the sentence to tell adjective from adverb
        lex = getattr(self, "g_lexicon", None)
        if lex is None:
            lex = grammar._lexicon()
        clf = getattr(self, "g_classify", None) or grammar._classify
        hit = grammar.is_adjective_site(w, list(tokens), i, lex, clf, strict=True)
        return None if hit is None else len(hit[0]) - 1

    def _inherit(self, w: str, sites: list[Site]) -> dict:
        """D15 (lemma inheritance): {site key: (value, lemma, lemma_is_loan)} for SOFT sites of the inflected form w.

        A form inherits the settled SOFT truth of its lemma's same stem site when (a) the site is stem-internal:
        the consonant AND its following vowel both lie inside the stem the form shares with the lemma (so
        student -> studenti, kabinet -> kabinete, whose site is stem-final consonant + ending vowel, never
        inherit), (b) the lemma's site is `auto`, (c) the caller checks that the form's own families do not
        contradict it. Lemmas come from the UD treebank and the kaikki forms tables."""
        lems = []
        for lem in [self.lemma.get(w)] + self.forms.get(w, []):
            if lem and lem != w and lem not in lems:
                lems.append(lem)
        if not lems:                       # no table knows the form: strip a noun ending, keep a KNOWN word
            known = set(self.w) | set(self.llm) | set(self.ear) | self.user_reported
            for end in PARADIGM_ENDINGS:
                if w.endswith(end) and len(w) - len(end) >= 4 and w[:-len(end)] in known and w[:-len(end)] not in lems:
                    lems.append(w[:-len(end)])
        out: dict = {}
        soft = [s for s in sites if s.cls == "SOFT"]
        if not lems or not soft:
            return out
        per = []
        for lem in lems:
            cp = _common_prefix(w, lem)
            r = self.expected(lem, inherit=False)
            per.append((lem, cp, r))
        for s in soft:
            found = set()
            for lem, cp, r in per:
                if s.end > cp:                                  # ending vowel or consonant is not shared stem
                    continue
                ls = next((x for x in r["sites"] if x["class"] == "SOFT" and x["span"][0] == s.start), None)
                if ls is None or ls["span"][1] > cp or ls["status"] != "auto" \
                        or str(ls["agreed"]).startswith("split") or ls["letters"] != w[s.start:s.end]:
                    continue
                found.add((ls["agreed"], lem, bool(r["loan"] or r["l"]["loan"] is True or "abstained" in ls)))
            if len({f[0] for f in found}) == 1:
                v, lem, ln = sorted(found)[0]
                out[s.key] = (v, lem, ln)
        return out

    def expected(self, word: str, prev_word: str | None = None, next_word: str | None = None,
                 context=None, inherit: bool = True) -> dict:
        w = word.lower()
        e_ph = list(self.e_fn(w))
        units = parse_units(w)
        sites = sites_of(units) if units else []
        al = align(units, e_ph) if units else None
        score = self.loan_score(w)
        is_loan = score >= self.threshold
        l_entry = self.llm.get(w)
        l_ph, l_reason, l_al = None, None, None
        e_abstain_loan = is_loan                      # D13: L's loan flag may only make E abstain, never decide
        if isinstance(l_entry, dict) and l_entry.get("loan") is True:
            e_abstain_loan = True
        if l_entry is not None:
            l_ph, l_reason = self._l_phones(l_entry)
            if l_ph is not None:
                l_al = align(units, l_ph) if units else None
                if l_al is None:
                    l_ph, l_reason = None, "no-align"
        votes: dict = {s.key: {} for s in sites}
        derived: dict = {s.key: {} for s in sites}
        e_vals: dict = {}
        abstained: dict = {}
        reasons: dict = {s.key: [] for s in sites}

        def put(key, fam, val, der=False, why=None):
            votes[key][fam] = val
            if der:
                derived[key][fam] = der
            if why:
                reasons[key].append(why)

        if al:                                                     # E
            for s in sites:
                j0, j1, _ = al[s.unit]
                v = value_of(s.cls, units[s.unit], e_ph[j0:j1])
                if v:
                    e_vals[s.key] = v
                    if s.cls == "SOFT" and e_abstain_loan:      # D11: espeak has no loanword handling
                        abstained[s.key] = {"E": v, "abstained": "loan"}
                    else:
                        put(s.key, "E", v)
        for key, (v, der) in self._fam_votes(w, self.w, sites, prefix_skip_soft=is_loan).items():            # W
            put(key, "W", v, der)
        if w not in self.w:                                        # W: PREFIX + a word W knows -> its sites
            for pre in SUFFIX_PREFIXES:
                w2 = w[len(pre):]
                if not w.startswith(pre) or len(w2) < (3 if pre in PREFIXES else 4) or w2 not in self.w:
                    continue
                per = [_site_values(w2, p) for p in self.w[w2]]
                for s in sites:
                    if s.start < len(pre) or "W" in votes[s.key] or (s.cls == "SOFT" and is_loan):
                        continue
                    vs = [p.get((s.cls, s.start - len(pre))) for p in per if p is not None]
                    vs = [v for v in vs if v]
                    if vs:
                        put(s.key, "W", vs[0] if len(set(vs)) == 1 else "split:" + "/".join(sorted(set(vs))),
                            "derived-suffix")
                break
        if is_loan:                                                # C: loans, soft/hard only
            # Czech spells de/te/ne hard in every word (soft is dě/tě/ně), so its
            # vote says nothing before e; it only tells loans from natives before i.
            before_i = {s.key for s in sites
                        if w[s.start + 1:s.start + 2] in ("i", "í")}
            for key, (v, der) in self._fam_votes(w, self.cz, sites, only={"SOFT"}).items():
                if key in before_i:
                    put(key, "C", v, der)
                else:
                    abstained.setdefault(key, {})["C"] = v
        for s in sites:                                            # R: loan rule, prefix boundary
            if s.cls != "SOFT":
                continue
            if is_loan:
                put(s.key, "R", "hard", why="loan")
            for p in PREFIXES:
                if w.startswith(p) and s.start == len(p) - 1 and w[s.start + 1:s.start + 2] in ("i", "í"):
                    put(s.key, "R", "hard", why="prefix-" + p)
        if l_al is not None:                                       # L: same alignment as the other sources
            for s in sites:
                j0, j1, _ = l_al[s.unit]
                v = value_of(s.cls, units[s.unit], l_ph[j0:j1])
                if v:
                    put(s.key, "L", v)
        verdict = self.ear.get(w)                                  # U
        if verdict in ("hard", "soft"):
            for s in sites:
                if s.cls == "SOFT":
                    put(s.key, "U", verdict)
        elif w in self.user_reported and is_loan:                  # a report votes only for a loan's SOFT sites
            for s in sites:
                if s.cls == "SOFT":
                    put(s.key, "U", "hard", why="user-reported")

        g_at = self._g_site(w, context)
        g_e = not w.endswith(("eho", "emu", "ej"))              # the -e adjective/adverb homograph
        if g_at is not None:                                       # G (D12)
            for s in sites:
                if s.cls == "SOFT" and s.start == g_at:
                    put(s.key, "G", "hard", why="grammar-D12" + ("-e" if g_e else ""))

        def status_no_l(key, v):
            vals = set(v.values())
            if not vals:
                return "hold-ear", None, []
            if len(vals) > 1:
                return "conflict", None, sorted(v)
            agreed = next(iter(vals))
            fams = sorted(v)
            if key in abstained:                  # loan SOFT site: two of {C, R, U}
                cnt = len([f for f in fams if f in ("C", "R", "U")])
            else:
                cnt = len([f for f in fams if f != "R"]) + (1 if "R" in fams and ("C" in fams or "U" in fams) else 0)
            return ("auto" if cnt >= 2 and not agreed.startswith("split") else "hold-ear"), agreed, fams

        def status_l(key, v):
            if "L" not in v:
                return status_no_l(key, v)
            base = {f: x for f, x in v.items() if f != "L"}
            st, agreed, _f = status_no_l(key, base)
            if st == "auto":                       # settled without L: L cannot take it back
                return st, agreed, sorted(v)
            lv = v["L"]
            sup = [f for f in ("W", "C", "U") if v.get(f) == lv]       # D13: never R alone, never G alone
            dis = [f for f in ("W", "C", "U", "R", "G") if f in v and v[f] != lv]
            if sup and not dis:
                return "auto", lv, sorted(v)
            if dis or v.get("E", lv) != lv:
                return "conflict", None, sorted(v)
            return "hold-ear", lv, sorted(v)

        def status_g(key, v):
            if "G" not in v or not g_e:                            # -eho/-emu/-ej: G is an ordinary family
                return status_l(key, v)
            rest = {f: x for f, x in v.items() if f != "G"}        # D12: -e homograph, G never makes auto
            st, agreed, fams = status_l(key, rest)
            fams = sorted(set(fams) | {"G"})
            if st in ("auto", "conflict"):
                if st == "conflict" and v["G"] in rest.values():
                    return "hold-ear", None, fams
                return st, agreed, fams
            return "hold-ear", (v["G"] if not rest or set(rest.values()) == {v["G"]} else None), fams

        inh = self._inherit(w, sites) if inherit else {}

        def status_of(key):
            v = votes[key]
            st, agreed, fams = status_g(key, v)
            if st in ("hold-ear", "conflict") and key in inh:      # (an E-only dissent against a loan lemma is ignored below)                    # D15: lemma inheritance
                iv, _lem, lem_loan = inh[key]
                own = [f for f, x in v.items() if x != iv and not (f == "E" and lem_loan)]
                if not own:
                    return "auto", iv, sorted(set(fams) | {"I"})
            return st, agreed, fams

        phones = list(e_ph)
        if al:                          # consensus: rewrite auto sites that differ from E, then post-rules
            new: list[str] = []
            spans = []
            by_unit: dict = {}
            for s in sites:
                by_unit.setdefault(s.unit, []).append(s)
            for k in range(len(units)):
                j0, j1, _ = al[k]
                sl = e_ph[j0:j1]
                for s in by_unit.get(k, []):
                    st, agreed, _f = status_of(s.key)
                    if st == "auto" and agreed != e_vals.get(s.key):
                        sl = ([_swap_soft(sl[0], agreed)] + sl[1:]) if s.cls == "SOFT" else _rewrite(
                            s.cls, units[k], sl, agreed)
                spans.append((len(new), len(new) + len(sl)))
                new.extend(sl)
            phones = new
            prev_ph = list(self.e_fn(prev_word.lower())) if prev_word else None
            nxt_ph = list(self.e_fn(next_word.lower())) if next_word else None
            post, changes = postrules.apply(phones, prev_ph, nxt_ph, loan=is_loan)
            for c in changes:       # every site a post-rule changed is tagged R
                k = next((k for k, (a, b) in enumerate(spans) if a <= c.index < b), None)
                if k is None:
                    continue
                cls = "HIATUS" if c.rule == "hiatus-glide" else "VOICE"
                s = next((s for s in sites if s.unit == k and s.cls == cls), None)
                if s is None:
                    s = Site(cls, units[k].start, units[k].end, k, units[k].text)
                    sites.append(s)
                    votes[s.key], derived[s.key], reasons[s.key] = {}, {}, []
                    v = value_of(cls, units[k], phones[spans[k][0]:spans[k][1]])
                    if v:
                        e_vals[s.key] = v
                        put(s.key, "E", v)
                if l_al is not None and "L" not in votes[s.key]:
                    lv = value_of(cls, units[k], l_ph[l_al[k][0]:l_al[k][1]])
                    if lv:
                        put(s.key, "L", lv)
                if cls == "HIATUS":
                    val = "glide"
                elif units[k].text == "v":
                    val = c.after
                else:
                    val = "voiced" if c.after in postrules.VOICED else "voiceless"
                put(s.key, "R", val, why=c.rule)
            phones = post
        out_sites = []
        for i, s in enumerate(sorted(sites, key=lambda s: (s.start, s.cls))):
            st, agreed, fams = status_of(s.key)
            alt = [] if st == "auto" else sorted({v for v in votes[s.key].values()} - {e_vals.get(s.key)})
            vals = dict(votes[s.key])
            dk = dict(derived[s.key])
            if "I" in fams:
                vals["I"], dk["I"] = agreed, "lemma-D15:" + inh[s.key][1]
            out_sites.append({
                "index": i, "class": s.cls, "span": [s.start, s.end], "letters": w[s.start:s.end],
                "values": vals, "agreed": agreed, "families": fams, "status": st,
                "derived": sorted(dk), "derived_kind": dk,
                "reasons": reasons[s.key], "alt": alt, "e_value": e_vals.get(s.key),
                "dissent": sorted(f for f, x in vals.items() if x != agreed) if st == "auto" else [],
                **({"abstained": abstained[s.key]} if s.key in abstained else {})})
        return {"word": w, "phones": phones, "e_phones": e_ph, "aligned": al is not None,
                "loan_score": round(score, 3), "loan": is_loan,
                "l": {"entry": l_entry is not None, "vote": l_al is not None, "reason": l_reason,
                      "loan": l_entry.get("loan") if isinstance(l_entry, dict) else None},
                "user_reported": w in self.user_reported, "sites": out_sites}


def _fmt(r: dict) -> str:
    def one(s):
        val = s["agreed"] or f"{s['e_value'] or '-'}/{'|'.join(s['alt']) or '-'}"
        return f"{s['class']}:{val}({s['status']},{'+'.join(s['families']) or '-'}{'*' if s['derived'] else ''})"
    return f"{r['word']} | {' '.join(r['phones'])} | " + " ".join(one(s) for s in r["sites"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.sk_diff.truth")
    ap.add_argument("words", nargs="*")
    ap.add_argument("--gold", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    from .gold import GOLD
    words = list(a.words) + (list(GOLD) if a.gold else [])
    t = Truth.default()
    res = [t.expected(w) for w in words]
    for r in res[:20]:
        print(_fmt(r))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
