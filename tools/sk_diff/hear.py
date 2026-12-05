"""What did the engine actually say, per site, by forced choice (no audio cutting).

The phone string of the whole sentence is the expected phones of every word
(truth.expected + post-rules) joined. Only the TARGET word's sites vary, so the
carrier cancels in every margin. A site's margin is

    logP(best string with value A) - logP(best string with value B)

Sites of one word that lie within 2 phones of each other are scored jointly
(product of their readings, capped at 32 strings); the others one at a time with
everything else at its expected value. A reading that needs a label the
recognizer does not have is dropped; a site left without a needed reading is
`unjudgeable` - never guessed. A class that data/sk_diff_thresholds.json does not
mark `trusted` answers `cannot-hear` (its margins are still reported).

Everything is pure given `logp` (frames x labels log-probs): no model is loaded.
"""
from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

import numpy as np

from . import labels, postrules

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS_PATH = ROOT / "data" / "sk_diff_thresholds.json"
WORD_RE = re.compile(r"[^\W\d_]+")
PAUSE_RE = re.compile(r"[,.;:!?…]")
JOINT_GAP = 2        # sites this close (phones between them) are scored jointly
JOINT_CAP = 32       # max strings enumerated for one joint group

SOFT_OF = {"t": "c", "d": "ɟ", "n": "ɲ"}
HARD_OF = {v: k for k, v in SOFT_OF.items()}

# (voiceless readings, voiced readings) per pair; keys are the kind names
VOICE_PAIRS = {
    "p-b": ([["p"]], [["b"]]), "t-d": ([["t"]], [["d"]]), "k-ɡ": ([["k"]], [["ɡ"]]),
    "s-z": ([["s"]], [["z"]]), "ʃ-ʒ": ([["ʃ"]], [["ʒ"]]), "f-v": ([["f"]], [["v"]]),
    "x-h": ([["x"]], [["h"]]), "ts-dz": ([["ts"], ["t", "s"]], [["d", "z"]]),
    "tʃ-dʒ": ([["tʃ"], ["t", "ʃ"]], [["dʒ"], ["d", "ʒ"]]), "c-ɟ": ([["c"]], [["ɟ"]]),
}
# value names: first = the side where the margin is positive
POLES = {"SOFT": ("soft", "hard"), "VOICE": ("voiced", "voiceless"), "LENGTH": ("long", "short"),
         "HIATUS-iV": ("hiatus", "diph"), "HIATUS-eu": ("diph", "split")}
NEEDED = {"SOFT": {"soft", "hard"}, "VOICE": {"voiced", "voiceless"}, "LENGTH": {"long", "short"},
          "HIATUS-iV": {"D", "P", "G"}, "HIATUS-eu": {"diph", "two", "w"}}


class Unjudgeable(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- CTC
def ctc(logp: np.ndarray, ids: list[int], blank: int = 0) -> float:
    """log P(ids | audio): CTC forward algorithm (same as tools.sk_loop.judge.Judge.ctc)."""
    T = logp.shape[0]
    ext = [blank]
    for i in ids:
        ext += [i, blank]
    S = len(ext)
    if S // 2 > T:
        return float("-inf")
    ext = np.array(ext)
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    a = np.full(S, -np.inf)
    a[0] = logp[0, ext[0]]
    a[1] = logp[0, ext[1]]
    for t in range(1, T):
        prev1 = np.concatenate(([-np.inf], a[:-1]))
        prev2 = np.where(skip, np.concatenate(([-np.inf, -np.inf], a[:-2])), -np.inf)
        a = np.logaddexp(np.logaddexp(a, prev1), prev2) + logp[t, ext]
    return float(np.logaddexp(a[-1], a[-2]))


def greedy_decode(logp: np.ndarray, vocab: dict[str, int]) -> list[str]:
    """Mode B (logging only): best path, repeats collapsed, blanks dropped."""
    inv = {i: p for p, i in vocab.items()}
    blank = vocab.get("<pad>", 0)
    out, last = [], None
    for i in np.asarray(logp).argmax(axis=-1).tolist():
        if i != last and i != blank:
            out.append(inv.get(i, "?"))
        last = i
    return out


# ---------------------------------------------------------------- readings per site
def spec_for(cls: str, letters: str, span: list[str], vocab: dict[str, int]) -> dict:
    """The readings of one site: {kind, expected, readings[(tag, labels)], space}. Raises Unjudgeable."""
    span = list(span)
    if not span:
        raise Unjudgeable("empty-span")
    if cls == "SOFT":
        p = span[0]
        base = HARD_OF.get(p, p)
        if len(span) != 1 or base not in SOFT_OF:
            raise Unjudgeable(f"soft-span {span}")
        kind, expected = base, ("soft" if p in HARD_OF else "hard")
        readings = [("hard", [base]), ("soft", [SOFT_OF[base]])]
        space = "SOFT"
    elif cls == "LENGTH":
        if len(span) != 1:
            raise Unjudgeable(f"length-span {span}")
        p = span[0]
        short = p.rstrip("ː")
        kind, expected = short, ("long" if p.endswith("ː") else "short")
        readings = [("short", [short]), ("long", [short + "ː"])]
        space = "LENGTH"
    elif cls == "HIATUS" and letters in ("au", "eu"):
        first = letters[0]
        kind = "eu"
        expected = "diph" if len(span) == 1 else "split"
        dl = ("au", "aʊ") if letters == "au" else ("eʊ", "ɛʊ")
        readings = [("diph", [x]) for x in dl] + [("two", [first, "u"]), ("w", [first, "w"])]
        space = "HIATUS-eu"
    elif cls == "HIATUS":
        if span[0] in ("ja", "ju") and len(span) == 1:
            v, expected = span[0][1], "diph"
        elif span[0] == "j" and len(span) == 2:
            v, expected = span[1], "diph"
        elif span[0] == "i" and len(span) == 2:
            v, expected = span[1], "hiatus"
        elif span[0] == "i" and len(span) == 3 and span[1] == "j":
            v, expected = span[2], "hiatus"
        else:
            raise Unjudgeable(f"hiatus-span {span}")
        kind = "iV"
        readings = [("D", ["j", v]), ("P", ["i", v]), ("G", ["i", "j", v])]
        if v in ("a", "u"):
            readings.append(("D", ["j" + v]))       # composite labels ja / ju, best one wins
        space = "HIATUS-iV"
    elif cls == "VOICE":
        space = "VOICE"
        if letters == "v":
            if len(span) != 1 or span[0] not in ("v", "f", "w"):
                raise Unjudgeable(f"v-span {span}")
            kind = "v/f"
            expected = {"v": "voiced", "f": "voiceless", "w": "w"}[span[0]]
            readings = [("voiced", ["v"]), ("voiceless", ["f"]), ("w", ["w"])]
        else:
            found = None
            for k, (vl, vd) in VOICE_PAIRS.items():
                if span in vl:
                    found = (k, "voiceless")
                elif span in vd:
                    found = (k, "voiced")
                if found:
                    break
            if not found:
                raise Unjudgeable(f"voice-span {span}")
            kind, expected = found
            vl, vd = VOICE_PAIRS[kind]
            readings = [("voiceless", r) for r in vl] + [("voiced", r) for r in vd]
    else:
        raise Unjudgeable(f"class {cls}")
    ok = [(t, r) for t, r in readings if all(x in vocab for x in r)]
    have = {t for t, _ in ok}
    if not NEEDED[space] <= have:
        miss = sorted(NEEDED[space] - have)
        raise Unjudgeable(f"no label for reading {miss}")
    return {"cls": cls, "kind": kind, "letters": letters, "expected": expected,
            "readings": ok, "space": space}


def margins_of(space: str, best: dict[str, float]) -> dict[str, float | None]:
    g = lambda t: best.get(t, -math.inf)   # noqa: E731
    if space == "SOFT":
        m = {"m": g("soft") - g("hard")}
    elif space == "LENGTH":
        m = {"m": g("long") - g("short")}
    elif space == "VOICE":
        m = {"m": g("voiced") - g("voiceless")}
        if "w" in best:
            m["w"] = g("w") - max(g("voiced"), g("voiceless"))
    elif space == "HIATUS-iV":
        m = {"syl": max(g("P"), g("G")) - g("D"), "glide": max(g("D"), g("G")) - g("P")}
    else:   # HIATUS-eu
        m = {"m": g("diph") - max(g("two"), g("w"))}
    return {k: (float(v) if math.isfinite(v) else None) for k, v in m.items()}


# ---------------------------------------------------------------- scoring
def _replace(flat: list[str], repl: list[tuple[int, int, list[str]]]) -> list[str]:
    out, i = [], 0
    for s, e, labs in sorted(repl, key=lambda r: r[0]):
        out += flat[i:s] + list(labs)
        i = e
    return out + flat[i:]


def score_sites(logp, flat: list[str], sites: list[dict], vocab: dict[str, int], blank: int = 0):
    """For each site (dict with start, end, readings): {"best": {tag: score}, "joint": bool}.

    `flat` is the sentence phone string at expected values; raises labels.UnknownLabel
    when it cannot be encoded."""
    labels.strict_ids(flat, vocab)
    memo: dict = {}

    def sc(seq):
        k = tuple(seq)
        if k not in memo:
            memo[k] = ctc(logp, labels.strict_ids(seq, vocab), blank)
        return memo[k]

    order = sorted(range(len(sites)), key=lambda i: (sites[i]["start"], sites[i]["end"]))
    groups: list[list[int]] = []
    for i in order:
        if groups and sites[i]["start"] - sites[groups[-1][-1]]["end"] <= JOINT_GAP:
            groups[-1].append(i)
        else:
            groups.append([i])
    out: list = [None] * len(sites)
    for g in groups:
        overlap = any(sites[b]["start"] < sites[a]["end"] for a, b in zip(g, g[1:]))
        n = 1
        for i in g:
            n *= len(sites[i]["readings"])
        joint = len(g) > 1 and not overlap and n <= JOINT_CAP
        best = {i: {} for i in g}
        if joint:
            for combo in itertools.product(*[range(len(sites[i]["readings"])) for i in g]):
                repl = [(sites[i]["start"], sites[i]["end"], sites[i]["readings"][c][1])
                        for i, c in zip(g, combo)]
                v = sc(_replace(flat, repl))
                for i, c in zip(g, combo):
                    tag = sites[i]["readings"][c][0]
                    if v > best[i].get(tag, -math.inf):
                        best[i][tag] = v
        else:
            for i in g:
                s = sites[i]
                for tag, labs in s["readings"]:
                    v = sc(_replace(flat, [(s["start"], s["end"], labs)]))
                    if v > best[i].get(tag, -math.inf):
                        best[i][tag] = v
        for i in g:
            out[i] = {"best": best[i], "joint": joint}
    return out


# ---------------------------------------------------------------- thresholds / verdict
def load_thresholds(path: Path | None = None) -> dict | None:
    """The whole thresholds file, or None when it does not exist."""
    p = Path(path or THRESHOLDS_PATH)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _block(thresholds) -> dict:
    if not thresholds:
        return {}
    return thresholds.get("thresholds", thresholds)


def entry_for(block: dict, cls: str, kind: str):
    ent = block.get(cls)
    if not ent:
        return None
    own = (ent.get("kinds") or {}).get(kind)
    if own:
        return own
    if cls == "SOFT":
        # The margin is the same quantity the earlier loop calibrated per
        # consonant on 576 observations (n sits near -2.4, t and d near -5 and
        # -6). One class-wide line fitted on a few words calls a hard n soft.
        prior = _prior_soft().get(kind)
        if prior is not None:
            return {"thr": prior, "dir": 1, "margin": "m", "source": "sk_judge_thresholds"}
    return ent.get("line")


def _prior_soft() -> dict:
    try:
        from tools.sk_loop.judge import thresholds
        return thresholds()
    except Exception:
        return {}


def verdict(spec: dict, margins: dict, block: dict) -> str:
    """heard value (a pole name of the class), or `cannot-hear`."""
    cls = spec["cls"]
    ent = block.get(cls)
    if not ent or ent.get("status") != "trusted":
        return "cannot-hear"
    t = entry_for(block, cls, spec["kind"])
    if not t:
        return "cannot-hear"
    if spec["expected"] == "w":
        return "cannot-hear"
    m = margins.get(t.get("margin", "m"))
    if m is None:
        return "unjudgeable"
    pos, neg = POLES[spec["space"]]
    return pos if (m > t["thr"]) == (t.get("dir", 1) > 0) else neg


# ---------------------------------------------------------------- the API
_EXP: dict = {}
_TRUTH = None


def default_truth():
    global _TRUTH
    if _TRUTH is None:
        from .truth import Truth
        _TRUTH = Truth.default()
    return _TRUTH


def _expected(tr, w, prev, nxt, ctx=None):
    k = (id(tr), w, prev, nxt, None if ctx is None else (tuple(ctx[0]), ctx[1]))
    if k not in _EXP:
        _EXP[k] = tr.expected(w, prev, nxt) if ctx is None else tr.expected(w, prev, nxt, context=ctx)
    return _EXP[k]


def sentence_words(sentence: str):
    """[(lowercase word, pause_before, pause_after)] for the words of the ORIGINAL sentence."""
    ms = list(WORD_RE.finditer(sentence))
    out = []
    for i, m in enumerate(ms):
        before = i == 0 or bool(PAUSE_RE.search(sentence[ms[i - 1].end():m.start()]))
        after = i == len(ms) - 1 or bool(PAUSE_RE.search(sentence[m.end():ms[i + 1].start()]))
        out.append((m.group().lower(), before, after))
    return out


def hear_word(logp, sentence: str, word_index: int, *, vocab: dict[str, int], thresholds=None,
              truth=None, blank: int | None = None) -> list[dict]:
    """Per site of the word at `word_index` of the ORIGINAL sentence:
    {class, subtype, letters, status, families, expected, heard, margins, joint}.

    heard is a value of the class (soft/hard, voiced/voiceless, long/short, hiatus/diph/split),
    `cannot-hear` (class not trusted), or `unjudgeable`."""
    from .truth import align, parse_units
    ws = sentence_words(sentence)
    if not 0 <= word_index < len(ws):
        raise IndexError(f"word_index {word_index} of {len(ws)} words")
    if thresholds is None:
        thresholds = load_thresholds()
    block = _block(thresholds)
    blank = vocab.get("<pad>", 0) if blank is None else blank
    tr = truth or default_truth()
    per = []
    for i, (w, before, after) in enumerate(ws):
        prev = None if before else ws[i - 1][0]
        nxt = None if after else ws[i + 1][0]
        per.append(_expected(tr, w, prev, nxt))
    flat = [p for r in per for p in r["phones"]]
    off = sum(len(r["phones"]) for r in per[:word_index])
    tgt = per[word_index]
    word = ws[word_index][0]
    units = parse_units(word)
    al = align(units, tgt["phones"]) if units else None
    results, specs, scored = [], [], []
    for s in tgt["sites"]:
        base = {"index": s["index"], "class": s["class"], "letters": s["letters"],
                "status": s["status"], "families": s["families"]}
        k = next((k for k, u in enumerate(units) if al and u.start == s["span"][0]), None)
        if k is None:
            results.append({**base, "subtype": None, "expected": None, "heard": "unjudgeable",
                            "reason": "no-align", "margins": {}, "joint": False})
            continue
        j0, j1, _ = al[k]
        try:
            spec = spec_for(s["class"], units[k].text, tgt["phones"][j0:j1], vocab)
        except Unjudgeable as e:
            results.append({**base, "subtype": None, "expected": None, "heard": "unjudgeable",
                            "reason": e.reason, "margins": {}, "joint": False})
            continue
        specs.append((base, spec, off + j0, off + j1))
    if specs:
        sites = [{"start": a, "end": b, "readings": sp["readings"]} for _, sp, a, b in specs]
        try:
            scored = score_sites(logp, flat, sites, vocab, blank)
        except labels.UnknownLabel as e:
            scored = None
            for base, sp, _, _ in specs:
                results.append({**base, "subtype": sp["kind"], "expected": sp["expected"],
                                "heard": "unjudgeable", "reason": f"context: {e}", "margins": {},
                                "joint": False})
        if scored is not None:
            for (base, sp, _, _), sc_ in zip(specs, scored):
                mg = margins_of(sp["space"], sc_["best"])
                results.append({**base, "subtype": sp["kind"], "expected": sp["expected"],
                                "heard": verdict(sp, mg, block),
                                "margins": {k: (None if v is None else round(v, 3)) for k, v in mg.items()},
                                "joint": sc_["joint"]})
    results.sort(key=lambda r: r["index"])
    return results
