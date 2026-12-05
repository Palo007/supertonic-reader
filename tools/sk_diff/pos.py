"""Adjective-vs-adverb context classifier for Slovak -e forms (zvlastne, krasne, spravne).

    python -m tools.sk_diff.pos --fit
    python -m tools.sk_diff.pos --eval
    python -m tools.sk_diff.pos --say "Spieva krasne."

Neuter/plural adjectives (n hard) and adverbs (n soft) share one spelling. The class is decided
from the surface of the neighbouring tokens only (there is no tagger at run time), by an L2
logistic regression written with numpy. The token's own form is never a feature, so the
classifier works on forms it never saw. Output is P(ADJ); ADJ if p >= hi, ADV if p <= lo,
otherwise abstain (None). hi/lo are fixed on a validation slice of TRAIN, never on held-out.
Held-out = the treebank's dev + test files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "data" / "sources"
MODEL_PATH = ROOT / "data" / "sk_pos_adjadv.json"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "sk-pos-adjadv.json"

VOWELS = "aeiouyáäéíóôúý"
# a long vowel / diphthong, then at most two consonants, then d/t/n + e
_AMBIG = re.compile(
    "(?:[áéíóúýĺŕô]|ia|ie|iu)[^" + VOWELS + "ĺŕ]{0,2}[dtn]e$"
)
CLOSED_UPOS = {"ADP", "AUX", "PRON", "CCONJ", "SCONJ", "PART", "DET"}
SAY_SENTENCES = [
    "To je zvláštne mesto.", "Správa sa zvláštne.", "Videl krásne more.", "Spieva krásne.",
    "Odpovedal správne.", "To je správne riešenie.", "Je to zvláštne.", "Vyzerá to vážne.",
    "Mal vážne zranenie.", "Slávne mestá sú ďaleko.",
]


def is_ambiguous(form: str) -> bool:
    """True when the form ends in d/t/n + e after a long syllable (n soft or hard by class)."""
    return bool(_AMBIG.search(form.lower()))


def is_punct(tok: str) -> bool:
    return not any(ch.isalnum() for ch in tok)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


# ----------------------------------------------------------------------------- treebank
def read_conllu(path) -> list[tuple[str, list[dict]]]:
    sents, cur, sid = [], [], ""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("# sent_id"):
                sid = line.split("=", 1)[1].strip()
            elif not line.strip():
                if cur:
                    sents.append((sid, cur))
                cur = []
            elif line[0] != "#":
                c = line.split("\t")
                if len(c) < 6 or not c[0].isdigit():
                    continue  # multiword ranges (1-2) and empty nodes (1.1)
                feats = {}
                if c[5] != "_":
                    feats = dict(kv.split("=", 1) for kv in c[5].split("|") if "=" in kv)
                cur.append({"form": c[1], "lemma": c[2], "upos": c[3], "feats": feats})
    if cur:
        sents.append((sid, cur))
    return sents


def label_of(tok: dict) -> str | None:
    f = tok["form"]
    if tok["upos"] == "ADV" and f.lower().endswith("e"):
        return "ADV"
    if (tok["upos"] == "ADJ" and f.lower().endswith(("e", "é"))
            and tok["feats"].get("Case") in ("Nom", "Acc")):
        return "ADJ"
    return None


def split_sid(sid: str, mod: int = 5) -> str:
    return "val" if zlib.crc32(sid.encode("utf-8")) % mod == 0 else "fit"


# ----------------------------------------------------------------------------- lookups
def _cls(tok: dict) -> tuple[str, str]:
    u = tok["upos"]
    c2 = u
    if u in ("NOUN", "ADJ"):
        c2 = u + "." + tok["feats"].get("Gender", "?")[:1] + tok["feats"].get("Number", "?")[:1]
    return u, c2


def build_lookup(sents, min_count: int = 2, closed_min: int = 20) -> dict:
    cnt: dict[str, Counter] = defaultdict(Counter)
    for _, toks in sents:
        for t in toks:
            u, c2 = _cls(t)
            cnt[t["form"].lower()][(u, c2)] += 1
    classes: list[str] = []
    idx: dict[str, int] = {}
    look: dict[str, list[int]] = {}
    closed: list[str] = []
    for form, c in cnt.items():
        tot = sum(c.values())
        if tot < min_count or is_punct(form):
            continue
        # most frequent coarse tag (ties broken alphabetically for determinism)
        u_cnt = Counter()
        for (u, _), n in c.items():
            u_cnt[u] += n
        u = sorted(u_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        c2 = sorted(((k, n) for k, n in c.items() if k[0] == u), key=lambda kv: (-kv[1], kv[0]))[0][0][1]
        pair = []
        for name in (u, c2):
            if name not in idx:
                idx[name] = len(classes)
                classes.append(name)
            pair.append(idx[name])
        look[form] = pair
        if u in CLOSED_UPOS and tot >= closed_min:
            closed.append(form)
    return {"classes": classes, "look": look, "closed": sorted(closed)}


# ----------------------------------------------------------------------------- features
_CTX: dict = {}


def _ctx_for(lookup: dict) -> dict:
    key = id(lookup)
    if _CTX.get("key") != key:
        _CTX.clear()
        _CTX["key"] = key
        _CTX["closed"] = set(lookup.get("closed", ()))
        _CTX["look"] = lookup.get("look", {})
        _CTX["classes"] = lookup.get("classes", [])
    return _CTX


def _nb(tokens, j, ctx):
    """(kind, lower, u, c2, w) for neighbour position j."""
    if j < 0:
        return "BOS", "", "BOS", "BOS", "BOS"
    if j >= len(tokens):
        return "EOS", "", "EOS", "EOS", "EOS"
    t = tokens[j]
    if is_punct(t):
        return "P", t, "P" + t, "P", "P" + t
    low = t.lower()
    pair = ctx["look"].get(low)
    u = ctx["classes"][pair[0]] if pair else "UNK"
    c2 = ctx["classes"][pair[1]] if pair else "UNK"
    w = low if low in ctx["closed"] else u
    return "W", low, u, c2, w


def features(tokens: list[str], i: int, lookup: dict | None = None) -> list[str]:
    ctx = _ctx_for(lookup if lookup is not None else _default_lookup())
    nb = {o: _nb(tokens, i + o, ctx) for o in (-2, -1, 1, 2)}
    f = ["bias"]
    for o, (kind, low, u, c2, w) in nb.items():
        f.append(f"{o}:kind={kind}")
        f.append(f"{o}:u={u}")
        f.append(f"{o}:c2={c2}")
        f.append(f"{o}:w={w}")
        if kind == "W":
            for n in (1, 2, 3):
                f.append(f"{o}:s{n}={low[-n:]}")
            if abs(o) == 1 and 0 <= i + o and tokens[i + o][:1].isupper() and i + o > 0:
                f.append(f"{o}:cap")
    f.append(f"pos={'0' if i == 0 else '1' if i == 1 else 'n'}")
    p1, n1 = nb[-1], nb[1]
    f.append(f"p1w|n1w={p1[4]}|{n1[4]}")
    f.append(f"p1u|n1u={p1[2]}|{n1[2]}")
    f.append(f"p1c2|n1c2={p1[3]}|{n1[3]}")
    f.append(f"p2u|p1u={nb[-2][2]}|{p1[2]}")
    f.append(f"n1u|n2u={n1[2]}|{nb[2][2]}")
    f.append(f"p1w|n1s2={p1[4]}|{n1[1][-2:]}")
    f.append(f"p1s2|n1s2={p1[1][-2:]}|{n1[1][-2:]}")
    f.append(f"p1w|n1c2={p1[4]}|{n1[3]}")
    f.append(f"p1c2|n1w={p1[3]}|{n1[4]}")
    f.append(f"p2w|p1w={nb[-2][4]}|{p1[4]}")
    # attempt 2: wider window bag of coarse classes + nearest verb/noun on each side
    for o in (-4, -3, 3, 4):
        f.append(f"{'L' if o < 0 else 'R'}win:u={_nb(tokens, i + o, ctx)[2]}")
    for side, rng in (("L", (-1, -2, -3, -4)), ("R", (1, 2, 3, 4))):
        for tag in ("VERB", "AUX", "NOUN", "PRON"):
            d = next((abs(o) for o in rng if _nb(tokens, i + o, ctx)[2] == tag), 0)
            f.append(f"{side}near{tag}={d}")
    f.append(f"n1c2|n2u={n1[3]}|{nb[2][2]}")
    f.append(f"p1u|n1c2={p1[2]}|{n1[3]}")
    return f


# ----------------------------------------------------------------------------- model
def _examples(sents, lookup):
    X, y, forms = [], [], []
    for _, toks in sents:
        words = [t["form"] for t in toks]
        for i, t in enumerate(toks):
            lab = label_of(t)
            if lab is None:
                continue
            X.append(features(words, i, lookup))
            y.append(1.0 if lab == "ADJ" else 0.0)
            forms.append(t["form"])
    return X, np.array(y), forms


def _sparse(X, fidx):
    rows = [[fidx[f] for f in feats if f in fidx] for feats in X]
    k = max((len(r) for r in rows), default=1) or 1
    idx = np.full((len(rows), k), -1, dtype=np.int64)
    for r, ids in enumerate(rows):
        idx[r, : len(ids)] = ids
    return idx


def _logit(idx, w):
    wp = np.concatenate([w, [0.0]])  # index -1 -> pad slot (last)
    return wp[idx].sum(axis=1)


def _train(idx, y, nfeat, lam, steps=300, lr=0.08):
    w = np.zeros(nfeat)
    m = np.zeros(nfeat)
    v = np.zeros(nfeat)
    n = len(y)
    mask = idx >= 0
    flat = idx[mask]
    for t in range(1, steps + 1):
        z = _logit(idx, w)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        err = (p - y) / n
        g = np.bincount(flat, weights=np.broadcast_to(err[:, None], idx.shape)[mask], minlength=nfeat)
        g = g + lam * w
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w


def _prob(idx, w):
    return 1.0 / (1.0 + np.exp(-np.clip(_logit(idx, w), -30, 30)))


def _logloss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def choose_thresholds(p, y, target=0.95, min_n=30):
    """Loosest hi (smallest p cut) with ADJ precision >= target; loosest lo (largest) for ADV."""
    hi = lo = None
    for c in np.round(np.arange(0.50, 1.0, 0.005), 3):
        sel = p >= c
        if sel.sum() >= min_n and (y[sel] == 1).mean() >= target:
            hi = float(c)
            break
    for c in np.round(np.arange(0.50, 0.0, -0.005), 3):
        sel = p <= c
        if sel.sum() >= min_n and (y[sel] == 0).mean() >= target:
            lo = float(c)
            break
    return hi, lo


def fit(train_sents, mod: int = 5, min_feat: int = 3, prune: float = 0.05, target: float = 0.95,
        lams=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2), steps: int = 300) -> dict:
    """Fit on the 'fit' share of train sentences; thresholds from the 'val' share."""
    fit_s = [s for s in train_sents if split_sid(s[0], mod) == "fit"]
    val_s = [s for s in train_sents if split_sid(s[0], mod) == "val"]
    lookup = build_lookup(fit_s)
    Xf, yf, _ = _examples(fit_s, lookup)
    Xv, yv, _ = _examples(val_s, lookup)
    cnt = Counter(f for feats in Xf for f in set(feats))
    names = sorted(f for f, c in cnt.items() if c >= min_feat)
    fidx = {f: k for k, f in enumerate(names)}
    idx_f, idx_v = _sparse(Xf, fidx), _sparse(Xv, fidx)
    best = None
    for lam in lams:
        w = _train(idx_f, yf, len(names), lam, steps)
        ll = _logloss(_prob(idx_v, w), yv) if len(yv) else 0.0
        if best is None or ll < best[0]:
            best = (ll, lam, w)
    ll, lam, w = best
    keep = np.abs(w) >= prune
    keep[fidx["bias"]] = True
    weights = {names[k]: round(float(w[k]), 3) for k in np.flatnonzero(keep)}
    # thresholds on val with the pruned weights actually shipped
    pw = np.zeros(len(names))
    for k in np.flatnonzero(keep):
        pw[k] = round(float(w[k]), 3)
    pv = _prob(idx_v, pw) if len(yv) else np.array([])
    hi, lo = choose_thresholds(pv, yv, target) if len(yv) else (None, None)
    return {
        "version": 1,
        "weights": weights,
        "lookup": lookup,
        "hi": hi,
        "lo": lo,
        "meta": {
            "lambda": lam, "val_logloss": round(ll, 4), "n_fit": int(len(yf)), "n_val": int(len(yv)),
            "n_features": len(weights), "target_precision": target, "split_mod": mod,
            "val_adj_share": round(float(yv.mean()), 4) if len(yv) else None,
        },
    }


def save(model: dict, path=MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(model, fh, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


_MODEL: dict = {}


def load(path=MODEL_PATH) -> dict:
    key = str(path)
    if key not in _MODEL:
        with open(path, encoding="utf-8") as fh:
            _MODEL[key] = json.load(fh)
    return _MODEL[key]


def _default_lookup():
    return load()["lookup"]


def prob_adj(tokens: list[str], i: int, model: dict | None = None) -> float:
    model = model or load()
    w = model["weights"]
    z = sum(w.get(f, 0.0) for f in features(tokens, i, model["lookup"]))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + float(np.exp(-z)))


def decide(tokens: list[str], i: int, model: dict | None = None):
    """-> ("ADJ"|"ADV"|None, p). None = abstain."""
    model = model or load()
    p = prob_adj(tokens, i, model)
    hi, lo = model.get("hi"), model.get("lo")
    if hi is not None and p >= hi:
        return "ADJ", p
    if lo is not None and p <= lo:
        return "ADV", p
    return None, p


# ----------------------------------------------------------------------------- evaluation
def _score(rows, hi, lo):
    """rows: list of (label, p). Returns precision/coverage/confusion."""
    n = len(rows)
    conf = {"ADJ": {"ADJ": 0, "ADV": 0, "abstain": 0}, "ADV": {"ADJ": 0, "ADV": 0, "abstain": 0}}
    for lab, p in rows:
        d = "ADJ" if (hi is not None and p >= hi) else "ADV" if (lo is not None and p <= lo) else "abstain"
        conf[lab][d] += 1
    acted_adj = conf["ADJ"]["ADJ"] + conf["ADV"]["ADJ"]
    acted_adv = conf["ADV"]["ADV"] + conf["ADJ"]["ADV"]
    acted = acted_adj + acted_adv

    def r(a, b):
        return round(a / b, 4) if b else None
    return {
        "n": n, "n_ADJ": sum(conf["ADJ"].values()), "n_ADV": sum(conf["ADV"].values()),
        "confusion_true_by_decision": conf,
        "precision_ADJ": r(conf["ADJ"]["ADJ"], acted_adj), "acted_ADJ": acted_adj,
        "precision_ADV": r(conf["ADV"]["ADV"], acted_adv), "acted_ADV": acted_adv,
        "coverage": r(acted, n),
    }


def evaluate(model: dict, sents) -> dict:
    rows, amb = [], []
    for _, toks in sents:
        words = [t["form"] for t in toks]
        for i, t in enumerate(toks):
            lab = label_of(t)
            if lab is None:
                continue
            p = prob_adj(words, i, model)
            rows.append((lab, p))
            if is_ambiguous(t["form"]):
                amb.append((lab, p))
    hi, lo = model["hi"], model["lo"]
    out = {"thresholds": {"hi": hi, "lo": lo}, "all": _score(rows, hi, lo), "ambiguous": _score(amb, hi, lo)}
    a = out["all"]
    out["gate"] = {
        "precision_ADJ>=0.95": bool(a["precision_ADJ"] is not None and a["precision_ADJ"] >= 0.95),
        "precision_ADV>=0.95": bool(a["precision_ADV"] is not None and a["precision_ADV"] >= 0.95),
        "coverage>=0.60": bool(a["coverage"] is not None and a["coverage"] >= 0.60),
    }
    out["gate"]["pass"] = all(out["gate"].values())
    return out


def load_split(name: str):
    return read_conllu(SRC_DIR / f"sk_snk-ud-{name}.conllu")


def _heldout():
    return load_split("dev") + load_split("test")


def cmd_say(text: str):
    toks = tokenize(text)
    for i, t in enumerate(toks):
        if is_ambiguous(t):
            d, p = decide(toks, i)
            print(f"  {t:<12} {str(d):<5} p(ADJ)={p:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--say", metavar="SENTENCE")
    a = ap.parse_args(argv)
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    if a.fit:
        model = fit(load_split("train"))
        save(model)
        print("fit:", json.dumps(model["meta"], ensure_ascii=False), "hi", model["hi"], "lo", model["lo"])
        print("wrote", MODEL_PATH, MODEL_PATH.stat().st_size, "bytes")
    if a.eval:
        model = load()
        held = _heldout()
        res = evaluate(model, held)
        res["heldout"] = "dev+test of UD Slovak SNK"
        res["model_meta"] = model["meta"]
        res["sentences"] = {}
        for s in SAY_SENTENCES:
            toks = tokenize(s)
            res["sentences"][s] = [
                {"token": t, "decision": decide(toks, i, model)[0], "p_adj": round(decide(toks, i, model)[1], 4)}
                for i, t in enumerate(toks) if is_ambiguous(t)
            ]
        EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.say:
        cmd_say(a.say)
    if not (a.fit or a.eval or a.say):
        ap.print_help()


if __name__ == "__main__":
    main()
