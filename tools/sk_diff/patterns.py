"""Pattern cards P1..P13: matchers over UD-Slovak treebank tokens + a text-only census of what the
app text chain (slovak.engine_fixes(slovak.soften(s), "supertonic")) writes for each item.
No audio, no model. CLI: python -m tools.sk_diff.patterns --census | --card P3 --show 10"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tools.sk_diff.loan import is_loan

ROOT = Path(__file__).resolve().parents[2]
SOURCES = sorted((ROOT / "data" / "sources").glob("sk_snk-ud-*.conllu"))
CARDS_PATH = ROOT / "data" / "sk_patterns.json"
OUT_JSON = ROOT / "docs" / "evidence" / "sk-patterns-census.json"
OUT_TXT = ROOT / ".kilo" / "evidence" / "task-census-sk-patterns.txt"

VOICED = {"b", "d", "ď", "g", "h", "z", "ž", "dz", "dž"}
VOICELESS = {"p", "t", "ť", "k", "ch", "c", "č", "s", "š", "f", "x"}
UNIT = re.compile(r"dz|dž|ch|.")
LONG = re.compile(r"(?:[áéíóúýŕĺô]|ia|ie|iu|ä)[^aeiouyáéíóúýäôiě]{0,2}$")
WORD = re.compile(r"\w+", re.UNICODE)
PREF = ("pred", "nad", "pod", "od")
CLOSED = {"ten", "tento", "tej", "tejto", "teraz", "vtedy", "teda", "jeden", "žiaden", "hoden"}
ONE = {"s", "z", "k", "v"}


# ---------------------------------------------------------------- treebank
def parse_conllu(paths) -> list[dict]:
    """-> [{'text': str, 'toks': [{'form','lemma','upos','feats'}]}] (multiword ranges skipped)."""
    sents = []
    for p in paths:
        text, toks = None, []
        for line in Path(p).read_text(encoding="utf-8").splitlines() + [""]:
            if line.startswith("# text ="):
                text = line.split("=", 1)[1].strip()
            elif line.startswith("#"):
                continue
            elif not line.strip():
                if toks:
                    sents.append({"text": text or " ".join(t["form"] for t in toks), "toks": toks})
                text, toks = None, []
            else:
                c = line.split("\t")
                if len(c) < 6 or not c[0].isdigit():
                    continue
                toks.append({"form": c[1], "lemma": c[2], "upos": c[3], "feats": c[5]})
    return sents


# ---------------------------------------------------------------- matchers
# each yields (form_lower, site_index, expected, key_extra) for tokens; sentence-level for P9
def _units(w: str):
    out, i = [], 0
    for u in UNIT.findall(w):
        out.append((u, i))
        i += len(u)
    return out


def m_p1(tok, nxt, lemmas):
    if tok["upos"] not in ("ADJ", "DET", "PRON", "NUM"):
        return
    f = tok["form"].lower()
    m = re.search(r"([dtn])(e|é|eho|ého|emu|ému|ej)$", f)
    if m and f.isalpha():
        yield f, m.start(1), "hard", ""


def m_p2(tok, nxt, lemmas):
    f = tok["form"].lower()
    if tok["upos"] not in ("ADJ", "ADV") or not f.isalpha():
        return
    m = re.search(r"([dtn])e$", f)
    if not m or not LONG.search(f[:m.start(1)]):
        return
    stem = f[:-1]
    if tok["upos"] == "ADJ":
        yield f, m.start(1), "hard", "ADJ"
    elif (stem + "ý") in lemmas["ADJ"] or (stem + "y") in lemmas["ADJ"]:
        yield f, m.start(1), "soft", "ADV"


def m_p3(tok, nxt, lemmas):
    lem, f = tok["lemma"].lower(), tok["form"].lower()
    for p in PREF:
        if lem.startswith(p) and len(lem) > len(p) + 1 and lem[len(p)] in "iíe" and lem[len(p):] in lemmas["ALL"]:
            if f.startswith(p) and len(f) > len(p) and f[len(p)] in "iíe" and f.isalpha():
                yield f, len(p) - 1, "hard", ""
            return


def m_p4(tok, nxt, lemmas):
    if tok["upos"] not in ("NOUN", "ADJ", "PROPN") or tok["upos"] == "PROPN":
        return
    lem, f = tok["lemma"].lower(), tok["form"].lower()
    if not lem.isalpha() or not is_loan(lem):
        return
    for m in re.finditer(r"([dtn])[iíeé]", lem):
        if m.start() + 2 < len(lem) - 1 and f.startswith(lem[:m.start() + 2]):
            yield f, m.start(), "hard", ""
            return


def m_p5(tok, nxt, lemmas):
    if tok["upos"] != "NOUN":
        return
    lem, f = tok["lemma"].lower(), tok["form"].lower()
    if lem.isalpha() and lem[-1] in "dtn" and f in (lem + "i", lem + "e") and is_loan(lem):
        yield f, len(lem) - 1, "soft", ""


def m_p6(tok, nxt, lemmas):
    f = tok["form"].lower()
    if f in CLOSED:
        m = re.search(r"[dtn]e", f)
        yield f, m.start(), "hard", ""


def m_p7(tok, nxt, lemmas):
    f = tok["form"].lower()
    if tok["upos"] in ("PUNCT", "SYM", "X", "NUM") or not f.isalpha() or len(f) < 2:
        return
    us = _units(f)
    if us[-1][0] in VOICED:
        yield f, us[-1][1], "voiceless", ""


def m_p8(tok, nxt, lemmas):
    f = tok["form"].lower()
    if tok["upos"] in ("PUNCT", "SYM", "X", "NUM") or not f.isalpha():
        return
    us = _units(f)
    for (a, ia), (b, _) in zip(us, us[1:]):
        if (a in VOICED and b in VOICELESS) or (a in VOICELESS and b in VOICED):
            yield f, ia, "voiced" if b in VOICED else "voiceless", ""
            return


def m_p10(tok, nxt, lemmas):
    f = tok["form"].lower()
    if tok["upos"] in ("PUNCT", "SYM", "X", "NUM") or not f.isalpha() or len(f) < 2:
        return
    us = _units(f)
    for k, (u, i) in enumerate(us):
        if u != "v":
            continue
        n = us[k + 1][0] if k + 1 < len(us) else None
        if n is None:
            yield f, i, "voiced", ""
            return
        if n in "aeiouyáéíóúýäô" or n == "v":
            continue
        if k == 0 and n not in VOICELESS and n not in VOICED:
            continue
        yield f, i, "voiceless" if n in VOICELESS else "voiced", ""
        return


def m_p11(tok, nxt, lemmas):
    f, lem = tok["form"].lower(), tok["lemma"].lower()
    if not f.isalpha() or tok["upos"] == "PROPN":
        return
    m = re.search(r"i[aeu]|[aeo]u", f)
    if m and (is_loan(lem) or f.startswith("neu")):
        yield f, m.start(), "list only: hiatus vs diphthong", ""
    elif f.startswith("neu"):
        yield f, 2, "list only: ne+u hiatus", ""


def m_p12(tok, nxt, lemmas):
    f = tok["form"].lower()
    m = re.search(r"ds|ts|dc|tc|[nk]k|nn|tt|dd", f)
    if m and f.isalpha() and tok["upos"] != "PROPN":
        yield f, m.start(), "list only: cluster simplification", ""


def m_p13(tok, nxt, lemmas):
    f = tok["form"].lower()
    m = re.search(r"[äôĺŕ]", f)
    if m and f.isalpha() and tok["upos"] != "PROPN":
        yield f, m.start(), "list only: special vowel/length letter", ""


def m_p9(tok, nxt, lemmas):
    f = tok["form"].lower()
    if tok["upos"] != "ADP" or f not in ONE or nxt is None or not nxt["form"].isalpha():
        return
    nf = nxt["form"].lower()
    nu = _units(nf)[0][0]
    if nu in VOICED:
        exp = "voiced"
    elif nu in VOICELESS:
        exp = "voiceless"
    else:
        exp = "voiced" if f in "zv" else "voiceless"
    yield f, 0, exp, nf


MATCHERS = {"P1": m_p1, "P2": m_p2, "P3": m_p3, "P4": m_p4, "P5": m_p5, "P6": m_p6, "P7": m_p7,
            "P8": m_p8, "P9": m_p9, "P10": m_p10, "P11": m_p11, "P12": m_p12, "P13": m_p13}


def load_cards(path: Path = CARDS_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cards"]


# ---------------------------------------------------------------- mining
def mine(sents, card_ids=None, max_sent_len=40):
    """-> {card: {key: {'form','lemma','upos','expected','extra','count','cands':[(len,si,ti)]}}}"""
    ids = card_ids or list(MATCHERS)
    lemmas = {"ADJ": set(), "ALL": set()}
    for s in sents:
        for t in s["toks"]:
            lemmas["ALL"].add(t["lemma"].lower())
            if t["upos"] == "ADJ":
                lemmas["ADJ"].add(t["lemma"].lower())
    res = {c: {} for c in ids}
    for si, s in enumerate(sents):
        toks = s["toks"]
        for ti, t in enumerate(toks):
            nxt = toks[ti + 1] if ti + 1 < len(toks) else None
            for c in ids:
                for form, site, exp, extra in MATCHERS[c](t, nxt, lemmas):
                    key = (form, exp, extra)
                    d = res[c].setdefault(key, {"form": form, "lemma": t["lemma"], "upos": t["upos"], "site": site,
                                                "expected": exp, "extra": extra, "count": 0, "cands": []})
                    d["count"] += 1
                    d["cands"].append((len(toks), si, ti))
                    d["cands"] = sorted(d["cands"])[:3]
    return res


def sentence_word(sent, ti):
    """-> (index of the word among \\w+ runs of the sentence text, list of those runs) or None."""
    text, cur = sent["text"], 0
    for k, t in enumerate(sent["toks"]):
        pos = text.find(t["form"], cur)
        if pos < 0:
            return None
        if k == ti:
            return len(WORD.findall(text[:pos])), pos
        cur = pos + len(t["form"])
    return None


# ---------------------------------------------------------------- classification
def classify(cls: str, expected: str, site: int, inw: str, outw: str) -> tuple[str, str]:
    """-> (chain-agrees | chain-contradicts | chain-silent | chain-changed, what the chain wrote)."""
    if inw == outw:
        return "chain-silent", "untouched"
    if cls == "SOFT":
        if len(inw) == len(outw):
            ch = outw[site].lower()
            if ch in "ďťň":
                return ("chain-agrees" if expected == "soft" else "chain-contradicts"), "soft"
            if inw[site:site + 2] != outw[site:site + 2]:
                return ("chain-agrees" if expected == "hard" else "chain-contradicts"), "hard-marked"
            return "chain-silent", "untouched-at-site"
        soft_new = sum(outw.lower().count(x) for x in "ďťň") > sum(inw.lower().count(x) for x in "ďťň")
        if soft_new:
            return ("chain-agrees" if expected == "soft" else "chain-contradicts"), "soft"
        return ("chain-agrees" if expected == "hard" else "chain-contradicts"), "hard-marked"
    if cls == "VOICE":
        if len(inw) == len(outw) and inw[site].lower() == outw[site].lower():
            return "chain-silent", "untouched-at-site"
        if len(inw) != len(outw) or site >= len(outw):
            return "chain-changed", "changed"
        ch = outw[site].lower()
        ok = (ch in "bdďgzžhv") if expected == "voiced" else (ch in "ptťkcčsšfx")
        return ("chain-agrees" if ok else "chain-contradicts"), "changed:" + ch
    return "chain-changed", "changed"


def default_chain(s: str) -> str:
    import slovak
    return slovak.engine_fixes(slovak.soften(s), "supertonic")


def census(sents, cards, chain=default_chain, per_card=60):
    mined = mine(sents)
    out, summary = {}, []
    cache: dict[int, str] = {}
    for card in cards:
        cid, cls = card["id"], card["class"]
        found = mined.get(cid, {})
        top = sorted(found.values(), key=lambda d: (-d["count"], d["form"]))
        items = []
        for d in top:
            if len(items) >= per_card:
                break
            for _, si, ti in d["cands"]:
                aw = sentence_word(sents[si], ti)
                if not aw:
                    continue
                if si not in cache:
                    cache[si] = chain(sents[si]["text"])
                inw_all, outw_all = WORD.findall(sents[si]["text"]), WORD.findall(cache[si])
                if len(inw_all) != len(outw_all):
                    continue
                wi = aw[0]
                inw, outw = inw_all[wi], outw_all[wi]
                # P9: the item is the preposition word; site 0
                k, wrote = classify(cls if cls in ("SOFT", "VOICE") else "OTHER", d["expected"], d["site"],
                                    inw.lower() if cls == "VOICE" else inw,
                                    outw.lower() if cls == "VOICE" else outw)
                if cls in ("SOFT", "VOICE") and not d["expected"].startswith("list"):
                    pass
                elif k != "chain-silent":
                    k = "chain-changed"
                items.append({"form": d["form"], "lemma": d["lemma"], "upos": d["upos"], "extra": d["extra"],
                              "count": d["count"], "expected": d["expected"], "site": d["site"],
                              "sentence": sents[si]["text"], "in_word": inw, "chain_word": outw,
                              "chain_wrote": wrote, "classification": k})
                break
        cnt = Counter(i["classification"] for i in items)
        n = len(items) or 1
        row = {"card": cid, "name": card["name"], "class": cls, "status": card["status"],
               "found_distinct": len(found), "found_tokens": sum(d["count"] for d in found.values()),
               "sampled": len(items),
               "agrees_pct": round(100 * cnt["chain-agrees"] / n, 1),
               "contradicts_pct": round(100 * cnt["chain-contradicts"] / n, 1),
               "silent_pct": round(100 * cnt["chain-silent"] / n, 1),
               "changed_pct": round(100 * cnt["chain-changed"] / n, 1)}
        summary.append(row)
        out[cid] = items
    return {"summary": summary, "items": out}


def table(res) -> str:
    lines = ["card | name | class | items found (distinct/tokens) | sampled | chain agrees % | contradicts % | silent % | changed %"]
    for r in res["summary"]:
        listonly = r["class"] not in ("SOFT", "VOICE")
        lines.append(" | ".join([r["card"], r["name"], r["class"], f"{r['found_distinct']}/{r['found_tokens']}",
                                 str(r["sampled"]), "-" if listonly else str(r["agrees_pct"]),
                                 "-" if listonly else str(r["contradicts_pct"]), str(r["silent_pct"]),
                                 str(r["changed_pct"])]))
    lines.append("")
    for r in res["summary"]:
        ex = [i for i in res["items"][r["card"]] if i["classification"] == "chain-contradicts"][:3]
        lines.append(f"{r['card']} contradicting: " + (", ".join(f"{i['in_word']}->{i['chain_word']} (exp {i['expected']})"
                                                                  for i in ex) or "none"))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", action="store_true")
    ap.add_argument("--card")
    ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--per-card", type=int, default=60)
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--table-out", default=str(OUT_TXT))
    a = ap.parse_args(argv)
    sents = parse_conllu(SOURCES)
    cards = load_cards()
    if a.card:
        cards = [c for c in cards if c["id"] == a.card]
    res = census(sents, cards, per_card=a.per_card if not a.card else max(a.show, 1))
    if a.card:
        for i in res["items"][a.card][:a.show]:
            print(f"{i['form']:<16} {i['upos']:<5} exp={i['expected']:<10} {i['in_word']}->{i['chain_word']:<14} "
                  f"{i['classification']}  | {i['sentence'][:70]}")
        print(res["summary"][0])
    elif a.census:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        t = table(res)
        Path(a.table_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.table_out).write_text(t + "\n", encoding="utf-8")
        print(t)
    else:
        ap.print_help()


if __name__ == "__main__":
    sys.exit(main())
