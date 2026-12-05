"""Fetch the Slovak pronunciation sources, once, into `data/sources/`.

This is a build-time tool. The app never runs it and never dials out for
Slovak: it reads only the derived JSON that later tools write from what lands
here. Committing the raw sources is deliberate - it is what makes the derived
data reproducible by someone who is offline, or by someone reading this in a
year when Wiktionary has moved on.

Three pronunciation sources, all plain text, all CC BY-SA, plus one
frequency list under MIT:

    S1  WikiPron slk_latn_broad.tsv   ~15.6k Slovak words in IPA that marks
                                      the palatals `c ɟ ɲ ʎ` explicitly, so
                                      hard and soft are written down rather
                                      than guessed.
    S2  Wiktionary Module:sk-pron     the pages where a human marked a hard
                                      consonant by hand. The notation is the
                                      same trick this project uses: an
                                      uppercase letter forces hard, as in
                                      `{{sk-IPA|hoTel}}`.
    S3  WikiPron ces_latn_narrow.tsv  ~63k Czech words. Slovak and Czech share
                                      the loan-word stock and the rule, so a
                                      Czech cognate is real evidence about a
                                      Slovak word S1 never listed.
    S4  Slovak frequency list         `word count` per line, most frequent
                                      first. Ordering only: it says nothing
                                      about pronunciation, it only says which
                                      words the sitting should start with.

`SUPERTONIC_OFFLINE=1` makes this refuse rather than reach for the network,
the same promise `downloads.py` makes. Nothing here imports the app.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import downloads                                          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "sources"

#: A real address, because the MediaWiki API refuses an anonymous one and is
#: entitled to know who is asking.
UA = "supertonic-tts/1.0 (Slovak pronunciation layer; build-time fetch)"

WIKIPRON = ("https://raw.githubusercontent.com/CUNY-CL/wikipron/master"
            "/data/scrape/tsv")

TSV_SOURCES = {
    "S1": ("slk_latn_broad.tsv", f"{WIKIPRON}/slk_latn_broad.tsv",
           "Slovak IPA, broad transcription"),
    "S3": ("ces_latn_narrow.tsv", f"{WIKIPRON}/ces_latn_narrow.tsv",
           "Czech IPA, narrow transcription - cognate evidence"),
}

#: The frequency list is fetched exactly like a TSV - one GET, stored verbatim
#: - but kept in its own dict so the pronunciation sources stay a group of
#: their own. The counts derive from OpenSubtitles 2018 via OPUS; the repo
#: carrying them is MIT licensed.
FREQ_SOURCES = {
    "S4": ("sk_freq_2018.txt",
           "https://raw.githubusercontent.com/hermitdave/FrequencyWords"
           "/master/content/2018/sk/sk_full.txt",
           "Slovak frequency list, most frequent first"),
}

API = "https://en.wiktionary.org/w/api.php"

#: Two searches, because the module offers two ways to say "this word is not
#: read by the native rule". The first finds a hand-marked consonant, the
#: second a whole word declared foreign.
SEARCHES = (
    r"insource:/\{\{sk-IPA[^}]*[DTNL]/",
    r"hastemplate:sk-IPA insource:/t=loan/",
)

#: `{{sk-IPA|hoTel}}` and friends. Named parameters (`a=`, `t=`, `r=`) are
#: kept apart from the respelling, which is the unnamed one.
SK_IPA = re.compile(r"\{\{sk-IPA([^}]*)\}\}")

LICENCE_NOTE = """\
# Where this data came from

S1-S3 are free to reuse under CC BY-SA; S4 is MIT, with its counts derived
from OpenSubtitles 2018 via OPUS. All four are stored here verbatim so the
derived files in `data/` can be rebuilt without a network, and so the
evidence behind a pronunciation decision can still be read years from now.

| id | file | source | licence |
|---|---|---|---|
| S1 | `slk_latn_broad.tsv` | WikiPron (CUNY-CL), scraped from Wiktionary | CC BY-SA 4.0 (tool code Apache-2.0) |
| S2 | `sk_ipa_marks.json` | English Wiktionary, `Module:sk-pron` pages | CC BY-SA 4.0 |
| S3 | `ces_latn_narrow.tsv` | WikiPron (CUNY-CL), scraped from Wiktionary | CC BY-SA 4.0 |
| S4 | `sk_freq_2018.txt` | FrequencyWords (hermitdave), counts from OpenSubtitles 2018 via OPUS | MIT |

WikiPron: https://github.com/CUNY-CL/wikipron
Wiktionary: https://en.wiktionary.org/wiki/Module:sk-pron
FrequencyWords: https://github.com/hermitdave/FrequencyWords
OpenSubtitles 2018 via OPUS: https://opus.nlpl.eu/OpenSubtitles-v2018.php

Share-alike applies to what is derived from them. The word lists this project
ships name their source per entry for that reason.
"""


def _get(url: str, timeout: int = 60, tries: int = 6) -> bytes:
    """One GET, with a patient back-off.

    Wiktionary answers 429 to a burst of `insource:` regex searches - they are
    expensive for it and it is right to push back. Waiting is the correct
    behaviour for a tool that runs once, so this doubles the pause rather than
    giving up: 2s, 4s, 8s and so on.
    """
    if downloads.offline():
        raise downloads.OfflineError(
            f"{downloads.OFFLINE_ENV} is set; refusing to fetch {url}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == tries - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"    {e.code}, waiting {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _api(**params) -> dict:
    params.setdefault("format", "json")
    params.setdefault("formatversion", "2")
    out = json.loads(_get(f"{API}?{urllib.parse.urlencode(params)}"))
    # A held breath between calls. Without it almost every request earns a 429
    # and the back-off above does all the waiting anyway - slower, and rude.
    time.sleep(1.0)
    return out


def fetch_tsv(name: str, url: str) -> Path:
    path = DEST / name
    path.write_bytes(_get(url))
    return path


def search_titles(query: str) -> list[str]:
    """Every page the search matches, following the API's continuation."""
    titles: list[str] = []
    cont: dict = {}
    while True:
        r = _api(action="query", list="search", srsearch=query,
                 srlimit=50, srnamespace=0, **cont)
        titles += [p["title"] for p in r.get("query", {}).get("search", [])]
        if "continue" not in r:
            return titles
        cont = r["continue"]


def page_wikitext(titles: list[str]) -> dict[str, str]:
    """Wikitext for up to 50 titles per call - the API's own limit."""
    out: dict[str, str] = {}
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        r = _api(action="query", prop="revisions", rvprop="content",
                 rvslots="main", titles="|".join(batch))
        for page in r.get("query", {}).get("pages", []):
            revs = page.get("revisions") or []
            if revs:
                out[page["title"]] = revs[0]["slots"]["main"]["content"]
    return out


def parse_marks(title: str, wikitext: str) -> dict | None:
    """Pull the respelling and the loan flag out of a page's `{{sk-IPA}}`.

    The respelling is the first unnamed parameter. It is only interesting when
    it differs from the page title by more than case - an uppercase `T` is the
    editor saying "this one is hard", which is exactly the fact we want.
    """
    respell, loan = None, False
    for body in SK_IPA.findall(wikitext):
        for part in body.split("|")[1:]:
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                k, _, v = part.partition("=")
                if k.strip() == "t" and v.strip() == "loan":
                    loan = True
                continue
            if respell is None and any(c in part for c in "DTNL"):
                respell = part
    if respell is None and not loan:
        return None
    return {"respell": respell, "loan": loan}


def fetch_marks() -> Path:
    titles: list[str] = []
    for q in SEARCHES:
        found = search_titles(q)
        print(f"  search {q!r}: {len(found)} pages")
        titles += found
    titles = sorted(set(titles))
    print(f"  union: {len(titles)} pages")

    marks: dict[str, dict] = {}
    for title, text in page_wikitext(titles).items():
        got = parse_marks(title, text)
        if got:
            marks[title] = got

    path = DEST / "sk_ipa_marks.json"
    path.write_text(json.dumps(marks, ensure_ascii=False, indent=1,
                               sort_keys=True) + "\n", encoding="utf-8")
    return path


def record(paths: dict[str, Path]) -> None:
    """A sha256 and a row count per file, so a re-fetch is verifiable."""
    index = {}
    for sid, path in sorted(paths.items()):
        rows = sum(1 for _ in path.open(encoding="utf-8"))
        index[sid] = {"file": path.name, "sha256": downloads.sha256_of(path),
                      "bytes": path.stat().st_size, "rows": rows}
        print(f"  {sid} {path.name}: {rows} rows, {path.stat().st_size} bytes")
    (DEST / "SOURCES.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (DEST / "ATTRIBUTION.md").write_text(LICENCE_NOTE, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=["S1", "S2", "S3", "S4"],
                    action="append",
                    help="fetch just these sources (default: all)")
    args = ap.parse_args(argv)
    want = set(args.only or ["S1", "S2", "S3", "S4"])

    DEST.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    try:
        for sid, (name, url, what) in TSV_SOURCES.items():
            if sid in want:
                print(f"{sid} {what}")
                paths[sid] = fetch_tsv(name, url)
        for sid, (name, url, what) in FREQ_SOURCES.items():
            if sid in want:
                print(f"{sid} {what}")
                paths[sid] = fetch_tsv(name, url)
        if "S2" in want:
            print("S2 Wiktionary hand-marked pronunciations")
            paths["S2"] = fetch_marks()
    except downloads.OfflineError as e:
        print(f"offline: {e}", file=sys.stderr)
        return 2

    # Files not fetched this run are still recorded, so the index always
    # describes the whole directory rather than the last command line.
    for sid, (name, _u, _w) in {**TSV_SOURCES, **FREQ_SOURCES}.items():
        paths.setdefault(sid, DEST / name)
    paths.setdefault("S2", DEST / "sk_ipa_marks.json")
    record({k: v for k, v in paths.items() if v.exists()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
