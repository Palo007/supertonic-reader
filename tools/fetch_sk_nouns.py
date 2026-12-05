"""Fetch the Slovak noun-gender sources, once, into `data/sources/`.

Build-time only, like `fetch_sk_sources.py` beside it. The app never dials out
for this either: it reads only `data/sk_nouns_a.json`, which
`tools/build_sk_nouns.py` writes from what lands here.

Two sources, both free to reuse under CC BY-SA 4.0:

    S5  UD_Slovak-SNK treebank   three CoNLL-U splits (train/dev/test). Every
                                 NOUN token carries its case and gender in
                                 FEATS - real evidence of which `-a` words are
                                 nominative (feminine or the small masculine
                                 `-a` class like `hrdina`) and which are only
                                 ever seen oblique (`chlapa`, a genitive of
                                 `chlap`, never a nominative of anything).
    S6  kaikki.org Wiktionary    a machine extraction of the English
                                 Wiktionary's Slovak entries, JSON lines. Gives
                                 a lemma's gender directly where the treebank
                                 never happened to use the word.

`SUPERTONIC_OFFLINE=1` refuses rather than reaching for the network, same as
`fetch_sk_sources.py` and `downloads.py`. Nothing here imports the app.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import downloads                                          # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "sources"

UA = "supertonic-tts/1.0 (Slovak noun-gender layer; build-time fetch)"

_UD_BASE = ("https://raw.githubusercontent.com/UniversalDependencies"
            "/UD_Slovak-SNK/master")

#: role -> url. The role names the SOURCES.json sub-key; the filename comes
#: off the URL itself, so the two can never drift apart.
S5_FILES = {
    "train": f"{_UD_BASE}/sk_snk-ud-train.conllu",
    "dev":   f"{_UD_BASE}/sk_snk-ud-dev.conllu",
    "test":  f"{_UD_BASE}/sk_snk-ud-test.conllu",
}

KAIKKI_URL = ("https://kaikki.org/dictionary/Slovak"
              "/kaikki.org-dictionary-Slovak.jsonl")
KAIKKI_NAME = "kaikki.org-dictionary-Slovak.jsonl"

LICENCE_NOTE = """\
# Where this data came from

S1-S3, S5 and S6 are free to reuse under CC BY-SA; S4 is MIT, with its counts
derived from OpenSubtitles 2018 via OPUS. All six are stored here verbatim so
the derived files in `data/` can be rebuilt without a network, and so the
evidence behind a pronunciation decision can still be read years from now.

| id | file | source | licence |
|---|---|---|---|
| S1 | `slk_latn_broad.tsv` | WikiPron (CUNY-CL), scraped from Wiktionary | CC BY-SA 4.0 (tool code Apache-2.0) |
| S2 | `sk_ipa_marks.json` | English Wiktionary, `Module:sk-pron` pages | CC BY-SA 4.0 |
| S3 | `ces_latn_narrow.tsv` | WikiPron (CUNY-CL), scraped from Wiktionary | CC BY-SA 4.0 |
| S4 | `sk_freq_2018.txt` | FrequencyWords (hermitdave), counts from OpenSubtitles 2018 via OPUS | MIT |
| S5 | `sk_snk-ud-train.conllu`, `sk_snk-ud-dev.conllu`, `sk_snk-ud-test.conllu` | Universal Dependencies, UD_Slovak-SNK (SNK) treebank | CC BY-SA 4.0 |
| S6 | `kaikki.org-dictionary-Slovak.jsonl` | kaikki.org extraction of the English Wiktionary, Slovak entries | CC BY-SA 4.0 |

WikiPron: https://github.com/CUNY-CL/wikipron
Wiktionary: https://en.wiktionary.org/wiki/Module:sk-pron
FrequencyWords: https://github.com/hermitdave/FrequencyWords
OpenSubtitles 2018 via OPUS: https://opus.nlpl.eu/OpenSubtitles-v2018.php
Universal Dependencies (UD_Slovak-SNK): https://github.com/UniversalDependencies/UD_Slovak-SNK
kaikki.org: https://kaikki.org/dictionary/Slovak/

Share-alike applies to what is derived from them. The word lists this project
ships name their source per entry for that reason.
"""


def _get(url: str, timeout: int = 60, tries: int = 6) -> bytes:
    """One GET, with a patient back-off. Same shape as `fetch_sk_sources._get`."""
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


def _get_stream(url: str, dest: Path, timeout: int = 120, tries: int = 6) -> None:
    """Like `_get`, but writes straight to disk in chunks.

    S6 is 53 MB of JSON lines. Reading it whole into memory before writing it
    would defeat the reason `build_sk_nouns.py` reads it back one line at a
    time.
    """
    if downloads.offline():
        raise downloads.OfflineError(
            f"{downloads.OFFLINE_ENV} is set; refusing to fetch {url}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r, \
                    open(dest, "wb") as f:
                while block := r.read(downloads.CHUNK):
                    f.write(block)
            return
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == tries - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"    {e.code}, waiting {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def fetch_s5() -> None:
    for role, url in S5_FILES.items():
        name = url.rsplit("/", 1)[-1]
        print(f"  {role} {name}")
        (DEST / name).write_bytes(_get(url))


def fetch_s6() -> None:
    _get_stream(KAIKKI_URL, DEST / KAIKKI_NAME)


def _record_file(path: Path) -> dict:
    rows = sum(1 for _ in path.open(encoding="utf-8"))
    return {"file": path.name, "sha256": downloads.sha256_of(path),
            "bytes": path.stat().st_size, "rows": rows}


def record() -> None:
    """Merge whatever S5/S6 files exist on disk into SOURCES.json and rewrite
    ATTRIBUTION.md.

    Reads the existing index rather than starting from empty, so this tool
    can never blank out the S1-S4 rows `fetch_sk_sources.py` wrote. Recording
    from disk rather than from what this run fetched means a partial
    `--only S6` run still leaves S5 correctly described, if S5 is already
    there - the same stance `fetch_sk_sources.record()` takes.
    """
    idx_path = DEST / "SOURCES.json"
    index = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {}

    s5_paths = {role: DEST / url.rsplit("/", 1)[-1] for role, url in S5_FILES.items()}
    if all(p.exists() for p in s5_paths.values()):
        entry = {role: _record_file(p) for role, p in sorted(s5_paths.items())}
        index["S5"] = entry
        for role, row in entry.items():
            print(f"  S5 {role} {row['file']}: {row['rows']} rows, {row['bytes']} bytes")

    s6_path = DEST / KAIKKI_NAME
    if s6_path.exists():
        row = _record_file(s6_path)
        index["S6"] = row
        print(f"  S6 {row['file']}: {row['rows']} rows, {row['bytes']} bytes")

    idx_path.write_text(
        json.dumps(dict(sorted(index.items())), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (DEST / "ATTRIBUTION.md").write_text(LICENCE_NOTE, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=["S5", "S6"], action="append",
                    help="fetch just this source (default: both)")
    args = ap.parse_args(argv)
    want = set(args.only or ["S5", "S6"])

    DEST.mkdir(parents=True, exist_ok=True)
    try:
        if "S5" in want:
            print("S5 Universal Dependencies Slovak (SNK) treebank")
            fetch_s5()
        if "S6" in want:
            print("S6 kaikki.org Wiktionary extraction, Slovak")
            fetch_s6()
    except downloads.OfflineError as e:
        print(f"offline: {e}", file=sys.stderr)
        return 2

    record()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
