# -*- coding: utf-8 -*-
"""Build `engines/piper_voices.json` — the whole Piper voice catalogue.

Roadmap item 18, session C. A one-shot generator: run it, commit the file it
writes, and `engines/piper.py` never touches the network again.

## Why this can exist at all

The obvious objection to shipping a 176-voice catalogue is the checksum. A
sha256 usually means "I downloaded the file and hashed it", and the models
come to 11 GB. They do not have to be downloaded:

* `rhasspy/piper-voices` ships **`voices.json`** at its root — 176 voices
  across 52 languages, every file with its `size_bytes` and `md5_digest`.
  That is the list, but md5 is not what `downloads.Asset` pins.
* the HuggingFace **tree API** returns `lfs.oid` for every LFS file, and for
  git-lfs that oid **is** the sha256 of the content:

      sk/sk_SK/lili/medium/sk_SK-lili-medium.onnx
          lfs.oid = d8e21603…015526   (63 201 294 bytes)

  which is byte for byte the sha already hardcoded in `engines/piper.py`.

* the `.onnx.json` config is **not** an LFS file, so its `oid` is a git sha1,
  not a sha256. Those are about 5 KB each, so this script fetches all 176 and
  hashes them locally.

* `MODEL_CARD` keeps **no** checksum, exactly as it does today: it is a few
  hundred bytes of prose upstream may reword, and refusing to install a voice
  over a changed sentence would be absurd.

**Total network cost: about 1 MB.** Not 11 GB.

## Why the tree is read recursively

The plan described one tree call per voice directory (176 calls). One
recursive sweep returns the same `lfs.oid` values in about five pages, so
that is what this does. The data is identical; the request count is not.

## Running it

    .venv/Scripts/python.exe scripts/gen_piper_catalogue.py

Add `--check` to compare against the committed file without writing, which is
what a "has upstream changed?" run wants. `--limit N` stops after N voices,
for a quick smoke test.

Bumping a voice file upstream means bumping `PiperEngine.version` too — the
engine version is part of the audio cache key, and old clips must not be
served for new weights.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "rhasspy/piper-voices"
API = f"https://huggingface.co/api/models/{REPO}"
RESOLVE = f"https://huggingface.co/{REPO}/resolve/main"

#: Where the committed catalogue lands. Next to the adapter that reads it, so
#: the two move together.
OUT_PATH = Path(__file__).resolve().parent.parent / "engines" / "piper_voices.json"

#: Written into the file so a reader can tell a stale catalogue from a fresh
#: one without diffing 176 entries.
FORMAT_VERSION = 1

_UA = {"User-Agent": "supertonic-tts/gen_piper_catalogue"}


def _get(url: str, timeout: int = 120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=timeout)


def _get_json(url: str):
    with _get(url) as r:
        return json.load(r), r.headers.get("Link", "")


def _next_link(link_header: str) -> str:
    """The `rel="next"` URL out of an RFC 5988 Link header, or ""."""
    for part in (link_header or "").split(","):
        if 'rel="next"' in part:
            start, _, rest = part.partition("<")
            url, _, _ = rest.partition(">")
            if url:
                return url
    return ""


def repo_revision() -> str:
    """The commit `main` points at, so the catalogue records what it read."""
    info, _ = _get_json(API)
    return str(info.get("sha", ""))


def lfs_shas() -> dict[str, tuple[str, int]]:
    """Every LFS file in the repo: path -> (sha256, size).

    `lfs.oid` is the sha256 of the content. A file with no `lfs` block is not
    an LFS file and is skipped — its `oid` would be a git sha1, which is not
    the same thing and must never be written as if it were.
    """
    out: dict[str, tuple[str, int]] = {}
    url = f"{API}/tree/main?recursive=1"
    pages = 0
    while url:
        rows, link = _get_json(url)
        pages += 1
        for row in rows:
            lfs = row.get("lfs")
            if row.get("type") == "file" and isinstance(lfs, dict) and lfs.get("oid"):
                out[row["path"]] = (str(lfs["oid"]), int(lfs.get("size") or row.get("size") or 0))
        url = _next_link(link)
    print(f"tree: {pages} page(s), {len(out)} LFS files", flush=True)
    return out


def fetch_config(path: str) -> tuple[str, int, dict]:
    """Download one `.onnx.json` and hash it. Returns (sha256, size, parsed).

    The path is percent-encoded: at least one voice directory upstream is
    spelled with a non-ASCII letter, and urllib will not send that raw.
    """
    with _get(f"{RESOLVE}/{urllib.parse.quote(path)}") as r:
        blob = r.read()
    return hashlib.sha256(blob).hexdigest(), len(blob), json.loads(blob.decode("utf-8"))


def _onnx_path(entry: dict, key: str) -> str:
    """The repo path of this voice's `.onnx`, from the manifest's own file map."""
    for p in entry.get("files", {}):
        if p.endswith(f"{key}.onnx"):
            return p
    raise KeyError(f"{key}: voices.json lists no .onnx")


def build(limit: int = 0, workers: int = 8) -> dict:
    t0 = time.time()
    manifest, _ = _get_json(f"{RESOLVE}/voices.json")
    print(f"voices.json: {len(manifest)} voices", flush=True)

    shas = lfs_shas()
    revision = repo_revision()

    keys = sorted(manifest)
    if limit:
        keys = keys[:limit]

    def one(key: str) -> tuple[str, dict]:
        entry = manifest[key]
        onnx_path = _onnx_path(entry, key)
        directory = onnx_path.rsplit("/", 1)[0]
        if onnx_path not in shas:
            raise KeyError(f"{key}: {onnx_path} is not an LFS file in the tree")
        onnx_sha, onnx_size = shas[onnx_path]

        cfg_path = f"{onnx_path}.json"
        cfg_sha, cfg_size, cfg = fetch_config(cfg_path)

        # Cross-check against the manifest's own byte counts. A mismatch means
        # the manifest and the tree disagree, and a wrong `size` would make
        # every install of that voice fail its `present()` check forever.
        listed = entry.get("files", {})
        for path, size in ((onnx_path, onnx_size), (cfg_path, cfg_size)):
            want = (listed.get(path) or {}).get("size_bytes")
            if want is not None and int(want) != int(size):
                raise ValueError(f"{key}: {path} is {size} B, voices.json says {want}")

        lang = entry.get("language", {}) or {}
        return key, {
            "path": directory,
            "onnx": [onnx_sha, onnx_size],
            "json": [cfg_sha, cfg_size],
            # Metadata, so the Voices tab can draw a card for a voice that is
            # not installed. `list_voices()` still reads the real values off
            # disk for the ones that are.
            "lang": lang.get("family") or key.split("_")[0],
            "lang_code": lang.get("code", ""),
            "lang_name": lang.get("name_english", ""),
            "country": lang.get("country_english", ""),
            "name": entry.get("name", ""),
            "quality": entry.get("quality", ""),
            "speakers": int(entry.get("num_speakers", 1) or 1),
            "sample_rate": int((cfg.get("audio") or {}).get("sample_rate", 22050)),
        }

    voices: dict[str, dict] = {}
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(one, k) for k in keys]):
            try:
                key, spec = fut.result()
            except Exception as exc:                      # noqa: BLE001 - reported
                errors.append(str(exc))
                continue
            voices[key] = spec
            if len(voices) % 25 == 0:
                print(f"  {len(voices)}/{len(keys)} …", flush=True)

    if errors:
        for e in errors:
            print(f"ERROR {e}", file=sys.stderr)
        raise SystemExit(f"{len(errors)} voice(s) failed; nothing written")

    langs = sorted({v["lang"] for v in voices.values()})
    print(f"built {len(voices)} voices, {len(langs)} languages, "
          f"{time.time() - t0:.1f}s", flush=True)

    return {
        "format": FORMAT_VERSION,
        "source": REPO,
        "revision": revision,
        "voice_count": len(voices),
        "language_count": len(langs),
        "voices": {k: voices[k] for k in sorted(voices)},
    }


def dumps(catalogue: dict) -> str:
    """One formatting, so a regenerated file diffs only where data changed."""
    return json.dumps(catalogue, indent=1, sort_keys=False, ensure_ascii=False) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="compare with the committed file, write nothing")
    ap.add_argument("--limit", type=int, default=0, help="stop after N voices")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    catalogue = build(limit=args.limit)
    text = dumps(catalogue)

    if args.check:
        try:
            old = args.out.read_text(encoding="utf-8")
        except OSError:
            print(f"{args.out} does not exist yet", flush=True)
            return 1
        if old == text:
            print("catalogue is up to date", flush=True)
            return 0
        print("catalogue DIFFERS from upstream; re-run without --check", flush=True)
        return 1

    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text.encode('utf-8')) / 1024:.1f} KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
