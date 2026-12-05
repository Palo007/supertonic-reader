# Contributing

Thank you for helping. Three rules matter more than any others.

## 1. Never commit user state

The app rewrites these files while you use it. They hold your history, your own
dictionary entries and your API keys:

`clipboard.json`, `profiles.json`, `mixes.json`, `pronunciation.json`,
`pronunciation.bak.json`, `history.jsonl`, `history/`, `cloud_usage.json`.

They are in `.gitignore`. Do not force-add them. The seeds the app copies on
first run are the `*.default.json` files — change those instead.

## 2. Close the app before you run the tests

Some tests write the same files the running app writes. Close the app first, or run:

```
python -m pytest -q --ignore=tests/test_pronunciation_api.py
```

## 3. JavaScript blocks are tested from Python

Blocks between `==name-start==` and `==name-end==` comments in `static/index.html` are extracted and
run under Node by the Python tests. If you change one side, change the other and
run the suite. Node must be on your `PATH`.

## Dictionaries and word lists

- `pronunciation.default.json` — the seed respelling dictionary (Slovak + English).
- `data/sk_fixes.supertonic.json` — Slovak words the Supertonic voice misreads,
  with the respelling that fixes each one. Written by `tools/sk_loop/loop.py`.
- `data/words/sk.txt`, `data/words/en.txt` — Slovak and English word lists
  (Leipzig Corpora Collection, CC BY 4.0).
- `data/sources/` — the raw pronunciation sources. See
  `data/sources/ATTRIBUTION.md` for their licences (some are CC BY-SA, so
  share-alike applies to files derived from them).

## Pull requests

- One topic per pull request.
- Add or update a test for every behaviour change.
- The full suite must pass on Windows.
