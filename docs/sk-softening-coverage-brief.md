# Slovak hard/soft consonants: the layer is right, its coverage is not

Paste this as the first message of a fresh session in `C:\Backup\Tools\TTS`.
Everything below was measured on 2026-09-19. Do not re-derive it.

---

## The complaint

The reader hears a **soft** consonant where Slovak wants a **hard** one. The
name for it is **palatalisation** — Slovak softens `t d n l` before `i í e é`
(`deti` -> "ďeťi"), and a large class of loanwords keeps the consonant hard
(`tím` -> "tým", `hotel`, `telefón`). `slovak.soften()` in `app.synthesize()`
rewrites the letters so the engine says it right.

Measured now:

```
slovak.soften("tím")            -> "ťím"     WRONG, wants "tým"
slovak.soften("futbalový tím")  -> "futbalový ťím"
```

It is **not** heard in the app only because the user has a hand-written
Dictionary row `tím -> tým`. Their list also holds `teplote -> ťeplote`, which
is the **opposite** fault: espeak says hard, Slovak wants soft. Both directions
are real, and the reader has been patching them one word at a time. Stop that.

## Do not redesign the layer — it is already correct

`slovak.py` asks **espeak-ng** which words to change and confirms by counting,
so a word it cannot explain is left alone. `data/sk_hard_words.json` is the
exception file: **do not hand-edit it, rebuild it.** Two tools already exist and
both are well documented — read their docstrings first:

| tool | what it does |
|---|---|
| `tools/measure_sk.py` | word by word: *where does espeak soften a consonant a published source says is hard?* Four sources, each trusted for a different thing. Writes `data/sk_measure_report.json`. |
| `tools/build_sk_data.py` | turns that report into `data/sk_hard_words.json`. A word ships when **two** independent sources agree; one source alone is **held back for the ear**. Writes `data/sk_hard_words.audit.json`. |

`CLAUDE.md` -> *Slovak softening happens in `synthesize()`, not in the pipeline*
is the intent spec. Read it, and the two sections around it, before any change.

## The real finding: this is a coverage problem, and the numbers say where

`data/sk_hard_words.json` today: **174 hard stems, 11 suffixes, 11 soft words.**

`data/sk_measure_report.json` holds **4,354 measured words**:

| verdict | count | what it means |
|---|---|---|
| `agree` | 2,439 | espeak and the sources already match — nothing to do |
| `lex_softer` | **795** | espeak says HARD, a source says soft — the `teplote` direction |
| `conflict` | **774** | the sources disagree with each other |
| `lex_harder` | **326** | espeak says SOFT, a source says hard — the `tím` direction |
| `unknown` / `mixed` | 20 | left for the ear on purpose |

`data/sk_hard_words.audit.json`: 165 stems shipped, **134 held for the ear**,
16 rejected, 12 kept by ear, 3 refused by ear, `needed_sources: 2`,
`min_stem: 5`.

So of 326 known hard words only 165 ship, and of 795 known soft words only 11
do. **The machinery is sound; almost nothing has been through it.**

And 4,354 is itself small. The lexicons on disk are far bigger — see
`data/sources/SOURCES.json`:

| id | file | rows |
|---|---|---|
| S1 | `slk_latn_broad.tsv` — WikiPron Slovak IPA | 15,950 |
| S2 | `sk_ipa_marks.json` — Wiktionary hand-marked respellings + `t=loan` | 4,338 |
| S3 | `ces_latn_narrow.tsv` — WikiPron Czech (evidence about `di ti ni li` ONLY) | 65,070 |
| S4 | `sk_freq_2018.txt` — OpenSubtitles frequency | 750,446 |
| S5 | `sk_snk-ud-*.conllu` — UD_Slovak-SNK treebank, **lemma <-> form with case/gender** | 106,372 tokens |
| S6 | `kaikki.org-dictionary-Slovak.jsonl` — English Wiktionary, 53 MB | 17,711 entries |

S5 and S6 arrived on 2026-09-19 for the ordinal work and **have never been used
for softening**. They are gitignored and re-fetchable with
`tools/fetch_sk_nouns.py`; sha256 for each is pinned in `SOURCES.json`.

## Four levers, biggest first — measure before choosing

1. **Measure more words.** `tools/measure_sk.py --mine 5000` exists, so the
   4,354 is a cap somebody chose, not the limit of the data. S1 alone holds
   15,950. Re-measure wide and see how `lex_harder` and `lex_softer` grow.
2. **S6 carries IPA.** The kaikki dump has a `sounds` field with IPA per entry —
   a *fifth* independent source, which is exactly what the two-source rule is
   starving for. Check the field's real shape before planning around it; S2 is
   only 4,338 rows and is the current bottleneck for agreement.
3. **S5 multiplies whatever the lexicons know.** The lexicons list lemmas; the
   reader speaks inflected forms. A lemma->form map turns one lexicon hit into
   every form of that word, which is what `hard_stems` is approximating with a
   blunt prefix and a `min_stem` of 5. This may be the cleanest win available:
   real morphology instead of a prefix guess.
4. **Ship the soft direction too.** 795 `lex_softer` words against 11
   `soft_words` shipped. `teplote -> ťeplote` in the user's Dictionary is that
   gap in one row. Check what `slovak.py` does with `soft_words` before
   assuming it can simply take more.

**134 words are held for the ear right now**, needing nothing but someone to
listen. There is now a working ear-test recipe (below), so that queue can
finally be drained — and that is the cheapest coverage on the table.

## What must not change

- **The Dictionary always wins**, and the user's rows must keep overriding
  everything this produces. That rule is in `CLAUDE.md` and in `slovak.py`.
- **Never write `pronunciation.json`, `pronunciation.bak.json`,
  `clipboard.json`, `mixes.json`, `profiles.json`, `history.jsonl` or
  `history/`.** Untracked user state; the first rule in `CLAUDE.md`.
- **Never hand-edit `data/sk_hard_words.json`** — its own comment says so.
  Change the tool, rebuild, and keep the audit file honest.
- **A wrong sound is worse than no change.** The whole layer already takes that
  stance ("a word it cannot explain is left alone"). Widening the two-source
  rule trades safety for coverage; if you widen it, say by how much and prove it
  with the ear, not with a count.
- **Any new data file the app opens must join `$KeepData` in
  `installer\build.ps1`** or the packaged build loses it on somebody else's PC.
  `tests/test_payload_trimming.py` is what catches that.
- **Do not run `pytest` from two agents at once** — a parallel run can corrupt
  the word list. One run, alone, at the end:
  `.venv/Scripts/python.exe -m pytest -q` (2540 passed / 1 skipped before this
  work; the skip is the live-server file, which runs and must pass while the app
  is up).

## The trap that will waste your time

**The user's own Dictionary masks the fault you are trying to fix.** `tím`
sounds correct in the app today purely because of their row. So:

- judge `slovak.soften()` **directly**, not through the app;
- when you do test through the app, print what the engine really receives
  first — respelling runs after normalize and before soften:

```python
import app, slovak
from normalize import normalize_text
from caps import normalize_caps
n = normalize_text(s, "sk", enabled=True)
t, _ = normalize_caps(n, "sk")
t, _ = app.clean_text(t, None)
final, _, _ = app._respell_per_language(t, "sk", False)
print(final, "->", slovak.soften(final))
```

## Ear test — the recipe that worked

1. `Start-Process cmd.exe -ArgumentList "/c","run.bat" -WorkingDirectory C:\Backup\Tools\TTS`
2. Poll `GET http://127.0.0.1:7860/api/config` and **check `root` is
   `C:\Backup\Tools\TTS`** before trusting anything.
3. `POST /api/speak` with
   `{"text": …, "voice": "auto", "lang": "sk", "speed": 1.0, "format": "wav", "timings": false}`
   — `voice: "auto"` uses the user's own Slovak voice, `speed: 1.0` because a
   consonant is hard to judge at their usual 1.8x.
4. Concatenate with `soundfile` + `numpy`, **1.3 s of silence between items**,
   ONE file, and send it with a numbered list of what each line should say.
5. **One behaviour per file.** An earlier attempt interleaved old and new in
   pairs; four of eight items were wrong by design and the verdict came back
   "all incorrect" for the whole file.
6. **Always full sentences, never bare words** — a bare word once gave the
   opposite verdict — and include control rows that must not change.
7. For a hard/soft judgement, put the word in a frame the reader knows, and
   present at most ~10 items per file. The 134 held-for-the-ear words will need
   several rounds; batch them and keep a record of the verdicts, the way
   `data/sk_ear_verdicts.json` and `data/sk_probe_verdicts.json` already do.

## Suggested shape of the work — subagents

Independent, so run them together; none of them may run `pytest`:

- **A — widen the measurement.** Re-run `tools/measure_sk.py` over every S1/S2
  word; report the new verdict histogram against the 4,354-word baseline above.
- **B — assess S6's IPA.** Does the kaikki dump carry usable Slovak IPA, for how
  many words, and does it agree with S1 where both exist? A yes turns the
  two-source rule from a bottleneck into a comfortable majority vote.
- **C — assess S5 as a form expander.** How many lexicon lemmas gain inflected
  forms, and how does that compare with what the `hard_stems` prefixes already
  cover? Report overlap and the words only one method reaches.
- **D — read `slovak.py` end to end** and report exactly how `hard_stems`,
  `hard_suffixes`, `soft_words` and `numeral_blocks` are consumed, what
  `_harden_word` does, and which of the four can carry more entries without a
  code change.

Then decide with the numbers in hand, build, and take the result to the ear.

## Acceptance

Judged on `slovak.soften()` **directly**, with no Dictionary help:

| word | must become |
|---|---|
| `tím` | `tým` |
| `teplote` | `ťeplote` |
| `deti` | `ďeťi` |
| `hotel`, `telefón`, `technika`, `matematika` | unchanged |

Plus: the shipped counts in `data/sk_hard_words.json` go up, the audit file says
how and why, every new entry traces to at least the evidence rule you state, the
ear confirms a sample, and the full suite is green.

When it works, the user's hand rows `tím -> tým` and `teplote -> ťeplote` become
redundant. **Tell them, and let them remove the rows themselves** — that file is
theirs.
