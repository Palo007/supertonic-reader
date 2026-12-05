# Slovak ordinals: make the ending agree with the noun's CASE

Paste this whole file as the first message of a fresh session in
`C:\Backup\Tools\TTS`. Everything below was measured on 2026-09-19; none of it
needs re-deriving.

---

## The job

A Slovak ordinal must agree with the noun it qualifies in **gender, number and
case**. `normalize.py` currently gets gender right and has no idea about case,
so it says an ordinal only in the two places where the case is certain, and
leaves digits everywhere else.

The one the user reported, by ear, in the running app:

```
Bývam v 3. rade.   ->  says "Bývam v tretieho rade"   WRONG
                       wants "Bývam v treťom rade"
```

Make the ordinal take the noun's case. `v` + locative is the example, but the
mechanism is general.

## Where the code is now — all committed on `master`, suite green at 2540

- `normalize.py`, `_sk_ordinals()` says an ordinal in exactly two shapes:
  1. a month name follows (`3. januára`) — always genitive;
  2. a **nominative** noun follows **and no preposition precedes the number**.
  Everything else returns the match unchanged, i.e. digits.
- `_SK_ORD_NOM[value]` is a `(masculine, feminine, neuter)` tuple of
  **nominative** ordinals only. `_sk_ordinal_nom()` composes the 20s and 30s.
- `_SK_PREPOSITIONS` is the blocker for rule 2. **It exists only because the
  case was unknown.** Once the noun's case is known this blocker is the wrong
  shape — a preposition is the best evidence of case, not a reason to give up.
- `_SK_GENDER_ENDINGS` decides gender from the noun's last letter: consonant
  masculine, `-o`/`-e` neuter, `-a` looked up (below), any other vowel means
  "not nominative" -> digits.
- `data/sk_nouns_a.json` (commit `ea18cb3`) settles the `-a` ending. It ships
  **only the exceptions** — 31 masculine, 32 neuter, 3460 oblique — because
  feminine is what an unlisted word already did. A missing or malformed file
  falls back to the old behaviour. Built by `tools/build_sk_nouns.py` from what
  `tools/fetch_sk_nouns.py` downloads.
- `CLAUDE.md` documents all of it: the section *Other ordinals: two shapes only,
  and never a guess* and the one under it, *`-a` is the one ending a letter
  cannot decide, so it is looked up*. Read both first. `CLAUDE.md` is the intent
  spec for this repo and it is long — read the Slovak and text-pipeline parts,
  not all of it.

## The data you need is already fetched, and re-fetchable

`tools/fetch_sk_nouns.py` downloads two sources into `data/sources/`. They are
**gitignored** (62 MB building one 54 KB file) with the sha256 of each pinned in
`data/sources/SOURCES.json`. Re-run the tool if they are not on disk.

| id | file | what it gives |
|---|---|---|
| S5 | `sk_snk-ud-{train,dev,test}.conllu` | UD_Slovak-SNK: 106,372 tokens, 9,550 unique NOUN forms, 5,106 lemmas, each with `Case=`, `Gender=`, `Number=` in FEATS (column 6) |
| S6 | `kaikki.org-dictionary-Slovak.jsonl` | English Wiktionary: lemma + gender |

**S5 is the one that matters here** — it is the only source with real case
annotation. Both are CC BY-SA 4.0 and already attributed in
`data/sources/ATTRIBUTION.md`; add nothing new there unless you add a source.

## What has to be built

1. **A form -> case table.** Widen what `tools/build_sk_nouns.py` produces (or
   add a sibling file) so a following noun form answers with its **set** of
   possible `(case, gender, number)` readings, not just the `-a` classes.
   Keep the existing `-a` behaviour working; `data/sk_nouns_a.json` may stay as
   it is or be absorbed, but if it is absorbed, `$KeepData` in
   `installer\build.ps1` must follow, and so must `CLAUDE.md`.
2. **Ordinal declension.** Slovak ordinals decline like adjectives:
   - `prvý, druhý, štvrtý, piaty, šiesty …` follow the **hard** (`pekný`)
     paradigm;
   - `tretí` and `tisíci` follow the **soft** (`cudzí`) paradigm.
   `_SK_ORD_NOM` currently holds nominative only. It needs the other cases, for
   three genders, at least in the singular. Derive them from the paradigm rather
   than hand-typing every cell, and pin the table with a test.
3. **Choose the case.** The noun form gives candidate cases; a preposition
   before the number narrows them. `rade` is locative **or** dative — `v` picks
   locative, `k` would pick dative. So `_SK_PREPOSITIONS` stops being a blocker
   and becomes a **witness**: map each preposition to the case or cases it
   governs, intersect with the noun's candidates, and speak only when exactly
   one survives.
4. **Keep the safety stance.** It is the rule this whole module is built on and
   it must not soften: *a wrong ending sounds worse than a digit.* Ambiguous,
   unknown, or more than one surviving case -> leave the digits. Over-refusing
   is acceptable; guessing is not.

## Gotchas that cost real time — do not rediscover them

- **The user's Dictionary overrides every refusal.** `pronunciation.json` holds
  enabled rows `1.`->"prvého", `2.`->"druhého", `3.`->"tretieho",
  `5.`/`6.`/`7.` likewise — all fixed genitives. Respelling is the **last**
  pipeline step, after `normalize`, so whenever `_sk_ordinals()` leaves digits
  the Dictionary says a genitive anyway. That is the entire reason
  `v 3. rade` is heard as "v tretieho rade": the code left digits exactly as
  designed. **Never edit that file — it is untracked user state and the first
  rule in `CLAUDE.md`.** When case agreement works, those rows are redundant and
  the two `4.`/`8.`/`9.` rows are already disabled; *ask the user* to disable
  the rest in the Dictionary tab, and say why.
- **The kaikki dump alone cannot do this.** 9,237 Slovak noun entries, only
  4,752 with a usable gender, and it contains no `chlap`, `muž`, `otec` or
  `hrdina`. Its gender is in `head_templates[i]["args"]["1"]` of a template
  whose name starts `sk-noun`, **not** in `tags`.
- **Slovak neuters have nominative = accusative**, so `dievča` is observed as
  both. A classifier that disqualifies a form on any accusative throws away the
  very words it was written for. Test per lemma, same gender.
- **`curl` and `wget` are intercepted** in this environment. Fetch with python
  `urllib`.
- **Do not run `pytest` from two agents at once.** A parallel run can corrupt the
  word list; `CLAUDE.md` explains why. One run, alone, at the end.

## How to check it by ear — the recipe that worked

The app was started for the last round and may still be running; `run.bat` kills
whatever holds port 7860, so just start it again if unsure.

1. `Start-Process cmd.exe -ArgumentList "/c","run.bat" -WorkingDirectory C:\Backup\Tools\TTS`
2. Poll `GET http://127.0.0.1:7860/api/config` and **check `root` is
   `C:\Backup\Tools\TTS`** before trusting anything.
3. `POST /api/speak` with
   `{"text": …, "voice": "auto", "lang": "sk", "speed": 1.0, "format": "wav", "timings": false}`
   — `voice: "auto"` picks the user's own remembered Slovak voice, `speed: 1.0`
   because an ending is hard to judge at their usual 1.8x.
4. Concatenate with `soundfile` + `numpy`, **1.3 s of silence between
   sentences**, into ONE file, and send it with a numbered list of what each
   line should say.
5. **Render the new behaviour only.** The first attempt interleaved old and new
   in pairs; four of its eight items were deliberately wrong and the verdict
   came back "all incorrect" for the whole file. One behaviour per file.
6. Always full sentences, never bare words, and include control rows that must
   not change.

Before rendering anything, print the text the engine really receives — the
`normalize` output is not it, because respelling runs after:

```python
from normalize import normalize_text
from caps import normalize_caps
import app
n = normalize_text(s, "sk", enabled=True)
t, _ = normalize_caps(n, "sk")
t, _ = app.clean_text(t, None)
final, applied, hits = app._respell_per_language(t, "sk", False)
```

## Acceptance

Verified correct by the user's ear on 2026-09-19 — these must not regress:

| input | must say |
|---|---|
| `Na pódium vyšiel 3. hrdina.` | tret**í** hrdina |
| `Prihovoril sa 3. kolega.` | tret**í** kolega |
| `V triede sedí 3. dievča.` | tret**ie** dievča |
| `Videl som 3. chlapa.` | tret**ieho** chlapa |
| `Hovorila 3. osoba.` | tret**ia** osoba |
| `Vyhral 3. muž.` | tret**í** muž |
| `Obsadil 3. miesto.` | tret**ie** miesto |
| `Stretneme sa 3. januára.` | tret**ieho** januára |
| `Dnes je 4. 9. 2026.` | štvrtého septembra dvetisícdvadsaťšesť |

New:

| input | must say |
|---|---|
| `Bývam v 3. rade.` | v tret**om** rade |

Plus: a noun form the data does not know, or one whose case stays ambiguous
after the preposition, still leaves the digits; and the full suite is green
(`.venv/Scripts/python.exe -m pytest -q`, 2540 passed / 1 skipped before this
work — the skip is the live-server file, which runs and must pass while the app
is up).

Note `treťom`, not `tretom` — check every ending you emit against a real Slovak
paradigm rather than against this brief, and let the user's ear be the last word.
