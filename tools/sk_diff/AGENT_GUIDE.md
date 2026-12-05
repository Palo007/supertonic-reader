# Slovak pronunciation tester: agent guide

Repo C:\Backup\Tools\TTS. Windows PowerShell. Before every command: `$env:PYTHONUTF8=1`.
Python is `.venv\Scripts\python.exe`. Run commands from the repo root. You may run ONLY the commands below.

## The commands

1. Ask about a word or a sentence (changes nothing):
   `.venv\Scripts\python.exe -m tools.sk_diff.verdict "<word or sentence>"`
   Output: one line per word: `word | VERDICT | reason | sites`. Exit code: 0 all RIGHT, 1 some WRONG,
   2 some CANNOT_TELL and none WRONG, 3 the self-test failed.
2. Search a fix for a word that came back WRONG (writes nothing):
   `.venv\Scripts\python.exe -m tools.sk_diff.check <word> --fix`
   If it prints a row, stage it with the stage line it prints:
   `.venv\Scripts\python.exe -m tools.sk_diff.check <word> --stage <say>`
   Staging goes through a gate; if the gate refuses, it prints why and stages nothing. That is a final answer.
3. Check the tester itself:
   `.venv\Scripts\python.exe -m tools.sk_diff.verdict --selftest`
   PASS or FAILED. On FAILED stop and report; do not run anything else.

4. Fix a reported word and its whole group (the words that share the same fault):
   `.venv\Scripts\python.exe -m tools.sk_diff.family "<word>" [--sentence "<sentence>"] [--stage] [--max-forms N] [--search-cap N] [--search-timeout SECONDS]`
   Without `--stage` it is a dry run (changes nothing). It prints one table: member | site | live verdict | lever |
   candidate | candidate verdict | guard | status, with status one of staged / would-stage / refused / no-truth /
   already-right / cannot-tell, and writes `docs/evidence/sk-diff-family-<word>.json`. Every row it stages went through
   the same gate as command 2; a refused member is a final answer. Run it in the background with the output sent to a
   log file (it renders serially), and stop if free disk on C: is below 1.5 GB. Report the table and its counts line.

## What each answer means and what you do

| Verdict | Meaning | You do |
|---|---|---|
| RIGHT | both listeners hear what Slovak requires | nothing |
| WRONG | both listeners hear it wrongly | run command 2 for that word, report the whole table it prints |
| CANNOT_TELL | the tester cannot decide | report the word and the reason, exactly as printed. Never guess |

Reasons you may see (the only ones that exist):
- `no-truth`: the rules do not settle what the word should sound like
- `class-untrusted`: that kind of sound (length, hiatus ...) is not judged by this tester
- `listeners-disagree`: the two listeners hear different things
- `unstable`: the clips disagree with each other
- `selftest-failed`: the tester is not in working order (exit 3); report it, do nothing else
- `listener-missing`: a listener this kind of sound needs has no model on this machine (for example the letters model for voicing); other kinds of sound still work. Report it, do not retry

What the tester can and cannot judge now (held-out words, `docs/evidence/sk-diff-heldout-words.json`):
- Judged: soft/hard t, d, n only where the vowel after the consonant is i/í/y/ý.
- NOT judged (`class-untrusted`): a SOFT site before e/é (native and loanword alike), all voicing (VOICE), length, hiatus, l/ľ.
  These need the ear page. Ear rows (source `ear`, D18) are promoted on the guard plus the user's recorded A/B choice.

A `RIGHT` word may still list `class-untrusted` sites: those were not checked, say so if asked.

## NEVER

- Never edit any file under `data/` by hand, never edit `tools/` code, never edit tests.
- Never promote (`apply --promote`) and never touch `data/sk_fixes.supertonic.diff.json`.
- Never change thresholds, `data/sk_diff_trust.json` or `data/sk_diff_canary.json`.
- Never add a pronunciation vote, an annotation or a dictionary entry.
- Never treat a transcript, a spectrogram or your own reading of the audio as a verdict. Only the printed verdict counts.
- Never retry until it passes. Run a command once; if it answers CANNOT_TELL or the gate refuses, report and stop.
- Never use `--write` of `--recheck-staged`; that is for the maintainer.
- Command 4 may be run with `--stage` (gated rows only); promotion stays the maintainer's.

## Report format

For each word: `word | VERDICT | reason | sites` copied from the output, then, if you ran a fix search, the
printed table and whether the row was staged or refused (with the printed reasons).
