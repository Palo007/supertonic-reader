"""Turn a finished A/B sitting into the file the builder reads.

    .venv/Scripts/python.exe tools/apply_ab_verdicts.py out/sk-ab/ab_verdicts.json
    .venv/Scripts/python.exe tools/build_sk_data.py

This does not write the word list. It writes `data/sk_ear_verdicts.json`, and
`tools/build_sk_data.py` stays the only thing that writes
`data/sk_hard_words.json` - one writer, one place to look when a stem turns
out to be wrong.

An ear verdict outranks every source. A word the ear calls hard ships on that
alone, even though no second source agreed; a word the ear calls soft is
recorded as refused and can never be shipped by a later measurement, however
many sources come to say otherwise. Both directions are kept, because a future
session has to be able to see what was already refused and not put it back.

The controls decide whether any of it counts. They are words whose answer is
not in doubt, so a wrong one means the clips or the pipeline moved under the
sitting, and the run is reported as unusable rather than quietly applied.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import slovak                                              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sk_ear_verdicts.json"

#: What the controls must come back as. "a" is what the app says today, "b" is
#: the hard candidate, so these are the answers a Slovak speaker owes us.
#:
#: `danej` was in this list once and should never have been. It is the very
#: thing under test - the whole `-ej` question - and putting the expected
#: answer in the control list meant the sitting could only ever confirm what
#: was already believed. The first sitting answered it soft, and the gate
#: called that a broken run rather than a finding. A control is a word nobody
#: argues about; a hypothesis is not a control.
CONTROLS = {
    "deti": "a", "divadlo": "a", "nikam": "a",       # native, soft
    "hotel": "b", "telefón": "b", "kognitívny": "b",  # loan, hard
    "satelitoch": "b",
    # `definitívnemu` (ear verdict 2026-09-05): the only seated
    # must-harden Supertonic control. A/B pair `defiňitívnemu` /
    # `definytývnemu` heard soft-on-A, hard-on-B; the matching trial is
    # seeded in tools/ab_render.py CONTROLS. User-authorized override of
    # the plan OUT (which forbade edits here); everything else there holds.
    "definitívnemu": "b",
}

#: How much of an ending's evidence has to agree before the class is settled.
ENDING_MAJORITY = 0.8


def read(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    # A one-sided row has no A-versus-B verdict and never will; it is
    # answered by `a_verdict` alone. See `settle`.
    return [r for r in rows
            if r.get("verdict") or (r.get("b") is None and r.get("a_verdict"))]


def check_controls(rows: list[dict]) -> list[str]:
    """Every control that came back wrong. An empty list means go ahead."""
    wrong = []
    for row in rows:
        want = CONTROLS.get(row["word"])
        if not want or row["verdict"] == "same":
            # "cannot tell" is the absence of evidence, not evidence of a
            # broken run. It failed the gate once and should not have: a
            # listener who cannot hear a difference has told us something
            # useful about the difference, not about the clips.
            continue
        if row["verdict"] != want:
            wrong.append(f"{row['word']}: expected {want}, got {row['verdict']}")
    return wrong


def _only_word(sentence: str, target: str) -> str:
    """The one word of a carrier sentence that is the candidate spelling.

    A spelling row speaks a whole sentence, because a bare word is the
    weakest test there is - but what goes in `say_as` is the word.
    """
    want = target.lower()[:3]
    for word in slovak._WORD_RE.findall(sentence):
        if word.lower()[:3] == want:
            return word.lower()
    return sentence


def settle(rows: list[dict]) -> dict:
    """Words and endings the sitting decided, and the ones it could not."""
    words: dict[str, str] = {}
    unsure: list[str] = []
    neither: list[str] = []
    spelled: dict[str, list[dict]] = {}
    say_as: dict[str, str] = {}
    ending_votes: dict[str, Counter] = {}

    for row in rows:
        if row["kind"] == "control":
            continue
        if row.get("spelling"):
            # A spelling sitting offers several candidates for one word and
            # asks which are right, so the rows have to be gathered before
            # any of them means anything - that happens after this loop.
            spelled.setdefault(row.get("target") or row["word"],
                               []).append(row)
            continue
        if row.get("b") is None:
            # A one-sided row asks "is what the app says today right?", so
            # turning it into hard/soft needs to know what the app says
            # today. `ok` confirms it and changes nothing; `bad` flips it,
            # and the ear outranks every source - that is this file's first
            # rule, and it is how `nika` came back off the hard list after
            # two sources had put it on.
            target = row.get("target") or row["word"]
            hard_now = slovak._is_hard_exception(target)
            if row["a_verdict"] == "bad":
                words[target.lower()] = "soft" if hard_now else "hard"
            continue
        if row["verdict"] == "same":
            # "the two sound the same" and "both of them are wrong" both
            # arrive as `same`, and they are opposite findings: the first
            # says the spelling made no difference, the second says no
            # spelling on offer is right - the same class as the before-`e`
            # limit, and the one thing worth keeping out of a sitting like
            # this. The per-clip marks tell them apart; a file from before
            # they existed has only `verdict` and keeps the old behaviour.
            if row.get("a_verdict") == "bad" and row.get("b_verdict") == "bad":
                neither.append(row["word"])
            else:
                unsure.append(row["word"])
            continue
        verdict = "hard" if row["verdict"] == "b" else "soft"
        words[row["word"].lower()] = verdict
        if row["kind"] == "ending":
            # An ending is a class, not a word, so its evidence is the words
            # that carry it. The suffix is the last three letters of the word,
            # which is exactly how the data file spells these entries.
            key = row["word"].lower()[-3:]
            ending_votes.setdefault(key, Counter())[verdict] += 1

    # A spelling sitting says which of several candidates are right. What
    # that MEANS depends on which candidate won:
    #
    #   the word as written wins   -> it is soft, and nothing here is wrong
    #   `_harden_word`'s output wins -> it is hard, and the rule reaches it
    #   something else wins        -> no rule produces that, so `say_as`
    #   nothing wins               -> wrong either way, as before
    #
    # The middle case is the one that mattered: `lítium` was recorded wrong
    # in every spelling the rules could produce, and `lýtyum` is a spelling
    # they could not - until the `-ium` diphthong hole was closed. Now the
    # rule reaches it and a plain `hard` is the whole answer.
    for target, rows_for in spelled.items():
        good = [r for r in rows_for if r["a_verdict"] == "ok"]
        if not good:
            neither.append(target)
            continue
        # Case-insensitively: a carrier sentence may start with the word,
        # and `Nygéria` is the same answer as `nygéria`.
        hardened = slovak._harden_word(target).lower()
        plain_ok = any(target.lower() in r["spelling"].lower() for r in good)
        hard_ok = any(hardened in r["spelling"].lower() for r in good)
        if hard_ok:
            words[target.lower()] = "hard"
        elif plain_ok:
            words[target.lower()] = "soft"
        else:
            # A spelling no rule can produce. The only place it can live is
            # the built-in respell list, and it is recorded verbatim.
            say_as[target.lower()] = _only_word(good[0]["spelling"], target)

    endings: dict[str, str] = {}
    for suffix, votes in ending_votes.items():
        total = sum(votes.values())
        for verdict, n in votes.items():
            if n / total >= ENDING_MAJORITY:
                endings[suffix] = verdict
    return {"words": words, "endings": endings, "could_not_tell": unsure,
            "wrong_either_way": neither, "say_as": say_as,
            "ending_votes": {k: dict(v) for k, v in ending_votes.items()}}


def find_verdicts() -> Path | None:
    """The newest verdicts file, wherever the sitting happened to leave it.

    `ab_render.py --serve` writes `out/sk-ab*/verdicts.json` by itself and
    that is the normal case. But a page opened straight off the disk can only
    offer a download, and a browser downloads to the Downloads folder - which
    is the right default and the wrong place to then have to go hunting in.
    So both are searched and the newest wins; being asked to navigate to a
    working folder is the annoyance this removes.
    """
    found = list((ROOT / "out").glob("sk-ab*/verdicts.json"))
    downloads = Path.home() / "Downloads"
    if downloads.is_dir():
        found += list(downloads.glob("ab_verdicts*.json"))
        found += list(downloads.glob("verdicts*.json"))
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("verdicts", type=Path, nargs="?",
                    help="the verdicts file; omit it and the newest one is"
                         " found on its own (see find_verdicts)")
    ap.add_argument("--force", action="store_true",
                    help="apply even though a control came back wrong")
    ap.add_argument("--hold-endings", action="store_true",
                    help="take the word verdicts, leave the ending classes alone")
    args = ap.parse_args(argv)

    path = args.verdicts or find_verdicts()
    if path is None:
        print("no verdicts file found - looked in out/sk-ab*/ and Downloads")
        return 1
    print(f"reading {path}")
    rows = read(path)
    print(f"{len(rows)} answered trials")

    wrong = check_controls(rows)
    if wrong:
        print("controls failed:", *wrong, sep="\n  ")
        if not args.force:
            print("\nNothing applied. A control that comes back wrong means the"
                  "\nclips or the pipeline moved, so the whole sitting is"
                  "\nsuspect - re-render and listen again rather than trusting"
                  "\nit. Pass --force only if you know why it failed.")
            return 1

    got = settle(rows)
    if args.hold_endings:
        # An ending is a whole class of words, so a handful of clips is thin
        # evidence for changing one. The word verdicts stand on their own and
        # are taken; the class waits for a sitting aimed at it.
        print(f"holding the ending classes: {got['endings']}")
        got["endings"] = {}
    hard = sorted(w for w, v in got["words"].items() if v == "hard")
    soft = sorted(w for w, v in got["words"].items() if v == "soft")
    print(f"hard: {len(hard)}   soft: {len(soft)}   "
          f"could not tell: {len(got['could_not_tell'])}   "
          f"wrong either way: {len(got['wrong_either_way'])}   "
          f"say_as: {len(got['say_as'])}")
    if got["say_as"]:
        print("  spelled out: " + ", ".join(
            f"{k} -> {v}" for k, v in got["say_as"].items()))
    if got["wrong_either_way"]:
        print("  no spelling on offer was right for: "
              + ", ".join(got["wrong_either_way"]))
    print(f"endings settled: {got['endings']}")
    print(f"ending votes:    {got['ending_votes']}")

    existing = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() \
        else {"words": {}, "endings": {}}
    # Merged, never replaced: a second sitting adds to the first rather than
    # forgetting it, and a word answered twice keeps the newer answer.
    existing["words"] = {**existing.get("words", {}), **got["words"]}
    existing["endings"] = {**existing.get("endings", {}), **got["endings"]}
    existing["could_not_tell"] = sorted(
        set(existing.get("could_not_tell", [])) | set(got["could_not_tell"]))
    # Kept beside the verdicts rather than in them: nothing reads this, and
    # that is the point - it is the list of words a later session must not
    # waste another sitting on, because letters were already tried.
    existing["wrong_either_way"] = sorted(
        (set(existing.get("wrong_either_way", [])) | set(got["wrong_either_way"]))
        # A word this sitting has now settled is no longer wrong either way.
        - set(got["words"]) - set(got["say_as"]))
    existing["say_as"] = {**existing.get("say_as", {}), **got["say_as"]}
    OUT.write_text(json.dumps(existing, ensure_ascii=False, indent=1,
                              sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} - now run tools/build_sk_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
