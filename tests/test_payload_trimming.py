"""The installer ships less than the repo holds, and these pin why it is safe.

`installer/build.ps1` carries two hand-written allow-lists, and a hand-written
list that nothing checks is the thing this project keeps calling out: it goes
stale the first time the code moves, and a stale list is worse than none
because it is a claim nobody checked.

    $KeepLangs = @("english", "czech")      punkt_tab: 18 languages -> 2
    $KeepData  = @("data/sk_hard_words.json")   data/: 14 files -> 1

Both cuts were measured, not guessed: `nltk_data/` went 14.50 MB -> 0.88 MB and
`data/` 29.2 MB -> 4 KB. Neither is reversible by luck - a missing tokenizer
makes the summarizer raise on a real user's text, and a missing data file makes
Slovak softening quietly stop. So each list is checked against what the code
REALLY asks for, by running it, not by reading it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
BUILD_PS1 = HERE / "installer" / "build.ps1"


def _ps_array(name: str) -> list[str]:
    """The strings in a `$Name = @("a", "b")` assignment in build.ps1."""
    text = BUILD_PS1.read_text(encoding="utf-8")
    m = re.search(rf'^\${name}\s*=\s*@\(([^)]*)\)', text, re.M)
    assert m, f"build.ps1 no longer declares ${name}"
    return re.findall(r'"([^"]+)"', m.group(1))


# --------------------------------------------------------- punkt_tab languages

def test_summarize_only_ever_asks_for_the_shipped_tokenizers():
    """Drive the real function and record which tokenizers it builds.

    This is the whole justification for throwing sixteen languages away.
    `summarize_text` normalises Slovak to czech and everything it does not
    recognise to english, so no other name can be reached - but that is a claim
    about code, and code moves. Asking the function itself is the only version
    of this check that cannot go stale.
    """
    import sumy.nlp.tokenizers as tok_mod

    import summarize

    asked: list[str] = []
    real = tok_mod.Tokenizer

    class Recording(real):                      # type: ignore[misc, valid-type]
        def __init__(self, language, *a, **k):
            asked.append(language)
            super().__init__(language, *a, **k)

    tok_mod.Tokenizer = Recording
    try:
        text = ("Supertonic reads text out loud. It speaks many languages. "
                "A summary keeps only the point. This sentence can go.")
        # Every code the app can hand it, plus nonsense, plus the empty string.
        for lang in ("en", "sk", "cs", "de", "zh", "auto", "", "EN", "sk-SK",
                     "slovak", "english", "czech", "xx-YY"):
            summarize.summarize_text(text, lang, "lsa", 0.2, 2)
    finally:
        tok_mod.Tokenizer = real

    assert asked, "no tokenizer was built - this test proved nothing"
    shipped = set(_ps_array("KeepLangs"))
    unshipped = set(asked) - shipped
    assert not unshipped, (
        f"summarize_text asked punkt for {sorted(unshipped)}, which the "
        f"installer does not ship (it keeps {sorted(shipped)}). Either add "
        f"them to $KeepLangs in installer/build.ps1, or the packaged app will "
        f"raise on a language this dev machine happens to have cached.")


def test_the_shipped_language_list_is_not_empty_or_everything():
    keep = _ps_array("KeepLangs")
    assert "english" in keep, "english is the fallback for every unknown code"
    assert 0 < len(keep) < 6, (
        "if this grew, the saving did not - check it is still worth the rule")


# ------------------------------------------------------------------- data/

def _shipped_modules() -> list[Path]:
    """The .py files the payload actually carries.

    `installer/build.ps1` excludes tools/, scripts/, tests/ and ui_qt/, so a
    reference to a big data file from THOSE is fine and expected - they are
    what built it.
    """
    out = [p for p in HERE.glob("*.py") if p.name != "check_sk_word.py"]
    out += sorted((HERE / "engines").glob("*.py"))
    return out


def test_no_shipped_module_reads_a_data_file_the_installer_drops():
    """`data/` is 29 MB and the app opens 4 KB of it. This keeps that true.

    The check is deliberately blunt: if the NAME of a file in `data/` appears
    as text anywhere in a module the installer ships, assume that module can
    open it, and demand it be on the allow-list. A false alarm costs one line
    in $KeepData; a miss costs a feature that fails only on someone else's PC.
    """
    data_dir = HERE / "data"
    if not data_dir.is_dir():
        pytest.skip("no data/ directory in this checkout")

    keep = {Path(p).name for p in _ps_array("KeepData")}
    sources = {p: p.read_text(encoding="utf-8", errors="replace")
               for p in _shipped_modules()}

    offenders: list[str] = []
    for f in sorted(data_dir.rglob("*")):
        if not f.is_file() or f.name in keep:
            continue
        for mod, text in sources.items():
            if f.name in text:
                offenders.append(f"{f.relative_to(HERE)} named in {mod.name}")

    assert not offenders, (
        "these data files are dropped by the installer but a shipped module "
        "names them:\n  " + "\n  ".join(offenders) +
        "\nAdd them to $KeepData in installer/build.ps1.")


def test_the_one_data_file_the_app_really_opens_is_shipped():
    """Ask `slovak.py` where it looks, rather than trusting the comment."""
    import slovak

    path = Path(slovak._HARD_WORDS_PATH)
    assert path.parent.name == "data", path
    keep = {Path(p).name for p in _ps_array("KeepData")}
    assert path.name in keep, (
        f"slovak.py opens data/{path.name}, which $KeepData does not ship. "
        f"Slovak softening would silently stop in the packaged build.")


def test_the_fix_files_slovak_builds_with_an_fstring_are_shipped():
    """`_load_fixes` builds its names with f-strings, so the name-as-text scan above cannot see them.
    Ask slovak's own path function for the engine the app ships fixes for."""
    import slovak

    keep = {Path(p).name for p in _ps_array("KeepData")}
    paths = [Path(p) for p in slovak.fix_paths("supertonic")]
    existing = [p for p in paths if p.exists()]
    if not existing:
        pytest.skip("no supertonic fix file in this checkout")
    missing = [p.name for p in existing if p.name not in keep]
    assert not missing, f"slovak._load_fixes opens {missing}, which $KeepData does not ship"
    assert "sk_fixes.supertonic.diff.staged.json" not in keep
