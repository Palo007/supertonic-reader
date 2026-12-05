"""Guards against losing the word list or your settings.

A dictionary save is a whole-list replace, and `clipboard.json` /
`pronunciation.json` are no longer tracked in git, so git is not the undo any
more. Two mechanisms replace it and both are checked here:

* `respelling.save_dictionary` keeps the outgoing file as `<name>.bak.json`.
* `app.seed_runtime_files` copies `<name>.default.json` in when a runtime file
  is missing, and never touches one that exists.

No model and no server needed.
"""

from __future__ import annotations

import json

from conftest import USER_STATE, book, entry, preserve

import respelling


# ---- backup on save -----------------------------------------------------

def test_save_keeps_the_previous_file_as_bak(tmp_path):
    live = tmp_path / "pronunciation.json"
    bak = tmp_path / "pronunciation.bak.json"

    respelling.save_dictionary(book([entry("atd.", "a tak ďalej"),
                                     entry("napr.", "napríklad")]), path=live)
    assert not bak.exists(), "nothing to back up on the very first save"

    # the destructive save: nine words down to one
    respelling.save_dictionary(book([entry("tzv.", "takzvané")]), path=live)

    words = [e["word"] for e in json.loads(bak.read_text(encoding="utf-8"))["entries"]]
    assert words == ["atd.", "napr."], "the backup must hold the pre-save list"
    assert [e["word"] for e in
            json.loads(live.read_text(encoding="utf-8"))["entries"]] == ["tzv."]


def test_backup_holds_only_the_last_state(tmp_path):
    """One level deep, on purpose - two saves back is gone, and that is stated."""
    live = tmp_path / "d.json"
    for word in ("one", "two", "three"):
        respelling.save_dictionary(book([entry(word, word)]), path=live)

    bak = json.loads((tmp_path / "d.bak.json").read_text(encoding="utf-8"))
    assert [e["word"] for e in bak["entries"]] == ["two"]


def test_save_still_works_when_the_backup_cannot_be_written(tmp_path, monkeypatch):
    """A backup failure must never block the save itself."""
    live = tmp_path / "pronunciation.json"
    respelling.save_dictionary(book([entry("atd.", "a tak ďalej")]), path=live)

    real_write = type(live).write_bytes

    def refuse(self, data):
        if self.name.endswith(".bak.json"):
            raise OSError("read-only")
        return real_write(self, data)

    monkeypatch.setattr(type(live), "write_bytes", refuse)
    saved = respelling.save_dictionary(book([entry("napr.", "napríklad")]),
                                       path=live)
    assert [e["word"] for e in saved["entries"]] == ["napr."]
    assert [e["word"] for e in
            json.loads(live.read_text(encoding="utf-8"))["entries"]] == ["napr."]


# ---- merge import must not silently drop a row --------------------------
#
# `import_pronunciation`'s merge branch keys existing rows with `key_of` to
# decide which imported row overwrites which. `_validated_rows` dedupes on
# (word, case_sensitive, lang) and deliberately lets a case-sensitive and a
# case-insensitive row for the same word coexist - `key_of` must use that
# same key, or the weaker (word.casefold(), lang) key collapses the two
# before a single imported row is even considered, and one is gone.

def test_merge_import_keeps_a_case_sensitive_and_insensitive_pair(tmp_path, monkeypatch):
    import app as app_module
    from fastapi.testclient import TestClient

    dict_path = tmp_path / "pronunciation.json"
    monkeypatch.setattr(respelling, "DICT_PATH", dict_path)
    # the save-time validator normally asks the model which characters it can
    # say - stub it so this test needs no model, like the rest of this file
    monkeypatch.setattr(app_module, "_unspeakable", lambda text: "")

    dict_path.write_text(json.dumps(book([
        entry("Kia", "veľká Kia", case_sensitive=True),
        entry("kia", "malá kia", case_sensitive=False, id="e-ci"),
    ])), encoding="utf-8")

    client = TestClient(app_module.app)
    payload = json.dumps({"entries": [{"word": "iny", "replacement": "iny"}]}).encode()
    resp = client.post(
        "/api/pronunciation/import",
        files={"file": ("rows.json", payload, "application/json")},
        data={"replace": "false", "lang": "sk"},
    )
    assert resp.status_code == 200, resp.text
    pairs = {(e["word"], e["case_sensitive"]) for e in resp.json()["entries"]}
    assert ("Kia", True) in pairs, "the case-sensitive row was dropped by the merge"
    assert ("kia", False) in pairs, "the case-insensitive row was dropped by the merge"


# ---- seeding a fresh checkout -------------------------------------------

def test_seed_copies_a_missing_runtime_file(tmp_path, monkeypatch):
    import app

    settings = tmp_path / "clipboard.json"
    (tmp_path / "clipboard.default.json").write_text('{"lang": "sk"}',
                                                     encoding="utf-8")
    pron = tmp_path / "pronunciation.json"
    (tmp_path / "pronunciation.default.json").write_text(
        json.dumps(book([entry("atd.", "a tak ďalej")])), encoding="utf-8")

    monkeypatch.setattr(app, "SETTINGS_PATH", settings)
    monkeypatch.setattr(app, "PRONUNCIATION_PATH", pron)

    assert sorted(app.seed_runtime_files()) == ["clipboard.json",
                                                "pronunciation.json"]
    assert json.loads(settings.read_text(encoding="utf-8")) == {"lang": "sk"}
    assert json.loads(pron.read_text(encoding="utf-8"))["entries"][0]["word"] == "atd."


def test_seed_never_overwrites_a_file_you_already_have(tmp_path, monkeypatch):
    """Your own settings, and a dictionary you deliberately emptied, both stay."""
    import app

    settings = tmp_path / "clipboard.json"
    settings.write_text('{"speed": 1.5}', encoding="utf-8")
    (tmp_path / "clipboard.default.json").write_text('{"speed": 1.0}',
                                                     encoding="utf-8")
    pron = tmp_path / "pronunciation.json"
    pron.write_text(json.dumps(book([])), encoding="utf-8")
    (tmp_path / "pronunciation.default.json").write_text(
        json.dumps(book([entry("atd.", "a tak ďalej")])), encoding="utf-8")

    monkeypatch.setattr(app, "SETTINGS_PATH", settings)
    monkeypatch.setattr(app, "PRONUNCIATION_PATH", pron)

    assert app.seed_runtime_files() == []
    assert json.loads(settings.read_text(encoding="utf-8")) == {"speed": 1.5}
    assert json.loads(pron.read_text(encoding="utf-8"))["entries"] == []


def test_seed_is_quiet_when_there_is_no_seed_file(tmp_path, monkeypatch):
    import app

    monkeypatch.setattr(app, "SETTINGS_PATH", tmp_path / "clipboard.json")
    monkeypatch.setattr(app, "PRONUNCIATION_PATH", tmp_path / "pronunciation.json")
    assert app.seed_runtime_files() == []
    assert not (tmp_path / "clipboard.json").exists()


def test_shipped_seeds_are_valid_and_present():
    """The tracked seeds must parse, or a fresh checkout starts broken."""
    from conftest import ROOT

    settings = json.loads((ROOT / "clipboard.default.json").read_text(encoding="utf-8"))
    assert settings["hotkeys"]["speak"]
    assert 0.7 <= settings["speed"] <= 3.0

    pron = json.loads((ROOT / "pronunciation.default.json").read_text(encoding="utf-8"))
    assert pron["entries"], "the seed dictionary must not be empty"
    for row in pron["entries"]:
        assert row["word"] and row["replacement"] and row["lang"]
        assert row["id"], "every seed row needs a stable id"


# ---- the test suite must not destroy the files it guards ----------------
#
# Twice on 2026-09-04 a full run left `pronunciation.bak.json` holding a single
# test entry instead of the real list. The word list itself was restored; the
# backup was not, so the undo was gone. `conftest.preserve` is what stops it.

def test_preserve_puts_every_file_back(tmp_path):
    live = tmp_path / "pronunciation.json"
    bak = tmp_path / "pronunciation.bak.json"
    live.write_bytes(b'{"real": "list"}')

    with preserve((live, bak)):
        live.write_bytes(b'{"throwaway": "test list"}')
        bak.write_bytes(b'{"written": "by the live server"}')

    assert live.read_bytes() == b'{"real": "list"}'
    assert not bak.exists(), "a file that did not exist must not be left behind"


def test_preserve_survives_an_exception_inside(tmp_path):
    live = tmp_path / "pronunciation.json"
    live.write_bytes(b"original")
    try:
        with preserve((live,)):
            live.write_bytes(b"clobbered")
            raise RuntimeError("a test failed mid-run")
    except RuntimeError:
        pass
    assert live.read_bytes() == b"original"


def test_the_guarded_files_are_the_untracked_ones():
    """USER_STATE must list every file git cannot undo.

    `history.jsonl` joined the list when the History tab started logging: it
    is gitignored like the rest, and an unguarded run left real test rows in
    it. Its bodies live in `history/`, a directory, so `preserve_tree` guards
    those instead of `preserve` - see the companion test below.

    `mixes.json` joined for the same reason: the saved voice blends are the
    user's, gitignored, and `POST /api/mixes` rewrites the whole list.

    `profiles.json` joined when settings profiles shipped: saved snapshots are
    the user's, gitignored, and `POST /api/profiles` rewrites the whole list -
    same reasoning as `mixes.json`, including no `.bak`.
    """
    assert {p.name for p in USER_STATE} == {
        "pronunciation.json", "pronunciation.bak.json", "clipboard.json",
        "history.jsonl", "mixes.json", "profiles.json",
    }


def test_the_history_bodies_are_guarded_too():
    """The sidecar directory needs a guard of its own, not just the index."""
    from conftest import HISTORY_DIR, preserve_tree
    assert HISTORY_DIR.name == "history"
    assert callable(preserve_tree)


def test_preserve_tree_restores_a_directory(tmp_path):
    """Files added inside go away; files that were there come back."""
    from conftest import preserve_tree
    root = tmp_path / "history"
    root.mkdir()
    (root / "keep.txt").write_text("original", encoding="utf-8")
    with preserve_tree(root):
        (root / "keep.txt").write_text("clobbered", encoding="utf-8")
        (root / "added.txt").write_text("junk", encoding="utf-8")
    assert (root / "keep.txt").read_text(encoding="utf-8") == "original"
    assert not (root / "added.txt").exists()


def test_preserve_tree_removes_a_directory_it_did_not_find(tmp_path):
    """A run that creates the first body must not leave the folder behind."""
    from conftest import preserve_tree
    root = tmp_path / "history"
    with preserve_tree(root):
        root.mkdir()
        (root / "new.txt").write_text("junk", encoding="utf-8")
    assert not root.exists()
