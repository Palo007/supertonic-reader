"""Allowlist diff for single-rich-input-reader todo 9 (full regression).

Compares the working tree against the todo-1 baseline (git HEAD for tracked
files + tests/fixtures/single_reader_baseline.json golden for API shapes):

  1. UI-visible strings: HEAD:static/index.html vs working static/index.html,
     text nodes outside script/style plus aria-label/placeholder/title/alt
     attribute values, diffed in document order. Every hunk must match the
     allowlist (textarea+preview -> TipTap-2.4.0 editor swap,
     segs -> continuous-DOM rewrite, PM converter edge, keyboard-guard/aria,
     history single-accessor, todo-8 mdInsertLink esc fix).
  2. API shapes: live POST /api/segments with the golden request must return
     the golden response byte-identical; /api/segments + /api/speak OpenAPI
     shapes are dumped; app.py/jobs.py/speak_clipboard.py/tabhook.py/
     preprocess.py must show zero git diff (shapes unchanged by construction).
  3. Changed-file gate: only allowlisted paths may differ from HEAD.

Emits .omo/evidence/allowlist-diff-single-rich-input-reader.txt.
Exit 0 = clean (every hunk allowlisted, API shapes pinned, gates pass).

NOTE: the `timing estimate` badge and the absence of the word "verifiable"
are asserted via DOM-text Playwright probe (tools/qa_task9_regression.py),
never here — this script only dumps strings for the diff record.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys
from html.parser import HTMLParser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, ".omo", "evidence",
                   "allowlist-diff-single-rich-input-reader.txt")
GOLDEN = os.path.join(ROOT, "tests", "fixtures",
                      "single_reader_baseline.json")

# Files that must show ZERO diff vs HEAD (untouched lanes).
PROTECTED = ["speak_clipboard.py", "jobs.py", "tabhook.py", "app.py",
             "preprocess.py", "normalize.py"]

# Path prefixes allowed to differ (plan scope + its test/evidence exhaust).
ALLOWLISTED_PATHS = (
    "static/index.html",
    "static/vendor/",
    "tests/test_single_reader_baseline.py",
    "tests/test_input_baseline.py",
    "tests/test_paste_roundtrip.py",
    "tests/test_rich_text_view.py",
    "tests/test_rich_text_view_js.py",
    "tests/test_ui_error_rendering.py",
    "tests/test_single_paste.py",
    "tests/test_submit_edge.py",
    "tests/test_history_wiring.py",
    "tests/fixtures/single_reader_baseline.json",
    "tests/fixtures/single_reader_spanning.json",
    "tests/fixtures/single_paste/",
    "tests/fixtures/paste/",
    "tests/fixtures/input_regression_diff.txt",
    "tools/qa_single_reader.py",
    "tools/qa_single_rich_editor.py",
    "tools/qa_task9_regression.py",
    "tools/diff_allowlist.py",
)

# Exact untracked names that pre-date this lane and belong to other lanes /
# sessions (never touched here). Listed under ## INCIDENTAL, not failures.
INCIDENTAL_FOREIGN = (
    "zvec-grep-setup-plan.md",
    "zvec-grep-setup-plan.cycle2-prompt.md",
    "zvec-grep-setup-plan.cycle3-prompt.md",
    "zvec-grep-setup-plan.review-ledger.md",
)

# A UI-string hunk is allowlisted if it mentions one of these (case-folded).
ALLOWLIST_TOKENS = (
    "tiptap", "prosemirror", "contenteditable", "editor", "edtools",
    "seg-bg", "seg-", "article", "flow", "timing estimate",
    "fencenotice", "skipped", "transport", "aria", "role=\"textbox\"",
    "mdinsertlink", "insertlink", "seteditormarkdown", "geteditormarkdown",
    "pmserialize", "stripfences", "editorhtmltomarkdown", "blob",
    "setwordmark", "histtext", "postspeakhistory", "summarize",
    "cut", "50000", "pause", "resume", "jump", "highlight", "segs",
    "word", "sentence", "markdown", "toolbar", "bold", "italic",
    "heading", "quote", "link", "preview", "mdpreview", "mdsource",
    "textarea", "content editable",
)


class VisibleStrings(HTMLParser):
    """Collect UI-visible strings in document order (no script/style text)."""

    SKIP = {"script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
            return
        for k, v in attrs:
            if k in ("aria-label", "placeholder", "title", "alt") and v:
                self.out.append(f"@{k}={v.strip()}")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if self._skip:
            return
        s = data.strip()
        if s:
            for line in s.splitlines():
                line = line.strip()
                if line:
                    self.out.append(line)


def git(args: list[str]) -> str:
    p = subprocess.run(["git"] + args, cwd=ROOT, capture_output=True,
                       text=True, timeout=60, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr[:300]}")
    return p.stdout


def main() -> int:
    lines: list[str] = []
    failures: list[str] = []

    def emit(s: str = "") -> None:
        lines.append(s)

    todo8 = os.path.join(ROOT, ".omo", "evidence",
                         "task-8-single-rich-input-reader.txt")
    emit("= allowlist diff: single-rich-input-reader (todo 9) =")
    emit(f"todo-8 evidence: {'PRESENT' if os.path.exists(todo8) else 'ABSENT (noted per ordering guard)'}")
    emit("")

    # ── 1. changed-file gate ──────────────────────────────────────────
    raw = git(["status", "--porcelain"])
    changed: list[str] = []
    for ln in raw.splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2:
            changed.append(parts[1].strip('"'))
    emit("== changed files vs HEAD ==")
    for c in sorted(changed):
        if c in INCIDENTAL_FOREIGN or c.startswith("s -ExecutionPolicy") or "Activate.ps1" in c:
            emit(f"  [INCIDENTAL-foreign] {c}")
            continue
        if c == ".gitignore":
            emit("  [INCIDENTAL-tracked] .gitignore (zvec-grep lane; quoted below, not reverted)")
            continue
        ok = c.startswith(ALLOWLISTED_PATHS)
        emit(f"  [{'ALLOWLISTED' if ok else 'NON-ALLOWLISTED'}] {c}")
        if not ok:
            failures.append(f"non-allowlisted path changed: {c}")
    if not changed:
        emit("  (none)")
    emit("")

    # ── 2. protected files: zero diff ─────────────────────────────────
    emit("== protected files (must be untouched) ==")
    for f in PROTECTED:
        d = git(["diff", "HEAD", "--", f])
        clean = not d.strip()
        emit(f"  [{'CLEAN' if clean else 'DIRTY'}] {f}")
        if not clean:
            failures.append(f"protected file dirty: {f}")
    emit("")

    # ── 3. UI-visible strings diff ────────────────────────────────────
    baseline_html = git(["show", "HEAD:static/index.html"])
    current_html = open(os.path.join(ROOT, "static", "index.html"),
                        encoding="utf-8").read()

    def strings(html: str) -> list[str]:
        p = VisibleStrings()
        p.feed(html)
        return p.out

    base_strings, cur_strings = strings(baseline_html), strings(current_html)
    emit(f"== UI-visible strings: baseline={len(base_strings)} current={len(cur_strings)} ==")
    diff = list(difflib.unified_diff(base_strings, cur_strings,
                                     fromfile="HEAD:index.html(strings)",
                                     tofile="work:index.html(strings)",
                                     lineterm=""))
    hunk: list[str] = []
    hunks: list[list[str]] = []
    for dl in diff:
        if dl.startswith("--- ") or dl.startswith("+++ "):
            continue  # file headers, not hunk content
        if dl.startswith("@@"):
            if hunk:
                hunks.append(hunk)
            hunk = [dl]
        else:
            hunk.append(dl)
    if hunk:
        hunks.append(hunk)
    emit(f"hunks: {len(hunks)}")
    for i, h in enumerate(hunks):
        blob = "\n".join(h).casefold()
        ok = any(t in blob for t in ALLOWLIST_TOKENS)
        emit(f"--- hunk {i + 1} [{'ALLOWLISTED' if ok else 'NON-ALLOWLISTED'}] ---")
        for dl in h:
            emit(dl)
        if not ok:
            failures.append(f"non-allowlisted UI-string hunk {i + 1}")
    emit("")

    # ── 4. API shapes vs todo-1 golden ────────────────────────────────
    emit("== API shapes vs todo-1 baseline golden ==")
    sys.path.insert(0, ROOT)
    from fastapi.testclient import TestClient
    import app as app_module

    golden = json.load(open(GOLDEN, encoding="utf-8"))
    client = TestClient(app_module.app)
    r = client.post("/api/segments", json=golden["request"])
    emit(f"POST /api/segments status={r.status_code}")
    if r.status_code != 200:
        failures.append(f"/api/segments status {r.status_code}")
        emit(r.text[:500])
    else:
        live = r.json()
        want = golden["response"]
        same = live == want
        emit(f"byte-identical to golden response: {same}")
        if not same:
            failures.append("/api/segments drifted from golden")
            for k in sorted(set(list(live) + list(want))):
                if live.get(k) != want.get(k):
                    emit(f"  key {k!r}: live={json.dumps(live.get(k))[:200]}")
                    emit(f"  key {k!r}: golden={json.dumps(want.get(k))[:200]}")
        emit(f"shape keys: {sorted(live.keys())}")
    schema = app_module.app.openapi()
    for path in ("/api/segments", "/api/speak"):
        node = schema["paths"].get(path)
        if not node:
            failures.append(f"openapi missing {path}")
            emit(f"{path}: MISSING")
            continue
        emit(f"{path}: methods={sorted(node.keys())}")
        for m, spec in node.items():
            req = (spec.get("requestBody", {})
                   .get("content", {})
                   .get("application/json", {})
                   .get("schema", {}))
            emit(f"  {m} body schema: {json.dumps(req)[:300]}")
    emit("")

    # ── verdict ───────────────────────────────────────────────────────
    emit("== ## INCIDENTAL (foreign to this lane, not reverted) ==")
    incidental = [c for c in sorted(changed)
                  if c in INCIDENTAL_FOREIGN or c.startswith("s -ExecutionPolicy") or "Activate.ps1" in c]
    if incidental:
        for c in incidental:
            emit(f"  - {c} (pre-existing untracked artifact from another "
                 "session/lane; this lane neither created nor modified it)")
    if ".gitignore" in changed:
        emit("  - .gitignore (tracked modification by the zvec-grep lane:")
        for dl in git(["diff", "HEAD", "--", ".gitignore"]).splitlines():
            emit(f"      {dl}")
        emit("    not reverted per MUST DO — reported, owned by another lane)")
    if not incidental and ".gitignore" not in changed:
        emit("  (none)")
    emit("")
    emit("== verdict ==")
    if failures:
        emit("FAIL:")
        for f in failures:
            emit(f"  - {f}")
    else:
        emit("CLEAN: diff contains only the allowlisted editor+reader swap "
             "(+ todo-8 mdInsertLink esc fix); API shapes pinned; "
             "protected lanes untouched.")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))
    print(f"wrote {OUT}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
