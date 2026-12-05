"""Move history bodies out of the index into history/<id>.txt sidecars.

One-shot. Safe to run twice: a row that already carries previews and lengths
is left alone, and a body file that already exists is rewritten with the same
bytes.

Order is the same as the live writer's: every body is written FIRST, and the
index is replaced LAST. A crash therefore leaves orphan bodies (harmless —
the server sweeps them at startup) and never an index line with no body.

    .venv/Scripts/python.exe scripts/migrate_history_split.py
    .venv/Scripts/python.exe scripts/migrate_history_split.py --dry-run
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT / "history.jsonl"
HISTORY_DIR = ROOT / "history"
BACKUP_PATH = ROOT / "history.jsonl.pre-split"
PREVIEW = 500


def main() -> int:
    dry = "--dry-run" in sys.argv
    if not HISTORY_PATH.exists():
        print("no history.jsonl — nothing to do")
        return 0

    raw = HISTORY_PATH.read_text(encoding="utf-8").splitlines()
    rows, corrupt = [], 0
    for line in raw:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            corrupt += 1
            continue
        if isinstance(rec, dict):
            rows.append(rec)

    out_lines, moved, skipped = [], 0, 0
    bodies: list[tuple[Path, str]] = []
    for rec in rows:
        entry_id = str(rec.get("id") or "")
        text = rec.get("text") or ""
        result = rec.get("result_text")
        if result is None:
            result = text
        text, result = str(text), str(result)
        already = isinstance(rec.get("text_len"), int) and len(text) <= PREVIEW
        if not entry_id:
            skipped += 1
            out_lines.append(json.dumps(rec, ensure_ascii=False))
            continue
        bodies.append((HISTORY_DIR / f"{entry_id}.txt", text))
        if result != text:
            bodies.append((HISTORY_DIR / f"{entry_id}.result.txt", result))
        rec = dict(rec)
        rec["text_len"] = len(text)
        rec["result_len"] = len(result)
        rec["text"] = text[:PREVIEW]
        rec["result_text"] = result[:PREVIEW]
        out_lines.append(json.dumps(rec, ensure_ascii=False))
        if already:
            skipped += 1
        else:
            moved += 1

    before = HISTORY_PATH.stat().st_size
    after = sum(len(line.encode("utf-8")) + 1 for line in out_lines)
    print(f"rows={len(rows)} corrupt-dropped={corrupt} "
          f"moved={moved} already-split={skipped}")
    print(f"index {before} bytes -> {after} bytes "
          f"({len(bodies)} body files)")
    if dry:
        print("dry run - nothing written")
        return 0

    if not BACKUP_PATH.exists():
        BACKUP_PATH.write_bytes(HISTORY_PATH.read_bytes())
        print(f"backup written: {BACKUP_PATH.name}")
    else:
        print(f"backup kept: {BACKUP_PATH.name} (already there)")

    HISTORY_DIR.mkdir(exist_ok=True)
    for path, body in bodies:           # bodies first
        path.write_text(body, encoding="utf-8")

    tmp = HISTORY_PATH.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(line + "\n" for line in out_lines), encoding="utf-8")
    os.replace(tmp, HISTORY_PATH)       # index last
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
