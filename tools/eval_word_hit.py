#!/usr/bin/env python3
"""Word hit-rate eval harness (todo-4, plan `rich-text-input-continuous-reader` C6).

Replays each segment's committed (word, start, end) timestamps against the
CURRENT pre-change highlight schedule -- the ratio estimate
``floor(currentTime / duration * n)`` mirrored headlessly in Python -- polled
at rAF-equivalent steps (probe clocks quantized to a 60 Hz frame grid).

A probe is a HIT when the ratio schedule's w-on word == the ground-truth word
whose [start, end) contains the probe clock. Boundary tolerance is +/-80 ms:
a probe within 80 ms of a word edge that the ratio maps to the neighbouring
word still counts. Silence / non-spoken tokens carry null timestamps and are
EXCLUDED from the denominator (never scored 0); the denominator is
timestamped words only.

Locked filter map (Cycle-3/4 fixes):
    sk        <=> lang == sk AND engine == supertonic
    piper     <=> engine == piper
    kokoro-en <=> lang == en AND engine == kokoro
    all       == UNION of the three (extra combos excluded, see fixture header).

Ground truth (independent, never self-graded):
    kokoro-en rows graded vs held-out stable-ts-base;
    sk/piper rows graded vs held-out Vosk + committed audit notes.
    Vosk-conditional flip: if the todo-3 default aligner IS Vosk, truth flips
    to held-out stable-ts-base (grading Vosk against Vosk is self-grade).
    One cross-family held-out Vosk row ships even when default is stable-ts.
    The per-segment audit verdict is SCRIPT-computed (monotonic spans covering
    the clip within tolerance); the harness exits 1 if tests/fixtures/eval_audit.md
    disagrees with the recomputation.

Floors: fixture MUST hold >= 10 segments with >= 6 timestamped words each,
and EACH of sk/piper/kokoro-en independently >= 6 segs x >= 6 words, else
exit 2. Empty input exits 2 with a message, never a traceback.

The >= 0.95 PASS gate applies ONLY in todos 9-12, never here: this harness
always exits 0 on a valid fixture and reports baseline_hit_rate, which MUST
read RED (< 0.95) to prove the harness discriminates.

Timing math note (todo-2 learning): the measured Kokoro join divisor is 600,
NOT the plan-hypothesized 80. This harness performs NO divisor math at all --
it replays committed timestamps -- so neither constant appears below except
the +/-80 ms boundary tolerance, which is unrelated to the divisor.
"""

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)  # device-presence parity with todo-2/3 spikes

TOLERANCE_S = 0.08
FRAME_S = 1.0 / 60.0  # rAF-equivalent polling grid
MIN_SEGS_WITH_6_WORDS = 10
MIN_WORDS_PER_SEG = 6
PER_FILTER_MIN_SEGS = 6
FILTERS = ("all", "sk", "piper", "kokoro-en")


def die2(msg):
    """Floor/usage failure: exit 2 with a message, never a traceback."""
    print("eval_word_hit: error: %s" % msg, file=sys.stderr)
    raise SystemExit(2)


def seg_matches(seg, filt):
    lang = seg.get("lang")
    engine = seg.get("engine")
    if filt == "all":
        return (
            (lang == "sk" and engine == "supertonic")
            or (engine == "piper")
            or (lang == "en" and engine == "kokoro")
        )
    if filt == "sk":
        return lang == "sk" and engine == "supertonic"
    if filt == "piper":
        return engine == "piper"
    if filt == "kokoro-en":
        return lang == "en" and engine == "kokoro"
    return False  # pragma: no cover - argparse constrains choices


def ts_words(seg):
    """Timestamped words only: null (= silence / non-spoken chrome) excluded."""
    out = []
    for w in seg.get("words", []):
        if w.get("start") is None or w.get("end") is None:
            continue
        out.append(w)
    return out


def ratio_index(clock, duration, n):
    """CURRENT (pre-change) schedule: floor(currentTime / duration * n)."""
    if duration <= 0 or n <= 0:
        return 0
    idx = int(clock / duration * n)  # floor
    if idx < 0:
        return 0
    if idx >= n:
        return n - 1
    return idx


def probe_hit(truth_idx, n, clock, duration, words):
    """Hit iff ratio w-on == truth word containing clock (+/-80 ms edges)."""
    pred = ratio_index(clock, duration, n)
    if pred == truth_idx:
        return True
    # Tolerance: probe within 80 ms of the truth word's edge and the ratio
    # lands on the adjacent word across that edge still counts as a hit.
    w = words[truth_idx]
    near_start = abs(clock - w["start"]) <= TOLERANCE_S
    near_end = abs(clock - w["end"]) <= TOLERANCE_S
    if near_start and truth_idx > 0 and pred == truth_idx - 1:
        return True
    if near_end and truth_idx < n - 1 and pred == truth_idx + 1:
        return True
    return False


def rss_mb():
    try:
        import psutil  # optional; stdlib fallback below

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        pass
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return 0.0


def recompute_verdict(seg):
    """Script-computed audit verdict: spans monotonic, non-overlapping, and
    covering the served clip end within tolerance. Returns True/False."""
    words = ts_words(seg)
    if len(words) < MIN_WORDS_PER_SEG:
        return False
    prev_end = None
    for w in words:
        try:
            s = float(w["start"])
            e = float(w["end"])
        except (TypeError, ValueError):
            return False
        if not (e > s):
            return False
        if prev_end is not None and s < prev_end - TOLERANCE_S:
            return False
        prev_end = e
    try:
        duration = float(seg.get("duration", prev_end))
    except (TypeError, ValueError):
        return False
    return abs(duration - prev_end) <= TOLERANCE_S


def load_audit(path):
    """Parse eval_audit.md data lines: `seg_id | auditor | verdict`."""
    verdicts = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3 or parts[0] in ("seg_id", "---"):
            continue
        seg_id, _auditor, verdict = parts
        verdicts[seg_id] = verdict.lower() == "true"
    return verdicts


def main(argv=None):
    ap = argparse.ArgumentParser(description="Word hit-rate eval replay (todo-4).")
    ap.add_argument("--fixture", required=True, help="path to eval_sample.json")
    ap.add_argument("--filter", default="all", choices=FILTERS)
    ap.add_argument("--out", required=True, help="JSON artefact path (always written)")
    ap.add_argument(
        "--audit",
        default=None,
        help="path to eval_audit.md (default: sibling of fixture)",
    )
    args = ap.parse_args(argv)

    try:
        with open(args.fixture, "r", encoding="utf-8") as fh:
            fixture = json.load(fh)
    except FileNotFoundError:
        die2("fixture not found: %s" % args.fixture)
    except json.JSONDecodeError as exc:
        die2("fixture is not valid JSON: %s" % exc)
    except OSError as exc:
        die2("cannot read fixture: %s" % exc)

    segments = fixture.get("segments")
    if not segments:
        die2("empty input: fixture holds no segments")

    qualifying = [s for s in segments if len(ts_words(s)) >= MIN_WORDS_PER_SEG]
    if len(qualifying) < MIN_SEGS_WITH_6_WORDS:
        die2(
            "fixture floor: need >= %d segments with >= %d timestamped words each, "
            "have %d" % (MIN_SEGS_WITH_6_WORDS, MIN_WORDS_PER_SEG, len(qualifying))
        )
    for filt in ("sk", "piper", "kokoro-en"):
        n = sum(
            1
            for s in segments
            if seg_matches(s, filt) and len(ts_words(s)) >= MIN_WORDS_PER_SEG
        )
        if n < PER_FILTER_MIN_SEGS:
            die2(
                "per-filter floor: filter %r needs >= %d segs x >= %d words, "
                "has %d" % (filt, PER_FILTER_MIN_SEGS, MIN_WORDS_PER_SEG, n)
            )

    selected = [
        s
        for s in segments
        if seg_matches(s, args.filter) and len(ts_words(s)) >= MIN_WORDS_PER_SEG
    ]
    excluded = len(segments) - len(selected)

    total_hits = 0
    total_words = 0
    per_seg = []
    for seg in selected:
        words = ts_words(seg)
        n = len(words)
        duration = float(seg.get("duration", words[-1]["end"]))
        mb_before = rss_mb()
        t0 = time.perf_counter()
        hits = 0
        for k, w in enumerate(words):
            # rAF-equivalent probe: word midpoint quantized to the frame grid.
            clock = round((w["start"] + w["end"]) / 2.0 / FRAME_S) * FRAME_S
            if probe_hit(k, n, clock, duration, words):
                hits += 1
        ms = (time.perf_counter() - t0) * 1000.0
        mb = max(0.0, rss_mb() - mb_before)
        total_hits += hits
        total_words += n
        per_seg.append(
            {
                "seg_id": seg.get("seg_id"),
                "kind": seg.get("kind"),
                "lang": seg.get("lang"),
                "engine": seg.get("engine"),
                "words": n,
                "hits": hits,
                "hit_rate": hits / n if n else 0.0,
                "ms": round(ms, 3),
                "mb": round(mb, 4),
            }
        )

    hit_rate = (total_hits / total_words) if total_words else 0.0

    audit_path = args.audit or os.path.join(
        os.path.dirname(os.path.abspath(args.fixture)), "eval_audit.md"
    )
    audit_file = load_audit(audit_path)
    if audit_file is None:
        die2("audit notes missing: %s" % audit_path)
    audit_mismatch = []
    for seg in selected:
        sid = seg.get("seg_id")
        expected = recompute_verdict(seg)
        if sid not in audit_file:
            audit_mismatch.append("%s: absent from audit" % sid)
        elif audit_file[sid] != expected:
            audit_mismatch.append(
                "%s: audit=%s script=%s" % (sid, audit_file[sid], expected)
            )
    audit_ok = not audit_mismatch

    result = {
        "fixture": os.path.abspath(args.fixture),
        "filter": args.filter,
        "hit_rate": hit_rate,
        "baseline_hit_rate": hit_rate,  # this todo IS the red baseline
        "gate_applied": False,  # >= 0.95 gate lives in todos 9-12 only
        "hits": total_hits,
        "words": total_words,
        "n_segments": len(selected),
        "n_excluded": excluded,
        "tolerance_s": TOLERANCE_S,
        "frame_s": FRAME_S,
        "audit": audit_path,
        "audit_ok": audit_ok,
        "audit_mismatch": audit_mismatch,
        "per_seg": per_seg,
    }
    try:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
    except OSError as exc:
        die2("cannot write --out JSON: %s" % exc)

    print("filter=%s hit_rate=%.4f baseline_hit_rate=%.4f" % (args.filter, hit_rate, hit_rate))
    print("segments=%d words=%d hits=%d excluded=%d" % (len(selected), total_words, total_hits, excluded))
    for row in per_seg:
        print(
            "  %s [%s/%s] hits=%d/%d rate=%.3f ms=%.3f MB=%.4f"
            % (
                row["seg_id"],
                row["lang"],
                row["engine"],
                row["hits"],
                row["words"],
                row["hit_rate"],
                row["ms"],
                row["mb"],
            )
        )
    print("audit_ok=%s out=%s" % (audit_ok, args.out))
    if hit_rate >= 0.95:
        print("note: baseline is GREEN (>= 0.95) -- fixture does not discriminate; re-pin timestamps")
    else:
        print("baseline RED (< 0.95) as required for this todo")

    if not audit_ok:
        print("eval_word_hit: error: audit disagrees with gate recomputation:", file=sys.stderr)
        for m in audit_mismatch:
            print("  %s" % m, file=sys.stderr)
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    main()
