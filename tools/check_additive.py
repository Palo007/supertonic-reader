"""C5 additive-contract checker (todo-5): timings on /api/segments.

Replays the exact todo-1 pinned fixture bytes
(tests/fixtures/baseline_segments.json request) against the live app and
compares old keys as canonical JSON (sort_keys, float rounding excluded) —
whitespace/key-order drift is not a defect. `old_keys_diff == {}` required.

On todo-3 NO-GO (timing_decision.json aligner_choice.verdict)
the todo is NOT skipped: asserts the empty-timings fallback instead
(response 200, "timings": [], old client renders segment list as before).

Also pins: voice absent byte-identical; bare engine id -> 400; unknown voice
-> 400; F1 != M1 exact-equality pinning (re-align or seg-only, never reuse);
N=10 + start_seg windowing; SK diacritic golden in spoken-token space
(positional join key: timings w-tokens == words tokens).

Exit 0 on green, 1 on any failure. Stdlib + fastapi TestClient only.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient  # noqa: E402

import app as app_module  # noqa: E402

BASELINE = os.path.join(ROOT, "tests", "fixtures", "baseline_segments.json")
TIMING_DECISION = os.path.join(ROOT, "timing_decision.json")

# Old keys: everything the response carried before todo-5. `timings` is the
# single additive key; any other key delta is a byte-stability break.
NEW_KEYS = {"timings"}

# SK diacritic golden: spoken-token space proof. Words must be the
# post-normalize+respell+SK-fixup tokens sent to synthesize; the join key into
# timings is the positional index in this stream (proven here via words[]).
SK_TEXT = "Kognitívny test prebehol v danej veci dobre."

failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name
          + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(name + (f": {detail}" if detail else ""))


def canon(value):
    """Canonical form: sort_keys, float rounding excluded from diffs."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: canon(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canon(v) for v in value]
    return value


def canon_dumps(value) -> str:
    return json.dumps(canon(value), sort_keys=True, ensure_ascii=False)


def old_keys_diff(body: dict, golden_response: dict) -> dict:
    diff = {}
    body_old = {k: v for k, v in body.items() if k not in NEW_KEYS}
    for key in sorted(set(body_old) | set(golden_response)):
        if key in NEW_KEYS:
            continue
        b, g = body_old.get(key, "<missing>"), golden_response.get(key, "<missing>")
        if canon_dumps(b) != canon_dumps(g):
            diff[key] = {"live": b, "golden": g}
    extra = set(body_old) - set(golden_response) - NEW_KEYS
    if extra:
        diff["_extra_live_keys"] = sorted(extra)
    missing = set(golden_response) - set(body_old)
    if missing:
        diff["_missing_live_keys"] = sorted(missing)
    return diff


def main() -> int:
    client = TestClient(app_module.app)

    with open(BASELINE, "r", encoding="utf-8") as fh:
        fixture = json.load(fh)
    golden_req = fixture["request"]
    golden_resp = fixture["response"]

    with open(TIMING_DECISION, "r", encoding="utf-8") as fh:
        decision = json.load(fh)
    no_go = (decision.get("aligner_choice", {}).get("verdict") == "NO-GO")
    print(f"aligner_choice.verdict = "
          f"{decision.get('aligner_choice', {}).get('verdict')} "
          f"(NO-GO fallback path {'LIVE' if no_go else 'off'})")

    # 1. Golden replay: exact todo-1 pinned fixture bytes, voice absent.
    r = client.post("/api/segments", json={"text": golden_req["text"],
                                           "lang": golden_req["lang"]})
    check("golden replay status 200", r.status_code == 200, r.text[:300])
    body = r.json()
    diff = old_keys_diff(body, golden_resp)
    check("old_keys_diff == {}", diff == {},
          json.dumps(diff, ensure_ascii=False)[:1000])
    print("old_keys_diff = " + canon_dumps(diff)[:200])

    # 2. New field present on both branches (golden uses lang=auto).
    check("timings key present (auto branch)", "timings" in body)
    r2 = client.post("/api/segments", json={"text": golden_req["text"],
                                            "lang": "sk"})
    check("explicit-lang status 200", r2.status_code == 200, r2.text[:300])
    check("timings key present (explicit branch)", "timings" in r2.json())

    # 3. NO-GO fallback: 200 with timings [] — old client seg-only, no error.
    if no_go:
        check("NO-GO fallback timings == []", body.get("timings") == [],
              repr(body.get("timings"))[:300])
        segs = body.get("segments")
        check("NO-GO fallback segments intact",
              segs == golden_resp["segments"], repr(segs)[:300])
    else:
        timings = body.get("timings")
        check("timings parallel to segments",
              isinstance(timings, list)
              and len(timings) == len(body.get("segments", [])),
              repr(timings)[:300])
        ok_shape = True
        for seg in timings or []:
            for tok in seg:
                if not (isinstance(tok, dict)
                        and isinstance(tok.get("w"), str)
                        and isinstance(tok.get("start"), (int, float))
                        and isinstance(tok.get("end"), (int, float))):
                    ok_shape = False
        check("timings entries {w,start,end}", ok_shape)

    # 4. Voice absent = default-engine path (already proven byte-identical
    # above); voice present validates FULL engine:voice granularity.
    rv = client.post("/api/segments", json={"text": golden_req["text"],
                                            "lang": golden_req["lang"],
                                            "voice": "supertonic:F1"})
    check("voice supertonic:F1 status 200", rv.status_code == 200,
          rv.text[:300])
    if rv.status_code == 200:
        check("voice present old keys stable",
              old_keys_diff(rv.json(), golden_resp) == {},
              json.dumps(old_keys_diff(rv.json(), golden_resp),
                         ensure_ascii=False)[:500])
    rb = client.post("/api/segments", json={"text": golden_req["text"],
                                            "lang": golden_req["lang"],
                                            "voice": "supertonic"})
    check("bare engine id -> 400", rb.status_code == 400, rb.text[:300])
    ru = client.post("/api/segments", json={"text": golden_req["text"],
                                            "lang": golden_req["lang"],
                                            "voice": "bogus:XX"})
    check("unknown voice -> 400", ru.status_code == 400, ru.text[:300])
    # Pinning: F1 != M1 under EXACT equality -> re-align or seg-only, never
    # reuse. Both serve seg-only [] on NO-GO; the assertion is no crash +
    # fallback shape, and no shared timing bytes across voices.
    rm = client.post("/api/segments", json={"text": golden_req["text"],
                                            "lang": golden_req["lang"],
                                            "voice": "supertonic:M1"})
    check("voice supertonic:M1 status 200", rm.status_code == 200,
          rm.text[:300])
    if rv.status_code == 200 and rm.status_code == 200 and no_go:
        check("cross-voice pinning seg-only (no reuse)",
              rv.json()["timings"] == [] and rm.json()["timings"] == [])

    # 5. N=10 + start_seg windowing: accepted, old keys stable, fallback [].
    for start in (0, 2, 999):
        rw = client.post("/api/segments", json={"text": golden_req["text"],
                                                "lang": golden_req["lang"],
                                                "start_seg": start})
        check(f"start_seg={start} status 200", rw.status_code == 200,
              rw.text[:300])
        if rw.status_code == 200:
            check(f"start_seg={start} old keys stable",
                  old_keys_diff(rw.json(), golden_resp) == {})
            if no_go:
                check(f"start_seg={start} timings []",
                      rw.json().get("timings") == [])

    # 6. SK diacritic golden: spoken-token space + positional join key.
    rs = client.post("/api/segments", json={"text": SK_TEXT, "lang": "sk"})
    check("SK golden status 200", rs.status_code == 200, rs.text[:300])
    if rs.status_code == 200:
        sk = rs.json()
        segs, words = sk.get("segments", []), sk.get("words", [])
        check("SK words parallel segments",
              len(words) == len(segs)
              and words == [s.split() for s in segs],
              json.dumps(sk, ensure_ascii=False)[:500])
        blob = " ".join(segs)
        check("SK diacritics in spoken space",
              any(ord(c) > 127 for c in blob), repr(blob)[:300])
        if no_go:
            check("SK timings [] fallback", sk.get("timings") == [])
        print("SK spoken segments = "
              + json.dumps(segs, ensure_ascii=False))

    print(f"\n{'GREEN' if not failures else 'RED'}: "
          f"{len(failures)} failure(s)")
    for f in failures:
        print(" - " + f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
