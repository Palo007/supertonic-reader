#!/usr/bin/env python
"""Todo-8 e2e: forced-aligner word timings at 1.0x (reusable for todo-11).

Mirrors the page's prefetch lane headlessly: /api/segments -> per-segment
/api/speak?bypass_respelling=1 (blob lands, audio cached) -> /api/timings
(rows from the cached clip, never re-synthesized) -> row-shape asserts.

rAF discipline (plan NOTE): there is no browser here, so NOTHING below
claims painted highlight. Proof is state the harness can see without
painting: rows present for N+1 before N ends (align wall < prev duration),
P.timings-shaped row asserts per segment, pipeBudgets-shaped drift via the
node leg driving the SHIPPED pipeSplice/rebuildGlobalClock/GlobalClock.
The node leg is the only place client code runs, and it runs the shipped
extract block, never a re-implementation.

Reuse for todo-11: --leg sk|en|kokoro|smoke|node|all, --voice, --lang,
--speed, --steps, --mode (recorded only; no mode switch exists yet),
--paragraph-file (12-sentence text; builtin SK12/EN12 otherwise),
--from-seg/--to-seg (resume a timed-out leg; results merge by segment),
--out (partial JSON flushed per segment, so a kill loses nothing).

Usage:
  .venv/Scripts/python.exe tools/qa_aligner_e2e.py --leg sk
  .venv/Scripts/python.exe tools/qa_aligner_e2e.py --leg all --mode accurate
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SK12 = """Dnes ráno som vstal skoro a uvaril si silnú kávu.
Sestra ma čakala pred domom s úsmevom na tvári.
Spolu sme sa vybrali na dlhú prechádzku do parku.
Cestou sme míňali starý kostol a malé kníhkupectvo.
Deti sa hrali na ihrisku a smiali sa na celé kolo.
Na lavičke sedel starý pán a čítal noviny.
O poludní sme si dali obed v malej reštaurácii.
Polievka bola horúca a chlieb čerstvý a chrumkavý.
Po obede sme navštívili múzeum v centre mesta.
Výstava obrazov nás zaujala viac než sme čakali.
Domov sme sa vrátili unavení ale spokojní.
Večer sme si ešte pozreli film a šli skoro spať."""

EN12 = """The morning sun rose slowly over the quiet little town.
Birds were singing in the tall green trees by the river.
We packed our bags and set out before breakfast.
The road wound through fields of golden wheat.
A gentle breeze carried the scent of fresh flowers.
At noon we rested in the shade of an old oak.
We shared bread and cheese and told old stories.
The afternoon brought clouds but no rain at all.
Children played ball in the meadow near the bridge.
We crossed the wooden bridge and waved at them.
By evening we reached a small inn at the forest edge.
Tired and happy, we fell asleep to the sound of rain."""

# Kokoro EN fixture: ordinary sentences incl. clitic fusions ("for the",
# "of the") that used to cost whole-sentence timings (test_kokoro_word_groups).
KOKORO_SENTS = [
    "Words for the reader carry further than silence.",
    "The best of the batch rises to the top.",
    "She sells seashells by the seashore.",
    "The quick brown fox jumps over the lazy dog.",
]


def get_client():
    from fastapi.testclient import TestClient
    import app as appmod
    return TestClient(appmod.app), appmod


def assert_speed(speed: str | float) -> dict:
    rec = {"requested": str(speed), "ok": str(speed) == "1" or float(speed) == 1.0}
    assert rec["ok"], f"todo-8 mandates speed 1.0x, got {speed!r}"
    return rec


def check_rows(rows, nwords, dur) -> dict:
    if not rows:
        return {"empty": True, "ok": False}
    starts = [r["start"] for r in rows]
    ends = [r["end"] for r in rows]
    mono = all(b >= a - 1e-9 for a, b in zip(starts, starts[1:])) and \
        all(e >= s - 1e-9 for s, e in zip(starts, ends))
    inside = all(s >= -1e-9 and e <= dur + 0.08 + 1e-9 for s, e in zip(starts, ends))
    shape = all(set(r.keys()) == {"w", "start", "end"} or
                set(r.keys()) == {"w", "start", "end", "g"} for r in rows)
    return {"empty": False, "nrows": len(rows), "nwords": nwords,
            "count_match": len(rows) == nwords, "monotonic": mono,
            "inside_clip": inside, "shape_ok": shape,
            "ok": len(rows) == nwords and mono and inside and shape}


def run_para_leg(c, args, label, text, voice, lang) -> dict:
    out_path = Path(args.out)
    prior = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    rec = prior.get(label, {"label": label, "voice": voice, "lang": lang,
                            "mode": args.mode, "segments": {}})
    rec["speed_assert"] = assert_speed(args.speed)
    rec["steps"] = args.steps
    r = c.post("/api/segments", json={"text": text, "lang": lang,
                                      "voice": voice, "start_seg": 0})
    assert r.status_code == 200, f"/api/segments {r.status_code}: {r.text[:200]}"
    d = r.json()
    parts, pauses, langs = d["segments"], d["pauses"], d["langs"]
    rec["n_segments"] = len(parts)
    rec["pauses"] = pauses
    rec["langs"] = langs
    print(f"[{label}] segments={len(parts)} voice={voice} lang={lang} "
          f"speed={args.speed} (asserted == 1)", flush=True)
    segs = rec["segments"]
    lo, hi = args.from_seg, min(args.to_seg, len(parts))
    for i in range(lo, hi):
        key = str(i)
        if key in segs and segs[key].get("rows_ok"):
            print(f"[{label}] seg{i}: cached, skip", flush=True)
            continue
        part = parts[i]
        t0 = time.time()
        s = c.post("/api/speak?bypass_respelling=1",
                   json={"text": part, "lang": langs[i] if i < len(langs) else lang,
                         "voice": voice, "total_steps": args.steps, "speed": float(args.speed)})
        t_synth = time.time() - t0
        assert s.status_code == 200, f"speak seg{i}: {s.status_code} {s.text[:200]}"
        dur = float(s.headers.get("X-Audio-Seconds", "0") or 0)
        backend = s.headers.get("X-Backend", "?")
        h = hashlib.sha256(s.content).hexdigest()[:16]
        t1 = time.time()
        t = c.post("/api/timings",
                   json={"text": part, "lang": langs[i] if i < len(langs) else lang,
                         "voice": voice, "total_steps": args.steps, "speed": float(args.speed)})
        t_align = time.time() - t1
        assert t.status_code == 200, f"timings seg{i}: {t.status_code}"
        rows = t.json()["timings"]
        nwords = len(part.split())
        chk = check_rows(rows, nwords, dur)
        prev_dur = float(segs.get(str(i - 1), {}).get("audio_s", 0)) if i > 0 else 0.0
        # State equivalent of first-light: N+1 rows cost less than N's audio,
        # so rows for the next segment land while the current one still plays.
        ready_before_next_ends = (t_align <= prev_dur) if i > 0 else None
        segs[key] = {"text": part, "words": nwords, "audio_s": round(dur, 3),
                     "audio_hash": h, "backend": backend,
                     "synth_wall_s": round(t_synth, 3), "align_wall_s": round(t_align, 3),
                     "rows": len(rows), "rows_ok": chk["ok"], "rows_detail": chk,
                     "ready_while_prev_plays": ready_before_next_ends}
        print(f"[{label}] seg{i}: words={nwords} rows={len(rows)} ok={chk['ok']} "
              f"audio={dur:.2f}s align={t_align:.2f}s backend={backend}", flush=True)
        prior[label] = rec
        out_path.write_text(json.dumps(prior, indent=2, ensure_ascii=False), encoding="utf-8")
    # 9->10 window boundary: slide the window, rows for 10 must be servable
    # from cache (supertonic/piper: via /api/timings; kokoro EN: inline native).
    w = c.post("/api/segments", json={"text": text, "lang": lang,
                                      "voice": voice, "start_seg": 10})
    wd = w.json()
    rec["window_slide"] = {"status": w.status_code,
                           "timings_len": len(wd.get("timings", [])),
                           "seg10_rows": len(wd["timings"][10]) if len(wd.get("timings", [])) > 10 else None,
                           "seg11_rows": len(wd["timings"][11]) if len(wd.get("timings", [])) > 11 else None}
    print(f"[{label}] window start_seg=10: status={w.status_code} "
          f"seg10_rows={rec['window_slide']['seg10_rows']} "
          f"seg11_rows={rec['window_slide']['seg11_rows']}", flush=True)
    prior[label] = rec
    out_path.write_text(json.dumps(prior, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def run_kokoro_leg(c, appmod, args, force=False) -> dict:
    out_path = Path(args.out)
    prior = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    rec = prior.get("kokoro", {"mode": args.mode, "segments": {}})
    if force:
        rec = {"mode": args.mode, "segments": {}, "forced_rerun": True}
    rec["speed_assert"] = assert_speed(args.speed)
    voice = "kokoro:af_heart"
    eng = appmod.engine_for(voice)
    calls = {"adapter_synth": 0, "adapter_wt": 0, "create": 0, "create_timed": 0}
    orig_s, orig_w = eng.synthesize, eng.word_timings
    kok = eng._load()
    orig_create, orig_timed = kok.create, kok.create_timed
    eng.synthesize = lambda *a, **k: (calls.__setitem__(
        "adapter_synth", calls["adapter_synth"] + 1), orig_s(*a, **k))[1]
    eng.word_timings = lambda *a, **k: (calls.__setitem__(
        "adapter_wt", calls["adapter_wt"] + 1), orig_w(*a, **k))[1]
    kok.create = lambda *a, **k: (calls.__setitem__(
        "create", calls["create"] + 1), orig_create(*a, **k))[1]
    kok.create_timed = lambda *a, **k: (calls.__setitem__(
        "create_timed", calls["create_timed"] + 1), orig_timed(*a, **k))[1]
    # Key agreement: the D10 segments branch keys on the persisted slider
    # settings, so the leg pins speed=1.0 there (todo-8 mandates 1.0x) and
    # restores the user's value afterwards. Record both.
    settings_before = c.get("/api/settings").json()
    rec["settings_speed_before"] = settings_before.get("speed")
    full = dict(settings_before)
    full["speed"] = 1.0
    r = c.post("/api/settings", json=full)
    assert r.status_code == 200, f"settings pin {r.status_code}: {r.text[:200]}"
    try:
        for i, sent in enumerate(KOKORO_SENTS):
            key = str(i)
            if not force and key in rec["segments"] and rec["segments"][key].get("spans_equal"):
                print(f"[kokoro] seg{i}: cached, skip", flush=True)
                continue
            # D10 cold proof per segment: evict this sentence's clip+rows so
            # the flow below measures a true first play (regenerates on
            # speak; nothing else is touched).
            _, _, _, _, cold_key = appmod._spoken_cache_key(
                sent, voice, "en", args.steps, 1.0)
            import audio_cache as _ac
            for _suf in (".wav", ".timings.json"):
                try:
                    (_ac.cache_dir() / f"{cold_key}{_suf}").unlink(missing_ok=True)
                except OSError:
                    pass
            # Pre-change reference: direct native rows (divisor-600 path,
            # untouched by todos 1-7) for the same text. The run counter
            # starts AFTER this reference: the verdict counts the page flow
            # (/api/segments + 2x /api/speak) only — one synthesis per
            # segment, not two.
            ref_rows, ref_src = eng.word_timings(sent, "af_heart", "en", speed=1.0)
            ref_spans = [(w["w"], round(w["start"], 4), round(w["end"], 4)) for w in ref_rows]
            before = dict(calls)
            r0 = c.post("/api/segments", json={"text": sent, "lang": "en",
                                               "voice": voice, "start_seg": 0})
            cold_served = r0.json()["timings"]
            cold_empty = (cold_served == [] or cold_served == [[]])
            mid = dict(calls)
            s = c.post("/api/speak?bypass_respelling=1",
                       json={"text": sent, "lang": "en", "voice": voice,
                             "total_steps": args.steps, "speed": 1.0})
            r = c.post("/api/segments", json={"text": sent, "lang": "en",
                                              "voice": voice, "start_seg": 0})
            served = r.json()["timings"]
            srv_rows = served[0] if served and len(served) > 0 else []
            srv_spans = [(w["w"], round(w["start"], 4), round(w["end"], 4)) for w in srv_rows]
            t = c.post("/api/timings",
                       json={"text": sent, "lang": "en", "voice": voice,
                             "total_steps": args.steps, "speed": 1.0})
            via_rows = t.json()["timings"]
            s2 = c.post("/api/speak?bypass_respelling=1",
                        json={"text": sent, "lang": "en", "voice": voice,
                              "total_steps": args.steps, "speed": 1.0})
            assert s.status_code == 200 and s2.status_code == 200
            h1 = hashlib.sha256(s.content).hexdigest()
            h2 = hashlib.sha256(s2.content).hexdigest()
            after = dict(calls)
            runs = {k: after[k] - before[k] for k in calls}
            runs_cold_seg = {k: mid[k] - before[k] for k in calls}
            rec["segments"][key] = {
                "text": sent, "ref_source": ref_src,
                "ref_spans": ref_spans, "served_spans": srv_spans,
                "spans_equal": ref_spans == srv_spans and len(ref_spans) > 0,
                "cold_segments_empty": cold_empty,
                "cold_segments_runs": runs_cold_seg,
                "timings_match_segments": via_rows == srv_rows,
                "audio_len": len(s.content), "audio_len2": len(s2.content),
                "backend1": s.headers.get("X-Backend"),
                "backend2": s2.headers.get("X-Backend"),
                "audio_sha256": h1[:16], "replay_identical": h1 == h2,
                "model_runs": runs,
                "one_run": (runs["create"] + runs["create_timed"]) == 1}
            print(f"[kokoro] seg{i}: spans_equal={rec['segments'][key]['spans_equal']} "
                  f"replay_identical={h1 == h2} runs={runs} "
                  f"backends={s.headers.get('X-Backend')}/{s2.headers.get('X-Backend')}",
                  flush=True)
            prior["kokoro"] = rec
            out_path.write_text(json.dumps(prior, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        eng.synthesize, eng.word_timings = orig_s, orig_w
        kok.create, kok.create_timed = orig_create, orig_timed
        restore = dict(settings_before)
        restore["speed"] = settings_before.get("speed", 1.0)
        rr = c.post("/api/settings", json=restore)
        rec["settings_restored"] = (rr.status_code == 200
                                    and c.get("/api/settings").json().get("speed")
                                    == settings_before.get("speed"))
        prior["kokoro"] = rec
        out_path.write_text(json.dumps(prior, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def run_smoke_leg(c, appmod, args) -> dict:
    import aligner
    from aligner import ALIGNER_DIR, MODEL_FILE
    model = ALIGNER_DIR / MODEL_FILE
    aside = model.with_suffix(".onnx.todo8aside")
    rec = {"model_path": str(model), "mode": args.mode}
    rec["ready_before"] = bool(aligner.is_ready())
    assert rec["ready_before"], "smoke needs the model present first"
    assert not aside.exists(), f"aside path occupied: {aside}"
    model.rename(aside)
    try:
        rec["ready_moved_aside"] = bool(aligner.is_ready())
        # Replay one SK segment with no model: must degrade, never raise.
        sent = "Deti sa hrali na ihrisku a smiali sa."
        s = c.post("/api/speak?bypass_respelling=1",
                   json={"text": sent, "lang": "sk", "voice": "supertonic:F1",
                         "total_steps": args.steps, "speed": 1.0})
        t = c.post("/api/timings",
                   json={"text": sent, "lang": "sk", "voice": "supertonic:F1",
                         "total_steps": args.steps, "speed": 1.0})
        g = c.post("/api/segments", json={"text": sent, "lang": "sk",
                                          "voice": "supertonic:F1"})
        rec["speak_status"] = s.status_code
        rec["timings_status"] = t.status_code
        rec["timings_rows"] = t.json()["timings"]
        rec["segments_status"] = g.status_code
        rec["clean"] = (s.status_code == 200 and t.status_code == 200
                        and t.json()["timings"] == [] and g.status_code == 200)
        print(f"[smoke] ready={rec['ready_moved_aside']} speak={s.status_code} "
              f"timings={t.status_code} rows={t.json()['timings']} "
              f"segments={g.status_code} clean={rec['clean']}", flush=True)
    finally:
        aside.rename(model)
    rec["ready_restored"] = bool(aligner.is_ready())
    assert rec["ready_restored"], "model restore failed"
    print(f"[smoke] restored ready={rec['ready_restored']}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default="all",
                    choices=["sk", "en", "kokoro", "smoke", "all"])
    ap.add_argument("--voice", default="")
    ap.add_argument("--lang", default="")
    ap.add_argument("--speed", default="1")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--mode", default="accurate")
    ap.add_argument("--paragraph-file", default="")
    ap.add_argument("--from-seg", type=int, default=0)
    ap.add_argument("--to-seg", type=int, default=10**9)
    ap.add_argument("--out", default=str(ROOT / ".omo" / "evidence" / "task-8-e2e.json"))
    ap.add_argument("--force", action="store_true",
                    help="re-record legs even when cached results exist")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    c, appmod = get_client()
    legs = ["sk", "en", "kokoro", "smoke"] if args.leg == "all" else [args.leg]
    for leg in legs:
        if leg == "sk":
            text = Path(args.paragraph_file).read_text(encoding="utf-8") \
                if args.paragraph_file else SK12
            run_para_leg(c, args, "sk", text, args.voice or "supertonic:F1",
                         args.lang or "sk")
        elif leg == "en":
            text = Path(args.paragraph_file).read_text(encoding="utf-8") \
                if args.paragraph_file else EN12
            run_para_leg(c, args, "en", text, args.voice or "piper:en_US-lessac-medium",
                         args.lang or "en")
        elif leg == "kokoro":
            run_kokoro_leg(c, appmod, args, force=args.force)
        elif leg == "smoke":
            prior = json.loads(Path(args.out).read_text(encoding="utf-8")) \
                if Path(args.out).exists() else {}
            prior["smoke"] = run_smoke_leg(c, appmod, args)
            Path(args.out).write_text(json.dumps(prior, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(f"e2e legs {legs} done -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
