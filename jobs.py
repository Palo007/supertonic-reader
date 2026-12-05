"""Long-text batch jobs.

Splits a big text into segments, speaks them one by one in a worker thread,
and writes one small MP3 part per segment. Parts are joined into a single MP3
at the end. Because each part is a file on disk, a job that stops halfway can
be resumed — finished parts are simply skipped.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from normalize import ends_sentence

#: The ffmpeg both fallbacks below run. Resolved the same way `app._FFMPEG` is
#: — bundled copy first, then PATH — but worked out here rather than imported,
#: because this module must never import `app`. It used to be the bare string
#: "ffmpeg", which the packaged build has no PATH entry for: the MP3 fallback
#: would then report "ffmpeg not found" on a machine that ships its own.
def _resolve_ffmpeg() -> str:
    import shutil
    bundled = Path(__file__).resolve().with_name("bin") / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    # The copy the app can now fetch for itself, before PATH - a PATH copy
    # that will not start is exactly why one was downloaded. `ffmpeg_setup`
    # imports `downloads` and nothing else, so this module still never
    # reaches `app`.
    try:
        import ffmpeg_setup
        fetched = ffmpeg_setup.installed()
        if fetched is not None:
            return str(fetched)
    except Exception:
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


#: Resolved at import for every older caller, but the two subprocess sites
#: below ask again: ffmpeg can arrive WHILE the app runs now, and a module
#: global settled at startup would keep reporting "not found" until a restart.
FFMPEG = _resolve_ffmpeg()

#: Fallback only. The real rate comes from the job's voice via
#: `JobManager._sample_rate`; this is what a manager built without a
#: `rate_for` hook uses, and what the one-off MP3 probe below writes at.
SAMPLE_RATE = 44100
MAX_SEGMENT_CHARS = 1500      # one part of the job
HARD_SENTENCE_LIMIT = 1500    # a single paragraph longer than this gets cut up

JOBS_DIR = Path(__file__).parent / "jobs"
JOBS_DIR.mkdir(exist_ok=True)

# Single source of truth for MP3 write capability (consumed read-only by
# app.py and by the Todo 5 fallback via `jobs.MP3_AVAILABLE is False`).
# None = not probed yet; probed lazily once in JobManager.__init__.
MP3_AVAILABLE: bool | None = None


def _probe_mp3() -> bool:
    """Probe libsndfile MP3 write support once; True when usable."""
    global MP3_AVAILABLE
    if MP3_AVAILABLE is not None:
        return MP3_AVAILABLE
    log = logging.getLogger(__name__)
    try:
        subtypes = sf.available_subtypes("MP3")
    except Exception as exc:
        MP3_AVAILABLE = False
        log.warning(
            "MP3 unavailable: could not query libsndfile subtypes (%s). "
            "Install a libsndfile build with the MPEG_LAYER_III encoder "
            "or use WAV fallback output.", exc)
        return MP3_AVAILABLE
    if "MPEG_LAYER_III" not in subtypes:
        MP3_AVAILABLE = False
        log.warning(
            "MP3 unavailable: libsndfile has no MPEG_LAYER_III subtype "
            "(available: %s). Install a libsndfile build with MP3 encoder "
            "support or use WAV fallback output.", sorted(subtypes))
        return MP3_AVAILABLE
    tmp = JOBS_DIR / ".mp3_probe_tmp.mp3"
    try:
        with sf.SoundFile(str(tmp), mode="w", samplerate=SAMPLE_RATE,
                          channels=1, format="MP3",
                          subtype="MPEG_LAYER_III") as f:
            f.write(np.zeros(64, dtype="float32"))
        MP3_AVAILABLE = True
    except Exception as exc:
        MP3_AVAILABLE = False
        log.warning(
            "MP3 unavailable: libsndfile MP3 write probe failed (%s). "
            "Install a libsndfile build with the MPEG_LAYER_III encoder "
            "or use WAV fallback output.", exc)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return MP3_AVAILABLE


# --------------------------------------------------------------------------
# write-failure enrichment (Todo 4; Todo 7 reuses/extends - keep signature)
# --------------------------------------------------------------------------

def _enrich_exc(exc: BaseException, part_idx: int) -> str:
    """Map a part-write exception to an actionable, prefixed message.

    Prefixes are load-bearing: `_run_forever` keeps any `job.error` that
    starts with "Disk full", "Permission" or "MP3 encoder" and only fills
    in `TypeName: message` otherwise.
    """
    import errno as _errno

    msg = str(exc)
    low = msg.lower()
    name = type(exc).__name__
    base = f"{name}: {msg}" if msg else name
    err = getattr(exc, "errno", None)
    winerror = getattr(exc, "winerror", None)
    if err == _errno.ENOSPC or "no space left" in low or low.startswith("disk full"):
        return (f"Disk full writing part {part_idx}: {base} - "
                f"free disk space and resume the job.")
    if (err == _errno.EACCES or winerror == 32 or "permission denied" in low
            or "winerror 32" in low):
        return (f"Permission denied writing part {part_idx}: {base} - the file "
                f"may be locked (antivirus/sharing violation); exclude the "
                f"jobs dir and resume the job.")
    if ("mpeg_layer_iii" in low or "mp3 encoder" in low
            or "missing encoder" in low or "no encoder" in low):
        return (f"MP3 encoder unavailable writing part {part_idx}: {base} - "
                f"install a libsndfile build with MP3 support.")
    if "system error" in low:
        return (f"Permission denied writing part {part_idx} (libsndfile system "
                f"error): {base} - the temp file may be locked (antivirus) or "
                f"the name unsupported; exclude the jobs dir and resume the job.")
    return f"{name} writing part {part_idx}: {msg}" if msg else f"{name} writing part {part_idx}"


# --------------------------------------------------------------------------
# text splitting
# --------------------------------------------------------------------------

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str) -> list[str]:
    """Cut `text` at real sentence ends only.

    Every `.` before a space used to end a sentence, which cut `napr. takto`
    and `3. osoba` in half and put a chunk boundary inside a date. The
    language facts that decide it live in `normalize.ends_sentence`.
    """
    parts: list[str] = []
    start = 0
    for m in _SENTENCE_BREAK_RE.finditer(text):
        if not ends_sentence(text, m.start()):
            continue
        piece = text[start:m.start()].strip()
        if piece:
            parts.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


_CLAUSE_ENDS = ",;:–—"


def _cut_point(s: str, max_chars: int) -> int:
    """Where to cut `s` so the first piece is at most `max_chars` long.

    Prefers the last clause boundary (`,` `;` `:` `–` `—` followed by a space)
    inside the budget and cuts AFTER the punctuation, so it stays with the
    piece it belongs to and the TTS keeps a natural intonation. A boundary in
    the first third of the budget would leave a tiny fragment (below
    PLAY_SEGMENT_MIN for the player), so a plain word boundary wins there.
    If no space exists in range at all, cut at `max_chars` as a last resort.
    """
    boundary = -1
    for i in range(min(len(s), max_chars) - 1, 0, -1):
        if s[i] in _CLAUSE_ENDS and i + 1 < len(s) and s[i + 1] == " ":
            boundary = i
            break
    if boundary >= max_chars // 3:
        return boundary + 1
    space = s.rfind(" ", 0, max_chars)
    if space > 0:
        return space
    return min(max_chars, len(s))


def split_segments(text: str, max_chars: int = MAX_SEGMENT_CHARS) -> list[str]:
    """Group paragraphs into segments of at most `max_chars` characters.

    Paragraph breaks are kept, so a segment never starts mid-thought unless a
    single paragraph is itself too long — then it is cut on sentence ends.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    segments: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            segments.append(current.strip())
        current = ""

    for para in paragraphs:
        if len(para) > HARD_SENTENCE_LIMIT:
            flush()
            chunk = ""
            for sentence in split_sentences(para):
                if len(sentence) > max_chars:          # one giant sentence
                    if chunk:
                        segments.append(chunk.strip())
                        chunk = ""
                    while len(sentence) > max_chars:
                        cut = _cut_point(sentence, max_chars)
                        segments.append(sentence[:cut].strip())
                        sentence = sentence[cut:].strip()
                    if sentence:
                        chunk = sentence
                elif len(chunk) + len(sentence) + 1 > max_chars:
                    segments.append(chunk.strip())
                    chunk = sentence
                else:
                    chunk = f"{chunk} {sentence}".strip()
            if chunk:
                segments.append(chunk.strip())
        elif len(current) + len(para) + 2 > max_chars:
            flush()
            current = para
        else:
            current = f"{current}\n\n{para}".strip()

    flush()
    return [s for s in segments if s]


# --------------------------------------------------------------------------
# job state
# --------------------------------------------------------------------------

@dataclass
class Job:
    id: str
    name: str
    lang: str
    voice: str
    total_steps: int
    speed: float
    segments: list[str]
    status: str = "queued"          # queued|running|done|error|cancelled|paused
    done: int = 0
    audio_seconds: float = 0.0
    synth_seconds: float = 0.0
    error: str = ""
    created: float = field(default_factory=time.time)
    # segments were already respelled when the job was made, so a resume
    # keeps the spelling the parts on disk were spoken with
    use_respelling: bool = True
    detected_lang: str | None = None
    raw_text: str = ""
    model: str = ""
    model_version: str = ""

    @property
    def dir(self) -> Path:
        return JOBS_DIR / self.id

    @property
    def parts_dir(self) -> Path:
        return self.dir / "parts"

    @property
    def output(self) -> Path:
        return self.dir / "output.mp3"

    def part_path(self, i: int) -> Path:
        return self.parts_dir / f"{i:05d}.mp3"

    def meta(self) -> dict:
        total = len(self.segments)
        remaining = total - self.done
        per = (self.synth_seconds / self.done) if self.done else 0.0
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "done": self.done,
            "total": total,
            "percent": round(100 * self.done / total, 1) if total else 0.0,
            "chars": sum(len(s) for s in self.segments),
            "audio_seconds": round(self.audio_seconds, 1),
            "synth_seconds": round(self.synth_seconds, 1),
            "eta_seconds": round(per * remaining, 1) if self.done else None,
            "lang": self.lang,
            "voice": self.voice,
            "total_steps": self.total_steps,
            "speed": self.speed,
            "use_respelling": self.use_respelling,
            "detected_lang": self.detected_lang,
            "error": self.error,
            "created": self.created,
            "has_output": self.output.exists(),
            "output_mb": round(self.output.stat().st_size / 1e6, 1) if self.output.exists() else None,
            "has_source": (self.dir / "source.txt").exists(),
            "model": self.model,
            "model_version": self.model_version,
        }

    def save(self, force_segments: bool = False) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.__dict__.items() if k not in ("segments", "raw_text")}
        # .tmp + replace, same as the part/output writes below: a crash
        # mid-write must never leave a job.json that json.loads chokes on
        # and Job.load() silently drops.
        job_file = self.dir / "job.json"
        tmp = Path(str(job_file) + ".tmp")
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        tmp.replace(job_file)
        seg_file = self.dir / "segments.json"
        if force_segments or not seg_file.exists():
            seg_tmp = Path(str(seg_file) + ".tmp")
            seg_tmp.write_text(json.dumps(self.segments), encoding="utf-8")
            seg_tmp.replace(seg_file)
        src_file = self.dir / "source.txt"
        if self.raw_text and not src_file.exists():
            src_file.write_text(self.raw_text, encoding="utf-8")

    @classmethod
    def load(cls, job_dir: Path) -> Optional["Job"]:
        try:
            state = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
            segments = json.loads((job_dir / "segments.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        state["segments"] = segments
        state.pop("dir", None)
        src_file = job_dir / "source.txt"
        if src_file.exists():
            try:
                state["raw_text"] = src_file.read_text(encoding="utf-8")
            except OSError:
                pass
        job = cls(**state)
        if job.status in ("running", "pausing"):   # server died mid-job
            job.status = "paused"
        return job


def _part_ok(p: Path) -> bool:
    """A finished part. A zero-byte leftover from a failed write is not one."""
    try:
        return p.exists() and p.stat().st_size > 0
    except OSError:
        return False


# How long a standing-down lane waits before it looks at the gate again.
# Short enough that the lane restarts promptly once the gate reopens, long
# enough that standing down costs nothing.
LANE_RECHECK = 1.0


class _Lanes:
    """Shared bookkeeping for the one or two engine lanes of a single job.

    Segments are claimed from one list, so no index is ever done twice and
    the lanes need no fixed split. Parts are written per index and joined in
    index order afterwards, so finishing out of order is safe.

    `lock` guards this object *and* every write to the job: `job.save()` is a
    whole-file write, and two lanes calling it at once would interleave.
    """

    def __init__(self, todo):
        self.todo = list(todo)
        self.lock = threading.Lock()
        self.error: BaseException | None = None
        self.paused = False
        self.stop = threading.Event()

    def claim(self) -> int | None:
        """Take the next segment, or None when there is nothing left to do."""
        with self.lock:
            if self.error is not None or self.paused or not self.todo:
                return None
            return self.todo.pop(0)

    def remaining(self) -> int:
        with self.lock:
            return len(self.todo)

    def fail(self, exc: BaseException) -> None:
        with self.lock:
            if self.error is None:     # first failure wins; it is the real one
                self.error = exc

    def pause(self) -> None:
        with self.lock:
            self.paused = True

    #: Why the engine paused the job (a cloud day limit), or "".
    hold: str = ""

    def hold_with(self, reason: str) -> None:
        with self.lock:
            self.paused = True
            if not self.hold:
                self.hold = reason or "paused by the engine"


# --------------------------------------------------------------------------
# manager
# --------------------------------------------------------------------------

class JobManager:
    """Runs one job at a time, across one or two engines.

    A single ONNX session is not safe for parallel use, but two sessions on
    two different backends are independent. So a job may run two segments at
    once - one per engine - when the caller supplies a second synth callback.

    `synth_cpu` is that second lane. `cpu_lane_open` is its gate: it is asked
    before every segment, and a False answer makes the lane stand down and
    leave that engine free for something more urgent. Both default to None,
    which is exactly the old single-lane behaviour.
    """

    def __init__(self, synth: Callable[..., tuple[np.ndarray, float]],
                 synth_cpu: Callable[..., tuple[np.ndarray, float]] | None = None,
                 cpu_lane_open: Callable[[], bool] | None = None,
                 rate_for: Callable[[str], int] | None = None,
                 one_lane_for: Callable[[str], bool] | None = None):
        _probe_mp3()  # lazy once; guard inside skips re-probe + log spam
        self._synth = synth
        self._synth_cpu = synth_cpu
        # True for a voice whose engine must get one request at a time
        # (Gemini: 3 requests a minute), so no second lane is started.
        self._one_lane_for = one_lane_for
        self._cpu_lane_open = cpu_lane_open
        self._rate_for = rate_for
        self._jobs: dict[str, Job] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._cancel: set[str] = set()
        self._lock = threading.Lock()
        self._load_existing()
        self._worker = threading.Thread(target=self._run_forever, daemon=True)
        self._worker.start()

    # ---- public ----------------------------------------------------------

    def create(self, text: str, name: str, lang: str, voice: str,
               total_steps: int, speed: float,
               use_respelling: bool = True, detected_lang: str | None = None,
               raw_text: str = "", model: str = "", model_version: str = "",
               max_chars: int = MAX_SEGMENT_CHARS) -> Job:
        # `text` arrives already respelled - the caller does it once, before
        # the split, so no segment boundary can cut a word in half.
        # `max_chars` is per engine: a Gemini request is costly, so its parts
        # are ~7000 characters instead of 1500.
        segments = split_segments(text, max_chars=max_chars)
        if not segments:
            raise ValueError("no usable text found")
        job = Job(
            id=uuid.uuid4().hex[:12], name=name, lang=lang, voice=voice,
            total_steps=total_steps, speed=speed, segments=segments,
            use_respelling=use_respelling, detected_lang=detected_lang,
            raw_text=raw_text, model=model, model_version=model_version,
        )
        job.parts_dir.mkdir(parents=True, exist_ok=True)
        (job.dir / "input.txt").write_text(text, encoding="utf-8")
        job.save()
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put(job.id)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def rerender(self, job_id: str, index: int, text: str | None = None) -> Job:
        """Re-synthesize one segment of a finished/paused/errored job.

        Raises KeyError for an unknown job (route maps to 404), RuntimeError
        when the job's status will not allow it (409), and IndexError for an
        out-of-range segment index (400).
        """
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status not in ("done", "error", "paused"):
            raise RuntimeError(f"job is {job.status}; cannot rerender now")
        if not (0 <= index < len(job.segments)):
            raise IndexError(f"segment index {index} out of range")

        if text is not None:
            job.segments[index] = text
            job.save(force_segments=True)

        part = job.part_path(index)
        try:
            if part.exists():
                job.audio_seconds = max(0.0, job.audio_seconds - sf.info(part).duration)
        except Exception:
            pass
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        job.done = max(0, job.done - 1)

        self._do_segment(job, _Lanes([index]), index, job.segments[index], self._synth)
        self._join_parts(job)

        job.error = ""
        if job.done == len(job.segments):
            job.status = "done"
        job.save()
        return job

    def list(self) -> list[dict]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [j.meta() for j in sorted(jobs, key=lambda j: j.created, reverse=True)]

    def resume(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status == "done":
            return False
        # The worker only notices a pause between segments. If it has not got
        # there yet, dropping the flag simply lets it carry on.
        if job.id in self._cancel and job.status in ("running", "pausing"):
            self._cancel.discard(job_id)
            job.status = "running"
            job.error = ""
            job.save()
            return True
        if job.status in ("running", "queued"):
            return False
        self._cancel.discard(job_id)
        job.status = "queued"
        job.error = ""
        job.save()
        self._queue.put(job_id)
        return True

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status not in ("running", "queued"):
            return False
        self._cancel.add(job_id)
        # Say so straight away; the worker stops at the next segment boundary.
        job.status = "paused" if job.status == "queued" else "pausing"
        job.save()
        return True

    def delete(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job:
            return False
        self._cancel.add(job_id)
        with self._lock:
            self._jobs.pop(job_id, None)
        import shutil

        shutil.rmtree(job.dir, ignore_errors=True)
        return True

    # ---- internals -------------------------------------------------------

    def _load_existing(self) -> None:
        for d in JOBS_DIR.iterdir() if JOBS_DIR.exists() else []:
            if not d.is_dir():
                continue
            job = Job.load(d)
            if job:
                try:
                    self._reconcile_on_load(job)
                except Exception:
                    # The loader must never crash on one bad job dir.
                    logging.getLogger(__name__).exception(
                        "reconcile failed for %s; keeping as loaded", job.id)
                self._jobs[job.id] = job

    def _reconcile_on_load(self, job: Job) -> None:
        """Task 10 migration: recompute done, reset drift, quarantine stale temps.

        Startup-only reconcile for jobs left behind by older builds (the
        `.part`-era crashes): recomputes `job.done` from the parts on disk
        (`exists() and st_size > 0`, mirroring `_process`'s `_ok`, so a
        0-byte `00000.mp3` never counts), resets drifted
        `audio_seconds`/`synth_seconds` only when the recomputed done is 0
        with no part 0 on disk, and MOVES (never deletes) stale
        `*.part` / `*.tmp` / `output.building.mp3` leftovers into
        `parts/.quarantine/<name>.<time_ns>.quarantined`.

        A job with a real `output.mp3` (exists + size > 0) is returned
        byte-untouched: status/done/audio stay as-is and nothing moves.
        Valid `*.mp3` parts never match the quarantine globs. Idempotent:
        the quarantine dir itself is never scanned, so a second load finds
        nothing to move.
        """
        log = logging.getLogger(__name__)

        def _ok(p: Path) -> bool:
            try:
                return p.exists() and p.stat().st_size > 0
            except OSError:
                return False

        # has_output guard FIRST: done jobs are never rewritten or moved.
        try:
            has_output = job.output.exists() and job.output.stat().st_size > 0
        except OSError:
            has_output = False
        if has_output:
            return

        recomputed = sum(
            1 for i in range(len(job.segments)) if _ok(job.part_path(i)))
        changed = False
        if recomputed != job.done:
            log.info("reconcile %s: done %d -> %d from parts on disk",
                     job.id, job.done, recomputed)
            job.done = recomputed
            changed = True
        if recomputed == 0 and not job.part_path(0).exists():
            if job.audio_seconds != 0 or job.synth_seconds != 0:
                log.info("reconcile %s: resetting drifted seconds "
                         "(audio=%s synth=%s)", job.id,
                         job.audio_seconds, job.synth_seconds)
                job.audio_seconds = 0.0
                job.synth_seconds = 0.0
                changed = True

        # Quarantine = MOVE via Path.replace into parts/.quarantine/ with a
        # time_ns() suffix (no follow-up unlink; the move IS the quarantine).
        candidates: list[Path] = []
        try:
            entries = list(job.parts_dir.iterdir()) if job.parts_dir.exists() else []
        except OSError:
            entries = []
        for p in entries:
            if p.is_dir():
                continue  # excludes parts/.quarantine/** from the scan
            if p.name.endswith(".part") or p.name.endswith(".tmp"):
                candidates.append(p)
        building = job.dir / "output.building.mp3"
        try:
            if building.exists():
                candidates.append(building)
        except OSError:
            pass
        moved = 0
        for src in candidates:
            qdir = job.parts_dir / ".quarantine"
            try:
                qdir.mkdir(parents=True, exist_ok=True)
                dest = qdir / f"{src.name}.{time.time_ns()}.quarantined"
                src.replace(dest)
                moved += 1
            except OSError:
                log.warning("reconcile %s: could not quarantine %s",
                            job.id, src, exc_info=True)
        if moved:
            log.info("reconcile %s: quarantined %d stale temp(s)", job.id, moved)
        if changed:
            try:
                job.save()
            except OSError:
                log.warning("reconcile %s: could not save reconciled state",
                            job.id, exc_info=True)

    def _run_forever(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self.get(job_id)
            if job is None or job_id in self._cancel:
                self._cancel.discard(job_id)
                continue
            try:
                self._process(job)
            except Exception as exc:                      # keep the worker alive
                job.status = "error"
                if not (job.error or "").startswith(
                        ("Disk full", "Permission", "MP3 encoder")):
                    job.error = f"{type(exc).__name__}: {exc}"
                job.save()

    def _sample_rate(self, job: Job) -> int:
        """The rate this job's voice actually speaks at.

        A job is one voice, so it is one rate - which is why this is asked per
        job and not per segment. It matters from roadmap item 8 onward: Piper
        speaks at 22050 and Supertonic at 44100, and writing one at the
        other's rate is the classic chipmunk bug. `rate_for` is injected the
        same way `synth` is, so this module still never imports `app`.
        """
        if self._rate_for is None:
            return SAMPLE_RATE
        try:
            return int(self._rate_for(job.voice)) or SAMPLE_RATE
        except Exception:
            return SAMPLE_RATE      # a bad voice is the synth call's problem

    def _process(self, job: Job) -> None:
        job.status = "running"
        job.error = ""
        job.parts_dir.mkdir(parents=True, exist_ok=True)

        # Recount from disk so a resumed job reports honestly, and take the
        # same answer as the work list: a part already on disk is not redone.
        job.done = sum(1 for i in range(len(job.segments))
                       if _part_ok(job.part_path(i)))
        job.save()

        lanes = _Lanes([i for i in range(len(job.segments))
                        if not _part_ok(job.part_path(i))])

        # The second lane only earns its thread if there is more than one
        # segment left for the two lanes to share.
        helper: threading.Thread | None = None
        one_lane = False
        if self._one_lane_for is not None:
            try:
                one_lane = bool(self._one_lane_for(job.voice))
            except Exception:
                one_lane = False
        if self._synth_cpu is not None and lanes.remaining() > 1 and not one_lane:
            helper = threading.Thread(
                target=self._run_lane, args=(job, lanes, self._synth_cpu, True),
                daemon=True, name="job-cpu-" + job.id,
            )
            helper.start()

        self._run_lane(job, lanes, self._synth, False)   # this thread is lane one
        if helper is not None:
            lanes.stop.set()            # wake a lane that is standing down
            helper.join()

        if lanes.error is not None:
            raise lanes.error       # _run_forever turns this into status "error"
        if lanes.hold:
            # The engine asked for a pause (a cloud day limit): keep the
            # parts, say why, and wait for the user's Resume.
            self._cancel.discard(job.id)
            job.status = "paused"
            job.error = lanes.hold
            job.save()
            return
        if lanes.paused:
            # A lane can still be mid-`helper.join()` here after resume() has
            # already discarded the cancel flag and put the job back to
            # "running" - `lanes.paused` was latched before that happened and
            # says nothing about whether the pause still stands. `_cancel` is
            # what resume() actually clears, so it is the one thing left to
            # ask: still in it means the pause was never rescinded; missing
            # means a resume raced this finalisation and must win, or the job
            # is left "paused" with nothing queued to run it again.
            if job.id in self._cancel:
                self._cancel.discard(job.id)
                job.status = "paused"
                job.save()
                return
            job.status = "queued"
            job.error = ""
            job.save()
            self._queue.put(job.id)
            return

        self._join_parts(job)
        job.status = "done"
        job.save()

    def _run_lane(self, job: Job, lanes: _Lanes,
                  synth: Callable[..., tuple[np.ndarray, float]],
                  gated: bool) -> None:
        """Take segments one at a time until there are none left.

        A `gated` lane asks `cpu_lane_open()` first. A no means something more
        urgent wants that engine, so the lane waits instead of starting a
        segment - an ONNX call cannot be handed back once it is running, so
        not starting one is the only way to yield.
        """
        while not lanes.stop.is_set():
            if job.id in self._cancel:
                lanes.pause()
                lanes.stop.set()
                return

            if gated and self._cpu_lane_open is not None and not self._cpu_lane_open():
                if lanes.remaining() == 0:
                    return
                lanes.stop.wait(LANE_RECHECK)
                continue

            i = lanes.claim()
            if i is None:
                lanes.stop.set()        # nothing left: release the other lane too
                return

            try:
                self._do_segment(job, lanes, i, job.segments[i], synth)
            except BaseException as exc:      # noqa: BLE001 - reraised in _process
                if getattr(exc, "pause_job", False):
                    lanes.hold_with(str(exc))
                    lanes.stop.set()
                    return
                lanes.fail(exc)
                lanes.stop.set()
                return

    def _do_segment(self, job: Job, lanes: _Lanes, i: int, segment: str,
                    synth: Callable[..., tuple[np.ndarray, float]]) -> None:
        """Synthesize one segment and write its part file.

        The synthesis and the file write stay outside `lanes.lock` - that is
        the whole point of having two lanes. Only the shared counters and
        `job.save()` are serialized.
        """
        part = job.part_path(i)
        t0 = time.time()
        wav, seconds = synth(
            segment, voice=job.voice, lang=job.lang,
            total_steps=job.total_steps, speed=job.speed,
        )
        # Wall time counts even if the write below fails (worker cost),
        # so synth_seconds may exceed audio_seconds on failed writes.
        with lanes.lock:
            job.synth_seconds += time.time() - t0

        rate = self._sample_rate(job)
        audio = np.asarray(wav).squeeze()
        if audio.size == 0:          # segment was only emoji or symbols
            audio = np.zeros(int(rate * 0.2), dtype="float32")

        tmp = Path(str(part) + ".tmp")
        try:
            part.with_suffix(".part").unlink(missing_ok=True)
        except OSError:
            pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            if MP3_AVAILABLE is False:
                # Todo 5 fallback (Q2=A): libsndfile cannot write MP3 on
                # this host, so stage WAV bytes next to the part and
                # transcode with the same `ffmpeg` binary the app.py
                # `_faster` atempo path uses. The final part stays
                # `*.mp3` - never a `.wav` at `part_path` - and no ffmpeg
                # is needed when MP3_AVAILABLE is true (sf path below).
                import subprocess

                wtmp = part.with_name(part.stem + ".wav.tmp")
                try:
                    wtmp.unlink(missing_ok=True)
                except OSError:
                    pass
                try:
                    sf.write(wtmp, audio, rate,
                             format="WAV", subtype="PCM_16")
                    try:
                        subprocess.run(
                            [_resolve_ffmpeg(), "-y", "-i", str(wtmp),
                             "-c:a", "libmp3lame", "-q:a", "2",
                             str(part)],
                            check=True,
                            creationflags=getattr(
                                subprocess, "CREATE_NO_WINDOW",
                                0x08000000),  # CREATE_NO_WINDOW on Windows
                        )
                    except OSError as exc:
                        raise Exception(
                            "MP3 encoder unavailable and ffmpeg not found"
                        ) from exc
                finally:
                    try:
                        wtmp.unlink(missing_ok=True)
                    except OSError:
                        pass
            else:
                sf.write(tmp, audio, rate,
                         format="MP3", subtype="MPEG_LAYER_III")
                tmp.replace(part)                # only now does it count as done
            assert part.exists() and part.stat().st_size > 0
            with lanes.lock:
                job.audio_seconds += seconds
                job.done += 1
                job.save()
        except Exception as exc:
            # Server-side only: full traceback + type + tmp path stay in
            # the logs; `job.error` below stays a concise single line
            # for the UI (static/index.html renders it raw).
            logging.getLogger(__name__).exception(
                "write failed: part %d (%s): %s: %s",
                i, tmp, type(exc).__name__, exc,
            )
            with lanes.lock:
                job.error = _enrich_exc(exc, i)
                job.save()
            raise

    def _join_parts(self, job: Job) -> None:
        """Decode each part and write one fresh MP3.

        Gluing the part files byte-for-byte looks like it works, but every part
        carries its own length header, so players report only the first part's
        duration and seeking breaks. Re-encoding once gives a correct file and
        still needs no extra disk beyond the output itself.
        """
        tmp = job.dir / "output.building.mp3"
        if MP3_AVAILABLE is False:
            # Todo 5 fallback: sf cannot emit MP3 on this host either, so
            # concat the MP3 parts with ffmpeg (`-c copy`, no re-encode)
            # into the same tmp name. No per-part format detection - parts
            # are always `*.mp3` from `_process` on either path.
            import subprocess

            lst = job.dir / "concat.list.txt"
            try:
                with open(lst, "w", encoding="utf-8") as f:
                    for i in range(len(job.segments)):
                        part = job.part_path(i)
                        if part.exists():
                            f.write(f"file '{part.resolve().as_posix()}'\n")
                try:
                    subprocess.run(
                        [_resolve_ffmpeg(), "-y", "-f", "concat", "-safe", "0",
                         "-i", str(lst), "-c", "copy", str(tmp)],
                        check=True,
                        creationflags=getattr(
                            subprocess, "CREATE_NO_WINDOW",
                            0x08000000),  # CREATE_NO_WINDOW on Windows
                    )
                except OSError as exc:
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise Exception(
                        "MP3 encoder unavailable and ffmpeg not found"
                    ) from exc
            finally:
                try:
                    lst.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                tmp.replace(job.output)
                assert job.output.exists() and job.output.stat().st_size > 0
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            return
        log = logging.getLogger(__name__)
        try:
            with sf.SoundFile(tmp, mode="w", samplerate=self._sample_rate(job),
                              channels=1,
                              format="MP3", subtype="MPEG_LAYER_III") as out:
                for i in range(len(job.segments)):
                    part = job.part_path(i)
                    if not part.exists():
                        continue
                    try:
                        with sf.SoundFile(part) as src:
                            while True:
                                block = src.read(1 << 16, dtype="float32")
                                if not len(block):
                                    break
                                out.write(block)
                    except sf.LibsndfileError as exc:
                        # A corrupt part may open fine then fail on read, so
                        # BOTH open and the read loop live in this same try.
                        # Never skip silently: a skip would produce a
                        # wrong-duration output.mp3 presented as done.
                        log.exception("join failed: part %d corrupt (%s)", i, part)
                        job.error = f"part {i} corrupt: {exc}"
                        job.save()
                        job.status = "error"
                        job.save()
                        raise
            tmp.replace(job.output)
            assert job.output.exists() and job.output.stat().st_size > 0
        except sf.LibsndfileError as exc:
            # The `with out:` block has closed by now, so the half-written
            # tmp can go (WinError-32-safe) instead of confusing next resume.
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            # Keep the user-visible message intact through `_run_forever`'s
            # overwrite (it only preserves Disk full/Permission/MP3 prefixes).
            err = job.error
            if "corrupt" not in err:
                err = f"part corrupt: {exc}"
                job.error = err
                try:
                    job.save()
                except OSError:
                    pass
            raise RuntimeError(err) from exc
