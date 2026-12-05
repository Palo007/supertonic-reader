"""Local LLM summarizer — llama.cpp in a subprocess, no Ollama, no network.

The third AI lane, beside `summarize_nim.py` (NVIDIA) and `summarize_google.py`
(Gemini). Those two send the user's text to somebody else's server. This one
does not leave the machine, and it keeps working with `SUPERTONIC_OFFLINE=1`
set — the only summarizer here that both writes real prose and never uploads.

Two files make it work, and the app fetches both through `downloads.py` (item
13: resumable, sha256-pinned, disk-space checked, offline-aware):

    llama-server.exe + DLLs   17.6 MB zip, 44.6 MB unpacked   MIT
    Qwen3.8-4B-Q4_K_M.gguf    2654.5 MB                       Apache-2.0

Both licences are permissive, so unlike the Blizzard-2013 Piper voice this pair
is redistributable.

Three decisions are measured, not guessed. Evidence is in
`docs/local-summarization-investigation.md`:

- **The 4B is the floor, not a luxury.** A 1.7B model summarizing a real Slovak
  news article stated its central fact backwards in 11 runs of 12 — it read
  "reading is below average, mathematics is above" and wrote "schools are
  failing at mathematics". Smaller models than this do not fail loudly; they
  fail fluently (§27).
- **`-np 1` halves startup.** The default four server slots split the KV cache
  four ways: 17.1 s to ready against 8.3 s with one. This app never issues two
  summaries at once (§28).
- **`--jinja` is required.** Without it the GGUF's own chat template is ignored,
  `enable_thinking` has nothing to act on, and the model spends the whole token
  budget reasoning out loud before writing a word (§28).

Pure module: no side effects on import. The server starts on the first real
call and never during a test collection. Every failure raises `LocalError` with
a message meant for the `/api/summarize` warning field.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from downloads import CACHE_ROOT, Asset, fetch, offline
from summarize import _truncate

#: The build the app ships pinned. It is a *baseline*, not a ceiling:
#: `update_llama()` moves past it and `installed_build()` reports what is
#: really on disk, so an update survives a restart without editing code.
LLAMA_BUILD = "b10909"
_LLAMA_REPO = "ggml-org/llama.cpp"
#: CPU-only x64 on purpose. The Vega iGPU measured *slower* than this CPU for
#: LLM decode (6.5 against 7.9 t/s) while also contending with the DirectML
#: TTS session, so a GPU build would cost speed twice over.
_LLAMA_FLAVOUR = "bin-win-cpu-x64"
_LLAMA_SHA = "4d4e3341d94f729d343a8e67e4ab692032645122c99368b88e02868212e639a8"
_LLAMA_SIZE = 18423782
#: The day GitHub published the pinned build. A tag like `b10909` is a
#: designation, not a date, and the Voices screen has to name the age of the
#: runtime *offline* — so the one build that arrives without an update check
#: carries its date here. Every later build writes its own `build.json` at
#: unpack time. Bump this whenever LLAMA_BUILD is bumped.
_LLAMA_PUBLISHED = "2026-09-11"
#: GitHub is asked at most this often. Several llama.cpp builds ship per day,
#: but nobody needs to know within the minute.
_VERSION_TTL_S = 900.0

MODEL_NAME = "Qwen3.8-4B-Q4_K_M.gguf"
_MODEL_URL = ("https://huggingface.co/empero-ai/Qwen3.8-4B-Distill-GGUF/"
              f"resolve/main/{MODEL_NAME}")
#: Byte-identical to the blob Ollama stores for `qwen3.8-4b-distill`. That is
#: how the upstream source was confirmed rather than assumed — the model is not
#: in Ollama's public library at all, so it was pulled from HuggingFace first.
_MODEL_SHA = "dec96e8cf2e11b613bb46513dec485377f9ca5a351e71712ee0e244f287c6790"
_MODEL_SIZE = 2783446304

LLM_ROOT = CACHE_ROOT / "llm"

#: Point this at a GGUF that is already on disk — an Ollama blob, an LM Studio
#: download — and the 2.6 GB fetch is skipped entirely. The file is used
#: read-only, so sharing it with another tool is safe.
MODEL_ENV = "SUPERTONIC_LLM_MODEL"
PORT_ENV = "SUPERTONIC_LLM_PORT"

_DEFAULT_PORT = 8099
_CTX = 8192
_MAX_INPUT_CHARS = 30000
_MAX_TOKENS = 500
_TEMPERATURE = 0.3
_TIMEOUT_S = 300.0
_START_TIMEOUT_S = 120.0

#: Above this many characters the lex-rank pre-pass runs first. Prefill is the
#: dominant cost at 4B — 39 s of a 71 s answer on a 3970-character article —
#: and shrinking the input to 0.4 cut the first spoken sentence from 52 s to
#: 26 s with the article's key fact still intact (§27). Below the threshold the
#: pre-pass would only throw away context it costs nothing to keep.
#: A floor, not a guess: the smallest model this lane was measured with is
#: 2.65 GB, and anything under a gigabyte is a tokenizer, an adapter or a
#: truncated download. Named rather than inlined so a test can lower it and
#: not have to write a gigabyte of zeros to disk.
_MIN_MODEL_BYTES = 1 << 30

_PRE_PASS_CHARS = 2500
_PRE_PASS_RATIO = 0.4


class LocalError(RuntimeError):
    """The local model could not answer. The message says why."""


def _port() -> int:
    try:
        return int(os.environ.get(PORT_ENV, "") or _DEFAULT_PORT)
    except ValueError:
        return _DEFAULT_PORT


#: Set from the saved settings by the app before each use. The environment
#: variable still wins, so a developer can override a saved path for one run
#: without editing anybody's settings file.
_model_override: str = ""


def set_model_override(path: str | None) -> None:
    """Point the lane at a GGUF the user chose. "" returns to the managed copy."""
    global _model_override
    _model_override = (path or "").strip()


def model_path() -> Path:
    """Where the GGUF lives: environment, then the user's choice, then ours.

    A 2.7 GB file is worth not downloading twice, so an existing copy — an
    Ollama blob, an LM Studio download, a model on a second drive — is used
    where it already sits. It is only ever read, never written or moved, so
    sharing it with the tool that downloaded it stays safe.
    """
    env = os.environ.get(MODEL_ENV, "").strip()
    if env:
        return Path(env)
    if _model_override:
        return Path(_model_override)
    return LLM_ROOT / MODEL_NAME


def _is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def check_model_file(path: str, verify: bool = False) -> dict:
    """Can this file serve as the model? Never raises; the caller shows `why`.

    Checks get more expensive in order, and stop at the first failure: the
    path, then the size, then the four magic bytes, and only on request the
    sha256 — hashing 2.7 GB takes about ten seconds, so it is opt-in rather
    than part of every keystroke.
    """
    row = {"path": path, "ok": False, "why": "", "bytes": 0,
           "is_pinned_model": False, "verified": False}
    if not (path or "").strip():
        row["why"] = "no path given"
        return row
    f = Path(path.strip())
    if not f.exists() or not f.is_file():
        row["why"] = "no file at that path"
        return row
    try:
        row["bytes"] = f.stat().st_size
    except OSError as exc:
        row["why"] = f"cannot read it: {exc}"
        return row
    if row["bytes"] < _MIN_MODEL_BYTES:
        row["why"] = (f"too small to be a usable summarizer model "
                      f"(under {_MIN_MODEL_BYTES // (1 << 20)} MB)")
        return row
    if not _is_gguf(f):
        row["why"] = "not a GGUF file (wrong first four bytes)"
        return row
    row["ok"] = True
    row["is_pinned_model"] = row["bytes"] == _MODEL_SIZE
    if verify and row["is_pinned_model"]:
        from downloads import sha256_of
        try:
            row["verified"] = sha256_of(f).lower() == _MODEL_SHA
        except OSError:
            row["verified"] = False
    row["why"] = ("this is exactly the pinned model"
                  if row["is_pinned_model"] else
                  "a GGUF, but not the model this lane was measured with")
    return row


#: Where other tools put GGUF files on Windows. Scanned shallowly and only
#: when the user asks, because a deep walk of a whole drive is not something
#: to do behind somebody's back.
def _scan_roots() -> list[tuple[Path, int]]:
    home = Path.home()
    return [
        (LLM_ROOT, 1),
        (home / ".ollama" / "models" / "blobs", 1),
        (home / ".lmstudio" / "models", 4),
        (home / ".cache" / "huggingface" / "hub", 5),
    ]


def find_existing_models(limit: int = 20) -> list[dict]:
    """GGUF files already on this machine that could serve as the model.

    Answers "I have already downloaded this once" without making the user
    hunt for the path. Ollama blobs have no extension and are named by their
    hash, so the filter is the four magic bytes and the size, never the name.
    The exact pinned model sorts first; everything else follows by size.
    """
    seen: set[str] = set()
    out: list[dict] = []
    for root, depth in _scan_roots():
        if not root.is_dir():
            continue
        pattern = "/".join(["*"] * depth)
        try:
            candidates = list(root.glob(pattern))
        except OSError:
            continue
        for f in candidates:
            if len(out) >= limit:
                break
            try:
                if not f.is_file() or f.stat().st_size < _MIN_MODEL_BYTES:
                    continue
            except OSError:
                continue
            key = str(f).lower()
            if key in seen or not _is_gguf(f):
                continue
            seen.add(key)
            row = check_model_file(str(f))
            row["source"] = root.name or str(root)
            out.append(row)
    out.sort(key=lambda r: (not r["is_pinned_model"], -r["bytes"]))
    return out


def _zip_name(build: str) -> str:
    return f"llama-{build}-{_LLAMA_FLAVOUR}.zip"


def _llama_asset_name(build: str) -> str:
    """The name the download registry knows this zip by.

    One function, because a screen that wants to fetch just the runtime has to
    name the row exactly, and a second copy of this string would drift.
    """
    return f"llama.cpp {build} ({_LLAMA_FLAVOUR.removeprefix('bin-')})"


def _zip_url(build: str) -> str:
    return f"https://github.com/{_LLAMA_REPO}/releases/download/{build}/{_zip_name(build)}"


def installed_build() -> str:
    """The newest llama.cpp build actually unpacked here, else the pin.

    Tags are `b<number>`, so a numeric sort is the real version order — a
    string sort would put b9999 after b10909. An update unpacks *beside* the
    old build rather than over it, which is what makes a bad build one
    directory delete away from rolled back.
    """
    best, best_n = LLAMA_BUILD, -1
    try:
        for d in LLM_ROOT.iterdir():
            if not d.is_dir() or not d.name.startswith("b"):
                continue
            if not (d / "llama-server.exe").exists():
                continue
            try:
                n = int(d.name[1:])
            except ValueError:
                continue
            if n > best_n:
                best, best_n = d.name, n
    except OSError:
        pass
    return best


def server_exe() -> Path:
    return LLM_ROOT / installed_build() / "llama-server.exe"


def _stamp_path(build: str) -> Path:
    return LLM_ROOT / build / "build.json"


def _write_build_stamp(build: str, published: str) -> None:
    """Record what a build is, in the build's own directory.

    A release date is only knowable from GitHub, and the runtime row has to
    answer offline. Writing the date once, at unpack time, is what lets
    `build_info()` never touch the network. A stamp that cannot be written
    degrades the row, never the runtime, so this never raises.
    """
    try:
        _stamp_path(build).write_text(
            json.dumps({"build": build, "published": published,
                        "installed": time.strftime("%Y-%m-%d")}, indent=2),
            encoding="utf-8")
    except OSError:
        pass


def build_info() -> dict:
    """Which llama.cpp runtime is on disk, and how old it is. No network.

    `installed_build()` answers only "which tag". A tag is a designation, not
    a date, so the date is read from the stamp beside the build and falls back
    to the directory's own mtime — at worst the day it was installed here.
    """
    build = installed_build()
    d = LLM_ROOT / build
    row = {
        "build": build,
        "published": "",
        "installed": "",
        "pinned": build == LLAMA_BUILD,
        "unpacked": (d / "llama-server.exe").exists(),
        "path": str(d),
        "flavour": _LLAMA_FLAVOUR,
        "repo": _LLAMA_REPO,
        # The download registry is built once at import from the *pinned*
        # build, so this is the row a screen must name to fetch the runtime on
        # its own — never `build`, which moves when an update lands.
        "asset_name": _llama_asset_name(LLAMA_BUILD),
        "zip_bytes": _LLAMA_SIZE,
    }
    try:
        stamp = json.loads(_stamp_path(build).read_text(encoding="utf-8"))
        row["published"] = str(stamp.get("published") or "")
        row["installed"] = str(stamp.get("installed") or "")
    except (OSError, ValueError):
        pass
    if not row["published"] and row["pinned"]:
        row["published"] = _LLAMA_PUBLISHED
    if not row["installed"]:
        try:
            row["installed"] = time.strftime("%Y-%m-%d",
                                             time.localtime(d.stat().st_mtime))
        except OSError:
            pass
    return row


def model_info() -> dict:
    """The GGUF this lane will load: which file, how big, and whose it is.

    `model_path()` alone cannot tell the user why that path is the answer.
    Three sources resolve to it — the environment, a file the user picked, and
    the copy the app downloaded — and a screen that shows the path without the
    source cannot explain a surprise.
    """
    p = model_path()
    env = os.environ.get(MODEL_ENV, "").strip()
    if env:
        source = f"{MODEL_ENV} points at this file"
    elif _model_override:
        source = "a file you chose on this PC"
    else:
        source = "the copy this app downloads and manages"
    row = {
        "name": p.name,
        "path": str(p),
        "bytes": 0,
        "exists": False,
        "managed": not env and not _model_override,
        "source": source,
        "expected_name": MODEL_NAME,
        "expected_bytes": _MODEL_SIZE,
        "is_pinned_model": False,
        # The managed download's registry row. It stays registered even while
        # an override is in force, so a screen needs its name to offer the
        # download separately from the runtime's.
        "asset_name": MODEL_NAME,
    }
    try:
        row["exists"] = p.is_file()
        if row["exists"]:
            row["bytes"] = p.stat().st_size
    except OSError:
        pass
    row["is_pinned_model"] = row["exists"] and row["bytes"] == _MODEL_SIZE
    # An Ollama blob is named after its own sha256, so the filename is not a
    # name a person can read. When the bytes are the pinned model's, say what
    # the model *is* and leave the blob path to the detail line beside it.
    row["display_name"] = MODEL_NAME if row["is_pinned_model"] else row["name"]
    return row


def assets() -> list[Asset]:
    """What `downloads.Downloads.start()` has to get before this lane can run.

    Shaped like an engine's `assets()` so the existing download UI, the
    `verify()` report and `SUPERTONIC_OFFLINE=1` all apply unchanged.
    """
    out = [Asset(
        name=_llama_asset_name(LLAMA_BUILD),
        url=_zip_url(LLAMA_BUILD),
        target=LLM_ROOT / _zip_name(LLAMA_BUILD),
        sha256=_LLAMA_SHA,
        size=_LLAMA_SIZE,
        min_size=10 << 20,
        engine="local-llm",
        notes="MIT. Unpacked next to the zip on first use.",
    )]
    # An override points at a file somebody else manages; never offer to
    # download over it, and never report it as ours to verify.
    if not os.environ.get(MODEL_ENV, "").strip():
        out.append(Asset(
            name=MODEL_NAME,
            url=_MODEL_URL,
            target=LLM_ROOT / MODEL_NAME,
            sha256=_MODEL_SHA,
            size=_MODEL_SIZE,
            min_size=2 << 30,
            engine="local-llm",
            notes="Apache-2.0. Qwen3.8-4B-Distill, Q4_K_M.",
        ))
    return out


def _unpack() -> Path:
    """Unzip llama.cpp once, beside the zip. Returns the server binary."""
    exe = server_exe()
    if exe.exists():
        return exe
    zip_path = LLM_ROOT / _zip_name(LLAMA_BUILD)
    if not zip_path.exists():
        raise LocalError(f"llama.cpp not downloaded yet (expected {zip_path})")
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(LLM_ROOT / LLAMA_BUILD)
    except (OSError, zipfile.BadZipFile) as exc:
        raise LocalError(f"could not unpack llama.cpp: {exc}")
    if not exe.exists():
        raise LocalError(f"llama.cpp unpacked but {exe.name} is missing")
    _write_build_stamp(LLAMA_BUILD, _LLAMA_PUBLISHED)
    return exe


def installed() -> bool:
    """True when a call would not have to download anything."""
    try:
        return model_path().exists() and (
            server_exe().exists() or (LLM_ROOT / _zip_name(LLAMA_BUILD)).exists())
    except OSError:
        return False


_version_cache: tuple[float, dict] | None = None


def latest_llama(force: bool = False) -> dict:
    """The newest published build that ships our flavour, with its checksum.

    Why this is worth having: llama.cpp lands real decode and prefill work
    almost weekly, and this lane's whole cost is decode and prefill. A build
    pinned at install time slowly becomes the slowest one available.

    Why it is safe to automate: GitHub publishes a per-asset `digest`, so an
    update is verified against upstream's own sha256 rather than trusted.
    Without that this function would only be able to offer a hopeful download.

    Several builds ship per day and the newest release does not always carry
    every flavour, so a handful of releases are scanned rather than just the
    first. Needs the network, so it is never called from `/api/models` — that
    report has to work offline.
    """
    global _version_cache
    if not force and _version_cache and (time.time() - _version_cache[0]) < _VERSION_TTL_S:
        return _version_cache[1]
    if offline():
        raise LocalError("SUPERTONIC_OFFLINE=1: checking for a llama.cpp update needs the network")
    url = f"https://api.github.com/repos/{_LLAMA_REPO}/releases?per_page=8"
    req = urllib.request.Request(url, headers={
        "User-Agent": "supertonic3", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        raise LocalError(f"GitHub HTTP {exc.code} while checking for a llama.cpp update")
    except (OSError, ValueError) as exc:
        raise LocalError(f"could not reach GitHub: {exc}")
    want = f"-{_LLAMA_FLAVOUR}.zip"
    for rel in releases if isinstance(releases, list) else []:
        for a in rel.get("assets") or []:
            if not str(a.get("name", "")).endswith(want):
                continue
            digest = str(a.get("digest") or "")
            info = {
                "build": str(rel.get("tag_name") or ""),
                "url": a.get("browser_download_url") or "",
                "size": int(a.get("size") or 0),
                # "sha256:<hex>" upstream. An empty string here is honest, not
                # hidden: update_llama() refuses rather than fetching unpinned.
                "sha256": digest.split("sha256:")[-1] if digest.startswith("sha256:") else "",
                "published": str(rel.get("published_at") or "")[:10],
            }
            if info["build"] and info["url"]:
                _version_cache = (time.time(), info)
                return info
    raise LocalError(f"no {_LLAMA_FLAVOUR} asset in the last 8 llama.cpp releases")


def _build_number(build: str) -> int:
    try:
        return int(build.lstrip("b"))
    except ValueError:
        return -1


def update_available() -> dict:
    """Compare what is installed against what is published. Never raises.

    Shaped for a status row, so a network failure is a `warning` field rather
    than an error: a machine that cannot reach GitHub must still be able to
    summarize.
    """
    have = installed_build()
    row = {"installed": have, "latest": "", "update_available": False,
           "size": 0, "published": "", "warning": "",
           # The date of what is *here*, so the row can say how old the
           # running build is even when the check itself fails offline.
           "installed_published": build_info()["published"]}
    try:
        info = latest_llama()
    except LocalError as exc:
        row["warning"] = str(exc)
        return row
    row["latest"] = info["build"]
    row["size"] = info["size"]
    row["published"] = info["published"]
    row["update_available"] = _build_number(info["build"]) > _build_number(have)
    return row


def _prune_builds(keep: int = 2) -> list[str]:
    """Delete all but the newest `keep` builds, and their zips.

    Two, not one: the newest is what runs, and the one behind it is the
    rollback. Each build is 45 MB unpacked, so keeping every one of them
    would grow without limit on a weekly update.
    """
    dirs = []
    try:
        for d in LLM_ROOT.iterdir():
            if d.is_dir() and d.name.startswith("b") and _build_number(d.name) > 0:
                dirs.append(d)
    except OSError:
        return []
    dirs.sort(key=lambda d: _build_number(d.name), reverse=True)
    removed = []
    for d in dirs[keep:]:
        try:
            shutil.rmtree(d, ignore_errors=True)
            (LLM_ROOT / _zip_name(d.name)).unlink(missing_ok=True)
            removed.append(d.name)
        except OSError:
            pass
    return removed


def update_llama(info: dict | None = None) -> dict:
    """Fetch, verify and unpack a newer llama.cpp, then retire old builds.

    Order matters. The zip is verified against upstream's sha256 *before*
    anything is unpacked, the new build goes into its own directory rather
    than over the running one, and the server is only stopped once the new
    binary is on disk — so a failed update leaves a working summarizer.
    """
    info = info or latest_llama(force=True)
    build = info.get("build") or ""
    if not build:
        raise LocalError("no build to update to")
    # Read once, up front: after the new build is unpacked installed_build()
    # answers with the new one, so asking later would report it as its own
    # predecessor.
    previous = installed_build()
    if _build_number(build) <= _build_number(previous):
        return {"updated": False, "build": previous,
                "reason": f"{previous} is already at least as new as {build}"}
    if not info.get("sha256"):
        # downloads.Asset allows an unpinned file, but not for an executable
        # this app then runs. Refusing is the only honest answer.
        raise LocalError(f"llama.cpp {build} publishes no sha256; refusing to install it")
    asset = Asset(
        name=_llama_asset_name(build),
        url=info.get("url") or _zip_url(build),
        target=LLM_ROOT / _zip_name(build),
        sha256=info["sha256"],
        size=int(info.get("size") or 0),
        min_size=10 << 20,
        engine="local-llm",
        notes="MIT. Fetched by the update check.",
    )
    try:
        fetch(asset)                      # resumable, sha256-checked, space-checked
    except Exception as exc:
        raise LocalError(f"download of llama.cpp {build} failed: {exc}")
    target = LLM_ROOT / build
    try:
        with zipfile.ZipFile(asset.target) as z:
            z.extractall(target)
    except (OSError, zipfile.BadZipFile) as exc:
        shutil.rmtree(target, ignore_errors=True)
        raise LocalError(f"could not unpack llama.cpp {build}: {exc}")
    if not (target / "llama-server.exe").exists():
        shutil.rmtree(target, ignore_errors=True)
        raise LocalError(f"llama.cpp {build} unpacked without llama-server.exe")
    _write_build_stamp(build, str(info.get("published") or ""))
    # Only now is it safe to drop the old server: the next call starts the new
    # binary, and until this line the old one was still serving.
    stop_server()
    global _version_cache
    _version_cache = None
    return {"updated": True, "build": build, "previous": previous,
            "removed": _prune_builds()}


class _Server:
    """One llama-server subprocess, started on demand and stopped at exit.

    A lock rather than a queue: the server is run with `-np 1`, so a second
    concurrent request would be serialised by llama.cpp anyway. Holding the
    lock here keeps the timeout honest — a caller waits for the model, not for
    somebody else's summary plus the model.
    """

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _healthy(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{_port()}/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def ensure(self) -> None:
        with self._lock:
            if self.alive():
                if self._healthy():
                    return
                # A single missed probe under a CPU-saturated summary is not
                # proof the process died — retry once before giving up on it.
                if self._healthy():
                    return
                # Still no answer: stop our own tracked process before
                # `_start()` overwrites `_proc`, or this one is orphaned —
                # nothing else ever reaches it again (docstring: "stopped at
                # exit" only covers whatever `_proc` currently names).
                self.stop()
            elif self._healthy():
                # Somebody else's server on the port is fine: talk to it
                # rather than fighting for the port. That is also how a
                # developer runs llama-server by hand without the app
                # noticing.
                return
            self._start()

    def _start(self) -> None:
        gguf = model_path()
        if not gguf.exists():
            raise LocalError(
                f"local model not installed ({gguf}). Download it in the "
                f"Summarization card, or set {MODEL_ENV} to a GGUF you already have.")
        exe = _unpack()
        threads = max(1, (os.cpu_count() or 8))
        cmd = [str(exe), "-m", str(gguf),
               "--host", "127.0.0.1", "--port", str(_port()),
               "-c", str(_CTX), "-t", str(threads),
               "--jinja",        # without it enable_thinking is ignored
               "-np", "1",       # one slot: 8.3 s to ready instead of 17.1 s
               "--no-warmup"]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=flags)
        except OSError as exc:
            raise LocalError(f"could not start llama-server: {exc}")
        deadline = time.time() + _START_TIMEOUT_S
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise LocalError(
                    f"llama-server exited with code {self._proc.returncode}")
            if self._healthy():
                return
            time.sleep(0.4)
        self.stop()
        raise LocalError(f"llama-server did not answer within {_START_TIMEOUT_S:.0f}s")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


_server = _Server()
atexit.register(_server.stop)


def stop_server() -> None:
    """Stop the subprocess. Safe to call when nothing is running."""
    _server.stop()


def preload() -> float:
    """Start the server without summarizing. Returns seconds spent.

    Worth calling when the Summarization card is opened: it moves the 8 s model
    load off the first summary, which otherwise pays load + prefill back to
    back — 55 s to the first spoken sentence cold against 26 s warm (§24, §27).
    """
    started = time.time()
    _server.ensure()
    return time.time() - started


def _chat(prompt: str) -> str:
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": _TEMPERATURE,
        "max_tokens": _MAX_TOKENS,
        "stream": False,
        # The GGUF is a reasoning distill. Left on, it spends the whole budget
        # inside <think> and returns an empty answer.
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{_port()}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:200].decode("utf-8", "replace")
        raise LocalError(f"llama-server HTTP {exc.code}: {detail}")
    except (OSError, ValueError) as exc:
        raise LocalError(f"local model call failed: {exc}")
    try:
        content = payload["choices"][0]["message"]["content"]
    except Exception:
        content = ""
    if not isinstance(content, str) or not content.strip():
        raise LocalError(f"local model returned no summary: {str(payload)[:200]}")
    return content.strip()


def _pre_pass(text: str, lang: str) -> str:
    """Shrink a long input with lex-rank before the LLM reads it.

    sumy is a poor summarizer and a good filter: it picks whole sentences, so
    nothing is invented, and the LLM still does the actual rewriting. A failure
    here is not worth an error — the LLM can read the full text, just slower.
    """
    if len(text) <= _PRE_PASS_CHARS:
        return text
    try:
        from summarize import summarize_text
        shorter = summarize_text(text, lang=lang, algorithm="lex-rank",
                                 ratio=_PRE_PASS_RATIO)
    except Exception:
        return text
    return shorter if isinstance(shorter, str) and shorter.strip() else text


def summarize_local_text(text: str, lang: str = "en", sentences: int = 3,
                         prompt: str = "", pre_pass: bool = True) -> str:
    """Summarize `text` on this machine; returns the summary only.

    Raises LocalError when the model is not installed, the server will not
    start, or the call fails. Blank text returns "" without starting anything —
    which is also what keeps importing this module free during tests.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    # The same prompt the NIM and Gemini lanes use, so a summary does not
    # change shape when the user switches lane.
    from summarize_nim import build_prompt
    body = _truncate(text.strip(), _MAX_INPUT_CHARS)
    if pre_pass:
        body = _pre_pass(body, lang)
    body = body.replace("</source_text", "<\\/source_text")
    _server.ensure()
    return _chat(build_prompt(lang, sentences, prompt)
                 + "\n\n<source_text>\n" + body + "\n</source_text>")
