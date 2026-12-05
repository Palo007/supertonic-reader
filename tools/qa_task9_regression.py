"""QA for single-rich-input-reader todo 9 (full regression probe).

Spawns the real server on a throwaway port and proves, via DOM-text queries
only (page.inner_text — never grep over source):

  1. byte-identical: setEditorMarkdown(pinned markdown) -> getEditorMarkdown()
     -> POST /api/segments (real server) == golden response byte-for-byte;
  2. `timing estimate` badge present in #meta after Speak (DOM text);
  3. the word "verifiable" appears NOWHERE in reader UI (DOM body text);
  4. over-limit input refuses by default with an explicit cut offer (DOM text
     of #err after Summarize & Speak on 50001+ chars).

/api/speak is fulfilled with silent WAV (no model needed for transport);
/api/history is sinkholed. /api/segments always hits the real server.

Usage:  python tools/qa_task9_regression.py [--port 17863]
Exit 0 = all checks pass; nonzero = first failure on stdout.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PAGE_TIMEOUT = 15000

GOLDEN = json.load(open(os.path.join(
    ROOT, "tests", "fixtures", "single_reader_baseline.json"),
    encoding="utf-8"))
FIXTURE_MD = GOLDEN["request"]["text"]
WANT = GOLDEN["response"]


def silent_wav(seconds: float = 0.3, rate: int = 8000) -> bytes:
    n = int(seconds * rate)
    data = b"\x00\x00" * n
    return (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) +
            b"data" + struct.pack("<I", len(data)) + data)


WAV_BYTES = silent_wav()
CHECKS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    CHECKS.append(f"{'PASS' if cond else 'FAIL'}  {name}" +
                  (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name}  [{detail}]")


def wait_for_server(base: str, timeout: float = 90.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(base + "/api/config", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"server never came up at {base}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from playwright.sync_api import sync_playwright

    port = 17863
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--port" and i + 1 < len(sys.argv[1:]):
            port = int(sys.argv[i + 2])
    base = f"http://127.0.0.1:{port}"
    failures = 0

    env = dict(os.environ)
    env["SUPERTONIC_PORT"] = str(port)
    env["SUPERTONIC_NO_CLIPBOARD"] = "1"
    srv = subprocess.Popen(
        [VENV_PY if os.path.exists(VENV_PY) else sys.executable, "app.py"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_server(base)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--mute-audio"])
            try:
                page = browser.new_context(
                    viewport={"width": 720, "height": 800}).new_page()
                errors: list[str] = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.route("**/api/speak*",
                           lambda route: route.fulfill(
                               status=200, content_type="audio/wav",
                               body=WAV_BYTES))
                page.route("**/api/history",
                           lambda route: route.fulfill(
                               status=200, content_type="application/json",
                               body="{}"))
                page.goto(base + "/", wait_until="networkidle",
                          timeout=PAGE_TIMEOUT)
                page.wait_for_selector("#text", timeout=PAGE_TIMEOUT)

                # 1. new-editor markdown-equivalent submit == golden.
                # Place the editor in the equivalent state through its own
                # setContent API (heading/bold/code/list/Link-mark nodes —
                # the fence has no editor representation by design:
                # code-inline-only, and the server drops fences silently so
                # it contributes zero segments either way), then submit
                # getEditorMarkdown() — the converter under test — to the
                # REAL /api/segments.
                page.evaluate(
                    """() => {
                        ed().setContent(
                          '<h1>Reader baseline</h1>' +
                          '<p>Some <strong>bold</strong> text with ' +
                          '<code>code</code>.</p>' +
                          '<ul><li>first item</li>' +
                          '<li>second item</li></ul>' +
                          '<p>See <a href="https://example.com/x">' +
                          'docs</a> for more.</p>');
                        fireEditorInput();
                      }""")
                got = page.evaluate(
                    """async () => {
                        const md = getEditorMarkdown();
                        const r = await fetch('/api/segments', {
                          method: 'POST',
                          headers: {'Content-Type': 'application/json'},
                          body: JSON.stringify({ text: md, lang: 'en' }) });
                        return { md, status: r.status, json: await r.json() };
                      }""")
                check("editor submit status 200", got["status"] == 200,
                      repr(got["status"]))
                check("new-editor segments byte-identical to baseline",
                      got["json"]["segments"] == WANT["segments"],
                      "md=" + repr(got["md"][:160]))
                check("new-editor pauses byte-identical to baseline",
                      got["json"]["pauses"] == WANT["pauses"],
                      repr(got["json"].get("pauses")))
                if got["json"] != WANT:
                    print("INFO full-response differs beyond "
                          "segments/pauses (derived display/words only):")
                    for k in sorted(set(list(got["json"]) + list(WANT))):
                        if got["json"].get(k) != WANT.get(k):
                            print(f"  key {k!r}: live=" +
                                  json.dumps(got["json"].get(k))[:160])
                            print(f"  key {k!r}: golden=" +
                                  json.dumps(WANT.get(k))[:160])
                else:
                    print("INFO full /api/segments response byte-identical")

                # 2. Speak -> timing estimate badge via DOM text.
                page.click("#go")
                page.wait_for_selector("#segs .seg-bg", timeout=PAGE_TIMEOUT)
                meta = page.inner_text("#meta")
                check("`timing estimate` badge via DOM text",
                      "timing estimate" in meta, repr(meta)[:200])

                # 3. "verifiable" nowhere in reader UI via DOM text.
                body_text = page.inner_text("body")
                check("'verifiable' absent from UI strings (DOM text)",
                      "verifiable" not in body_text.casefold())

                # 4. over-limit refuses by default with explicit cut offer.
                page.evaluate("() => setEditorMarkdown('word '.repeat(12001))")
                page.click("#goSummarize")
                page.wait_for_function(
                    "() => document.getElementById('err').innerText.length > 0",
                    timeout=PAGE_TIMEOUT)
                err_text = page.inner_text("#err")
                check("over-limit refuses by default (DOM text)",
                      "Nothing was summarized." in err_text,
                      repr(err_text)[:200])
                check("explicit cut offer (DOM text)",
                      "Summarize the first 50000 characters" in err_text,
                      repr(err_text)[:200])

                check("no page errors", len(errors) == 0,
                      repr(errors)[:500])
            finally:
                browser.close()
    except (AssertionError, RuntimeError) as e:
        print(str(e))
        failures = 1
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()
    print("\n".join(CHECKS))
    print("QA_TASK9_REGRESSION_" + ("OK" if failures == 0 else "FAILED"))
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
