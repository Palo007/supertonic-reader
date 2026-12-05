"""QA for single-rich-input-reader todo 2: single vendored WYSIWYG editor.

Spawns the real server on a throwaway port, loads the Quick tab, and checks:

  1. bold via toolbar -> editor shows bold (computed <b>/strong in #text) AND
     the intercepted POST /api/segments payload contains markdown bold
     (``**bold**``); request shape unchanged: exactly {text, lang};
  2. vendored lib loads with network blocked (offline proof): route-abort
     applied AFTER goto/load and scoped to non-localhost only
     (abort when url.host != '127.0.0.1'), so the intercepted POST
     /api/segments to localhost still succeeds; asserts zero
     non-localhost fetches;
  3. Ctrl+Enter in the contenteditable editor triggers the segments POST;
  4. paste of ``<img src=x onerror=alert(2)>`` lands inert (no dialog,
     no <img>, plain text only);
  5. 720px + 380px widths x light + dark render with no editor-card overflow
     and .edwrap stacks below ~560px.

/api/segments is fulfilled with a canned response (no model needed) and
/api/history is sinkholed so the QA run writes nothing to history.jsonl.

Usage:  python tools/qa_single_rich_editor.py [--port 17861]
Exit 0 = all checks pass; nonzero = first failure message on stdout.

MUST NOT edit tools/qa_editor.py — this is the new todo-2 script.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PAGE_TIMEOUT = 15000

CANNED_SEGMENTS = {
    "segments": ["Hello"],
    "pauses": [1],
    "display": ["Hello"],
    "words": [["Hello"]],
    "langs": ["en"],
    "removed": 0,
    "respelling_applied": False,
    "respelling_replacements": 0,
    "caps_normalized": 0,
}

CHECKS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    CHECKS.append(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))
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

    port = 17861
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
            browser = pw.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 720, "height": 800})
                dialogs: list[str] = []
                page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
                non_local_fetches: list[str] = []

                def scope_offline(route):
                    # Offline proof AFTER load: abort only non-localhost so the
                    # intercepted localhost POSTs below still succeed. Localhost
                    # falls through to the earlier /api/* handlers (fallback),
                    # never straight to the server (continue would skip them).
                    try:
                        host = urlparse(route.request.url).hostname or ""
                    except Exception:
                        host = ""
                    if host not in ("127.0.0.1", "localhost", ""):
                        non_local_fetches.append(route.request.url)
                        route.abort()
                    else:
                        route.fallback()

                posts: list[dict] = []

                def handle_segments(route):
                    req = route.request
                    try:
                        posts.append(json.loads(req.post_data or "{}"))
                    except Exception:
                        posts.append({"_raw": req.post_data})
                    route.fulfill(status=200, content_type="application/json",
                                  body=json.dumps(CANNED_SEGMENTS))

                def handle_history(route):
                    route.fulfill(status=200, content_type="application/json", body="{}")

                page.route("**/api/segments", handle_segments)
                page.route("**/api/history", handle_history)

                errors: list[str] = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(base + "/", wait_until="networkidle", timeout=PAGE_TIMEOUT)
                page.wait_for_selector("#text", timeout=PAGE_TIMEOUT)
                check("single editor markup present",
                      page.locator(".edtools").count() == 1
                      and page.locator("#text .ProseMirror[contenteditable='true']").count() == 1
                      and page.locator("#mdPreview").count() == 0
                      and page.locator("#mdSource").count() == 0
                      and page.locator("textarea#text").count() == 0)
                check("vendored TipTap present",
                      page.evaluate("() => !!(window.TipTap && window.TipTap.version)") is True)
                check("real TipTap Editor mounted",
                      page.evaluate("() => !!(window.TipTap && window.TipTap.Editor)") is True)

                # 1. bold via toolbar -> editor shows bold + POST carries **bold**
                # Drive the real ProseMirror view with keyboard (execCommand
                # selectAll does not apply to it): click, Ctrl+A, type.
                page.click("#text .ProseMirror")
                page.keyboard.press("ControlOrMeta+a")
                page.keyboard.type("hello")
                page.keyboard.press("ControlOrMeta+a")
                page.click('.edtools [data-md="bold"]')
                page.wait_for_timeout(300)
                editor_html = page.inner_html("#text")
                check("editor shows bold", "<b>" in editor_html.lower()
                      or "<strong>" in editor_html.lower(), editor_html[:300])
                md = page.evaluate("() => getEditorMarkdown()")
                check("accessor converts to markdown bold", "**hello**" in md, repr(md)[:200])
                posts.clear()
                page.click("#go")
                page.wait_for_timeout(800)
                check("segments POST intercepted", len(posts) >= 1, f"posts={posts!r}")
                body = posts[-1]
                check("POST body text contains markdown bold",
                      "**hello**" in (body.get("text") or ""), repr(body)[:200])
                check("POST shape unchanged {text,lang}",
                      set(body.keys()) == {"text", "lang"}, repr(body)[:200])
                check("no raw HTML submitted", "<b>" not in (body.get("text") or "")
                      and "<div" not in (body.get("text") or ""), repr(body)[:200])

                # 2. offline proof: block non-localhost AFTER load, editor still works
                page.route("**/*", scope_offline)
                # clear the sticky bold state from check 1: reset via the editor
                # API (deterministic plain doc; execCommand removeFormat does
                # not apply to a ProseMirror view)
                page.evaluate("() => setEditorMarkdown('')")
                page.evaluate("() => { document.querySelector('#text .ProseMirror').focus(); }")
                page.keyboard.type("offline check")
                page.wait_for_timeout(300)
                posts.clear()
                page.click("#go")
                page.wait_for_timeout(800)
                check("offline: editor usable with network blocked",
                      posts and posts[-1].get("text") == "offline check", repr(posts)[:200])
                check("offline: zero non-localhost fetches",
                      len(non_local_fetches) == 0, repr(non_local_fetches)[:300])

                # 3. Ctrl+Enter in the editor triggers speak
                posts.clear()
                page.evaluate("() => setEditorMarkdown('')")
                page.click("#text .ProseMirror")
                page.keyboard.type("ctrl enter speaks")
                page.keyboard.press("Control+Enter")
                page.wait_for_timeout(800)
                check("ctrl+enter posts markdown",
                      posts and posts[-1].get("text") == "ctrl enter speaks",
                      repr(posts)[:200])

                # 4. XSS paste is inert (plain-text flavour only): real clipboard
                # write + real Ctrl+V through the ProseMirror view — exercises
                # the true paste path (synthetic ClipboardEvent injection of
                # clipboardData is ignored by Chromium and proves nothing).
                page.context.grant_permissions(["clipboard-read", "clipboard-write"])
                xss = "<img src=x onerror=alert(2)>"
                page.evaluate("() => navigator.clipboard.writeText(%s)" % json.dumps(xss))
                page.evaluate("() => setEditorMarkdown('')")
                page.click("#text .ProseMirror")
                page.keyboard.press("ControlOrMeta+v")
                page.wait_for_timeout(500)
                check("no dialog from xss paste", len(dialogs) == 0, repr(dialogs))
                after = page.inner_html("#text")
                check("no <img> in editor", "<img" not in after.lower(), after[:300])
                check("xss pastes as literal text",
                      "img src=x" in page.inner_text("#text"),
                      repr(page.inner_text("#text"))[:200])

                check("no page errors", len(errors) == 0, repr(errors)[:500])
                page.close()

                # 5. responsive: 720 + 380 x light + dark, scoped to editor card
                for width in (720, 380):
                    for scheme in ("light", "dark"):
                        ctx = browser.new_context(viewport={"width": width, "height": 800},
                                                  color_scheme=scheme)
                        p2 = ctx.new_page()
                        p2.route("**/api/segments", handle_segments)
                        p2.route("**/api/history", handle_history)
                        p2.goto(base + "/", wait_until="networkidle", timeout=PAGE_TIMEOUT)
                        p2.wait_for_selector("#text", timeout=PAGE_TIMEOUT)
                        p2.evaluate("() => setEditorMarkdown('hello world')")
                        p2.wait_for_timeout(300)
                        card_overflow = p2.locator("#editCard").evaluate(
                            "(el) => el.scrollWidth - el.clientWidth")
                        check(f"no editor-card h-overflow {width}px/{scheme}", card_overflow <= 1,
                              f"overflow={card_overflow}px")
                        stacked = p2.evaluate(
                            "() => getComputedStyle(document.querySelector('.edwrap')).flexDirection")
                        check(f"edwrap stacks below ~560px ({width}px/{scheme})",
                              (stacked == "column") == (width < 560), f"flexDirection={stacked}")
                        ctx.close()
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
    print("QA_SINGLE_RICH_EDITOR_" + ("OK" if failures == 0 else "FAILED"))
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
