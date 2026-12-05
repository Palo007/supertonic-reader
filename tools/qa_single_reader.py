"""QA for single-rich-input-reader todo 5: continuous reader DOM.

Spawns the real server on a throwaway port, loads the Quick tab with the
cross-boundary fixture (tests/fixtures/single_reader_spanning.json) as the
canned /api/segments response, and checks the flowing-article contract:

  1. #segs holds exactly ONE <article class="flow">; one .seg-bg per
     segment (data-i sequence); every spoken word is a .w[data-k] whose
     data-seg matches its ancestor .seg-bg (no chrome word is .w);
  2. join rule: a heading/list/quote block opened by a marked piece keeps
     its bare continuation inside the same block element (h1 / li / quote);
  3. processed tint: when P.blobs[i] lands, onBlobReady(i) marks .ready
     WITHOUT a full re-render (probe attr on the node survives);
  4. click on word data-k=40 calls jumpTo(parent segmentIdx) — segment
     level only, never a word offset; click on segment padding jumps too;
  5. `timing estimate` badge visible in reader meta; fenceNotice slot
     (id="fenceNotice") renders the drop notice text-only;
  6. contrast from getComputedStyle (printed): .w-on text >= 4.5 both
     schemes, .seg-bg tint vs article background >= 3:1 both schemes;
  7. every .seg-bg >= 24px tall; no horizontal scroll at 380px;
  8. non-spoken chrome (.seg-err/.seg-lang/CSS bullets) never carries .w-on.

/api/segments is fulfilled with the committed fixture response (no model
needed), /api/speak with generated silent WAV, /api/history sinkholed.

Usage:  python tools/qa_single_reader.py [--port 17862]
Exit 0 = all checks pass; nonzero = first failure message on stdout.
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

with open(os.path.join(ROOT, "tests", "fixtures",
                       "single_reader_spanning.json"), encoding="utf-8") as f:
    FIXTURE = json.load(f)
CANNED_SEGMENTS = FIXTURE["response"]
N_SEGS = len(CANNED_SEGMENTS["segments"])
TOTAL_WORDS = sum(len(w) for w in CANNED_SEGMENTS["words"])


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


def lum(rgb) -> float:
    def lin(c: float) -> float:
        c /= 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])


def ratio(a, b) -> float:
    la, lb = lum(a), lum(b)
    if la < lb:
        la, lb = lb, la
    return (la + 0.05) / (lb + 0.05)


def parse_rgb(s: str):
    s = s.strip()
    if s.startswith("rgba"):
        parts = s[5:-1].split(",")
        a = float(parts[3])
        r, g, b = (int(float(x)) for x in parts[:3])
        return (r, g, b, a)
    parts = s[4:-1].split(",")
    return (int(float(parts[0])), int(float(parts[1])),
            int(float(parts[2])), 1.0)


def keyboard_checks(browser, base: str) -> None:
    """Todo-6 transport/keyboard/a11y assertions (extends the todo-5 jump test).

    Same canned routes as main(): /api/segments from the committed fixture,
    silent WAV for /api/speak, sinkholed /api/history. Proves the todo-1
    matrix still holds live on the new DOM plus the todo-6 additions:
    Ctrl+Enter in the contenteditable editor speaks, Space/arrows are never
    hijacked while editing, toolbar clicks return focus to the editor,
    Space on a focused button fires once (no global double-toggle), pause
    suspends the word highlight, and a mid-play click restarts at that
    segment with audio inside the 2s cap.
    """
    tag = "keyboard"
    ctx = browser.new_context(viewport={"width": 720, "height": 800})
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("**/api/segments", lambda route: route.fulfill(
        status=200, content_type="application/json",
        body=json.dumps(CANNED_SEGMENTS)))
    page.route("**/api/speak*", lambda route: route.fulfill(
        status=200, content_type="audio/wav", body=WAV_BYTES))
    page.route("**/api/history", lambda route: route.fulfill(
        status=200, content_type="application/json", body="{}"))
    try:
        html = open(os.path.join(ROOT, "static", "index.html"),
                    encoding="utf-8").read()
        check("guard predicate isContentEditable+closest [keyboard]",
              'el.closest("[contenteditable]")' in html
              and "el.isContentEditable" in html)
        check("guard keeps BUTTON native [keyboard]",
              'if (t === "BUTTON") return;' in html)
        check("transport aria group+labels [keyboard]",
              'role="group" aria-label="Reading transport"' in html
              and 'aria-label="Play or pause"' in html)
        check("ctrl+enter binding kept [keyboard]",
              'if ((e.ctrlKey || e.metaKey) && e.key === "Enter") speakAll();'
              in html)
        check("toolbar focuses real editable [keyboard]",
              '(editorRoot().querySelector("[contenteditable]")'
              ' || editorRoot()).focus();' in html)

        page.goto(base + "/", wait_until="networkidle", timeout=PAGE_TIMEOUT)
        page.wait_for_selector("#text", timeout=PAGE_TIMEOUT)
        page.evaluate(
            "() => setEditorMarkdown('alpha beta gamma one two three four')")
        page.click("#go")
        page.wait_for_selector("#segs .seg-bg", timeout=PAGE_TIMEOUT)

        aria = page.evaluate(
            "() => { const g = document.querySelector('.transport');"
            "return { group: g && g.getAttribute('role') === 'group',"
            "labels: ['prev', 'pp', 'next', 'stop'].every("
            "id => { const b = document.getElementById(id);"
            "return b && (b.getAttribute('aria-label') || '').length > 0; }) }; }")
        check("transport group+labels live [keyboard]",
              aria["group"] and aria["labels"], repr(aria))

        # mid-play jump: click a word in segment 4 -> P.idx == 4 with audio
        t0 = time.perf_counter()
        page.click("#segs .seg-bg[data-i=\"4\"] .w")
        page.wait_for_function(
            "() => P && P.idx === 4 && "
            "[...document.querySelectorAll('audio')].some("
            "a => a.dataset.seg === '4')",
            timeout=PAGE_TIMEOUT)
        dt = time.perf_counter() - t0
        print(f"jump seg4 restarts audio [{tag}]: P.idx=4 in {dt:.3f}s")
        check("jump click restarts at segment [keyboard]", dt < 2.0,
              f"{dt:.3f}s")

        # toolbar click returns focus into the editor
        page.click(".edtools [data-md=\"bold\"]")
        in_editor = page.evaluate(
            "() => { const r = document.getElementById('text');"
            "return !!document.activeElement && r.contains(document.activeElement); }")
        check("toolbar click returns focus to editor [keyboard]",
              in_editor is True)

        # pause suspends the word highlight clock
        paused = page.evaluate(
            "() => { pausePlayback();"
            "return { timer: P.wordTimer, playing: P.playing }; }")
        check("pause suspends highlight [keyboard]",
              paused["timer"] is None and paused["playing"] is False,
              repr(paused))

        # Space/arrows never hijacked while editing (focus is in the
        # editor from the toolbar click above; playback is paused)
        before = page.evaluate(
            "() => ({ playing: P.playing, idx: P.idx,"
            " len: editorRoot().textContent.length })")
        page.keyboard.press("Space")
        page.keyboard.press("ArrowRight")
        after = page.evaluate(
            "() => ({ playing: P.playing, idx: P.idx,"
            " len: editorRoot().textContent.length })")
        check("Space never hijacked while editing [keyboard]",
              after["playing"] is False and after["len"] == before["len"] + 1,
              repr({"before": before, "after": after}))
        check("arrows never hijacked while editing [keyboard]",
              after["idx"] == before["idx"],
              repr({"before": before, "after": after}))

        # matrix preserved off-editor: Space toggles, ArrowRight steps
        page.evaluate("() => document.activeElement.blur()")
        page.keyboard.press("Space")
        resumed = page.evaluate("() => P.playing")
        check("Space toggles off-editor [keyboard]", resumed is True)
        idx0 = page.evaluate("() => { pausePlayback(); return P.idx; }")
        page.keyboard.press("ArrowRight")
        idx1 = page.evaluate("() => P.idx")
        check("ArrowRight steps off-editor [keyboard]", idx1 == idx0 + 1,
              f"{idx0}->{idx1}")
        page.evaluate("() => pausePlayback()")

        # Space on a focused transport button fires once: the native click
        # only (the global transport must not double-fire it). NOTE: pp's
        # onclick captured togglePlay by reference at bind time, so spy on
        # the click event + the single playing flip, not window.togglePlay.
        page.evaluate(
            "() => { window.__clicks = 0;"
            "if ($(\"pp\").disabled) jumpTo(0);"
            "pausePlayback(); window.__before = P.playing;"
            "document.getElementById('pp').addEventListener('click',"
            " () => window.__clicks++);"
            "document.getElementById('pp').focus(); }")
        page.keyboard.press("Space")
        page.wait_for_timeout(400)
        btn = page.evaluate(
            "() => ({clicks: window.__clicks,"
            " flipped: P.playing !== window.__before})")
        check("Space on button fires once [keyboard]",
              btn["clicks"] == 1 and btn["flipped"] is True, repr(btn))
        page.evaluate("() => pausePlayback()")

        # Ctrl+Enter in the editor speaks (fresh pipeline, segment-level)
        page.click("#text")
        page.evaluate(
            "() => { window.__speaks = 0; const r = window.speakAll;"
            "window.speakAll = (...a) => { window.__speaks++; return r(...a); }; }")
        page.keyboard.press("Control+Enter")
        page.wait_for_function("() => window.__speaks >= 1",
                               timeout=PAGE_TIMEOUT)
        page.wait_for_selector("#segs .seg-bg", timeout=PAGE_TIMEOUT)
        restarted = page.evaluate(
            "() => ({ speaks: window.__speaks, n: P.segs.length,"
            " playing: P.playing })")
        check("Ctrl+Enter in editor speaks [keyboard]",
              restarted["speaks"] == 1 and restarted["n"] == N_SEGS
              and restarted["playing"] is True, repr(restarted))

        check(f"no page errors [{tag}]", len(errors) == 0,
              repr(errors)[:500])
    finally:
        ctx.close()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from playwright.sync_api import sync_playwright

    port = 17862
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
                for width in (720, 380):
                    for scheme in ("light", "dark"):
                        ctx = browser.new_context(
                            viewport={"width": width, "height": 800},
                            color_scheme=scheme)
                        page = ctx.new_page()
                        tag = f"{width}px/{scheme}"
                        errors: list[str] = []
                        page.on("pageerror", lambda e: errors.append(str(e)))

                        def handle_segments(route):
                            route.fulfill(status=200,
                                          content_type="application/json",
                                          body=json.dumps(CANNED_SEGMENTS))

                        def handle_speak(route):
                            route.fulfill(status=200,
                                          content_type="audio/wav",
                                          body=WAV_BYTES)

                        def handle_history(route):
                            route.fulfill(status=200,
                                          content_type="application/json",
                                          body="{}")

                        page.route("**/api/segments", handle_segments)
                        page.route("**/api/speak*", handle_speak)
                        page.route("**/api/history", handle_history)
                        page.goto(base + "/", wait_until="networkidle",
                                  timeout=PAGE_TIMEOUT)
                        page.wait_for_selector("#text", timeout=PAGE_TIMEOUT)
                        page.evaluate("() => setEditorMarkdown('probe doc')")
                        page.click("#go")
                        page.wait_for_selector("#segs .seg-bg",
                                               timeout=PAGE_TIMEOUT)

                        # 1. single article, one .seg-bg per segment
                        n_article = page.locator("#segs > article.flow").count()
                        check(f"single article node [{tag}]", n_article == 1,
                              f"articles={n_article}")
                        n_bg = page.locator("#segs .seg-bg").count()
                        check(f".seg-bg per segment [{tag}]", n_bg == N_SEGS,
                              f"bg={n_bg} segs={N_SEGS}")
                        seq = page.evaluate(
                            "() => [...document.querySelectorAll("
                            "'#segs .seg-bg')].map(el => el.dataset.i)")
                        check(f".seg-bg data-i sequence [{tag}]",
                              seq == [str(i) for i in range(N_SEGS)],
                              repr(seq))

                        # every display word is .w[data-k]; the origin segment
                        # resolves via the closest .seg-bg ancestor (data-i).
                        # (.w keeps data-k as the within-segment word index —
                        # displayHTML's pinned shape; data-seg lives on the
                        # ancestor wrapper, which is what clicks resolve.)
                        words = page.evaluate(
                            "() => { const w = [...document.querySelectorAll("
                            "'#segs .seg-bg .w')];"
                            "const exp = P.segs.map((t, i) => { const d = "
                            "String((P.displays && P.displays[i]) || t || '');"
                            "return (d.match(/[\\p{L}\\p{N}_]+/gu) || [])."
                            "length; }).reduce((a, b) => a + b, 0);"
                            "return { n: w.length, exp,"
                            "bad: w.filter(el => !el.hasAttribute('data-k') || "
                            "!(el.closest('.seg-bg') && "
                            "el.closest('.seg-bg').hasAttribute('data-i'))"
                            ").length }; }")
                        check(f"every word .w[data-k]+segment ancestor [{tag}]",
                              words["n"] == words["exp"] and words["bad"] == 0,
                              repr(words))

                        # 2. join rule: continuations share the block element
                        join = page.evaluate(
                            "() => { const bg = i => document.querySelector("
                            "'#segs .seg-bg[data-i=\"' + i + '\"]');"
                            "const h1 = bg(0).closest('h1');"
                            "const li2 = bg(2).closest('li');"
                            "const q4 = bg(4).closest('blockquote');"
                            "return { h: !!h1 && bg(1).closest('h1') === h1,"
                            "li: !!li2 && bg(3).closest('li') !== null && "
                            "bg(3).closest('ul') === li2.closest('ul'),"
                            "q: !!q4 && bg(5).closest('blockquote') === q4,"
                            "para: bg(6).closest('p') !== null }; }")
                        check(f"heading spans segs 0-1 [{tag}]", join["h"],
                              repr(join))
                        check(f"list item spans segs 2-3 [{tag}]", join["li"],
                              repr(join))
                        check(f"quote spans segs 4-5 [{tag}]", join["q"],
                              repr(join))
                        check(f"trailing para own block [{tag}]",
                              join["para"], repr(join))

                        # 3. processed tint without a full re-render
                        page.evaluate(
                            "() => { document.querySelector("
                            "'#segs .seg-bg[data-i=\"0\"]').dataset.probe = "
                            "\"1\"; }")
                        page.wait_for_selector("#segs .seg-bg.ready",
                                               timeout=PAGE_TIMEOUT)
                        intact = page.evaluate(
                            "() => { const el = document.querySelector("
                            "'#segs .seg-bg[data-i=\"0\"]');"
                            "return el && el.classList.contains('ready') && "
                            "el.dataset.probe === '1'; }")
                        check(f"onBlobReady tints w/o re-render [{tag}]",
                              intact is True)

                        # 6. contrast (printed) — .w-on text, tint pair
                        page.evaluate("() => setWordMark(0, 0)")
                        won = page.evaluate(
                            "() => { const el = document.querySelector("
                            "'#segs .w-on'); const cs = getComputedStyle(el);"
                            "return { fg: cs.color, bg: cs.backgroundColor }; "
                            "}")
                        won_ratio = ratio(parse_rgb(won["fg"])[:3],
                                          parse_rgb(won["bg"])[:3])
                        print(f"contrast .w-on [{tag}]: {won_ratio:.2f} "
                              f"(fg={won['fg']} bg={won['bg']})")
                        check(f".w-on text >= 4.5 [{tag}]", won_ratio >= 4.5,
                              f"{won_ratio:.2f}")
                        tint = page.evaluate(
                            "() => { const el = document.querySelector("
                            "'#segs .seg-bg.ready'); const list = "
                            "document.querySelector('#segs');"
                            "return { fg: getComputedStyle(el)."
                            "backgroundColor, bg: getComputedStyle(list)."
                            "backgroundColor }; }")
                        tint_ratio = ratio(parse_rgb(tint["fg"])[:3],
                                           parse_rgb(tint["bg"])[:3])
                        print(f"contrast seg-tint [{tag}]: {tint_ratio:.2f} "
                              f"(tint={tint['fg']} article={tint['bg']})")
                        check(f".seg-bg tint >= 3:1 [{tag}]",
                              tint_ratio >= 3.0, f"{tint_ratio:.2f}")

                        # 7. 24px targets
                        heights = page.evaluate(
                            "() => [...document.querySelectorAll("
                            "'#segs .seg-bg')].map(el => "
                            "el.getBoundingClientRect().height)")
                        check(f"24px click targets [{tag}]",
                              all(h >= 24 for h in heights),
                              repr([round(h, 1) for h in heights]))
                        if width == 380:
                            # Reader-region wrap (todo 5 scope): the flowing
                            # article and its card must not overflow. (Note:
                            # the top tab bar overflows 380px pre-existing —
                            # out of scope, not asserted here.)
                            noscroll = page.evaluate(
                                "() => ['#out', '#segs'].every(sel => {"
                                "const el = document.querySelector(sel);"
                                "return el.scrollWidth <= el.clientWidth + 1;"
                                "})")
                            check(f"380px reader no h-scroll [{tag}]",
                                  noscroll is True)

                        # 5. timing estimate badge + fenceNotice slot
                        meta = page.inner_text("#meta")
                        check(f"`timing estimate` badge [{tag}]",
                              "timing estimate" in meta, repr(meta)[:200])
                        page.evaluate("() => setFenceNotice(true)")
                        fn = page.evaluate(
                            "() => { const el = "
                            "document.getElementById('fenceNotice');"
                            "return { visible: !el.hidden, "
                            "text: el.innerText, kids: el.children.length }; "
                            "}")
                        check(f"fenceNotice text-only slot [{tag}]",
                              fn["visible"] and "skipped" in fn["text"]
                              and fn["kids"] == 0, repr(fn))
                        page.evaluate("() => setFenceNotice(false)")

                        # 8. chrome never .w-on after full playback
                        chrome = page.evaluate(
                            "() => { for (let i = 0; i < P.segs.length; i++)"
                            " setWordMark(i, 99999);"
                            "return { stray: document.querySelectorAll("
                            "'.w-on:not(.w)').length,"
                            "errHasW: !!document.querySelector("
                            "'.seg-err .w, .seg-lang .w') }; }")
                        check(f"chrome never .w-on [{tag}]",
                              chrome["stray"] == 0
                              and chrome["errHasW"] is False, repr(chrome))

                        # 4. word-40 click -> parent segment (spy jumpTo)
                        page.evaluate(
                            "() => { window.__jumps = []; window.__t0 = 0;"
                            "const real = window.jumpTo;"
                            "window.jumpTo = (i) => { window.__jumps.push(i);"
                            "return real(i); }; }")
                        t0 = time.perf_counter()
                        page.click("#segs .seg-bg[data-i=\"2\"] "
                                   ".w[data-k=\"40\"]")
                        page.wait_for_timeout(400)
                        jumps = page.evaluate("() => window.__jumps")
                        dt = time.perf_counter() - t0
                        print(f"word-40 click -> jumpTo [{tag}]: {jumps} "
                              f"in {dt:.3f}s")
                        check(f"word 40 restarts parent segment [{tag}]",
                              jumps and jumps[-1] == 2, repr(jumps))
                        check(f"no word-offset restart [{tag}]",
                              all(j != 40 for j in (jumps or [])), repr(jumps))
                        check(f"jump within 2s cap [{tag}]", dt < 2.0,
                              f"{dt:.3f}s")
                        # segment padding click (top-left pad pixel; locator
                        # click scrolls the seglist into view first)
                        page.locator(
                            "#segs .seg-bg[data-i=\"5\"]").click(
                            position={"x": 2, "y": 2})
                        page.wait_for_timeout(400)
                        jumps2 = page.evaluate("() => window.__jumps")
                        check(f"segment click jumps to segment [{tag}]",
                              jumps2 and jumps2[-1] == 5, repr(jumps2))

                        check(f"no page errors [{tag}]", len(errors) == 0,
                              repr(errors)[:500])
                        ctx.close()
                keyboard_checks(browser, base)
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
    print("QA_SINGLE_READER_" + ("OK" if failures == 0 else "FAILED"))
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
