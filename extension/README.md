# Supertonic in-page highlight

Lights the sentence and word the Supertonic desktop app is reading, inside
the current web page, using the CSS Custom Highlight API. No DOM mutation.

## Load it unpacked

1. Open `chrome://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and pick this `extension/` folder.

The **Supertonic desktop app must be running** on this machine (it serves
`http://127.0.0.1:7860`). The popup shows Connected / Not connected.

The extension also tells the app how many of the read's sentences it found
on the page. The app has a setting to hide its own reading card when the
page is already showing the words, so there are not two cursors for one
read.

The popup's **Summary length** sets how long a summary is: a fixed number
of sentences (1-10), or a percent of the text's sentences (5-50 %). It is
saved in the app's own settings, so one change applies on every site and in
the desktop app too.

After you reload or update the extension, the tabs that are already open
keep working: the extension puts its scripts into them again, and the old copy
in each page stands down. This is why it asks for access to all sites. Tabs
Chrome does not let extensions touch (`chrome://` pages, the Web Store) are
skipped.

Word positions are estimated from each clip's length. If the app's forced
aligner model is installed, the hotkey reader instead times the words of each
sentence and sends them along (`rows` on the `segment` event), so the
highlight lands on the real word. The first sentence of a read, and any
sentence whose timing is not ready in time, still use the estimate. Nothing is
aligned unless this extension is connected and "word highlight" is on.

The in-page word highlight follows the app's pause key (Ctrl+Alt+P): it
freezes on the word last heard and resumes from there, instead of walking on
past the end of a paused sentence.

## Read the whole article with one action

Three ways, all the same:

- Press **Alt+Shift+R** (change it at `chrome://extensions/shortcuts`).
- Click the extension icon, then **Read this page**.
- Right-click the page, then **Read article with Supertonic**.

The extension finds the main text with Mozilla Readability
(`Readability.js`, Apache 2.0, v0.6.0, see `Readability.LICENSE.md`). It
leaves out menus, ads, sidebars, comments, footers, data tables, footnote
marks and reference lists. The real page is not changed: Readability works
on a copy. The article is then selected on the page, so the highlight
follows it, and the text goes to `POST /api/read-text`. The hotkey reader
reads it like Ctrl+Alt+S, with the same card and the same pause and stop
keys.

The icon shows **ON** when the read started and **!** when it failed. Hover
the icon to see why. If the page has no clear article, the extension reads
your selection instead.

## If nothing highlights

1. Press **Test paint** in the popup first: if that shows nothing, the page
   itself is the problem, not the app.
2. Is the Supertonic desktop app actually running? It serves
   `http://127.0.0.1:7860`; nothing works without it.
3. Open `chrome://extensions`, find this extension, and click the service
   worker's **Inspect** link. Every catch in this extension logs one line
   prefixed `[supertonic]` - that console is the only place to see what the
   background side is actually doing.
4. Open the popup. Its connection line, "last event" age/type, and "matched
   M of N sentences" line say whether the worker is even connected and
   whether the current page's selection was found in the transcript.
5. Four surfaces can never be highlighted, no matter what:
   - Chrome/Brave's built-in **PDF viewer** - a privileged surface, no
     content script runs there.
   - **Canvas-drawn** text - there are no text nodes to put a Range over.
   - **Closed shadow DOM** - out of reach for any content script.
   - Browser-internal pages (`chrome://`, `brave://`, the Web Store) -
     injection is blocked.

Brave is Chromium, so all of the above behaves identically there. Brave
Shields does not affect this extension: the service worker's own `fetch` to
`127.0.0.1` is background-page traffic, not a page request Shields inspects.

## How the highlight finds and times words

Matching (`match.js`, pure text, tested by `tests/test_extension_match_js.py`):

- A word only matches on word edges, so "a" is never found inside "banana".
- A sentence must start near the cursor (600 characters). Only if that finds
  nothing is the rest of the text searched, and then three words in four must
  agree. A missing sentence is skipped; the ones after it still match.
- Every spoken word gets a place on the page. Words the page spells the same
  are pinned first. Words between two pinned ones (a number read out as
  words, a respelling) are spread over the page words between them. So the
  word highlight never goes dark inside a matched sentence.

Timing (`paint.js`):

- The word clock is wall-clock seconds from the app's own stamps: `at` on
  `segment` is when the sound started, `at` on `pause`/`resume` is when the
  key was pressed. Elapsed = (pause time or now) - start. A resume pushes the
  start on by the length of the pause. Event delay between app, server,
  service worker and page does not move the word. Page and app share one PC,
  so they share one clock.
- The app posts now-playing events from one ordered queue
  (`speak_clipboard.post_now_playing`), so `pause` cannot overtake `segment`.
- The word inside a sentence is still an ESTIMATE (characters per word over
  the clip length, `word-estimate.js`). The app sends one duration per
  sentence, not a time per word. Expect an error of a fraction of a word.
  Exact times need the forced aligner; see
  `docs/briefs/hotkey-lane-forced-aligner.prompt.md`.

## Known limits (no highlight there)

- Chrome's built-in **PDF viewer** - a privileged surface, no content script.
- **Canvas-rendered** text - there are no text nodes to put a Range over.
- **Closed shadow DOM** - out of reach for any content script.
- `chrome://` pages and the Chrome Web Store - injection is blocked.
- Cross-origin iframes get the highlight only inside that frame (`all_frames`
  is on); there is no relay across frame boundaries.
