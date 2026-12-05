# Voices tab V1 — build plan

The design is `docs/voices-nav-mockup.html`, pane **V1**. That file is three
proposals in one page; **this plan builds only the first one**, and the other two
panes stay unbuilt on purpose.

The mock-up was built from a real snapshot of this machine
(`.cline/evidence/voices-inventory.json`, 71 voice cards, 176 catalogue packs)
and the numbers below are measured, not estimated.

## What V1 is

The current Voices tab with the smallest change set that answers a question the
page cannot answer today. Six changes, all inside the Voices card:

1. **`Show` becomes three states, not two.** Today `<select id="vScope">` offers
   exactly `Installed only` and `All (catalogue)`
   (`static/index.html:1513-1516`). There is no way to say "only what I do not
   have". It becomes a segmented control: `Installed | Not installed | All`.
2. **Engine groups collapse**, and the group header carries its count
   (`Kokoro · 54`). Today `.engine-head` (`:8785-8788`) is a static line.
3. **Language filter becomes chips with counts**, so "is there anything in
   Czech?" is answered without opening a 52-entry dropdown
   (`populateVoiceFilters`, `:8433-8452`).
4. **Sort** by `Recently used | A–Z | Language`. The Quick-tab voice first, then
   the voices in `clipboard.json`'s `voices` map, then each pack's `last_used`.
5. **The four licence rows tuck behind one disclosure** — they are the reason a
   card is ~160 px tall (`voiceCardHtml`, `:8701-8704`).
6. **The voices in use are marked**, and offline/busy become states you can
   see instead of states you infer.

## The one hard rule: the switch drives three lists

`vScope` is not only the voice grid. Its change handler re-renders **all three**
lists on the tab (`:8864-8868`):

```js
$("vScope").addEventListener("change", () => {
  ...
  try { if (PACKS) renderPacks(PACKS); } catch (e) {}
  try { if (MODELS) renderModels(MODELS); } catch (e) {}
});
```

So a third value must be given a meaning for **all** of them, decided once and
written down:

| list | `Installed` | `Not installed` | `All` |
|---|---|---|---|
| voice grid (`:8764-8853`) | installed voices | — (nothing) | installed voices |
| catalogue grid (`:8808-8829`) | — | 171 packs | 171 packs |
| Model packs card (`:7952`) | all packs | missing/partial only | all packs |
| `Details` per-file rows (`:8026`) | unchanged | unchanged | unchanged |

`Not installed` is a **view**, never a state change: it must not hide an
installed voice from the Quick dropdown, must not disable its `Use this voice`
button, and must not touch `clipboard.json`.

The localStorage restore at `:8870-8873` validates only `"all"` and
`"installed"`; a third value needs adding there or the choice silently reverts
on the next page load.

## What V1 must never do

- Move the admin cards. Model packs (`:1410`), Offline summarizer (`:1431`) and
  Mix voices (`:1444`) stay above the voice list. That reordering is V2's job.
- Change any endpoint. No `app.py`, no `packs.py`, no `engines/*` change. This is
  a front-end change inside `renderVoiceGrid` and its neighbours.
- Change the card's actions. `Play sample`, `Use this voice`, and the mix
  `Edit`/`Delete` pair keep their current `data-act` values, so the existing
  wiring at `:8835-8852` still finds them.
- Touch `.wrap`'s 720px width (`:271`). That width is why the problem is visible;
  a patch that quietly widens it hides the fault it is fixing.
- Draw an installed Piper voice twice. `list_voices()` already returns the five
  installed Piper voices, so the catalogue half filters on
  `state !== "installed"` — 176 packs, **171** rows.
- Offer a download while offline. `cataloguePackCardHtml` already receives
  `offline` and `busy`; the new markup must keep using them.

## Tests

`tests/test_voices_tab_v1.py`, following the pattern the tab already uses —
`tests/test_catalogue_ui_wiring.py` is the model, and it is 16 tests that pass in
0.65 s. Two halves:

1. **String checks** against `static/index.html` read at import time
   (`HTML = (ROOT / "static" / "index.html").read_text(...)`).
2. **The logic run for real by node**, skipped when node is missing. Wrap the
   scope/filter/sort block in `/* ==voices-v1-start== */ … /* ==voices-v1-end== */`
   so the test can extract exactly that text and execute it against a fixture,
   the way `test_catalogue_ui_wiring.py:300-315` does.

The fixture must be the measured shape, not a toy: 3 engines
(12 + 54 + 5 = 71 voices, including two `+@` mixes), 176 catalogue packs of which
5 are installed, and a `voices` map with two entries.

Tests that matter more than the rest:

- `installed` draws 71 and zero catalogue rows; `notInstalled` draws 171
  catalogue rows and zero installed ones; `all` draws 71 + 171.
- The three lists all follow the switch (the table above).
- A group header shows its count, and collapsing Kokoro removes 54 cards while
  the header stays.
- The catalogue half excludes the 5 installed Piper packs. This is the assertion
  that caught a real bug in the mock-up.
- The sort puts the Quick voice first, then the in-use voices.
- The licence disclosure wraps all four rows and nothing else moves into it.
- Offline turns every Install into a disabled button, and `busy` still offers
  Cancel.
- The localStorage round-trip accepts the third value.

Run them:

```
.venv\Scripts\python.exe -m pytest tests\test_voices_tab_v1.py -q
.venv\Scripts\python.exe -m pytest -q -m "not slow"
```

The full suite is 138 test files and takes several minutes; `-m "not slow"` is
the fast gate (`pytest.ini:2` defines the marker).

## Done means

- `git diff --stat` shows one file changed: `static/index.html`.
- `pytest tests\test_voices_tab_v1.py -q` is green, and the pre-existing
  `tests/test_catalogue_ui_wiring.py` is still green — its scope-switch contract is
  asserted at lines 45-55 and 123-135, so **expect to update those assertions
  deliberately**, from `Installed only / All` to the three states. Do not delete
  them.
- The app is open on `127.0.0.1:7860` and all three scopes were clicked through.
- `docs/roadmap.html` gains item 20 (18 is the voice library, `:1143-1158`; 19 is
  the Slovak loop, `:1160-1174`), marked shipped, with the measured numbers in
  its "What shipped" paragraph.

# Session prompts

Copy one into a fresh session.

**Shorter route, same outcome.** This plan is already seeded at
`.cline/plans/voices-tab-v1.md` (executable form, todos 0–7 and F1, all anchors
verified 2026-09-26). So a fresh session can simply be:

> `omo-start-work voices-tab-v1`

and the skill will register the work, scaffold its notepads, read the seeded plan
and start todo 0 — no re-research, no second plan. The prompt below is the
equivalent, for when you would rather not rely on the seeded file.

## Prompt

> Read `docs/voices-tab-v1-plan.md` and the **V1** pane of
> `docs/voices-nav-mockup.html`, then build V1. Start by reading
> `docs/voices-tab-v1-plan.md` in full — it carries the decisions this session
> must not re-open.
>
> **What to change.** In `static/index.html`, the Voices card only:
> the `Show` select becomes a three-state segmented control,
> `Installed | Not installed | All`; engine groups gain a collapse toggle and a
> count in their header; the language filter becomes chips with counts; a sort
> control offers `Recently used | A–Z | Language`; the four licence rows tuck
> behind one `<details>`; and the voices named in `clipboard.json`'s `voices` map
> get a badge. Match the mock-up's V1 pane for wording, order and marks, but
> the plan's rules win where they disagree.
>
> **The rule that matters.** `vScope` drives three lists, not one
> (`static/index.html:8864-8868` re-renders `renderPacks` and `renderModels` too).
> The plan's table gives each of the three states a meaning for the voice grid,
> the catalogue grid and the Model-packs card. Implement all of it, and add the
> third value to the localStorage restore at `:8870-8873` or the choice reverts
> on reload. `Not installed` is a view only: it must not hide an installed voice
> from the Quick dropdown, disable its `Use this voice` button, or write to
> `clipboard.json`.
>
> **Do not.** Do not move the Model-packs, Offline-summarizer or Mix-voices cards
> — that is V2's job. Do not touch `app.py`, `packs.py` or `engines/*`. Do not
> change any `data-act` value, so the wiring at `:8835-8852` keeps working. Do not
> widen `.wrap` from 720px. Do not let the catalogue half draw the 5 already
> installed Piper voices: 176 packs must render as **171** rows.
>
> **Tests.** Write `tests/test_voices_tab_v1.py` on the pattern of
> `tests/test_catalogue_ui_wiring.py` (string checks against `static/index.html`,
> then the block marked `==voices-v1-start==`/`==voices-v1-end==` run for real by
> node, skipped when node is absent). Use the measured fixture: 71 voices across
> 3 engines including two mixes, 176 catalogue packs with 5 installed. Assert the
> three states' row counts, that all three lists follow the switch, the group
> counts, the catalogue exclusion, the sort order, and the localStorage
> round-trip. Then update the scope-switch assertions in
> `tests/test_catalogue_ui_wiring.py` (lines 45-55, 123-135) from two states to
> three — deliberately, do not delete them.
>
> **Verify, and show the real output.** Run
> `.venv\Scripts\python.exe -m pytest tests\test_voices_tab_v1.py tests\test_catalogue_ui_wiring.py -q`
> and then `.venv\Scripts\python.exe -m pytest -q -m "not slow"`. Then start the
> app on `127.0.0.1:7860` and click through all three scopes, one collapsed
> group, one licence disclosure, and the offline state. Report what you actually
> saw, including anything that did not work.
>
> When it is green, add roadmap item 20 to `docs/roadmap.html` with the measured
> numbers, and `git diff --stat` must show `static/index.html`,
> `docs/roadmap.html` and the tests — and nothing else.

