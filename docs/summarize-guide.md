# Summarize Guide

Supertonic TTS can shorten long text into a concise summary before speaking it. You get the key points without listening to every sentence. This guide covers both ways to use summarization, what each setting does, and what to expect.

## What It Does

The summarizer reads your text, picks out the most important sentences, and speaks only those. It works entirely on your PC. No internet needed after the first run.

Short text (fewer than 3 sentences or under 300 characters) passes through unchanged. There is no point summarizing something that is already short.

## Two Ways to Summarize

### 1. The Quick Tab Button

1. Paste or type text into the text box on the **Quick** tab.
2. Click the **Summarize & Speak** button (sits next to the regular Speak button).
3. The button text changes to "Summarizing..." while it works.
4. The summarized text replaces what was in the box, and speech starts automatically.
5. If anything goes wrong, your original text is restored and an error message appears.

That is it. One click does everything.

### 2. The Keyboard Shortcut (Ctrl+Alt+A)

This works from any program, not just the browser.

1. Select text in any application (a browser, a document, an email).
2. Press **Ctrl+Alt+A**.
3. The selected text is copied, summarized, and spoken aloud.
4. If nothing is selected, the shortcut uses whatever is already on your clipboard.

You do not need to open the browser. The hotkey runs in the background. `run.bat` starts both the server and the hotkey listener together.

**Important:** `run.bat` must be running for the hotkey to work. If you started Supertonic some other way, run `run.bat` first.

## Settings

Three settings control how summarization works for every algorithm. Two more live alongside them, and those two only do anything on the online AI lanes. All five are in `clipboard.json` in the Supertonic folder.

### The Settings at a Glance

| Setting | What It Controls | Allowed Values | Default |
|---|---|---|---|
| `summarize_algorithm` | Which summarization method to use | See table below | `lsa` |
| `summarize_ratio` | What fraction of sentences to keep | 0.05 to 0.5 | `0.2` (20%) |
| `summarize_sentences` | Minimum number of sentences in the summary | 1 to 10 | `3` |
| `summarize_length_mode` | Fixed sentence count, or a percent of the text | `fixed`, `percent` | `fixed` |
| `summarize_retries` | Extra attempts after a failed call, online lanes only (`nim`, `google`, `openrouter`) | 0 to 5 | `2` (0 turns retrying off) |
| `summarize_retry_delay` | Seconds before the first retry, then doubled each time, online lanes only | 0.1 to 30.0 | `1.0` |

### How Ratio and Sentences Work Together

The summarizer calculates how many sentences to keep using this rule:

```
count = max(summarize_sentences, max(1, int(total_sentences * summarize_ratio)))
```

The result is capped so it never exceeds the total number of sentences in the original.

**Example:** You have a 10-sentence article. Ratio is 0.2 (20%), sentences is 3 (the default).

- Ratio calculation: 10 x 0.2 = 2 sentences
- Minimum floor: 3 sentences (from `summarize_sentences`)
- Final count: max(3, 2) = **3 sentences**

**Another example:** A 20-sentence article, same settings.

- Ratio calculation: 20 x 0.2 = 4 sentences
- Minimum floor: 3 sentences
- Final count: max(3, 4) = **4 sentences**

So the ratio scales up with longer text, and the sentences setting guarantees a minimum.

That rule is **Fixed** mode, and it holds only for the free summarizers. The AI lanes read `summarize_sentences` and ignore the ratio.

### Percent of the Text (`summarize_length_mode`)

Settings → Summarize → **Length** has two choices:

| Value | What every summarizer is asked for |
|---|---|
| `fixed` (default) | `summarize_sentences` sentences. The free summarizers still use the rule above. |
| `percent` | `summarize_ratio` of the source's sentences, rounded. At least 1, at most 30. |

In percent mode the Sentences slider is greyed out, and the Ratio slider works for the AI lanes too.

**Example:** You copy 10 sentences. Ratio is 20 %. You get **2** sentences. Copy 50 sentences and you get **10**.

The count is made once, in `summarize.target_sentences()`. The server (`/api/summarize`) and the hotkey's free lane both call it, so all lanes ask for the same number. Sentences are counted at `.` `!` `?` `…` and at blank lines.

The AI prompt has no word limit, so the sentence count is the only length control. If a custom prompt does not contain `{sentences}`, the app adds "Write about N sentences." at the end. A word limit that you type into your own prompt still applies, and it can stop a summary before it reaches the count.

### Algorithms

There are 8 extractive summarization algorithms. Each takes a different approach to deciding which sentences matter most. Three AI lanes write new sentences rather than picking existing ones; they are listed separately below this table.

| Algorithm | Name to Use | What It Does |
|---|---|---|
| **LSA** (default) | `lsa` | Finds the main topics by breaking the text into mathematical components. Works well across languages and is the most reliable all-rounder. |
| **LexRank** | `lex-rank` | Treats sentences as a network. Sentences that are similar to many others get high scores. Good for news articles. |
| **TextRank** | `text-rank` | Similar to LexRank but uses a different ranking method (like Google's PageRank for sentences). Picks sentences that connect well to their neighbors. |
| **Luhn** | `luhn` | Scores sentences based on clusters of important (non-stopword) words close together. Simple and fast. |
| **Edmundson** | `edmundson` | Looks at sentence position (first and last sentences get a boost), word frequency, and cue words. A classic approach. |
| **SumBasic** | `sum-basic` | Ranks sentences by the average frequency of their words. Picks the most information-dense sentences first. |
| **KL-Sum** | `kl` | Builds the summary by greedily adding sentences that make the summary most similar to the original text. |
| **Reduction** | `reduction` | Iteratively removes the least important sentence until the summary reaches the target length. |

Three more options write new sentences instead of picking them, so the row above
is only half the list. They are the AI lanes, covered in
[The AI lanes](#the-ai-lanes-the-prompt-is-the-whole-instruction) below.

| Algorithm | Name to Use | What It Does |
|---|---|---|
| **AI (NVIDIA NIM)** | `nim` | Abstractive summaries from NVIDIA's hosted API. Needs an API key. |
| **AI (Google Gemini)** | `google` | Abstractive summaries from Google AI Studio. Needs an API key. |
| **AI (OpenRouter)** | `openrouter` | Abstractive summaries from any of ~450 models behind one OpenRouter key (`sk-or-v1-…`, from openrouter.ai/keys). Model ids look like `maker/model`; default `openrouter/free` (OpenRouter picks a free model). The model list is public, so the picker shows it before you enter a key. On failure it falls back to local LSA with the warning "OpenRouter failed, local fallback: ...". Shares the prompt and the Retries / Retry delay settings with NIM and Google. |
| **Ordered fallback** | `chain` | Tries the lanes in `summarize_chain` order (default OpenRouter, Google, NIM, local, LSA) and returns the first that answers. Lanes switched off are skipped; online lanes with no key are skipped without a request. LSA cannot fail, so keep it last as the free safe stop. The reply adds `chain` and, if any lane failed, `notes`. |
| **AI (offline, on this PC)** | `local` | Abstractive summaries from a local model, no key and no internet. Slower, and the only one that can outlast the hotkey's own 300 s limit. |

LSA is the default because it handles both English and Slovak well and produces consistent results. Try others if you want different emphasis. For example, LexRank tends to favor sentences from the middle of an article, while Edmundson favors the beginning and end.

**Aliases:** Some algorithms have alternate names that also work: `lexrank` (same as `lex-rank`), `textrank` or `text_rank` (same as `text-rank`), `sumbasic` (same as `sum-basic`), `kl-sum` (same as `kl`).

If you type something that is not recognized, the setting silently resets to `lsa`.

### Where Settings Live

Settings are stored in `clipboard.json` in the Supertonic folder. Here is what the relevant section looks like:

```json
{
  "summarize_algorithm": "lsa",
  "summarize_ratio": 0.2,
  "summarize_sentences": 3,
  "summarize_retries": 2,
  "summarize_retry_delay": 1.0
}
```

You can edit this file directly with any text editor. If a value is out of range or missing, Supertonic uses the default instead.

Both the web server (`app.py`) and the hotkey listener (`speak_clipboard.py`) read from the same file, so changes apply everywhere. Restart `read-clipboard.bat` after editing by hand.

The defaults are also defined in two places in the code:
- `clipboard.json` (the hotkey reader's defaults in `speak_clipboard.py`)
- `SETTINGS_DEFAULTS` in `app.py` (the web server's defaults)

Both agree on the same values.

## What to Expect as Result

### Default Behavior (20% Ratio, 3 Sentences Minimum)

With the default settings, Supertonic keeps roughly 20% of the original sentences, but never fewer than 3.

- A 50-sentence article becomes about 10 sentences.
- A 10-sentence paragraph becomes 3 sentences (the floor kicks in).
- A 2-sentence text passes through unchanged (too short to summarize).

### Short Text Passthrough

Text that is already short skips summarization entirely:
- Fewer than 3 sentences, OR
- Fewer than 300 characters

In both cases, the original text is spoken as-is. There is nothing to cut.

### Maximum Length

The summarizer handles up to **5000 characters** per request. If you paste more than that, it is truncated to 5000 characters before summarizing. The truncation tries to cut at a sentence boundary (a period, question mark, or exclamation point), then falls back to a word boundary if needed.

The same 5000-character limit applies to the `Ctrl+Alt+A` hotkey and the web API.

### Language Support

The summarizer works with:
- **English** (`en`)
- **Slovak** (`sk`)
- **Czech** (`cs`) via the Czech tokenizer (since Slovak does not have its own tokenizer)

When your language setting is **Auto (EN/SK)**, the text is classified first to determine whether it is English or Slovak, and the summarizer uses the right tokenizer.

Slovak text is actually tokenized using the Czech tokenizer, because the underlying library does not have a separate Slovak one. This works well in practice since the two languages are closely related.

### Offline Operation

After the first run, the summarizer downloads a small data file called `punkt_tab` from NLTK. This happens once, automatically, and takes a few seconds. The file is saved to your user profile and reused on every run. After that first download, summarization works completely offline.

If the download fails (because you are offline, behind a proxy, or have restricted permissions), you can download it manually:

```
python -c "import nltk; nltk.download('punkt_tab')"
```

The file ends up in `%APPDATA%\nltk_data` on Windows or `$HOME/nltk_data` on Linux/Mac.

### ImportError Fallback

If the `sumy` library is not installed (for example, if `requirements.txt` was not run), the summarizer returns the original text instead of crashing. Speech still works, it just skips the summarization step.

## The AI lanes: the prompt is the whole instruction

`nim`, `google`, `openrouter` and `local` do not pick sentences out of your text — they write
new ones. Three things follow, all measured on `local`
(Qwen3.8-4B-Q4_K_M, 2026-09-11) against the same 1319-character article.

### Ordered fallback: worst-case time is the sum

With `chain`, every failing lane spends its own retries before the next lane is
asked, so the worst case is the **sum** of each failing lane's retry sequence
(up to 240 s each for the online lanes). The hotkey waits up to 300 s for the
whole answer. So the chain stops *starting* any lane except LSA once 60 s have
passed. A lane already running is not cut short, so the limit is softened, not
guaranteed. Switch slow lanes off, or put them after a quick one, if you hit it.

**Privacy:** `openrouter/free` lets OpenRouter pick a free model, and free
providers may log prompts or train on them. Your clipboard text goes to whichever
one it picks. Choose a paid model in the OpenRouter row if that matters.

### `nim`, `google` and `openrouter` retry a failed call, `local` does not

A flaky network is the common case, so the three online lanes try again.
`summarize_retries` (0-5, default 2) sets how many extra attempts they get, and
`summarize_retry_delay` (0.1-30.0 s, default 1.0) how long the first retry waits
before roughly doubling, with a random ±25 % so two machines never retry in
lockstep. `0` turns retrying off and the lanes behave exactly as they did before
the setting existed.

Only flaky failures are retried: HTTP 429, 408, any 5xx, and dropped
connections, socket timeouts and refused connections. A wrong key, a retired
model or an out-of-credit account answers 400, 401, 402, 403, 404 or a 3xx and
fails immediately, with no added waiting. An empty response is not retried
either — that is the model answering badly, not the transport failing.

One whole retry sequence is capped at 240 s in total, which is what stops the
`Ctrl+Alt+A` hotkey (its own client timeout is 300 s, unchanged) from hanging up
while the server works. That cap sits on top of a per-attempt timeout that is
still 180 s, unchanged. It bounds the `nim`, `google` and `openrouter` branches **only**: the
offline `local` lane has its own, longer timeouts and can already take longer
than 300 s on its own. That is pre-existing behaviour of a different lane, not
something the retry change introduced or fixed.

### `summarize_ratio` does nothing here

Ratio means "keep this fraction of the sentences", which only a picker can
obey. The Quick tab disables the slider when an AI lane is chosen. Only
`summarize_sentences` still has an effect.

### The prompt must open with the task, not with rules

`nim_prompt` is the **entire** prompt for all four AI lanes.
`build_prompt()` only fills in `{sentences}` and appends the language line; it
never adds a task. A prompt that lists rules but never says *summarize* leaves
the model with no goal, so it tidies the text and hands it back:

| `nim_prompt` | 1319 chars in | out |
|---|---|---|
| rules only, no task line | | 1129 chars — near verbatim |
| same rules, task line first | | 486 chars, 85 words |

The failure is silent: no warning, no fallback, and ~30 s of normal CPU load.
`summarize_nim.DEFAULT_PROMPT` opens with the task line and carries
`{sentences}`; a custom prompt must do the same.

### Ask for sentences, never for words

The model cannot count words and can count sentences. Three runs each, same
article, same rules:

| The prompt asks for | Words out | Sentences out | Longest sentence |
|---|---|---|---|
| 3 sentences | 81, 96, 87 | 3, 3, 3 | 36, 39, 34 words |
| 60 words | 132, 154, 206 | 5, 7, 8 | 38, 28, 40 words |
| 3 **short** sentences, each under ~20 words | 47, 67, 54 | 3, 3, 3 | 18, 28, 22 words |

A word budget is ignored — 60 asked, 206 delivered. So a "words" slider would
be a dial connected to nothing. The sentence count is the hard limit, and the
way to shorten the result further is to cap the **sentence**, not the total:
"keep every sentence under about 20 words; split a long idea rather than
joining clauses with commas". That is what turned an 83-word summary with a
33-word sentence into a 49-word summary with a 21-word one.

## Troubleshooting

### "punkt_tab not found" Error

**Symptom:** You see `LookupError: Resource punkt_tab not found`.

**Fix:** Run this once:
```
python -c "import nltk; nltk.download('punkt_tab')"
```
Then restart Supertonic.

### Hotkey Does Not Work

**Symptom:** Pressing Ctrl+Alt+A does nothing.

**Checklist:**
1. Is `run.bat` running? The hotkey listener starts with it.
2. Is `enabled` set to `true` in `clipboard.json`? If it says `false`, hotkeys are off.
3. Is another program using Ctrl+Alt+A? If so, change the key in `clipboard.json` under `hotkeys.summarize`. For example: `"summarize": "ctrl+alt+z"`. Then restart `run.bat`.
4. Check Task Manager for `pythonw.exe`. If you have multiple instances, kill the extras.

### Hotkey Conflicts

**Symptom:** Another program reacts when you press Ctrl+Alt+A.

**Fix:** Open `clipboard.json` and change the `summarize` hotkey to something else. Valid keys include letters, digits, function keys (f1-f24), and special keys like `space`, `tab`, or `esc`. You need at least one modifier (ctrl, alt, shift, or win). Example:

```json
"hotkeys": {
  "speak": "ctrl+alt+s",
  "pause": "ctrl+alt+p",
  "stop": "ctrl+alt+x",
  "summarize": "ctrl+alt+z"
}
```

Restart `run.bat` after changing.

### Empty Text

**Symptom:** You press Ctrl+Alt+A but nothing happens.

**Check:** Is there selected text? If not, is there anything on the clipboard? The hotkey reads selected text first, then falls back to the clipboard. Both must be empty for nothing to happen.

### Summary Seems Wrong

If the output does not look right, try a different algorithm. LSA works well for most text, but some articles suit other methods better. For example, news articles often summarize well with `lex-rank`, while opinion pieces may benefit from `edmundson`.

You can also adjust the ratio. Set it lower (like 0.1) for a very tight summary, or higher (like 0.4) to keep more detail.

### Summary Is Nearly as Long as the Original

On an AI lane this is almost always the prompt, not the model. Print it and
look at the first line:

```bash
curl -s http://127.0.0.1:7860/api/settings
```

It must start with `Summarize ...` and contain `{sentences}`. A prompt that is
only a list of rules produces a near-verbatim copy — see "The AI lanes" above.

### Settings Not Taking Effect

If you edited `clipboard.json` by hand and the changes did not apply, restart `read-clipboard.bat` (or just restart `run.bat`). The hotkey reader loads settings when it starts.

The web page sliders take effect immediately, but the summarization settings are only in `clipboard.json`, not on the slider panel. Edit the file directly.

## Quick Reference

| Topic | Details |
|---|---|
| Hotkey | **Ctrl+Alt+A** (select text first, or use clipboard) |
| Web button | **Summarize & Speak** on the Quick tab |
| Default algorithm | `lsa` |
| Default ratio | `0.2` (keep 20% of sentences) |
| Default minimum | `3` sentences |
| Retry count | `summarize_retries` = 2 (0-5); online lanes only, 0 turns it off |
| Retry delay | `summarize_retry_delay` = 1.0 s (0.1-30.0); online lanes only |
| Retry scope | `nim`, `google` and `openrouter` only. Whole sequence capped at 240 s; per-attempt timeout 180 s. Not the offline `local` lane |
| Short text passthrough | Under 3 sentences or under 300 characters |
| Max input | 5000 characters |
| Languages | English, Slovak, Czech tokenizer |
| Settings file | `clipboard.json` |
| Offline | Yes, after first `punkt_tab` download |
| Library | `sumy[lsa]>=0.13.0` (from `requirements.txt`) |
