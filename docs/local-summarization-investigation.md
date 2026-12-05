# Local summarization: can a small LLM replace the Gemini lane?

**Date:** 2026-09-11. **Verdict:** yes for quality, no for speed — on *this* machine.
A 1.7B model on CPU writes a real abstractive summary in 26–33 s. Gemini answers in
seconds. Everything below is measured on this laptop, not quoted from a benchmark.

## 1. What is there today

`/api/summarize` in `app.py` already has three lanes:

| lane | module | what it is |
|---|---|---|
| `lsa` and friends | `summarize.py` | **sumy** — extractive. Picks whole sentences out of the text. Never rewrites. |
| `nim` | `summarize_nim.py` | NVIDIA NIM, OpenAI-shaped `POST /v1/chat/completions` |
| `google` | `summarize_google.py` | Gemini `generateContent` |

`summarize_nim.build_prompt(lang, sentences, prompt)` builds the prompt for **both**
AI lanes. A fourth lane can reuse it unchanged.

Why sumy feels unreliable is structural, not a tuning problem. LSA / LexRank /
TextRank score the sentences that are already there and return the top N verbatim.
There is no compression and no rewriting, so:

- the answer is always as wordy as the original sentences;
- a badly written source gives a badly written summary;
- whole sections get dropped with no signal that they were dropped.

Fine-tuning is not the missing piece. sumy has nothing to fine-tune — the algorithms
are unsupervised linear algebra over word counts.

## 2. The machine

| | |
|---|---|
| CPU | AMD Ryzen 7 5800H, 8 cores / 16 threads |
| RAM | 16 GB total, **1.5 GB free** during the tests |
| GPU | AMD Radeon Vega (integrated, Cezanne). No discrete GPU. |
| Disk | **C: 3.3 GB free**, Z: 24 GB free |
| Already installed | Ollama 0.33.3, with `qwen3.8-4b-distill` (2.8 GB) and `qwen3.8-9b-distill` (5.8 GB) already pulled |

Two constraints that decide the whole design:

- **C: is nearly full.** New models must go to `Z:\ollama-models` via `OLLAMA_MODELS`.
- **There is no usable GPU for an LLM.** Measured, not assumed — see next section.

## 3. The iGPU is slower than the CPU. Do not use it.

Ollama hides the Vega by default:

```
msg="dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1"
     library=Vulkan name=Vulkan0 description="AMD Radeon(TM) Graphics"
```

With `OLLAMA_VULKAN=1 OLLAMA_IGPU_ENABLE=1` it is detected with 7.9 GiB of shared
memory and loads **34/34 layers**. It is still the wrong choice:

| `qwen3.8-4b-distill`, 3.3 KB input | prompt t/s | generate t/s |
|---|---|---|
| CPU | 44.4 | **7.9** |
| iGPU (Vulkan, all layers) | 52.9 | **6.5** |

Prompt processing gains 19 %. Generation *loses* 18 %, and generation is where the
time goes. This matches the public numbers for Vega-class iGPUs: they help prefill a
little and do nothing for decode, because both are limited by the same shared DDR4.

The TTS side keeps its DirectML iGPU path. An LLM lane on CPU does not fight it.

## 4. Measurements

Same prompt every time — the app's own `DEFAULT_PROMPT` via `build_prompt`,
`temperature 0.3`, `num_ctx 8192`, thinking off. Wall time is end to end.

| model | text | wall | prefill | generate | output |
|---|---|---|---|---|---|
| `qwen3.8-4b-distill` (2.8 GB) | EN 3.3 KB, cold | 63 s | 44 t/s | 7.9 t/s | 160 w |
| `qwen3.8-4b-distill` | EN 3.3 KB, warm | 18 s | cached | 8.1 t/s | 110 w |
| `qwen3.8-4b-distill` | EN 10 KB | 79 s | 35 t/s | 7.9 t/s | 83 w |
| `qwen3.8-4b-distill` | SK 2.1 KB | 54 s | — | 7.2 t/s | 147 w |
| **`qwen3:1.7b` (1.3 GB)** | EN 3.3 KB | **31 s** | 100 t/s | 18.3 t/s | 141 w |
| **`qwen3:1.7b`** | EN 10 KB | **26 s** | 153 t/s | 14.8 t/s | 140 w |
| **`qwen3:1.7b`** | SK 2.1 KB | **33 s** | 110 t/s | 16.5 t/s | 122 w |
| sumy LSA (today) | EN 3.3 KB | 8.9 s | — | — | 147 w |

For reference: the NIM lane was measured at 16 s, and its timeout is already 180 s.

## 5. Quality

**English, 1.7B and 4B — both genuinely good.** Real rewriting, not sentence picking.
Both correctly compressed a 3.3 KB central-bank story into four sentences that
carried the rate, the split vote, the reason for the split and the market reaction.

**Slovak — the 4B is clearly better.** Both wrote correct Slovak with correct
diacritics and neither translated. But the 1.7B slipped twice in one paragraph:
`na ciela` (should be `na cieli`) and `tri z členov` (should be `traja z členov`).
The 4B made no grammar errors.

**Three real faults, found in the runs above:**

1. **Small hallucinations.** On the 10 KB English text the 4B wrote "mid-2025" where
   the source said "middle of next year". The Slovak run wrote "do polovice roka 2027"
   for the same phrase. Dates that are relative in the source get invented.
2. **The 100-word rule is ignored.** The prompt says "strictly under 100 words".
   Outputs were 83–160 words. Gemini obeys this; small local models do not.
3. **The first call after a restart pays a model load.** 63 s vs 18 s for the same
   text. Ollama keeps the model for 5 minutes by default.

None of these is worse than what sumy does today. Sumy simply dropped two whole
sections of the same article without a word.

## 6. What was rejected, and why

| option | why not |
|---|---|
| llama.cpp with Vulkan, built here | Vulkan on this Vega is slower than the CPU (section 3). The extra build and the extra binary buy nothing. |
| `onnxruntime-genai` + DirectML | Would reuse the venv's DirectML. Same iGPU, so same ceiling — and it adds an ONNX model format, a second download pipeline and a known DirectML-crashes-on-AMD history (Kokoro already hits this). |
| BART / DistilBART / Pegasus ONNX (~400 MB) | Fast and small, but English only, 1024-token input cap, and 2019-era news-wire style. It is not "like an LLM summary". |
| A 8–9B model (`qwen3.8-9b-distill`, already on disk) | ~3.5 t/s on this CPU, so 2–3 minutes per summary. Published benchmarks also show 8B losing to 4B on this exact task at 4-bit. |
| Ollama on the iGPU as the default | `OLLAMA_IGPU_ENABLE=1` is off for a reason. Measured slower. |

## 7. Recommendation

Add a fourth lane. Do **not** remove the Gemini lane.

- **New module `summarize_local.py`**, a near copy of `summarize_nim.py`: same
  `build_prompt`, same `_truncate`, `POST http://127.0.0.1:11434/api/chat`,
  `"think": false`, `options.num_ctx 8192`, `options.num_predict 200`, its own
  `LocalError`. No new dependency — `urllib` only, like the other two.
- **Register `"local"`** in `_clamp_summarize`'s algorithm set, in
  `SummarizeRequest`, and in the Quick tab's Summarization card.
- **Default model `qwen3:1.7b`**, with `qwen3.8-4b-distill` offered as the "better
  Slovak, slower" choice.
- **Health check before use.** If nothing answers on 11434, fall back to `lsa` with a
  warning, exactly as the `nim` and `google` lanes already fall back.
- **Run it in the jobs lane, not inline**, for anything over ~4 KB. `jobs.py` already
  exists for work that takes a while.
- **Keep the model on Z:.** `OLLAMA_MODELS=Z:\ollama-models`. C: cannot take another
  gigabyte.
- **Tighten the prompt for this lane.** "Under 100 words" is ignored; a hard
  `num_predict` cap is the only thing that actually holds.

Honest summary of the trade: local costs about **26–33 seconds instead of a few
seconds**, and loses a little accuracy on relative dates. It gains: no API key, no
network, no quota, no cost, and it works offline — which is the same argument
`SUPERTONIC_OFFLINE=1` already makes for the TTS side.

## 8. How to reproduce

```bash
# start the server, models on Z:
OLLAMA_MODELS='Z:\ollama-models' "$LOCALAPPDATA/Programs/Ollama/ollama.exe" serve
```

```bash
OLLAMA_MODELS='Z:\ollama-models' "$LOCALAPPDATA/Programs/Ollama/ollama.exe" pull qwen3:1.7b
```

The bench script used for every row above is in the session scratchpad at
`bench.py`; it imports `summarize_nim.build_prompt` so the prompt is the app's own.

---

# Round 2: the options nobody had looked at

Same laptop, same prompt, same three texts. Everything below is measured here.
Four ideas were tested. **Two work, two do not.**

## 9. LFM2 — a non-transformer built for CPUs. Fast. Cannot do Slovak.

Liquid AI's LFM2 is not a transformer. It is short convolutions with a few
attention layers, searched against real CPU latency. The claim is 2x decode and
prefill on CPU against Qwen3. **The claim is true on this machine.**

| model | generate | vs `qwen3:1.7b` |
|---|---|---|
| `LFM2.5-1.2B-Instruct` (730 MB) | **32.7 t/s** | **1.9x faster** |
| `LFM2-2.6B` (1.5 GB) | 14.5 t/s | 0.8x |
| `qwen3:1.7b` (1.3 GB) | 17.3 t/s | 1.0x |

Wall time for the 3.3 KB English text: LFM2.5-1.2B **12 s**, `qwen3:1.7b` 22 s.

And yet it is rejected, for one reason:

- **LFM2-1.2B English is too thin.** It dropped every number — no 2.1 %, no
  2.3 %, no nine percent. On the 10 KB text it produced 49 words of nothing:
  "signaling continued caution in inflation management".
- **LFM2-2.6B English is the best of any model tested.** It was the only one to
  catch the balance-sheet runoff *and* the transparency change. Too long (161–210
  words) and it repeated the 4B's "mid-2025" invention.
- **Slovak is broken at both sizes.** Not weak — broken. LFM2-2.6B wrote
  `zakočujúc série odměných inflácie začaláky`, mixing invented Czech and Polish
  words, and claimed the bank cut inflation rather than held the rate. Unusable.

This app speaks Slovak and English. A model that cannot write Slovak cannot be
the summarizer, however fast it is. If the app were English-only, **LFM2-2.6B
would be the recommendation.**

`granite-4.0-h-1b` (IBM, hybrid Mamba-2, Apache 2.0) is the same bet and was not
pulled — it has the same multilingual problem, and llama.cpp's hybrid path is
still the less-optimised one.

## 10. Thread count: a free 48 % on prefill

Ollama does not use all 16 threads by default.

| `qwen3:1.7b`, EN 3.3 KB | wall | prefill | generate |
|---|---|---|---|
| default | 30 s | 94 t/s | 17.3 t/s |
| `num_thread: 8` | 23 s | 105 t/s | 19.0 t/s |
| **`num_thread: 16`** | **22 s** | **139 t/s** | 17.1 t/s |

Prefill gains 48 %, decode does not move — decode is memory-bound, prefill is
compute-bound. Long text is mostly prefill, so **always pass `num_thread: 16`**.

## 11. N-gram speculative decoding: tested, and it fails

The idea was good. A summary reuses names, numbers and phrases from the source,
so llama.cpp's `--spec-type ngram-simple` should be able to draft tokens straight
out of the prompt — free speed, no draft model, no extra memory.

It does not work here:

```
draft acceptance = 0.10417 (25 accepted / 240 generated)
```

**10 % acceptance.** Generation stayed at 17.3 t/s against a 17.5 t/s baseline.
Below roughly 60 % acceptance, speculation costs more than it saves.

The reason is the point of the feature: a good abstractive summary *rewrites*.
It does not copy runs of eight tokens out of the source, so there is nothing to
draft. Speculative decoding pays off on code and boilerplate, not on this.

Tested with `llama-server` b10909 (`Z:\llamacpp\b`), because Ollama does not
expose `--spec-type`.

## 12. Streaming: the win this app is already built for

The summary does not have to be finished before it is useful. This is a TTS app.
It already plays sentence by sentence. So speaking can start at the **first
sentence**, not the last.

| text | full answer | first sentence ready | wait cut by |
|---|---|---|---|
| EN 3.3 KB | 17.7 s | **7.5 s** | 58 % |
| EN 10 KB | 41.0 s | **24.7 s** | 40 % |
| SK 2.1 KB | 30.8 s | **16.4 s** | 47 % |

Nothing new has to be built downstream — `speakText` already takes sentences one
at a time. The summary lane just has to hand them over as they arrive instead of
waiting for the whole string.

## 13. Hybrid: sumy is a bad summarizer and a good filter

The old extractive code does not have to be thrown away. Point it at the *input*
instead of the output: cut the text to its 40 % most central sentences, then let
the LLM write from that.

| EN 10 KB | prompt tokens | wall |
|---|---|---|
| full text → LLM | 2188 | 38.8 s |
| **lex-rank 0.4 → LLM** | **1031** | **22.9 s** (1.8 s filter + 21.1 s LLM) |

**41 % faster, and the summary did not get worse.** The hybrid run kept more
numbers than the full run — the rate, both inflation figures, the split vote, the
40 %-from-70 % move, the transparency change.

This works because prefill is over half the cost on long text and the filter is
almost free (1.8 s, pure CPU, no model).

## 14. Revised recommendation

Keep `qwen3:1.7b` as the local model — it is the only tested model that is fast
*and* writes correct Slovak. Then stack the three wins:

1. `num_thread: 16` — free.
2. **lex-rank pre-pass at ratio 0.4** for any input over ~4 KB — 41 % off long text.
3. **Stream the answer** into the existing sentence player — another ~45 % off the
   perceived wait.

Measured end state, 10 KB of English: first spoken sentence at roughly **12 s**
instead of 41 s. For 3.3 KB: roughly **7 s**.

That is still not Gemini's couple of seconds. It is close enough to be a real
choice rather than a fallback.

Rejected in round 2: LFM2 (no Slovak), Granite Nano (same problem), n-gram
speculation (10 % acceptance), a separate draft model (needs a matched pair and
the RAM this laptop does not have).

### Left on disk by this investigation

| path | size | keep? |
|---|---|---|
| `Z:\ollama-models\...\qwen3\1.7b` | 1.3 GB | **yes** — the recommendation |
| `Z:\ollama-models\...\LFM2.5-1.2B-Instruct-GGUF` | 0.7 GB | no, safe to delete |
| `Z:\ollama-models\...\LFM2-2.6B-GGUF` | 1.5 GB | no, unless the app goes English-only |
| `Z:\llamacpp\b` | 63 MB | only needed to re-test speculation |

---

# Round 3: the sub-1B field, measured

Community first this time. Two claims dominate the 2026 forums:

- r/LocalLLM, March 2026: *"Qwen 3.5 0.8b is the only answer at this point."*
- r/LocalLLaMA, April 2026: *"IBM's Granite models ... exhibit good summarization
  competence for their size"*, and *"Small models lose recall past ~4k even when
  the context claims 128k. Chunk into ~2k."*

IBM's own `granite-4.0-350m` card warns of the failure this round found:

> smaller models might exhibit increased susceptibility to hallucination ... by
> **copying text verbatim** ... due to their reduced sizes and memorization
> capacities. This aspect is currently an active area of research.

The ACL work on dataset extractivity says the same thing more sharply: once a
small model starts copying it **keeps** copying, and stops selecting what matters.

**`qwen3.8` does not publish a small size.** Its only tag is 27B. The newest
generation with a tiny checkpoint is `qwen3.5`, at `0.8b` and `2b`.

## 15. Faithfulness, 3 runs each, two different articles

The test is not "does it read well". It is **does it invert a fact**. Article 1:
the bank **held** the rate and the euro **appreciated**. Article 2: the drug
**failed** but **did** clear amyloid.

| model | size | avg | got the key fact right | inversions in 3 runs |
|---|---|---|---|---|
| `LFM2.5-350M` | 229 MB | **2 s** | 1/3 | 5 — said "**raised** interest rates" every run |
| **`granite4:350m`** | 708 MB | 8 s | **3/3** | **none** |
| `qwen3:0.6b` | 522 MB | 8 s | 0/3 | 4 — "**cut** its rate", "**weaker** euro" |
| `qwen3.5:0.8b` | 1.0 GB | 13 s | 1/3 | 2 — "**lowered** interest rates" |
| `qwen3:1.7b` (control) | 1.4 GB | 14 s | **3/3** | **none** |

On article 2 all three survivors got the outcome right 3/3.

**The forum favourite lost.** `qwen3.5:0.8b` inverted the rate decision in two
runs out of three. Measured on this task it is not usable. `qwen3:0.6b` was
worse — it never once said the rate was held.

## 16. Why `granite4:350m` is right: because it barely writes

The catch is real, and it is the one IBM warns about. Measured as the share of
the summary's 8-word runs that appear **word for word** in the source:

| model | copy rate | compression | verdict |
|---|---|---|---|
| `granite4:350m` | **27.9 %** | 2.5:1 | selects and lightly edits |
| `qwen3:0.6b` | 9.6 % | 2.7:1 | rewrites — and gets facts wrong |
| `qwen3:1.7b` | 5.1 % | 3.6:1 | genuinely abstractive |

On the **10 KB** text `granite4:350m` stopped summarising altogether and
reproduced the source verbatim for 330 words until it hit the token limit. The
lex-rank pre-pass to 4.3 KB did not fix it.

Its Slovak "works" for the same reason — it copied the Slovak source back
unchanged, so it cannot write bad Slovak because it barely writes at all.

So `granite4:350m` is **not a small Gemini. It is a much better sumy** — it picks
the right sentences, stitches them smoothly, and never inverts a fact. That is a
real upgrade on LSA. It is not the same product as an abstractive summary.

## 17. Answer to "can English go local on a really tiny model?"

**Half yes.** There is exactly one safe sub-1B model, and it buys 6 seconds.

| | `granite4:350m` | `qwen3:1.7b` |
|---|---|---|
| size | 708 MB | 1.4 GB |
| EN 3.3 KB | 8 s | 14 s |
| facts | never wrong in 6 runs | never wrong in 6 runs |
| style | 28 % verbatim, 2.5:1 | 5 % verbatim, 3.6:1 |
| Slovak | copies it back | writes it |
| long input | **breaks — copies the source** | fine |

Six seconds is not worth two models, two downloads and a language switch when the
1.7B is correct in both languages and actually rewrites.

**Recommendation unchanged: one model, `qwen3:1.7b`, for both languages.**

Offer `granite4:350m` as an optional **"fast English"** setting for users who want
the speed and accept a near-extractive result — and gate it to inputs under about
4 KB, because past that it copies. The per-language map that the app already uses
for voices (`voices: {"en": ..., "sk": ...}`) is the right shape if that setting
is ever added.

Rejected in round 3: `qwen3.5:0.8b` and `qwen3:0.6b` (invert facts),
`LFM2.5-350M` (inverts facts, 2 s but useless), `granite4:1b` (6.6 t/s — slower
than the 1.7B, and thin).

---

# Round 4: what the live indexes threw up — and a new English winner

This round started from **today's indexes**, not from blog posts. Four sources,
all machine-readable, all worth re-checking later:

| what | where |
|---|---|
| HF trending right now | `https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore&direction=-1&limit=25` |
| HF models tagged summarization | `https://huggingface.co/api/models?pipeline_tag=summarization&sort=downloads&direction=-1` |
| community summarizer fine-tunes in GGUF | `https://huggingface.co/api/models?search=summar&filter=gguf&sort=downloads` |
| Ollama newest / most popular | `https://ollama.com/library?sort=newest` and `?sort=popular` |

What they surfaced that earlier rounds had missed: **`openbmb/MiniCPM5-2B`**
(HF's #1 trending model, Apache 2.0), **`granite4.2:3b`** (a newer Granite than
the one that won round 3), and **`Mixture-Summarizer-Qwen3.5-2B`** — a community
fine-tune built specifically for summarization, which is exactly the "custom
made" case worth checking.

Rejected on size before testing: `laguna-xs-2.1` (33B MoE), `muse-glimmer` and
`nemotron-3.5-lightning` (30B MoE), `ornith-1.5` (9B+). All are ~3B *active* and
would decode fast, but the weights do not fit the free space on this machine.

## 18. Same trap harness, 6 runs each, two articles

| model | size | avg | words | verbatim | facts right | Slovak |
|---|---|---|---|---|---|---|
| **`MiniCPM5-2B`** | 1.6 GB | **10 s** | **66** | **0.9 %** | **6/6** | broken |
| `Mixture-Summarizer-Qwen3.5-2B` | 1.2 GB | 24 s | 150 | 1.3 % | 6/6 | English-only by design |
| `granite4.2:3b` | 2.2 GB | 26 s | 130 | 5.5 % | 6/6 | usable but **62 s** |
| `qwen3:1.7b` (control) | 1.4 GB | 14 s | 122 | 5.1 % | 6/6 | good |

Three things fell out of this.

**MiniCPM5-2B beats everything tested on English.** It is faster than the 1.7B,
half the length, five times less verbatim, and it is the **only** model in this
whole investigation that actually obeyed "strictly under 100 words". Six runs,
two articles, zero inverted facts.

**It does not collapse on long input** — the failure that killed `granite4:350m`.
On the 10 KB text, three runs: 69–78 words, 8–14 % verbatim, correct every time,
7–8 s warm. `qwen3:1.7b` needs 26–30 s and writes 140 words for the same text.

**The purpose-built summarizer lost to the general model.** The
`Mixture-Summarizer-Qwen3.5-2B` fine-tune is accurate and abstractive, but it is
2.4x slower and 2.3x wordier than MiniCPM5-2B. Being trained on the task did not
beat being a better base model. Worth knowing before chasing more fine-tunes.

**Slovak stays the dividing line.** MiniCPM5-2B is English + Chinese; asked for
Slovak it wrote `znížila úrokovú sadzbu` — claiming the bank *cut* the rate —
plus invented words (`táčkavši`, `nadálež`) and Polish/Czech letters.
`granite4.2:3b` writes real Slovak but takes 62 s.

## 19. This changes the recommendation: split by language after all

Round 3 rejected a per-language split because the tiny English model saved only
6 seconds and copied instead of writing. **MiniCPM5-2B is not that trade.** It is
faster *and* better than the bilingual model on English.

| language | model | why |
|---|---|---|
| **English** | `MiniCPM5-2B` (1.6 GB) | 10 s, 66 words, 0.9 % verbatim, holds up at 10 KB |
| **Slovak** | `qwen3:1.7b` (1.4 GB) | the only tested model that writes correct Slovak at usable speed |

3.0 GB on disk for both. The app already keeps a per-language map for voices —
`voices: {"en": ..., "sk": ...}` — and a `summarize_models` map keyed the same
way is the same shape, resolved after `detect_lang`, with the same rule that
`auto` is never a key.

Stacked with the round-2 wins (16 threads, lex-rank pre-pass, streaming), English
should reach a first spoken sentence in roughly **4–5 seconds**.

## 20. Where to look next time

Re-run the four index URLs above. The signal that matters is a **new small base
model trending**, not a new summarizer fine-tune — round 4 showed the base model
wins. Check the model card's `language:` field first: it is what decides whether
a candidate can serve the Slovak lane or only the English one.

---

# Round 5: Reddit, YouTube, and a harness so this never needs guessing again

## 21. What Reddit says about MiniCPM5-2B — including the part that disagrees with me

Round 4 made MiniCPM5-2B the English pick. The forums are more sceptical, and the
objections are worth recording rather than hiding:

- **A CPU-only tester rejected it.** r/LocalLLaMA, 2026-09-08: *"I tried MiniCPM5
  2B Q8; it runs at about 6 t/s without vision but makes a lot of mistakes... It
  felt pointless compared to the MoE Qwen3.6 35B Q2_XXS, which runs at 3 t/s but
  delivers much more impressive results."*
- **Release day scepticism.** *"I have a slight feeling that this is benchmaxxed."*
- **The headline score does not reconcile.** Independent Artificial Analysis
  Intelligence Index puts it at **14–15**; OpenBMB's own launch post claims **23**.
- **The 53.9 average is vendor-chosen.** It is OpenBMB's own comparison set, and
  Qwen3.5-4B still wins MATH-500, SWE-bench Pro and Terminal-Bench in that table.
- **English and Chinese only** — which is exactly the Slovak failure measured here.

**Does that overturn round 4? No, and here is why.** That tester ran Q8 (I ran
Q4), judged general and coding work, and compared against a 35B MoE. This app
asks one narrow question: compress text it is handed, without inverting a fact.
Measured on that task, over two articles and nine runs, MiniCPM5-2B did not
invert anything. A 2B can be bad at agentic coding and good at compression; those
are different claims and the forum report does not test mine.

What the scepticism *does* buy is the right posture: treat the vendor numbers as
a reason to test, never as a result. Which is what section 23 is for.

Also surfaced and rejected: **BitNet b1.58 2B-4T**. Someone else's CPU benchmark
(InfraDiaries, March 2026) measured 35 tok/s and 1.33 GB RAM — excellent — but
**4/10 on their own proxy task suite**, with repetition on longer generations.
Fast and unreliable is the wrong trade for this.

## 22. YouTube: four videos, and how much substance each actually had

The brief was to check whether the titles are hooks. Transcripts read in full:

| video | real testing? | verdict |
|---|---|---|
| *"I Tested 11 Best Local LLMs (April 2026)"* (BlueSpork) | **yes, rigorous** | Fresh session per test, temp 0, top_p 1.0, identical system prompt, 5 categories, named failure modes. **But every model is 15B–35B on a 3090, and none of the tests is summarization.** Good method, wrong size class. |
| *"MiniCPM5 2B: SOTA or Scam?"* (Fahd Mirza, Sept 2026) | yes, small | Actually runs the model — an Oracle SQL bug, a history question, an HTML animation. Flags **verbosity and slow reasoning vs Qwen**. Three prompts on a 48 GB GPU. Directionally useful, not evidence. |
| *"I tested 3 local AI models. The smallest one won."* (Joyce Lin) | barely | Three generic prompts, one run each, judged by *"I like Gemma's the best"*. Year-old models. An honest beginner tutorial wearing a benchmark title. |
| *"Best AI LLM's To Run On Your PC In May 2026!"* (TeckyTalkAI) | **no** | **Zero original testing.** It reads Reddit threads and model cards aloud, delivers a "verdict" from other people's numbers, and stops mid-video for a sponsor read. Pure hook. |

**The pattern is the finding.** Every title promises a verdict. The one video
with real method tests a size class this laptop cannot run. Not one of the four
tested summarization, and not one tested CPU-only inference. **YouTube was the
weakest of every source used in this investigation** — worse than Reddit, far
worse than the HuggingFace and Ollama APIs. Do not spend time there again.

## 23. The better approach: stop reading, start running

Rounds 1–4 were hand-built scripts in a scratch folder. That is now
`scripts/bench_summarizers.py`, with its fixtures in
`tests/fixtures/summarize/`:

```
.venv/Scripts/python.exe scripts/bench_summarizers.py \
    --texts tests/fixtures/summarize --models qwen3:1.7b,hf.co/openbmb/MiniCPM5-2B-GGUF
```

```
model                                      wall  words   copy%     traps  failures
qwen3:1.7b                                  17s    118    3.2%      6/6   clean
hf.co/openbmb/MiniCPM5-2B-GGUF              16s     65    1.1%      4/6   ecb_hold_sk:'znížila úroko...
```

It reproduces the whole investigation in one command, and it caught MiniCPM5's
Slovak inversion without anyone reading the output.

**The traps are the idea.** Each text carries a `<name>.traps.json` of regexes
that must and must not appear. Every model tested here wrote fluent, confident,
plausible prose; the ones that failed did so by *inverting a fact*, and reading
the summaries never caught it — a regex for "said it cut the rate" caught it
every time. Add a text, write the two or three facts a wrong summary would get
backwards, and the harness does the rest.

`copy%` is the second half. It is what exposed `granite4:350m` reproducing a
10 KB source verbatim while looking, sentence by sentence, like a good summary.

### Where the evidence should come from next time, ranked

1. **This harness, on your own texts.** Everything else is a shortlist generator.
2. **HuggingFace and Ollama APIs** (§20) — machine-readable, current, no opinions.
3. **Reddit** — useful for failure modes and for the counter-argument, never for a
   verdict. Check what hardware and quant the reporter used before believing it.
4. **YouTube** — skip.

### The eval set this should grow into

`history.jsonl` already stores every summary the app makes, with the source text
beside it. Today it holds 14 rows and the AI ones are 43-character test strings,
so it is not usable yet. Once the local lane ships and real use accumulates, the
best possible test set for this app is **the user's own texts with the Gemini
output already stored next to them** — no synthetic articles, no borrowed
benchmark. Point `--texts` at an export of those and the harness answers
"is local good enough for *my* reading?" directly.

(The harness deliberately has **no** judge-model call. Sending the user's texts
to an external API to score them is a decision for the user, not a default.)

## 24. Cold start: from "not in memory" to the first spoken word

Measured 2026-09-11 on the TTS laptop (15.4 GB RAM, models on `Z:`, an NVMe
SSD), streaming `/api/chat`, `num_thread: 16`, `think: false`. "Cold" is real:
the Windows file cache was emptied before each A row by reading ~15 GB of
unrelated files off `Z:`, so the model really came from disk.

| case | what it means | load | prefill | 1st token | 1st sentence | total |
|---|---|---|---|---|---|---|
| **MiniCPM5-2B**, English, 3.4 KB ||||||
| A | cold disk **and** cold RAM | 7.5 s | 8.2 s | **15.7 s** | **16.5 s** | 22.1 s |
| B | unloaded, but file cache warm | 3.6 s | 8.2 s | 11.9 s | 12.7 s | 17.1 s |
| D | loaded, new text (2.2 KB) | 0.0 s | 4.1 s | **4.2 s** | **5.6 s** | 9.8 s |
| **qwen3:1.7b**, Slovak, 2.3 KB ||||||
| A | cold disk **and** cold RAM | 5.9–8.4 s | 7.0–7.9 s | **12.8–16.4 s** | **15.9–19.6 s** | 31–36 s |
| B | unloaded, but file cache warm | 2.3–6.1 s | 7.2–7.6 s | 9.6–13.8 s | 12.6–17.0 s | 33–36 s |
| D | loaded, new text (2.2 KB) | 0.0 s | 3.2 s | **3.3 s** | **4.9 s** | 12.1 s |

Two findings decide the design.

**Loading is not the expensive half.** A 1.5 GB model reads off the NVMe in
6–8 seconds, but the prompt prefill costs 7–8 seconds on top of it — the same
order. Cutting model size would therefore buy far less than the table suggests;
cutting *input* size buys more, which is what §13's lex-rank pre-pass already
does.

**A warm model never pays either cost twice, and the fix is one call.** An
`/api/chat` POST with `"messages": []` and `"keep_alive": "30m"` loads a model
without generating anything: 5.9 s for MiniCPM5-2B and 2.4 s for qwen3:1.7b
from cold, after which `ollama ps` shows both resident at 1.8 + 1.9 GB. Fire it
when the app starts, or when the Summarization card is expanded, and every real
request starts at row D.

**The C row is a trap, so it is not in the table.** Re-sending the *same* text
to a loaded model reported a 0.1 s first token, because Ollama reuses the KV
cache for an identical prefix. No real request repeats a text. Row D re-measures
the same case with a text the model has not seen, and that is the honest warm
number: 3.3–4.2 s to the first token.

**What the user would feel.** Worst case — first summary after a reboot, nothing
preloaded — is about **16 s of silence before the first sentence is spoken**.
With the preload call at app start, that becomes **5–6 s**. Stack §13's pre-pass
on a long article and it drops further, because prefill is then the only cost
left.

## 25. The two-model split does not pay. One model wins.

§20 recommended English → MiniCPM5-2B, Slovak → qwen3:1.7b. Measured against the
cost the user actually cares about — 1.6 GB of disk and 1.8 GB of RAM for the
second model — that recommendation does not survive.

The reason §18 preferred MiniCPM5-2B was length: it was the only model that
obeyed "strictly under 100 words". But the word count is a **prompt parameter**,
not a model property. `build_prompt(lang, sentences)` already takes it. Asking
qwen3:1.7b for fewer sentences closes the whole gap (2 English trap texts, 2
runs each, both models warm):

| model | sentences | wall | words | copy% | facts |
|---|---|---|---|---|---|
| MiniCPM5-2B | 4 | 11 s | 66 | 1.8% | 4/4 |
| qwen3:1.7b | 4 | 16 s | 128 | 6.0% | 4/4 |
| qwen3:1.7b | 3 | 14 s | 114 | 4.1% | 4/4 |
| **qwen3:1.7b** | **2** | **11 s** | **86** | **4.4%** | **4/4** |

At two sentences qwen3:1.7b matches MiniCPM5-2B on speed and on faithfulness.
What is left of MiniCPM's advantage is 20 fewer words and 2.6 points of copy
rate — and neither is a correctness difference. 4.4% is nowhere near the 28%
that condemned granite4:350m in §16.

Against that, qwen3:1.7b **also speaks Slovak**, which MiniCPM5-2B does not: the
harness caught it inverting the Slovak rate decision (`znížila úrokové sadzby`
for a rate that was held). So the split costs a second model, a second preload,
a language key in the lane, and 1.8 GB of resident RAM, to buy twenty words.

**Revised recommendation: one model, `qwen3:1.7b`, both languages, 2–3 sentences.**
1.4 GB on disk, 1.9 GB resident, one preload call, no per-language routing at
all. §24's cold-start numbers apply unchanged; the warm path is a first spoken
sentence at about 5 seconds.

This also removes the §20 dependency on the `voices`-style language map. The
lane can ignore the detected language entirely and pass it through to the prompt,
which is what `summarize_nim.py` already does.

## 26. granite4:350m re-tested — it still copies, and it ignores the length ask

§16 rejected `granite4:350m` because it was accurate only by copying. §25 found
that a length problem can be a prompt problem, so the rejection was re-tested
with the harness in case the same repair applied. It does not.

Two English trap articles and one Slovak, 2 runs each, both models warm:

| model | sentences asked | wall | words | copy% | facts | Slovak |
|---|---|---|---|---|---|---|
| granite4:350m | 2 | 9 s | **162** | **48.8%** | 5/6 | fails |
| granite4:350m | 4 | 7 s | 97 | **25.5%** | 5/6 | fails |
| **qwen3:1.7b** | **2** | 15 s | **89** | **6.3%** | **6/6** | good |

Three things kill it.

**It does not obey the sentence count — it inverts it.** Asked for *two*
sentences it produced 162 words; asked for *four* it produced 97. The §25 repair
works by asking a model for less and getting less. This model is not listening,
so there is nothing to tune.

**It copies between a quarter and a half of its output.** 48.8% of its 8-word
runs at two sentences are lifted verbatim from the source. That is worse than
the 27.9% measured in §16 and far past qwen3:1.7b's 6.3%. A summary that is half
source text is sentence selection with extra steps — the app already has that,
in `summarize.py`, for free and instantly.

**It cannot do Slovak.** It missed the Slovak trap in every run, which alone
disqualifies it as the single model §25 settled on.

There is one more failure mode worth recording, because copy rate does not catch
it. Fed 10 KB of real English prose, granite4:350m scored 0.0% copy — and
answered:

> "The summary provided in the text is about summarizing text using a small
> language model (LLM) and compares it to other models and methods."

That is a description *of the existence of* a summary, not a summary. qwen3:1.7b
on the same input opened with the actual claim ("a 1.7B model on a CPU can
generate summaries in 26–33 seconds, while Gemini…"). So on long input the 350M
does not copy — it says nothing at all. **A low copy rate is necessary, not
sufficient**; the traps and a human glance at one sample are still needed.

It is genuinely faster (7–9 s vs 15 s short, 17 s vs 46 s on 10 KB) and smaller
(708 MB on disk, 994 MB resident vs 2.4 GB). That is the entire case for it, and
it buys a summarizer that copies, rambles, or says nothing. **Rejected again.**

## 27. A real article breaks the recommendation

Every model verdict up to here rested on two hand-written trap articles. The
user then asked for a timing on one real page — a Slovak news report on the PISA
2025 school results (`zive.aktuality.sk`, 3970 characters of body text after
stripping navigation and the related-articles block).

The timing was the easy part. **The answer was wrong.**

The article's structure is a contrast: Slovak pupils are **below** the OECD
average in reading and science, and **above** it in mathematics. That contrast
is the story — the headline is "mathematics surprised, reading is still a
flop". `qwen3:1.7b` flattened it:

> "Výsledky PISA 2025 ukázali, že slovenské školy **zlyhávajú v matematickej
> gramotnosti**…"

— *"schools are failing at mathematics"*, the exact opposite of the source. Over
twelve runs at two and three sentences, with and without the teaser line, it
stated the mathematics result backwards in **eleven**. Removing the teaser did
not repair it; it only changed the wording of the error from "failing at
mathematics" to "mathematics is below average".

This is not the failure mode §15 tested for. The trap articles each carried one
fact to invert. This article carries **two facts that point in opposite
directions**, and the model keeps one direction and applies it to both. A 1.7B
model summarizing three claims into three sentences reaches for the dominant
sentiment and drops the exception.

### The 4B keeps the contrast

`qwen3.8-4b-distill` was already on the machine. On the same article, judged
clause by clause — is the clause that mentions mathematics saying "above" or
"below"? — it never got it backwards:

| model | right | wrong | silent |
|---|---|---|---|
| qwen3:1.7b | 1/4 * | **3/4** | 0/4 |
| qwen3.8-4b-distill | 7/8 | **0/8** | 1/8 |

\* the one "right" was the model quoting the teaser headline, not writing a
claim of its own.

Its output states the contrast explicitly:

> "…v čitateľskej a prírodovednej gramotnosti dosiahli podpriemerné výsledky…,
> **zatiaľ čo v matematickej gramotnosti sa zaradili nad priemer**."

### What it costs

Streaming, `num_thread: 16`, `think: false`, warm timings taken on a prefix
Ollama had never cached (reversed paragraph order), because an identical prompt
returns a 0.3 s prefill that cannot happen in real use:

| case | load | prefill | 1st token | 1st sentence | total | maths |
|---|---|---|---|---|---|---|
| **qwen3:1.7b** ||||||
| cold | 6.6 s | 13.8 s | 20.5 s | 27.1 s | 38 s | **wrong** |
| warm | — | 13–16 s | 13 s | 21 s | 32 s | **wrong** |
| warm + pre-pass | — | 5 s | 6.6 s | 11.7 s | 29 s | **wrong** |
| **qwen3.8-4b-distill** (2.6 GB disk, 3.2 GB resident) ||||||
| cold | 9.0 s | 37 s | 46 s | 55 s | 73 s | right |
| warm | — | 39 s | 40 s | 52 s | 71 s | right |
| **warm + pre-pass** | — | **17 s** | **18 s** | **30 s** | **35–52 s** | **right 3/3** |

The §13 lex-rank pre-pass matters far more here than anywhere earlier: it cuts
3970 characters to 1645 and more than halves prefill, which is now the dominant
cost. The sentence carrying the mathematics result survives the pre-pass, so the
saving is free.

### Revised recommendation

**`qwen3:1.7b` is not safe for real news prose.** It passes hand-written traps
and fails a real article, which is the strongest argument yet for §23's rule
that the fixtures must come from the user's own texts. §25's "one small model,
both languages" conclusion stands only for the narrow shape the trap articles
had.

For this class of text the floor is **`qwen3.8-4b-distill` with the lex-rank
pre-pass**: about **30 seconds to the first spoken sentence** warm, 55 seconds
cold, 3.2 GB resident. That is slower than Gemini and heavier than hoped, and it
is the cheapest configuration measured here that does not invert the story.

## 28. Dropping Ollama: llama.cpp, self-contained, proven

Ollama is a system-wide install with its own service, its own model store and
its own registry. A shared checkout cannot assume any of it. The whole lane
moves to a `llama-server.exe` the project fetches itself.

**It works, measured, not assumed.** The same article, the same prompt builder,
the same trap: **6 of 6 runs kept the mathematics contrast**, exactly as Ollama
did. The lane is a drop-in.

### What has to be fetched, and it is only two files

| file | size | licence | sha256 |
|---|---|---|---|
| `llama-b10909-bin-win-cpu-x64.zip` | 17.6 MB (44.6 MB extracted) | MIT | `4d4e3341d94f729d343a8e67e4ab692032645122c99368b88e02868212e639a8` |
| `Qwen3.8-4B-Q4_K_M.gguf` | 2654.5 MB | Apache-2.0 | `dec96e8cf2e11b613bb46513dec485377f9ca5a351e71712ee0e244f287c6790` |

The model comes from `empero-ai/Qwen3.8-4B-Distill-GGUF` on HuggingFace:

```
https://huggingface.co/empero-ai/Qwen3.8-4B-Distill-GGUF/resolve/main/Qwen3.8-4B-Q4_K_M.gguf
```

That sha256 is **byte-identical to the blob Ollama already holds**, which is how
the source was confirmed rather than guessed — the model is not in Ollama's
public library at all (`ollama.com/library/qwen3.8-4b-distill` is a 404), so it
was pulled from HuggingFace originally. Anyone who already has it through Ollama
can point the server straight at the existing blob and download nothing.

Both licences are permissive, so `downloads.Licences.redistributable()` can
return True for this pair — unlike the Blizzard-2013 Piper voice.

### The command

```
llama-server.exe -m <model.gguf> --host 127.0.0.1 --port 8099 \
                 -c 8192 -t 16 --jinja -np 1 --no-warmup
```

`-np 1` is not cosmetic. The default four slots split the KV cache four ways and
**doubled startup**: 17.1 s to ready against **8.3 s** with one slot, which also
matches Ollama's 9 s load. One request at a time is all this app ever issues.
`--jinja` is required — without it the GGUF's own chat template is ignored and
the `enable_thinking` switch has nothing to act on.

Requests go to `POST /v1/chat/completions` with `"chat_template_kwargs":
{"enable_thinking": false}` and `"cache_prompt": false`. The second one matters
for **measurement**, not production: leaving it on returns a 0.3 s prefill for a
repeated prompt and makes every benchmark a lie (§24, §27).

### What it costs against Ollama

| | Ollama | llama-server `-np 1` |
|---|---|---|
| startup to ready | 9 s | **8.3 s** |
| 1st sentence, pre-pass | ~30 s | **26 s** |
| total, pre-pass | 35–52 s | **45 s** |
| resident | 3.2 GB | 4.46 GB working set |
| installed on the machine | yes, system-wide | **nothing** |

No regression, and one less thing a new user has to install.

### Why a separate process, not `llama-cpp-python`

A pip wheel would avoid the second process, but it pins the app to whatever
llama.cpp version the wheel was built against, it loads the model inside the
app's own process — next to the DirectML ONNX session this project already
guards carefully (see the `onnxruntime-directml` rule) — and a crash in it takes
the app down. A subprocess on a loopback port is also what `summarize_nim.py`
already speaks to, so the lane is an endpoint change, not a new architecture.

### What is left to build

Nothing here is wired into the app yet. The remaining work is small and follows
patterns the repo already has:

1. two `downloads.Asset` entries for the table above — `fetch_all()` already does
   resumable `.part` files, sha256 verification, a disk-space check and
   `SUPERTONIC_OFFLINE=1`;
2. `summarize_local.py`, a copy of `summarize_nim.py` pointed at
   `127.0.0.1:8099`, reusing `build_prompt` unchanged;
3. process lifecycle — start `llama-server` on first use, stop it with the app;
4. the lex-rank pre-pass in front of it, which §27 measured as the single
   biggest win on real articles;
5. `"local"` registered in `_clamp_summarize`, `SummarizeRequest` and the Quick
   tab card, beside the existing Gemini and NIM lanes.
