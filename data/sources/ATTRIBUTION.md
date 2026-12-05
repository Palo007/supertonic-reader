# Where this data came from

S1-S3, S5 and S6 are free to reuse under CC BY-SA; S4 is MIT, with its counts
derived from OpenSubtitles 2018 via OPUS. All six are stored here verbatim so
the derived files in `data/` can be rebuilt without a network, and so the
evidence behind a pronunciation decision can still be read years from now.

| id | file | source | licence |
|---|---|---|---|
| S1 | `slk_latn_broad.tsv` | WikiPron (CUNY-CL), scraped from Wiktionary | CC BY-SA 4.0 (tool code Apache-2.0) |
| S2 | `sk_ipa_marks.json` | English Wiktionary, `Module:sk-pron` pages | CC BY-SA 4.0 |
| S3 | `ces_latn_narrow.tsv` | WikiPron (CUNY-CL), scraped from Wiktionary | CC BY-SA 4.0 |
| S4 | `sk_freq_2018.txt` | FrequencyWords (hermitdave), counts from OpenSubtitles 2018 via OPUS | MIT |
| S5 | `sk_snk-ud-train.conllu`, `sk_snk-ud-dev.conllu`, `sk_snk-ud-test.conllu` | Universal Dependencies, UD_Slovak-SNK (SNK) treebank | CC BY-SA 4.0 |
| S6 | `kaikki.org-dictionary-Slovak.jsonl` | kaikki.org extraction of the English Wiktionary, Slovak entries | CC BY-SA 4.0 |

WikiPron: https://github.com/CUNY-CL/wikipron
Wiktionary: https://en.wiktionary.org/wiki/Module:sk-pron
FrequencyWords: https://github.com/hermitdave/FrequencyWords
OpenSubtitles 2018 via OPUS: https://opus.nlpl.eu/OpenSubtitles-v2018.php
Universal Dependencies (UD_Slovak-SNK): https://github.com/UniversalDependencies/UD_Slovak-SNK
kaikki.org: https://kaikki.org/dictionary/Slovak/

Share-alike applies to what is derived from them. The word lists this project
ships name their source per entry for that reason.
