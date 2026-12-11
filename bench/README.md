# LectBench

`LectBench` is the frozen, multi-domain evaluation suite for `lect`. It evaluates language identification systems across eight orthogonal tracks covering formal prose, noisy web text, short conversational utterances, informal keyboard romanizations, closely related languages and orthographic noise, mixed-language text, non-linguistic inputs, and caller-prior disambiguation.

## Label Taxonomy

Labels follow `ISO 639-3` + `ISO 15924` script tags (for example `eng_Latn`, `zho_Hans`, `zho_Hant`, `zho_Latn`, `jpn_Jpan`, `jpn_Latn`, `ara_Arab`, `ara_Latn`), plus two boundary classes:

- `zxx_Zxxx`: non-linguistic content (code snippets, URLs, file paths, logs, UUIDs, pure numbers, symbols, gibberish).
- `und_Zyyy`: ambiguous short homographs or universal abbreviations without sufficient context.

Evaluation uses two alignment modes:

- **General macro-language mode** (`T1`, `T2`, `T3`, `T6`, `T8`): harmonizes macrolanguage varieties (for example `cmn_Hans`/`cmn_Hant` -> `zho`, Arabic regional varieties -> `ara`, `nob`/`nno` -> `nor`) so detectors with coarser label sets are evaluated fairly. Non-Latin languages written in Latin script (`zho_Latn`, `jpn_Latn`, `hin_Latn`, `ara_Latn`, `rus_Latn`, etc.) always preserve `_Latn` and are never collapsed into native scripts.
- **Strict script/variety mode** (`T4`, `T5`): preserves script and close-variety boundaries.

Both **Covered** (evaluated on samples whose gold label is supported by the detector) and **All** (full track without filtering) scores are reported side by side.

## Tracks

| Track | Scope | Sources |
| :--- | :--- | :--- |
| `T1_formal` | News, encyclopedia paragraphs, parallel prose | FLORES+ devtest (`CC BY-SA 4.0`), WiLI-2018 test, UDHR-LID |
| `T2_web` | Real unfiltered web lines | CommonLID (`Common Crawl ToU`, eval-only) |
| `T3_short` | Conversational and short sentences stratified by length | Tatoeba (`CC BY 2.0`, held out from training) |
| `T4_romanized` | Real human and controlled informal romanizations | Bhasha-Abhijnaanam (20 Indic languages, human romanized), Darija + Levantine real Arabizi, HSK toneless pinyin variants, CHALIS Cyrillic-to-Latin, LectBench curated (pinyin, romaji, Korean, Russian, Arabizi, Greeklish, Finglish, Thai, Ukrainian) |
| `T5_orthography` | Closely related language pairs and orthographic noise | CHALIS (cousin single/joint, no-diacritics, leetspeak, homoglyphs, antspeak), LectBench curated (toneless Vietnamese, Hans/Hant/Yue, Indonesian/Malay, stripped European diacritics) |
| `T6_mixed` | Short & long matrix-language loanwords/quotes and real code-switching | LinCE (real Hin-Eng & Spa-Eng tweets), LectBench curated (hard short loanwords, matrix quotes, bilingual code-switching) |
| `T7_noise` | Code, URLs, logs, gibberish, ambiguous short homographs | CHALIS non-language, LectBench curated |
| `T8_prior` | Disambiguation under caller-supplied candidate subsets | LectBench curated + short T3/T4 prior pairs |

## Contamination Prevention

1. **Source-level separation**: Evaluation sources (`FLORES+`, `CommonLID`, `WiLI-2018`, `UDHR`, `Tatoeba`, `CHALIS`, `Bhasha-Abhijnaanam`, curated suite) are excluded from training pipelines. Training pipelines draw from independent corpora (such as OPUS OpenSubtitles, Mozilla Common Voice, HPLT, Leipzig Wortschatz, and FineWeb-2).
2. **Cross-source decontamination index**: `bench/build_bench.py` generates `bench/data/frozen/decontam_index.json.zst` containing normalized exact hashes (`>= 12` chars) and 30-character sliding shingles over the full external evaluation pools. Training scripts filter out any candidate document matching or quoting evaluation text via `bench.decontam.DecontamIndex`.
3. **Distribution hygiene**: External gated or large datasets are fetched via pinned commits/URLs into gitignored `bench/data/`. Only the CC0 curated supplement (`bench/curated/lectbench_curated.jsonl.zst`, compressed with a canary marker) and reproducible manifest/scripts are tracked in Git.

## Reproducing Benchmarks

```powershell
# 1. Install benchmark dependencies
uv sync --group bench

# 2. Authenticate with Hugging Face (required for gated FLORES+ and CommonLID)
hf auth login

# 3. Build frozen LectBench-Full, LectBench-Fast, and decontamination index
uv run python -m bench.build_bench

# 4. Run baseline evaluations (isolated per-model subprocesses)
uv run python -m bench.runner --split fast
uv run python -m bench.runner --split full
```
