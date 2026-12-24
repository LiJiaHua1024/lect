# LectBench Baseline Report (`full`)

Frozen split `full`: **69,605** samples across **652** unique labels and 8 tracks.

## 1. Apples-to-Apples Multi-Track Summary (Shared-54 Native + T4–T8)

Native tracks (`T1`, `T2`, `T3`) are evaluated on **Shared-54**: the exact 54 major languages supported jointly by `eldc`, `lingua`, `fastText-176`, `OpenLID-v3`, `GlotLID-v4`, `py3langid`, and `lect` (eliminates coverage-count bias; `langdetect` covers 48 of the 54). `T4` reports **All-32 (Covered / nL)** Strict Script Macro-F1 across all 32 romanized classes; `T5` reports strict orthography/variety accuracy; `T6` reports All Micro-Acc across loanwords & code-switching; `T7` reports partial AUROC@10% FPR; `T8` reports accuracy with caller prior.

| Model | Labels | T1 Formal<br>S54 F1 / Acc | T2 Web<br>S54 F1 / Acc | T3 Short<br>S54 F1 / Acc | T4 Romanized<br>All-32 (Cov) F1 | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T8 Prior<br>Prior (Base) Acc |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `eldc` | 60 | 98.8% / 98.9% | 90.4% / 93.7% | 95.3% / 94.8% | 0.0% (0.0%) | 74.8% | 77.9% | 0.374 | 75.2% (70.2%) |
| `lingua_high` | 75 | 98.3% / 98.1% | 88.8% / 89.9% | 90.8% / 89.4% | 0.0% (0.0%) | 75.9% | 61.6% | 0.511 | 73.0% (53.8%) |
| `lingua_low` | 75 | 97.6% / 97.3% | 84.9% / 86.9% | 86.1% / 84.1% | 0.0% (0.0%) | 54.8% | 51.6% | 0.427 | 67.8% (39.8%) |
| `fasttext_176_ftz` | 176 | 95.5% / 95.8% | 79.8% / 83.0% | 81.9% / 81.9% | 0.0% (0.0%) | 67.5% | 75.7% | 0.180 | 68.8% (59.8%) |
| `fasttext_176_bin` | 176 | 97.1% / 96.9% | 83.3% / 86.3% | 86.8% / 86.5% | 0.0% (0.0%) | 68.2% | 80.0% | 0.044 | 76.0% (67.2%) |
| `openlid_v3` | 195 | 98.8% / 98.6% | 83.2% / 83.8% | 87.6% / 85.3% | 1.3% (45.6% / 1L) | 66.5% | 60.3% | 0.531 | 64.8% (42.6%) |
| `glotlid_v4` | 2401 | 98.9% / 98.7% | 88.5% / 89.3% | 93.0% / 90.2% | 49.1% (93.9% / 18L) | 78.1% | 76.8% | 0.780 | 81.6% (68.2%) |
| `py3langid` | 140 | 98.5% / 98.1% | 87.5% / 87.3% | 91.0% / 89.3% | 0.0% (0.0%) | 68.3% | 61.0% | 0.900 | 73.0% (56.4%) |
| `langdetect` | 55 | 77.8% / 84.0% | 74.5% / 77.8% | 68.4% / 72.8% | 0.0% (0.0%) | 63.8% | 56.8% | 0.491 | 47.6% (44.8%) |
| `lect_v04_rust_cascade` | 122 | 98.8% / 98.7% | 91.3% / 92.5% | 94.7% / 94.0% | 61.8% (89.0% / 25L) | 92.0% | 92.6% | 0.968 | 89.2% (78.8%) |
| `lect_v05_rust_fast` | 122 | 98.8% / 98.6% | 93.0% / 92.8% | 95.1% / 94.4% | 61.5% (89.6% / 25L) | 91.1% | 89.4% | 0.953 | 90.4% (78.8%) |
| `lect_v05_rust_cascade` | 122 | 98.9% / 98.8% | 93.6% / 93.4% | 95.2% / 94.6% | 63.1% (91.1% / 25L) | 92.4% | 92.0% | 0.978 | 90.4% (79.4%) |

### 1.1 Per-Model Covered & Full-Taxonomy Breakdown (652 Languages)

Reports each model's **Covered Macro-F1 `[nL]` (All-652 Macro-F1)** across its own supported native languages. Models covering fewer, higher-resource languages appear higher on `Cov F1` even when lower on Shared-54 above because harder/mutually-intelligible varieties are excluded from their covered denominator.

| Model | Labels | T1 Formal<br>Cov [nL] (All) F1 | T2 Web<br>Cov [nL] (All) F1 | T3 Short<br>Cov [nL] (All) F1 | T4 Romanized<br>Cov [nL] F1 [Cov Acc] |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `eldc` | 60 | 97.6% [60L] (8.1%) | 91.0% [42L] (31.8%) | 94.3% [60L] (52.9%) | 0.0% [0L] [0.0%] |
| `lingua_high` | 75 | 95.7% [74L] (10.2%) | 83.9% [48L] (33.8%) | 86.3% [74L] (62.9%) | 0.0% [0L] [0.0%] |
| `lingua_low` | 75 | 94.4% [74L] (9.8%) | 78.8% [48L] (32.0%) | 79.6% [74L] (58.5%) | 0.0% [0L] [0.0%] |
| `fasttext_176_ftz` | 176 | 71.0% [152L] (17.7%) | 67.1% [64L] (41.6%) | 74.0% [83L] (64.7%) | 0.0% [0L] [0.0%] |
| `fasttext_176_bin` | 176 | 77.1% [152L] (19.6%) | 70.9% [64L] (44.1%) | 80.8% [83L] (70.6%) | 0.0% [0L] [0.0%] |
| `openlid_v3` | 195 | 96.0% [186L] (29.4%) | 79.1% [77L] (61.6%) | 84.4% [93L] (84.4%) | 45.6% [1L] [29.5%] |
| `glotlid_v4` | 2401 | 95.0% [467L] (83.0%) | 81.0% [95L] (79.9%) | 90.7% [93L] (90.7%) | 93.9% [18L] [91.5%] |
| `py3langid` | 140 | 96.1% [124L] (18.3%) | 79.7% [88L] (71.3%) | 88.1% [88L] (82.4%) | 0.0% [0L] [0.0%] |
| `langdetect` | 55 | 98.2% [54L] (7.1%) | 82.6% [40L] (26.6%) | 85.9% [54L] (41.7%) | 0.0% [0L] [0.0%] |
| `lect_v04_rust_cascade` | 122 | 95.9% [94L] (14.3%) | 87.2% [57L] (45.8%) | 89.4% [93L] (89.4%) | 89.0% [25L] [87.4%] |
| `lect_v05_rust_fast` | 122 | 95.7% [94L] (14.2%) | 87.8% [57L] (46.3%) | 90.2% [93L] (90.2%) | 89.6% [25L] [87.4%] |
| `lect_v05_rust_cascade` | 122 | 95.8% [94L] (14.2%) | 88.2% [57L] (46.5%) | 90.2% [93L] (90.2%) | 91.1% [25L] [89.3%] |

## 2. T4 Informal Romanization Breakdown (Strict Script: Covered / All Accuracy)

| Model | Indic Real (Cov/All) | Arabizi Real | Pinyin Chat | Pinyin Compact/v | HSK Pinyin (Synth) | Romaji | Korean Latn | Russian Latn | Arabizi Chat | CHALIS Cyr->Latn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.7% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `lingua_high` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `lingua_low` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `fasttext_176_ftz` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 11.6% |
| `fasttext_176_bin` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.7% | 0.0% / 1.2% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 11.1% |
| `openlid_v3` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.7% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 7.4% / 7.4% |
| `glotlid_v4` | 97.1% / 77.6% | 81.0% / 81.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 83.3% / 83.3% | 6.2% / 6.2% |
| `py3langid` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 2.2% |
| `langdetect` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `lect_v04_rust_cascade` | 89.6% / 58.2% | 82.0% / 82.0% | 98.6% / 98.6% | 97.5% / 97.5% | 99.0% / 99.0% | 95.0% / 95.0% | 94.0% / 94.0% | 90.0% / 90.0% | 100.0% / 100.0% | 73.6% / 73.6% |
| `lect_v05_rust_fast` | 90.0% / 58.5% | 82.7% / 82.7% | 98.6% / 98.6% | 100.0% / 100.0% | 99.7% / 99.7% | 100.0% / 100.0% | 98.0% / 98.0% | 96.0% / 96.0% | 100.0% / 100.0% | 71.1% / 71.1% |
| `lect_v05_rust_cascade` | 91.8% / 59.7% | 86.7% / 86.7% | 98.6% / 98.6% | 100.0% / 100.0% | 99.7% / 99.7% | 100.0% / 100.0% | 98.0% / 98.0% | 96.0% / 96.0% | 100.0% / 100.0% | 74.6% / 74.6% |

## 3. T5 Cousin Languages & Orthographic Noise Breakdown (Strict Accuracy)

| Model | Cousin Single | Cousin Joint | CHALIS No-Diac | Leetspeak | Homoglyphs | Antspeak | Vie No-Tone | Hans/Hant/Yue | Ind/Zsm | EU No-Diac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 79.2% | 85.4% | 92.0% | 88.5% | 87.7% | 0.0% | 92.0% | 33.3% | 50.0% | 100.0% |
| `lingua_high` | 67.8% | 90.9% | 65.2% | 94.0% | 84.0% | 60.2% | 32.0% | 33.3% | 95.0% | 86.7% |
| `lingua_low` | 52.8% | 70.8% | 64.2% | 76.2% | 53.1% | 0.0% | 28.0% | 33.3% | 80.0% | 83.3% |
| `fasttext_176_ftz` | 72.1% | 80.9% | 42.6% | 96.0% | 59.4% | 35.8% | 4.0% | 57.8% | 55.0% | 90.0% |
| `fasttext_176_bin` | 71.9% | 83.0% | 53.4% | 99.2% | 77.7% | 3.2% | 24.0% | 60.0% | 65.0% | 96.7% |
| `openlid_v3` | 76.2% | 90.0% | 73.4% | 51.0% | 60.2% | 0.0% | 44.0% | 93.3% | 100.0% | 93.3% |
| `glotlid_v4` | 85.0% | 99.0% | 88.2% | 87.8% | 77.9% | 1.0% | 40.0% | 33.3% | 100.0% | 96.7% |
| `py3langid` | 68.7% | 84.0% | 81.7% | 88.8% | 66.9% | 0.0% | 60.0% | 66.7% | 95.0% | 100.0% |
| `langdetect` | 54.6% | 79.1% | 71.2% | 93.8% | 89.2% | 0.8% | 56.0% | 42.2% | 50.0% | 80.0% |
| `lect_v04_rust_cascade` | 83.1% | 98.5% | 97.0% | 97.2% | 99.7% | 86.0% | 100.0% | 97.8% | 100.0% | 100.0% |
| `lect_v05_rust_fast` | 85.6% | 98.2% | 97.2% | 96.0% | 99.5% | 71.5% | 100.0% | 100.0% | 100.0% | 96.7% |
| `lect_v05_rust_cascade` | 85.8% | 98.2% | 97.5% | 98.5% | 99.7% | 80.5% | 100.0% | 97.8% | 100.0% | 100.0% |

## 4. Accuracy vs. Input Length (T1-T3 Native, Shared-54 Languages)

| Model | 1-10 chars | 11-25 chars | 26-60 chars | 61-150 chars | 151+ chars | ECE (T3 Short) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `eldc` | 82.0% | 93.9% | 97.8% | 99.3% | 98.7% | 0.156 |
| `lingua_high` | 71.6% | 88.2% | 94.9% | 97.9% | 97.9% | 0.137 |
| `lingua_low` | 64.3% | 81.0% | 91.6% | 97.0% | 97.3% | 0.138 |
| `fasttext_176_ftz` | 63.4% | 78.6% | 88.4% | 94.0% | 95.2% | 0.047 |
| `fasttext_176_bin` | 70.6% | 83.7% | 91.5% | 95.7% | 96.2% | 0.047 |
| `openlid_v3` | 57.8% | 82.3% | 92.2% | 97.5% | 98.4% | 0.071 |
| `glotlid_v4` | 69.9% | 90.0% | 95.2% | 98.3% | 98.1% | 0.020 |
| `py3langid` | 66.9% | 86.4% | 94.5% | 98.0% | 98.0% | 0.091 |
| `langdetect` | 56.3% | 70.8% | 81.2% | 84.8% | 83.9% | 0.354 |
| `lect_v04_rust_cascade` | 81.0% | 92.4% | 96.6% | 98.8% | 98.6% | 0.019 |
| `lect_v05_rust_fast` | 82.7% | 93.1% | 96.9% | 98.4% | 98.5% | 0.022 |
| `lect_v05_rust_cascade` | 83.1% | 93.5% | 97.2% | 98.8% | 98.6% | 0.017 |

![Length Decay](length_decay_full.png)

## 5. T7 Noise / Non-Language Abstention (Low-FPR Operating Points)

| Model | Full AUROC | pAUC@10% FPR | Recall@1% FPR | Recall@2% FPR | Recall@5% FPR | Default (FPR / Recall) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `eldc` | 0.803 | 0.374 | 10.6% | 21.3% | 48.3% | 47.7% / 97.1% |
| `lingua_high` | 0.943 | 0.511 | 10.4% | 20.8% | 56.4% | 19.6% / 98.0% |
| `lingua_low` | 0.909 | 0.427 | 9.4% | 18.8% | 47.0% | 10.7% / 75.4% |
| `fasttext_176_ftz` | 0.799 | 0.180 | 0.3% | 0.5% | 29.6% | 30.8% / 76.5% |
| `fasttext_176_bin` | 0.790 | 0.044 | 0.0% | 0.3% | 3.7% | 27.9% / 78.8% |
| `openlid_v3` | 0.936 | 0.531 | 16.7% | 35.9% | 58.8% | 11.3% / 81.3% |
| `glotlid_v4` | 0.975 | 0.780 | 47.7% | 69.6% | 85.8% | 4.4% / 84.3% |
| `py3langid` | 0.990 | 0.900 | 70.0% | 87.4% | 97.9% | 14.7% / 99.8% |
| `langdetect` | 0.856 | 0.491 | 12.3% | 24.7% | 61.6% | 8.3% / 68.0% |
| `lect_v04_rust_cascade` | 0.996 | 0.968 | 94.4% | 97.1% | 97.4% | 7.3% / 98.0% |
| `lect_v05_rust_fast` | 0.994 | 0.953 | 88.8% | 96.9% | 97.2% | 10.6% / 97.9% |
| `lect_v05_rust_cascade` | 0.997 | 0.978 | 96.8% | 97.5% | 98.0% | 4.8% / 98.0% |

![Partial ROC](abstention_roc_full.png)

## 6. Single-Thread CPU Performance & Resource Footprint

Note: `Warmup RSS Delta` = `rss_after_warmup_mb - rss_before_mb` after 100-sample warmup; `Peak RSS Delta` = `rss_peak_mb - rss_before_mb` after evaluating all 69.6k samples (includes lazy-loaded weights plus ~80–100 MB of Python prediction objects held by the harness).

| Model | Disk (MB) | Load (ms) | Warmup / Peak RSS Delta (MB) | Short P50 / P95 (µs) | Long P50 / P95 (µs) | Short (MB/s) | Long (MB/s) |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: |
| `eldc` | 70.86 | 5.2 | 7.3 / 135.0 | 5.6 / 20.5 | 14.2 / 20.6 | 4.01 | 28.84 |
| `lingua_high` | 290.58 | 10.3 | 108.5 / 378.2 | 108.5 / 659.8 | 1732.2 / 2883.6 | 0.15 | 0.28 |
| `lingua_low` | 290.58 | 5.8 | 105.0 / 397.9 | 106.0 / 638.2 | 2164.4 / 6959.6 | 0.19 | 0.14 |
| `fasttext_176_ftz` | 0.89 | 36.6 | 3.8 / 96.3 | 35.1 / 52.7 | 70.9 / 137.7 | 0.91 | 5.20 |
| `fasttext_176_bin` | 125.19 | 220.3 | 131.7 / 222.9 | 29.1 / 46.0 | 99.8 / 145.3 | 1.15 | 3.97 |
| `openlid_v3` | 1175.47 | 3118.3 | 1224.0 / 1356.3 | 79.2 / 111.8 | 417.2 / 590.2 | 0.42 | 0.99 |
| `glotlid_v4` | 744.94 | 811.6 | 751.8 / 881.8 | 164.1 / 245.9 | 406.8 / 516.1 | 0.18 | 1.06 |
| `py3langid` | 4.37 | 445.6 | 73.6 / 174.4 | 73.0 / 145.1 | 250.6 / 426.6 | 0.38 | 1.53 |
| `langdetect` | 2.10 | 23.6 | 59.7 / 80.8 | 652.4 / 4610.5 | 2051.0 / 7345.9 | 0.03 | 0.15 |
| `lect_v04_rust_cascade` | 31.41 | 48.2 | 34.4 / 135.7 | 7.9 / 258.6 | 20.0 / 1681.1 | 0.60 | 1.10 |
| `lect_v05_rust_fast` | 28.22 | 44.6 | 28.2 / 129.7 | 5.4 / 8.0 | 14.4 / 22.2 | 5.66 | 26.30 |
| `lect_v05_rust_cascade` | 31.41 | 44.5 | 34.3 / 135.1 | 9.1 / 304.6 | 19.9 / 1736.2 | 0.56 | 1.15 |

## 7. T6 Loanwords & Code-Switching Breakdown (All Micro-Acc)

| Model | Short Hard Loanwords | Long Matrix Loanwords | Curated Code-Switch | LinCE Spa-Eng CS | LinCE Hin-Eng CS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 92.3% | 100.0% | 93.3% | 96.6% | 53.3% |
| `lingua_high` | 58.5% | 95.0% | 100.0% | 80.1% | 39.0% |
| `lingua_low` | 58.5% | 90.0% | 100.0% | 65.1% | 27.7% |
| `fasttext_176_ftz` | 86.2% | 100.0% | 100.0% | 93.2% | 52.3% |
| `fasttext_176_bin` | 93.8% | 100.0% | 100.0% | 93.2% | 60.0% |
| `openlid_v3` | 47.7% | 97.5% | 93.3% | 86.3% | 34.9% |
| `glotlid_v4` | 72.3% | 100.0% | 93.3% | 94.5% | 59.0% |
| `py3langid` | 60.0% | 100.0% | 93.3% | 89.7% | 29.2% |
| `langdetect` | 33.8% | 72.5% | 93.3% | 84.9% | 37.4% |
| `lect_v04_rust_cascade` | 89.2% | 97.5% | 100.0% | 97.9% | 88.2% |
| `lect_v05_rust_fast` | 89.2% | 100.0% | 100.0% | 98.6% | 79.5% |
| `lect_v05_rust_cascade` | 93.8% | 100.0% | 100.0% | 98.6% | 84.1% |

## 8. Diagnostic Romanization Misclassification Samples (T4)

| Text | Gold | `eldc` | `lingua_high` | `fasttext_176_bin` | `openlid_v3` | `glotlid_v4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ni zai gan ma` | `zho_Latn` | `tgl_Latn` | `swa_Latn` | `spa_Latn` | `hau_Latn` | `hau_Latn` |
| `wo zai lu shang ma shang dao` | `zho_Latn` | `vie_Latn` | `swa_Latn` | `eng_Latn` | `kac_Latn` | `mhx_Latn` |
| `nizaiganma` | `zho_Latn` | `und_Zyyy` | `tgl_Latn` | `glg_Latn` | `lvs_Latn` | `alq_Latn` |
| `wobuzhidao` | `zho_Latn` | `und_Zyyy` | `sna_Latn` | `eng_Latn` | `xho_Latn` | `ilb_Latn` |
| `chotto matte kudasai` | `jpn_Latn` | `nor_Latn` | `swa_Latn` | `fra_Latn` | `dan_Latn` | `nya_Latn` |
| `arigatou gozaimasu` | `jpn_Latn` | `und_Zyyy` | `swa_Latn` | `lit_Latn` | `pol_Latn` | `lit_Latn` |
| `annyeonghaseyo jal jinaesseoyo` | `kor_Latn` | `und_Zyyy` | `tsn_Latn` | `eng_Latn` | `ibo_Latn` | `cha_Latn` |
| `gamsahamnida jeongmal gomapseumnida` | `kor_Latn` | `und_Zyyy` | `xho_Latn` | `eng_Latn` | `cat_Latn` | `mni_Latn` |
| `privet kak dela chto novogo` | `rus_Latn` | `slv_Latn` | `hrv_Latn` | `fra_Latn` | `slv_Latn` | `slv_Latn` |
| `spasibo bolshoe za pomoshch` | `rus_Latn` | `slv_Latn` | `yor_Latn` | `hrv_Latn` | `uzn_Latn` | `uzn_Latn` |
| `salam alaykum kif el 7al` | `ara_Latn` | `cat_Latn` | `msa_Latn` | `ind_Latn` | `mlt_Latn` | `arb_Latn` |
| `marhaba kifak ya sadiqi` | `ara_Latn` | `msa_Latn` | `xho_Latn` | `swa_Latn` | `ktu_Latn` | `hau_Latn` |

