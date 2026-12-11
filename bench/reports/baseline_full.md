# LectBench Baseline Report (`full`)

Frozen split `full`: **69,605** samples across **652** unique labels and 8 tracks.

## 1. Overall Track Summary

General native tracks (`T1`, `T2`, `T3`) report **Covered Macro-F1 (All Macro-F1)** with macro-language alignment; `T4` reports **Strict Script Macro-F1** across all romanized languages (so 20 Indic languages do not drown out East Asian/Slavic/Arabic romanizations), with Micro-Acc in brackets; `T5` reports strict variety/orthography accuracy; `T6` reports All Micro-Acc across loanwords & code-switching; `T7` reports partial AUROC@10% FPR; `T8` reports accuracy with caller prior.

| Model | Labels | T1 Formal<br>Cov (All) F1 | T2 Web<br>Cov (All) F1 | T3 Short<br>Cov (All) F1 | T4 Romanized<br>Macro-F1 [Acc] | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T8 Prior<br>Prior (Base) Acc |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `eldc` | 60 | 97.6% (8.1%) | 91.0% (31.8%) | 94.3% (52.9%) | 0.0% [0.0%] | 74.6% | 77.9% | 0.374 | 75.2% (70.2%) |
| `lingua_high` | 75 | 95.7% (10.2%) | 83.9% (33.8%) | 86.3% (62.9%) | 0.0% [0.0%] | 75.6% | 61.6% | 0.511 | 73.0% (53.8%) |
| `lingua_low` | 75 | 94.4% (9.8%) | 78.8% (32.0%) | 79.6% (58.5%) | 0.0% [0.0%] | 54.5% | 51.6% | 0.427 | 67.8% (39.8%) |
| `fasttext_176_ftz` | 176 | 71.0% (17.7%) | 67.1% (41.6%) | 74.0% (64.7%) | 0.0% [0.0%] | 67.5% | 75.7% | 0.180 | 68.8% (59.8%) |
| `fasttext_176_bin` | 176 | 77.1% (19.6%) | 70.9% (44.1%) | 80.8% (70.6%) | 0.0% [0.0%] | 68.1% | 80.0% | 0.044 | 76.0% (67.2%) |
| `openlid_v3` | 195 | 96.0% (29.4%) | 79.1% (61.6%) | 84.4% (84.4%) | 1.3% [1.0%] | 66.5% | 60.3% | 0.531 | 64.8% (42.6%) |
| `glotlid_v4` | 2401 | 95.0% (83.0%) | 81.0% (79.9%) | 90.7% (90.7%) | 49.1% [59.2%] | 78.1% | 76.8% | 0.780 | 81.6% (68.2%) |
| `py3langid` | 140 | 96.1% (18.3%) | 79.7% (71.3%) | 88.1% (82.4%) | 0.0% [0.0%] | 68.0% | 61.0% | 0.900 | 73.0% (56.4%) |
| `langdetect` | 55 | 98.2% (7.1%) | 82.6% (26.6%) | 85.9% (41.7%) | 0.0% [0.0%] | 63.8% | 56.8% | 0.491 | 47.4% (44.8%) |

### 1.1 Apples-to-Apples Native Comparison (Shared-54 Major Languages)

Evaluated on the exact same 54 major languages supported jointly by `eldc`, `lingua`, `fastText-176`, `OpenLID-v3`, `GlotLID-v4`, and `py3langid` (eliminates coverage-count bias; `langdetect` covers 48 of the 54).

| Model | T1 Formal<br>Macro-F1 / Acc | T2 Web (CommonLID)<br>Macro-F1 / Acc | T3 Short (Tatoeba)<br>Macro-F1 / Acc |
| :--- | :---: | :---: | :---: |
| `eldc` | 98.8% / 98.9% | 90.4% / 93.7% | 95.3% / 94.8% |
| `lingua_high` | 98.3% / 98.1% | 88.8% / 89.9% | 90.8% / 89.4% |
| `lingua_low` | 97.6% / 97.3% | 84.9% / 86.9% | 86.1% / 84.1% |
| `fasttext_176_ftz` | 95.5% / 95.8% | 79.8% / 83.0% | 81.9% / 81.9% |
| `fasttext_176_bin` | 97.1% / 96.9% | 83.3% / 86.3% | 86.8% / 86.5% |
| `openlid_v3` | 98.8% / 98.6% | 83.2% / 83.8% | 87.6% / 85.3% |
| `glotlid_v4` | 98.9% / 98.7% | 88.5% / 89.3% | 93.0% / 90.2% |
| `py3langid` | 98.5% / 98.1% | 87.5% / 87.3% | 91.0% / 89.3% |
| `langdetect` | 77.8% / 84.0% | 74.5% / 77.8% | 68.4% / 72.8% |

## 2. T4 Informal Romanization Breakdown (Strict Script / Lang-Only Accuracy)

| Model | Indic Real (20) | Arabizi Real | Pinyin Chat | Pinyin Compact/v | HSK Pinyin (Synth) | Romaji | Korean Latn | Russian Latn | Arabizi Chat | CHALIS Cyr->Latn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.7% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `lingua_high` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `lingua_low` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `fasttext_176_ftz` | 0.0% / 0.1% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 11.6% |
| `fasttext_176_bin` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.7% | 0.0% / 1.2% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 11.1% |
| `openlid_v3` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.7% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 7.4% / 7.4% |
| `glotlid_v4` | 77.6% / 80.2% | 81.0% / 81.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.3% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 83.3% / 83.3% | 6.2% / 6.2% |
| `py3langid` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 2.2% |
| `langdetect` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

## 3. T5 Cousin Languages & Orthographic Noise Breakdown (Strict Accuracy)

| Model | Cousin Single | Cousin Joint | CHALIS No-Diac | Leetspeak | Homoglyphs | Antspeak | Vie No-Tone | Hans/Hant/Yue | Ind/Zsm | EU No-Diac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 79.2% | 85.4% | 92.0% | 88.5% | 87.7% | 0.0% | 92.0% | 33.3% | 0.0% | 100.0% |
| `lingua_high` | 67.8% | 90.9% | 65.2% | 94.0% | 84.0% | 60.2% | 32.0% | 33.3% | 45.0% | 86.7% |
| `lingua_low` | 52.8% | 70.8% | 64.2% | 76.2% | 53.1% | 0.0% | 28.0% | 33.3% | 40.0% | 83.3% |
| `fasttext_176_ftz` | 72.1% | 80.9% | 42.6% | 96.0% | 59.4% | 35.8% | 4.0% | 57.8% | 50.0% | 90.0% |
| `fasttext_176_bin` | 71.9% | 83.0% | 53.4% | 99.2% | 77.7% | 3.2% | 24.0% | 60.0% | 50.0% | 96.7% |
| `openlid_v3` | 76.2% | 90.0% | 73.4% | 51.0% | 60.2% | 0.0% | 44.0% | 93.3% | 100.0% | 93.3% |
| `glotlid_v4` | 85.0% | 99.0% | 88.2% | 87.8% | 77.9% | 1.0% | 40.0% | 33.3% | 100.0% | 96.7% |
| `py3langid` | 68.7% | 84.0% | 81.7% | 88.8% | 66.9% | 0.0% | 60.0% | 66.7% | 50.0% | 100.0% |
| `langdetect` | 54.6% | 79.1% | 71.2% | 93.8% | 89.2% | 0.8% | 56.0% | 42.2% | 50.0% | 80.0% |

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

![Partial ROC](abstention_roc_full.png)

## 6. Single-Thread CPU Performance & Resource Footprint

Note: `Peak RSS Delta` = `rss_peak_mb - rss_before_mb` measured after full evaluation in an isolated subprocess (captures lazy-loaded / memory-mapped weights such as `eldc` and `lingua`).

| Model | Disk (MB) | Load (ms) | Peak RSS Delta (MB) | Short P50 / P95 (µs) | Long P50 / P95 (µs) | Short (MB/s) | Long (MB/s) |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `eldc` | 70.86 | 4.0 | 134.9 | 4.8 / 10.8 | 14.3 / 20.9 | 5.90 | 29.13 |
| `lingua_high` | 290.58 | 5.3 | 378.9 | 115.7 / 759.1 | 1652.6 / 3171.2 | 0.14 | 0.27 |
| `lingua_low` | 290.58 | 5.8 | 397.5 | 96.4 / 475.2 | 1976.0 / 6036.6 | 0.23 | 0.16 |
| `fasttext_176_ftz` | 0.89 | 17.5 | 95.8 | 22.1 / 40.1 | 75.0 / 119.9 | 1.41 | 5.21 |
| `fasttext_176_bin` | 125.19 | 132.7 | 221.0 | 19.2 / 29.7 | 75.0 / 141.9 | 1.64 | 4.86 |
| `openlid_v3` | 1175.47 | 2075.8 | 1356.7 | 73.0 / 112.6 | 358.6 / 497.7 | 0.44 | 1.12 |
| `glotlid_v4` | 744.94 | 1321.0 | 892.2 | 158.7 / 242.0 | 340.8 / 489.4 | 0.20 | 1.15 |
| `py3langid` | 4.37 | 398.0 | 173.6 | 66.2 / 90.4 | 217.4 / 339.2 | 0.49 | 1.79 |
| `langdetect` | 2.10 | 13.1 | 83.2 | 624.4 / 4547.0 | 1891.0 / 6760.7 | 0.03 | 0.16 |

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

