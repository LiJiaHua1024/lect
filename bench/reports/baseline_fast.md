# LectBench Baseline Report (`fast`)

Frozen split `fast`: **10,157** samples across **652** unique labels and 8 tracks.

## 1. Overall Track Summary

General native tracks (`T1`, `T2`, `T3`) report **Covered Macro-F1 (All Macro-F1)** with macro-language alignment; `T4` reports **Strict Script Macro-F1** across all romanized languages (so 20 Indic languages do not drown out East Asian/Slavic/Arabic romanizations), with Micro-Acc in brackets; `T5` reports strict variety/orthography accuracy; `T6` reports All Micro-Acc across loanwords & code-switching; `T7` reports partial AUROC@10% FPR; `T8` reports accuracy with caller prior.

| Model | Labels | T1 Formal<br>Cov (All) F1 | T2 Web<br>Cov (All) F1 | T3 Short<br>Cov (All) F1 | T4 Romanized<br>Macro-F1 [Acc] | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T8 Prior<br>Prior (Base) Acc |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `eldc` | 60 | 97.6% (8.0%) | 94.5% (31.4%) | 94.7% (52.6%) | 0.0% [0.0%] | 72.3% | 80.9% | 0.297 | 70.4% (65.2%) |
| `lingua_high` | 75 | 95.8% (10.0%) | 87.6% (34.7%) | 87.5% (64.7%) | 0.0% [0.0%] | 71.6% | 65.2% | 0.428 | 68.1% (52.7%) |
| `lingua_low` | 75 | 94.6% (9.7%) | 82.2% (32.5%) | 79.4% (59.0%) | 0.0% [0.0%] | 54.0% | 55.1% | 0.363 | 64.9% (43.4%) |
| `fasttext_176_ftz` | 176 | 72.5% (18.1%) | 68.9% (42.0%) | 72.7% (63.1%) | 0.0% [0.0%] | 63.4% | 78.6% | 0.176 | 62.9% (54.0%) |
| `fasttext_176_bin` | 176 | 76.1% (19.2%) | 72.2% (44.2%) | 81.0% (70.1%) | 0.0% [0.0%] | 66.6% | 83.1% | 0.043 | 71.2% (62.1%) |
| `openlid_v3` | 195 | 96.3% (29.4%) | 81.3% (63.2%) | 84.1% (84.1%) | 1.4% [1.2%] | 69.4% | 64.0% | 0.536 | 65.7% (47.8%) |
| `glotlid_v4` | 2401 | 95.2% (83.2%) | 83.9% (82.7%) | 91.2% (91.2%) | 48.0% [40.8%] | 76.3% | 80.7% | 0.806 | 78.7% (63.9%) |
| `py3langid` | 140 | 96.2% (18.3%) | 84.0% (75.6%) | 88.8% (82.8%) | 0.0% [0.0%] | 68.6% | 64.9% | 0.877 | 68.8% (55.1%) |
| `langdetect` | 55 | 98.4% (7.0%) | 86.4% (27.3%) | 84.0% (40.4%) | 0.0% [0.0%] | 64.5% | 59.8% | 0.357 | 47.8% (45.5%) |

### 1.1 Apples-to-Apples Native Comparison (Shared-54 Major Languages)

Evaluated on the exact same 54 major languages supported jointly by `eldc`, `lingua`, `fastText-176`, `OpenLID-v3`, `GlotLID-v4`, and `py3langid` (eliminates coverage-count bias; `langdetect` covers 48 of the 54).

| Model | T1 Formal<br>Macro-F1 / Acc | T2 Web (CommonLID)<br>Macro-F1 / Acc | T3 Short (Tatoeba)<br>Macro-F1 / Acc |
| :--- | :---: | :---: | :---: |
| `eldc` | 99.0% / 99.0% | 94.0% / 94.7% | 95.6% / 95.0% |
| `lingua_high` | 98.2% / 98.0% | 91.4% / 91.0% | 91.1% / 89.8% |
| `lingua_low` | 97.4% / 97.0% | 88.9% / 88.6% | 85.5% / 83.4% |
| `fasttext_176_ftz` | 95.8% / 95.8% | 85.8% / 85.1% | 81.1% / 81.4% |
| `fasttext_176_bin` | 97.5% / 97.1% | 88.0% / 86.9% | 87.0% / 86.9% |
| `openlid_v3` | 98.9% / 98.4% | 86.3% / 83.6% | 87.1% / 84.8% |
| `glotlid_v4` | 99.1% / 98.7% | 92.9% / 90.3% | 93.7% / 90.7% |
| `py3langid` | 98.6% / 98.1% | 91.7% / 89.1% | 91.5% / 90.3% |
| `langdetect` | 77.7% / 83.3% | 78.3% / 77.6% | 66.5% / 71.1% |

## 2. T4 Informal Romanization Breakdown (Strict Script / Lang-Only Accuracy)

| Model | Indic Real (20) | Arabizi Real | Pinyin Chat | Pinyin Compact/v | HSK Pinyin (Synth) | Romaji | Korean Latn | Russian Latn | Arabizi Chat | CHALIS Cyr->Latn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 0.0% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `lingua_high` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `lingua_low` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| `fasttext_176_ftz` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 11.2% |
| `fasttext_176_bin` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.2% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 10.0% |
| `openlid_v3` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.2% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 9.4% / 9.4% |
| `glotlid_v4` | 77.6% / 80.4% | 85.0% / 85.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 83.3% / 83.3% | 5.6% / 5.6% |
| `py3langid` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.2% |
| `langdetect` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

## 3. T5 Cousin Languages & Orthographic Noise Breakdown (Strict Accuracy)

| Model | Cousin Single | Cousin Joint | CHALIS No-Diac | Leetspeak | Homoglyphs | Antspeak | Vie No-Tone | Hans/Hant/Yue | Ind/Zsm | EU No-Diac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 74.5% | 87.1% | 89.3% | 86.7% | 92.0% | 0.0% | 92.0% | 33.3% | 0.0% | 100.0% |
| `lingua_high` | 69.7% | 91.4% | 57.3% | 91.7% | 88.0% | 56.7% | 32.0% | 33.3% | 45.0% | 86.7% |
| `lingua_low` | 56.6% | 67.9% | 64.0% | 75.0% | 49.3% | 0.0% | 28.0% | 33.3% | 40.0% | 83.3% |
| `fasttext_176_ftz` | 64.5% | 82.9% | 42.7% | 93.3% | 64.0% | 28.3% | 4.0% | 57.8% | 50.0% | 90.0% |
| `fasttext_176_bin` | 66.1% | 87.9% | 46.7% | 98.3% | 84.0% | 3.3% | 24.0% | 60.0% | 50.0% | 96.7% |
| `openlid_v3` | 72.5% | 89.3% | 72.0% | 53.3% | 64.0% | 0.0% | 44.0% | 93.3% | 100.0% | 93.3% |
| `glotlid_v4` | 83.3% | 99.3% | 81.3% | 86.7% | 81.3% | 0.0% | 40.0% | 33.3% | 100.0% | 96.7% |
| `py3langid` | 68.9% | 81.4% | 78.7% | 83.3% | 73.3% | 0.0% | 60.0% | 66.7% | 50.0% | 100.0% |
| `langdetect` | 59.0% | 80.0% | 70.7% | 91.7% | 92.0% | 0.0% | 56.0% | 42.2% | 50.0% | 80.0% |

## 4. Accuracy vs. Input Length (T1-T3 Native, Shared-54 Languages)

| Model | 1-10 chars | 11-25 chars | 26-60 chars | 61-150 chars | 151+ chars | ECE (T3 Short) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `eldc` | 82.9% | 94.7% | 98.7% | 99.2% | 99.0% | 0.157 |
| `lingua_high` | 75.2% | 88.1% | 96.0% | 98.0% | 97.5% | 0.143 |
| `lingua_low` | 67.2% | 80.2% | 92.5% | 96.6% | 96.8% | 0.137 |
| `fasttext_176_ftz` | 63.7% | 79.8% | 87.9% | 94.1% | 96.4% | 0.066 |
| `fasttext_176_bin` | 73.3% | 84.4% | 89.6% | 96.1% | 97.1% | 0.055 |
| `openlid_v3` | 55.2% | 83.5% | 92.1% | 97.4% | 98.6% | 0.067 |
| `glotlid_v4` | 72.5% | 91.0% | 95.4% | 98.4% | 98.4% | 0.020 |
| `py3langid` | 70.4% | 88.1% | 95.8% | 98.4% | 98.1% | 0.093 |
| `langdetect` | 55.2% | 68.8% | 80.4% | 83.6% | 83.9% | 0.367 |

![Length Decay](length_decay_fast.png)

## 5. T7 Noise / Non-Language Abstention (Low-FPR Operating Points)

| Model | Full AUROC | pAUC@10% FPR | Recall@1% FPR | Recall@2% FPR | Recall@5% FPR | Default (FPR / Recall) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `eldc` | 0.744 | 0.297 | 7.6% | 15.2% | 38.0% | 49.7% / 96.2% |
| `lingua_high` | 0.926 | 0.428 | 7.2% | 14.4% | 38.8% | 20.5% / 96.2% |
| `lingua_low` | 0.891 | 0.363 | 7.3% | 14.6% | 36.5% | 11.6% / 72.5% |
| `fasttext_176_ftz` | 0.792 | 0.176 | 0.9% | 1.9% | 26.9% | 31.7% / 76.6% |
| `fasttext_176_bin` | 0.770 | 0.043 | 0.0% | 0.3% | 4.1% | 29.4% / 77.5% |
| `openlid_v3` | 0.926 | 0.536 | 17.5% | 34.7% | 61.6% | 12.0% / 79.4% |
| `glotlid_v4` | 0.976 | 0.806 | 58.4% | 72.8% | 85.0% | 4.5% / 83.8% |
| `py3langid` | 0.987 | 0.877 | 63.1% | 86.6% | 94.7% | 15.7% / 99.4% |
| `langdetect` | 0.795 | 0.357 | 8.6% | 17.2% | 43.0% | 9.2% / 51.9% |

![Partial ROC](abstention_roc_fast.png)

## 6. Single-Thread CPU Performance & Resource Footprint

Note: `Peak RSS Delta` = `rss_peak_mb - rss_before_mb` measured after full evaluation in an isolated subprocess (captures lazy-loaded / memory-mapped weights such as `eldc` and `lingua`).

| Model | Disk (MB) | Load (ms) | Peak RSS Delta (MB) | Short P50 / P95 (µs) | Long P50 / P95 (µs) | Short (MB/s) | Long (MB/s) |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `eldc` | 70.86 | 6.9 | 38.5 | 6.3 / 11.5 | 14.2 / 19.8 | 4.02 | 28.74 |
| `lingua_high` | 290.58 | 5.2 | 256.2 | 207.2 / 1042.9 | 1859.8 / 3159.5 | 0.09 | 0.25 |
| `lingua_low` | 290.58 | 6.7 | 272.0 | 207.9 / 692.2 | 2953.8 / 6649.4 | 0.11 | 0.13 |
| `fasttext_176_ftz` | 0.89 | 16.9 | 17.4 | 23.9 / 37.0 | 77.4 / 142.2 | 1.19 | 4.93 |
| `fasttext_176_bin` | 125.19 | 150.5 | 145.7 | 20.1 / 30.3 | 77.9 / 140.7 | 1.43 | 4.98 |
| `openlid_v3` | 1175.47 | 2211.1 | 1244.8 | 74.6 / 111.6 | 348.9 / 579.0 | 0.39 | 1.13 |
| `glotlid_v4` | 744.94 | 1463.5 | 781.8 | 156.3 / 213.9 | 322.9 / 469.4 | 0.19 | 1.25 |
| `py3langid` | 4.37 | 398.2 | 89.2 | 77.0 / 157.7 | 284.1 / 514.9 | 0.35 | 1.38 |
| `langdetect` | 2.10 | 14.8 | 64.9 | 1547.2 / 10684.6 | 3591.5 / 10331.8 | 0.01 | 0.10 |

## 7. T6 Loanwords & Code-Switching Breakdown (All Micro-Acc)

| Model | Short Hard Loanwords | Long Matrix Loanwords | Curated Code-Switch | LinCE Spa-Eng CS | LinCE Hin-Eng CS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `eldc` | 92.3% | 100.0% | 93.3% | 96.6% | 56.2% |
| `lingua_high` | 58.5% | 95.0% | 100.0% | 80.0% | 43.8% |
| `lingua_low` | 58.5% | 90.0% | 100.0% | 64.8% | 31.9% |
| `fasttext_176_ftz` | 86.2% | 100.0% | 100.0% | 93.1% | 55.0% |
| `fasttext_176_bin` | 93.8% | 100.0% | 100.0% | 93.1% | 63.7% |
| `openlid_v3` | 47.7% | 97.5% | 93.3% | 86.2% | 39.4% |
| `glotlid_v4` | 72.3% | 100.0% | 93.3% | 94.5% | 65.6% |
| `py3langid` | 60.0% | 100.0% | 93.3% | 89.7% | 33.1% |
| `langdetect` | 33.8% | 72.5% | 93.3% | 84.8% | 41.2% |

## 8. Diagnostic Romanization Misclassification Samples (T4)

| Text | Gold | `eldc` | `lingua_high` | `fasttext_176_bin` | `openlid_v3` | `glotlid_v4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `salam alaykum kif el 7al` | `ara_Latn` | `cat_Latn` | `msa_Latn` | `ind_Latn` | `mlt_Latn` | `arb_Latn` |
| `marhaba kifak ya sadiqi` | `ara_Latn` | `msa_Latn` | `xho_Latn` | `swa_Latn` | `ktu_Latn` | `hau_Latn` |
| `annyeonghaseyo jal jinaesseoyo` | `kor_Latn` | `und_Zyyy` | `tsn_Latn` | `eng_Latn` | `ibo_Latn` | `cha_Latn` |
| `gamsahamnida jeongmal gomapseumnida` | `kor_Latn` | `und_Zyyy` | `xho_Latn` | `eng_Latn` | `cat_Latn` | `mni_Latn` |
| `nizaiganma` | `zho_Latn` | `und_Zyyy` | `tgl_Latn` | `glg_Latn` | `lvs_Latn` | `alq_Latn` |
| `wobuzhidao` | `zho_Latn` | `und_Zyyy` | `sna_Latn` | `eng_Latn` | `xho_Latn` | `ilb_Latn` |
| `ni zai gan ma` | `zho_Latn` | `tgl_Latn` | `swa_Latn` | `spa_Latn` | `hau_Latn` | `hau_Latn` |
| `wo zai lu shang ma shang dao` | `zho_Latn` | `vie_Latn` | `swa_Latn` | `eng_Latn` | `kac_Latn` | `mhx_Latn` |
| `chotto matte kudasai` | `jpn_Latn` | `nor_Latn` | `swa_Latn` | `fra_Latn` | `dan_Latn` | `nya_Latn` |
| `arigatou gozaimasu` | `jpn_Latn` | `und_Zyyy` | `swa_Latn` | `lit_Latn` | `pol_Latn` | `lit_Latn` |
| `privet kak dela chto novogo` | `rus_Latn` | `slv_Latn` | `hrv_Latn` | `fra_Latn` | `slv_Latn` | `slv_Latn` |
| `spasibo bolshoe za pomoshch` | `rus_Latn` | `slv_Latn` | `yor_Latn` | `hrv_Latn` | `uzn_Latn` | `uzn_Latn` |

