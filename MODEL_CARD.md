---
license: other
license_name: mit-or-apache-2.0
license_link: https://github.com/LiJiaHua1024/lect/blob/main/LICENSE-MIT
language:
- multilingual
tags:
- language-identification
- lid
- text-classification
- romanization
- rust
- lightweight
library_name: lect
---

# `lect` Model Weights (`v0.5.0` / `lect_v05`)

Fast, accurate, lightweight language identification — from formal prose to every dia**lect**, socio**lect**, and idio**lect** others neg**lect**.

Pretrained zero-copy `.lect` binary model bundles for the [`lect`](https://github.com/LiJiaHua1024/lect) language identification library.

## Files

| File | Variant | Version | Size | SHA-256 | Description |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `lect_v05.lect` | `default` | `v0.5.0` | 31.41 MB | `10972a2f88e88028b185cf18412e164a3695885dbd11813b114f80f70ec1d0a7` | Full two-stage orthogonal cascade (`Stage-1 1M×48 UINT4 3-Way Exact-LSE KD HashLinear` + `Stage-2 160ch×3 FP16 Residual Specialist ByteCNN`) |
| `lect_v05_fast.lect` | `fast` | `v0.5.0` | 28.22 MB | `efc3a1c8cbb615ec09fdad5d0ca3e3a0e0e0243f04200c32d579ae7cca44ebf2` | Slim `1M×48 UINT4` Stage-1-only bundle (~2.6–5.4 µs short P50, 28.2 MB RAM, 95.42% on `eld` 60L and 89.25% on `lingua` 75L solo) |
| `lect_v04.lect` | legacy `default` | `v0.4.0` | 31.41 MB | `f21992cf594e47e7203f4975cd678dd9e6c9bec48c52009276515c0aa460f966` | Retained for `lect==0.4.x` backward compatibility |
| `lect_v04_fast.lect` | legacy `fast` | `v0.4.0` | 28.22 MB | `1379b74ad517df6504946655b47bd6485c9cbca2d827e3e42ed0d9150712c621` | Retained for `lect==0.4.x` backward compatibility |
| `lect_v03.lect` | legacy `default` | `v0.3.0` | 39.56 MB | `a8e5f07418fc3cd5b106580d127e50ea4bf1e70fc31d9e3592dbfc6c3b12cfb1` | Retained for `lect==0.3.0` backward compatibility |
| `lect_v03_fast.lect` | legacy `fast` | `v0.3.0` | 33.24 MB | `0c84631a11e7006964a9a46b33b5836577c79362d773b1bed4b0959bb7cd82fa` | Retained for `lect==0.3.0` backward compatibility |
| `lect_v02.lect` | legacy `default` | `v0.2.0` | 36.98 MB | `eade43c45caa96ca9c91429a66283aadfba2f3b2283b6b47f2182778a22c2a78` | Retained for `lect==0.2.0` backward compatibility |
| `lect_v02_fast.lect` | legacy `fast` | `v0.2.0` | 33.24 MB | `7a7e62fd252b1dd9c63a80f898a39e16f7fb652d9f128ad8b386450d9eaa4100` | Retained for `lect==0.2.0` backward compatibility |
| `lect_v2b.lect` | legacy `default` | `v0.1.0` | 36.98 MB | `bdafa60bc09f39318e0a167051ff8fa5cefd13b161aed2a0a30c039f21ffa589` | Retained for `lect==0.1.0` backward compatibility |
| `lect_v2b_fast.lect` | legacy `fast` | `v0.1.0` | 33.24 MB | `e0cba91b8bc4aacd7fe8da3dd4e7358f410b8d2c1bf1351bdcb6d2d2d4252e50` | Retained for `lect==0.1.0` backward compatibility |

## Usage

```bash
pip install lect
```

```python
import lect

res = lect.detect("ni zai gan ma ne, deng wo yi xia")
print(res.label, res.is_romanized, res.prob)
# zho_Latn True 0.996
```

`lect` automatically downloads and SHA-256 verifies `lect_v05.lect` on first use into `~/.cache/lect/`.

## Architecture & Training Summary (`v0.5.0`)

- **Taxonomy**: 122 classes — 95 mainstream native language/script classes (separating `zho_Hans`/`zho_Hant`/`yue_Hant`, `srp_Cyrl`/`srp_Latn`, `ind_Latn`/`msa_Latn`, `nob_Latn`/`nno_Latn`), 25 informal keyboard romanizations (East/SE Asian, 14 South Asian, Middle Eastern & Cyrillic-to-Latin), plus `zxx_Zxxx` (non-language/code/SQL/CLI/JSON/domains/emails/plates/dates/gibberish) and `und_Zyyy`.
- **Training Data (`scale_v6`)**: 8.89M document-disjoint training rows (`val_select = 100,790`, `val_cal = 100,974` split cleanly so model selection and temperature/cascade calibration never share validation data) drawn from HPLT 2.0 Cleaned, OPUS-100, and FineWeb-2, augmented with targeted LLM-curated datasets covering noisy web prose, short chat, Title Case titles, food ingredient lists, colloquial Arabic dialects, Levantine/Maghrebi Arabizi, Indic romanization, and close cousin pairs. Additionally enriched with 4.4M teacher-gated, script-verified, decontaminated 1-word and 2-word phrases mined from `scale_v6` (`teacher_gold_prob >= 0.65`, purges 566k noisy crawl rows). 100% filtered against DecontamIndex v2 (exact, 6–11 char short exact, space-folded romanization, and 30-char shingle hashes).
- **3-Way Exact-LSE Knowledge Distillation & Residual Specialist Training**:
  - **Teacher Ensemble**: 3-way cross-architecture ensemble combining `HashLinear + xlm-roberta-base + cis-lmu/glot500-base`, cached with Top-16 logits plus exact full-vocabulary `logsumexp` at `T=1.0` and `T=1.5` so tail probability mass across the remaining 106 classes is preserved without truncation distortion.
  - **Stage-1 (`1M × 48` Block-16 Asymmetric `UINT4` HashLinear, 28.22 MB)**: Jointly trained on `scale_v6` Exact-LSE KD, 4.4M clean 1-word/2-word soft posteriors, online Title Case / ALL-CAPS jitter, and targeted domain data. Unchanged 28.22 MB footprint.
  - **Stage-2 (`160ch × 3` Dilated `[2,4,8]` LayerNorm Dual-Head ByteCNN, 3.17 MB FP16 on disk)**: Residual specialist fine-tuned on Stage-1-routed samples, 1.2M clean short phrases with real UTF-8 case variation, and online bit-exact multi-language antspeak augmentation (`val_cal ECE = 0.0045`). Unchanged 31.41 MB default bundle size.
- **Evaluation (`LectBench-Full v0.2`, 69,605 samples)**:
  - T1 Formal Shared-54: **98.9% F1 / 98.8% Acc** (All-covered F1: **95.8%**)
  - T2 Web Shared-54: **93.6% F1 / 93.4% Acc** (`+2.3 pp F1` over `v0.4`, `+3.2 pp F1` over `eldc`)
  - T3 Short Shared-54: **95.2% F1 / 94.6% Acc** (`1–10 chars`: **83.1%** beating `eldc`'s 82.0%, `11–25 chars`: **93.5%**, `ECE = 0.017`)
  - T4 Informal Romanization: **63.1% All Macro-F1 / 67.7% All Acc** (covered 25 classes: **91.1% F1 / 89.3% Acc**; compact pinyin **100.0%**, romaji **100.0%**, spaced pinyin **98.6%**, Korean Latin **98.0%**, Russian Latin **96.0%**, real Indic Latin **91.8%**, real Arabizi **86.7%** vs `glotlid_v4`'s 81.0%)
  - T5 Orthography & Close Varieties: **92.4% Strict Acc** (`homoglyphs`: **99.7%**, `leetspeak`: **98.5%**, `no_diacritics`: **97.5%**, `cousin_single`: **85.8%**, `cousin_joint`: **98.2%**, `antspeak`: **80.5%**)
  - T6 Loanwords & Code-Switching: **92.0% All Acc** (`LinCE Spa-Eng`: **98.6%**, `LinCE Hin-Eng`: **84.1%**, `long_matrix`: **100.0%**, `short_hard_loanwords`: **93.8%**)
  - T7 Noise Abstention: **Full AUROC = 0.997**, **pAUC@10% = 0.978**, **Rec@1% FPR = 96.8%**, **Rec@2% FPR = 97.5%**, **Rec@5% FPR = 98.0%**, default operating point **98.0% recall @ 4.8% FPR** (down from 7.3% FPR in `v0.4`)
  - T8 Caller-Prior Routing: **90.4%** (both `fast` and `auto`)
  - Single-thread CPU runtime (`v0.5.0`, Ryzen 5 5600X AVX2): **34.3 MB post-warmup net RAM** (28.2 MB `fast`), **14.8 ms cold load**, direct P50 **4.9 µs short / 6.3 µs long** (`auto`, ~290–335 µs short P95 when Stage-2 triggers; ~31 µs on 1 MB docs via `O(1)` sampling), **2.6 µs short / 6.6 µs long** (`fast`). Multi-core `detect_batch()` reaches **1.66M lines/s** (`fast` short) / **183k lines/s** (`auto` short).
  - Interactive browser demo (WebAssembly): [Hugging Face Spaces](https://huggingface.co/spaces/LiJiaHua1024/lect).
- **Untouched Blind Third-Party Verification (463,864 samples)**:
  - `lingua` Official 75-Lang (225,000 rows, official macro-75): **89.27%** (`75L`: `97.21% / 90.97% / 79.61%`, `+2.85 pp` over 1,370 MB `lingua-high` `86.42%` and `+5.35 pp` on single words) / **88.59%** (`122L` open-set); `28.2 MB fast` hits **89.25%** (`75L`) / **88.63%** (`122L`).
  - `papluca` HF #1 LID (10,000 rows): **99.57%** (`20L`) / **99.52%** (`122L` open-set, surpassing 745 MB `glotlid_v4` `99.48%`).
  - `eld` Official 5-Suite (228,864 rows): **95.45%** (`60L`: `tweets 99.72%`, `big-test 99.57%`, `sentences 99.34%`, `word-pairs 94.69%`, `single-words 83.91%`, surpassing `eldc v3` `94.69%` and `82.01%` single-words on its own benchmark) / **94.47%** (`122L`); `28.2 MB fast` hits **95.42%** (`60L`, `83.92%` single-words).

## License

Dual-licensed under `MIT OR Apache-2.0`.
