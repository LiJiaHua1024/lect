---
license: apache-2.0
license_name: mit-or-apache-2.0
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

# `lect` Model Weights (`v0.4.0` / `lect_v04`)

Fast, accurate, lightweight language identification — from formal prose to every dia**lect**, socio**lect**, and idio**lect** others neg**lect**.

Pretrained zero-copy `.lect` binary model bundles for the [`lect`](https://github.com/LiJiaHua1024/lect) language identification library.

## Files

| File | Variant | Version | Size | SHA-256 | Description |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `lect_v04.lect` | `default` | `v0.4.0` | 31.41 MB | `f21992cf594e47e7203f4975cd678dd9e6c9bec48c52009276515c0aa460f966` | Full two-stage orthogonal cascade (`Stage-1 1M×48 UINT4 HashLinear` + `Stage-2 160ch×3 FP16 KD Dual-Head ByteCNN`) |
| `lect_v04_fast.lect` | `fast` | `v0.4.0` | 28.22 MB | `1379b74ad517df6504946655b47bd6485c9cbca2d827e3e42ed0d9150712c621` | Slim KD-distilled `1M×48 UINT4` Stage-1-only bundle (~3.8 µs short P50 in `v0.4.1+`, 26.0 MB RAM, beats 1.37 GB `lingua-high` solo) |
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
# zho_Latn True 0.998
```

`lect` automatically downloads and SHA-256 verifies `lect_v04.lect` on first use into `~/.cache/lect/`.

## Architecture & Training Summary (`v0.4.0`)

- **Taxonomy**: 122 classes — 95 mainstream native language/script classes (separating `zho_Hans`/`zho_Hant`/`yue_Hant`, `srp_Cyrl`/`srp_Latn`, `ind_Latn`/`msa_Latn`, `nob_Latn`/`nno_Latn`), 25 informal keyboard romanizations (East/SE Asian, 14 South Asian, Middle Eastern & Cyrillic-to-Latin), plus `zxx_Zxxx` (non-language/code/SQL/CLI/JSON/domains/emails/plates/dates/gibberish) and `und_Zyyy`.
- **Training Data (`scale_v5`)**: 8.46M source-disjoint samples drawn from high-purity HPLT 2.0 Cleaned, OPUS-100, and FineWeb-2, enriched with three rounds of LLM-curated data including 18,004 universal 1–3 word everyday vocabulary rows across 77 shared-script native languages, 6,000 targeted linguistic-gap rows (ASCII Ekavian `srp_Latn`, Maghrebi Darija Arabizi, contrastive `urd_Latn`/`hin_Latn`), and 2,602 audited dirty upstream crawl labels purged (+ 35,725 additional extreme crawl mislabels auto-denoised during distillation). 100% filtered against a frozen 15.9M-hash decontamination index covering all evaluation sources.
- **Cross-Architecture Knowledge Distillation & Engineering**:
  - **Stage-1 (`1M × 48` Block-16 AVX2+FMA Asymmetric `UINT4` HashLinear, 28.22 MB)**: Doubles bucket capacity (`512K → 1M`) while shrinking 5.0 MB to fit inside a 32 MB L3 cache. Paired with UTS #39 mixed-script homoglyph skeleton restoration, fullwidth/math-alnum normalization, zero-width stripping, and double-space antspeak collapse (`99.7%` homoglyph accuracy).
  - **Stage-2 (`160ch × 3` Dilated `[2,4,8]` LayerNorm Dual-Head ByteCNN, 3.17 MB FP16 on disk)**: Distilled via Top-8 soft logits (`T=1.5`) from a 278M cross-architecture ensemble teacher (`0.65×1M-HashLinear + 0.35×xlm-roberta-base`, Dev `93.09%`), trained with Unicode-aware online dynamic 1–4 word-boundary cropping and weight EMA (`0.999`). Total default bundle shrinks **`39.56 MB → 31.41 MB` (`-8.15 MB`)**.
- **Evaluation (`LectBench-Full v0.2`, 69,605 samples)**:
  - T1 Formal Shared-54: **98.9% F1 / 98.7% Acc** (All-covered F1: **95.9%**)
  - T2 Web Shared-54: **91.3% F1 / 92.4% Acc** (beats `eldc` by +1.0 pp F1)
  - T3 Short Shared-54: **94.7% F1 / 94.0% Acc** (`1–10 chars`: **81.0%**, `11–25 chars`: **92.4%**, `ECE = 0.018`, `fast ECE = 0.016`)
  - T4 Informal Romanization: **61.6% Macro-F1 / 66.3% Acc** (covered 25 classes: **88.8% F1 / 87.4% Acc**; Arabizi chat **100.0%**, real Arabizi **82.7%** beating 745 MB `glotlid_v4`, spaced pinyin **98.6%**, compact pinyin **97.5%**, romaji **95.0%**, Korean Latin **94.0%**, Russian Latin **90.0%**)
  - T5 Orthography & Close Varieties: **92.0% Strict Acc** (`homoglyphs`: **99.7%**, `no_diacritics`: **97.5%**, `leetspeak`: **97.2%**, `antspeak`: **85.8%**, `cousin_joint`: **98.5%**)
  - T6 Loanwords & Code-Switching: **92.8% All Acc** (`LinCE Spa-Eng`: **97.9%**, `LinCE Hin-Eng`: **88.7%**, `long_matrix`: **97.5%**, `short_hard_loanwords`: **89.2%**)
  - T7 Noise Abstention: **pAUC@10% = 0.968**, **Rec@2% FPR = 97.1%**, **Rec@5% FPR = 97.5%**, default operating point **98.0% recall @ 7.3% FPR**, code snippet abstention **97.5%**
  - T8 Caller-Prior Routing: **89.0%** (`Macro-F1 84.8%`)
  - Single-thread CPU runtime (`v0.4.1+`, zero PyTorch/ONNX, Ryzen 5 5600X AVX2): **31.4 MB net RAM**, **16.3 ms cold load** (includes INT8 panel packing), **5.8 µs short P50 (~260 µs P95)**, **18.3 µs long P50** (`fast`: 26.0 MB RAM, **3.8 µs short / 11.6 µs long P50**). Multi-core `detect_batch()` reaches **1.87M lines/s** (`fast` short) / **118k lines/s** (`auto` short).
  - Interactive browser demo (WebAssembly): [Hugging Face Spaces](https://huggingface.co/spaces/LiJiaHua1024/lect).
- **Untouched Blind Third-Party Verification (463,864 samples)**:
  - `lingua` Official 75-Lang (225,000 rows): **86.97%** (`97.12% / 88.99% / 74.79%`) — 3-for-3 sweep over 1,370 MB `lingua-high` (`86.42%`); `28.2 MB fast` hits **86.50%** solo.
  - `papluca` HF #1 LID (10,000 rows): **99.57%** (`20L`) / **99.50%** (`122L` open-set, surpassing 745 MB `glotlid_v4` `99.48%`).
  - `eld` Official 5-Suite (228,864 rows): **94.27%** (`60L`: `tweets 99.67%`, `big-test 99.55%`, `sentences 99.35%`, `word-pairs 92.94%`, `single-words 79.83%`) / **93.02%** (`122L`).

## License

Dual-licensed under `MIT OR Apache-2.0`.
