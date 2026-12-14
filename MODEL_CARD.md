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

# `lect` Model Weights (`v0.3.0` / `lect_v03`)

Fast, accurate, lightweight language identification — from formal prose to every dia**lect**, socio**lect**, and idio**lect** others neg**lect**.

Pretrained zero-copy `.lect` binary model bundles for the [`lect`](https://github.com/LiJiaHua1024/lect) language identification library.

## Files

| File | Variant | Version | Size | SHA-256 | Description |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `lect_v03.lect` | `default` | `v0.3.0` | 39.56 MB | `a8e5f07418fc3cd5b106580d127e50ea4bf1e70fc31d9e3592dbfc6c3b12cfb1` | Full two-stage orthogonal cascade (`Stage-1 512K HashLinear INT8` + `Stage-2 160ch×3 Dilated Dual-Head ByteCNN`) |
| `lect_v03_fast.lect` | `fast` | `v0.3.0` | 33.24 MB | `0c84631a11e7006964a9a46b33b5836577c79362d773b1bed4b0959bb7cd82fa` | Slim Stage-1 INT8-only bundle (~11.7 µs short P50, 93.7% noise recall @ 1% FPR) |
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

`lect` automatically downloads and SHA-256 verifies `lect_v03.lect` on first use into `~/.cache/lect/`.

## Architecture & Training Summary (`v0.3.0`)

- **Taxonomy**: 122 classes — 95 mainstream native language/script classes (separating `zho_Hans`/`zho_Hant`/`yue_Hant`, `srp_Cyrl`/`srp_Latn`, `ind_Latn`/`msa_Latn`, `nob_Latn`/`nno_Latn`), 25 informal keyboard romanizations (East/SE Asian, 14 South Asian, Middle Eastern & Cyrillic-to-Latin), plus `zxx_Zxxx` (non-language/code/SQL/CLI/JSON/domains/emails/plates/gibberish) and `und_Zyyy`.
- **Training Data**: 8.40M source-disjoint samples drawn from high-purity HPLT 2.0 Cleaned, OPUS-100, and FineWeb-2 (including Egyptian/Levantine/Darija/Gulf Dialectal Arabic), enriched with 53,823 LLM-curated rows across two distillation rounds (31K colloquial WhatsApp/chat romanizations across 22 languages with balanced Arabizi digit rates, 13K close-cousin contrastive sentences & QBC adjudications, 6K short mixed-script dev/chat utterances, and 3.5K realistic production code/SQL/CLI/JSON/stacktrace snippets) plus single-space & multi-space antspeak augmentation. 100% filtered against a frozen 15.9M-hash decontamination index covering all evaluation sources.
- **Architecture**: Zero-inflation Stage-1 (`512K × 64` INT8 HashLinear, 33.24 MB) cascaded with an upgraded Stage-2 (`160ch × 3` dilated `[2,4,8]` LayerNorm Dual-Head ByteCNN, 6.33 MB) — chosen via controlled 37 MB / 40 MB / 57 MB ablation to maximize accuracy per megabyte with zero P50 latency regression.
- **Evaluation (`LectBench-Full v0.2`, 69,605 samples)**:
  - T1 Formal Shared-54: **98.9% F1 / 98.7% Acc**
  - T2 Web Shared-54: **90.4% F1 / 92.0% Acc**
  - T3 Short Shared-54: **94.5% F1 / 93.9% Acc** (`1–10 chars`: **80.6%**, `26–60 chars`: **96.7%**, `ECE = 0.020`)
  - T4 Informal Romanization: **61.2% Macro-F1 / 65.5% Acc** (covered 25 classes: **87.5% F1 / 86.3% Acc**; compact pinyin **100.0%**, pinyin chat **98.6%**, Arabizi chat **96.7%**, romaji **95.0%**, Cyrillic-to-Latin **74.6%**)
  - T5 Orthography & Close Varieties: **91.0% Strict Acc** (`antspeak`: **86.5%**, `leetspeak`: **97.2%**, `homoglyphs`: **87.7%**, `cousin_single`: **84.3%**, `cousin_joint`: **98.6%**)
  - T6 Loanwords & Code-Switching: **92.4% All Acc** (`short_hard_loanwords`: **90.8%**, `long_matrix`: **100.0%**, `LinCE Spa-Eng`: **97.9%**, `LinCE Hin-Eng`: **86.7%**)
  - T7 Noise Abstention: **pAUC@10% = 0.973**, **Rec@1% FPR = 96.8%**, **Rec@5% FPR = 97.4%**, out-of-the-box code snippet abstention **97.5%** (`+32.5 pp` over `v0.2`)
  - T8 Caller-Prior Routing: **88.8%**
  - Single-thread CPU runtime (zero PyTorch/ONNX): **35.0 MB net RAM**, **5.7 ms cold load**, **14.5 µs short P50**, **36.1 µs long P50** (`fast`: 27.0 MB RAM, **11.7 µs short / 28.4 µs long P50**, **93.7%** noise recall @ 1% FPR).

## License

Dual-licensed under `MIT OR Apache-2.0`.
