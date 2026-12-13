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

# `lect` Model Weights (`v0.2.0` / `lect_v02`)

Fast, accurate, lightweight language identification — from formal prose to every dia**lect**, socio**lect**, and idio**lect** others neg**lect**.

Pretrained zero-copy `.lect` binary model bundles for the [`lect`](https://github.com/LiJiaHua1024/lect) language identification library.

## Files

| File | Variant | Version | Size | SHA-256 | Description |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `lect_v02.lect` | `default` | `v0.2.0` | 36.98 MB | `eade43c45caa96ca9c91429a66283aadfba2f3b2283b6b47f2182778a22c2a78` | Full two-stage orthogonal cascade (`Stage-1 HashLinear INT8` + `Stage-2 LayerNorm Dual-Head ByteCNN`) |
| `lect_v02_fast.lect` | `fast` | `v0.2.0` | 33.24 MB | `7a7e62fd252b1dd9c63a80f898a39e16f7fb652d9f128ad8b386450d9eaa4100` | Slim Stage-1 INT8-only bundle (~12.3 µs short P50) |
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

`lect` automatically downloads and SHA-256 verifies `lect_v02.lect` on first use into `~/.cache/lect/`.

## Architecture & Training Summary (`v0.2.0`)

- **Taxonomy**: 122 classes — 95 mainstream native language/script classes (separating `zho_Hans`/`zho_Hant`/`yue_Hant`, `srp_Cyrl`/`srp_Latn`, `ind_Latn`/`msa_Latn`, `nob_Latn`/`nno_Latn`), 25 informal keyboard romanizations (East/SE Asian, 14 South Asian, Middle Eastern & Cyrillic-to-Latin), plus `zxx_Zxxx` (non-language/code/domains/emails/plates/gibberish) and `und_Zyyy`.
- **Training Data**: 8.17M source-disjoint samples drawn from high-purity HPLT 2.0 Cleaned, OPUS-100, and FineWeb-2 (including Egyptian/Levantine/Darija/Gulf Dialectal Arabic), enriched with LLM-curated close-cousin QBC adjudications, colloquial phone/WhatsApp romanizations across 22 languages, authentic short mixed-script dev/chat and loanword utterances, and symmetrically capped (≤5%) non-cousin hard examples. 100% filtered against a frozen 15.9M-hash decontamination index covering all evaluation sources.
- **Evaluation (`LectBench-Full v0.2`, 69,605 samples)**:
  - T1 Formal Shared-54: **98.9% F1 / 98.7% Acc**
  - T2 Web Shared-54: **91.0% F1 / 92.3% Acc**
  - T3 Short Shared-54: **94.6% F1 / 94.0% Acc** (`1–10 chars`: **81.0%**, `11–25 chars`: **92.1%**, `ECE = 0.020`)
  - T4 Informal Romanization: **59.7% Macro-F1 / 63.3% Acc** (covered 25 classes: **85.2% F1 / 83.4% Acc**)
  - T5 Orthography & Close Varieties: **89.5% Strict Acc** (`antspeak`: 75.2%, `leetspeak`: 95.5%, `cousin_single`: 84.3%)
  - T6 Loanwords & Code-Switching: **92.0% All Acc** (`short_hard_loanwords`: 87.7%, `LinCE Hin-Eng`: 87.7%)
  - T7 Noise Abstention: **pAUC@10% = 0.969**, **Rec@1% FPR = 94.9%**, **Rec@5% FPR = 97.6%**
  - T8 Caller-Prior Routing: **90.4%**
  - Single-thread CPU runtime (zero PyTorch/ONNX): **31.7 MB net RAM**, **6.2 ms cold load**, **14.6 µs short P50**, **34.1 µs long P50** (`fast`: 27.0 MB RAM, **12.3 µs short / 30.2 µs long P50**).

## License

Dual-licensed under `MIT OR Apache-2.0`.
