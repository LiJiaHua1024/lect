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

# `lect` Model Weights (`v0.1.0` / `lect_v2b`)

Fast, accurate, lightweight language identification — from formal prose to every dia**lect**, socio**lect**, and idio**lect** others neg**lect**.

Pretrained zero-copy `.lect` binary model bundles for the [`lect`](https://github.com/LiJiaHua1024/lect) language identification library.

## Files

| File | Variant | Size | SHA-256 | Description |
| :--- | :--- | ---: | :--- | :--- |
| `lect_v2b.lect` | `default` | 36.98 MB | `bdafa60bc09f39318e0a167051ff8fa5cefd13b161aed2a0a30c039f21ffa589` | Full two-stage orthogonal cascade (`Stage-1 HashLinear INT8` + `Stage-2 LayerNorm Dual-Head ByteCNN`) |
| `lect_v2b_fast.lect` | `fast` | 33.24 MB | `e0cba91b8bc4aacd7fe8da3dd4e7358f410b8d2c1bf1351bdcb6d2d2d4252e50` | Slim Stage-1 INT8-only bundle (~19.5 µs short P50) |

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

`lect` automatically downloads and SHA-256 verifies `lect_v2b.lect` on first use into `~/.cache/lect/`.

## Architecture & Training Summary

- **Taxonomy**: 122 classes — 95 mainstream native language/script classes (separating `zho_Hans`/`zho_Hant`/`yue_Hant`, `srp_Cyrl`/`srp_Latn`, `ind_Latn`/`msa_Latn`, `nob_Latn`/`nno_Latn`), 25 informal keyboard romanizations (East/SE Asian, 14 South Asian, Middle Eastern & Cyrillic-to-Latin), plus `zxx_Zxxx` (non-language/code/domains/emails/plates/gibberish) and `und_Zyyy`.
- **Training Data**: 6.56M source-disjoint samples drawn from HPLT 2.0 Cleaned, OPUS-100, and FineWeb-2 (including Egyptian/Levantine/Darija/Gulf Dialectal Arabic), combined with 566,909 Goldilocks active-learning hard boundary examples and procedural orthographic/romanization/code-switch/noise synthesis. 100% filtered against a frozen 15.9M-hash decontamination index covering all evaluation sources.
- **Evaluation (`LectBench-Full v0.2`, 69,605 samples)**:
  - T1 Formal Shared-54: **98.9% F1 / 98.8% Acc**
  - T2 Web Shared-54: **92.5% F1 / 92.5% Acc**
  - T3 Short Shared-54: **94.2% F1 / 93.4% Acc** (`1–10 chars`: **81.0%**, `ECE = 0.013`)
  - T4 Informal Romanization: **55.9% Macro-F1 / 60.3% Acc** (`fast`: 56.5% / 61.5%)
  - T5 Orthography & Close Varieties: **88.8% Strict Acc**
  - T6 Loanwords & Code-Switching: **87.4% All Acc**
  - T7 Noise Abstention: **pAUC@10% = 0.961**, **Rec@1% FPR = 94.6%**
  - T8 Caller-Prior Routing: **91.0%**
  - Single-thread CPU runtime (zero PyTorch/ONNX): **31.7 MB net RAM**, **5.4 ms cold load**, **24.4 µs short P50**, **48.6 µs long P50**.

## License

Dual-licensed under `MIT OR Apache-2.0`.
