# lect

Fast, accurate, lightweight language identification — from formal prose to every dia**lect**, socio**lect**, and idio**lect** others neg**lect**.

[![PyPI](https://img.shields.io/pypi/v/lect)](https://pypi.org/project/lect/)
[![Python](https://img.shields.io/pypi/pyversions/lect)](https://pypi.org/project/lect/)
[![CI](https://github.com/LiJiaHua1024/lect/actions/workflows/ci.yml/badge.svg)](https://github.com/LiJiaHua1024/lect/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/LiJiaHua1024/lect)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](LICENSE-MIT)

`lect` is a zero-dependency language identification library powered by a native Rust inference core, handling long formal prose, short chat messages, code/noise abstention, and 25 informal keyboard romanizations (toneless pinyin, romaji, Hinglish, Arabizi, Cyrillic-to-Latin, and more).

## Why `lect`?

Mainstream open-source LID libraries force an uncomfortable trade-off:

- Fast dictionary / n-gram libraries (`eld`, `fastText`, `py3langid`) drop to **0%** on informal romanizations (`ni zai gan ma`, `chotto matte kudasai`, `bhai kal milte hain`), confuse short chats across close varieties, or lack reliable low-FPR noise/code abstention.
- Heavy or broad models (`lingua` ~1.37 GB RAM / ~1.6 ms long, `GlotLID` 745 MB RAM, `OpenLID` 1.2 GB RAM) carry steep memory and latency footprints while still missing East/SE Asian romanizations or dropping sharply on 1–10 character inputs.

`lect` uses a **two-stage orthogonal neural cascade** compiled into a zero-dependency Rust extension (`PyO3` + `memmap2` + `rayon` + runtime AVX2/FMA/F16C SIMD with dynamic `u7×i8` INT8 microkernels and portable FP32 fallbacks on ARM64 / non-AVX2 CPUs):

- **Stage-1 (`HashLinear UINT4`, 28.2 MB)**: Register-pinned AVX2+FMA+F16C asymmetric 4-bit quantized `1M × 48` multi-granularity Slice-by-4 CRC32 hash table + UTS #39 mixed-script homoglyph skeleton restoration + single-pass 50-dim Unicode structural vector + L1-resident INT8 MLP -> calibrated logits in **~3.8 µs** (short) / **~11.6 µs** (long) via Python `lect.detect(mode="fast")` (**1.87M lines/s** batch on 6C/12T). Fits inside a 32 MB L3 cache; ~72.5% of clean prose exits immediately at Stage-1.
- **Stage-2 (`FP16 KD Dual-Head ByteCNN`, 3.17 MB on disk)**: Length-invariant multi-scale UTF-8 byte 1D-CNN (`k=3,5,7` + 3 stacked dilated depthwise-separable blocks `[2,4,8]` + tri-pooling + single/multi-space antspeak auto-collapse) distilled from a 278M cross-architecture ensemble teacher with online word-boundary cropping and weight EMA, accelerated via fused AVX2 ops and saturation-free `u7×i8` `VPMADDUBSW` GEMM (262 GOPS/s on Zen 3), plus a dedicated binary noise/OOD head triggered only on short, ambiguous, noisy, or non-prose inputs.

| Footprint (`lect` default cascade, Ryzen 5 5600X AVX2) | Value |
| :--- | :--- |
| Runtime Python dependencies | **0** (no PyTorch, ONNX Runtime, or NumPy) |
| Wheel size (`cp310-abi3`, Python ≥ 3.10) | **~400–550 KB** |
| Model bundle on disk | **31.41 MB** (`28.22 MB` fast Stage-1-only variant) |
| Net RAM (`mmap` zero-copy + packed INT8 S2) | **31.4 MB** (`26.0 MB` fast mode) |
| Cold load time | **16.3 ms** (`5.2 ms` fast mode) |
| Python `lect.detect()` P50 (short / long) | **5.8 µs / 18.3 µs** (`3.8 µs / 11.6 µs` fast mode) |
| Multi-core `lect.detect_batch()` throughput | **118k lines/s** (`1.87M lines/s` fast short · `520k lines/s` fast long) |
| Supported classes | **122** (95 native + 25 informal romanizations + `zxx`/`und`) |

## Installation

```bash
pip install lect
# or with uv
uv add lect
```

On first use, `lect` automatically downloads the SHA-256 verified `lect_v04.lect` bundle (31.41 MB) into `~/.cache/lect/` from Hugging Face (with automatic fallback to GitHub Releases). For Docker images or offline environments:

```bash
lect download                    # pre-download default cascade bundle (31.41 MB)
lect download --variant fast     # optional slim Stage-1-only bundle (28.22 MB)
```

Custom mirrors and offline paths are supported via environment variables:
- `LECT_MODEL_PATH=/path/to/lect_v04.lect` — load a local bundle with zero network access
- `LECT_CACHE_DIR=/path/to/cache` — override default `~/.cache/lect`
- `HF_ENDPOINT=https://hf-mirror.com` — use a custom Hugging Face mirror
- `LECT_MIRROR_URLS=https://mirror.internal/lect` — comma-separated custom mirror URLs

## Quickstart

### Python API

```python
import lect

# Native prose & short conversational text
res = lect.detect("Hold on, I will be right back.")
print(res.label, res.iso639_1, f"{res.prob:.3f}", res.is_reliable)
# -> eng_Latn en 0.999 True

# Informal keyboard romanization (toneless pinyin, romaji, Hinglish, Arabizi, etc.)
res = lect.detect("ni zai gan ma ne, deng wo yi xia")
print(res.label, res.is_romanized, f"{res.prob:.3f}")
# -> zho_Latn True 0.989

# Non-linguistic noise / code / bare domains / emails / license plates
res = lect.detect("suministros.finanzas.es")
print(res.label, res.is_noise, res.is_reliable)
# -> zxx_Zxxx True False

# Caller candidates & Bayesian priors (accepts ISO-639-1, BCP-47, canonical labels, or aliases)
res = lect.detect("c'est bon", candidates=["en", "fr", "de"])
res = lect.detect("ok", candidates=["en", "ja"], priors={"ja": 0.9, "en": 0.1})

# Top-k candidates
top3 = lect.detect_top_k("Guten Morgen, wie geht es dir?", k=3)

# High-throughput batch inference (multi-core Rayon, Python GIL released)
results = lect.detect_batch(["hello world", "chotto matte kudasai", "kevin71@hotmail.com"])

# Ultra-fast Stage-1-only mode (~3.8 us P50 single / 1.87M lines/s batch)
fast_res = lect.detect("Bonjour tout le monde", mode="fast")
```

### Command-Line Interface

```bash
lect "ni zai gan ma ne"
# zho_Latn    94.0% [zh, romanized]

lect --top-k 3 --json "chotto matte kudasai"
cat messages.txt | lect --mode fast
lect info
lect languages
```

## Supported Taxonomy (122 Classes)

- **95 Native Language/Script Classes**: Strict superset of `eld` (60) and `lingua` (75), cleanly separating `zho_Hans` / `zho_Hant` / `yue_Hant`, `srp_Cyrl` / `srp_Latn`, `ind_Latn` / `msa_Latn`, and `nob_Latn` / `nno_Latn`.
- **25 Informal Keyboard Romanizations**:
  - East & SE Asian: `zho_Latn` (toneless pinyin incl. compact & `v` for `ü`), `jpn_Latn` (romaji), `kor_Latn`, `tha_Latn`
  - South Asian (14): `hin_Latn`, `urd_Latn`, `ben_Latn`, `tam_Latn`, `tel_Latn`, `mar_Latn`, `guj_Latn`, `kan_Latn`, `mal_Latn`, `pan_Latn`, `nep_Latn`, `ori_Latn`, `asm_Latn`, `sin_Latn`
  - Middle Eastern & European (7): `ara_Latn` (Arabizi), `fas_Latn` (Finglish), `ell_Latn` (Greeklish), `rus_Latn`, `ukr_Latn`, `bul_Latn`, `mkd_Latn`
- **2 Special Abstention Classes**: `zxx_Zxxx` (code, logs, URLs, bare domains, bare emails, license plates, hashes, gibberish) and `und_Zyyy` (truly ambiguous 1–2 char tokens).

## Benchmarks (`LectBench-Full v0.2`, 69,605 Samples)

Evaluated in isolated single-thread CPU subprocesses across 8 tracks (42 subtracks). All `lect` training data is strictly **source-disjoint** from `LectBench` and filtered against a frozen 15.9M-hash decontamination index (exact + 30-char shingles).

### 1. Native Text & Calibration (Shared-54 Apples-to-Apples)

| Model | Labels | T1 Formal<br>F1 / Acc | T2 Web<br>F1 / Acc | T3 Short<br>F1 / Acc | `1–10` chars<br>Acc | T3 ECE<br>(↓ better) |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| `eldc` | 60 | 98.8% / 98.9% | 90.4% / 93.7% | **95.3% / 94.8%** | **82.0%** | 0.156 |
| `lingua_high` | 75 | 98.3% / 98.1% | 88.8% / 89.9% | 90.8% / 89.4% | 71.6% | 0.137 |
| `fasttext_176_bin` | 176 | 97.1% / 96.9% | 83.3% / 86.3% | 86.8% / 86.5% | 70.6% | 0.047 |
| `openlid_v3` | 195 | 98.8% / 98.6% | 83.2% / 83.8% | 87.6% / 85.3% | 57.8% | 0.071 |
| `glotlid_v4` | 2401 | **98.9%** / 98.7% | 88.5% / 89.3% | 93.0% / 90.2% | 69.9% | 0.020 |
| `py3langid` | 140 | 98.5% / 98.1% | 87.5% / 87.3% | 91.0% / 89.3% | 66.9% | 0.091 |
| `lect` (`fast`) | 122 | 98.9% / 98.7% | 90.9% / 91.5% | 94.5% / 93.7% | 80.2% | **0.016** |
| **`lect` (`auto`)** | **122** | **98.8% / 98.7%** | **91.5%** / 92.4% | 94.7% / 94.0% | 81.0% | **0.019** |

### 2. Romanization, Orthography, Code-Switching, Noise & Priors

| Model | T4 Romanized<br>F1 [Acc] | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T7 Rec<br>@2% / 5% FPR | T8 Prior<br>Acc |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `eldc` | 0.0% [0.0%] | 74.6% | 77.9% | 0.374 | 21.3% / 48.3% | 75.2% |
| `lingua_high` | 0.0% [0.0%] | 75.6% | 61.6% | 0.511 | 20.8% / 56.4% | 73.0% |
| `fasttext_176_bin` | 0.0% [0.0%] | 68.1% | 80.0% | 0.044 | 0.3% / 3.7% | 76.0% |
| `openlid_v3` | 1.3% [1.0%] | 66.5% | 60.3% | 0.531 | 35.9% / 58.8% | 64.8% |
| `glotlid_v4` | 49.1% [59.2%] | 78.1% | 76.8% | 0.780 | 69.6% / 85.8% | 81.6% |
| `py3langid` | 0.0% [0.0%] | 68.0% | 61.0% | 0.900 | 87.4% / 97.9% | 73.0% |
| `lect` (`fast`) | 59.8% [64.9%] | 90.6% | 87.9% | 0.921 | **97.6%** / **97.8%** | 88.2% |
| **`lect` (`auto`)** | **61.8% [66.3%]** | **92.0%** | **92.6%** | **0.968** | 97.1% / 97.4% | **89.2%** |

### 3. Untouched Blind Third-Party Benchmarks (`463,864` Samples)

Never used for training, decontamination, or hyperparameter tuning:

| External Suite | Home-Turf / SOTA Reference | `lect v0.4 fast` (28.2 MB) | **`lect v0.4 auto` (31.4 MB)** |
| :--- | :--- | :---: | :---: |
| **`lingua` Official 75-Lang** (`225,000` rows: sent / pairs / words) | `lingua-high` (1,370 MB RAM): **86.42%** *(96.04 / 88.95 / 74.26)* | **86.50%** *(75L)* / 85.22% *(122L)* | **86.97%** *(75L: **97.13 / 88.98 / 74.81**)* / **85.94%** *(122L)* |
| **`papluca` HF #1 LID** (`10,000` rows, 20 langs) | `glotlid_v4` (745 MB): 99.48% · `xlm-r` (1.1 GB): 99.60% | 99.45% *(122L)* | **99.57%** *(20L)* / **99.50%** *(122L open-set)* |
| **`eld` Official 5-Suite** (`228,864` rows: tweets / big / sent / pairs / words) | `eldc v3` (60L home turf): **94.69%** *(big 99.32 / sent 98.96)* | **94.06%** *(60L)* / 92.69% *(122L)* | **94.28%** *(60L: big **99.55** / sent **99.36** / 1w 79.86)* / **93.03%** *(122L)* |

### 4. Single-Thread CPU Footprint (`LectBench` Adapter, Ryzen 5 5600X)

| Model | Disk (MB) | Net RAM (MB) | Short P50 / P95 (µs) | Long P50 / P95 (µs) |
| :--- | ---: | ---: | :---: | :---: |
| `eldc` | 70.86 | ~64 total | 4.8 / 10.8 | 14.3 / 20.9 |
| `lingua_high` | 290.58 | ~1,370 full | 115.7 / 759.1 | 1,652.6 / 3,171.2 |
| `fasttext_176_bin` | 125.19 | 131.3 | 19.2 / 29.7 | 75.0 / 141.9 |
| `openlid_v3` | 1,175.47 | 1,223.9 | 73.0 / 112.6 | 358.6 / 497.7 |
| `glotlid_v4` | 744.94 | 761.3 | 158.7 / 242.0 | 340.8 / 489.4 |
| `py3langid` | 4.37 | 73.1 | 66.2 / 90.4 | 217.4 / 339.2 |
| **`lect` (`fast`, `v0.4.1`)** | **28.22** | **26.0** | **5.6 / 8.7** *(API: **3.8 µs**)* | **17.4 / 30.7** *(API: **11.6 µs**)* |
| **`lect` (`auto`, `v0.4.1`)** | **31.41** | **31.4** | **7.2 / 253.2** *(API: **5.8 µs**)* | **18.9 / 1,658.5** *(API: **18.3 µs**)* |

![Accuracy vs. Length](https://raw.githubusercontent.com/LiJiaHua1024/lect/main/bench/reports/v04_length_full.png)
![Noise Abstention Partial ROC](https://raw.githubusercontent.com/LiJiaHua1024/lect/main/bench/reports/v04_roc_full.png)

> **Known trade-offs**: On closed 54-language native short text (11–60 chars) and `eld` single words, 60-language `eldc` leads by ~0.7–2.2 pp (at the cost of zero romanization support and 10.6% noise recall @ 1% FPR). On T4 covered 25 romanized languages, `lect v0.4` reaches **88.8% Macro-F1 (87.4% Acc)** (including 98.6% spaced / 97.5% compact pinyin, 95.0% romaji, 100.0% Arabizi chat, **82.7% real Arabizi** surpassing 745 MB `glotlid_v4`'s 81.0%, and 90.0% Russian Latin), while `glotlid_v4` still leads on some low-resource South Asian romanized dialects outside `lect`'s 122-class taxonomy. Mixed-script homoglyph attacks reach **99.7%** (`+12.0 pp` over `v0.3`), code snippet abstention stays at **97.5%**, and default noise abstention reaches **98.0% recall at 7.3% FPR** (`94.4% @ 1% FPR`, `97.1% @ 2% FPR`, `97.5% @ 5% FPR`). Full per-subtrack numbers live in [bench/reports/v04_full.md](bench/reports/v04_full.md).

## Development

```bash
# Build native Rust extension in release mode and run tests
uv sync --group dev
uv run --group dev maturin develop --release
uv run --group dev pytest -q
uv run --group dev ruff check src bench train tests
```

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
