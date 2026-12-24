# lect

Fast, accurate, lightweight language identification — from formal prose to every dia**lect**, socio**lect**, and idio**lect** others neg**lect**.

[![PyPI](https://img.shields.io/pypi/v/lect)](https://pypi.org/project/lect/)
[![crates.io](https://img.shields.io/crates/v/lect)](https://crates.io/crates/lect)
[![docs.rs](https://img.shields.io/docsrs/lect)](https://docs.rs/lect)
[![Python](https://img.shields.io/pypi/pyversions/lect)](https://pypi.org/project/lect/)
[![CI](https://github.com/LiJiaHua1024/lect/actions/workflows/ci.yml/badge.svg)](https://github.com/LiJiaHua1024/lect/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/LiJiaHua1024/lect)
[![Live Demo](https://img.shields.io/badge/Hugging%20Face-Live%20Demo-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/LiJiaHua1024/lect)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](LICENSE-MIT)

`lect` is a language identification library for Python and Rust (`crates/lect` pure-Rust core + `crates/lect-py` `PyO3` bindings). It has zero Python runtime dependencies (no PyTorch, ONNX Runtime, or NumPy) and covers long formal prose, short chat messages, code/noise abstention, mixed-script homoglyph normalization, and 25 informal keyboard romanizations (toneless pinyin, romaji, Hinglish, Arabizi, Cyrillic-to-Latin, and more). An interactive browser demo is available on [Hugging Face Spaces](https://huggingface.co/spaces/LiJiaHua1024/lect).

## Overview & Architecture

Existing open-source LID libraries generally split into two groups:

- Fast n-gram or dictionary libraries (`eld`, `fastText`, `py3langid`) score 0% on informal keyboard romanizations (`ni zai gan ma`, `chotto matte kudasai`, `bhai kal milte hain`) and often lack reliable low-FPR abstention on code snippets, domains, dates, or gibberish.
- Larger models (`lingua` at ~1.37 GB RAM, `GlotLID` at ~745 MB RAM, `OpenLID` at ~1.2 GB RAM) carry heavier memory and latency costs while still missing East/SE Asian romanizations or dropping on very short inputs.

`lect` uses a two-stage neural cascade compiled into a native Rust extension with runtime SIMD dispatch across x86-64 (AVX2/FMA/F16C + dynamic `u7 x i8` INT8 microkernels), ARM64 (NEON + dotprod `sdot` INT8 microkernels), and WebAssembly (`simd128` 4-bit/INT8 kernels), with a portable FP32 fallback elsewhere:

- **Stage-1 (`HashLinear UINT4`, 28.22 MB)**: A 4-bit asymmetric quantized `1M x 48` hashed n-gram linear model paired with UTS #39 mixed-script homoglyph skeleton restoration, 50-dim Unicode structural features, and `O(1)` multi-window sampling for long documents. Over 92% of clean formal prose exits here directly.
- **Stage-2 (`FP16 ByteCNN`, 3.17 MB on disk)**: A 3-block dilated depthwise-separable UTF-8 byte 1D-CNN with a dedicated binary noise head, distilled via exact-LSE Top-16 soft targets from a 3-way cross-architecture teacher ensemble (`HashLinear + xlm-roberta-base + Glot500-base`). Stage-2 runs only on short, ambiguous, noisy, or non-prose inputs, and is packed into cache-line-aligned INT8 panels on AVX2 and ARM64 dotprod CPUs.

| Footprint (`lect` default cascade, Ryzen 5 5600X AVX2) | Value |
| :--- | :--- |
| Python runtime dependencies | 0 (no PyTorch, ONNX Runtime, or NumPy) |
| Wheel size (`cp310-abi3`, Python >= 3.10; manylinux/musllinux/macOS/Windows) | ~430–530 KB |
| Model bundle on disk | 31.41 MB (28.22 MB `fast` Stage-1-only variant) |
| Net RAM (`mmap` zero-copy + Stage-2 weights, post-warmup) | 34.3 MB (28.2 MB `fast` mode) |
| Cold load time (direct `Detector()`) | 14.8 ms (< 1 ms `fast` mode) |
| Direct `Detector.detect()` latency (short / long P50) | 4.9 µs / 6.3 µs (~290–335 µs short P95 when Stage-2 runs; 2.6 µs / 6.6 µs flat in `fast` mode; ~31 µs on 1 MB docs) |
| Multi-core `Detector.detect_batch()` throughput (6C/12T) | 183k lines/s `auto` short; 1.66M lines/s `fast` short, 549k lines/s `fast` long |
| Supported classes | 122 (95 native + 25 informal romanizations + `zxx`/`und`) |

## Installation

```bash
# Python
pip install lect
# or with uv
uv add lect

# Rust (pure-Rust crate on crates.io, no Python required)
cargo add lect
```

On first use, `lect` automatically downloads the SHA-256 verified `lect_v05.lect` bundle (31.41 MB) into `~/.cache/lect/` from Hugging Face, with automatic fallback to GitHub Releases. For Docker images or offline environments:

```bash
lect download                    # pre-download default cascade bundle (31.41 MB)
lect download --variant fast     # optional Stage-1-only bundle (28.22 MB)
```

Custom mirrors and offline paths are configured via environment variables:

- `LECT_MODEL_PATH=/path/to/lect_v05.lect`: load a local bundle with no network access
- `LECT_CACHE_DIR=/path/to/cache`: override the default `~/.cache/lect` cache directory
- `HF_ENDPOINT=https://hf-mirror.com`: use a custom Hugging Face mirror
- `LECT_MIRROR_URLS=https://mirror.internal/lect`: comma-separated custom mirror base URLs

## Quickstart

### Python API

```python
import lect

# Native prose and short conversational text
res = lect.detect("Hold on, I will be right back.")
print(res.label, res.iso639_1, f"{res.prob:.3f}", res.is_reliable)
# -> eng_Latn en 0.982 True

# Informal keyboard romanization (toneless pinyin, romaji, Hinglish, Arabizi, etc.)
res = lect.detect("ni zai gan ma ne, deng wo yi xia")
print(res.label, res.is_romanized, f"{res.prob:.3f}")
# -> zho_Latn True 0.987

# Non-linguistic noise, code, bare domains, emails, dates, license plates
res = lect.detect("suministros.finanzas.es")
print(res.label, res.is_noise, res.is_reliable)
# -> zxx_Zxxx True False

# Caller candidates and Bayesian priors (accepts ISO-639-1, BCP-47, canonical labels, or aliases)
res = lect.detect("c'est bon", candidates=["en", "fr", "de"])
res = lect.detect("ok", candidates=["en", "ja"], priors={"ja": 0.9, "en": 0.1})

# Top-k candidates
top3 = lect.detect_top_k("Guten Morgen, wie geht es dir?", k=3)

# High-throughput batch inference (multi-core Rayon, Python GIL released)
results = lect.detect_batch(["hello world", "chotto matte kudasai", "kevin71@hotmail.com"])

# Multi-language document segmentation (character spans with language/noise labels)
segs = lect.detect_segments("Hello world. Bonjour tout le monde. 今天天气真好。")
# -> [Segment(en, 0..12), Segment(fr, 13..35), Segment(zh, 36..43)]

# Stage-1-only mode (flat ~2.6-5.4 us short P50, 1.66M lines/s batch)
fast_res = lect.detect("Bonjour tout le monde", mode="fast")
```

### Command-Line Interface

```bash
lect "ni zai gan ma ne"
# zho_Latn    91.0% [zh, romanized]

lect --top-k 3 --json "chotto matte kudasai"
lect --segments "Hello world. Bonjour tout le monde. 今天天气真好。"
cat messages.txt | lect --mode fast
lect info
lect languages
```

### Rust API

```rust
use lect::{DetectOptions, Detector, Mode};

let detector = Detector::from_file("lect_v05.lect")?;
let res = detector.detect("ni zai gan ma ne, deng wo yi xia");
assert_eq!(res.label, "zho_Latn");
assert!(res.is_romanized);

let opts = DetectOptions::default()
    .with_mode(Mode::Fast)
    .with_candidates(&["en", "fr", "de"]);
let res = detector.detect_with("c'est bon", &opts);
assert_eq!(res.iso639_1, Some("fr"));

// Multi-language span segmentation
let segs = detector.detect_segments("Hello world. Bonjour tout le monde. 今天天气真好。");
assert_eq!(segs.len(), 3);
```

See [crates/lect/README.md](crates/lect/README.md) and [docs.rs/lect](https://docs.rs/lect) for Rust bundle URLs, SHA-256 digests, single-handle verified loading (`from_file_verified`), `from_bytes`, and feature flags (`default = ["rayon"]`).

## Supported Taxonomy (122 Classes)

- **95 Native Language/Script Classes**: Superset of `eld` (60) and `lingua` (75), separating `zho_Hans` / `zho_Hant` / `yue_Hant`, `srp_Cyrl` / `srp_Latn`, `ind_Latn` / `msa_Latn`, and `nob_Latn` / `nno_Latn`.
- **25 Informal Keyboard Romanizations**:
  - East & SE Asian (4): `zho_Latn` (toneless pinyin including compact spelling and `v` for `ü`), `jpn_Latn` (romaji), `kor_Latn`, `tha_Latn`
  - South Asian (14): `hin_Latn`, `urd_Latn`, `ben_Latn`, `tam_Latn`, `tel_Latn`, `mar_Latn`, `guj_Latn`, `kan_Latn`, `mal_Latn`, `pan_Latn`, `nep_Latn`, `ori_Latn`, `asm_Latn`, `sin_Latn`
  - Middle Eastern & European (7): `ara_Latn` (Arabizi), `fas_Latn` (Finglish), `ell_Latn` (Greeklish), `rus_Latn`, `ukr_Latn`, `bul_Latn`, `mkd_Latn`
- **2 Special Abstention Classes**: `zxx_Zxxx` (code, logs, URLs, bare domains, bare emails, dates, license plates, hashes, gibberish) and `und_Zyyy` (ambiguous 1–2 char tokens).

## Benchmarks

### 1. Third-Party Benchmarks (463,864 Untouched Samples)

To evaluate generalization without relying on our own benchmark suite, we tested `lect` on three external benchmarks published by other libraries and papers. None of these datasets were used during training, decontamination, or hyperparameter tuning.

Because `lect` classifies 122 labels while `lingua` (75), `eld` (60), and `papluca` (20) use smaller closed sets, we report **both** the matched candidate-set accuracy (apples-to-apples over the benchmark's exact language set) and the unrestricted 122-class open-set accuracy:

| External Benchmark | Competitor / SOTA Reference | `lect` (`fast`, 28.2 MB) | **`lect` (`auto`, 31.4 MB)** |
| :--- | :--- | :---: | :---: |
| **`lingua` Official 75-Lang**<br>(225,000 rows: sent / pairs / words) | `lingua-high` (~1.37 GB RAM): 86.42%<br>*(96.04 / 88.95 / 74.26)* | 89.25% *(75L: 97.11 / **91.02** / 79.60)*<br>**88.63%** *(122L open-set)* | **89.27%** *(75L: **97.21** / 90.97 / **79.61**)*<br>88.59% *(122L open-set)* |
| **`papluca` HF LID Benchmark**<br>(10,000 rows, 20 languages) | `glotlid_v4` (745 MB): 99.48%<br>`xlm-roberta` (1.1 GB): **99.60%** | 99.54% *(20L)*<br>99.46% *(122L open-set)* | 99.57% *(20L)*<br>99.52% *(122L open-set)* |
| **`eld` Official 5-Suite**<br>(228,864 rows: tweets / big / sent / pairs / words) | `eldc v3` (60L home turf): 94.69%<br>*(tweets **99.85**, big 99.32, sent 98.96, pairs 93.30, 1w 82.01)* | 95.42% *(60L: 1w **83.92**)*<br>94.45% *(122L open-set)* | **95.45%** *(60L: big **99.57**, sent **99.34**, pairs **94.69**, 1w 83.91)*<br>**94.47%** *(122L open-set)* |

### 2. Multi-Track Evaluation (`LectBench-Full v0.2`, 69,605 Samples)

Third-party suites like `lingua`, `papluca`, and `eld` cover clean native text well, but do not test informal keyboard romanizations, mixed-script homoglyph spoofing, code-switching, or code/noise abstention. To evaluate all of those dimensions systematically, we assembled **`LectBench-Full v0.2`**.

**How `LectBench-Full v0.2` is constructed (why it is not a self-written test set):**
- **98.8% (68,795 / 69,605 rows)** is drawn directly from **12 pinned public academic and industry benchmarks** (`FLORES+`, `CommonLID`, `WiLI-2018`, `UDHR-LID`, `Tatoeba`, `AI4Bharat Bhasha-Abhijnaanam`, `CHALIS`, `LinCE`, `Darija` and `Levantine Arabizi`, and `HSK Pinyin`).
- Only **1.2% (810 rows)** is a CC0 curated supplement covering specific gaps absent from existing datasets (such as compact toneless pinyin, code/SQL snippets, and `zho_Hans`/`zho_Hant`/`yue_Hant` edge cases).
- **Anti-contamination**: `lect` training data is drawn strictly from **source-disjoint corpora** (`HPLT 2.0`, `OPUS-100`, `FineWeb-2`) and filtered against a frozen decontamination index (exact hashes, short 6–11 char exact hashes, space-folded romanization hashes, and 30-char shingles). Every dataset revision, SHA-256 checksum, and sample count is recorded in [bench/MANIFEST.json](bench/MANIFEST.json).

#### Track & Metric Guide

| Track | Rows | Public Sources & What It Tests |
| :--- | ---: | :--- |
| **T1 Formal** | 27,688 | `FLORES+` (13,300), `WiLI-2018` (7,635), `UDHR-LID` (6,753). Clean edited prose across standard scripts. |
| **T2 Web** | 16,174 | `CommonLID` (Common Crawl). Noisy real-world web text with HTML/web artifacts. |
| **T3 Short** | 14,144 | `Tatoeba` across 5 length buckets (`1–10` to `151+` chars). Also measures probability calibration (`ECE`, lower is better). |
| **T4 Romanized** | 5,800 | `AI4Bharat Bhasha-Abhijnaanam` (4,000 real Indic Latin), `CHALIS` Cyrillic-to-Latin (800), real `Arabizi` (300), `HSK Pinyin` (300), + 400 curated chat rows (pinyin, romaji, Korean, Russian, Thai, etc.). |
| **T5 Orthography** | 3,718 | `CHALIS` (3,598: close cousin languages, homoglyphs, leetspeak, antspeak, stripped diacritics) + 120 curated (`Hans`/`Hant`/`Yue`, `ind`/`msa`, diacritic-free EU/Vietnamese). |
| **T6 Mixed** | 461 | `LinCE` Hindi-English (195) and Spanish-English (146) code-switching + 120 curated loanword/code-switching rows. |
| **T7 Noise** | 1,120 | `CHALIS` non-language (1,000) + 120 curated SQL/code, URLs/domains, emails, dates, and gibberish. Scored by partial ROC area over 0–10% FPR (`pAUC@10%`) and Recall at 2% / 5% FPR. |
| **T8 Prior** | 500 | `Tatoeba` short subset (450) + 50 curated ambiguous short strings evaluated with caller-supplied candidate/prior hints. |

*To ensure fair native comparison across libraries with different label counts, T1–T3 below are scored on **Shared-54**: the exact 54-language intersection supported by all evaluated models (so 60-language `eldc` and 75-language `lingua` are never penalized for unsupported languages).*

#### Native Text & Calibration (Shared-54)

| Model | Labels | T1 Formal<br>F1 / Acc | T2 Web<br>F1 / Acc | T3 Short<br>F1 / Acc | `1–10` chars<br>Acc | T3 ECE<br>(lower is better) |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| `eldc` | 60 | 98.8% / **98.9%** | 90.4% / **93.7%** | **95.3% / 94.8%** | 82.0% | 0.156 |
| `lingua_high` | 75 | 98.3% / 98.1% | 88.8% / 89.9% | 90.8% / 89.4% | 71.6% | 0.137 |
| `fasttext_176_bin` | 176 | 97.1% / 96.9% | 83.3% / 86.3% | 86.8% / 86.5% | 70.6% | 0.047 |
| `openlid_v3` | 195 | 98.8% / 98.6% | 83.2% / 83.8% | 87.6% / 85.3% | 57.8% | 0.071 |
| `glotlid_v4` | 2401 | **98.9%** / 98.7% | 88.5% / 89.3% | 93.0% / 90.2% | 69.9% | 0.020 |
| `py3langid` | 140 | 98.5% / 98.1% | 87.5% / 87.3% | 91.0% / 89.3% | 66.9% | 0.091 |
| `lect` (`fast`) | 122 | 98.8% / 98.6% | 93.0% / 92.8% | 95.1% / 94.4% | 82.7% | 0.022 |
| **`lect` (`auto`)** | 122 | **98.9%** / 98.8% | **93.6%** / 93.4% | 95.2% / 94.6% | **83.1%** | **0.017** |

#### Romanization, Orthography, Code-Switching, Noise & Priors

| Model | T4 Romanized<br>All-32 (Covered) F1 | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T7 Rec<br>@1% / 2% / 5% FPR | T8 Prior<br>Acc |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `eldc` | 0.0% (0.0%) | 74.8% | 77.9% | 0.374 | 10.6% / 21.3% / 48.3% | 75.2% |
| `lingua_high` | 0.0% (0.0%) | 75.9% | 61.6% | 0.511 | 10.4% / 20.8% / 56.4% | 73.0% |
| `fasttext_176_bin` | 0.0% (0.0%) | 68.2% | 80.0% | 0.044 | 0.0% / 0.3% / 3.7% | 76.0% |
| `openlid_v3` | 1.3% (45.6% / 1L) | 66.5% | 60.3% | 0.531 | 16.7% / 35.9% / 58.8% | 64.8% |
| `glotlid_v4` | 49.1% (**93.9%** / 18L) | 78.1% | 76.8% | 0.780 | 47.7% / 69.6% / 85.8% | 81.6% |
| `py3langid` | 0.0% (0.0%) | 68.3% | 61.0% | 0.900 | 70.0% / 87.4% / 97.9% | 73.0% |
| `lect` (`fast`) | 61.5% (89.6% / 25L) | 91.1% | 89.4% | 0.953 | 88.8% / 96.9% / 97.2% | **90.4%** |
| **`lect` (`auto`)** | **63.1%** (91.1% / 25L) | **92.4%** | **92.0%** | **0.978** | **96.8% / 97.5% / 98.0%** | **90.4%** |

*T4 includes all 32 romanized languages from the upstream public suites (including 7 minority Indian languages from Bhasha-Abhijnaanam outside `lect`'s 122-class taxonomy, which cap `lect`'s All-32 F1 ceiling at 78.1%). Across its 25 covered romanizations, `lect` reaches 91.1% Macro-F1 / 89.3% Acc (98.6% spaced and 100.0% compact pinyin, 100.0% romaji, 98.0% Korean Latin, 96.0% Russian Latin, 91.8% real Indic Latin, and 86.7% real Arabizi vs `glotlid_v4`'s 81.0%). Full per-subtrack results across all 12 models are in [bench/reports/v05_full.md](bench/reports/v05_full.md).*

### 3. Single-Thread CPU Footprint (`LectBench` Uniform Harness, Ryzen 5 5600X)

All libraries below are measured inside the same isolated single-thread benchmark adapter subprocess (`Warmup RSS` is post-warmup net RSS delta before the 69.6k harness buffer):

| Model | Disk (MB) | Warmup RSS (MB) | Short P50 / P95 (µs) | Long P50 / P95 (µs) |
| :--- | ---: | ---: | :---: | :---: |
| `eldc` | 70.86 | 7.3 *(lazy; ~64 full)* | 5.6 / 20.5 | **14.2 / 20.6** |
| `lingua_high` | 290.58 | 108.5 *(~1,370 full)* | 108.5 / 659.8 | 1,732.2 / 2,883.6 |
| `fasttext_176_bin` | 125.19 | 131.7 | 29.1 / 46.0 | 99.8 / 145.3 |
| `openlid_v3` | 1,175.47 | 1,224.0 | 79.2 / 111.8 | 417.2 / 590.2 |
| `glotlid_v4` | 744.94 | 751.8 | 164.1 / 245.9 | 406.8 / 516.1 |
| `py3langid` | **4.37** | 73.6 | 73.0 / 145.1 | 250.6 / 426.6 |
| `lect` (`fast`) | 28.22 | 28.2 | **5.4 / 8.0** | 14.4 / 22.2 |
| **`lect` (`auto`)** | 31.41 | 34.3 | 9.1 / 304.6 | 19.9 / 1,736.2 |

*Outside the benchmark adapter, direct Python `Detector.detect()` P50 is **2.6 µs** short / **6.6 µs** long (`fast`) and **4.9 µs** short / **6.3 µs** long (`auto`, ~290–335 µs short P95 when Stage-2 triggers; ~31 µs on 1 MB documents via `O(1)` multi-window sampling). Multi-core `Detector.detect_batch()` reaches **1.66M lines/s** (`fast` short), **549k lines/s** (`fast` long), and **183k lines/s** (`auto` short) on 6 cores.*

![Accuracy vs. Length](https://raw.githubusercontent.com/LiJiaHua1024/lect/main/bench/reports/v05_length_full.png)
![Noise Abstention Partial ROC](https://raw.githubusercontent.com/LiJiaHua1024/lect/main/bench/reports/v05_roc_full.png)

### 4. Known Trade-offs

- **Taxonomy scope**: `lect` targets 122 mainstream native and romanized classes. If you need 2,000+ low-resource languages or minority South Asian romanized dialects outside those 122 classes, use `GlotLID`.
- **Two-stage tail latency**: Over 92% of clean formal prose exits Stage-1 in microseconds; short, ambiguous, or noisy inputs escalate to Stage-2 (~290–335 µs short, ~1.7 ms long). Use `mode="fast"` (28.2 MB, 5.4 / 8.0 µs short P50 / P95, 95.42% on `eld` 60L and 89.25% on `lingua` 75L) when a flat latency budget matters more than Stage-2 noise/short edge cases.
- **Native single-thread T3 ceiling**: On Shared-54 short text (`T3`), 60-language `eldc` remains slightly ahead on overall F1 (95.3% vs 95.2%) with flat tail latency, while `lect` leads on `1–10` char accuracy (83.1% vs 82.0%), `eld` 60L (95.45% vs 94.69%), `T2 Web` (+3.2 pp F1), calibration (`ECE` 0.017 vs 0.156), romanization, and noise abstention.
- **SIMD hardware targets**: Explicit SIMD microkernels cover x86-64 (AVX2+FMA+F16C + `VPMADDUBSW`), ARM64 (NEON + dotprod `sdot`), and WebAssembly (`simd128`). Older CPUs without those extensions run a portable FP32 `matrixmultiply` fallback with the same zero-copy Rust feature pipeline and Rayon batching.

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
