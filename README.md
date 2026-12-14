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

`lect` uses a **two-stage orthogonal neural cascade** compiled into a zero-dependency Rust extension (`PyO3` + `memmap2` + runtime AVX2/FMA SIMD):

- **Stage-1 (`HashLinear INT8`, 33.2 MB)**: Multi-granularity CRC32 hashed word/char/unigram features + 50-dim Unicode script & structural vector -> calibrated logits in **~11.7 µs** (short) / **~28.4 µs** (long). ~72% of clean prose exits immediately at Stage-1.
- **Stage-2 (`LayerNorm Dual-Head ByteCNN`, 6.33 MB)**: Length-invariant multi-scale UTF-8 byte 1D-CNN (`k=3,5,7` + 3 stacked dilated depthwise-separable blocks `[2,4,8]` + tri-pooling + single/multi-space antspeak auto-collapse) with a dedicated binary noise/OOD head, triggered only on short, ambiguous, noisy, or non-prose inputs.

| Footprint (`lect` default cascade) | Value |
| :--- | :--- |
| Runtime Python dependencies | **0** (no PyTorch, ONNX Runtime, or NumPy) |
| Wheel size (`cp310-abi3`, Python ≥ 3.10) | **~350–410 KB** |
| Model bundle on disk | **39.56 MB** (`33.24 MB` fast Stage-1-only variant) |
| Net RAM (`mmap` zero-copy) | **35.0 MB** (`27.0 MB` fast mode) |
| Cold load time | **5.7 ms** (`5.4 ms` fast mode) |
| Single-thread latency (short / long P50) | **14.5 µs / 36.1 µs** (`11.7 / 28.4 µs` fast mode) |
| Supported classes | **122** (95 native + 25 informal romanizations + `zxx`/`und`) |

## Installation

```bash
pip install lect
# or with uv
uv add lect
```

On first use, `lect` automatically downloads the SHA-256 verified `lect_v03.lect` bundle (39.56 MB) into `~/.cache/lect/` from Hugging Face (with automatic fallback to GitHub Releases). For Docker images or offline environments:

```bash
lect download                    # pre-download default cascade bundle (39.56 MB)
lect download --variant fast     # optional slim Stage-1-only bundle (33.24 MB)
```

Custom mirrors and offline paths are supported via environment variables:
- `LECT_MODEL_PATH=/path/to/lect_v03.lect` — load a local bundle with zero network access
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

# High-throughput batch inference (releases Python GIL inside Rust)
results = lect.detect_batch(["hello world", "chotto matte kudasai", "kevin71@hotmail.com"])

# Ultra-fast Stage-1-only mode (~12 us P50)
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
| `lect` (`fast`) | 122 | 98.7% / 98.4% | 89.8% / 90.8% | 94.2% / 93.5% | 79.2% | 0.022 |
| **`lect` (`auto`)** | **122** | **98.9% / 98.7%** | **90.4%** / 92.0% | 94.5% / 93.9% | 80.6% | **0.020** |

### 2. Romanization, Orthography, Code-Switching, Noise & Priors

| Model | T4 Romanized<br>F1 [Acc] | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T7 Rec<br>@1% FPR | T8 Prior<br>Acc |
| :--- | :---: | :---: | :---: | ---: | ---: | :---: |
| `eldc` | 0.0% [0.0%] | 74.6% | 77.9% | 0.374 | 10.6% | 75.2% |
| `lingua_high` | 0.0% [0.0%] | 75.6% | 61.6% | 0.511 | 10.4% | 73.0% |
| `fasttext_176_bin` | 0.0% [0.0%] | 68.1% | 80.0% | 0.044 | 0.0% | 76.0% |
| `openlid_v3` | 1.3% [1.0%] | 66.5% | 60.3% | 0.531 | 16.7% | 64.8% |
| `glotlid_v4` | 49.1% [59.2%] | 78.1% | 76.8% | 0.780 | 47.7% | 81.6% |
| `py3langid` | 0.0% [0.0%] | 68.0% | 61.0% | 0.900 | 70.0% | 73.0% |
| `lect` (`fast`) | 59.8% [64.1%] | 87.9% | 85.7% | 0.957 | 93.7% | 88.0% |
| **`lect` (`auto`)** | **61.2% [65.5%]** | **91.0%** | **92.4%** | **0.973** | **96.8%** | **88.8%** |

### 3. Single-Thread CPU Footprint

| Model | Disk (MB) | Net RAM (MB) | Short P50 / P95 (µs) | Long P50 / P95 (µs) |
| :--- | ---: | ---: | :---: | :---: |
| `eldc` | 70.86 | ~64 total | 4.8 / 10.8 | 14.3 / 20.9 |
| `lingua_high` | 290.58 | ~1,370 full | 115.7 / 759.1 | 1,652.6 / 3,171.2 |
| `fasttext_176_bin` | 125.19 | 131.3 | 19.2 / 29.7 | 75.0 / 141.9 |
| `openlid_v3` | 1,175.47 | 1,223.9 | 73.0 / 112.6 | 358.6 / 497.7 |
| `glotlid_v4` | 744.94 | 761.3 | 158.7 / 242.0 | 340.8 / 489.4 |
| `py3langid` | 4.37 | 73.1 | 66.2 / 90.4 | 217.4 / 339.2 |
| **`lect` (`fast`)** | **33.24** | **27.0** | **11.7 / 16.2** | **28.4 / 38.5** |
| **`lect` (`auto`)** | **39.56** | **35.0** | **14.5 / 706.3** | **36.1 / 3,788.6** |

![Accuracy vs. Length](https://raw.githubusercontent.com/LiJiaHua1024/lect/main/bench/reports/v03_length_full.png)
![Noise Abstention Partial ROC](https://raw.githubusercontent.com/LiJiaHua1024/lect/main/bench/reports/v03_roc_full.png)

> **Known trade-offs**: On closed 54-language native short text (11–60 chars), 60-language `eldc` leads by ~1.1–2.1 pp (at the cost of zero romanization support and 10.6% noise recall @ 1% FPR). On T4 covered 25 romanized languages, `lect v0.3` reaches **87.5% Macro-F1 (86.3% Acc)** (including 98.6–100% pinyin, 95.0% romaji, 96.7% Arabizi chat, 74.6% Cyrillic-to-Latin), while 745 MB `glotlid_v4` still leads on some low-resource South Asian romanized dialects outside `lect`'s 122-class taxonomy. Out-of-the-box code snippet abstention reaches **97.5%** (`+32.5 pp` over `v0.2`), and antspeak reaches **86.5%** (`+11.3 pp` over `v0.2`). Full per-subtrack numbers live in [bench/reports/v03_full.md](bench/reports/v03_full.md).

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
