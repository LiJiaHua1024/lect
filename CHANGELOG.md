# Changelog

All notable changes to `lect` are documented in this file.

## [Unreleased]

## [0.5.0] - 2026-12-24

### Model & Training
- Release `lect_v05.lect` (31.41 MB) and `lect_v05_fast.lect` (28.22 MB) at identical disk size to `v0.4.0`, trained on `scale_v6` (8.89M document-disjoint rows with separate `val_select` and `val_cal` splits) using 3-way cross-architecture Exact-LSE Top-16 knowledge distillation (`HashLinear + xlm-roberta-base + cis-lmu/glot500-base`).
- Enrich Stage-1 and Stage-2 with 4.4M teacher-gated, script-verified, decontaminated 1-word and 2-word phrases (`teacher_gold_prob >= 0.65`), online Title Case / ALL-CAPS jitter, targeted dialect/domain data (colloquial Arabic, Levantine/Maghrebi Arabizi, Title Case titles, food ingredient lists, short chat, noisy web text), and online bit-exact antspeak augmentation.
- Blind third-party benchmark gains (463,864 untouched samples):
  - `eld` Official 5-Suite (60L): `94.28% -> 95.45%` (`single-words` `79.87% -> 83.91%`, `word-pairs` `92.95% -> 94.69%`), surpassing `eldc v3` (`94.69%`, `82.01%` 1-word) in both `auto` (`95.45%`) and `fast` (`95.42%`).
  - `lingua` Official 75-Lang (75L macro): `86.97% -> 89.27%` (`single-words` `74.81% -> 79.61%`, `word-pairs` `88.98% -> 90.97%`; open-set 122L `85.94% -> 88.59%`).
  - `papluca` 20L: `99.57%` (`20L`) / `99.52%` (`122L` open-set).
- `LectBench-Full v0.2` (69,605 samples) gains: `T2 Web` Shared-54 F1 `91.3% -> 93.6%`, `T3 Short` Shared-54 F1 `94.7% -> 95.2%` (`1-10 chars` `81.0% -> 83.1%`, `ECE` `0.019 -> 0.017`), `T4 Romanized` covered-25 F1 `89.0% -> 91.1%` (`Arabizi Real` `82.0% -> 86.7%`, `Indic Real` `89.6% -> 91.8%`, `Romaji` `95.0% -> 100.0%`, `Pinyin Compact` `97.5% -> 100.0%`), `T5 Orthography` `92.0% -> 92.4%` (`Cousin Single` `83.1% -> 85.8%`), `T7 Noise` `pAUC@10%` `0.968 -> 0.978` (`Rec@1% FPR` `94.4% -> 96.8%`, default FPR `7.3% -> 4.8%` at `98.0%` recall), and `T8 Prior` `89.2% -> 90.4%`.

### Runtime, SIMD & API
- Add native multi-language span segmentation (`detect_segments()` / `Segment` / `SegmentOptions`, with Rayon parallel chunk scoring on long documents) across Rust (`crates/lect`), PyO3 (`crates/lect-py`), Python (`lect.detect_segments`, `Detector.detect_segments`), and CLI (`lect --segments`).
- Add `O(1)` multi-window sampling for long documents (`> 1024` bytes) in `crates/lect/src/engine.rs`, eliminating long-document probability softening and keeping 1 MB document latency around ~31 us.
- Add explicit ARM64 NEON + dotprod (`sdot`) INT8/UINT4 SIMD kernels (`crates/lect/src/simd_neon.rs`) and WebAssembly `simd128` SIMD kernels (`crates/lect/src/simd_wasm.rs`), plus two-pass centered variance in AVX2 LayerNorm for numerical stability.
- Add zero-TOCTOU single-handle SHA-256 verification reading directly into one aligned buffer without duplicate copies (`Detector::from_file_verified`, `Detector::from_bytes_verified`, wired into Python `Detector(..., expected_sha256=...)` and official bundle loading).

### Packaging, CI & Benchmark Rigor
- Add Alpine Linux `musllinux_1_2` (`x86_64` and `aarch64`) wheel targets and a pre-publish `verify` test gate to `.github/workflows/release.yml`, and add `wasm32-unknown-unknown` (`+simd128`) and full-repo `ruff` checks to `.github/workflows/ci.yml`.
- Fix remaining post-1.85 `let-chain` in `crates/lect/src/normalize.rs` so `crates/lect` builds strictly on `rust-version = "1.85"`.
- Upgrade `bench/decontam.py` to v2 (short 6-11 char exact hashes + space-folded romanization hashes), fix multilabel macro-F1 unpredicted-gold accounting and T7 `und`/`zxx` abstention scoring in `bench/metrics.py`, enforce strict candidate membership on T8 in `bench/baselines.py`/`bench/runner.py`, and split `train/data_pipeline.py` document-disjointly with separate `val_select`/`val_cal`.

## [0.4.3] - 2026-12-21

### Fixed
- Abstain cleanly (`und_Zyyy`, `is_noise=True`, `is_reliable=False`) on empty, whitespace-only, and zero-width-only inputs instead of falling through to Stage-1 bucket-0 bias predictions.
- Reject empty or unresolvable non-`None` `candidates` with `ValueError` in Python/PyO3 (and abstain instead of failing open in Rust), deduplicate candidate indices in-place, apply Stage-2 noise fusion when noise labels are included in `candidates`, and never mark `zxx_Zxxx`/`und_Zyyy` as `is_reliable=True`.
- Add general BCP-47 subtag resolution (`en-US`, `pt-BR`, `ja-JP`, `zh-Hant-TW`, `sr-Latn`) across Rust and Python, add missing ISO 639-1 mappings `jav -> jv` and `tso -> ts`, and correct legacy alias `jw` from `ind_Latn` to `jav_Latn`.
- Reject non-finite (`inf`/`nan`) prior weights across Python, PyO3, and Rust, and raise `ValueError` when requesting `mode="stage2"` on a Stage-1-only (`fast`) bundle.
- Replace `let-chains` in `crates/lect/src/engine.rs` so `crates/lect` builds on the declared MSRV (`rust-version = "1.85"`), add header format/version/range/overflow bounds in `bundle.rs`/`stage1.rs`/`stage2.rs`, and shrink oversized TLS scratch buffers after very large inputs.
- Remove stray copy-paste code in `train/eval_adapter.py` and remove a hardcoded local path default in `train/train_teacher_kd.py`.

### Security & Reliability
- Validate `http`/`https` schemes across every HTTP redirect hop in `src/lect/download.py`, catch `http.client.HTTPException` (`IncompleteRead`) during mirror fallback, tighten `_replace_with_retry` when `verify=False`, serialize concurrent downloads across processes with an adjacent lock file, and use weak-referenced per-target thread locks.
- Enforce explicit `expected_sha256` pinning even when `verify=False`, and return non-zero exit codes from `lect info --model <missing>`.
- Scope `contents: write` and `id-token: write` permissions in `.github/workflows/release.yml` strictly to publish jobs, and cache/download `lect_v04.lect` in `.github/workflows/ci.yml` so live inference tests run on every CI build.

### Added
- Add PEP 484 type stubs (`src/lect/_core.pyi`), `pickle` support for `Detection` and `Candidate`, lone UTF-16 surrogate tolerance in Python bindings, `variant` selection in `Detector.__init__`, batched CLI stdin processing with `BrokenPipeError` handling, and `SECURITY.md`.

## [0.4.2] - 2026-12-21

### Security & Hardening
- Remove ambient current-working-directory (`./models/`) lookup from `resolve_model_path()`.
- Enforce SHA-256 and byte-size verification on auto-discovered cached bundles, and add optional `expected_sha256` pinning on `resolve_model_path()` and `Detector()`.
- Restrict downloader URLs to `http`/`https`, enforce `ModelSpec.size_bytes` caps on both `Content-Length` and streaming bodies, and stage downloads via unique `NamedTemporaryFile` files for concurrent safety.
- Enforce exact header invariant and tensor-length validation across `bundle.rs`, `stage1.rs`, and `stage2.rs` so malformed `.lect` bundles fail cleanly with `Err`.

### Platform & Packaging
- Split the Rust implementation into a Cargo workspace (`crates/lect` pure-Rust library crate + `crates/lect-py` thin PyO3 bindings) and publish `lect` to crates.io via OIDC Trusted Publishing.
- Add `wasm32` target support to `crates/lect` (gating `memmap2` and filesystem loaders behind `not(target_arch = "wasm32")`).
- Add the Hugging Face Spaces browser demo link to `README.md` and PyPI project URLs, and document third-party benchmark results and dataset provenance in `README.md`.

### Acknowledgments
- Thanks to @neuraaak for the dependency and supply-chain review in [`neuraaak/ezqt-app`](https://github.com/neuraaak/ezqt-app/blob/main/docs/guides/dependencies.md) that surfaced the resolver, downloader, and native bundle validation improvements in this release.

## [0.4.1] - 2026-12-15

### Performance
- Add runtime-dispatched AVX2/FMA/F16C UINT4/INT8 Stage-1 embedding kernels, an ASCII fast path with inline Slice-by-4 CRC32, and zero-allocation early-exit routing.
- Add cache-line-aligned `u7 x i8` AVX2 `VPMADDUBSW` GEMM/GEMV microkernels and fused LayerNorm/SiLU/depthwise-conv operators for Stage-2 ByteCNN (with portable FP32 fallback on ARM64 and non-AVX2 CPUs).
- Move `Detection` and `Candidate` to frozen native PyO3 types with lazy `top_k` materialization and Rayon parallel `detect_batch()`.
- Reduce `Detector.detect()` P50 latency on x86-64 AVX2 to 5.8 us short / 18.3 us long (`auto`) and 3.8 us / 11.6 us (`fast`), with Stage-2 3.4x faster and net RAM reduced to 31.4 MB (reusing `v0.4.0` weights).

## [0.4.0] - 2026-12-15

### Model & Features
- Replace Stage-1 INT8 embeddings with 4-bit asymmetric block-16 `UINT4` quantization and store Stage-2 weights in `FP16`, shrinking the default bundle from 39.56 MB to 31.41 MB (`fast` variant 28.22 MB).
- Add UTS #39 mixed-script homoglyph skeleton restoration across Python and Rust (`homoglyphs` track 87.7% -> 99.7%).
- Retrain Stage-1 and Stage-2 on `scale_v5` (8.46M deduplicated rows) with cross-architecture ensemble knowledge distillation (`HashLinear + xlm-roberta-base`), online dynamic word-boundary cropping, and EMA.
- Improve blind third-party benchmarks to 86.97% on `lingua` (75L), 99.57% on `papluca` (20L) / 99.50% open-set (122L), and 94.27% on `eld` (60L).

## [0.3.0] - 2026-12-14

### Model & Training
- Upgrade Stage-2 ByteCNN to 160 channels x 3 dilated blocks (`[2, 4, 8]`, 39.56 MB total bundle) and train on `scale_v4` (8.41M rows) with additional romanized chat, closely related short sentences, and code/SQL/CLI/JSON abstention samples.
- Improve `LectBench-Full v0.2` code abstention (`65.0% -> 97.5%`), T5 spelling/closely-related accuracy (91.0%, antspeak 86.5%), T6 code-switching (92.4%), and T4 covered 25 romanizations (87.5% Macro-F1).
- Add length-bucketed batching and atomic checkpoint resume (`--resume`) to `train/train_ablation.py`.

## [0.2.0] - 2026-12-13

### Model & Features
- Train `lect_v02.lect` on `scale_v3` (8.17M deduplicated rows) with cleaned closely-related language adjudication, 22-language informal keyboard romanization, and short code-switched samples.
- Add antspeak whitespace collapse to Stage-2 preprocessing across Python and Rust.
- Improve T6 code-switching (`87.4% -> 92.0%`), T4 romanization (`55.9% -> 59.7%` Macro-F1 across all tracks, 85.2% on covered 25 classes), and T7 noise `Rec@1% FPR` (`94.6% -> 94.9%`).

## [0.1.0] - 2026-12-12

### Initial Release
- Release the zero-dependency native Rust/PyO3 `lect` language identification library (`cp310-abi3` wheels for Linux x86_64/aarch64, Windows x64, and macOS x86_64/aarch64).
- Support 122 classes (95 native languages/scripts, 25 informal romanizations, plus `zxx_Zxxx` and `und_Zyyy` abstention) via an orthogonal two-stage cascade (`Stage-1 HashLinear -> Stage-2 LayerNorm ByteCNN`).
- Provide `detect()`, `detect_top_k()`, `detect_batch()`, `Detector`, BCP-47/alias candidate & prior routing, CLI (`lect`, `lect download`, `lect info`, `lect languages`), and dual-mirror SHA-256 model downloads.

[Unreleased]: https://github.com/LiJiaHua1024/lect/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/LiJiaHua1024/lect/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/LiJiaHua1024/lect/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/LiJiaHua1024/lect/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/LiJiaHua1024/lect/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/LiJiaHua1024/lect/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/LiJiaHua1024/lect/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/LiJiaHua1024/lect/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LiJiaHua1024/lect/releases/tag/v0.1.0
