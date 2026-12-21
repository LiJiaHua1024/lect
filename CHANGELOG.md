# Changelog

All notable changes to `lect` are documented in this file.

## [Unreleased]

- Serialize concurrent in-process model downloads per target path and add transient Windows file-replace retry in `src/lect/download.py`.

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

[Unreleased]: https://github.com/LiJiaHua1024/lect/compare/v0.4.2...HEAD
[0.4.2]: https://github.com/LiJiaHua1024/lect/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/LiJiaHua1024/lect/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/LiJiaHua1024/lect/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/LiJiaHua1024/lect/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/LiJiaHua1024/lect/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LiJiaHua1024/lect/releases/tag/v0.1.0
