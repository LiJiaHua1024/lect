# lect

Fast, accurate, lightweight language identification in Rust across 122 classes: 95 native languages/scripts, 25 informal keyboard romanizations (toneless pinyin, romaji, Hinglish, Arabizi, Cyrillic-to-Latin, etc.), mixed-script homoglyph normalization, and code/noise abstention.

- Repository: https://github.com/LiJiaHua1024/lect
- Documentation: https://docs.rs/lect
- Model weights: https://huggingface.co/LiJiaHua1024/lect
- License: `MIT OR Apache-2.0`

## Installation

```bash
cargo add lect
```

By default, `lect` enables the `rayon` feature for multi-core batch inference. To disable `rayon`:

```toml
[dependencies]
lect = { version = "0.5.0", default-features = false }
```

## Model Bundles

`lect` keeps the crate source small (~180 KB) and loads weights from a single 64-byte aligned `.lect` binary bundle via zero-copy `mmap` (`Detector::from_file`), single-handle SHA-256 verified loading (`Detector::from_file_verified`), or from memory (`Detector::from_bytes` / `Detector::from_bytes_verified`):

- **Default cascade (`lect_v05.lect`, 31.41 MB)**
  - Hugging Face: `https://huggingface.co/LiJiaHua1024/lect/resolve/main/lect_v05.lect`
  - GitHub Releases: `https://github.com/LiJiaHua1024/lect/releases/download/v0.5.0/lect_v05.lect`
  - SHA-256: `10972a2f88e88028b185cf18412e164a3695885dbd11813b114f80f70ec1d0a7`
- **Fast Stage-1-only (`lect_v05_fast.lect`, 28.22 MB)**
  - Hugging Face: `https://huggingface.co/LiJiaHua1024/lect/resolve/main/lect_v05_fast.lect`
  - GitHub Releases: `https://github.com/LiJiaHua1024/lect/releases/download/v0.5.0/lect_v05_fast.lect`
  - SHA-256: `efc3a1c8cbb615ec09fdad5d0ca3e3a0e0e0243f04200c32d579ae7cca44ebf2`

## Usage

```rust
use lect::{DEFAULT_BUNDLE_SHA256, DetectOptions, Detector, Mode};

fn main() -> Result<(), lect::Error> {
    let detector = Detector::from_file_verified("lect_v05.lect", DEFAULT_BUNDLE_SHA256)?;

    let res = detector.detect("ni zai gan ma ne, deng wo yi xia");
    println!("{} ({:?}) prob={:.3} romanized={}", res.label, res.iso639_1, res.prob, res.is_romanized);

    let noise = detector.detect("SELECT user_id, COUNT(*) FROM events WHERE status = 200;");
    assert!(noise.is_noise);

    // Caller candidates (ISO 639-1, ISO 639-3, BCP-47, canonical labels, or friendly aliases)
    let opts = DetectOptions::default()
        .with_mode(Mode::Fast)
        .with_candidates(&["en", "fr", "de"]);
    let res = detector.detect_with("c'est bon", &opts);
    assert_eq!(res.iso639_1, Some("fr"));

    // Multi-core batch inference (when the `rayon` feature is enabled)
    let batch = detector.detect_batch(&["hello world", "chotto matte kudasai", "31.05"]);
    assert_eq!(batch.len(), 3);

    // Native multi-language span segmentation
    let segs = detector.detect_segments("Hello world. Bonjour tout le monde. 今天天气真好。");
    assert_eq!(segs.len(), 3);
    Ok(())
}
```

## Architecture & Performance

- **Stage-1 (`HashLinear UINT4`, 28.22 MB)**: 4-bit quantized `1M x 48` hashed n-gram linear model with UTS #39 mixed-script homoglyph restoration, 50-dim Unicode structural features, and O(1) multi-window sampling for long documents. Over 92% of clean formal prose exits directly here.
- **Stage-2 (`FP16 ByteCNN`, 3.17 MB on disk)**: 3-block dilated depthwise-separable UTF-8 byte 1D-CNN with a binary noise head, packed into cache-line-aligned INT8 panels with explicit SIMD microkernels on x86-64 (AVX2+FMA+F16C `VPMADDUBSW`), ARM64 (NEON + dotprod `sdot`), and WebAssembly (`simd128`), with a portable FP32 `matrixmultiply::sgemm` fallback elsewhere.
- **Footprint (Ryzen 5 5600X, AVX2)**: 34.3 MB post-warmup net RSS (28.2 MB `fast`); direct P50 ~2.6 us short / ~6.6 us long (`fast`), ~4.9 us short / ~6.3 us long (`auto`, ~290-335 us short P95 when Stage-2 triggers, ~31 us on 1 MB docs).
- **Untouched third-party benchmarks (463,864 rows)**: 89.27% on `lingua`'s 225k 75-language suite with matched 75L candidates (88.59% open-set 122L) vs `lingua-high` at 86.42%; 99.57% (20L) / 99.52% (122L open-set) on `papluca`; 95.45% (60L) / 94.47% (122L) on `eld` vs `eldc v3` at 94.69%.

Full benchmark tables, dataset provenance (`bench/MANIFEST.json`), and Python bindings live in the [main repository](https://github.com/LiJiaHua1024/lect).
