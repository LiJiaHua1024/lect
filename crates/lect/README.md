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
lect = { version = "0.4.1", default-features = false }
```

## Model Bundles

`lect` keeps the crate source small (~150 KB) and loads weights from a single 64-byte aligned `.lect` binary bundle via zero-copy `mmap` (`Detector::from_file`) or from memory (`Detector::from_bytes`):

- **Default cascade (`lect_v04.lect`, 31.41 MB)**
  - Hugging Face: `https://huggingface.co/LiJiaHua1024/lect/resolve/main/lect_v04.lect`
  - GitHub Releases: `https://github.com/LiJiaHua1024/lect/releases/download/v0.4.0/lect_v04.lect`
  - SHA-256: `f21992cf594e47e7203f4975cd678dd9e6c9bec48c52009276515c0aa460f966`
- **Fast Stage-1-only (`lect_v04_fast.lect`, 28.22 MB)**
  - Hugging Face: `https://huggingface.co/LiJiaHua1024/lect/resolve/main/lect_v04_fast.lect`
  - GitHub Releases: `https://github.com/LiJiaHua1024/lect/releases/download/v0.4.0/lect_v04_fast.lect`
  - SHA-256: `1379b74ad517df6504946655b47bd6485c9cbca2d827e3e42ed0d9150712c621`

## Usage

```rust
use lect::{DetectOptions, Detector, Mode};

fn main() -> Result<(), lect::Error> {
    let detector = Detector::from_file("lect_v04.lect")?;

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
    Ok(())
}
```

## Architecture & Performance

- **Stage-1 (`HashLinear UINT4`, 28.22 MB)**: 4-bit quantized `1M x 48` hashed n-gram linear model with UTS #39 mixed-script homoglyph restoration and 50-dim Unicode structural features. About 72.5% of clean prose exits directly here.
- **Stage-2 (`FP16 ByteCNN`, 3.17 MB on disk)**: 3-block dilated depthwise-separable UTF-8 byte 1D-CNN with a binary noise head, packed into cache-line-aligned `u7 x i8` INT8 panels on x86-64 AVX2 CPUs (portable FP32 `matrixmultiply::sgemm` fallback on ARM64 and non-AVX2 CPUs).
- **Footprint (Ryzen 5 5600X, AVX2)**: 31.4 MB net RSS (26.0 MB `fast`); single-thread P50 ~3.8 us short / ~11.6 us long (`fast`), ~5.8 us short / ~18.3 us long (`auto`, ~260 us short P95 when Stage-2 triggers).
- **Untouched third-party benchmarks (463,864 rows)**: 86.97% on `lingua`'s 225k 75-language suite with matched 75L candidates (85.94% open-set 122L) vs `lingua-high` at 86.42%; 99.57% (20L) / 99.50% (122L open-set) on `papluca`; 94.28% (60L) / 93.03% (122L) on `eld` vs `eldc v3` at 94.69%.

Full benchmark tables, dataset provenance (`bench/MANIFEST.json`), and Python bindings live in the [main repository](https://github.com/LiJiaHua1024/lect).
