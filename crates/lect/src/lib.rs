//! Fast, accurate, lightweight language identification across 122 native and romanized classes.
//!
//! `lect` runs a two-stage neural cascade in pure Rust with zero heavy ML runtime dependencies:
//!
//! - **Stage-1 (`HashLinear UINT4`, 28.2 MB)**: a 4-bit quantized `1M x 48` hashed n-gram linear
//!   model with UTS #39 mixed-script homoglyph skeleton restoration and 50-dim Unicode structural
//!   features. Over 90% of clean formal prose exits directly here.
//! - **Stage-2 (`FP16 ByteCNN`, 3.17 MB on disk)**: a 3-block dilated depthwise-separable UTF-8
//!   byte 1D-CNN with a binary noise head, triggered only on short, ambiguous, or noisy inputs.
//!
//! Runtime SIMD dispatch accelerates both stages across x86-64 (AVX2+FMA+F16C + saturation-free
//! `u7 x i8` `VPMADDUBSW` microkernels), ARM64 (NEON + dotprod `sdot` INT8 microkernels), and
//! WebAssembly (`simd128` 4-bit/INT8 kernels), with a portable FP32 `matrixmultiply::sgemm`
//! fallback elsewhere.
//!
//! # Quickstart
//!
//! Download the SHA-256 verified `.lect` model bundle once (see [`DEFAULT_BUNDLE_HF_URL`] or
//! [`DEFAULT_BUNDLE_GITHUB_URL`]), then load it with zero-copy `mmap` (or single-handle verified
//! loading via [`Detector::from_file_verified`]):
//!
//! ```no_run
//! use lect::{DetectOptions, Detector, Mode};
//!
//! let detector = Detector::from_file("lect_v05.lect")?;
//!
//! let res = detector.detect("ni zai gan ma ne, deng wo yi xia");
//! assert_eq!(res.label, "zho_Latn");
//! assert_eq!(res.iso639_1, Some("zh"));
//! assert!(res.is_romanized);
//!
//! // Caller candidate restriction and fast Stage-1-only mode
//! let opts = DetectOptions::default()
//!     .with_mode(Mode::Fast)
//!     .with_candidates(&["en", "fr", "de"]);
//! let res = detector.detect_with("c'est bon", &opts);
//! assert_eq!(res.iso639_1, Some("fr"));
//! # Ok::<(), lect::Error>(())
//! ```

mod bundle;
#[doc(hidden)]
pub mod casefold;
#[doc(hidden)]
pub mod engine;
#[doc(hidden)]
pub mod features;
pub mod labels;
#[doc(hidden)]
pub mod normalize;
mod qgemm;
#[doc(hidden)]
pub mod segments;
mod sha256;
mod simd;
#[cfg(target_arch = "aarch64")]
mod simd_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm;
mod stage1;
mod stage2;

use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

pub use crate::engine::InferenceMode as Mode;
pub use crate::labels::{
    LabelResolver, is_noise_label, is_romanized_label, iso639_1_to_3, iso639_3_to_1, split_label,
};
pub use crate::segments::{Segment, SegmentOptions};

use crate::engine::{IndexedDetection, LectEngine};

/// Filename of the default two-stage cascade bundle (`lect_v05.lect`, 31.41 MB).
pub const DEFAULT_BUNDLE_FILENAME: &str = "lect_v05.lect";
/// Expected SHA-256 hex digest of [`DEFAULT_BUNDLE_FILENAME`].
pub const DEFAULT_BUNDLE_SHA256: &str =
    "10972a2f88e88028b185cf18412e164a3695885dbd11813b114f80f70ec1d0a7";
/// Hugging Face download URL for [`DEFAULT_BUNDLE_FILENAME`].
pub const DEFAULT_BUNDLE_HF_URL: &str =
    "https://huggingface.co/LiJiaHua1024/lect/resolve/main/lect_v05.lect";
/// GitHub Releases fallback download URL for [`DEFAULT_BUNDLE_FILENAME`].
pub const DEFAULT_BUNDLE_GITHUB_URL: &str =
    "https://github.com/LiJiaHua1024/lect/releases/download/v0.5.0/lect_v05.lect";

/// Filename of the slim Stage-1-only fast bundle (`lect_v05_fast.lect`, 28.22 MB).
pub const FAST_BUNDLE_FILENAME: &str = "lect_v05_fast.lect";
/// Expected SHA-256 hex digest of [`FAST_BUNDLE_FILENAME`].
pub const FAST_BUNDLE_SHA256: &str =
    "efc3a1c8cbb615ec09fdad5d0ca3e3a0e0e0243f04200c32d579ae7cca44ebf2";
/// Hugging Face download URL for [`FAST_BUNDLE_FILENAME`].
pub const FAST_BUNDLE_HF_URL: &str =
    "https://huggingface.co/LiJiaHua1024/lect/resolve/main/lect_v05_fast.lect";
/// GitHub Releases fallback download URL for [`FAST_BUNDLE_FILENAME`].
pub const FAST_BUNDLE_GITHUB_URL: &str =
    "https://github.com/LiJiaHua1024/lect/releases/download/v0.5.0/lect_v05_fast.lect";

/// Errors returned when loading a `.lect` model bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Failed to open, memory-map, validate, or parse a `.lect` bundle.
    Bundle(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Bundle(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}

/// A single ranked language candidate with calibrated probability.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Canonical `lang_Script` label (e.g. `"eng_Latn"`, `"zho_Latn"`, `"zxx_Zxxx"`).
    pub label: String,
    /// Three-letter ISO 639-3 language code (e.g. `"eng"`, `"zho"`).
    pub language: String,
    /// Four-letter ISO 15924 script code (e.g. `"Latn"`, `"Hans"`, `"Cyrl"`).
    pub script: String,
    /// Two-letter ISO 639-1 code when one exists (e.g. `Some("en")`, `None` for noise/und).
    pub iso639_1: Option<&'static str>,
    /// Calibrated probability in `[0.0, 1.0]`.
    pub prob: f32,
    /// Whether this label is one of the 25 informal keyboard romanization classes.
    pub is_romanized: bool,
    /// Whether this label is a non-linguistic or undetermined abstention class.
    pub is_noise: bool,
}

/// Language identification result returned by [`Detector`].
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// Top predicted canonical `lang_Script` label.
    pub label: String,
    /// Three-letter ISO 639-3 language code of the top prediction.
    pub language: String,
    /// Four-letter ISO 15924 script code of the top prediction.
    pub script: String,
    /// Two-letter ISO 639-1 code of the top prediction when one exists.
    pub iso639_1: Option<&'static str>,
    /// Calibrated top-1 probability in `[0.0, 1.0]`.
    pub prob: f32,
    /// Whether the top prediction passes the model reliability threshold and is not noise.
    pub is_reliable: bool,
    /// Whether the top prediction is an informal keyboard romanization class.
    pub is_romanized: bool,
    /// Whether the top prediction is a non-linguistic or undetermined abstention class.
    pub is_noise: bool,
    /// Whether Stage-2 ByteCNN ran for this input.
    pub used_stage2: bool,
    /// Ranked top-k candidates (highest probability first).
    pub top_k: Vec<Candidate>,
}

/// Optional inference parameters for [`Detector::detect_with`] and [`Detector::detect_batch_with`].
#[derive(Debug, Clone)]
pub struct DetectOptions<'a> {
    /// Routing mode (defaults to [`Mode::Auto`]).
    pub mode: Mode,
    /// Number of ranked candidates to return in [`Detection::top_k`] (defaults to `5`).
    pub top_k: usize,
    /// Optional caller candidate subset (accepts ISO 639-1, ISO 639-3, BCP-47, canonical labels, or aliases).
    pub candidates: Option<&'a [&'a str]>,
    /// Optional Bayesian prior weights (`(key, positive_weight)` pairs).
    pub priors: Option<&'a [(&'a str, f32)]>,
}

impl Default for DetectOptions<'_> {
    fn default() -> Self {
        Self {
            mode: Mode::Auto,
            top_k: 5,
            candidates: None,
            priors: None,
        }
    }
}

impl<'a> DetectOptions<'a> {
    /// Set the inference routing mode.
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the number of ranked candidates returned in [`Detection::top_k`].
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Restrict classification to the given candidate codes or aliases.
    pub fn with_candidates(mut self, candidates: &'a [&'a str]) -> Self {
        self.candidates = Some(candidates);
        self
    }

    /// Apply Bayesian caller prior weights (`(code_or_alias, positive_weight)`).
    pub fn with_priors(mut self, priors: &'a [(&'a str, f32)]) -> Self {
        self.priors = Some(priors);
        self
    }
}

#[derive(Debug, Clone)]
struct LabelMeta {
    label: String,
    language: String,
    script: String,
    iso639_1: Option<&'static str>,
    is_romanized: bool,
    is_noise: bool,
}

impl LabelMeta {
    fn from_label(label: &str) -> Self {
        let (lang, script) = split_label(label);
        Self {
            label: label.to_owned(),
            language: lang.to_owned(),
            script: script.to_owned(),
            iso639_1: iso639_3_to_1(lang),
            is_romanized: is_romanized_label(label),
            is_noise: is_noise_label(label),
        }
    }
}

/// Thread-safe (`Send + Sync`) two-stage neural language detector backed by a `.lect` bundle.
pub struct Detector {
    engine: LectEngine,
    meta: Vec<LabelMeta>,
    resolver: LabelResolver,
}

impl Detector {
    /// Load a `.lect` model bundle from disk using zero-copy `mmap`.
    ///
    /// The underlying file must remain immutable (not truncated or modified in place) for the
    /// lifetime of this `Detector`. For single-handle SHA-256 verification without `mmap`
    /// mutability hazards, call [`Detector::from_file_verified`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        let engine = LectEngine::open(path.as_ref()).map_err(Error::Bundle)?;
        Ok(Self::from_engine(engine))
    }

    /// Load and SHA-256 verify a `.lect` model bundle from a single open file handle (zero TOCTOU).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file_verified(
        path: impl AsRef<Path>,
        expected_sha256: &str,
    ) -> Result<Self, Error> {
        let engine =
            LectEngine::open_verified(path.as_ref(), expected_sha256).map_err(Error::Bundle)?;
        Ok(Self::from_engine(engine))
    }

    /// Load a `.lect` model bundle from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let engine = LectEngine::from_bytes(bytes).map_err(Error::Bundle)?;
        Ok(Self::from_engine(engine))
    }

    /// Verify in-memory bundle bytes against `expected_sha256` before loading.
    pub fn from_bytes_verified(bytes: &[u8], expected_sha256: &str) -> Result<Self, Error> {
        let engine = LectEngine::from_bytes_verified(bytes, expected_sha256).map_err(Error::Bundle)?;
        Ok(Self::from_engine(engine))
    }

    fn from_engine(engine: LectEngine) -> Self {
        let meta = engine
            .labels()
            .iter()
            .map(|lbl| LabelMeta::from_label(lbl))
            .collect();
        let resolver = LabelResolver::new(engine.labels());
        Self {
            engine,
            meta,
            resolver,
        }
    }

    /// Detect the language of `text` using default options ([`Mode::Auto`], `top_k = 5`).
    pub fn detect(&self, text: &str) -> Detection {
        let res = self.engine.detect_indexed(text, Mode::Auto, 5, None, None);
        self.materialize(res)
    }

    /// Detect the language of `text` with custom routing, candidate filtering, or priors.
    pub fn detect_with(&self, text: &str, opts: &DetectOptions<'_>) -> Detection {
        let cand_idx = opts
            .candidates
            .map(|cs| self.resolver.resolve_candidate_indices(cs));
        let prior_pairs = opts
            .priors
            .map(|ps| self.resolver.resolve_prior_log_weights(ps));
        let res = self.engine.detect_indexed(
            text,
            opts.mode,
            opts.top_k,
            cand_idx.as_deref(),
            prior_pairs.as_deref(),
        );
        self.materialize(res)
    }

    /// Return the top `k` ranked candidates for `text` using [`Mode::Auto`].
    pub fn detect_top_k(&self, text: &str, k: usize) -> Vec<Candidate> {
        let opts = DetectOptions::default().with_top_k(k);
        self.detect_with(text, &opts).top_k
    }

    /// Detect languages for a batch of texts using default options.
    ///
    /// When the `rayon` feature is enabled (default), large batches execute in parallel across CPU cores.
    pub fn detect_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Detection> {
        self.detect_batch_with(texts, &DetectOptions::default())
    }

    /// Segment a multilingual document into contiguous language spans with default options.
    pub fn detect_segments(&self, text: &str) -> Vec<Segment> {
        self.detect_segments_with(text, &SegmentOptions::default())
    }

    /// Segment a multilingual document into contiguous language spans with custom options.
    pub fn detect_segments_with(&self, text: &str, opts: &SegmentOptions<'_>) -> Vec<Segment> {
        let cand_idx = opts
            .candidates
            .map(|cs| self.resolver.resolve_candidate_indices(cs));
        let prior_pairs = opts
            .priors
            .map(|ps| self.resolver.resolve_prior_log_weights(ps));
        crate::segments::detect_segments_core(
            &self.engine,
            text,
            opts.mode,
            cand_idx.as_deref(),
            prior_pairs.as_deref(),
            opts.min_segment_chars,
            opts.switch_penalty,
        )
    }

    /// Detect languages for a batch of texts with custom options.
    pub fn detect_batch_with<S: AsRef<str> + Sync>(
        &self,
        texts: &[S],
        opts: &DetectOptions<'_>,
    ) -> Vec<Detection> {
        if texts.is_empty() {
            return Vec::new();
        }
        let cand_idx = opts
            .candidates
            .map(|cs| self.resolver.resolve_candidate_indices(cs));
        let prior_pairs = opts
            .priors
            .map(|ps| self.resolver.resolve_prior_log_weights(ps));
        let cand_ref = cand_idx.as_deref();
        let prior_ref = prior_pairs.as_deref();

        #[cfg(feature = "rayon")]
        {
            let use_parallel =
                texts.len() >= 64 || (opts.mode != Mode::Fast && texts.len() >= 16);
            if use_parallel {
                return texts
                    .par_iter()
                    .map(|t| {
                        let res = self.engine.detect_indexed(
                            t.as_ref(),
                            opts.mode,
                            opts.top_k,
                            cand_ref,
                            prior_ref,
                        );
                        self.materialize(res)
                    })
                    .collect();
            }
        }

        texts
            .iter()
            .map(|t| {
                let res = self.engine.detect_indexed(
                    t.as_ref(),
                    opts.mode,
                    opts.top_k,
                    cand_ref,
                    prior_ref,
                );
                self.materialize(res)
            })
            .collect()
    }

    /// Return all canonical labels supported by the loaded model bundle.
    pub fn labels(&self) -> &[String] {
        self.engine.labels()
    }

    /// Return the model name embedded in the bundle header.
    pub fn model_name(&self) -> &str {
        self.engine.model_name()
    }

    /// Return `true` if the loaded bundle includes the Stage-2 ByteCNN refiner.
    pub fn has_stage2(&self) -> bool {
        self.engine.has_stage2()
    }

    /// Total inference calls processed by this detector instance.
    pub fn total_calls(&self) -> u64 {
        self.engine.total_calls()
    }

    /// Inference calls that escalated to Stage-2.
    pub fn stage2_calls(&self) -> u64 {
        self.engine.stage2_calls()
    }

    /// Access the alias/BCP-47 label resolver built for this model's label table.
    pub fn resolver(&self) -> &LabelResolver {
        &self.resolver
    }

    #[doc(hidden)]
    pub fn engine(&self) -> &LectEngine {
        &self.engine
    }

    fn materialize(&self, res: IndexedDetection) -> Detection {
        let best = &self.meta[res.best_idx as usize];
        let top_k = res
            .top_k_slice()
            .iter()
            .map(|&(idx, p)| {
                let m = &self.meta[idx as usize];
                Candidate {
                    label: m.label.clone(),
                    language: m.language.clone(),
                    script: m.script.clone(),
                    iso639_1: m.iso639_1,
                    prob: p,
                    is_romanized: m.is_romanized,
                    is_noise: m.is_noise,
                }
            })
            .collect();
        Detection {
            label: best.label.clone(),
            language: best.language.clone(),
            script: best.script.clone(),
            iso639_1: best.iso639_1,
            prob: res.prob,
            is_reliable: res.is_reliable,
            is_romanized: best.is_romanized,
            is_noise: best.is_noise,
            used_stage2: res.used_stage2,
            top_k,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn detector_is_send_and_sync() {
        assert_send_sync::<Detector>();
    }

    #[test]
    fn label_helpers_and_iso_roundtrip() {
        assert_eq!(split_label("zho_Latn"), ("zho", "Latn"));
        assert_eq!(split_label("plain"), ("plain", "Zyyy"));
        assert!(is_noise_label("zxx_Zxxx"));
        assert!(is_noise_label("und_Zyyy"));
        assert!(!is_noise_label("eng_Latn"));
        assert!(is_romanized_label("zho_Latn"));
        assert!(is_romanized_label("hin_Latn"));
        assert!(!is_romanized_label("eng_Latn"));
        assert_eq!(iso639_3_to_1("eng"), Some("en"));
        assert_eq!(iso639_3_to_1("zho"), Some("zh"));
        assert_eq!(iso639_3_to_1("nob"), Some("nb"));
        assert_eq!(iso639_3_to_1("zxx"), None);
        assert_eq!(iso639_1_to_3("en"), Some("eng"));
        assert_eq!(iso639_1_to_3("zh"), Some("zho"));
        assert_eq!(iso639_1_to_3("ja"), Some("jpn"));
    }

    #[test]
    fn resolver_handles_bcp47_and_friendly_aliases() {
        let supported: Vec<String> = [
            "eng_Latn", "fra_Latn", "deu_Latn", "por_Latn", "ind_Latn", "jav_Latn", "tso_Latn",
            "zho_Hans", "zho_Hant", "yue_Hant", "zho_Latn", "jpn_Jpan", "jpn_Latn",
            "nob_Latn", "nno_Latn", "srp_Cyrl", "srp_Latn", "tgl_Latn", "zxx_Zxxx", "und_Zyyy",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let r = LabelResolver::new(&supported);
        assert_eq!(r.resolve_one("en"), vec!["eng_Latn"]);
        assert_eq!(r.resolve_one("en-US"), vec!["eng_Latn"]);
        assert_eq!(r.resolve_one("pt-BR"), vec!["por_Latn"]);
        assert_eq!(r.resolve_one("ja"), vec!["jpn_Jpan"]);
        assert_eq!(r.resolve_one("ja-JP"), vec!["jpn_Jpan"]);
        assert_eq!(r.resolve_one("zh-Hant-TW"), vec!["zho_Hant"]);
        assert_eq!(r.resolve_one("sr-Latn"), vec!["srp_Latn"]);
        assert_eq!(r.resolve_one("sr-Cyrl-RS"), vec!["srp_Cyrl"]);
        assert_eq!(r.resolve_one("jv"), vec!["jav_Latn"]);
        assert_eq!(r.resolve_one("jw"), vec!["jav_Latn"]);
        assert_eq!(r.resolve_one("in"), vec!["ind_Latn"]);
        assert_eq!(r.resolve_one("ts"), vec!["tso_Latn"]);
        assert_eq!(r.resolve_one("romaji"), vec!["jpn_Latn"]);
        assert_eq!(r.resolve_one("pinyin"), vec!["zho_Latn"]);
        assert_eq!(r.resolve_one("zh-HK"), vec!["zho_Hant", "yue_Hant"]);
        assert_eq!(r.resolve_one("no"), vec!["nob_Latn", "nno_Latn"]);
        assert_eq!(r.resolve_one("fil"), vec!["tgl_Latn"]);
        assert!(r.resolve_one("en-invalidlongtail").is_empty());

        let cands = r.resolve_candidate_indices(&["en", "fr", "en"]);
        assert_eq!(cands.len(), 2);

        let priors = r.resolve_prior_log_weights(&[("no", 1.0), ("en", f32::INFINITY), ("fr", f32::NAN)]);
        assert_eq!(priors.len(), 2);
        assert!((priors[0].1 - 0.5f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn mode_from_str_and_invalid_bundle_errors() {
        assert_eq!("auto".parse::<Mode>().unwrap(), Mode::Auto);
        assert_eq!("fast".parse::<Mode>().unwrap(), Mode::Fast);
        assert_eq!("accurate".parse::<Mode>().unwrap(), Mode::Accurate);
        assert_eq!("stage2".parse::<Mode>().unwrap(), Mode::Stage2Only);
        assert!("bogus".parse::<Mode>().is_err());

        assert!(Detector::from_bytes(b"short").is_err());
        assert!(Detector::from_bytes(b"NOTLECT1234567890").is_err());
        assert!(Detector::from_file("definitely_missing_lect_bundle.lect").is_err());
    }

    fn build_synthetic_bundle(header_json: &serde_json::Value, data_len: usize) -> Vec<u8> {
        let hdr_bytes = serde_json::to_vec(header_json).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(b"LECT0001");
        out.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        let pad = (64 - (out.len() % 64)) % 64;
        out.resize(out.len() + pad + data_len, 0u8);
        out
    }

    #[test]
    fn malformed_bundle_dimensions_return_err() {
        let base = |num_classes: usize, labels: Vec<&str>, struct_dim: usize, fc1_bytes: usize, temp: f32| {
            serde_json::json!({
                "format": "LECT0001",
                "version": 1,
                "model_name": "synthetic",
                "labels": labels,
                "num_classes": num_classes,
                "struct_dim": struct_dim,
                "stage1": {
                    "num_buckets": 4,
                    "embed_dim": 16,
                    "hidden_dim": 8,
                    "temperature": temp,
                    "rel_thresh": 0.2
                },
                "has_stage2": false,
                "stage2": null,
                "cascade": {
                    "tau": 0.9,
                    "margin": 0.5,
                    "min_len": 16,
                    "s1_weight": 0.5,
                    "noise_alpha": 0.5
                },
                "tensors": {
                    "s1.emb_q": { "offset": 0, "nbytes": 64, "dtype": "i8", "shape": [4, 16] },
                    "s1.emb_scale": { "offset": 64, "nbytes": 8, "dtype": "f16", "shape": [4] },
                    "s1.in_norm_w": { "offset": 128, "nbytes": (16 + struct_dim) * 4, "dtype": "f32", "shape": [16 + struct_dim] },
                    "s1.in_norm_b": { "offset": 512, "nbytes": (16 + struct_dim) * 4, "dtype": "f32", "shape": [16 + struct_dim] },
                    "s1.fc1_w": { "offset": 1024, "nbytes": fc1_bytes, "dtype": "f32", "shape": [8, 16 + struct_dim] },
                    "s1.fc1_b": { "offset": 4096, "nbytes": 32, "dtype": "f32", "shape": [8] },
                    "s1.fc2_w": { "offset": 4160, "nbytes": num_classes.max(1) * 8 * 4, "dtype": "f32", "shape": [num_classes.max(1), 8] },
                    "s1.fc2_b": { "offset": 4608, "nbytes": num_classes.max(1) * 4, "dtype": "f32", "shape": [num_classes.max(1)] }
                }
            })
        };

        // Sanity: valid synthetic Stage-1 bundle loads and runs cleanly
        let ok_hdr = base(2, vec!["eng_Latn", "fra_Latn"], 4, 8 * 20 * 4, 1.0);
        let ok_raw = build_synthetic_bundle(&ok_hdr, 8192);
        let det = Detector::from_bytes(&ok_raw).expect("valid synthetic bundle");
        assert_eq!(det.labels().len(), 2);
        let _ = det.detect("hello world");

        // Reject label count mismatch
        let bad_labels = build_synthetic_bundle(&base(2, vec!["eng_Latn"], 4, 8 * 20 * 4, 1.0), 8192);
        assert!(Detector::from_bytes(&bad_labels).is_err());

        // Reject zero classes
        let bad_zero_cls = build_synthetic_bundle(&base(0, vec![], 4, 8 * 20 * 4, 1.0), 8192);
        assert!(Detector::from_bytes(&bad_zero_cls).is_err());

        // Reject struct_dim > D_STRUCT (50)
        let bad_struct = build_synthetic_bundle(&base(2, vec!["eng_Latn", "fra_Latn"], 64, 8 * 80 * 4, 1.0), 8192);
        assert!(Detector::from_bytes(&bad_struct).is_err());

        // Reject truncated fc1_w tensor (prevents SIMD/GEMV OOB)
        let bad_fc1 = build_synthetic_bundle(&base(2, vec!["eng_Latn", "fra_Latn"], 4, 16, 1.0), 8192);
        assert!(Detector::from_bytes(&bad_fc1).is_err());

        // Reject non-positive temperature
        let bad_temp = build_synthetic_bundle(&base(2, vec!["eng_Latn", "fra_Latn"], 4, 8 * 20 * 4, 0.0), 8192);
        assert!(Detector::from_bytes(&bad_temp).is_err());

        // Reject has_stage2 flag disagreement
        let mut bad_s2_flag = base(2, vec!["eng_Latn", "fra_Latn"], 4, 8 * 20 * 4, 1.0);
        bad_s2_flag["has_stage2"] = serde_json::json!(true);
        assert!(Detector::from_bytes(&build_synthetic_bundle(&bad_s2_flag, 8192)).is_err());

        // Reject unsupported format, version, overflow temperature, and out-of-range noise_alpha
        let mut bad_fmt = base(2, vec!["eng_Latn", "fra_Latn"], 4, 8 * 20 * 4, 1.0);
        bad_fmt["format"] = serde_json::json!("OTHER");
        assert!(Detector::from_bytes(&build_synthetic_bundle(&bad_fmt, 8192)).is_err());

        let mut bad_ver = base(2, vec!["eng_Latn", "fra_Latn"], 4, 8 * 20 * 4, 1.0);
        bad_ver["version"] = serde_json::json!(2);
        assert!(Detector::from_bytes(&build_synthetic_bundle(&bad_ver, 8192)).is_err());

        let bad_tiny_temp = build_synthetic_bundle(&base(2, vec!["eng_Latn", "fra_Latn"], 4, 8 * 20 * 4, 1e-45), 8192);
        assert!(Detector::from_bytes(&bad_tiny_temp).is_err());

        let mut bad_alpha = base(2, vec!["eng_Latn", "fra_Latn"], 4, 8 * 20 * 4, 1.0);
        bad_alpha["cascade"]["noise_alpha"] = serde_json::json!(1.5);
        assert!(Detector::from_bytes(&build_synthetic_bundle(&bad_alpha, 8192)).is_err());
    }

    fn find_local_bundle() -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(p) = std::env::var("LECT_MODEL_PATH") {
            candidates.push(PathBuf::from(p));
        }
        candidates.push(PathBuf::from("models/lect_v05.lect"));
        candidates.push(PathBuf::from("../../models/lect_v05.lect"));
        if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
            candidates.push(PathBuf::from(home).join(".cache/lect/lect_v05.lect"));
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    #[test]
    fn live_inference_when_local_bundle_exists() {
        let Some(path) = find_local_bundle() else {
            return;
        };
        let det = Detector::from_file(&path).expect("load local bundle");
        assert!(det.has_stage2());
        assert_eq!(det.labels().len(), 122);

        let r1 = det.detect("Hold on, I will be right back.");
        assert_eq!(r1.iso639_1, Some("en"));
        assert!(r1.is_reliable);
        assert!(!r1.is_noise);

        let r2 = det.detect("ni zai gan ma ne, deng wo yi xia");
        assert_eq!(r2.label, "zho_Latn");
        assert_eq!(r2.iso639_1, Some("zh"));
        assert!(r2.is_romanized);

        let r3 = det.detect("SELECT user_id, COUNT(*) FROM events WHERE status = 200;");
        assert!(r3.is_noise);
        assert!(!r3.is_reliable);

        let r4 = det.detect("th\u{0456}s \u{0456}s \u{0430} t\u{0435}st of mixed homoglyphs");
        assert_eq!(r4.iso639_1, Some("en"));

        let opts = DetectOptions::default()
            .with_mode(Mode::Fast)
            .with_candidates(&["en", "fr", "de"]);
        let r5 = det.detect_with("c'est bon", &opts);
        assert_eq!(r5.iso639_1, Some("fr"));
        assert!(!r5.used_stage2);

        let batch = det.detect_batch(&[
            "hello world",
            "ni zai gan ma ne",
            "chotto matte kudasai",
            "31.05",
        ]);
        assert_eq!(batch.len(), 4);
        assert_eq!(batch[0].iso639_1, Some("en"));
        assert_eq!(batch[1].iso639_1, Some("zh"));
        assert_eq!(batch[2].iso639_1, Some("ja"));
        assert!(batch[3].is_noise);

        // Verify empty/whitespace inputs abstain instead of returning a language
        for blank in ["", "   ", "\t\n\r", "\u{200b}\u{feff}"] {
            for mode in [Mode::Auto, Mode::Fast] {
                let rb = det.detect_with(blank, &DetectOptions::default().with_mode(mode));
                assert_eq!(rb.label, "und_Zyyy");
                assert!(rb.is_noise);
                assert!(!rb.is_reliable);
            }
        }

        // Verify candidate set never marks zxx/und as reliable and never fails open on empty resolved cands
        let r_zxx = det.detect_with(
            "SELECT * FROM events;",
            &DetectOptions::default().with_candidates(&["en", "fr", "zxx_Zxxx"]),
        );
        assert_eq!(r_zxx.label, "zxx_Zxxx");
        assert!(r_zxx.is_noise);
        assert!(!r_zxx.is_reliable);

        let r_empty_cand = det.detect_with(
            "hello world",
            &DetectOptions::default().with_candidates(&["not-a-lang"]),
        );
        assert_eq!(r_empty_cand.label, "und_Zyyy");
        assert!(!r_empty_cand.is_reliable);

        // Verify from_bytes matches from_file
        let raw = std::fs::read(&path).expect("read bundle bytes");
        let det_mem = Detector::from_bytes(&raw).expect("load bundle from bytes");
        let m1 = det_mem.detect("ni zai gan ma ne, deng wo yi xia");
        assert_eq!(m1.label, r2.label);
        assert!((m1.prob - r2.prob).abs() < 1e-6);

        // Verify zero-TOCTOU single-handle SHA-256 verification (valid passes, tampered rejects)
        let det_v = Detector::from_file_verified(&path, DEFAULT_BUNDLE_SHA256)
            .expect("verified bundle should load cleanly");
        assert_eq!(det_v.detect("ni zai gan ma ne, deng wo yi xia").label, "zho_Latn");
        let bad_sha = "0000000000000000000000000000000000000000000000000000000000000000";
        assert!(Detector::from_file_verified(&path, bad_sha).is_err());
        let mut tampered = raw.clone();
        if let Some(last) = tampered.last_mut() {
            *last ^= 0x01;
        }
        assert!(Detector::from_bytes_verified(&tampered, DEFAULT_BUNDLE_SHA256).is_err());

        // Verify long-document O(1) multi-window sampling keeps calibrated confidence high
        let long_para = "Language identification in production systems must handle both short conversational utterances and multi-page technical articles without losing calibration or spending milliseconds normalizing megabytes of prose. ";
        let long_doc = long_para.repeat(90); // ~19 KB English document
        let r_long_fast = det.detect_with(&long_doc, &DetectOptions::default().with_mode(Mode::Fast));
        assert_eq!(r_long_fast.label, "eng_Latn");
        assert!(r_long_fast.prob > 0.70, "long fast prob too soft: {}", r_long_fast.prob);
        assert!(r_long_fast.is_reliable);
        let r_long_auto = det.detect(&long_doc);
        assert_eq!(r_long_auto.label, "eng_Latn");
        assert!(r_long_auto.prob > 0.75, "long auto prob too soft: {}", r_long_auto.prob);
        assert!(r_long_auto.is_reliable);

        let long_code = "SELECT user_id, COUNT(*) AS cnt FROM telemetry_events WHERE status = 200 GROUP BY user_id;\n".repeat(40);
        let r_long_code = det.detect(&long_code);
        assert!(r_long_code.is_noise, "long SQL should remain noise, got {}", r_long_code.label);
        assert!(!r_long_code.is_reliable);

        // Verify native multi-language span segmentation (`detect_segments`)
        assert!(det.detect_segments("").is_empty());
        assert!(det.detect_segments("   \n\t  ").is_empty());

        let mixed = "Hello world, this is an English introduction. Bonjour tout le monde, comment allez-vous aujourd'hui? 今天天气真好，我们去公园散步吧。";
        let segs = det.detect_segments(mixed);
        assert_eq!(segs.len(), 3, "expected 3 segments, got {segs:?}");
        assert_eq!(segs[0].iso639_1, Some("en"));
        assert_eq!(segs[1].iso639_1, Some("fr"));
        assert_eq!(segs[2].iso639_1, Some("zh"));
        for s in &segs {
            assert_eq!(&mixed[s.byte_start..s.byte_end], s.text);
            let char_slice: String = mixed.chars().skip(s.start).take(s.end - s.start).collect();
            assert_eq!(char_slice, s.text);
        }

        let code_mixed = "Please inspect this query carefully.\nSELECT user_id, COUNT(*) FROM events WHERE status = 200;\nПривет, как у тебя сегодня дела?";
        let segs_cm = det.detect_segments(code_mixed);
        assert_eq!(segs_cm.len(), 3, "expected 3 code-mixed segments, got {segs_cm:?}");
        assert_eq!(segs_cm[0].iso639_1, Some("en"));
        assert!(segs_cm[1].is_noise);
        assert_eq!(segs_cm[2].iso639_1, Some("ru"));
    }
}
