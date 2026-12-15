//! PyO3 Python bindings for `lect._core`.

mod bundle;
mod casefold;
mod engine;
mod features;
mod normalize;
mod simd;
mod stage1;
mod stage2;

use std::collections::HashMap;
use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::engine::{DetectionResult, InferenceMode, LectEngine};

fn parse_mode(mode: &str) -> PyResult<InferenceMode> {
    match mode {
        "auto" | "cascade" => Ok(InferenceMode::Auto),
        "fast" | "stage1" => Ok(InferenceMode::Fast),
        "accurate" | "ensemble" => Ok(InferenceMode::Accurate),
        "stage2" => Ok(InferenceMode::Stage2Only),
        other => Err(PyValueError::new_err(format!(
            "Invalid mode '{other}': expected 'auto', 'fast', 'accurate', or 'stage2'"
        ))),
    }
}

type PyDetectionTuple = (String, f32, bool, bool, Vec<(String, f32)>);

fn to_py_tuple(res: DetectionResult) -> PyDetectionTuple {
    (res.label, res.prob, res.is_reliable, res.used_stage2, res.top_k)
}

#[pyclass(frozen)]
struct NativeEngine {
    inner: LectEngine,
}

#[pymethods]
impl NativeEngine {
    #[new]
    fn new(bundle_path: PathBuf) -> PyResult<Self> {
        let inner = LectEngine::open(&bundle_path).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    #[getter]
    fn has_stage2(&self) -> bool {
        self.inner.has_stage2()
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.labels().to_vec()
    }

    #[getter]
    fn total_calls(&self) -> u64 {
        self.inner.total_calls()
    }

    #[getter]
    fn stage2_calls(&self) -> u64 {
        self.inner.stage2_calls()
    }

    /// Detect language for one string.
    /// Returns `(label, prob, is_reliable, used_stage2, top_k)`.
    #[pyo3(signature = (text, mode="auto", top_k=5, candidates=None, priors=None))]
    fn detect(
        &self,
        text: &str,
        mode: &str,
        top_k: usize,
        candidates: Option<Vec<String>>,
        priors: Option<HashMap<String, f32>>,
    ) -> PyResult<PyDetectionTuple> {
        let m = parse_mode(mode)?;
        let cand_idx: Option<Vec<usize>> = candidates.map(|cs| {
            cs.iter()
                .filter_map(|c| self.inner.label_index(c))
                .collect()
        });
        let prior_pairs: Option<Vec<(usize, f32)>> = priors.map(|mp| {
            mp.iter()
                .filter_map(|(k, &v)| {
                    if v > 0.0 {
                        self.inner.label_index(k).map(|i| (i, v.ln()))
                    } else {
                        None
                    }
                })
                .collect()
        });
        let res = self.inner.detect(
            text,
            m,
            top_k,
            cand_idx.as_deref(),
            prior_pairs.as_deref(),
        );
        Ok(to_py_tuple(res))
    }

    /// Fast batch detection releasing the Python GIL across all texts.
    #[pyo3(signature = (texts, mode="auto", top_k=5, candidates=None, priors=None))]
    fn detect_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        mode: &str,
        top_k: usize,
        candidates: Option<Vec<String>>,
        priors: Option<HashMap<String, f32>>,
    ) -> PyResult<Vec<PyDetectionTuple>> {
        let m = parse_mode(mode)?;
        let cand_idx: Option<Vec<usize>> = candidates.map(|cs| {
            cs.iter()
                .filter_map(|c| self.inner.label_index(c))
                .collect()
        });
        let prior_pairs: Option<Vec<(usize, f32)>> = priors.map(|mp| {
            mp.iter()
                .filter_map(|(k, &v)| {
                    if v > 0.0 {
                        self.inner.label_index(k).map(|i| (i, v.ln()))
                    } else {
                        None
                    }
                })
                .collect()
        });
        let results = py.allow_threads(|| {
            texts
                .iter()
                .map(|t| {
                    to_py_tuple(self.inner.detect(
                        t,
                        m,
                        top_k,
                        cand_idx.as_deref(),
                        prior_pairs.as_deref(),
                    ))
                })
                .collect()
        });
        Ok(results)
    }

    /// Diagnostic helper for bit-exact parity testing against Python `train.features`.
    fn debug_features(&self, text: &str) -> (Vec<u32>, Vec<f32>, Vec<u16>) {
        let (h, st, b) = self.inner.debug_features(text);
        (h, st.to_vec(), b)
    }

    /// Diagnostic helper returning raw temperature-scaled Stage-1 and Stage-2 logits.
    fn debug_logits(&self, text: &str) -> (Vec<f32>, Option<Vec<f32>>, Option<f32>) {
        self.inner.debug_logits(text)
    }
}

#[pyfunction]
fn casefold_py(text: &str) -> String {
    let mut out = String::new();
    casefold::casefold_into(text, &mut out);
    out
}

#[pyfunction]
fn normalize_homoglyphs_py(text: &str) -> String {
    let mut buf = String::new();
    let mut scratch = Vec::new();
    normalize::normalize_homoglyphs_into(text, &mut buf, &mut scratch).to_owned()
}

/// Fast batch 50-dim struct feature extractor for online dynamic cropping during training.
#[pyfunction]
fn extract_struct_batch_py(py: Python<'_>, texts: Vec<String>) -> Vec<Vec<f32>> {
    py.allow_threads(|| {
        let mut ws = features::FeatureWorkspace::default();
        let mut hbuf = String::new();
        let mut hchars = Vec::new();
        texts
            .iter()
            .map(|t| {
                let clean = normalize::normalize_homoglyphs_into(t, &mut hbuf, &mut hchars);
                let (st, _) = features::extract_struct_features(clean, &mut ws);
                st.to_vec()
            })
            .collect()
    })
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeEngine>()?;
    m.add_function(wrap_pyfunction!(casefold_py, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_homoglyphs_py, m)?)?;
    m.add_function(wrap_pyfunction!(extract_struct_batch_py, m)?)?;
    Ok(())
}
