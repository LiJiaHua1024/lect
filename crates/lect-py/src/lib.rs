//! PyO3 Python bindings for `lect._core`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use lect::engine::{IndexedDetection, InferenceMode, LectEngine};
use lect::labels::{is_noise_label, is_romanized_label, iso639_3_to_1, split_label};
use lect::segments::detect_segments_core;
use lect::{casefold, features, normalize};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyString, PyTuple, PyType};
use rayon::prelude::*;

fn parse_mode(mode: &str) -> PyResult<InferenceMode> {
    mode.parse::<InferenceMode>()
        .map_err(PyValueError::new_err)
}

/// Pre-interned Python metadata for one canonical label (built once at `NativeEngine::new`).
struct PyLabelMeta {
    py_label: Py<PyString>,
    py_lang: Py<PyString>,
    py_script: Py<PyString>,
    py_iso1: Option<Py<PyString>>,
    label_s: String,
    lang_s: String,
    script_s: String,
    iso1_s: Option<&'static str>,
    is_romanized: bool,
    is_noise: bool,
}

impl PyLabelMeta {
    fn from_label(py: Python<'_>, label: &str) -> Self {
        let (lang, script) = split_label(label);
        let iso1 = iso639_3_to_1(lang);
        Self {
            py_label: PyString::intern(py, label).unbind(),
            py_lang: PyString::intern(py, lang).unbind(),
            py_script: PyString::intern(py, script).unbind(),
            py_iso1: iso1.map(|s| PyString::intern(py, s).unbind()),
            label_s: label.to_owned(),
            lang_s: lang.to_owned(),
            script_s: script.to_owned(),
            iso1_s: iso1,
            is_romanized: is_romanized_label(label),
            is_noise: is_noise_label(label),
        }
    }
}

#[derive(Clone)]
enum CandidateBacking {
    Indexed {
        meta: Arc<Vec<PyLabelMeta>>,
        idx: u16,
    },
    Owned {
        label: String,
        language: String,
        script: String,
        iso639_1: Option<String>,
        is_romanized: bool,
    },
}

/// Single ranked language candidate with calibrated probability (native Rust frozen object).
#[pyclass(frozen, from_py_object, module = "lect.types")]
#[derive(Clone)]
pub struct Candidate {
    backing: CandidateBacking,
    prob: f64,
}

impl Candidate {
    #[inline]
    fn from_indexed(meta: Arc<Vec<PyLabelMeta>>, idx: u16, prob: f32) -> Self {
        Self {
            backing: CandidateBacking::Indexed { meta, idx },
            prob: prob as f64,
        }
    }

    fn label_ref(&self) -> &str {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => &meta[*idx as usize].label_s,
            CandidateBacking::Owned { label, .. } => label,
        }
    }

    fn lang_ref(&self) -> &str {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => &meta[*idx as usize].lang_s,
            CandidateBacking::Owned { language, .. } => language,
        }
    }

    fn script_ref(&self) -> &str {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => &meta[*idx as usize].script_s,
            CandidateBacking::Owned { script, .. } => script,
        }
    }

    fn iso1_ref(&self) -> Option<&str> {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => meta[*idx as usize].iso1_s,
            CandidateBacking::Owned { iso639_1, .. } => iso639_1.as_deref(),
        }
    }

    fn romanized_flag(&self) -> bool {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => meta[*idx as usize].is_romanized,
            CandidateBacking::Owned { is_romanized, .. } => *is_romanized,
        }
    }

    fn eq_cand(&self, other: &Self) -> bool {
        self.label_ref() == other.label_ref()
            && self.lang_ref() == other.lang_ref()
            && self.script_ref() == other.script_ref()
            && self.prob == other.prob
            && self.iso1_ref() == other.iso1_ref()
            && self.romanized_flag() == other.romanized_flag()
    }
}

#[pymethods]
impl Candidate {
    #[new]
    #[pyo3(signature = (label, language, script, prob, iso639_1=None, is_romanized=false))]
    fn new(
        label: String,
        language: String,
        script: String,
        prob: f64,
        iso639_1: Option<String>,
        is_romanized: bool,
    ) -> Self {
        Self {
            backing: CandidateBacking::Owned {
                label,
                language,
                script,
                iso639_1,
                is_romanized,
            },
            prob,
        }
    }

    #[classmethod]
    fn from_raw(_cls: &Bound<'_, PyType>, label: String, prob: f64) -> Self {
        let (lang, script) = split_label(&label);
        let iso1 = iso639_3_to_1(lang).map(str::to_owned);
        let is_rom = is_romanized_label(&label);
        Self {
            backing: CandidateBacking::Owned {
                language: lang.to_owned(),
                script: script.to_owned(),
                label,
                iso639_1: iso1,
                is_romanized: is_rom,
            },
            prob,
        }
    }

    #[getter]
    fn label(&self, py: Python<'_>) -> Py<PyString> {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => meta[*idx as usize].py_label.clone_ref(py),
            CandidateBacking::Owned { label, .. } => PyString::new(py, label).unbind(),
        }
    }

    #[getter]
    fn language(&self, py: Python<'_>) -> Py<PyString> {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => meta[*idx as usize].py_lang.clone_ref(py),
            CandidateBacking::Owned { language, .. } => PyString::new(py, language).unbind(),
        }
    }

    #[getter]
    fn script(&self, py: Python<'_>) -> Py<PyString> {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => meta[*idx as usize].py_script.clone_ref(py),
            CandidateBacking::Owned { script, .. } => PyString::new(py, script).unbind(),
        }
    }

    #[getter]
    fn prob(&self) -> f64 {
        self.prob
    }

    #[getter]
    fn iso639_1(&self, py: Python<'_>) -> Option<Py<PyString>> {
        match &self.backing {
            CandidateBacking::Indexed { meta, idx } => meta[*idx as usize]
                .py_iso1
                .as_ref()
                .map(|s| s.clone_ref(py)),
            CandidateBacking::Owned { iso639_1, .. } => {
                iso639_1.as_ref().map(|s| PyString::new(py, s).unbind())
            }
        }
    }

    #[getter]
    fn is_romanized(&self) -> bool {
        self.romanized_flag()
    }

    fn __repr__(&self) -> String {
        let iso = match self.iso1_ref() {
            Some(s) => format!("'{s}'"),
            None => "None".to_string(),
        };
        let rom = if self.romanized_flag() { "True" } else { "False" };
        format!(
            "Candidate(label='{}', language='{}', script='{}', prob={}, iso639_1={}, is_romanized={})",
            self.label_ref(),
            self.lang_ref(),
            self.script_ref(),
            self.prob,
            iso,
            rom
        )
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let cls = py.get_type::<Candidate>().into_any().unbind();
        let args = (
            self.label(py),
            self.language(py),
            self.script(py),
            self.prob,
            self.iso639_1(py),
            self.romanized_flag(),
        )
            .into_pyobject(py)?
            .into_any()
            .unbind();
        Ok((cls, args))
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(o) = other.extract::<PyRef<'_, Candidate>>() {
            match op {
                CompareOp::Eq => Ok(self.eq_cand(&o).into_pyobject(py)?.to_owned().into_any().unbind()),
                CompareOp::Ne => Ok((!self.eq_cand(&o)).into_pyobject(py)?.to_owned().into_any().unbind()),
                _ => Ok(py.NotImplemented()),
            }
        } else {
            match op {
                CompareOp::Eq => Ok(false.into_pyobject(py)?.to_owned().into_any().unbind()),
                CompareOp::Ne => Ok(true.into_pyobject(py)?.to_owned().into_any().unbind()),
                _ => Ok(py.NotImplemented()),
            }
        }
    }
}

enum DetectionBacking {
    Indexed {
        meta: Arc<Vec<PyLabelMeta>>,
        res: IndexedDetection,
    },
    Owned {
        label: String,
        language: String,
        script: String,
        prob: f64,
        is_reliable: bool,
        iso639_1: Option<String>,
        is_romanized: bool,
        is_noise: bool,
        used_stage2: bool,
        top_k: Vec<Candidate>,
    },
}

/// Structured language identification result (zero-allocation native Rust frozen object).
#[pyclass(frozen, module = "lect.types")]
pub struct Detection {
    backing: DetectionBacking,
}

impl Detection {
    #[inline]
    fn from_indexed(meta: Arc<Vec<PyLabelMeta>>, res: IndexedDetection) -> Self {
        Self {
            backing: DetectionBacking::Indexed { meta, res },
        }
    }

    fn label_ref(&self) -> &str {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => &meta[res.best_idx as usize].label_s,
            DetectionBacking::Owned { label, .. } => label,
        }
    }

    fn lang_ref(&self) -> &str {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => &meta[res.best_idx as usize].lang_s,
            DetectionBacking::Owned { language, .. } => language,
        }
    }

    fn script_ref(&self) -> &str {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => &meta[res.best_idx as usize].script_s,
            DetectionBacking::Owned { script, .. } => script,
        }
    }

    fn iso1_ref(&self) -> Option<&str> {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => meta[res.best_idx as usize].iso1_s,
            DetectionBacking::Owned { iso639_1, .. } => iso639_1.as_deref(),
        }
    }

    fn prob_val(&self) -> f64 {
        match &self.backing {
            DetectionBacking::Indexed { res, .. } => res.prob as f64,
            DetectionBacking::Owned { prob, .. } => *prob,
        }
    }

    fn reliable_val(&self) -> bool {
        match &self.backing {
            DetectionBacking::Indexed { res, .. } => res.is_reliable,
            DetectionBacking::Owned { is_reliable, .. } => *is_reliable,
        }
    }

    fn romanized_val(&self) -> bool {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => meta[res.best_idx as usize].is_romanized,
            DetectionBacking::Owned { is_romanized, .. } => *is_romanized,
        }
    }

    fn noise_val(&self) -> bool {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => meta[res.best_idx as usize].is_noise,
            DetectionBacking::Owned { is_noise, .. } => *is_noise,
        }
    }

    fn stage2_val(&self) -> bool {
        match &self.backing {
            DetectionBacking::Indexed { res, .. } => res.used_stage2,
            DetectionBacking::Owned { used_stage2, .. } => *used_stage2,
        }
    }

    fn top_k_vec(&self) -> Vec<Candidate> {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => res
                .top_k_slice()
                .iter()
                .map(|&(idx, p)| Candidate::from_indexed(Arc::clone(meta), idx, p))
                .collect(),
            DetectionBacking::Owned { top_k, .. } => top_k.clone(),
        }
    }
}

#[pymethods]
impl Detection {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        label: String,
        language: String,
        script: String,
        prob: f64,
        is_reliable: bool,
        iso639_1: Option<String>,
        is_romanized: bool,
        is_noise: bool,
        used_stage2: bool,
        top_k: Vec<Candidate>,
    ) -> Self {
        Self {
            backing: DetectionBacking::Owned {
                label,
                language,
                script,
                prob,
                is_reliable,
                iso639_1,
                is_romanized,
                is_noise,
                used_stage2,
                top_k,
            },
        }
    }

    #[classmethod]
    fn from_core(
        _cls: &Bound<'_, PyType>,
        raw: (String, f64, bool, bool, Vec<(String, f64)>),
    ) -> Self {
        let (label, prob, is_reliable, used_stage2, top_raw) = raw;
        let (lang, script) = split_label(&label);
        let iso1 = iso639_3_to_1(lang).map(str::to_owned);
        let is_rom = is_romanized_label(&label);
        let is_n = is_noise_label(&label);
        let top_k: Vec<Candidate> = top_raw
            .into_iter()
            .map(|(lbl, p)| {
                let (cl, cs) = split_label(&lbl);
                let ci = iso639_3_to_1(cl).map(str::to_owned);
                let cr = is_romanized_label(&lbl);
                Candidate {
                    backing: CandidateBacking::Owned {
                        language: cl.to_owned(),
                        script: cs.to_owned(),
                        label: lbl,
                        iso639_1: ci,
                        is_romanized: cr,
                    },
                    prob: p,
                }
            })
            .collect();
        Self {
            backing: DetectionBacking::Owned {
                language: lang.to_owned(),
                script: script.to_owned(),
                label,
                prob,
                is_reliable,
                iso639_1: iso1,
                is_romanized: is_rom,
                is_noise: is_n,
                used_stage2,
                top_k,
            },
        }
    }

    #[getter]
    fn label(&self, py: Python<'_>) -> Py<PyString> {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => {
                meta[res.best_idx as usize].py_label.clone_ref(py)
            }
            DetectionBacking::Owned { label, .. } => PyString::new(py, label).unbind(),
        }
    }

    #[getter]
    fn language(&self, py: Python<'_>) -> Py<PyString> {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => {
                meta[res.best_idx as usize].py_lang.clone_ref(py)
            }
            DetectionBacking::Owned { language, .. } => PyString::new(py, language).unbind(),
        }
    }

    #[getter]
    fn script(&self, py: Python<'_>) -> Py<PyString> {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => {
                meta[res.best_idx as usize].py_script.clone_ref(py)
            }
            DetectionBacking::Owned { script, .. } => PyString::new(py, script).unbind(),
        }
    }

    #[getter]
    fn prob(&self) -> f64 {
        self.prob_val()
    }

    #[getter]
    fn is_reliable(&self) -> bool {
        self.reliable_val()
    }

    #[getter]
    fn iso639_1(&self, py: Python<'_>) -> Option<Py<PyString>> {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => meta[res.best_idx as usize]
                .py_iso1
                .as_ref()
                .map(|s| s.clone_ref(py)),
            DetectionBacking::Owned { iso639_1, .. } => {
                iso639_1.as_ref().map(|s| PyString::new(py, s).unbind())
            }
        }
    }

    #[getter]
    fn is_romanized(&self) -> bool {
        self.romanized_val()
    }

    #[getter]
    fn is_noise(&self) -> bool {
        self.noise_val()
    }

    #[getter]
    fn used_stage2(&self) -> bool {
        self.stage2_val()
    }

    #[getter]
    fn top_k<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        match &self.backing {
            DetectionBacking::Indexed { meta, res } => {
                let slice = res.top_k_slice();
                let mut objs: Vec<Py<Candidate>> = Vec::with_capacity(slice.len());
                for &(idx, p) in slice {
                    objs.push(Py::new(
                        py,
                        Candidate::from_indexed(Arc::clone(meta), idx, p),
                    )?);
                }
                PyTuple::new(py, objs)
            }
            DetectionBacking::Owned { top_k, .. } => {
                let mut objs: Vec<Py<Candidate>> = Vec::with_capacity(top_k.len());
                for c in top_k {
                    objs.push(Py::new(py, c.clone())?);
                }
                PyTuple::new(py, objs)
            }
        }
    }

    fn __repr__(&self) -> String {
        let iso = match self.iso1_ref() {
            Some(s) => format!("'{s}'"),
            None => "None".to_string(),
        };
        let py_bool = |b: bool| if b { "True" } else { "False" };
        let cands = self.top_k_vec();
        let top_s: Vec<String> = cands.iter().map(|c| c.__repr__()).collect();
        let tup_s = if top_s.len() == 1 {
            format!("({},)", top_s[0])
        } else {
            format!("({})", top_s.join(", "))
        };
        format!(
            "Detection(label='{}', language='{}', script='{}', prob={}, is_reliable={}, iso639_1={}, is_romanized={}, is_noise={}, used_stage2={}, top_k={})",
            self.label_ref(),
            self.lang_ref(),
            self.script_ref(),
            self.prob_val(),
            py_bool(self.reliable_val()),
            iso,
            py_bool(self.romanized_val()),
            py_bool(self.noise_val()),
            py_bool(self.stage2_val()),
            tup_s
        )
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let cls = py.get_type::<Detection>().into_any().unbind();
        let top_k: Vec<Py<Candidate>> = self
            .top_k_vec()
            .into_iter()
            .map(|c| Py::new(py, c))
            .collect::<PyResult<_>>()?;
        let args = (
            self.label(py),
            self.language(py),
            self.script(py),
            self.prob_val(),
            self.reliable_val(),
            self.iso639_1(py),
            self.romanized_val(),
            self.noise_val(),
            self.stage2_val(),
            top_k,
        )
            .into_pyobject(py)?
            .into_any()
            .unbind();
        Ok((cls, args))
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(o) = other.extract::<PyRef<'_, Detection>>() {
            let eq = self.label_ref() == o.label_ref()
                && self.lang_ref() == o.lang_ref()
                && self.script_ref() == o.script_ref()
                && self.prob_val() == o.prob_val()
                && self.reliable_val() == o.reliable_val()
                && self.iso1_ref() == o.iso1_ref()
                && self.romanized_val() == o.romanized_val()
                && self.noise_val() == o.noise_val()
                && self.stage2_val() == o.stage2_val()
                && {
                    let a = self.top_k_vec();
                    let b = o.top_k_vec();
                    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.eq_cand(y))
                };
            match op {
                CompareOp::Eq => Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind()),
                CompareOp::Ne => Ok((!eq).into_pyobject(py)?.to_owned().into_any().unbind()),
                _ => Ok(py.NotImplemented()),
            }
        } else {
            match op {
                CompareOp::Eq => Ok(false.into_pyobject(py)?.to_owned().into_any().unbind()),
                CompareOp::Ne => Ok(true.into_pyobject(py)?.to_owned().into_any().unbind()),
                _ => Ok(py.NotImplemented()),
            }
        }
    }
}

/// A contiguous language span returned by `detect_segments()` (native Rust frozen object).
#[pyclass(frozen, from_py_object, module = "lect.types")]
#[derive(Clone)]
pub struct Segment {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    text: String,
    #[pyo3(get)]
    label: String,
    #[pyo3(get)]
    language: String,
    #[pyo3(get)]
    script: String,
    #[pyo3(get)]
    prob: f64,
    #[pyo3(get)]
    is_reliable: bool,
    #[pyo3(get)]
    iso639_1: Option<String>,
    #[pyo3(get)]
    is_romanized: bool,
    #[pyo3(get)]
    is_noise: bool,
}

impl Segment {
    fn from_core_seg(s: lect::Segment) -> Self {
        Self {
            start: s.start,
            end: s.end,
            text: s.text,
            label: s.label,
            language: s.language,
            script: s.script,
            prob: s.prob as f64,
            is_reliable: s.is_reliable,
            iso639_1: s.iso639_1.map(str::to_owned),
            is_romanized: s.is_romanized,
            is_noise: s.is_noise,
        }
    }

    fn eq_seg(&self, other: &Self) -> bool {
        self.start == other.start
            && self.end == other.end
            && self.text == other.text
            && self.label == other.label
            && self.language == other.language
            && self.script == other.script
            && self.prob == other.prob
            && self.is_reliable == other.is_reliable
            && self.iso639_1 == other.iso639_1
            && self.is_romanized == other.is_romanized
            && self.is_noise == other.is_noise
    }
}

#[pymethods]
impl Segment {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (start, end, text, label, language, script, prob, is_reliable, iso639_1=None, is_romanized=false, is_noise=false))]
    fn new(
        start: usize,
        end: usize,
        text: String,
        label: String,
        language: String,
        script: String,
        prob: f64,
        is_reliable: bool,
        iso639_1: Option<String>,
        is_romanized: bool,
        is_noise: bool,
    ) -> Self {
        Self {
            start,
            end,
            text,
            label,
            language,
            script,
            prob,
            is_reliable,
            iso639_1,
            is_romanized,
            is_noise,
        }
    }

    fn __repr__(&self) -> String {
        let iso = match &self.iso639_1 {
            Some(s) => format!("'{s}'"),
            None => "None".to_string(),
        };
        let py_bool = |b: bool| if b { "True" } else { "False" };
        format!(
            "Segment(start={}, end={}, text={:?}, label='{}', language='{}', script='{}', prob={}, is_reliable={}, iso639_1={}, is_romanized={}, is_noise={})",
            self.start,
            self.end,
            self.text,
            self.label,
            self.language,
            self.script,
            self.prob,
            py_bool(self.is_reliable),
            iso,
            py_bool(self.is_romanized),
            py_bool(self.is_noise),
        )
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let cls = py.get_type::<Segment>().into_any().unbind();
        let args = (
            self.start,
            self.end,
            self.text.as_str(),
            self.label.as_str(),
            self.language.as_str(),
            self.script.as_str(),
            self.prob,
            self.is_reliable,
            self.iso639_1.as_deref(),
            self.is_romanized,
            self.is_noise,
        )
            .into_pyobject(py)?
            .into_any()
            .unbind();
        Ok((cls, args))
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(o) = other.extract::<PyRef<'_, Segment>>() {
            match op {
                CompareOp::Eq => Ok(self.eq_seg(&o).into_pyobject(py)?.to_owned().into_any().unbind()),
                CompareOp::Ne => Ok((!self.eq_seg(&o)).into_pyobject(py)?.to_owned().into_any().unbind()),
                _ => Ok(py.NotImplemented()),
            }
        } else {
            match op {
                CompareOp::Eq => Ok(false.into_pyobject(py)?.to_owned().into_any().unbind()),
                CompareOp::Ne => Ok(true.into_pyobject(py)?.to_owned().into_any().unbind()),
                _ => Ok(py.NotImplemented()),
            }
        }
    }
}

type PyDetectionTuple = (Py<PyString>, f32, bool, bool, Vec<(Py<PyString>, f32)>);

/// Push valid UTF-8 bytes from a Python `str`, replacing lone UTF-16 surrogates with U+FFFD
/// so a single malformed scraped line never crashes a multi-thousand-row batch.
#[inline]
fn push_py_str_lossy(ps: &Bound<'_, PyString>, flat: &mut Vec<u8>) -> PyResult<()> {
    if let Ok(s) = ps.to_str() {
        flat.extend_from_slice(s.as_bytes());
        return Ok(());
    }
    let encoded = ps.call_method1("encode", ("utf-8", "replace"))?;
    let bytes = encoded.cast::<PyBytes>()?;
    flat.extend_from_slice(bytes.as_bytes());
    Ok(())
}

/// Pack any Python iterable of `str` into ONE contiguous UTF-8 byte buffer + offsets (2 allocs total).
fn pack_py_texts(texts: &Bound<'_, PyAny>) -> PyResult<(Vec<u8>, Vec<usize>)> {
    let hint = texts.len().unwrap_or(16);
    let mut flat = Vec::with_capacity(hint.saturating_mul(48));
    let mut offsets = Vec::with_capacity(hint + 1);
    offsets.push(0);

    if let Ok(list) = texts.cast::<PyList>() {
        for item in list.iter() {
            let ps = item
                .cast::<PyString>()
                .map_err(|_| PyTypeError::new_err("detect_batch expects strings"))?;
            push_py_str_lossy(ps, &mut flat)?;
            offsets.push(flat.len());
        }
    } else if let Ok(tup) = texts.cast::<PyTuple>() {
        for item in tup.iter() {
            let ps = item
                .cast::<PyString>()
                .map_err(|_| PyTypeError::new_err("detect_batch expects strings"))?;
            push_py_str_lossy(ps, &mut flat)?;
            offsets.push(flat.len());
        }
    } else {
        for item in texts.try_iter()? {
            let item = item?;
            let ps = item
                .cast::<PyString>()
                .map_err(|_| PyTypeError::new_err("detect_batch expects strings"))?;
            push_py_str_lossy(ps, &mut flat)?;
            offsets.push(flat.len());
        }
    }
    Ok((flat, offsets))
}

#[pyclass(frozen)]
struct NativeEngine {
    inner: LectEngine,
    meta: Arc<Vec<PyLabelMeta>>,
}

impl NativeEngine {
    fn check_mode(&self, mode: &str) -> PyResult<InferenceMode> {
        let m = parse_mode(mode)?;
        if m == InferenceMode::Stage2Only && !self.inner.has_stage2() {
            return Err(PyValueError::new_err(
                "mode='stage2' requires a model bundle containing Stage-2 weights",
            ));
        }
        Ok(m)
    }

    fn resolve_cands(&self, candidates: Option<Vec<String>>) -> PyResult<Option<Vec<usize>>> {
        match candidates {
            None => Ok(None),
            Some(cs) => {
                if cs.is_empty() {
                    return Err(PyValueError::new_err(
                        "candidates must be non-empty when specified (pass None for unrestricted detection)",
                    ));
                }
                let mut seen = HashSet::with_capacity(cs.len());
                let mut out = Vec::with_capacity(cs.len());
                for c in &cs {
                    if let Some(idx) = self.inner.label_index(c) {
                        if seen.insert(idx) {
                            out.push(idx);
                        }
                    }
                }
                if out.is_empty() {
                    return Err(PyValueError::new_err(format!(
                        "None of the provided candidates matched supported model labels: {cs:?}"
                    )));
                }
                Ok(Some(out))
            }
        }
    }

    fn resolve_priors(&self, priors: Option<HashMap<String, f32>>) -> PyResult<Option<Vec<(usize, f32)>>> {
        match priors {
            None => Ok(None),
            Some(mp) => {
                let mut out = Vec::with_capacity(mp.len());
                for (k, &v) in &mp {
                    if !v.is_finite() {
                        return Err(PyValueError::new_err(format!(
                            "Prior weight for {k:?} must be finite, got {v}"
                        )));
                    }
                    if v > 0.0 {
                        if let Some(i) = self.inner.label_index(k) {
                            let lp = v.ln();
                            if lp.is_finite() {
                                out.push((i, lp));
                            }
                        }
                    }
                }
                Ok(Some(out))
            }
        }
    }

    fn indexed_to_tuple(&self, py: Python<'_>, res: IndexedDetection) -> PyDetectionTuple {
        let meta = &self.meta;
        let lbl = meta[res.best_idx as usize].py_label.clone_ref(py);
        let top = res
            .top_k_slice()
            .iter()
            .map(|&(idx, p)| (meta[idx as usize].py_label.clone_ref(py), p))
            .collect();
        (lbl, res.prob, res.is_reliable, res.used_stage2, top)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_indexed(
        &self,
        py: Python<'_>,
        flat: Vec<u8>,
        offsets: Vec<usize>,
        m: InferenceMode,
        top_k: usize,
        cand_idx: Option<Vec<usize>>,
        prior_pairs: Option<Vec<(usize, f32)>>,
    ) -> Vec<IndexedDetection> {
        let n = offsets.len().saturating_sub(1);
        if n == 0 {
            return Vec::new();
        }
        let use_parallel = n >= 64 || (m != InferenceMode::Fast && n >= 16);
        py.detach(|| {
            if use_parallel {
                (0..n)
                    .into_par_iter()
                    .map(|i| {
                        // Safety: flat only contains valid UTF-8 bytes pushed from Python `&str`s.
                        let s = unsafe {
                            std::str::from_utf8_unchecked(&flat[offsets[i]..offsets[i + 1]])
                        };
                        self.inner.detect_indexed(
                            s,
                            m,
                            top_k,
                            cand_idx.as_deref(),
                            prior_pairs.as_deref(),
                        )
                    })
                    .collect()
            } else {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let s = unsafe {
                        std::str::from_utf8_unchecked(&flat[offsets[i]..offsets[i + 1]])
                    };
                    out.push(self.inner.detect_indexed(
                        s,
                        m,
                        top_k,
                        cand_idx.as_deref(),
                        prior_pairs.as_deref(),
                    ));
                }
                out
            }
        })
    }
}

#[pymethods]
impl NativeEngine {
    #[new]
    #[pyo3(signature = (bundle_path, expected_sha256=None))]
    fn new(
        py: Python<'_>,
        bundle_path: PathBuf,
        expected_sha256: Option<String>,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| match expected_sha256.as_deref() {
                Some(sha) => LectEngine::open_verified(&bundle_path, sha),
                None => LectEngine::open(&bundle_path),
            })
            .map_err(PyValueError::new_err)?;
        let meta: Vec<PyLabelMeta> = inner
            .labels()
            .iter()
            .map(|lbl| PyLabelMeta::from_label(py, lbl))
            .collect();
        Ok(Self {
            inner,
            meta: Arc::new(meta),
        })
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
    fn labels(&self, py: Python<'_>) -> Vec<Py<PyString>> {
        self.meta.iter().map(|m| m.py_label.clone_ref(py)).collect()
    }

    #[getter]
    fn total_calls(&self) -> u64 {
        self.inner.total_calls()
    }

    #[getter]
    fn stage2_calls(&self) -> u64 {
        self.inner.stage2_calls()
    }

    /// Zero-overhead native `Detection` construction (zero Python string allocs, lazy `top_k`).
    #[pyo3(signature = (text, mode="auto", top_k=5, candidates=None, priors=None))]
    fn detect_obj(
        &self,
        text: &Bound<'_, PyString>,
        mode: &str,
        top_k: usize,
        candidates: Option<Vec<String>>,
        priors: Option<HashMap<String, f32>>,
    ) -> PyResult<Detection> {
        let m = self.check_mode(mode)?;
        let cand_idx = self.resolve_cands(candidates)?;
        let prior_pairs = self.resolve_priors(priors)?;
        let res = if let Ok(s) = text.to_str() {
            self.inner.detect_indexed(
                s,
                m,
                top_k,
                cand_idx.as_deref(),
                prior_pairs.as_deref(),
            )
        } else {
            let mut buf = Vec::new();
            push_py_str_lossy(text, &mut buf)?;
            let s = std::str::from_utf8(&buf).unwrap_or("");
            self.inner.detect_indexed(
                s,
                m,
                top_k,
                cand_idx.as_deref(),
                prior_pairs.as_deref(),
            )
        };
        Ok(Detection::from_indexed(Arc::clone(&self.meta), res))
    }

    /// Multi-core GIL-free batch detection returning native `list[Detection]` directly.
    #[pyo3(signature = (texts, mode="auto", top_k=5, candidates=None, priors=None))]
    fn detect_batch_obj<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        mode: &str,
        top_k: usize,
        candidates: Option<Vec<String>>,
        priors: Option<HashMap<String, f32>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let m = self.check_mode(mode)?;
        let cand_idx = self.resolve_cands(candidates)?;
        let prior_pairs = self.resolve_priors(priors)?;
        let (flat, offsets) = pack_py_texts(texts)?;
        let results = self.run_batch_indexed(py, flat, offsets, m, top_k, cand_idx, prior_pairs);
        let mut objs: Vec<Py<Detection>> = Vec::with_capacity(results.len());
        for r in results {
            objs.push(Py::new(py, Detection::from_indexed(Arc::clone(&self.meta), r))?);
        }
        PyList::new(py, objs)
    }

    /// Detect language for one string.
    /// Returns `(label, prob, is_reliable, used_stage2, top_k)`.
    #[pyo3(signature = (text, mode="auto", top_k=5, candidates=None, priors=None))]
    fn detect(
        &self,
        py: Python<'_>,
        text: &Bound<'_, PyString>,
        mode: &str,
        top_k: usize,
        candidates: Option<Vec<String>>,
        priors: Option<HashMap<String, f32>>,
    ) -> PyResult<PyDetectionTuple> {
        let m = self.check_mode(mode)?;
        let cand_idx = self.resolve_cands(candidates)?;
        let prior_pairs = self.resolve_priors(priors)?;
        let res = if let Ok(s) = text.to_str() {
            self.inner.detect_indexed(
                s,
                m,
                top_k,
                cand_idx.as_deref(),
                prior_pairs.as_deref(),
            )
        } else {
            let mut buf = Vec::new();
            push_py_str_lossy(text, &mut buf)?;
            let s = std::str::from_utf8(&buf).unwrap_or("");
            self.inner.detect_indexed(
                s,
                m,
                top_k,
                cand_idx.as_deref(),
                prior_pairs.as_deref(),
            )
        };
        Ok(self.indexed_to_tuple(py, res))
    }

    /// Fast batch detection releasing the Python GIL across all texts (parallelized with Rayon).
    #[pyo3(signature = (texts, mode="auto", top_k=5, candidates=None, priors=None))]
    fn detect_batch(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        mode: &str,
        top_k: usize,
        candidates: Option<Vec<String>>,
        priors: Option<HashMap<String, f32>>,
    ) -> PyResult<Vec<PyDetectionTuple>> {
        let m = self.check_mode(mode)?;
        let cand_idx = self.resolve_cands(candidates)?;
        let prior_pairs = self.resolve_priors(priors)?;
        let (flat, offsets) = pack_py_texts(texts)?;
        let results = self.run_batch_indexed(py, flat, offsets, m, top_k, cand_idx, prior_pairs);
        Ok(results
            .into_iter()
            .map(|r| self.indexed_to_tuple(py, r))
            .collect())
    }

    /// Segment a multilingual document into contiguous language spans in native Rust.
    #[pyo3(signature = (text, mode="auto", candidates=None, priors=None, min_segment_chars=12, switch_penalty=1.8))]
    #[allow(clippy::too_many_arguments)]
    fn detect_segments_obj(
        &self,
        py: Python<'_>,
        text: &Bound<'_, PyString>,
        mode: &str,
        candidates: Option<Vec<String>>,
        priors: Option<HashMap<String, f32>>,
        min_segment_chars: usize,
        switch_penalty: f32,
    ) -> PyResult<Vec<Segment>> {
        let m = self.check_mode(mode)?;
        let cand_idx = self.resolve_cands(candidates)?;
        let prior_pairs = self.resolve_priors(priors)?;
        let owned: String;
        let text_ref: &str = if let Ok(s) = text.to_str() {
            s
        } else {
            let mut buf = Vec::new();
            push_py_str_lossy(text, &mut buf)?;
            owned = String::from_utf8(buf).unwrap_or_default();
            &owned
        };
        let segs = if text_ref.len() > 2048 {
            let owned_copy = text_ref.to_owned();
            py.detach(|| {
                detect_segments_core(
                    &self.inner,
                    &owned_copy,
                    m,
                    cand_idx.as_deref(),
                    prior_pairs.as_deref(),
                    min_segment_chars,
                    switch_penalty,
                )
            })
        } else {
            detect_segments_core(
                &self.inner,
                text_ref,
                m,
                cand_idx.as_deref(),
                prior_pairs.as_deref(),
                min_segment_chars,
                switch_penalty,
            )
        };
        Ok(segs.into_iter().map(Segment::from_core_seg).collect())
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
    py.detach(|| {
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
    m.add_class::<Candidate>()?;
    m.add_class::<Detection>()?;
    m.add_class::<Segment>()?;
    m.add_class::<NativeEngine>()?;
    m.add_function(wrap_pyfunction!(casefold_py, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_homoglyphs_py, m)?)?;
    m.add_function(wrap_pyfunction!(extract_struct_batch_py, m)?)?;
    Ok(())
}
