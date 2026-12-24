//! Two-stage orthogonal cascade inference engine (`Stage-1 INT8 -> Stage-2 LayerNorm ByteCNN`).

use std::cell::RefCell;
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bundle::LectBundle;
use crate::casefold::is_py_whitespace;
use crate::features::{
    D_STRUCT, DEFAULT_MAX_HASHES, FeatureWorkspace, extract_hash_ids_into,
    extract_struct_features, extract_var_byte_ids_into, looks_like_clean_prose,
};
use crate::normalize::normalize_homoglyphs_into;
use crate::simd::softmax_f32_into;
use crate::stage1::{Stage1Spans, Stage1Workspace};
use crate::stage2::{Stage2Spans, Stage2Workspace};

#[derive(Default)]
struct ThreadWorkspace {
    homoglyph_buf: String,
    homoglyph_chars: Vec<char>,
    feat: FeatureWorkspace,
    s1: Stage1Workspace,
    s2: Stage2Workspace,
    logits1: Vec<f32>,
    logits2: Vec<f32>,
    logits_acc: Vec<f32>,
    probs: Vec<f32>,
    order_scratch: Vec<(usize, f32)>,
    cand_valid: Vec<usize>,
    cand_seen: Vec<u32>,
    cand_gen: u32,
    sub_logits: Vec<f32>,
    sub_probs: Vec<f32>,
}

impl ThreadWorkspace {
    fn shrink_if_oversized(&mut self) {
        const LIMIT: usize = 65_536;
        const TARGET: usize = 4_096;
        if self.homoglyph_buf.capacity() > LIMIT {
            self.homoglyph_buf.clear();
            self.homoglyph_buf.shrink_to(TARGET);
        }
        if self.homoglyph_chars.capacity() > LIMIT {
            self.homoglyph_chars.clear();
            self.homoglyph_chars.shrink_to(TARGET);
        }
        self.feat.shrink_if_oversized();
    }

    fn collect_unique_cands(&mut self, cands: &[usize], num_classes: usize) {
        self.cand_valid.clear();
        if self.cand_seen.len() < num_classes {
            self.cand_seen.resize(num_classes, 0);
        }
        self.cand_gen = self.cand_gen.wrapping_add(1);
        if self.cand_gen == 0 {
            self.cand_seen.fill(0);
            self.cand_gen = 1;
        }
        let gen_id = self.cand_gen;
        for &idx in cands {
            if idx < num_classes && self.cand_seen[idx] != gen_id {
                self.cand_seen[idx] = gen_id;
                self.cand_valid.push(idx);
            }
        }
    }
}

thread_local! {
    static TLS_WS: RefCell<ThreadWorkspace> = RefCell::new(ThreadWorkspace::default());
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum InferenceMode {
    /// Two-stage orthogonal cascade (Stage-1 early exit + Stage-2 refiner on hard/short/noisy inputs).
    #[default]
    Auto,
    /// Stage-1 only (~3.8-12 us P50, zero CNN overhead).
    Fast,
    /// Always run both Stage-1 and Stage-2 ensemble + noise head.
    Accurate,
    /// Stage-2 ByteCNN only (diagnostic / ablation mode).
    Stage2Only,
}

impl std::str::FromStr for InferenceMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" | "cascade" => Ok(Self::Auto),
            "fast" | "stage1" => Ok(Self::Fast),
            "accurate" | "ensemble" => Ok(Self::Accurate),
            "stage2" => Ok(Self::Stage2Only),
            other => Err(format!(
                "Invalid mode '{other}': expected 'auto', 'fast', 'accurate', or 'stage2'"
            )),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DetectionResult {
    pub label: String,
    pub prob: f32,
    pub is_reliable: bool,
    pub used_stage2: bool,
    pub top_k: Vec<(String, f32)>,
}

/// Zero-allocation detection result storing label indices (`u16`) inline for `k <= 8`.
#[derive(Debug, Clone)]
pub struct IndexedDetection {
    pub best_idx: u16,
    pub prob: f32,
    pub is_reliable: bool,
    pub used_stage2: bool,
    pub top_k_len: u8,
    pub top_k_inline: [(u16, f32); 8],
    pub top_k_extra: Option<Vec<(u16, f32)>>,
}

impl IndexedDetection {
    #[inline]
    pub fn top_k_slice(&self) -> &[(u16, f32)] {
        if let Some(ref v) = self.top_k_extra {
            v.as_slice()
        } else {
            &self.top_k_inline[..self.top_k_len as usize]
        }
    }
}

#[inline]
fn softmax_into(logits: &[f32], out: &mut Vec<f32>) {
    out.resize(logits.len(), 0.0f32);
    softmax_f32_into(logits, out);
}

/// Zero-allocation stack-insertion top-K selector (fast O(N) scan for k <= 8, zero heap allocs).
#[inline]
fn select_top_k(probs: &[f32], k: usize, out: &mut Vec<(usize, f32)>) {
    let n = probs.len();
    let k = k.max(1).min(n);
    out.clear();
    if k <= 8 {
        let mut buf = [(0usize, f32::NEG_INFINITY); 8];
        let mut min_v = f32::NEG_INFINITY;
        for (idx, &p) in probs.iter().enumerate() {
            if p > min_v {
                let mut pos = k - 1;
                while pos > 0 && p > buf[pos - 1].1 {
                    buf[pos] = buf[pos - 1];
                    pos -= 1;
                }
                buf[pos] = (idx, p);
                min_v = buf[k - 1].1;
            }
        }
        out.extend_from_slice(&buf[..k]);
        return;
    }
    out.extend(probs.iter().copied().enumerate());
    if k < n {
        out.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        out.truncate(k);
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
}

/// Documents longer than this threshold (in Unicode scalar values) are evaluated via O(1)
/// multi-window sampling (`160` chars/window: 3 windows for `< 2.4 KB`, 5 windows for `>= 2.4 KB`)
/// so all 5 Stage-1 n-gram granularities fit inside `DEFAULT_MAX_HASHES = 384`, structural features
/// (`st[37]`, `st[41..42]`) remain inside the model's calibrated training distribution, and runtime
/// stays O(1) even on multi-megabyte documents.
const LONG_DOC_TRIGGER_CHARS: usize = 600;
const LONG_DOC_WINDOW_CHARS: usize = 160;

/// Fast O(1)-early-exit check matching whether `normalize_homoglyphs_into(text)` would be all
/// Python whitespace, without allocating or scanning entire megabyte inputs.
#[inline]
fn is_effectively_blank(text: &str) -> bool {
    text.chars()
        .all(|c| is_py_whitespace(c) || matches!(c as u32, 0x00AD | 0x200B | 0x2060 | 0xFEFF))
}

#[inline]
fn slice_forward_window(text: &str, approx_byte: usize, max_chars: usize) -> &str {
    let len = text.len();
    if len == 0 {
        return "";
    }
    let mut start = approx_byte.min(len);
    while start < len && !text.is_char_boundary(start) {
        start += 1;
    }
    if start >= len {
        return "";
    }
    // If landing mid-word inside a document, nudge forward to the next word boundary (within 32 bytes)
    // so we don't feed a chopped leading word fragment into n-gram hashing.
    if start > 0 {
        let tail = &text[start..];
        let mut scan_limit = tail.len().min(32);
        while scan_limit > 0 && !tail.is_char_boundary(scan_limit) {
            scan_limit -= 1;
        }
        let prefix = &tail[..scan_limit];
        if let Some((ws_off, ws_ch)) = prefix.char_indices().find(|&(_, c)| is_py_whitespace(c)) {
            let mut next_start = start + ws_off + ws_ch.len_utf8();
            while next_start < len {
                let Some(ch) = text[next_start..].chars().next() else {
                    break;
                };
                if !is_py_whitespace(ch) {
                    break;
                }
                next_start += ch.len_utf8();
            }
            if next_start < len {
                start = next_start;
            }
        }
    }
    let mut end = start;
    for (cnt, (off, ch)) in text[start..].char_indices().enumerate() {
        if cnt >= max_chars {
            break;
        }
        end = start + off + ch.len_utf8();
    }
    &text[start..end]
}

#[inline]
fn slice_tail_window(text: &str, max_chars: usize) -> &str {
    let mut start = text.len();
    for (cnt, (off, _)) in text.char_indices().rev().enumerate() {
        start = off;
        if cnt + 1 >= max_chars {
            break;
        }
    }
    &text[start..]
}

#[inline]
fn sample_long_windows(text: &str) -> ([&str; 5], usize) {
    let n = text.len();
    if n >= 2_400 {
        (
            [
                slice_forward_window(text, n / 10, LONG_DOC_WINDOW_CHARS),
                slice_forward_window(text, (n * 3) / 10, LONG_DOC_WINDOW_CHARS),
                slice_forward_window(text, n / 2, LONG_DOC_WINDOW_CHARS),
                slice_forward_window(text, (n * 7) / 10, LONG_DOC_WINDOW_CHARS),
                slice_forward_window(text, (n * 85) / 100, LONG_DOC_WINDOW_CHARS),
            ],
            5,
        )
    } else {
        (
            [
                slice_forward_window(text, 0, LONG_DOC_WINDOW_CHARS),
                slice_forward_window(text, n / 2, LONG_DOC_WINDOW_CHARS),
                slice_tail_window(text, LONG_DOC_WINDOW_CHARS),
                "",
                "",
            ],
            3,
        )
    }
}

pub struct LectEngine {
    bundle: LectBundle,
    s1: Stage1Spans,
    s2: Option<Stage2Spans>,
    zxx_idx: Option<usize>,
    und_idx: Option<usize>,
    label_to_idx: HashMap<String, usize>,
    total_calls: AtomicU64,
    stage2_calls: AtomicU64,
}

impl LectEngine {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self, String> {
        let bundle = LectBundle::open(path)?;
        Self::from_bundle(bundle)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_verified(path: &Path, expected_sha256: &str) -> Result<Self, String> {
        let bundle = LectBundle::open_verified(path, expected_sha256)?;
        Self::from_bundle(bundle)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let bundle = LectBundle::from_bytes(bytes)?;
        Self::from_bundle(bundle)
    }

    pub fn from_bytes_verified(bytes: &[u8], expected_sha256: &str) -> Result<Self, String> {
        let bundle = LectBundle::from_bytes_verified(bytes, expected_sha256)?;
        Self::from_bundle(bundle)
    }

    fn from_bundle(bundle: LectBundle) -> Result<Self, String> {
        let s1 = Stage1Spans::resolve(&bundle)?;
        let s2 = Stage2Spans::resolve(&bundle)?;

        let mut label_to_idx = HashMap::with_capacity(bundle.header.labels.len());
        for (i, lbl) in bundle.header.labels.iter().enumerate() {
            label_to_idx.insert(lbl.clone(), i);
        }
        let zxx_idx = label_to_idx.get("zxx_Zxxx").copied();
        let und_idx = label_to_idx.get("und_Zyyy").copied();
        Ok(Self {
            bundle,
            s1,
            s2,
            zxx_idx,
            und_idx,
            label_to_idx,
            total_calls: AtomicU64::new(0),
            stage2_calls: AtomicU64::new(0),
        })
    }

    pub fn labels(&self) -> &[String] {
        &self.bundle.header.labels
    }

    pub fn model_name(&self) -> &str {
        &self.bundle.header.model_name
    }

    pub fn has_stage2(&self) -> bool {
        self.bundle.header.has_stage2
    }

    pub fn total_calls(&self) -> u64 {
        self.total_calls.load(Ordering::Relaxed)
    }

    pub fn stage2_calls(&self) -> u64 {
        self.stage2_calls.load(Ordering::Relaxed)
    }

    fn fuse_noise_inplace(&self, probs: &mut [f32], noise_prob: f32, noise_alpha: f32) {
        if noise_alpha <= 0.0 {
            return;
        }
        let (Some(zxx_i), Some(und_i)) = (self.zxx_idx, self.und_idx) else {
            return;
        };
        let p_n = noise_prob.clamp(0.0, 0.9999);
        let cls_noise = probs[zxx_i] + probs[und_i];
        let fused_noise = (1.0 - noise_alpha) * cls_noise + noise_alpha * p_n;
        let non_noise_mass = (1.0 - cls_noise).max(1e-7);
        let orig_zxx_share = if cls_noise > 1e-6 {
            probs[zxx_i] / cls_noise
        } else {
            0.85
        };
        let scale_lang = (1.0 - fused_noise) / non_noise_mass;
        for p in probs.iter_mut() {
            *p *= scale_lang;
        }
        probs[zxx_i] = fused_noise * orig_zxx_share;
        probs[und_i] = fused_noise * (1.0 - orig_zxx_share);
    }

    /// Core routing returning `(rel_thresh, noise_prob, used_stage2, probs_ready)` inside thread workspace.
    fn compute_routed_single(
        &self,
        text: &str,
        mode: InferenceMode,
        ws: &mut ThreadWorkspace,
    ) -> (f32, Option<f32>, bool, bool) {
        let h = &self.bundle.header;

        let clean_text =
            normalize_homoglyphs_into(text, &mut ws.homoglyph_buf, &mut ws.homoglyph_chars);
        let (st_feats, char_len) = extract_struct_features(clean_text, &mut ws.feat);

        // Stage2-only diagnostic mode
        if mode == InferenceMode::Stage2Only {
            if let Some(s2) = &self.s2 {
                self.stage2_calls.fetch_add(1, Ordering::Relaxed);
                extract_var_byte_ids_into(clean_text, s2.max_bytes, &mut ws.feat);
                let np =
                    s2.forward(&self.bundle, &ws.feat.byte_ids, &st_feats, &mut ws.s2, &mut ws.logits1);
                let rel_th = h
                    .stage2
                    .as_ref()
                    .map(|m| m.rel_thresh)
                    .unwrap_or(h.stage1.rel_thresh);
                return (rel_th, np, true, false);
            }
        }

        // Always compute Stage-1 first
        extract_hash_ids_into(clean_text, self.s1.num_buckets, DEFAULT_MAX_HASHES, &mut ws.feat);
        self.s1.forward(&self.bundle, &ws.feat.hash_ids, &st_feats, &mut ws.s1, &mut ws.logits1);

        if mode == InferenceMode::Fast || self.s2.is_none() {
            return (h.stage1.rel_thresh, None, false, false);
        }

        let s2 = self.s2.as_ref().unwrap();
        let casc = &h.cascade;

        if mode == InferenceMode::Auto {
            // Check fast early-exit conditions before running Stage-2
            if char_len >= casc.min_len && looks_like_clean_prose(&st_feats) {
                softmax_into(&ws.logits1, &mut ws.probs);
                let mut best_i = 0usize;
                let mut p1 = -1.0f32;
                let mut p2 = -1.0f32;
                for (i, &p) in ws.probs.iter().enumerate() {
                    if p > p1 {
                        p2 = p1;
                        p1 = p;
                        best_i = i;
                    } else if p > p2 {
                        p2 = p;
                    }
                }
                let is_special = Some(best_i) == self.zxx_idx || Some(best_i) == self.und_idx;
                if p1 >= casc.tau && (p1 - p2) >= casc.margin && !is_special {
                    return (h.stage1.rel_thresh, None, false, true);
                }
            }
        }

        // Invoke Stage-2 LayerNorm ByteCNN
        self.stage2_calls.fetch_add(1, Ordering::Relaxed);
        extract_var_byte_ids_into(clean_text, s2.max_bytes, &mut ws.feat);
        let noise_p = s2.forward(&self.bundle, &ws.feat.byte_ids, &st_feats, &mut ws.s2, &mut ws.logits2);
        let w1 = casc.s1_weight;
        let w2 = 1.0 - w1;
        for (l1, &l2) in ws.logits1.iter_mut().zip(ws.logits2.iter()) {
            *l1 = w1 * (*l1) + w2 * l2;
        }
        let rel_th = h.stage2.as_ref().map(|m| m.rel_thresh).unwrap_or(h.stage1.rel_thresh);
        (rel_th, noise_p, true, false)
    }

    fn compute_routed_long(
        &self,
        text: &str,
        mode: InferenceMode,
        ws: &mut ThreadWorkspace,
    ) -> Option<(f32, Option<f32>, bool, bool)> {
        let h = &self.bundle.header;
        let n_classes = h.num_classes;
        let (windows, n_slots) = sample_long_windows(text);
        let mid_slot = n_slots / 2;

        ws.logits_acc.clear();
        ws.logits_acc.resize(n_classes, 0.0f32);
        let mut n_valid = 0usize;
        let mut n_clean_prose = 0usize;
        let mut rep_win_idx = 0usize;
        let mut rep_prose_idx: Option<usize> = None;

        for (wi, &win) in windows[..n_slots].iter().enumerate() {
            if is_effectively_blank(win) {
                continue;
            }
            let clean_w =
                normalize_homoglyphs_into(win, &mut ws.homoglyph_buf, &mut ws.homoglyph_chars);
            let (st_feats, _) = extract_struct_features(clean_w, &mut ws.feat);
            let is_clean = looks_like_clean_prose(&st_feats);
            if is_clean {
                n_clean_prose += 1;
                if rep_prose_idx.is_none() || wi == mid_slot {
                    rep_prose_idx = Some(wi);
                }
            }
            extract_hash_ids_into(clean_w, self.s1.num_buckets, DEFAULT_MAX_HASHES, &mut ws.feat);
            self.s1
                .forward(&self.bundle, &ws.feat.hash_ids, &st_feats, &mut ws.s1, &mut ws.logits1);
            for (acc, &l) in ws.logits_acc.iter_mut().zip(ws.logits1.iter()) {
                *acc += l;
            }
            if n_valid == 0 || wi == mid_slot {
                rep_win_idx = wi;
            }
            n_valid += 1;
        }

        if n_valid == 0 {
            return None;
        }

        let inv = 1.0f32 / (n_valid as f32);
        ws.logits1.resize(n_classes, 0.0f32);
        for (dst, &sum) in ws.logits1.iter_mut().zip(ws.logits_acc.iter()) {
            *dst = sum * inv;
        }

        if mode == InferenceMode::Fast || self.s2.is_none() {
            return Some((h.stage1.rel_thresh, None, false, false));
        }

        let s2 = self.s2.as_ref().unwrap();
        let casc = &h.cascade;
        let all_clean_prose = n_clean_prose == n_valid;

        if mode == InferenceMode::Auto && all_clean_prose {
            softmax_into(&ws.logits1, &mut ws.probs);
            let mut best_i = 0usize;
            let mut p1 = -1.0f32;
            let mut p2 = -1.0f32;
            for (i, &p) in ws.probs.iter().enumerate() {
                if p > p1 {
                    p2 = p1;
                    p1 = p;
                    best_i = i;
                } else if p > p2 {
                    p2 = p;
                }
            }
            let is_special = Some(best_i) == self.zxx_idx || Some(best_i) == self.und_idx;
            if p1 >= casc.tau && (p1 - p2) >= casc.margin && !is_special {
                return Some((h.stage1.rel_thresh, None, false, true));
            }
        }

        // Run Stage-2 once on the representative in-distribution window: if a majority of windows
        // are clean prose, prefer a prose window so embedded Markdown tables/URLs don't hijack
        // Stage-2; otherwise inspect the middle body window so pure code/logs are cleanly rejected.
        let s2_win_idx = if n_clean_prose * 2 >= n_valid {
            rep_prose_idx.unwrap_or(rep_win_idx)
        } else {
            rep_win_idx
        };
        self.stage2_calls.fetch_add(1, Ordering::Relaxed);
        let rep_clean = normalize_homoglyphs_into(
            windows[s2_win_idx],
            &mut ws.homoglyph_buf,
            &mut ws.homoglyph_chars,
        );
        let (st_feats, _) = extract_struct_features(rep_clean, &mut ws.feat);
        extract_var_byte_ids_into(rep_clean, s2.max_bytes, &mut ws.feat);
        let noise_p = s2.forward(&self.bundle, &ws.feat.byte_ids, &st_feats, &mut ws.s2, &mut ws.logits2);
        let w1 = casc.s1_weight;
        let w2 = 1.0 - w1;
        for (l1, &l2) in ws.logits1.iter_mut().zip(ws.logits2.iter()) {
            *l1 = w1 * (*l1) + w2 * l2;
        }
        let rel_th = h
            .stage2
            .as_ref()
            .map(|m| m.rel_thresh)
            .unwrap_or(h.stage1.rel_thresh);
        Some((rel_th, noise_p, true, false))
    }

    fn compute_routed(
        &self,
        text: &str,
        mode: InferenceMode,
        ws: &mut ThreadWorkspace,
    ) -> (f32, Option<f32>, bool, bool) {
        self.total_calls.fetch_add(1, Ordering::Relaxed);
        if mode != InferenceMode::Stage2Only
            && text.len() > LONG_DOC_TRIGGER_CHARS
            && text.chars().nth(LONG_DOC_TRIGGER_CHARS).is_some()
        {
            if let Some(res) = self.compute_routed_long(text, mode, ws) {
                return res;
            }
            return self.compute_routed_single(text.trim(), mode, ws);
        }
        self.compute_routed_single(text, mode, ws)
    }

    #[inline]
    fn pack_indexed(
        pairs: &[(usize, f32)],
        top_k: usize,
        rel_th: f32,
        used_stage2: bool,
        force_unreliable: bool,
        zxx_idx: Option<usize>,
        und_idx: Option<usize>,
    ) -> IndexedDetection {
        let k = top_k.max(1).min(pairs.len());
        let (best_idx, best_p) = pairs[0];
        let mut inline = [(0u16, 0.0f32); 8];
        let extra = if k <= 8 {
            for (slot, &(idx, p)) in inline.iter_mut().zip(pairs[..k].iter()) {
                *slot = (idx as u16, p);
            }
            None
        } else {
            Some(pairs[..k].iter().map(|&(idx, p)| (idx as u16, p)).collect())
        };
        let is_special = Some(best_idx) == zxx_idx || Some(best_idx) == und_idx;
        IndexedDetection {
            best_idx: best_idx as u16,
            prob: best_p,
            is_reliable: !force_unreliable && !is_special && best_p >= rel_th,
            used_stage2,
            top_k_len: k.min(8) as u8,
            top_k_inline: inline,
            top_k_extra: extra,
        }
    }

    /// Zero-allocation indexed detection returning `u16` class indices (zero `String`/`Vec` allocs for `top_k <= 8`).
    pub fn detect_indexed(
        &self,
        text: &str,
        mode: InferenceMode,
        top_k: usize,
        candidates: Option<&[usize]>,
        priors: Option<&[(usize, f32)]>,
    ) -> IndexedDetection {
        let n_classes = self.bundle.header.num_classes;
        let result = TLS_WS.with(|cell| {
            let mut guard = cell.borrow_mut();
            let ws = &mut *guard;

            // Fast O(1)-early-exit abstention on empty / whitespace-only / zero-width-only strings
            // so zero-evidence inputs never fall through to Stage-1 bucket-0 bias predictions.
            if is_effectively_blank(text) {
                self.total_calls.fetch_add(1, Ordering::Relaxed);
                let fallback_idx = self.und_idx.or(self.zxx_idx).unwrap_or(0);
                if let Some(cands) = candidates {
                    ws.collect_unique_cands(cands, n_classes);
                    if ws.cand_valid.is_empty() {
                        ws.order_scratch.clear();
                        ws.order_scratch.push((fallback_idx, 0.0f32));
                        return Self::pack_indexed(
                            &ws.order_scratch,
                            top_k,
                            1.0,
                            false,
                            true,
                            self.zxx_idx,
                            self.und_idx,
                        );
                    }
                    if let Some(sp_idx) = self
                        .und_idx
                        .filter(|i| ws.cand_valid.contains(i))
                        .or_else(|| self.zxx_idx.filter(|i| ws.cand_valid.contains(i)))
                    {
                        ws.order_scratch.clear();
                        ws.order_scratch.push((sp_idx, 1.0f32));
                        return Self::pack_indexed(
                            &ws.order_scratch,
                            top_k,
                            1.0,
                            false,
                            true,
                            self.zxx_idx,
                            self.und_idx,
                        );
                    }
                    let u = 1.0f32 / (ws.cand_valid.len() as f32);
                    ws.order_scratch.clear();
                    for &idx in &ws.cand_valid {
                        ws.order_scratch.push((idx, u));
                    }
                    return Self::pack_indexed(
                        &ws.order_scratch,
                        top_k,
                        1.0,
                        false,
                        true,
                        self.zxx_idx,
                        self.und_idx,
                    );
                }
                ws.order_scratch.clear();
                ws.order_scratch.push((fallback_idx, 1.0f32));
                return Self::pack_indexed(
                    &ws.order_scratch,
                    top_k,
                    1.0,
                    false,
                    true,
                    self.zxx_idx,
                    self.und_idx,
                );
            }

            let (rel_th, noise_p, used_s2, mut probs_ready) = self.compute_routed(text, mode, ws);

            // Optional log-prior shift (Bayes caller prior); ignore any non-finite shifts.
            if let Some(pr_list) = priors {
                for &(idx, log_p) in pr_list {
                    if idx < ws.logits1.len() && log_p.is_finite() {
                        ws.logits1[idx] += log_p;
                    }
                }
                probs_ready = false;
            }

            // Optional candidate subset filtering (deduplicated, never fail-open to full 122 classes)
            if let Some(cands) = candidates {
                ws.collect_unique_cands(cands, ws.logits1.len());
                if ws.cand_valid.is_empty() {
                    let fallback_idx = self.und_idx.or(self.zxx_idx).unwrap_or(0);
                    ws.order_scratch.clear();
                    ws.order_scratch.push((fallback_idx, 0.0f32));
                    return Self::pack_indexed(
                        &ws.order_scratch,
                        top_k,
                        rel_th,
                        used_s2,
                        true,
                        self.zxx_idx,
                        self.und_idx,
                    );
                }

                let has_special_cand = ws
                    .cand_valid
                    .iter()
                    .any(|&i| Some(i) == self.zxx_idx || Some(i) == self.und_idx);

                ws.order_scratch.clear();
                if let (Some(np), true) = (noise_p, has_special_cand) {
                    if !probs_ready {
                        softmax_into(&ws.logits1, &mut ws.probs);
                    }
                    // Stage2Only diagnostic mode has no Stage-1 logits; use a balanced 0.50 blend.
                    let na = if mode == InferenceMode::Stage2Only {
                        0.50
                    } else {
                        self.bundle.header.cascade.noise_alpha
                    };
                    self.fuse_noise_inplace(&mut ws.probs, np, na);
                    let mut sum = 0.0f32;
                    for &idx in &ws.cand_valid {
                        sum += ws.probs[idx];
                    }
                    if sum > 0.0 && sum.is_finite() {
                        let inv = 1.0f32 / sum;
                        for &idx in &ws.cand_valid {
                            ws.order_scratch.push((idx, ws.probs[idx] * inv));
                        }
                    } else {
                        let u = 1.0f32 / (ws.cand_valid.len() as f32);
                        for &idx in &ws.cand_valid {
                            ws.order_scratch.push((idx, u));
                        }
                    }
                } else {
                    ws.sub_logits.clear();
                    for &idx in &ws.cand_valid {
                        ws.sub_logits.push(ws.logits1[idx]);
                    }
                    softmax_into(&ws.sub_logits, &mut ws.sub_probs);
                    ws.order_scratch
                        .extend(ws.cand_valid.iter().copied().zip(ws.sub_probs.iter().copied()));
                }

                ws.order_scratch.sort_by(|a, b| b.1.total_cmp(&a.1));
                return Self::pack_indexed(
                    &ws.order_scratch,
                    top_k,
                    rel_th,
                    used_s2,
                    false,
                    self.zxx_idx,
                    self.und_idx,
                );
            }

            // Full 122-class softmax (reuses ws.probs when Auto early-exit already computed it!)
            if !probs_ready {
                softmax_into(&ws.logits1, &mut ws.probs);
            }
            if let Some(np) = noise_p {
                // Stage2Only diagnostic mode has no Stage-1 logits; use a balanced 0.50 blend.
                let na = if mode == InferenceMode::Stage2Only {
                    0.50
                } else {
                    self.bundle.header.cascade.noise_alpha
                };
                self.fuse_noise_inplace(&mut ws.probs, np, na);
            }

            let n = ws.probs.len();
            let k = top_k.max(1).min(n);
            let mut inline = [(0u16, 0.0f32); 8];
            let (best_idx, best_p, extra) = if k <= 8 {
                let mut buf = [(0usize, f32::NEG_INFINITY); 8];
                let mut min_v = f32::NEG_INFINITY;
                for (idx, &p) in ws.probs.iter().enumerate() {
                    if p > min_v {
                        let mut pos = k - 1;
                        while pos > 0 && p > buf[pos - 1].1 {
                            buf[pos] = buf[pos - 1];
                            pos -= 1;
                        }
                        buf[pos] = (idx, p);
                        min_v = buf[k - 1].1;
                    }
                }
                for i in 0..k {
                    inline[i] = (buf[i].0 as u16, buf[i].1);
                }
                (buf[0].0, buf[0].1, None)
            } else {
                select_top_k(&ws.probs, k, &mut ws.order_scratch);
                let (bi, bp) = ws.order_scratch[0];
                let v: Vec<(u16, f32)> = ws
                    .order_scratch
                    .iter()
                    .map(|&(idx, p)| (idx as u16, p))
                    .collect();
                (bi, bp, Some(v))
            };

            let is_special = Some(best_idx) == self.zxx_idx || Some(best_idx) == self.und_idx;
            IndexedDetection {
                best_idx: best_idx as u16,
                prob: best_p,
                is_reliable: !is_special && best_p >= rel_th,
                used_stage2: used_s2,
                top_k_len: k.min(8) as u8,
                top_k_inline: inline,
                top_k_extra: extra,
            }
        });

        if text.len() > 16_384 {
            TLS_WS.with(|cell| {
                cell.borrow_mut().shrink_if_oversized();
            });
        }
        result
    }

    #[allow(dead_code)]
    pub fn detect(
        &self,
        text: &str,
        mode: InferenceMode,
        top_k: usize,
        candidates: Option<&[usize]>,
        priors: Option<&[(usize, f32)]>,
    ) -> DetectionResult {
        let idx_res = self.detect_indexed(text, mode, top_k, candidates, priors);
        let labels = &self.bundle.header.labels;
        let top = idx_res
            .top_k_slice()
            .iter()
            .map(|&(idx, p)| (labels[idx as usize].clone(), p))
            .collect();
        DetectionResult {
            label: labels[idx_res.best_idx as usize].clone(),
            prob: idx_res.prob,
            is_reliable: idx_res.is_reliable,
            used_stage2: idx_res.used_stage2,
            top_k: top,
        }
    }

    pub fn label_index(&self, label: &str) -> Option<usize> {
        self.label_to_idx.get(label).copied()
    }

    /// Diagnostic hook for strict Python-vs-Rust unit tests.
    pub fn debug_features(&self, text: &str) -> (Vec<u32>, [f32; D_STRUCT], Vec<u16>) {
        TLS_WS.with(|cell| {
            let mut guard = cell.borrow_mut();
            let ws = &mut *guard;
            let h = &self.bundle.header;
            let clean_text =
                normalize_homoglyphs_into(text, &mut ws.homoglyph_buf, &mut ws.homoglyph_chars);
            extract_hash_ids_into(clean_text, h.stage1.num_buckets, DEFAULT_MAX_HASHES, &mut ws.feat);
            let (st, _) = extract_struct_features(clean_text, &mut ws.feat);
            let max_b = h.stage2.as_ref().map(|m| m.max_bytes).unwrap_or(192);
            extract_var_byte_ids_into(clean_text, max_b, &mut ws.feat);
            (ws.feat.hash_ids.clone(), st, ws.feat.byte_ids.clone())
        })
    }

    /// Diagnostic hook returning raw temperature-scaled `(s1_logits, s2_logits_opt, noise_prob_opt)`.
    pub fn debug_logits(&self, text: &str) -> (Vec<f32>, Option<Vec<f32>>, Option<f32>) {
        TLS_WS.with(|cell| {
            let mut guard = cell.borrow_mut();
            let ws = &mut *guard;
            let clean_text =
                normalize_homoglyphs_into(text, &mut ws.homoglyph_buf, &mut ws.homoglyph_chars);
            let (st_feats, _) = extract_struct_features(clean_text, &mut ws.feat);
            extract_hash_ids_into(clean_text, self.s1.num_buckets, DEFAULT_MAX_HASHES, &mut ws.feat);
            self.s1.forward(&self.bundle, &ws.feat.hash_ids, &st_feats, &mut ws.s1, &mut ws.logits1);
            let l1 = ws.logits1.clone();
            if let Some(s2) = &self.s2 {
                extract_var_byte_ids_into(clean_text, s2.max_bytes, &mut ws.feat);
                let np = s2.forward(&self.bundle, &ws.feat.byte_ids, &st_feats, &mut ws.s2, &mut ws.logits2);
                return (l1, Some(ws.logits2.clone()), np);
            }
            (l1, None, None)
        })
    }
}
