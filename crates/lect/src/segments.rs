//! Native multi-language span segmentation (`detect_segments`) with script-aware chunking
//! and Viterbi dynamic programming smoothing.

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use crate::casefold::is_py_whitespace;
use crate::engine::{IndexedDetection, InferenceMode, LectEngine};
use crate::labels::{is_noise_label, is_romanized_label, iso639_3_to_1, split_label};

/// A detected contiguous language span inside a document.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// Start character offset (Unicode scalar value index, matching Python `str` slicing).
    pub start: usize,
    /// Exclusive end character offset (Unicode scalar value index, matching Python `str` slicing).
    pub end: usize,
    /// Start UTF-8 byte offset inside the input `&str`.
    pub byte_start: usize,
    /// Exclusive end UTF-8 byte offset inside the input `&str`.
    pub byte_end: usize,
    /// Substring covered by this segment (`&input[byte_start..byte_end]`).
    pub text: String,
    /// Canonical `lang_Script` label (e.g. `"eng_Latn"`, `"zho_Hans"`, `"zxx_Zxxx"`).
    pub label: String,
    /// Three-letter ISO 639-3 language code.
    pub language: String,
    /// Four-letter ISO 15924 script code.
    pub script: String,
    /// Two-letter ISO 639-1 code when one exists.
    pub iso639_1: Option<&'static str>,
    /// Calibrated confidence score in `[0.0, 1.0]`.
    pub prob: f32,
    /// Whether the prediction passes the reliability threshold and is not noise.
    pub is_reliable: bool,
    /// Whether the label is an informal keyboard romanization class.
    pub is_romanized: bool,
    /// Whether the label is a non-linguistic or undetermined abstention class.
    pub is_noise: bool,
}

/// Optional parameters controlling [`crate::Detector::detect_segments_with`].
#[derive(Debug, Clone)]
pub struct SegmentOptions<'a> {
    /// Inference routing mode per chunk (defaults to [`InferenceMode::Auto`]).
    pub mode: InferenceMode,
    /// Optional closed candidate set (codes, canonical labels, or aliases).
    pub candidates: Option<&'a [&'a str]>,
    /// Optional Bayesian prior weights (`(key, positive_weight)` pairs).
    pub priors: Option<&'a [(&'a str, f32)]>,
    /// Minimum character length for same-script fragments before merging with adjacent chunks
    /// (defaults to `12`; CJK/Hangul scripts automatically apply a lower floor of `4` chars).
    pub min_segment_chars: usize,
    /// Viterbi log-likelihood penalty for switching between two same-script languages
    /// (defaults to `1.8`; cross-script transitions apply `0.25 * switch_penalty`).
    pub switch_penalty: f32,
}

impl Default for SegmentOptions<'_> {
    fn default() -> Self {
        Self {
            mode: InferenceMode::Auto,
            candidates: None,
            priors: None,
            min_segment_chars: 12,
            switch_penalty: 1.8,
        }
    }
}

impl<'a> SegmentOptions<'a> {
    /// Set the inference routing mode.
    pub fn with_mode(mut self, mode: InferenceMode) -> Self {
        self.mode = mode;
        self
    }

    /// Restrict segment classification to the given candidate codes or aliases.
    pub fn with_candidates(mut self, candidates: &'a [&'a str]) -> Self {
        self.candidates = Some(candidates);
        self
    }

    /// Apply Bayesian caller prior weights.
    pub fn with_priors(mut self, priors: &'a [(&'a str, f32)]) -> Self {
        self.priors = Some(priors);
        self
    }

    /// Set the minimum character length for same-script sentence fragments.
    pub fn with_min_segment_chars(mut self, min_chars: usize) -> Self {
        self.min_segment_chars = min_chars.max(1);
        self
    }

    /// Set the Viterbi language-switch penalty (non-negative).
    pub fn with_switch_penalty(mut self, penalty: f32) -> Self {
        self.switch_penalty = if penalty.is_finite() {
            penalty.max(0.0)
        } else {
            1.8
        };
        self
    }
}

/// Macro-script bucket for segmentation. Han + Hiragana + Katakana share one bucket (`2`) so
/// Japanese kanji+kana sentences are never split mid-phrase.
#[inline]
fn macro_script(c: char) -> u8 {
    let cp = c as u32;
    if cp < 128 {
        if (65..=90).contains(&cp) || (97..=122).contains(&cp) {
            return 1; // Latin
        }
        return 0; // Neutral (digits, whitespace, ASCII punct)
    }
    if (0x00C0..=0x024F).contains(&cp) || (0x1E00..=0x1EFF).contains(&cp) {
        return 1; // Extended Latin
    }
    if (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
    {
        return 2; // CJK / Japanese (Han + Hira + Kata)
    }
    if (0xAC00..=0xD7AF).contains(&cp)
        || (0x1100..=0x11FF).contains(&cp)
        || (0x3130..=0x318F).contains(&cp)
    {
        return 3; // Hangul
    }
    if (0x0400..=0x052F).contains(&cp) {
        return 4; // Cyrillic
    }
    if (0x0600..=0x06FF).contains(&cp)
        || (0x0750..=0x077F).contains(&cp)
        || (0x08A0..=0x08FF).contains(&cp)
        || (0xFB50..=0xFEFF).contains(&cp)
    {
        return 5; // Arabic
    }
    if (0x0900..=0x097F).contains(&cp) {
        return 6; // Devanagari
    }
    if (0x0980..=0x09FF).contains(&cp) {
        return 7; // Bengali
    }
    if (0x0B80..=0x0BFF).contains(&cp) {
        return 8; // Tamil
    }
    if (0x0C00..=0x0C7F).contains(&cp) {
        return 9; // Telugu
    }
    if (0x0E00..=0x0E7F).contains(&cp) {
        return 10; // Thai
    }
    if (0x0370..=0x03FF).contains(&cp) || (0x1F00..=0x1FFF).contains(&cp) {
        return 11; // Greek
    }
    if (0x0590..=0x05FF).contains(&cp) {
        return 12; // Hebrew
    }
    if (0x0530..=0x058F).contains(&cp) {
        return 13; // Armenian
    }
    if (0x10A0..=0x10FF).contains(&cp) || (0x1C90..=0x1CBF).contains(&cp) {
        return 14; // Georgian
    }
    if (0x1200..=0x137F).contains(&cp) {
        return 15; // Ethiopic
    }
    if (0x1780..=0x17FF).contains(&cp) {
        return 16; // Khmer
    }
    if (0x0E80..=0x0EFF).contains(&cp) {
        return 17; // Lao
    }
    if (0x1000..=0x109F).contains(&cp) {
        return 18; // Myanmar
    }
    if (0x0D80..=0x0DFF).contains(&cp) {
        return 19; // Sinhala
    }
    if (0x0A80..=0x0AFF).contains(&cp) {
        return 20; // Gujarati
    }
    if (0x0A00..=0x0A7F).contains(&cp) {
        return 21; // Gurmukhi
    }
    if (0x0C80..=0x0CFF).contains(&cp) {
        return 22; // Kannada
    }
    if (0x0D00..=0x0D7F).contains(&cp) {
        return 23; // Malayalam
    }
    if (0x0B00..=0x0B7F).contains(&cp) {
        return 24; // Oriya
    }
    0
}

#[inline]
fn is_spaceless_script(s: u8) -> bool {
    matches!(s, 2 | 3 | 10 | 16 | 17 | 18) // CJK, Hangul, Thai, Khmer, Lao, Myanmar
}

#[inline]
fn is_compact_script(s: u8) -> bool {
    matches!(s, 2 | 3) // CJK, Hangul carry dense word-level info per glyph
}

#[inline]
fn is_sentence_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '؛' | '।')
}

#[derive(Debug, Clone, Copy)]
struct RawChunk {
    byte_start: usize,
    byte_end: usize,
    char_start: usize,
    char_end: usize,
    script: u8,
    after_newline: bool,
}

impl RawChunk {
    #[inline]
    fn char_len(&self) -> usize {
        self.char_end.saturating_sub(self.char_start)
    }

    #[inline]
    fn min_chars_for(&self, base_min: usize) -> usize {
        if is_compact_script(self.script) {
            base_min.min(4)
        } else {
            base_min
        }
    }
}

/// Trim leading/trailing Python whitespace from a chunk range without losing exact byte/char indices.
fn trim_chunk(
    text: &str,
    byte_start: usize,
    byte_end: usize,
    char_start: usize,
    char_end: usize,
    after_newline: bool,
) -> Option<RawChunk> {
    if byte_start >= byte_end {
        return None;
    }
    let slice = &text[byte_start..byte_end];
    let mut lead_b = 0usize;
    let mut lead_c = 0usize;
    for (off, ch) in slice.char_indices() {
        if !is_py_whitespace(ch) {
            lead_b = off;
            break;
        }
        lead_b = off + ch.len_utf8();
        lead_c += 1;
    }
    if lead_b >= slice.len() {
        return None;
    }

    let mut trail_b = slice.len();
    let mut trail_c = 0usize;
    for (off, ch) in slice[lead_b..].char_indices().rev() {
        if !is_py_whitespace(ch) {
            trail_b = lead_b + off + ch.len_utf8();
            break;
        }
        trail_b = lead_b + off;
        trail_c += 1;
    }

    let bs = byte_start + lead_b;
    let be = byte_start + trail_b;
    let cs = char_start + lead_c;
    let ce = char_end.saturating_sub(trail_c);
    if bs >= be || cs >= ce {
        return None;
    }

    // Dominant non-neutral script in this trimmed chunk
    let mut counts = [0u32; 25];
    for ch in text[bs..be].chars() {
        let sc = macro_script(ch) as usize;
        if sc > 0 && sc < counts.len() {
            counts[sc] += 1;
        }
    }
    let mut best_sc = 0u8;
    let mut best_cnt = 0u32;
    for (sc, &cnt) in counts.iter().enumerate().skip(1) {
        if cnt > best_cnt {
            best_cnt = cnt;
            best_sc = sc as u8;
        }
    }

    Some(RawChunk {
        byte_start: bs,
        byte_end: be,
        char_start: cs,
        char_end: ce,
        script: best_sc,
        after_newline,
    })
}

/// Split `text` into candidate chunks along newlines, sentence terminators, and script transitions,
/// then merge tiny fragments while preserving exact byte and Unicode scalar offsets.
fn split_into_chunks(text: &str, min_segment_chars: usize) -> Vec<RawChunk> {
    if text.is_empty() {
        return Vec::new();
    }

    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut raw: Vec<RawChunk> = Vec::new();

    let mut seg_b_start = 0usize;
    let mut seg_c_start = 0usize;
    let mut cur_script: u8 = 0;
    let mut saw_ws_since_script = false;
    let mut next_after_newline = false;

    let mut i = 0usize;
    while i < n {
        let (b_off, ch) = chars[i];
        let next_b = if i + 1 < n { chars[i + 1].0 } else { text.len() };

        // 1. Hard newline boundary
        if ch == '\n' || ch == '\r' {
            if let Some(c) = trim_chunk(text, seg_b_start, b_off, seg_c_start, i, next_after_newline) {
                raw.push(c);
            }
            seg_b_start = next_b;
            seg_c_start = i + 1;
            cur_script = 0;
            saw_ws_since_script = false;
            next_after_newline = true;
            i += 1;
            continue;
        }

        if is_py_whitespace(ch) {
            saw_ws_since_script = true;
            i += 1;
            continue;
        }

        let sc = macro_script(ch);
        if sc != 0 {
            // Split on major script transition:
            // - Always split between a spaceless script (CJK/Hangul/Thai/...) and any other script.
            // - Between two spaced alphabetic scripts (e.g. Latin <-> Cyrillic), split ONLY after
            //   whitespace so mixed-script homoglyphs inside a single word stay intact.
            let should_split_script = cur_script != 0
                && sc != cur_script
                && (saw_ws_since_script || is_spaceless_script(cur_script) || is_spaceless_script(sc));
            if should_split_script {
                if let Some(c) =
                    trim_chunk(text, seg_b_start, b_off, seg_c_start, i, next_after_newline)
                {
                    raw.push(c);
                }
                seg_b_start = b_off;
                seg_c_start = i;
                cur_script = sc;
                saw_ws_since_script = false;
                next_after_newline = false;
            } else if cur_script == 0 {
                cur_script = sc;
                saw_ws_since_script = false;
            } else {
                saw_ws_since_script = false;
            }
            i += 1;
            continue;
        }

        // 2. Sentence terminator boundary (guard against decimals like `3.14` and URLs like `a.com`)
        if is_sentence_terminator(ch) {
            let next_ch = if i + 1 < n { Some(chars[i + 1].1) } else { None };
            let prev_ch = if i > 0 { Some(chars[i - 1].1) } else { None };
            let is_cjk_term = matches!(ch, '。' | '！' | '？' | '؛' | '।');
            let followed_by_break = match next_ch {
                None => true,
                Some(nc) => is_py_whitespace(nc) || is_spaceless_script(macro_script(nc)),
            };
            let is_decimal_or_abbrev = ch == '.'
                && (prev_ch.is_some_and(|p| p.is_ascii_digit())
                    || (i >= 2
                        && prev_ch.is_some_and(|p| p.is_ascii_alphabetic())
                        && (chars[i - 2].1 == '.' || is_py_whitespace(chars[i - 2].1))));
            if is_cjk_term || (followed_by_break && !is_decimal_or_abbrev) {
                // Include trailing closing quotes/brackets immediately attached to the punctuation
                let mut end_i = i + 1;
                let mut end_b = next_b;
                while end_i < n
                    && matches!(
                        chars[end_i].1,
                        '"' | '\'' | ')' | ']' | '”' | '’' | '」' | '』' | '》' | '）'
                    )
                {
                    end_i += 1;
                    end_b = if end_i < n {
                        chars[end_i].0
                    } else {
                        text.len()
                    };
                }
                if let Some(c) =
                    trim_chunk(text, seg_b_start, end_b, seg_c_start, end_i, next_after_newline)
                {
                    raw.push(c);
                }
                seg_b_start = end_b;
                seg_c_start = end_i;
                cur_script = 0;
                saw_ws_since_script = false;
                next_after_newline = false;
                i = end_i;
                continue;
            }
        }
        i += 1;
    }

    if seg_b_start < text.len() {
        if let Some(c) =
            trim_chunk(text, seg_b_start, text.len(), seg_c_start, n, next_after_newline)
        {
            raw.push(c);
        }
    }

    if raw.len() <= 1 {
        return raw;
    }

    // Pass 1: absorb tiny cross-script embeds (e.g. "我喜欢Rust语言" -> keep as one CJK chunk)
    // when a short chunk (< min_segment_chars, non-newline) is flanked on BOTH sides by the same
    // different script.
    let mut pass1: Vec<RawChunk> = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < raw.len() {
        if !pass1.is_empty() && idx + 1 < raw.len() {
            let prev = *pass1.last().unwrap();
            let cur = raw[idx];
            let next = raw[idx + 1];
            if !cur.after_newline
                && !next.after_newline
                && prev.script != 0
                && prev.script == next.script
                && cur.script != prev.script
                && cur.char_len() < cur.min_chars_for(min_segment_chars)
            {
                let last = pass1.last_mut().unwrap();
                last.byte_end = next.byte_end;
                last.char_end = next.char_end;
                idx += 2;
                continue;
            }
        }
        pass1.push(raw[idx]);
        idx += 1;
    }

    // Pass 2: merge short same-script fragments (on the same paragraph) into an adjacent same-script chunk.
    let mut merged: Vec<RawChunk> = Vec::with_capacity(pass1.len());
    for chunk in pass1 {
        if let Some(prev) = merged.last_mut() {
            let same_script = prev.script == chunk.script || prev.script == 0 || chunk.script == 0;
            let small_pair = prev.char_len() < prev.min_chars_for(min_segment_chars)
                || chunk.char_len() < chunk.min_chars_for(min_segment_chars);
            if same_script && !chunk.after_newline && small_pair {
                prev.byte_end = chunk.byte_end;
                prev.char_end = chunk.char_end;
                if prev.script == 0 {
                    prev.script = chunk.script;
                }
                continue;
            }
        }
        merged.push(chunk);
    }

    merged
}

#[inline]
fn emission_prob(det: &IndexedDetection, label_idx: u16) -> f32 {
    let slice = det.top_k_slice();
    let mut top_sum = 0.0f32;
    for &(idx, p) in slice {
        if idx == label_idx {
            return p.max(1e-6);
        }
        top_sum += p;
    }
    let rem = (1.0 - top_sum).clamp(1e-6, 1.0);
    (rem / 100.0).max(1e-6)
}

#[inline]
fn effective_chunk_weight(chunk: &RawChunk) -> f32 {
    let clen = chunk.char_len() as f32;
    let eff = if is_compact_script(chunk.script) {
        clen * 2.5
    } else {
        clen
    };
    (eff / 24.0).clamp(0.45, 2.5)
}

#[allow(clippy::too_many_arguments)]
fn build_segment(
    engine: &LectEngine,
    text: &str,
    byte_start: usize,
    byte_end: usize,
    char_start: usize,
    char_end: usize,
    label_idx: u16,
    prob: f32,
    is_reliable: bool,
) -> Segment {
    let label = engine.labels()[label_idx as usize].clone();
    let (lang, script) = split_label(&label);
    let is_noise = is_noise_label(&label);
    Segment {
        start: char_start,
        end: char_end,
        byte_start,
        byte_end,
        text: text[byte_start..byte_end].to_owned(),
        language: lang.to_owned(),
        script: script.to_owned(),
        iso639_1: iso639_3_to_1(lang),
        prob,
        is_reliable: is_reliable && !is_noise,
        is_romanized: is_romanized_label(&label),
        is_noise,
        label,
    }
}

/// Core multi-language segmentation engine called by both Rust `Detector` and PyO3 `NativeEngine`.
pub fn detect_segments_core(
    engine: &LectEngine,
    text: &str,
    mode: InferenceMode,
    candidates: Option<&[usize]>,
    priors: Option<&[(usize, f32)]>,
    min_segment_chars: usize,
    switch_penalty: f32,
) -> Vec<Segment> {
    let min_chars = min_segment_chars.max(1);
    let penalty = if switch_penalty.is_finite() {
        switch_penalty.max(0.0)
    } else {
        1.8
    };
    let chunks = split_into_chunks(text, min_chars);
    if chunks.is_empty() {
        return Vec::new();
    }

    if chunks.len() == 1 {
        let c = chunks[0];
        let det = engine.detect_indexed(
            &text[c.byte_start..c.byte_end],
            mode,
            5,
            candidates,
            priors,
        );
        return vec![build_segment(
            engine,
            text,
            c.byte_start,
            c.byte_end,
            c.char_start,
            c.char_end,
            det.best_idx,
            det.prob,
            det.is_reliable,
        )];
    }

    // Score each candidate chunk (parallelize across cores on long multi-chunk documents)
    #[cfg(feature = "rayon")]
    let dets: Vec<IndexedDetection> = if chunks.len() >= 16 {
        chunks
            .par_iter()
            .map(|c| {
                engine.detect_indexed(
                    &text[c.byte_start..c.byte_end],
                    mode,
                    5,
                    candidates,
                    priors,
                )
            })
            .collect()
    } else {
        chunks
            .iter()
            .map(|c| {
                engine.detect_indexed(
                    &text[c.byte_start..c.byte_end],
                    mode,
                    5,
                    candidates,
                    priors,
                )
            })
            .collect()
    };
    #[cfg(not(feature = "rayon"))]
    let dets: Vec<IndexedDetection> = chunks
        .iter()
        .map(|c| {
            engine.detect_indexed(
                &text[c.byte_start..c.byte_end],
                mode,
                5,
                candidates,
                priors,
            )
        })
        .collect();

    // Collect compact Viterbi state space from top-4 labels across all chunks
    let mut states: Vec<u16> = Vec::with_capacity(16);
    for det in &dets {
        for &(idx, _) in det.top_k_slice().iter().take(4) {
            if !states.contains(&idx) {
                states.push(idx);
            }
        }
    }
    let m = chunks.len();
    let s_cnt = states.len();

    // Viterbi dynamic programming
    let mut dp_prev = vec![f32::NEG_INFINITY; s_cnt];
    let mut dp_curr = vec![f32::NEG_INFINITY; s_cnt];
    let mut back = vec![0usize; m * s_cnt];

    let w0 = effective_chunk_weight(&chunks[0]);
    for (si, &lbl) in states.iter().enumerate() {
        dp_prev[si] = w0 * emission_prob(&dets[0], lbl).ln();
    }

    for t in 1..m {
        let wt = effective_chunk_weight(&chunks[t]);
        let cross_script =
            chunks[t - 1].script != 0 && chunks[t].script != 0 && chunks[t - 1].script != chunks[t].script;
        let step_pen = if cross_script {
            0.25 * penalty
        } else if chunks[t].after_newline {
            0.60 * penalty
        } else {
            penalty
        };

        for (sj, &lbl_j) in states.iter().enumerate() {
            let emit = wt * emission_prob(&dets[t], lbl_j).ln();
            let mut best_score = f32::NEG_INFINITY;
            let mut best_prev = 0usize;
            for (si, &prev_val) in dp_prev.iter().enumerate() {
                let cand = prev_val - if si == sj { 0.0 } else { step_pen };
                if cand > best_score {
                    best_score = cand;
                    best_prev = si;
                }
            }
            dp_curr[sj] = best_score + emit;
            back[t * s_cnt + sj] = best_prev;
        }
        std::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    // Backtrack optimal label indices
    let mut best_s = 0usize;
    let mut best_final = f32::NEG_INFINITY;
    for (si, &v) in dp_prev.iter().enumerate() {
        if v > best_final {
            best_final = v;
            best_s = si;
        }
    }
    let mut path_labels = vec![0u16; m];
    let mut cur_s = best_s;
    for t in (0..m).rev() {
        path_labels[t] = states[cur_s];
        if t > 0 {
            cur_s = back[t * s_cnt + cur_s];
        }
    }

    // Coalesce contiguous chunks sharing the same winning label
    let mut out: Vec<Segment> = Vec::new();
    let mut run_start = 0usize;
    while run_start < m {
        let lbl = path_labels[run_start];
        let mut run_end = run_start + 1;
        while run_end < m && path_labels[run_end] == lbl {
            run_end += 1;
        }

        let b_start = chunks[run_start].byte_start;
        let b_end = chunks[run_end - 1].byte_end;
        let c_start = chunks[run_start].char_start;
        let c_end = chunks[run_end - 1].char_end;

        let (prob, is_reliable) = if run_end - run_start == 1 && dets[run_start].best_idx == lbl {
            (dets[run_start].prob, dets[run_start].is_reliable)
        } else {
            // Re-evaluate full merged span for well-calibrated confidence; fall back to
            // length-weighted chunk probability if Viterbi overrode the merged argmax.
            let full_det = engine.detect_indexed(&text[b_start..b_end], mode, 5, candidates, priors);
            if full_det.best_idx == lbl {
                (full_det.prob, full_det.is_reliable)
            } else {
                let mut w_sum = 0.0f32;
                let mut p_sum = 0.0f32;
                for k in run_start..run_end {
                    let w = chunks[k].char_len().max(1) as f32;
                    w_sum += w;
                    p_sum += w * emission_prob(&dets[k], lbl);
                }
                let avg_p = (p_sum / w_sum.max(1.0)).clamp(0.0, 1.0);
                (avg_p, avg_p >= 0.35)
            }
        };

        out.push(build_segment(
            engine,
            text,
            b_start,
            b_end,
            c_start,
            c_end,
            lbl,
            prob,
            is_reliable,
        ));
        run_start = run_end;
    }

    out
}
