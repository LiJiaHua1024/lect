//! Bit-exact Rust implementation of `lect` multi-granularity feature extraction:
//! - CRC32 hashed word/char/unigram/antspeak feature IDs
//! - 50-dim Unicode script + structural + noise feature vector
//! - Raw UTF-8 byte sequence slicing for variable-length Stage-2 ByteCNN

use crc32fast::Hasher;

use crate::casefold::{casefold_into, is_py_whitespace};

pub const D_STRUCT: usize = 50;
pub const NUM_SCRIPTS: usize = 27;
pub const DEFAULT_MAX_HASHES: usize = 384;
pub const BYTE_PAD_ID: u16 = 256;

/// Reusable per-thread scratch workspace to avoid per-call heap allocations.
pub struct FeatureWorkspace {
    pub cf_buf: String,
    pub norm_str: String,
    pub norm_chars: Vec<char>,
    pub padded_str: String,
    pub padded_offs: Vec<usize>,
    pub collapsed_str: String,
    pub collapsed_offs: Vec<usize>,
    pub valid_words_bounds: Vec<(usize, usize)>,
    pub hash_ids: Vec<u32>,
    pub non_ascii_cps: Vec<u32>,
    pub bigrams: Vec<u64>,
    pub byte_norm_buf: String,
    pub byte_ids: Vec<u16>,
}

impl Default for FeatureWorkspace {
    fn default() -> Self {
        Self {
            cf_buf: String::with_capacity(512),
            norm_str: String::with_capacity(512),
            norm_chars: Vec::with_capacity(300),
            padded_str: String::with_capacity(512),
            padded_offs: Vec::with_capacity(304),
            collapsed_str: String::with_capacity(128),
            collapsed_offs: Vec::with_capacity(100),
            valid_words_bounds: Vec::with_capacity(48),
            hash_ids: Vec::with_capacity(DEFAULT_MAX_HASHES),
            non_ascii_cps: Vec::with_capacity(256),
            bigrams: Vec::with_capacity(512),
            byte_norm_buf: String::with_capacity(256),
            byte_ids: Vec::with_capacity(256),
        }
    }
}

#[inline]
fn crc32_prefixed(prefix: &[u8], body: &[u8], mask: u32) -> u32 {
    let mut h = Hasher::new();
    h.update(prefix);
    h.update(body);
    h.finalize() & mask
}

#[inline]
fn crc32_bigram(w1: &[u8], w2: &[u8], mask: u32) -> u32 {
    let mut h = Hasher::new();
    h.update(b"b:");
    h.update(w1);
    h.update(b"_");
    h.update(w2);
    h.finalize() & mask
}

/// Extract multi-granularity CRC32 hashed feature IDs into `ws.hash_ids`.
pub fn extract_hash_ids_into(
    text: &str,
    num_buckets: usize,
    max_features: usize,
    ws: &mut FeatureWorkspace,
) {
    let mask = (num_buckets as u32).wrapping_sub(1);
    ws.hash_ids.clear();

    casefold_into(text, &mut ws.cf_buf);

    // Collapse Python whitespace runs to single ' ' and trim leading/trailing spaces
    ws.norm_chars.clear();
    let mut in_ws = true; // trims leading whitespace automatically
    for c in ws.cf_buf.chars() {
        if is_py_whitespace(c) {
            if !in_ws {
                ws.norm_chars.push(' ');
                in_ws = true;
            }
        } else {
            ws.norm_chars.push(c);
            in_ws = false;
        }
    }
    if ws.norm_chars.last() == Some(&' ') {
        ws.norm_chars.pop();
    }

    if ws.norm_chars.is_empty() {
        ws.hash_ids.push(0);
        return;
    }

    // Symmetrical head+tail cap at 280 Unicode scalar values
    if ws.norm_chars.len() > 280 {
        let len = ws.norm_chars.len();
        let tail_start = len - 79;
        // Build norm_str = norm[:200] + " " + norm[-79:]
        ws.norm_str.clear();
        for &c in &ws.norm_chars[..200] {
            ws.norm_str.push(c);
        }
        ws.norm_str.push(' ');
        for &c in &ws.norm_chars[tail_start..] {
            ws.norm_str.push(c);
        }
        // Rebuild norm_chars to match capped 280 chars
        ws.norm_chars.truncate(200);
        ws.norm_chars.push(' ');
        // Pull the last 79 chars from norm_str
        let skip_bytes = ws.norm_str.len()
            - ws.norm_str
                .chars()
                .rev()
                .take(79)
                .map(char::len_utf8)
                .sum::<usize>();
        for c in ws.norm_str[skip_bytes..].chars() {
            ws.norm_chars.push(c);
        }
    } else {
        ws.norm_str.clear();
        ws.norm_str.reserve(ws.norm_chars.len());
        for &c in &ws.norm_chars {
            ws.norm_str.push(c);
        }
    }

    // Build padded string " <norm> " and char -> byte offset index
    ws.padded_str.clear();
    ws.padded_offs.clear();
    ws.padded_str.reserve(ws.norm_str.len() + 2);
    ws.padded_offs.push(0);
    ws.padded_str.push(' ');
    for &c in &ws.norm_chars {
        ws.padded_offs.push(ws.padded_str.len());
        ws.padded_str.push(c);
    }
    ws.padded_offs.push(ws.padded_str.len());
    ws.padded_str.push(' ');
    ws.padded_offs.push(ws.padded_str.len());
    let plen = ws.norm_chars.len() + 2;

    // 1. Word unigrams & bigrams (scan tokens from ws.norm_str separated by single ' ')
    ws.valid_words_bounds.clear();
    let norm_bytes = ws.norm_str.as_bytes();
    let mut single_toks: usize = 0;
    let mut total_toks: usize = 0;
    let mut tok_start: usize = 0;
    for (idx, &b) in norm_bytes.iter().enumerate() {
        if b == b' ' {
            let tok = &ws.norm_str[tok_start..idx];
            if total_toks < 48 {
                let tl = tok.chars().count();
                if tl == 1 {
                    single_toks += 1;
                } else if (2..=20).contains(&tl) {
                    ws.hash_ids.push(crc32_prefixed(b"w:", tok.as_bytes(), mask));
                    ws.valid_words_bounds.push((tok_start, idx));
                }
            }
            total_toks += 1;
            tok_start = idx + 1;
        }
    }
    // Last token
    if tok_start <= norm_bytes.len() {
        let tok = &ws.norm_str[tok_start..];
        if total_toks < 48 {
            let tl = tok.chars().count();
            if tl == 1 {
                single_toks += 1;
            } else if (2..=20).contains(&tl) {
                ws.hash_ids.push(crc32_prefixed(b"w:", tok.as_bytes(), mask));
                ws.valid_words_bounds.push((tok_start, norm_bytes.len()));
            }
        }
        total_toks += 1;
    }

    let n_vw = ws.valid_words_bounds.len();
    if (2..=18).contains(&n_vw) {
        for i in 0..(n_vw - 1) {
            let (s1, e1) = ws.valid_words_bounds[i];
            let (s2, e2) = ws.valid_words_bounds[i + 1];
            ws.hash_ids
                .push(crc32_bigram(&norm_bytes[s1..e1], &norm_bytes[s2..e2], mask));
        }
    }

    // 2. Non-ASCII character unigrams
    let mut utf8_buf = [0u8; 4];
    for &ch in ws.norm_chars.iter().take(160) {
        if (ch as u32) >= 128 {
            let s = ch.encode_utf8(&mut utf8_buf);
            ws.hash_ids.push(crc32_prefixed(b"u:", s.as_bytes(), mask));
        }
    }

    // 3. Character 2..4-grams (+ 5-grams on shorter strings)
    let n_limit = if plen <= 96 { 5 } else { 4 };
    let cap_ng = max_features.saturating_sub(32);
    let padded_bytes = ws.padded_str.as_bytes();
    for n in 2..=n_limit {
        if plen < n {
            continue;
        }
        let end = plen - n + 1;
        let stride = if end <= 120 { 1 } else { 2 };
        let mut i = 0;
        while i < end {
            let b0 = ws.padded_offs[i];
            let b1 = ws.padded_offs[i + n];
            ws.hash_ids
                .push(crc32fast::hash(&padded_bytes[b0..b1]) & mask);
            if ws.hash_ids.len() >= cap_ng {
                break;
            }
            i += stride;
        }
        if ws.hash_ids.len() >= cap_ng {
            break;
        }
    }

    // 4. Antspeak auto-collapse: if >=55% of tokens are 1-char and >=4 tokens
    if total_toks >= 4 && (single_toks as f64 / total_toks as f64) >= 0.55 {
        ws.collapsed_str.clear();
        ws.collapsed_offs.clear();
        let mut clen = 0usize;
        for &c in &ws.norm_chars {
            if c != ' ' {
                ws.collapsed_offs.push(ws.collapsed_str.len());
                ws.collapsed_str.push(c);
                clen += 1;
                if clen >= 96 {
                    break;
                }
            }
        }
        ws.collapsed_offs.push(ws.collapsed_str.len());
        let cbytes = ws.collapsed_str.as_bytes();
        for n in [2usize, 3, 4] {
            if clen < n {
                continue;
            }
            let end = clen - n + 1;
            for i in 0..end {
                let b0 = ws.collapsed_offs[i];
                let b1 = ws.collapsed_offs[i + n];
                ws.hash_ids
                    .push(crc32_prefixed(b"c:", &cbytes[b0..b1], mask));
                if ws.hash_ids.len() >= max_features {
                    break;
                }
            }
            if ws.hash_ids.len() >= max_features {
                break;
            }
        }
    }

    if ws.hash_ids.is_empty() {
        ws.hash_ids.push(0);
    } else if ws.hash_ids.len() > max_features {
        ws.hash_ids.truncate(max_features);
    }
}

#[inline]
fn classify_cp(cp: u32) -> i32 {
    if cp < 128 {
        if (65..=90).contains(&cp) || (97..=122).contains(&cp) {
            return 0; // Latn_ascii
        }
        return -1;
    }
    if (0x00C0..=0x024F).contains(&cp) || (0x1E00..=0x1EFF).contains(&cp) {
        return 1; // Latn_ext
    }
    if (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
    {
        return 2; // Han
    }
    if (0x3040..=0x309F).contains(&cp) {
        return 3; // Hira
    }
    if (0x30A0..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
    {
        return 4; // Kata
    }
    if (0xAC00..=0xD7AF).contains(&cp)
        || (0x1100..=0x11FF).contains(&cp)
        || (0x3130..=0x318F).contains(&cp)
    {
        return 5; // Hang
    }
    if (0x0400..=0x052F).contains(&cp) {
        return 6; // Cyrl
    }
    if (0x0600..=0x06FF).contains(&cp)
        || (0x0750..=0x077F).contains(&cp)
        || (0x08A0..=0x08FF).contains(&cp)
        || (0xFB50..=0xFEFF).contains(&cp)
    {
        return 7; // Arab
    }
    if (0x0900..=0x097F).contains(&cp) {
        return 8; // Deva
    }
    if (0x0980..=0x09FF).contains(&cp) {
        return 9; // Beng
    }
    if (0x0B80..=0x0BFF).contains(&cp) {
        return 10; // Taml
    }
    if (0x0C00..=0x0C7F).contains(&cp) {
        return 11; // Telu
    }
    if (0x0E00..=0x0E7F).contains(&cp) {
        return 12; // Thai
    }
    if (0x0370..=0x03FF).contains(&cp) || (0x1F00..=0x1FFF).contains(&cp) {
        return 13; // Grek
    }
    if (0x0590..=0x05FF).contains(&cp) {
        return 14; // Hebr
    }
    if (0x0530..=0x058F).contains(&cp) {
        return 15; // Armn
    }
    if (0x10A0..=0x10FF).contains(&cp) || (0x1C90..=0x1CBF).contains(&cp) {
        return 16; // Geor
    }
    if (0x1200..=0x137F).contains(&cp) {
        return 17; // Ethi
    }
    if (0x1780..=0x17FF).contains(&cp) {
        return 18; // Khmr
    }
    if (0x0E80..=0x0EFF).contains(&cp) {
        return 19; // Laoo
    }
    if (0x1000..=0x109F).contains(&cp) {
        return 20; // Mymr
    }
    if (0x0D80..=0x0DFF).contains(&cp) {
        return 21; // Sinh
    }
    if (0x0A80..=0x0AFF).contains(&cp) {
        return 22; // Gujr
    }
    if (0x0A00..=0x0A7F).contains(&cp) {
        return 23; // Guru
    }
    if (0x0C80..=0x0CFF).contains(&cp) {
        return 24; // Knda
    }
    if (0x0D00..=0x0D7F).contains(&cp) {
        return 25; // Mlym
    }
    if (0x0B00..=0x0B7F).contains(&cp) {
        return 26; // Orya
    }
    -1
}

#[inline]
fn is_code_punct(c: char) -> bool {
    matches!(
        c,
        '{' | '}'
            | '['
            | ']'
            | '('
            | ')'
            | '<'
            | '>'
            | ';'
            | '='
            | '/'
            | '*'
            | '&'
            | '|'
            | '^'
            | '~'
            | '@'
            | '#'
            | '\\'
            | '$'
            | '`'
            | '_'
            | '+'
            | '%'
    )
}

#[inline]
fn is_prose_punct(c: char) -> bool {
    matches!(
        c,
        ',' | '.'
            | '!'
            | '?'
            | ':'
            | ';'
            | '"'
            | '\''
            | '-'
            | '—'
            | '–'
            | '…'
            | '·'
            | '，'
            | '。'
            | '！'
            | '？'
            | '、'
            | '；'
            | '：'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '（'
            | '）'
            | '《'
            | '》'
            | '「'
            | '」'
            | '『'
            | '』'
            | '【'
            | '】'
            | '¡'
            | '¿'
            | '«'
            | '»'
    )
}

#[inline]
fn is_latin_vowel(cp: u32) -> bool {
    matches!(cp, 97 | 101 | 105 | 111 | 117 | 121 | 65 | 69 | 73 | 79 | 85 | 89)
}

/// Compute 50-dim float32 script + structural + noise feature vector and total char length.
/// Returns `(feats, total_char_len)`.
pub fn extract_struct_features(text: &str, ws: &mut FeatureWorkspace) -> ([f32; D_STRUCT], usize) {
    let mut feats = [0.0f32; D_STRUCT];
    if text.is_empty() {
        return (feats, 0);
    }

    let mut total_chars = 0usize;
    let mut cap_byte_end = text.len();
    for (bidx, _) in text.char_indices() {
        if total_chars == 1024 {
            cap_byte_end = bidx;
        }
        total_chars += 1;
    }
    let s = &text[..cap_byte_end];
    let m = total_chars.min(1024);

    let mut script_counts = [0u32; NUM_SCRIPTS];
    let mut digits = 0u32;
    let mut ws_cnt = 0u32;
    let mut code_p = 0u32;
    let mut prose_p = 0u32;
    let mut other_sym = 0u32;
    let mut upper = 0u32;
    let mut cased = 0u32;
    let mut latin_vowels = 0u32;
    let mut hex_chars = 0u32;
    let mut script_transitions = 0u32;
    let mut prev_script: i32 = -2;

    let mut prev_cp: u32 = u32::MAX;
    let mut cur_run = 0u32;
    let mut max_run = 0u32;
    let mut ascii_freq = [0u32; 128];
    ws.non_ascii_cps.clear();
    ws.bigrams.clear();

    for (idx_ch, ch) in s.chars().enumerate() {
        let cp = ch as u32;
        if cp < 128 {
            ascii_freq[cp as usize] += 1;
        } else {
            ws.non_ascii_cps.push(cp);
        }
        if idx_ch > 0 {
            ws.bigrams.push(((prev_cp as u64) << 32) | (cp as u64));
        }
        if cp == prev_cp {
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            prev_cp = cp;
            cur_run = 1;
            if max_run == 0 {
                max_run = 1;
            }
        }

        if ch.is_ascii_hexdigit() {
            hex_chars += 1;
        }

        if cp <= 32 {
            if is_py_whitespace(ch) {
                ws_cnt += 1;
            } else {
                other_sym += 1;
            }
            continue;
        }
        if (48..=57).contains(&cp) {
            digits += 1;
            continue;
        }
        let sc = classify_cp(cp);
        if sc >= 0 {
            script_counts[sc as usize] += 1;
            if prev_script >= 0 && sc != prev_script && !(sc <= 1 && prev_script <= 1) {
                script_transitions += 1;
            }
            prev_script = sc;
            if sc == 0 && is_latin_vowel(cp) {
                latin_vowels += 1;
            }
            if sc <= 1 || sc == 6 || sc == 13 {
                if ch.is_uppercase() {
                    upper += 1;
                    cased += 1;
                } else if ch.is_lowercase() {
                    cased += 1;
                }
            }
        } else if is_code_punct(ch) {
            code_p += 1;
        } else if is_prose_punct(ch) {
            prose_p += 1;
        } else if is_py_whitespace(ch) {
            ws_cnt += 1;
        } else {
            other_sym += 1;
        }
    }

    let inv_m = 1.0f32 / (m as f32);
    for i in 0..NUM_SCRIPTS {
        if script_counts[i] != 0 {
            feats[i] = (script_counts[i] as f32) * inv_m;
        }
    }

    feats[27] = (digits as f32) * inv_m;
    feats[28] = (ws_cnt as f32) * inv_m;
    feats[29] = (code_p as f32) * inv_m;
    feats[30] = (prose_p as f32) * inv_m;
    feats[31] = (other_sym as f32) * inv_m;
    feats[32] = if cased > 0 {
        (upper as f32) / (cased as f32)
    } else {
        0.0
    };

    // Token scan splitting by Python whitespace (`s.split()`)
    let mut n_tok = 0u32;
    let mut single_tok = 0u32;
    let mut mixed_alnum_tok = 0u32;
    let mut digit_only_tok = 0u32;
    let mut punct_only_tok = 0u32;
    let mut sym_in_word_tok = 0u32;
    let mut tok_len_sum = 0usize;
    let mut dom_hits_multi = 0u32;
    let mut first_tok: Option<&str> = None;

    for tok in s.split(is_py_whitespace).filter(|t| !t.is_empty()) {
        if n_tok == 0 {
            first_tok = Some(tok);
        }
        n_tok += 1;
        let mut tl = 0usize;
        let mut has_a = false;
        let mut has_d = false;
        let mut has_sym = false;
        let mut dot_cnt = 0u32;
        let mut has_at = false;
        for c in tok.chars() {
            tl += 1;
            let oc = c as u32;
            if (48..=57).contains(&oc) {
                has_d = true;
            } else if (65..=90).contains(&oc) || (97..=122).contains(&oc) || oc >= 128 {
                has_a = true;
            } else if is_code_punct(c) {
                has_sym = true;
            }
            if c == '.' {
                dot_cnt += 1;
            } else if c == '@' {
                has_at = true;
            }
        }
        tok_len_sum += tl;
        if tl == 1 {
            single_tok += 1;
        }
        if has_a && has_d {
            mixed_alnum_tok += 1;
        } else if has_d && !has_a && !has_sym {
            digit_only_tok += 1;
        } else if !has_a && !has_d {
            punct_only_tok += 1;
        }
        if has_a && has_sym {
            sym_in_word_tok += 1;
        }
        if (has_at && dot_cnt >= 1) || tok.contains("://") || (dot_cnt >= 2 && tl >= 8) {
            dom_hits_multi += 1;
        }
    }

    let avg_tl = if n_tok > 0 {
        let nf = n_tok as f32;
        feats[33] = (single_tok as f32) / nf;
        feats[34] = (mixed_alnum_tok as f32) / nf;
        (tok_len_sum as f32) / nf
    } else {
        0.0
    };

    feats[35] = (max_run as f32) * inv_m;

    // Unique char count and normalized Shannon entropy (flat sort, zero SipHash overhead)
    let mut unique_chars = 0usize;
    for &cnt in &ascii_freq {
        if cnt > 0 {
            unique_chars += 1;
        }
    }
    let has_non_ascii = !ws.non_ascii_cps.is_empty();
    if has_non_ascii {
        ws.non_ascii_cps.sort_unstable();
        let mut prev = ws.non_ascii_cps[0];
        unique_chars += 1;
        for &cp in &ws.non_ascii_cps[1..] {
            if cp != prev {
                unique_chars += 1;
                prev = cp;
            }
        }
    }
    if unique_chars > 1 {
        let mut ent = 0.0f64;
        let inv_m64 = 1.0f64 / (m as f64);
        for &cnt in &ascii_freq {
            if cnt > 0 {
                let p = (cnt as f64) * inv_m64;
                ent -= p * p.log2();
            }
        }
        if has_non_ascii {
            let mut prev = ws.non_ascii_cps[0];
            let mut run = 1u32;
            for &cp in &ws.non_ascii_cps[1..] {
                if cp == prev {
                    run += 1;
                } else {
                    let p = (run as f64) * inv_m64;
                    ent -= p * p.log2();
                    prev = cp;
                    run = 1;
                }
            }
            let p = (run as f64) * inv_m64;
            ent -= p * p.log2();
        }
        feats[36] = ((ent / 6.0) as f32).min(1.5);
    }

    feats[37] = (((total_chars as f64).ln_1p() / 6.0) as f32).min(2.0);
    feats[38] = (((n_tok as f64).ln_1p() / 5.0) as f32).min(2.0);
    feats[39] = avg_tl.min(20.0) / 20.0;

    let latn_total = script_counts[0] + script_counts[1];
    feats[40] = if latn_total > 0 {
        (latin_vowels as f32) / (latn_total as f32)
    } else {
        0.0
    };
    feats[41] = (unique_chars as f32) * inv_m;
    let unique_bigrams = if ws.bigrams.len() <= 1 {
        ws.bigrams.len()
    } else {
        ws.bigrams.sort_unstable();
        ws.bigrams.dedup();
        ws.bigrams.len()
    };
    feats[42] = if m > 1 {
        (unique_bigrams as f32) / ((m - 1) as f32)
    } else {
        0.0
    };
    feats[43] = ((script_transitions as f32) * inv_m * 5.0).min(1.0);
    feats[44] = if n_tok > 0 {
        (digit_only_tok as f32) / (n_tok as f32)
    } else {
        0.0
    };
    feats[45] = if n_tok > 0 {
        (punct_only_tok as f32) / (n_tok as f32)
    } else {
        0.0
    };
    feats[46] = if n_tok > 0 {
        (sym_in_word_tok as f32) / (n_tok as f32)
    } else {
        0.0
    };
    feats[47] = (hex_chars as f32) * inv_m;

    // [48] Bare domain / email / path without spaces
    let mut bare_dom_email = 0.0f32;
    if n_tok == 1 && m >= 4 {
        if let Some(tok0) = first_tok {
            if let Some((_, after_at)) = tok0.split_once('@') {
                if after_at.contains('.') {
                    bare_dom_email = 1.0;
                }
            } else if tok0.contains('.') && !tok0.ends_with('.') && !tok0.starts_with('.') {
                let mut parts = tok0.split('.');
                let p0 = parts.next().unwrap_or("");
                let mut last = p0;
                let mut count = 1usize;
                for p in parts {
                    last = p;
                    count += 1;
                }
                let tld = last.trim_end_matches(&['/', '?', '#', ',', ';', ':'][..]);
                if count >= 2
                    && (2..=6).contains(&tld.len())
                    && tld.is_ascii()
                    && tld.bytes().all(|b| b.is_ascii_alphabetic())
                    && p0.chars().count() >= 2
                {
                    bare_dom_email = 1.0;
                }
            } else if tok0.contains("://")
                || tok0.starts_with('/')
                || tok0.starts_with('\\')
                || tok0.starts_with("C:\\")
                || tok0.starts_with("c:\\")
            {
                bare_dom_email = 1.0;
            }
        }
    } else if n_tok > 1 {
        bare_dom_email = (dom_hits_multi as f32) / (n_tok as f32);
    }
    feats[48] = bare_dom_email;

    // [49] Short alphanumeric code / license plate / date pattern
    let mut short_code = 0.0f32;
    if m <= 24 && digits >= 2 {
        let is_pure_date_or_num = latn_total == 0 && (code_p + prose_p) >= 1;
        let is_alnum_plate = latn_total >= 1
            && n_tok <= 3
            && (((upper as f32) / (cased.max(1) as f32)) >= 0.70
                || ((digits as f32) / ((digits + latn_total).max(1) as f32)) >= 0.35);
        if is_pure_date_or_num || is_alnum_plate {
            short_code = 1.0;
        }
    }
    feats[49] = short_code;

    (feats, total_chars)
}

/// Collapse single-character antspeak spacing for Stage-2 ByteCNN (bit-exact mirror of Python `normalize_bytes_text`).
fn maybe_collapse_antspeak_bytes<'a>(text: &'a str, buf: &'a mut String) -> &'a [u8] {
    let bytes = text.as_bytes();
    let mut space_cnt = 0usize;
    for &b in bytes {
        if b == b' ' {
            space_cnt += 1;
            if space_cnt >= 3 {
                break;
            }
        }
    }
    if space_cnt < 3 {
        return bytes;
    }

    let mut check_n = 0usize;
    let mut alpha_single = 0usize;
    for tok in text.split(' ') {
        if tok.is_empty() {
            continue;
        }
        let mut chars = tok.chars();
        if let Some(first) = chars.next()
            && chars.next().is_none()
        {
            let cp = first as u32;
            if cp >= 128 || (65..=90).contains(&cp) || (97..=122).contains(&cp) {
                alpha_single += 1;
            }
        }
        check_n += 1;
        if check_n >= 48 {
            break;
        }
    }
    if check_n < 4 || alpha_single < 4 || (alpha_single as f64 / check_n as f64) < 0.65 {
        return bytes;
    }

    buf.clear();
    buf.reserve(text.len());
    let mut i = 0usize;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b' ' {
            let mut j = i + 1;
            while j < n && bytes[j] == b' ' {
                j += 1;
            }
            if j - i >= 2 {
                buf.push(' ');
            }
            i = j;
        } else {
            // Safe: ASCII space 0x20 never appears inside multi-byte UTF-8 continuation bytes
            let start = i;
            while i < n && bytes[i] != b' ' {
                i += 1;
            }
            buf.push_str(&text[start..i]);
        }
    }
    buf.as_bytes()
}

/// Extract unpadded variable-length UTF-8 byte IDs into `ws.byte_ids` (matching `LayerNorm` Stage-2).
pub fn extract_var_byte_ids_into(text: &str, max_bytes: usize, ws: &mut FeatureWorkspace) {
    ws.byte_ids.clear();
    let raw = maybe_collapse_antspeak_bytes(text, &mut ws.byte_norm_buf);
    let n = raw.len();
    if n == 0 {
        ws.byte_ids.resize(8, BYTE_PAD_ID);
        return;
    }
    if n <= max_bytes {
        let pad_to = n.max(8);
        ws.byte_ids.reserve(pad_to);
        for &b in raw {
            ws.byte_ids.push(b as u16);
        }
        while ws.byte_ids.len() < pad_to {
            ws.byte_ids.push(BYTE_PAD_ID);
        }
    } else {
        let head = (max_bytes * 3) / 4;
        let tail = max_bytes - head;
        ws.byte_ids.reserve(max_bytes);
        for &b in &raw[..head] {
            ws.byte_ids.push(b as u16);
        }
        for &b in &raw[n - tail..] {
            ws.byte_ids.push(b as u16);
        }
    }
}

/// Zero-cost structural guard routing code, gibberish, hashes, domains, emails, plates & antspeak to Stage-2.
#[inline]
pub fn looks_like_clean_prose(st: &[f32; D_STRUCT]) -> bool {
    if st[29] >= 0.08 || st[27] >= 0.22 || st[33] >= 0.35 || st[34] >= 0.30 || st[35] >= 0.30 {
        return false;
    }
    if st[46] >= 0.25 {
        return false;
    }
    let latn_ratio = st[0] + st[1];
    if latn_ratio >= 0.50 && (st[40] < 0.16 || st[40] > 0.72) {
        return false;
    }
    !(st[48] > 0.25 || st[49] > 0.25)
}
