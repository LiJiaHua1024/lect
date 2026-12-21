//! Bit-exact Rust implementation of `lect` multi-granularity feature extraction:
//! - CRC32 hashed word/char/unigram/antspeak feature IDs
//! - 50-dim Unicode script + structural + noise feature vector
//! - Raw UTF-8 byte sequence slicing for variable-length Stage-2 ByteCNN

use std::sync::OnceLock;

use crate::casefold::{casefold_collapse_ws_into, is_py_whitespace};
use crate::normalize::normalize_antspeak_into;

/// Slice-by-4 IEEE 802.3 reflected CRC32 tables (4 KB, L1-resident; 4× shorter dependency chain).
const CRC32_S4: [[u32; 256]; 4] = {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i as usize] = c;
        i += 1;
    }
    let mut j = 1usize;
    while j < 4 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = t[j - 1][idx];
            t[j][idx] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        j += 1;
    }
    t
};

#[inline(always)]
const fn crc32_update_raw(mut crc: u32, bytes: &[u8]) -> u32 {
    let mut i = 0;
    while i < bytes.len() {
        crc = CRC32_S4[0][((crc ^ bytes[i] as u32) & 0xFF) as usize] ^ (crc >> 8);
        i += 1;
    }
    crc
}

// Pre-inverted (`!0` started) CRC32 states after feeding 2-byte prefixes
const CRC_RAW_W: u32 = crc32_update_raw(!0u32, b"w:");
const CRC_RAW_U: u32 = crc32_update_raw(!0u32, b"u:");
const CRC_RAW_B: u32 = crc32_update_raw(!0u32, b"b:");
const CRC_RAW_C: u32 = crc32_update_raw(!0u32, b"c:");

#[inline(always)]
fn crc32_update_s4(mut crc: u32, bytes: &[u8]) -> u32 {
    let mut i = 0usize;
    let len = bytes.len();
    while i + 4 <= len {
        let w = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) ^ crc;
        crc = CRC32_S4[3][(w & 0xFF) as usize]
            ^ CRC32_S4[2][((w >> 8) & 0xFF) as usize]
            ^ CRC32_S4[1][((w >> 16) & 0xFF) as usize]
            ^ CRC32_S4[0][(w >> 24) as usize];
        i += 4;
    }
    while i < len {
        crc = CRC32_S4[0][((crc ^ bytes[i] as u32) & 0xFF) as usize] ^ (crc >> 8);
        i += 1;
    }
    crc
}

#[inline(always)]
fn crc32_inline(bytes: &[u8]) -> u32 {
    !crc32_update_s4(!0u32, bytes)
}

#[inline(always)]
fn crc32_fixed_2(p: &[u8]) -> u32 {
    let mut c = !0u32;
    c = CRC32_S4[0][((c ^ p[0] as u32) & 0xFF) as usize] ^ (c >> 8);
    c = CRC32_S4[0][((c ^ p[1] as u32) & 0xFF) as usize] ^ (c >> 8);
    !c
}

#[inline(always)]
fn crc32_fixed_3(p: &[u8]) -> u32 {
    let mut c = !0u32;
    c = CRC32_S4[0][((c ^ p[0] as u32) & 0xFF) as usize] ^ (c >> 8);
    c = CRC32_S4[0][((c ^ p[1] as u32) & 0xFF) as usize] ^ (c >> 8);
    c = CRC32_S4[0][((c ^ p[2] as u32) & 0xFF) as usize] ^ (c >> 8);
    !c
}

#[inline(always)]
fn crc32_fixed_4(p: &[u8]) -> u32 {
    let w = u32::from_le_bytes([p[0], p[1], p[2], p[3]]) ^ !0u32;
    !(CRC32_S4[3][(w & 0xFF) as usize]
        ^ CRC32_S4[2][((w >> 8) & 0xFF) as usize]
        ^ CRC32_S4[1][((w >> 16) & 0xFF) as usize]
        ^ CRC32_S4[0][(w >> 24) as usize])
}

#[inline(always)]
fn crc32_fixed_5(p: &[u8]) -> u32 {
    let w = u32::from_le_bytes([p[0], p[1], p[2], p[3]]) ^ !0u32;
    let mut c = CRC32_S4[3][(w & 0xFF) as usize]
        ^ CRC32_S4[2][((w >> 8) & 0xFF) as usize]
        ^ CRC32_S4[1][((w >> 16) & 0xFF) as usize]
        ^ CRC32_S4[0][(w >> 24) as usize];
    c = CRC32_S4[0][((c ^ p[4] as u32) & 0xFF) as usize] ^ (c >> 8);
    !c
}

pub const D_STRUCT: usize = 50;
pub const NUM_SCRIPTS: usize = 27;
pub const DEFAULT_MAX_HASHES: usize = 384;
pub const BYTE_PAD_ID: u16 = 256;

const BIGRAM_SET_SIZE: usize = 2048;
const BIGRAM_SET_MASK: usize = BIGRAM_SET_SIZE - 1;
const NON_ASCII_MAP_SIZE: usize = 2048;
const NON_ASCII_MAP_MASK: usize = NON_ASCII_MAP_SIZE - 1;

// Single-byte ASCII classification bitmask (1-cycle LUT for all bytes < 128)
const F_WS: u8 = 1 << 0;
const F_DIGIT: u8 = 1 << 1;
const F_UPPER: u8 = 1 << 2;
const F_LOWER: u8 = 1 << 3;
const F_VOWEL: u8 = 1 << 4;
const F_HEX: u8 = 1 << 5;
const F_CODE_P: u8 = 1 << 6;
const F_PROSE_P: u8 = 1 << 7;

const ASCII_FLAGS: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        let mut f = 0u8;
        if i == 0x20 || (i >= 0x09 && i <= 0x0D) || (i >= 0x1C && i <= 0x1F) {
            f |= F_WS;
        }
        if i >= b'0' as usize && i <= b'9' as usize {
            f |= F_DIGIT | F_HEX;
        }
        if i >= b'A' as usize && i <= b'Z' as usize {
            f |= F_UPPER;
            if i <= b'F' as usize {
                f |= F_HEX;
            }
        }
        if i >= b'a' as usize && i <= b'z' as usize {
            f |= F_LOWER;
            if i <= b'f' as usize {
                f |= F_HEX;
            }
        }
        if matches!(
            i as u8,
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' | b'A' | b'E' | b'I' | b'O' | b'U' | b'Y'
        ) {
            f |= F_VOWEL;
        }
        if matches!(
            i as u8,
            b'{' | b'}'
                | b'['
                | b']'
                | b'('
                | b')'
                | b'<'
                | b'>'
                | b';'
                | b'='
                | b'/'
                | b'*'
                | b'&'
                | b'|'
                | b'^'
                | b'~'
                | b'@'
                | b'#'
                | b'\\'
                | b'$'
                | b'`'
                | b'_'
                | b'+'
                | b'%'
        ) {
            f |= F_CODE_P;
        } else if matches!(
            i as u8,
            b',' | b'.' | b'!' | b'?' | b':' | b'"' | b'\'' | b'-'
        ) {
            f |= F_PROSE_P;
        }
        t[i] = f;
        i += 1;
    }
    t
};

struct EntropyTables {
    log2: [f64; 1025],
    clog2: [f64; 1025],
}

#[inline]
fn entropy_tables() -> &'static EntropyTables {
    static TBL: OnceLock<EntropyTables> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut log2 = [0.0f64; 1025];
        let mut clog2 = [0.0f64; 1025];
        for i in 1..=1024 {
            let f = i as f64;
            let l = f.log2();
            log2[i] = l;
            clog2[i] = f * l;
        }
        EntropyTables { log2, clog2 }
    })
}

/// Reusable per-thread scratch workspace to avoid per-call heap allocations.
pub struct FeatureWorkspace {
    pub norm_chars: Vec<char>,
    pub padded_str: String,
    pub padded_offs: Vec<usize>,
    pub collapsed_str: String,
    pub collapsed_offs: Vec<usize>,
    pub valid_words_bounds: Vec<(usize, usize)>,
    pub hash_ids: Vec<u32>,
    pub byte_norm_buf: String,
    pub byte_ids: Vec<u16>,
    // Generation-stamped O(N) open-addressed tables (fits in L1/L2 cache, zero sorting!)
    table_gen: u16,
    bigram_keys: Box<[u64; BIGRAM_SET_SIZE]>,
    bigram_gen: Box<[u16; BIGRAM_SET_SIZE]>,
    non_ascii_keys: Box<[u32; NON_ASCII_MAP_SIZE]>,
    non_ascii_cnts: Box<[u16; NON_ASCII_MAP_SIZE]>,
    non_ascii_gen: Box<[u16; NON_ASCII_MAP_SIZE]>,
    non_ascii_slots: Vec<u16>,
}

impl Default for FeatureWorkspace {
    fn default() -> Self {
        Self {
            norm_chars: Vec::with_capacity(300),
            padded_str: String::with_capacity(512),
            padded_offs: Vec::with_capacity(304),
            collapsed_str: String::with_capacity(128),
            collapsed_offs: Vec::with_capacity(100),
            valid_words_bounds: Vec::with_capacity(48),
            hash_ids: Vec::with_capacity(DEFAULT_MAX_HASHES),
            byte_norm_buf: String::with_capacity(256),
            byte_ids: Vec::with_capacity(256),
            table_gen: 0,
            bigram_keys: Box::new([0u64; BIGRAM_SET_SIZE]),
            bigram_gen: Box::new([0u16; BIGRAM_SET_SIZE]),
            non_ascii_keys: Box::new([0u32; NON_ASCII_MAP_SIZE]),
            non_ascii_cnts: Box::new([0u16; NON_ASCII_MAP_SIZE]),
            non_ascii_gen: Box::new([0u16; NON_ASCII_MAP_SIZE]),
            non_ascii_slots: Vec::with_capacity(256),
        }
    }
}

impl FeatureWorkspace {
    #[inline]
    fn next_gen(&mut self) -> u16 {
        self.table_gen = self.table_gen.wrapping_add(1);
        if self.table_gen == 0 {
            self.bigram_gen.fill(0);
            self.non_ascii_gen.fill(0);
            self.table_gen = 1;
        }
        self.table_gen
    }

    /// Reclaim excessive TLS scratch capacity after unusually large inputs.
    pub fn shrink_if_oversized(&mut self) {
        const LIMIT: usize = 65_536;
        const TARGET: usize = 4_096;
        if self.norm_chars.capacity() > LIMIT {
            self.norm_chars.clear();
            self.norm_chars.shrink_to(TARGET);
        }
        if self.padded_str.capacity() > LIMIT {
            self.padded_str.clear();
            self.padded_str.shrink_to(TARGET);
        }
        if self.padded_offs.capacity() > LIMIT {
            self.padded_offs.clear();
            self.padded_offs.shrink_to(TARGET);
        }
        if self.collapsed_str.capacity() > LIMIT {
            self.collapsed_str.clear();
            self.collapsed_str.shrink_to(TARGET);
        }
        if self.collapsed_offs.capacity() > LIMIT {
            self.collapsed_offs.clear();
            self.collapsed_offs.shrink_to(TARGET);
        }
        if self.valid_words_bounds.capacity() > LIMIT {
            self.valid_words_bounds.clear();
            self.valid_words_bounds.shrink_to(TARGET);
        }
        if self.byte_norm_buf.capacity() > LIMIT {
            self.byte_norm_buf.clear();
            self.byte_norm_buf.shrink_to(TARGET);
        }
    }
}

#[inline(always)]
fn crc32_seeded(raw_seed: u32, body: &[u8], mask: u32) -> u32 {
    (!crc32_update_s4(raw_seed, body)) & mask
}

#[inline(always)]
fn crc32_bigram_seeded(w1: &[u8], w2: &[u8], mask: u32) -> u32 {
    let mut crc = crc32_update_s4(CRC_RAW_B, w1);
    crc = CRC32_S4[0][((crc ^ b'_' as u32) & 0xFF) as usize] ^ (crc >> 8);
    crc = crc32_update_s4(crc, w2);
    (!crc) & mask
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

    // Collapse double-space antspeak ("h e l l o  w o r l d" -> "hello world") for Stage-1
    // while keeping single-space antspeak on its dedicated `c:` branch for full v0.3 compatibility.
    let clean_text = if text.contains("  ") {
        normalize_antspeak_into(text, &mut ws.byte_norm_buf)
    } else {
        text
    };

    // Fast 1-pass ASCII path: zero Vec<char>, zero cf_buf, zero padded_offs!
    if clean_text.is_ascii() {
        // Safety: we only push valid ASCII bytes (< 128) into ws.padded_str.
        let buf = unsafe { ws.padded_str.as_mut_vec() };
        buf.clear();
        buf.reserve(clean_text.len().min(320) + 4);
        buf.push(b' ');
        let mut in_ws = true;
        for &b in clean_text.as_bytes() {
            if (ASCII_FLAGS[b as usize] & F_WS) != 0 {
                if !in_ws {
                    buf.push(b' ');
                    in_ws = true;
                }
            } else {
                buf.push(b.to_ascii_lowercase());
                in_ws = false;
            }
        }
        if buf.len() > 1 && buf[buf.len() - 1] == b' ' {
            buf.pop();
        }
        if buf.len() <= 1 {
            ws.hash_ids.push(0);
            return;
        }
        let norm_len = buf.len() - 1;
        if norm_len > 280 {
            let tail_start = buf.len() - 79;
            buf.copy_within(tail_start.., 202);
            buf[201] = b' ';
            buf.truncate(281);
        }
        buf.push(b' ');
        let plen = buf.len();
        let norm_bytes = &buf[1..plen - 1];

        // 1. Word unigrams & bigrams directly on ASCII byte slice
        ws.valid_words_bounds.clear();
        let mut single_toks: usize = 0;
        let mut total_toks: usize = 0;
        let mut tok_start: usize = 0;
        for (idx, &b) in norm_bytes.iter().enumerate() {
            if b == b' ' {
                if total_toks < 48 {
                    let tl = idx - tok_start;
                    if tl == 1 {
                        single_toks += 1;
                    } else if (2..=20).contains(&tl) {
                        ws.hash_ids
                            .push(crc32_seeded(CRC_RAW_W, &norm_bytes[tok_start..idx], mask));
                        ws.valid_words_bounds.push((tok_start, idx));
                    }
                }
                total_toks += 1;
                tok_start = idx + 1;
            }
        }
        if tok_start <= norm_bytes.len() {
            if total_toks < 48 {
                let tl = norm_bytes.len() - tok_start;
                if tl == 1 {
                    single_toks += 1;
                } else if (2..=20).contains(&tl) {
                    ws.hash_ids
                        .push(crc32_seeded(CRC_RAW_W, &norm_bytes[tok_start..], mask));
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
                ws.hash_ids.push(crc32_bigram_seeded(
                    &norm_bytes[s1..e1],
                    &norm_bytes[s2..e2],
                    mask,
                ));
            }
        }

        // 3. Character 2..4/5-grams directly on padded ASCII bytes (unrolled fixed-N inline CRC32!)
        let n_limit = if plen <= 96 { 5 } else { 4 };
        let cap_ng = max_features.saturating_sub(32);
        for n in 2..=n_limit {
            if plen < n || ws.hash_ids.len() >= cap_ng {
                continue;
            }
            let end = plen - n + 1;
            let stride = if end <= 120 { 1 } else { 2 };
            let mut i = 0;
            match n {
                2 => while i < end && ws.hash_ids.len() < cap_ng {
                    ws.hash_ids.push(crc32_fixed_2(&buf[i..i + 2]) & mask);
                    i += stride;
                },
                3 => while i < end && ws.hash_ids.len() < cap_ng {
                    ws.hash_ids.push(crc32_fixed_3(&buf[i..i + 3]) & mask);
                    i += stride;
                },
                4 => while i < end && ws.hash_ids.len() < cap_ng {
                    ws.hash_ids.push(crc32_fixed_4(&buf[i..i + 4]) & mask);
                    i += stride;
                },
                _ => while i < end && ws.hash_ids.len() < cap_ng {
                    ws.hash_ids.push(crc32_fixed_5(&buf[i..i + 5]) & mask);
                    i += stride;
                },
            }
        }

        // 4. Antspeak auto-collapse (ASCII byte path)
        if total_toks >= 4 && (single_toks as f64 / total_toks as f64) >= 0.55 {
            // Safety: copying ASCII non-space bytes.
            let cbuf = unsafe { ws.collapsed_str.as_mut_vec() };
            cbuf.clear();
            for &b in norm_bytes {
                if b != b' ' {
                    cbuf.push(b);
                    if cbuf.len() >= 96 {
                        break;
                    }
                }
            }
            let clen = cbuf.len();
            for n in [2usize, 3, 4] {
                if clen < n {
                    continue;
                }
                let end = clen - n + 1;
                for i in 0..end {
                    ws.hash_ids.push(crc32_seeded(CRC_RAW_C, &cbuf[i..i + n], mask));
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
        return;
    }

    // Unicode path: fused casefold + whitespace collapse directly into ws.norm_chars
    casefold_collapse_ws_into(clean_text, &mut ws.norm_chars);
    if ws.norm_chars.is_empty() {
        ws.hash_ids.push(0);
        return;
    }

    // Symmetrical head+tail cap at 280 Unicode scalar values in-place
    if ws.norm_chars.len() > 280 {
        let tail_start = ws.norm_chars.len() - 79;
        ws.norm_chars.copy_within(tail_start.., 201);
        ws.norm_chars[200] = ' ';
        ws.norm_chars.truncate(280);
    }

    // Build padded string " <norm> " and char -> byte offset index (no norm_str copy!)
    ws.padded_str.clear();
    ws.padded_offs.clear();
    ws.padded_str.reserve(clean_text.len().min(512) + 4);
    ws.padded_offs.push(0);
    ws.padded_str.push(' ');
    for &c in &ws.norm_chars {
        ws.padded_offs.push(ws.padded_str.len());
        ws.padded_str.push(c);
    }
    ws.padded_offs.push(ws.padded_str.len());
    ws.padded_str.push(' ');
    ws.padded_offs.push(ws.padded_str.len());
    let norm_len = ws.norm_chars.len();
    let plen = norm_len + 2;
    let padded_bytes = ws.padded_str.as_bytes();

    // 1. Word unigrams & bigrams directly via norm_chars + padded_offs (O(1) char lengths!)
    ws.valid_words_bounds.clear();
    let mut single_toks: usize = 0;
    let mut total_toks: usize = 0;
    let mut tok_c0: usize = 0;
    for (ci, &c) in ws.norm_chars.iter().enumerate() {
        if c == ' ' {
            if total_toks < 48 {
                let tl = ci - tok_c0;
                if tl == 1 {
                    single_toks += 1;
                } else if (2..=20).contains(&tl) {
                    let b0 = ws.padded_offs[tok_c0 + 1];
                    let b1 = ws.padded_offs[ci + 1];
                    ws.hash_ids
                        .push(crc32_seeded(CRC_RAW_W, &padded_bytes[b0..b1], mask));
                    ws.valid_words_bounds.push((b0, b1));
                }
            }
            total_toks += 1;
            tok_c0 = ci + 1;
        }
    }
    if tok_c0 <= norm_len {
        if total_toks < 48 {
            let tl = norm_len - tok_c0;
            if tl == 1 {
                single_toks += 1;
            } else if (2..=20).contains(&tl) {
                let b0 = ws.padded_offs[tok_c0 + 1];
                let b1 = ws.padded_offs[norm_len + 1];
                ws.hash_ids
                    .push(crc32_seeded(CRC_RAW_W, &padded_bytes[b0..b1], mask));
                ws.valid_words_bounds.push((b0, b1));
            }
        }
        total_toks += 1;
    }

    let n_vw = ws.valid_words_bounds.len();
    if (2..=18).contains(&n_vw) {
        for i in 0..(n_vw - 1) {
            let (s1, e1) = ws.valid_words_bounds[i];
            let (s2, e2) = ws.valid_words_bounds[i + 1];
            ws.hash_ids.push(crc32_bigram_seeded(
                &padded_bytes[s1..e1],
                &padded_bytes[s2..e2],
                mask,
            ));
        }
    }

    // 2. Non-ASCII character unigrams (reusing already-encoded padded_str slices!)
    for (i, &ch) in ws.norm_chars.iter().take(160).enumerate() {
        if (ch as u32) >= 128 {
            let b0 = ws.padded_offs[i + 1];
            let b1 = ws.padded_offs[i + 2];
            ws.hash_ids
                .push(crc32_seeded(CRC_RAW_U, &padded_bytes[b0..b1], mask));
        }
    }

    // 3. Character 2..4-grams (+ 5-grams on shorter strings)
    let n_limit = if plen <= 96 { 5 } else { 4 };
    let cap_ng = max_features.saturating_sub(32);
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
                .push(crc32_inline(&padded_bytes[b0..b1]) & mask);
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
                    .push(crc32_seeded(CRC_RAW_C, &cbytes[b0..b1], mask));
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

/// Compute 50-dim float32 script + structural + noise feature vector and total char length.
/// Single-pass over `<= 1024` chars with O(N) generation-stamped bigram/frequency tables & entropy LUT.
/// Returns `(feats, total_char_len)`.
pub fn extract_struct_features(text: &str, ws: &mut FeatureWorkspace) -> ([f32; D_STRUCT], usize) {
    let mut feats = [0.0f32; D_STRUCT];
    if text.is_empty() {
        return (feats, 0);
    }

    let epoch = ws.next_gen();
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
    let mut ascii_freq = [0u16; 128];
    let mut ascii_used = [0u8; 128];
    let mut n_ascii_used = 0usize;
    let mut unique_chars = 0usize;
    let mut unique_bigrams = 0usize;

    // Fused token state machine (exact match to `s.split(is_py_whitespace).filter(!is_empty)`)
    let mut n_tok = 0u32;
    let mut single_tok = 0u32;
    let mut mixed_alnum_tok = 0u32;
    let mut digit_only_tok = 0u32;
    let mut punct_only_tok = 0u32;
    let mut sym_in_word_tok = 0u32;
    let mut tok_len_sum = 0usize;
    let mut dom_hits_multi = 0u32;
    let mut first_tok_range: Option<(usize, usize)> = None;

    let mut in_tok = false;
    let mut tok_start_b = 0usize;
    let mut tl = 0usize;
    let mut has_a = false;
    let mut has_d = false;
    let mut has_sym = false;
    let mut dot_cnt = 0u32;
    let mut has_at = false;
    let mut has_scheme = false;
    let mut t_prev2 = 0u32;
    let mut t_prev1 = 0u32;

    macro_rules! finish_tok {
        ($end_b:expr) => {
            if n_tok == 0 {
                first_tok_range = Some((tok_start_b, $end_b));
            }
            n_tok += 1;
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
            if (has_at && dot_cnt >= 1) || has_scheme || (dot_cnt >= 2 && tl >= 8) {
                dom_hits_multi += 1;
            }
        };
    }

    let m: usize;
    let total_chars: usize;

    if text.is_ascii() {
        let bytes = text.as_bytes();
        total_chars = bytes.len();
        m = total_chars.min(1024);
        let mut latn_ascii = 0u32;
        for (i, &b) in bytes[..m].iter().enumerate() {
            let cp = b as u32;
            let idx = b as usize;
            let cnt = ascii_freq[idx];
            if cnt == 0 {
                ascii_used[n_ascii_used] = b;
                n_ascii_used += 1;
                unique_chars += 1;
            }
            ascii_freq[idx] = cnt + 1;

            if i > 0 {
                let key = ((prev_cp as u64) << 32) | (cp as u64);
                let mut slot = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 53) as usize;
                loop {
                    if ws.bigram_gen[slot] != epoch {
                        ws.bigram_gen[slot] = epoch;
                        ws.bigram_keys[slot] = key;
                        unique_bigrams += 1;
                        break;
                    }
                    if ws.bigram_keys[slot] == key {
                        break;
                    }
                    slot = (slot + 1) & BIGRAM_SET_MASK;
                }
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

            let fl = ASCII_FLAGS[idx];
            if (fl & F_HEX) != 0 {
                hex_chars += 1;
            }

            if (fl & F_WS) != 0 {
                ws_cnt += 1;
                if in_tok {
                    finish_tok!(i);
                    in_tok = false;
                }
                continue;
            }

            if !in_tok {
                in_tok = true;
                tok_start_b = i;
                tl = 0;
                has_a = false;
                has_d = false;
                has_sym = false;
                dot_cnt = 0;
                has_at = false;
                has_scheme = false;
                t_prev2 = 0;
                t_prev1 = 0;
            }
            tl += 1;
            if b == b'/' && t_prev1 == b'/' as u32 && t_prev2 == b':' as u32 {
                has_scheme = true;
            }
            t_prev2 = t_prev1;
            t_prev1 = cp;
            if b == b'.' {
                dot_cnt += 1;
            } else if b == b'@' {
                has_at = true;
            }

            if (fl & (F_UPPER | F_LOWER)) != 0 {
                latn_ascii += 1;
                cased += 1;
                if (fl & F_UPPER) != 0 {
                    upper += 1;
                }
                if (fl & F_VOWEL) != 0 {
                    latin_vowels += 1;
                }
                has_a = true;
            } else if (fl & F_DIGIT) != 0 {
                digits += 1;
                has_d = true;
            } else if (fl & F_CODE_P) != 0 {
                code_p += 1;
                has_sym = true;
            } else if (fl & F_PROSE_P) != 0 {
                prose_p += 1;
            } else {
                other_sym += 1;
            }
        }
        if in_tok {
            finish_tok!(m);
        }
        script_counts[0] = latn_ascii;
    } else {
        ws.non_ascii_slots.clear();
        let mut char_cnt = 0usize;
        let mut cap_byte_end = text.len();
        for (bidx, ch) in text.char_indices() {
            if char_cnt == 1024 {
                cap_byte_end = bidx;
                break;
            }
            let cp = ch as u32;
            if cp < 128 {
                let idx = cp as usize;
                let cnt = ascii_freq[idx];
                if cnt == 0 {
                    ascii_used[n_ascii_used] = cp as u8;
                    n_ascii_used += 1;
                    unique_chars += 1;
                }
                ascii_freq[idx] = cnt + 1;
            } else {
                let mut slot = ((cp.wrapping_mul(0x9E37_79B1)) >> 21) as usize;
                loop {
                    if ws.non_ascii_gen[slot] != epoch {
                        ws.non_ascii_gen[slot] = epoch;
                        ws.non_ascii_keys[slot] = cp;
                        ws.non_ascii_cnts[slot] = 1;
                        ws.non_ascii_slots.push(slot as u16);
                        unique_chars += 1;
                        break;
                    }
                    if ws.non_ascii_keys[slot] == cp {
                        ws.non_ascii_cnts[slot] += 1;
                        break;
                    }
                    slot = (slot + 1) & NON_ASCII_MAP_MASK;
                }
            }

            if char_cnt > 0 {
                let key = ((prev_cp as u64) << 32) | (cp as u64);
                let mut slot = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 53) as usize;
                loop {
                    if ws.bigram_gen[slot] != epoch {
                        ws.bigram_gen[slot] = epoch;
                        ws.bigram_keys[slot] = key;
                        unique_bigrams += 1;
                        break;
                    }
                    if ws.bigram_keys[slot] == key {
                        break;
                    }
                    slot = (slot + 1) & BIGRAM_SET_MASK;
                }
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

            char_cnt += 1;

            if cp < 128 {
                let fl = ASCII_FLAGS[cp as usize];
                if (fl & F_HEX) != 0 {
                    hex_chars += 1;
                }
                if (fl & F_WS) != 0 {
                    ws_cnt += 1;
                    if in_tok {
                        finish_tok!(bidx);
                        in_tok = false;
                    }
                    continue;
                }
                if !in_tok {
                    in_tok = true;
                    tok_start_b = bidx;
                    tl = 0;
                    has_a = false;
                    has_d = false;
                    has_sym = false;
                    dot_cnt = 0;
                    has_at = false;
                    has_scheme = false;
                    t_prev2 = 0;
                    t_prev1 = 0;
                }
                tl += 1;
                if cp == b'/' as u32 && t_prev1 == b'/' as u32 && t_prev2 == b':' as u32 {
                    has_scheme = true;
                }
                t_prev2 = t_prev1;
                t_prev1 = cp;
                if cp == b'.' as u32 {
                    dot_cnt += 1;
                } else if cp == b'@' as u32 {
                    has_at = true;
                }

                if (fl & (F_UPPER | F_LOWER)) != 0 {
                    script_counts[0] += 1;
                    if prev_script > 1 {
                        script_transitions += 1;
                    }
                    prev_script = 0;
                    cased += 1;
                    if (fl & F_UPPER) != 0 {
                        upper += 1;
                    }
                    if (fl & F_VOWEL) != 0 {
                        latin_vowels += 1;
                    }
                    has_a = true;
                } else if (fl & F_DIGIT) != 0 {
                    digits += 1;
                    has_d = true;
                } else if (fl & F_CODE_P) != 0 {
                    code_p += 1;
                    has_sym = true;
                } else if (fl & F_PROSE_P) != 0 {
                    prose_p += 1;
                } else {
                    other_sym += 1;
                }
            } else {
                // Non-ASCII codepoint
                if is_py_whitespace(ch) {
                    ws_cnt += 1;
                    if in_tok {
                        finish_tok!(bidx);
                        in_tok = false;
                    }
                    continue;
                }
                if !in_tok {
                    in_tok = true;
                    tok_start_b = bidx;
                    tl = 0;
                    has_d = false;
                    has_sym = false;
                    dot_cnt = 0;
                    has_at = false;
                    has_scheme = false;
                    t_prev1 = 0;
                }
                tl += 1;
                t_prev2 = t_prev1;
                t_prev1 = cp;
                has_a = true; // oc >= 128 always sets has_a

                let sc = classify_cp(cp);
                if sc >= 0 {
                    script_counts[sc as usize] += 1;
                    if prev_script >= 0 && sc != prev_script && !(sc <= 1 && prev_script <= 1) {
                        script_transitions += 1;
                    }
                    prev_script = sc;
                    if sc == 1 || sc == 6 || sc == 13 {
                        if ch.is_uppercase() {
                            upper += 1;
                            cased += 1;
                        } else if ch.is_lowercase() {
                            cased += 1;
                        }
                    }
                } else if is_prose_punct(ch) {
                    prose_p += 1;
                } else {
                    other_sym += 1;
                }
            }
        }
        if in_tok {
            finish_tok!(cap_byte_end);
        }
        m = char_cnt;
        total_chars = if cap_byte_end < text.len() {
            char_cnt
                + text.as_bytes()[cap_byte_end..]
                    .iter()
                    .filter(|&&b| (b & 0xC0) != 0x80)
                    .count()
        } else {
            char_cnt
        };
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

    let avg_tl = if n_tok > 0 {
        let nf = n_tok as f32;
        feats[33] = (single_tok as f32) / nf;
        feats[34] = (mixed_alnum_tok as f32) / nf;
        (tok_len_sum as f32) / nf
    } else {
        0.0
    };

    feats[35] = (max_run as f32) * inv_m;

    // Exact Shannon entropy via O(1) LUT: H = log2(m) - (1/m) * sum(cnt * log2(cnt))
    if unique_chars > 1 {
        let tbl = entropy_tables();
        let mut sum_clog2 = 0.0f64;
        for &b in &ascii_used[..n_ascii_used] {
            sum_clog2 += tbl.clog2[ascii_freq[b as usize] as usize];
        }
        if !text.is_ascii() {
            for &slot in &ws.non_ascii_slots {
                sum_clog2 += tbl.clog2[ws.non_ascii_cnts[slot as usize] as usize];
            }
        }
        let ent = (tbl.log2[m] - sum_clog2 / (m as f64)).max(0.0);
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
        if let Some((s0, e0)) = first_tok_range {
            let tok0 = &text[s0..e0];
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

/// Extract unpadded variable-length UTF-8 byte IDs into `ws.byte_ids` (matching `LayerNorm` Stage-2).
pub fn extract_var_byte_ids_into(text: &str, max_bytes: usize, ws: &mut FeatureWorkspace) {
    ws.byte_ids.clear();
    let raw = normalize_antspeak_into(text, &mut ws.byte_norm_buf).as_bytes();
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
