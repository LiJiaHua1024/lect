//! Zero-cost Unicode normalization for adversarial robustness:
//! 1. UTS #39 mixed-script homoglyph skeleton restoration + Fullwidth/Math-Alnum Latin folding
//!    + invisible zero-width format noise stripping (O(1) instant skip on pure ASCII & single-script text).
//! 2. Unified single-character antspeak spacing collapse (preserving `>=2` spaces as word boundaries).

/// Strip invisible zero-width obfuscation characters (preserving ZWNJ U+200C and ZWJ U+200D
/// which are legitimate in Persian, Indic scripts, and emoji sequences).
#[inline]
fn is_invisible_noise(cp: u32) -> bool {
    matches!(cp, 0x00AD | 0x200B | 0x2060 | 0xFEFF)
}

/// Map Fullwidth ASCII and Mathematical Alphanumeric styled Latin/digits unconditionally to ASCII.
#[inline]
fn fold_stylistic_ascii(c: char) -> Option<char> {
    let cp = c as u32;
    if (0xFF10..=0xFF19).contains(&cp) {
        return char::from_u32(cp - 0xFF10 + 0x30);
    }
    if (0xFF21..=0xFF3A).contains(&cp) {
        return char::from_u32(cp - 0xFF21 + 0x41);
    }
    if (0xFF41..=0xFF5A).contains(&cp) {
        return char::from_u32(cp - 0xFF41 + 0x61);
    }
    // BMP Letterlike math holes
    match cp {
        0x2102 => return Some('C'),
        0x210A => return Some('g'),
        0x210B..=0x210D => return Some('H'),
        0x210E => return Some('h'),
        0x2110 | 0x2111 => return Some('I'),
        0x2112 | 0x2113 => return Some('l'),
        0x2115 => return Some('N'),
        0x2119 => return Some('P'),
        0x211A => return Some('Q'),
        0x211B..=0x211D => return Some('R'),
        0x2124 => return Some('Z'),
        0x212C => return Some('B'),
        0x212D => return Some('C'),
        0x212F => return Some('e'),
        0x2130 => return Some('E'),
        0x2131 => return Some('F'),
        0x2133 => return Some('M'),
        0x2134 => return Some('o'),
        _ => {}
    }
    // Mathematical Alphanumeric Symbols (U+1D400..U+1D7FF)
    if (0x1D400..=0x1D6A3).contains(&cp) {
        let off = (cp - 0x1D400) % 52;
        if off < 26 {
            return char::from_u32(0x41 + off);
        }
        return char::from_u32(0x61 + (off - 26));
    }
    if cp == 0x1D6A4 {
        return Some('i');
    }
    if cp == 0x1D6A5 {
        return Some('j');
    }
    if (0x1D7CE..=0x1D7FF).contains(&cp) {
        let off = (cp - 0x1D7CE) % 10;
        return char::from_u32(0x30 + off);
    }
    None
}

/// Script bucket for mixed-script homoglyph detection.
/// 0 = Other/separator, 1 = Latin, 2 = Cyrillic, 3 = Greek.
#[inline]
fn run_script(c: char) -> u8 {
    let cp = c as u32;
    if cp < 128 {
        if (65..=90).contains(&cp) || (97..=122).contains(&cp) {
            return 1;
        }
        return 0;
    }
    if (0x00C0..=0x024F).contains(&cp) || (0x1E00..=0x1EFF).contains(&cp) {
        return 1;
    }
    if (0x0400..=0x052F).contains(&cp) {
        return 2;
    }
    if (0x0370..=0x03FF).contains(&cp) || (0x1F00..=0x1FFF).contains(&cp) {
        return 3;
    }
    0
}

/// UTS #39 visual lookalikes: Cyrillic / Greek -> ASCII Latin.
#[inline]
fn cyrl_or_grek_to_latn(c: char) -> Option<char> {
    match c {
        // Lowercase Cyrillic -> Latin
        '\u{0430}' => Some('a'), // а
        '\u{0435}' => Some('e'), // е
        '\u{0451}' => Some('e'), // ё
        '\u{043E}' => Some('o'), // о
        '\u{0440}' => Some('p'), // р
        '\u{0441}' => Some('c'), // с
        '\u{0443}' => Some('y'), // у
        '\u{0445}' => Some('x'), // х
        '\u{0456}' => Some('i'), // і
        '\u{0457}' => Some('i'), // ї
        '\u{0458}' => Some('j'), // ј
        '\u{0455}' => Some('s'), // ѕ
        '\u{0501}' => Some('d'), // ԁ
        '\u{051B}' => Some('q'), // ԛ
        '\u{051D}' => Some('w'), // ԝ
        '\u{04BB}' => Some('h'), // һ
        '\u{04CF}' => Some('l'), // ӏ
        '\u{0475}' => Some('v'), // ѵ
        // Uppercase Cyrillic -> Latin
        '\u{0410}' => Some('A'), // А
        '\u{0412}' => Some('B'), // В
        '\u{0415}' => Some('E'), // Е
        '\u{0401}' => Some('E'), // Ё
        '\u{041A}' => Some('K'), // К
        '\u{041C}' => Some('M'), // М
        '\u{041D}' => Some('H'), // Н
        '\u{041E}' => Some('O'), // О
        '\u{0420}' => Some('P'), // Р
        '\u{0421}' => Some('C'), // С
        '\u{0422}' => Some('T'), // Т
        '\u{0425}' => Some('X'), // Х
        '\u{0406}' => Some('I'), // І
        '\u{0407}' => Some('I'), // Ї
        '\u{0408}' => Some('J'), // Ј
        '\u{0405}' => Some('S'), // Ѕ
        '\u{04AE}' => Some('Y'), // Ү
        '\u{04C0}' => Some('I'), // Ӏ
        // Lowercase Greek -> Latin
        '\u{03B1}' => Some('a'), // α
        '\u{03B2}' => Some('b'), // β
        '\u{03B5}' => Some('e'), // ε
        '\u{03B9}' => Some('i'), // ι
        '\u{03BA}' => Some('k'), // κ
        '\u{03BD}' => Some('v'), // ν
        '\u{03BF}' => Some('o'), // ο
        '\u{03C1}' => Some('p'), // ρ
        '\u{03C2}' => Some('c'), // ς
        '\u{03C4}' => Some('t'), // τ
        '\u{03C5}' => Some('u'), // υ
        '\u{03C7}' => Some('x'), // χ
        // Uppercase Greek -> Latin
        '\u{0391}' => Some('A'), // Α
        '\u{0392}' => Some('B'), // Β
        '\u{0395}' => Some('E'), // Ε
        '\u{0396}' => Some('Z'), // Ζ
        '\u{0397}' => Some('H'), // Η
        '\u{0399}' => Some('I'), // Ι
        '\u{039A}' => Some('K'), // Κ
        '\u{039C}' => Some('M'), // Μ
        '\u{039D}' => Some('N'), // Ν
        '\u{039F}' => Some('O'), // Ο
        '\u{03A1}' => Some('P'), // Ρ
        '\u{03A4}' => Some('T'), // Τ
        '\u{03A5}' => Some('Y'), // Υ
        '\u{03A7}' => Some('X'), // Χ
        _ => None,
    }
}

/// UTS #39 visual lookalikes: ASCII Latin -> Cyrillic (used ONLY inside Cyrillic-dominant mixed runs).
#[inline]
fn latn_to_cyrl(c: char) -> Option<char> {
    match c {
        'a' => Some('\u{0430}'), // а
        'c' => Some('\u{0441}'), // с
        'e' => Some('\u{0435}'), // е
        'i' => Some('\u{0456}'), // і
        'j' => Some('\u{0458}'), // ј
        'o' => Some('\u{043E}'), // о
        'p' => Some('\u{0440}'), // р
        's' => Some('\u{0455}'), // ѕ
        'x' => Some('\u{0445}'), // х
        'y' => Some('\u{0443}'), // у
        'A' => Some('\u{0410}'), // А
        'B' => Some('\u{0412}'), // В
        'C' => Some('\u{0421}'), // С
        'E' => Some('\u{0415}'), // Е
        'H' => Some('\u{041D}'), // Н
        'I' => Some('\u{0406}'), // І
        'J' => Some('\u{0408}'), // Ј
        'K' => Some('\u{041A}'), // К
        'M' => Some('\u{041C}'), // М
        'O' => Some('\u{041E}'), // О
        'P' => Some('\u{0420}'), // Р
        'S' => Some('\u{0405}'), // Ѕ
        'T' => Some('\u{0422}'), // Т
        'X' => Some('\u{0425}'), // Х
        'Y' => Some('\u{04AE}'), // Ү
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct RunInfo {
    start: usize,
    end: usize,
    latn_n: u16,
    cyrl_n: u16,
    grek_n: u16,
    latn_uniq: u16,
    cyrl_uniq: u16,
    all_to_latn: bool,
    all_to_cyrl: bool,
}

/// Restore UTS #39 mixed-script homoglyphs, Fullwidth/Math-Alnum Latin, and zero-width noise.
///
/// Fast O(1) skip: returns `text` untouched with zero allocation on pure ASCII or clean single-script text.
pub fn normalize_homoglyphs_into<'a>(
    text: &'a str,
    buf: &'a mut String,
    scratch: &mut Vec<char>,
) -> &'a str {
    if text.is_ascii() {
        return text;
    }

    // Fast pre-scan: detect whether any trigger condition exists at all
    let mut has_latn = false;
    let mut has_cyrl_or_grek = false;
    let mut has_stylistic_or_zw = false;

    for c in text.chars() {
        let cp = c as u32;
        if cp < 128 {
            if (65..=90).contains(&cp) || (97..=122).contains(&cp) {
                has_latn = true;
            }
            continue;
        }
        if is_invisible_noise(cp) || fold_stylistic_ascii(c).is_some() {
            has_stylistic_or_zw = true;
            continue;
        }
        match run_script(c) {
            1 => has_latn = true,
            2 | 3 => has_cyrl_or_grek = true,
            _ => {}
        }
    }

    if !(has_stylistic_or_zw || (has_latn && has_cyrl_or_grek)) {
        return text;
    }

    // Step 1: Build char sequence stripping invisible noise & folding stylistic ASCII
    scratch.clear();
    scratch.reserve(text.len());
    let mut post_latn = false;
    let mut post_cyrl_or_grek = false;
    for c in text.chars() {
        if is_invisible_noise(c as u32) {
            continue;
        }
        let out_c = fold_stylistic_ascii(c).unwrap_or(c);
        match run_script(out_c) {
            1 => post_latn = true,
            2 | 3 => post_cyrl_or_grek = true,
            _ => {}
        }
        scratch.push(out_c);
    }

    // Step 2: Mixed-script homoglyph restoration per contiguous letter-run
    if post_latn && post_cyrl_or_grek {
        let n = scratch.len();
        let mut runs: Vec<RunInfo> = Vec::with_capacity(16);
        let mut total_latn_uniq: u32 = 0;
        let mut total_cyrl_uniq: u32 = 0;
        let mut latn_mixed_runs: u32 = 0;
        let mut cyrl_mixed_runs: u32 = 0;

        let mut i = 0usize;
        while i < n {
            if run_script(scratch[i]) == 0 {
                i += 1;
                continue;
            }
            let start = i;
            let mut latn_n = 0u16;
            let mut cyrl_n = 0u16;
            let mut grek_n = 0u16;
            let mut latn_uniq = 0u16;
            let mut cyrl_uniq = 0u16;
            let mut all_to_latn = true;
            let mut all_to_cyrl = true;

            while i < n {
                let c = scratch[i];
                let sc = run_script(c);
                if sc == 0 {
                    break;
                }
                match sc {
                    1 => {
                        latn_n = latn_n.saturating_add(1);
                        if latn_to_cyrl(c).is_none() {
                            latn_uniq = latn_uniq.saturating_add(1);
                            all_to_cyrl = false;
                        }
                        all_to_latn = false;
                    }
                    2 => {
                        cyrl_n = cyrl_n.saturating_add(1);
                        if cyrl_or_grek_to_latn(c).is_none() {
                            cyrl_uniq = cyrl_uniq.saturating_add(1);
                            all_to_latn = false;
                        }
                        all_to_cyrl = false;
                    }
                    3 => {
                        grek_n = grek_n.saturating_add(1);
                        if cyrl_or_grek_to_latn(c).is_none() {
                            all_to_latn = false;
                        }
                        all_to_cyrl = false;
                    }
                    _ => {}
                }
                i += 1;
            }

            total_latn_uniq += latn_uniq as u32;
            total_cyrl_uniq += cyrl_uniq as u32;
            if latn_n > 0 && (cyrl_n > 0 || grek_n > 0) {
                let is_cyrl_dom = cyrl_n > 0
                    && grek_n == 0
                    && (cyrl_uniq > latn_uniq || (cyrl_uniq == latn_uniq && cyrl_n > latn_n));
                if is_cyrl_dom {
                    cyrl_mixed_runs += 1;
                } else {
                    latn_mixed_runs += 1;
                }
            }
            runs.push(RunInfo {
                start,
                end: i,
                latn_n,
                cyrl_n,
                grek_n,
                latn_uniq,
                cyrl_uniq,
                all_to_latn,
                all_to_cyrl,
            });
        }

        // If no mixed runs exist AND no stylistic/zw edits happened, zero-copy skip!
        if latn_mixed_runs == 0 && cyrl_mixed_runs == 0 && !has_stylistic_or_zw {
            return text;
        }

        let restore_pure_to_latn = latn_mixed_runs >= 1 && total_latn_uniq > total_cyrl_uniq;
        let restore_pure_to_cyrl = cyrl_mixed_runs >= 1 && total_cyrl_uniq > total_latn_uniq;

        for r in runs {
            if r.latn_n > 0 && (r.cyrl_n > 0 || r.grek_n > 0) {
                let is_cyrl_dom = r.cyrl_n > 0
                    && r.grek_n == 0
                    && (r.cyrl_uniq > r.latn_uniq
                        || (r.cyrl_uniq == r.latn_uniq && r.cyrl_n > r.latn_n));
                if is_cyrl_dom {
                    for ch in &mut scratch[r.start..r.end] {
                        if let Some(m) = latn_to_cyrl(*ch) {
                            *ch = m;
                        }
                    }
                } else {
                    for ch in &mut scratch[r.start..r.end] {
                        if let Some(m) = cyrl_or_grek_to_latn(*ch) {
                            *ch = m;
                        }
                    }
                }
            } else if restore_pure_to_latn && r.latn_n == 0 && (r.cyrl_n > 0 || r.grek_n > 0) && r.all_to_latn {
                for ch in &mut scratch[r.start..r.end] {
                    if let Some(m) = cyrl_or_grek_to_latn(*ch) {
                        *ch = m;
                    }
                }
            } else if restore_pure_to_cyrl && r.latn_n > 0 && r.cyrl_n == 0 && r.grek_n == 0 && r.all_to_cyrl {
                for ch in &mut scratch[r.start..r.end] {
                    if let Some(m) = latn_to_cyrl(*ch) {
                        *ch = m;
                    }
                }
            }
        }
    }

    buf.clear();
    buf.reserve(text.len());
    for &c in scratch.iter() {
        buf.push(c);
    }
    buf.as_str()
}

/// Collapse single-character antspeak spacing (`h e l l o  w o r l d` -> `hello world`).
///
/// Shared between Stage-1 (`extract_hash_ids_into`) and Stage-2 (`extract_var_byte_ids_into`).
/// Bit-exact mirror of Python `train.features.normalize_antspeak_text`.
pub fn normalize_antspeak_into<'a>(text: &'a str, buf: &'a mut String) -> &'a str {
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
        return text;
    }

    let mut check_n = 0usize;
    let mut alpha_single = 0usize;
    for tok in text.split(' ') {
        if tok.is_empty() {
            continue;
        }
        let mut chars = tok.chars();
        if let Some(first) = chars.next() {
            if chars.next().is_none() {
                let cp = first as u32;
                if cp >= 128 || (65..=90).contains(&cp) || (97..=122).contains(&cp) {
                    alpha_single += 1;
                }
            }
        }
        check_n += 1;
        if check_n >= 48 {
            break;
        }
    }
    if check_n < 4 || alpha_single < 4 || (alpha_single as f64 / check_n as f64) < 0.65 {
        return text;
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
            let start = i;
            while i < n && bytes[i] != b' ' {
                i += 1;
            }
            buf.push_str(&text[start..i]);
        }
    }
    buf.as_str()
}
