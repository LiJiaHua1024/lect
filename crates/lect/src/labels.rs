//! Canonical `lang_Script` metadata helpers and caller alias resolution.

use std::collections::{HashMap, HashSet};

/// Split a canonical label (`"eng_Latn"`) into `(iso639_3, iso15924_script)`.
#[inline]
pub fn split_label(label: &str) -> (&str, &str) {
    if let Some((lang, script)) = label.split_once('_') {
        (lang, script)
    } else {
        (label, "Zyyy")
    }
}

/// Return `true` if `label` is one of the non-linguistic / undetermined abstention classes.
#[inline]
pub fn is_noise_label(label: &str) -> bool {
    matches!(label, "zxx_Zxxx" | "und_Zyyy")
}

/// Return `true` if `label` represents one of the 25 informal keyboard romanization classes.
#[inline]
pub fn is_romanized_label(label: &str) -> bool {
    matches!(
        label,
        "ara_Latn"
            | "asm_Latn"
            | "ben_Latn"
            | "bul_Latn"
            | "ell_Latn"
            | "fas_Latn"
            | "guj_Latn"
            | "hin_Latn"
            | "jpn_Latn"
            | "kan_Latn"
            | "kor_Latn"
            | "mal_Latn"
            | "mar_Latn"
            | "mkd_Latn"
            | "nep_Latn"
            | "ori_Latn"
            | "pan_Latn"
            | "rus_Latn"
            | "sin_Latn"
            | "tam_Latn"
            | "tel_Latn"
            | "tha_Latn"
            | "ukr_Latn"
            | "urd_Latn"
            | "zho_Latn"
    )
}

const ISO3_TO_1: &[(&str, &str)] = &[
    ("afr", "af"),
    ("amh", "am"),
    ("ara", "ar"),
    ("asm", "as"),
    ("aze", "az"),
    ("bel", "be"),
    ("ben", "bn"),
    ("bos", "bs"),
    ("bul", "bg"),
    ("cat", "ca"),
    ("ces", "cs"),
    ("cym", "cy"),
    ("dan", "da"),
    ("deu", "de"),
    ("ell", "el"),
    ("eng", "en"),
    ("epo", "eo"),
    ("est", "et"),
    ("eus", "eu"),
    ("fas", "fa"),
    ("fin", "fi"),
    ("fra", "fr"),
    ("gle", "ga"),
    ("glg", "gl"),
    ("guj", "gu"),
    ("hau", "ha"),
    ("heb", "he"),
    ("hin", "hi"),
    ("hrv", "hr"),
    ("hun", "hu"),
    ("hye", "hy"),
    ("ind", "id"),
    ("isl", "is"),
    ("ita", "it"),
    ("jav", "jv"),
    ("jpn", "ja"),
    ("kan", "kn"),
    ("kat", "ka"),
    ("kaz", "kk"),
    ("khm", "km"),
    ("kor", "ko"),
    ("kur", "ku"),
    ("lao", "lo"),
    ("lat", "la"),
    ("lav", "lv"),
    ("lit", "lt"),
    ("lug", "lg"),
    ("mal", "ml"),
    ("mar", "mr"),
    ("mkd", "mk"),
    ("mlt", "mt"),
    ("mon", "mn"),
    ("mri", "mi"),
    ("msa", "ms"),
    ("mya", "my"),
    ("nep", "ne"),
    ("nld", "nl"),
    ("nno", "nn"),
    ("nob", "nb"),
    ("nya", "ny"),
    ("ori", "or"),
    ("pan", "pa"),
    ("pol", "pl"),
    ("por", "pt"),
    ("ron", "ro"),
    ("rus", "ru"),
    ("sin", "si"),
    ("slk", "sk"),
    ("slv", "sl"),
    ("sna", "sn"),
    ("som", "so"),
    ("sot", "st"),
    ("spa", "es"),
    ("sqi", "sq"),
    ("srp", "sr"),
    ("swa", "sw"),
    ("swe", "sv"),
    ("tam", "ta"),
    ("tel", "te"),
    ("tgl", "tl"),
    ("tha", "th"),
    ("tsn", "tn"),
    ("tso", "ts"),
    ("tur", "tr"),
    ("ukr", "uk"),
    ("urd", "ur"),
    ("uzb", "uz"),
    ("vie", "vi"),
    ("xho", "xh"),
    ("yor", "yo"),
    ("zho", "zh"),
    ("zul", "zu"),
];

/// Map a 3-letter ISO 639-3 code to its 2-letter ISO 639-1 code when one exists.
#[inline]
pub fn iso639_3_to_1(lang: &str) -> Option<&'static str> {
    ISO3_TO_1
        .binary_search_by_key(&lang, |&(k, _)| k)
        .ok()
        .map(|i| ISO3_TO_1[i].1)
}

/// Map a 2-letter ISO 639-1 code to its 3-letter ISO 639-3 code when supported.
#[inline]
pub fn iso639_1_to_3(code: &str) -> Option<&'static str> {
    ISO3_TO_1
        .iter()
        .find(|&&(_, v)| v == code)
        .map(|&(k, _)| k)
}

fn friendly_aliases(key: &str) -> Option<&'static [&'static str]> {
    match key {
        "zh" | "cmn" => Some(&["zho_Hans", "zho_Hant"]),
        "zh-cn" | "zh-sg" | "zh-hans" | "cmn_hans" => Some(&["zho_Hans"]),
        "zh-tw" | "zh-hant" | "cmn_hant" => Some(&["zho_Hant"]),
        "zh-hk" => Some(&["zho_Hant", "yue_Hant"]),
        "pinyin" | "zh-latn" => Some(&["zho_Latn"]),
        "romaji" | "ja-latn" => Some(&["jpn_Latn"]),
        "hinglish" => Some(&["hin_Latn"]),
        "arabizi" => Some(&["ara_Latn"]),
        "greeklish" => Some(&["ell_Latn"]),
        "finglish" => Some(&["fas_Latn"]),
        "zsm" | "zsm_latn" => Some(&["msa_Latn"]),
        "arb" | "arb_arab" => Some(&["ara_Arab"]),
        "pes" | "pes_arab" => Some(&["fas_Arab"]),
        "no" | "nor" => Some(&["nob_Latn", "nno_Latn"]),
        "sr" | "srp" => Some(&["srp_Cyrl", "srp_Latn"]),
        "fil" | "tl" => Some(&["tgl_Latn"]),
        "iw" => Some(&["heb_Hebr"]),
        "in" => Some(&["ind_Latn"]),
        "jw" => Some(&["jav_Latn"]),
        _ => None,
    }
}

fn primary_to_lang3(primary: &str) -> &str {
    match primary {
        "cmn" => "zho",
        "arb" => "ara",
        "pes" => "fas",
        "zsm" => "msa",
        "fil" => "tgl",
        "iw" => "heb",
        "in" => "ind",
        "jw" => "jav",
        other => iso639_1_to_3(other).unwrap_or(other),
    }
}

fn is_valid_bcp47_tail(parts: &[&str]) -> bool {
    parts.iter().all(|p| {
        let b = p.as_bytes();
        // 2-letter region (US), 3-digit UN M.49 region (419), 4-letter script (Latn),
        // or 5..=8 alphanumeric variant subtag.
        (b.len() == 2 && b.iter().all(u8::is_ascii_alphabetic))
            || (b.len() == 3 && b.iter().all(u8::is_ascii_digit))
            || (b.len() == 4 && b.iter().all(u8::is_ascii_alphabetic))
            || ((5..=8).contains(&b.len()) && b.iter().all(u8::is_ascii_alphanumeric))
    })
}

/// Resolves ISO 639-1, ISO 639-3, BCP-47, and friendly aliases to canonical model labels.
#[derive(Debug, Clone)]
pub struct LabelResolver {
    exact: HashMap<String, usize>,
    by_lang3: HashMap<String, Vec<usize>>,
    native_by_lang3: HashMap<String, Vec<usize>>,
    labels: Vec<String>,
}

impl LabelResolver {
    /// Build a resolver from the model's ordered canonical label table.
    pub fn new(supported_labels: &[String]) -> Self {
        let mut exact = HashMap::with_capacity(supported_labels.len());
        let mut by_lang3: HashMap<String, Vec<usize>> = HashMap::new();
        let mut native_by_lang3: HashMap<String, Vec<usize>> = HashMap::new();

        for (idx, lbl) in supported_labels.iter().enumerate() {
            exact.insert(lbl.to_ascii_lowercase(), idx);
            let (lang3, _) = split_label(lbl);
            by_lang3.entry(lang3.to_owned()).or_default().push(idx);
            if !is_romanized_label(lbl) {
                native_by_lang3
                    .entry(lang3.to_owned())
                    .or_default()
                    .push(idx);
            }
        }

        Self {
            exact,
            by_lang3,
            native_by_lang3,
            labels: supported_labels.to_vec(),
        }
    }

    /// Resolve a single caller code or alias to zero or more model class indices.
    pub fn resolve_one_indices(&self, key: &str) -> Vec<usize> {
        let trimmed = key.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let norm = trimmed.replace('-', "_");
        let low = norm.to_ascii_lowercase();
        if let Some(&idx) = self.exact.get(&low) {
            return vec![idx];
        }
        let bcp = trimmed.to_ascii_lowercase().replace('_', "-");
        if let Some(targets) = friendly_aliases(&bcp).or_else(|| friendly_aliases(&low)) {
            return targets
                .iter()
                .filter_map(|t| self.exact.get(&t.to_ascii_lowercase()).copied())
                .collect();
        }
        // General BCP-47 subtag resolution (e.g. "en-US", "pt-BR", "sr-Latn", "zh-Hant-TW", "ja-JP")
        if bcp.contains('-') {
            let parts: Vec<&str> = bcp.split('-').collect();
            if parts.len() >= 2 && is_valid_bcp47_tail(&parts[1..]) {
                let primary = parts[0];
                let lang3 = primary_to_lang3(primary);
                // Explicit 4-letter script subtag takes priority (e.g. "zh-Hant-TW", "sr-Latn")
                if parts[1].len() == 4 && parts[1].bytes().all(|b| b.is_ascii_alphabetic()) {
                    let exact_key = format!("{lang3}_{}", parts[1]);
                    if let Some(&idx) = self.exact.get(&exact_key) {
                        return vec![idx];
                    }
                    return Vec::new();
                }
                // Check `<primary>-<second>` alias (e.g. "zh-TW" with extra subtag)
                let pair = format!("{primary}-{}", parts[1]);
                if let Some(targets) = friendly_aliases(&pair) {
                    return targets
                        .iter()
                        .filter_map(|t| self.exact.get(&t.to_ascii_lowercase()).copied())
                        .collect();
                }
                // Fall back to primary language (native scripts preferred)
                if let Some(targets) = friendly_aliases(primary) {
                    return targets
                        .iter()
                        .filter_map(|t| self.exact.get(&t.to_ascii_lowercase()).copied())
                        .collect();
                }
                if let Some(native) = self.native_by_lang3.get(lang3) {
                    return native.clone();
                }
                if let Some(all) = self.by_lang3.get(lang3) {
                    return all.clone();
                }
            }
            return Vec::new();
        }
        let lang3 = primary_to_lang3(&low);
        if let Some(native) = self.native_by_lang3.get(lang3) {
            return native.clone();
        }
        if let Some(all) = self.by_lang3.get(lang3) {
            return all.clone();
        }
        Vec::new()
    }

    /// Resolve a single caller code or alias to canonical model labels.
    pub fn resolve_one(&self, key: &str) -> Vec<&str> {
        self.resolve_one_indices(key)
            .into_iter()
            .map(|i| self.labels[i].as_str())
            .collect()
    }

    /// Resolve a slice of caller candidate codes into deduplicated model class indices.
    pub fn resolve_candidate_indices<S: AsRef<str>>(&self, candidates: &[S]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for c in candidates {
            for idx in self.resolve_one_indices(c.as_ref()) {
                if seen.insert(idx) {
                    out.push(idx);
                }
            }
        }
        out
    }

    /// Resolve caller prior weights (`key -> positive weight`) into `(class_index, ln(weight))` pairs.
    pub fn resolve_prior_log_weights<S: AsRef<str>>(
        &self,
        priors: &[(S, f32)],
    ) -> Vec<(usize, f32)> {
        let mut acc: HashMap<usize, f32> = HashMap::new();
        for (k, v) in priors {
            if *v <= 0.0 || !v.is_finite() {
                continue;
            }
            let targets = self.resolve_one_indices(k.as_ref());
            if targets.is_empty() {
                continue;
            }
            let share = *v / (targets.len() as f32);
            for idx in targets {
                *acc.entry(idx).or_insert(0.0) += share;
            }
        }
        let mut out: Vec<(usize, f32)> = acc
            .into_iter()
            .filter_map(|(idx, w)| {
                if w > 0.0 && w.is_finite() {
                    let lw = w.ln();
                    if lw.is_finite() {
                        return Some((idx, lw));
                    }
                }
                None
            })
            .collect();
        out.sort_unstable_by_key(|&(idx, _)| idx);
        out
    }
}
