//! Zero-copy `memmap2` loader for `LECT0001` binary model bundles.

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;
use serde::Deserialize;

use crate::features::D_STRUCT;
use crate::sha256::verify_sha256;

const MAGIC: &[u8; 8] = b"LECT0001";
const ALIGN: usize = 64;
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_VERIFIED_BUNDLE_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct TensorDesc {
    pub offset: usize,
    pub nbytes: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Stage1Meta {
    pub num_buckets: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub temperature: f32,
    pub rel_thresh: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct Stage2Meta {
    pub byte_embed_dim: usize,
    pub branch_channels: usize,
    pub cnn_out_dim: usize,
    pub hidden_dim: usize,
    pub num_dilated_blocks: usize,
    pub dilations: Vec<usize>,
    pub has_noise_head: bool,
    pub max_bytes: usize,
    pub temperature: f32,
    pub rel_thresh: f32,
    pub noise_thresh: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CascadeMeta {
    pub tau: f32,
    pub margin: f32,
    pub min_len: usize,
    pub s1_weight: f32,
    pub noise_alpha: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct BundleHeader {
    pub format: String,
    pub version: u32,
    pub model_name: String,
    pub labels: Vec<String>,
    pub num_classes: usize,
    pub struct_dim: usize,
    pub stage1: Stage1Meta,
    pub has_stage2: bool,
    pub stage2: Option<Stage2Meta>,
    pub cascade: CascadeMeta,
    pub tensors: HashMap<String, TensorDesc>,
}

enum BundleStorage {
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(Mmap),
    Owned { words: Vec<u64>, len: usize },
}

impl BundleStorage {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            BundleStorage::Mmap(m) => m.as_ref(),
            BundleStorage::Owned { words, len } => {
                // Safety: `words` has capacity >= ceil(len / 8) u64s, initialized to zero.
                unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, *len) }
            }
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            BundleStorage::Mmap(m) => m.as_ptr(),
            BundleStorage::Owned { words, .. } => words.as_ptr() as *const u8,
        }
    }
}

pub struct LectBundle {
    storage: BundleStorage,
    data_start: usize,
    pub header: BundleHeader,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorSpan {
    pub byte_start: usize,
    pub elem_len: usize,
}

impl LectBundle {
    /// Memory-map a `.lect` bundle file from disk.
    ///
    /// The underlying file must remain immutable (not truncated or modified in place) for the
    /// lifetime of the loaded bundle. Callers operating on untrusted or mutable paths should read
    /// bytes into memory and use [`LectBundle::from_bytes`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        // Safety: model file is immutable during inference; validated via magic/header/bounds checks.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("Failed to mmap {}: {e}", path.display()))?
        };
        Self::from_storage(BundleStorage::Mmap(mmap))
    }

    /// Load and SHA-256 verify a `.lect` bundle from a single open file handle (zero TOCTOU).
    ///
    /// Reads the open file once into an owned 8-byte-aligned memory buffer (avoiding both
    /// verify-then-reopen TOCTOU windows and `mmap` external-truncation UB/SIGBUS), verifies the
    /// exact loaded bytes against `expected_sha256`, and parses the bundle from that buffer.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_verified(path: &Path, expected_sha256: &str) -> Result<Self, String> {
        let mut file =
            File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        let hint_len = file
            .metadata()
            .ok()
            .and_then(|m| usize::try_from(m.len()).ok())
            .unwrap_or(0);
        if hint_len > MAX_VERIFIED_BUNDLE_BYTES {
            return Err(format!(
                "Bundle {} ({hint_len} bytes) exceeds verified load limit ({MAX_VERIFIED_BUNDLE_BYTES} bytes)",
                path.display()
            ));
        }
        // Allocate ONE 8-byte-aligned backing buffer (with >= 1 byte slack for EOF check) so
        // verified loading avoids a second 31 MB allocation and memcpy.
        let init_bytes = hint_len.saturating_add(1).max(64 * 1024);
        let mut words = vec![0u64; init_bytes.div_ceil(8)];
        let mut total = 0usize;
        let mut limited = (&mut file).take((MAX_VERIFIED_BUNDLE_BYTES as u64) + 1);
        loop {
            let cap_bytes = words.len() * 8;
            if total == cap_bytes {
                let new_bytes = cap_bytes
                    .saturating_mul(2)
                    .min(MAX_VERIFIED_BUNDLE_BYTES.saturating_add(8));
                words.resize(new_bytes.div_ceil(8), 0u64);
            }
            // Safety: `words` owns `words.len() * 8` initialized writable bytes.
            let buf = unsafe {
                std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, words.len() * 8)
            };
            let n = limited
                .read(&mut buf[total..])
                .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            total += n;
            if total > MAX_VERIFIED_BUNDLE_BYTES {
                return Err(format!(
                    "Bundle {} exceeds verified load limit ({MAX_VERIFIED_BUNDLE_BYTES} bytes)",
                    path.display()
                ));
            }
        }
        words.truncate(total.div_ceil(8));
        words.shrink_to_fit();
        // Safety: `words` owns at least `total` initialized bytes.
        let raw = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, total) };
        verify_sha256(raw, expected_sha256)?;
        Self::from_storage(BundleStorage::Owned { words, len: total })
    }

    /// Load a `.lect` bundle from in-memory bytes (copied into an 8-byte-aligned buffer).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        if !bytes.is_empty() {
            // Safety: `words` owns at least `bytes.len()` writable bytes.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, bytes.len())
            };
            dst.copy_from_slice(bytes);
        }
        Self::from_storage(BundleStorage::Owned {
            words,
            len: bytes.len(),
        })
    }

    /// Verify in-memory bundle bytes against `expected_sha256` before loading.
    pub fn from_bytes_verified(bytes: &[u8], expected_sha256: &str) -> Result<Self, String> {
        verify_sha256(bytes, expected_sha256)?;
        Self::from_bytes(bytes)
    }

    fn from_storage(storage: BundleStorage) -> Result<Self, String> {
        let raw = storage.as_slice();
        if raw.len() < 12 {
            return Err("Bundle file truncated (< 12 bytes)".to_string());
        }
        if &raw[0..8] != MAGIC {
            return Err("Invalid .lect magic header (expected LECT0001)".to_string());
        }
        let hdr_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        if hdr_len > MAX_HEADER_BYTES {
            return Err(format!(
                "Bundle header length ({hdr_len} bytes) exceeds limit ({MAX_HEADER_BYTES} bytes)"
            ));
        }
        let hdr_end = 12usize
            .checked_add(hdr_len)
            .ok_or("Header length overflow")?;
        if hdr_end > raw.len() {
            return Err("Bundle header extends past EOF".to_string());
        }
        let header: BundleHeader = serde_json::from_slice(&raw[12..hdr_end])
            .map_err(|e| format!("Invalid bundle header JSON: {e}"))?;
        if header.format != "LECT0001" {
            return Err(format!(
                "Unsupported bundle format {:?} (expected \"LECT0001\")",
                header.format
            ));
        }
        if header.version != 1 {
            return Err(format!(
                "Unsupported bundle version {} (expected 1)",
                header.version
            ));
        }
        if header.num_classes == 0 || header.num_classes > u16::MAX as usize {
            return Err(format!(
                "Invalid num_classes {} (expected 1..={})",
                header.num_classes,
                u16::MAX
            ));
        }
        if header.labels.len() != header.num_classes {
            return Err(format!(
                "Header labels length ({}) does not match num_classes ({})",
                header.labels.len(),
                header.num_classes
            ));
        }
        if header.struct_dim == 0 || header.struct_dim > D_STRUCT {
            return Err(format!(
                "Invalid struct_dim {} (expected 1..={D_STRUCT})",
                header.struct_dim
            ));
        }
        if header.has_stage2 != header.stage2.is_some() {
            return Err("Header has_stage2 flag disagrees with stage2 metadata presence".to_string());
        }
        if !header.stage1.temperature.is_finite()
            || header.stage1.temperature <= 0.0
            || !(1.0 / header.stage1.temperature).is_finite()
        {
            return Err(format!(
                "Invalid stage1 temperature {}",
                header.stage1.temperature
            ));
        }
        if !header.stage1.rel_thresh.is_finite()
            || !header.cascade.tau.is_finite()
            || !header.cascade.margin.is_finite()
            || !header.cascade.s1_weight.is_finite()
            || !(0.0..=1.0).contains(&header.cascade.s1_weight)
            || !header.cascade.noise_alpha.is_finite()
            || !(0.0..=1.0).contains(&header.cascade.noise_alpha)
        {
            return Err("Bundle header contains invalid threshold/cascade parameters".to_string());
        }
        let data_start = hdr_end
            .checked_add(ALIGN - 1)
            .ok_or("Header alignment overflow")?
            & !(ALIGN - 1);
        if data_start > raw.len() {
            return Err("Bundle data section starts past EOF".to_string());
        }
        // Validate every tensor slice fits inside buffer and meets alignment
        for (name, td) in &header.tensors {
            let start = data_start
                .checked_add(td.offset)
                .ok_or_else(|| format!("Offset overflow for tensor {name}"))?;
            let end = start
                .checked_add(td.nbytes)
                .ok_or_else(|| format!("Size overflow for tensor {name}"))?;
            if end > raw.len() {
                return Err(format!("Tensor {name} extends past EOF ({end} > {})", raw.len()));
            }
            if td.dtype == "f32" && (start % 4 != 0 || td.nbytes % 4 != 0) {
                return Err(format!("Tensor {name} is not 4-byte aligned"));
            }
            if td.dtype == "f16" && (start % 2 != 0 || td.nbytes % 2 != 0) {
                return Err(format!("Tensor {name} is not 2-byte aligned"));
            }
        }
        Ok(Self {
            storage,
            data_start,
            header,
        })
    }

    pub fn span(&self, name: &str, expected_dtype: &str) -> Result<TensorSpan, String> {
        let td = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor: {name}"))?;
        if td.dtype != expected_dtype {
            return Err(format!("Expected {expected_dtype} for {name}, got {}", td.dtype));
        }
        let elem_size = match expected_dtype {
            "i8" | "u4" => 1,
            "f16" => 2,
            "f32" => 4,
            _ => return Err(format!("Unsupported dtype {expected_dtype}")),
        };
        if td.nbytes % elem_size != 0 {
            return Err(format!(
                "Tensor {name} byte size {} is not divisible by {elem_size}",
                td.nbytes
            ));
        }
        Ok(TensorSpan {
            byte_start: self.data_start + td.offset,
            elem_len: td.nbytes / elem_size,
        })
    }

    pub fn span_exact(
        &self,
        name: &str,
        expected_dtype: &str,
        expected_len: usize,
    ) -> Result<TensorSpan, String> {
        let sp = self.span(name, expected_dtype)?;
        if sp.elem_len != expected_len {
            return Err(format!(
                "Tensor {name} length mismatch: expected {expected_len} {expected_dtype} elements, got {}",
                sp.elem_len
            ));
        }
        Ok(sp)
    }

    #[inline]
    pub fn slice_i8(&self, sp: TensorSpan) -> &[i8] {
        // Safety: validated at open()/from_bytes() + span()
        unsafe {
            std::slice::from_raw_parts(
                self.storage.as_ptr().add(sp.byte_start) as *const i8,
                sp.elem_len,
            )
        }
    }

    #[inline]
    pub fn slice_u8(&self, sp: TensorSpan) -> &[u8] {
        // Safety: validated at open()/from_bytes() + span()
        unsafe { std::slice::from_raw_parts(self.storage.as_ptr().add(sp.byte_start), sp.elem_len) }
    }

    #[inline]
    pub fn slice_f16(&self, sp: TensorSpan) -> &[u16] {
        // Safety: validated 2-byte alignment & bounds at open()/from_bytes() + span()
        unsafe {
            std::slice::from_raw_parts(
                self.storage.as_ptr().add(sp.byte_start) as *const u16,
                sp.elem_len,
            )
        }
    }

    #[inline]
    pub fn slice_f32(&self, sp: TensorSpan) -> &[f32] {
        // Safety: validated 4-byte alignment & bounds at open()/from_bytes() + span()
        unsafe {
            std::slice::from_raw_parts(
                self.storage.as_ptr().add(sp.byte_start) as *const f32,
                sp.elem_len,
            )
        }
    }
}
