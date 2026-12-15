//! Zero-copy `memmap2` loader for `LECT0001` binary model bundles.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;

const MAGIC: &[u8; 8] = b"LECT0001";
const ALIGN: usize = 64;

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

pub struct LectBundle {
    mmap: Mmap,
    data_start: usize,
    pub header: BundleHeader,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorSpan {
    pub byte_start: usize,
    pub elem_len: usize,
}

impl LectBundle {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        // Safety: model file is immutable during inference; validated via magic/header/bounds checks.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("Failed to mmap {}: {e}", path.display()))?
        };
        if mmap.len() < 12 {
            return Err("Bundle file truncated (< 12 bytes)".to_string());
        }
        if &mmap[0..8] != MAGIC {
            return Err("Invalid .lect magic header (expected LECT0001)".to_string());
        }
        let hdr_len = u32::from_le_bytes([mmap[8], mmap[9], mmap[10], mmap[11]]) as usize;
        let hdr_end = 12usize
            .checked_add(hdr_len)
            .ok_or("Header length overflow")?;
        if hdr_end > mmap.len() {
            return Err("Bundle header extends past EOF".to_string());
        }
        let header: BundleHeader = serde_json::from_slice(&mmap[12..hdr_end])
            .map_err(|e| format!("Invalid bundle header JSON: {e}"))?;
        let data_start = (hdr_end + ALIGN - 1) & !(ALIGN - 1);
        if data_start > mmap.len() {
            return Err("Bundle data section starts past EOF".to_string());
        }
        // Validate every tensor slice fits inside mmap and meets alignment
        for (name, td) in &header.tensors {
            let start = data_start
                .checked_add(td.offset)
                .ok_or_else(|| format!("Offset overflow for tensor {name}"))?;
            let end = start
                .checked_add(td.nbytes)
                .ok_or_else(|| format!("Size overflow for tensor {name}"))?;
            if end > mmap.len() {
                return Err(format!("Tensor {name} extends past EOF ({end} > {})", mmap.len()));
            }
            if td.dtype == "f32" && (start % 4 != 0 || td.nbytes % 4 != 0) {
                return Err(format!("Tensor {name} is not 4-byte aligned"));
            }
            if td.dtype == "f16" && (start % 2 != 0 || td.nbytes % 2 != 0) {
                return Err(format!("Tensor {name} is not 2-byte aligned"));
            }
        }
        Ok(Self {
            mmap,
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
        Ok(TensorSpan {
            byte_start: self.data_start + td.offset,
            elem_len: td.nbytes / elem_size,
        })
    }

    #[inline]
    pub fn slice_i8(&self, sp: TensorSpan) -> &[i8] {
        // Safety: validated at open() + span()
        unsafe { std::slice::from_raw_parts(self.mmap.as_ptr().add(sp.byte_start) as *const i8, sp.elem_len) }
    }

    #[inline]
    pub fn slice_u8(&self, sp: TensorSpan) -> &[u8] {
        // Safety: validated at open() + span()
        unsafe { std::slice::from_raw_parts(self.mmap.as_ptr().add(sp.byte_start), sp.elem_len) }
    }

    #[inline]
    pub fn slice_f16(&self, sp: TensorSpan) -> &[u16] {
        // Safety: validated 2-byte alignment & bounds at open() + span()
        unsafe { std::slice::from_raw_parts(self.mmap.as_ptr().add(sp.byte_start) as *const u16, sp.elem_len) }
    }

    #[inline]
    pub fn slice_f32(&self, sp: TensorSpan) -> &[f32] {
        // Safety: validated 4-byte alignment & bounds at open() + span()
        unsafe { std::slice::from_raw_parts(self.mmap.as_ptr().add(sp.byte_start) as *const f32, sp.elem_len) }
    }
}
