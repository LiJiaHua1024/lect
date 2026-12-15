//! Stage-1 native inference: Pre-resolved INT8 EmbeddingBag + LayerNorm + SiLU 2-layer MLP with AVX2+FMA.

use crate::bundle::{LectBundle, TensorSpan};
use crate::simd::{acc_i8_scaled, acc_u4_scaled, dot_f32, silu_inplace};

/// Branchless IEEE-754 binary16 (f16) -> f32 conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 31 {
        let f32_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f32_exp | (frac << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

pub struct Stage1Workspace {
    pub x: Vec<f32>,
    pub hidden: Vec<f32>,
}

impl Default for Stage1Workspace {
    fn default() -> Self {
        Self {
            x: Vec::with_capacity(128),
            hidden: Vec::with_capacity(256),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum EmbQuant {
    Int8,
    UInt4Asym { emb_min: TensorSpan },
}

/// Pre-resolved tensor spans cached once at engine load (zero per-call HashMap lookups).
pub struct Stage1Spans {
    pub emb_q: TensorSpan,
    pub emb_scale: TensorSpan,
    pub emb_quant: EmbQuant,
    pub in_norm_w: TensorSpan,
    pub in_norm_b: TensorSpan,
    pub fc1_w: TensorSpan,
    pub fc1_b: TensorSpan,
    pub fc2_w: TensorSpan,
    pub fc2_b: TensorSpan,
    pub num_buckets: usize,
    pub embed_dim: usize,
    pub struct_dim: usize,
    pub hidden_dim: usize,
    pub num_classes: usize,
    pub inv_temp: f32,
}

impl Stage1Spans {
    pub fn resolve(bundle: &LectBundle) -> Result<Self, String> {
        let h = &bundle.header;
        let emb_dtype = h
            .tensors
            .get("s1.emb_q")
            .ok_or_else(|| "Missing tensor: s1.emb_q".to_string())?
            .dtype
            .as_str();
        let (emb_q, emb_quant) = match emb_dtype {
            "i8" => (bundle.span("s1.emb_q", "i8")?, EmbQuant::Int8),
            "u4" => {
                if !h.stage1.embed_dim.is_multiple_of(16) {
                    return Err(format!(
                        "u4 stage1 embedding requires embed_dim divisible by 16, got {}",
                        h.stage1.embed_dim
                    ));
                }
                let q = bundle.span("s1.emb_q", "u4")?;
                let emb_min = bundle.span("s1.emb_min", "f16")?;
                (q, EmbQuant::UInt4Asym { emb_min })
            }
            other => return Err(format!("Unsupported s1.emb_q dtype: {other}")),
        };
        Ok(Self {
            emb_q,
            emb_scale: bundle.span("s1.emb_scale", "f16")?,
            emb_quant,
            in_norm_w: bundle.span("s1.in_norm_w", "f32")?,
            in_norm_b: bundle.span("s1.in_norm_b", "f32")?,
            fc1_w: bundle.span("s1.fc1_w", "f32")?,
            fc1_b: bundle.span("s1.fc1_b", "f32")?,
            fc2_w: bundle.span("s1.fc2_w", "f32")?,
            fc2_b: bundle.span("s1.fc2_b", "f32")?,
            num_buckets: h.stage1.num_buckets,
            embed_dim: h.stage1.embed_dim,
            struct_dim: h.struct_dim,
            hidden_dim: h.stage1.hidden_dim,
            num_classes: h.num_classes,
            inv_temp: 1.0 / h.stage1.temperature,
        })
    }

    /// Forward pass computing temperature-scaled logits into `out_logits`.
    pub fn forward(
        &self,
        bundle: &LectBundle,
        hash_ids: &[u32],
        struct_feats: &[f32],
        ws: &mut Stage1Workspace,
        out_logits: &mut Vec<f32>,
    ) {
        let emb_scale = bundle.slice_f16(self.emb_scale);
        let in_norm_w = bundle.slice_f32(self.in_norm_w);
        let in_norm_b = bundle.slice_f32(self.in_norm_b);
        let fc1_w = bundle.slice_f32(self.fc1_w);
        let fc1_b = bundle.slice_f32(self.fc1_b);
        let fc2_w = bundle.slice_f32(self.fc2_w);
        let fc2_b = bundle.slice_f32(self.fc2_b);

        let d_emb = self.embed_dim;
        let d_in = d_emb + self.struct_dim;
        ws.x.clear();
        ws.x.resize(d_in, 0.0f32);

        // 1. Mean-pooled INT8 or packed UINT4-asymmetric EmbeddingBag (AVX2 FMA)
        if !hash_ids.is_empty() {
            let acc = &mut ws.x[..d_emb];
            let inv_n = 1.0f32 / (hash_ids.len() as f32);
            match self.emb_quant {
                EmbQuant::Int8 => {
                    let emb_q = bundle.slice_i8(self.emb_q);
                    for &hid in hash_ids {
                        let idx = hid as usize;
                        let sc = f16_to_f32(emb_scale[idx]);
                        let base = idx * d_emb;
                        acc_i8_scaled(acc, &emb_q[base..base + d_emb], sc);
                    }
                    for a in acc.iter_mut() {
                        *a *= inv_n;
                    }
                }
                EmbQuant::UInt4Asym { emb_min } => {
                    let emb_q = bundle.slice_u8(self.emb_q);
                    let emb_min = bundle.slice_f16(emb_min);
                    let row_bytes = d_emb / 2;
                    let mut sum_min = 0.0f32;
                    for &hid in hash_ids {
                        let idx = hid as usize;
                        let sc = f16_to_f32(emb_scale[idx]);
                        sum_min += f16_to_f32(emb_min[idx]);
                        let base = idx * row_bytes;
                        acc_u4_scaled(acc, &emb_q[base..base + row_bytes], sc);
                    }
                    for a in acc.iter_mut() {
                        *a = (*a + sum_min) * inv_n;
                    }
                }
            }
        }

        // 2. Concatenate struct features & apply LayerNorm(d_in)
        ws.x[d_emb..d_in].copy_from_slice(&struct_feats[..self.struct_dim]);
        let mut mean = 0.0f32;
        for &v in &ws.x {
            mean += v;
        }
        mean /= d_in as f32;
        let mut var = 0.0f32;
        for &v in &ws.x {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var / (d_in as f32) + 1e-5f32).sqrt();
        for i in 0..d_in {
            ws.x[i] = (ws.x[i] - mean) * inv_std * in_norm_w[i] + in_norm_b[i];
        }

        // 3. fc1 + vectorized SiLU
        ws.hidden.clear();
        ws.hidden.resize(self.hidden_dim, 0.0f32);
        for o in 0..self.hidden_dim {
            let row = &fc1_w[o * d_in..(o + 1) * d_in];
            ws.hidden[o] = dot_f32(&ws.x, row) + fc1_b[o];
        }
        silu_inplace(&mut ws.hidden);

        // 4. fc2 + temperature scaling
        out_logits.clear();
        out_logits.resize(self.num_classes, 0.0f32);
        let h_dim = self.hidden_dim;
        for c in 0..self.num_classes {
            let row = &fc2_w[c * h_dim..(c + 1) * h_dim];
            out_logits[c] = (dot_f32(&ws.hidden, row) + fc2_b[c]) * self.inv_temp;
        }
    }
}
