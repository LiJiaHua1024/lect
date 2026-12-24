//! Stage-1 native inference: Pre-resolved INT8 EmbeddingBag + LayerNorm + SiLU 2-layer MLP with AVX2+FMA.

use crate::bundle::{LectBundle, TensorSpan};
use crate::qgemm::{PackedI8Matrix, gemv_u7_i8_bias_scale};
use crate::simd::{
    emb_bag_i8_mean, emb_bag_u4_mean, gemv_f32_bias_scale, has_fast_qgemm, layernorm_f32_inplace,
    silu_inplace,
};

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
    pub q_buf: Vec<u8>,
}

impl Default for Stage1Workspace {
    fn default() -> Self {
        Self {
            x: Vec::with_capacity(128),
            hidden: Vec::with_capacity(256),
            q_buf: Vec::with_capacity(256),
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
    pub fc1_q: Option<PackedI8Matrix>,
    pub fc2_w: TensorSpan,
    pub fc2_b: TensorSpan,
    pub fc2_q: Option<PackedI8Matrix>,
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
        if h.stage1.embed_dim == 0 || h.stage1.hidden_dim == 0 {
            return Err(format!(
                "stage1 dimensions must be non-zero (embed_dim={}, hidden_dim={})",
                h.stage1.embed_dim, h.stage1.hidden_dim
            ));
        }
        if !h.stage1.num_buckets.is_power_of_two() {
            return Err(format!(
                "stage1 num_buckets must be power of two, got {}",
                h.stage1.num_buckets
            ));
        }
        let d_in = h
            .stage1
            .embed_dim
            .checked_add(h.struct_dim)
            .ok_or("stage1 input dimension overflow")?;
        if d_in > 131_072 || h.stage1.hidden_dim > 131_072 {
            return Err(format!(
                "stage1 GEMV dimension exceeds safe INT8 accumulator bound (d_in={d_in}, hidden_dim={})",
                h.stage1.hidden_dim
            ));
        }
        let emb_dtype = h
            .tensors
            .get("s1.emb_q")
            .ok_or_else(|| "Missing tensor: s1.emb_q".to_string())?
            .dtype
            .as_str();
        let (emb_q, emb_quant) = match emb_dtype {
            "i8" => {
                let need = h
                    .stage1
                    .num_buckets
                    .checked_mul(h.stage1.embed_dim)
                    .ok_or("s1.emb_q (i8) size overflow")?;
                (bundle.span_exact("s1.emb_q", "i8", need)?, EmbQuant::Int8)
            }
            "u4" => {
                if h.stage1.embed_dim % 16 != 0 {
                    return Err(format!(
                        "u4 stage1 embedding requires embed_dim divisible by 16, got {}",
                        h.stage1.embed_dim
                    ));
                }
                let need = h
                    .stage1
                    .num_buckets
                    .checked_mul(h.stage1.embed_dim / 2)
                    .ok_or("s1.emb_q (u4) size overflow")?;
                let q = bundle.span_exact("s1.emb_q", "u4", need)?;
                let emb_min = bundle.span_exact("s1.emb_min", "f16", h.stage1.num_buckets)?;
                (q, EmbQuant::UInt4Asym { emb_min })
            }
            other => return Err(format!("Unsupported s1.emb_q dtype: {other}")),
        };
        let emb_scale = bundle.span_exact("s1.emb_scale", "f16", h.stage1.num_buckets)?;
        let in_norm_w = bundle.span_exact("s1.in_norm_w", "f32", d_in)?;
        let in_norm_b = bundle.span_exact("s1.in_norm_b", "f32", d_in)?;
        let fc1_len = h
            .stage1
            .hidden_dim
            .checked_mul(d_in)
            .ok_or("s1.fc1_w size overflow")?;
        let fc1_w = bundle.span_exact("s1.fc1_w", "f32", fc1_len)?;
        let fc1_b = bundle.span_exact("s1.fc1_b", "f32", h.stage1.hidden_dim)?;
        let fc2_len = h
            .num_classes
            .checked_mul(h.stage1.hidden_dim)
            .ok_or("s1.fc2_w size overflow")?;
        let fc2_w = bundle.span_exact("s1.fc2_w", "f32", fc2_len)?;
        let fc2_b = bundle.span_exact("s1.fc2_b", "f32", h.num_classes)?;
        let use_i8 = has_fast_qgemm();
        let fc1_q = if use_i8 {
            Some(PackedI8Matrix::from_nk_f32(
                bundle.slice_f32(fc1_w),
                h.stage1.hidden_dim,
                d_in,
            ))
        } else {
            None
        };
        let fc2_q = if use_i8 {
            Some(PackedI8Matrix::from_nk_f32(
                bundle.slice_f32(fc2_w),
                h.num_classes,
                h.stage1.hidden_dim,
            ))
        } else {
            None
        };
        Ok(Self {
            emb_q,
            emb_scale,
            emb_quant,
            in_norm_w,
            in_norm_b,
            fc1_w,
            fc1_b,
            fc1_q,
            fc2_w,
            fc2_b,
            fc2_q,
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
        ws.x.resize(d_in, 0.0f32);

        // 1. Register-pinned mean-pooled INT8 or UINT4-asymmetric EmbeddingBag (AVX2+FMA+F16C)
        match self.emb_quant {
            EmbQuant::Int8 => {
                emb_bag_i8_mean(
                    &mut ws.x[..d_emb],
                    hash_ids,
                    bundle.slice_i8(self.emb_q),
                    emb_scale,
                    f16_to_f32,
                );
            }
            EmbQuant::UInt4Asym { emb_min } => {
                emb_bag_u4_mean(
                    &mut ws.x[..d_emb],
                    hash_ids,
                    bundle.slice_u8(self.emb_q),
                    emb_scale,
                    bundle.slice_f16(emb_min),
                    f16_to_f32,
                );
            }
        }

        // 2. Concatenate struct features & apply vectorized LayerNorm(d_in)
        ws.x[d_emb..d_in].copy_from_slice(&struct_feats[..self.struct_dim]);
        layernorm_f32_inplace(&mut ws.x[..d_in], in_norm_w, in_norm_b);

        // 3. fc1 + vectorized SiLU (L1-resident INT8 VPMADDUBSW or FP32 AVX2)
        ws.hidden.resize(self.hidden_dim, 0.0f32);
        if let Some(ref q1) = self.fc1_q {
            gemv_u7_i8_bias_scale(&ws.x[..d_in], q1, fc1_b, &mut ws.hidden, 1.0, &mut ws.q_buf);
        } else {
            gemv_f32_bias_scale(&ws.x[..d_in], fc1_w, fc1_b, &mut ws.hidden, 1.0);
        }
        silu_inplace(&mut ws.hidden);

        // 4. fc2 + temperature scaling
        out_logits.resize(self.num_classes, 0.0f32);
        if let Some(ref q2) = self.fc2_q {
            gemv_u7_i8_bias_scale(&ws.hidden, q2, fc2_b, out_logits, self.inv_temp, &mut ws.q_buf);
        } else {
            gemv_f32_bias_scale(&ws.hidden, fc2_w, fc2_b, out_logits, self.inv_temp);
        }
    }
}
