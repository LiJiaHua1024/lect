//! Stage-2 native inference: Pre-resolved Length-Invariant LayerNorm Dual-Head ByteCNN with AVX2+FMA.

use crate::bundle::{LectBundle, TensorSpan};
use crate::features::BYTE_PAD_ID;
use crate::simd::{dot_f32, fmadd_slice, layernorm_silu_inplace, silu_inplace};
use crate::stage1::f16_to_f32;

/// Zero-copy mmap f32 tensor OR one-time open-decoded f16->f32 owned weight buffer.
pub enum WeightBuf {
    Mmap(TensorSpan),
    Owned(Vec<f32>),
}

impl WeightBuf {
    fn resolve(bundle: &LectBundle, name: &str) -> Result<Self, String> {
        let td = bundle
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor: {name}"))?;
        if td.dtype == "f32" {
            Ok(Self::Mmap(bundle.span(name, "f32")?))
        } else if td.dtype == "f16" {
            let sp = bundle.span(name, "f16")?;
            let raw = bundle.slice_f16(sp);
            let mut decoded = Vec::with_capacity(raw.len());
            for &bits in raw {
                decoded.push(f16_to_f32(bits));
            }
            Ok(Self::Owned(decoded))
        } else {
            Err(format!("Expected f32 or f16 for {name}, got {}", td.dtype))
        }
    }

    #[inline]
    fn as_slice<'a>(&'a self, bundle: &'a LectBundle) -> &'a [f32] {
        match self {
            Self::Mmap(sp) => bundle.slice_f32(*sp),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn layernorm_inplace(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len();
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum / (n as f32);
    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0f32 / (var / (n as f32) + 1e-5f32).sqrt();
    for i in 0..n {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

pub struct DilatedBlockSpans {
    pub dilation: usize,
    pub dw_w: WeightBuf,
    pub dw_b: TensorSpan,
    pub pw_w: WeightBuf,
    pub pw_b: TensorSpan,
    pub norm_w: TensorSpan,
    pub norm_b: TensorSpan,
}

/// Pre-resolved Stage-2 spans cached once at engine open (zero per-call HashMap/String work).
pub struct Stage2Spans {
    pub embed_w: WeightBuf,
    pub conv3_w: WeightBuf,
    pub conv5_w: WeightBuf,
    pub conv7_w: WeightBuf,
    pub conv_b: TensorSpan,
    pub norm1_w: TensorSpan,
    pub norm1_b: TensorSpan,
    pub blocks: Vec<DilatedBlockSpans>,
    pub attn_w: TensorSpan,
    pub attn_b: f32,
    pub proj_ln_w: TensorSpan,
    pub proj_ln_b: TensorSpan,
    pub proj_w: WeightBuf,
    pub proj_b: TensorSpan,
    pub struct_w: WeightBuf,
    pub struct_b: TensorSpan,
    pub trunk_ln_w: TensorSpan,
    pub trunk_ln_b: TensorSpan,
    pub trunk_w: WeightBuf,
    pub trunk_b: TensorSpan,
    pub cls_w: WeightBuf,
    pub cls_b: TensorSpan,
    pub noise_w: Option<TensorSpan>,
    pub noise_b: f32,
    pub byte_embed_dim: usize,
    pub branch_channels: usize,
    pub cnn_out_dim: usize,
    pub hidden_dim: usize,
    pub struct_dim: usize,
    pub num_classes: usize,
    pub max_bytes: usize,
    pub inv_temp: f32,
}

pub struct Stage2Workspace {
    pub x_pad: Vec<f32>,
    pub h: Vec<f32>,
    pub dw_buf: Vec<f32>,
    pub res_buf: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub pooled: Vec<f32>,
    pub trunk_in: Vec<f32>,
    pub feat: Vec<f32>,
}

impl Default for Stage2Workspace {
    fn default() -> Self {
        Self {
            x_pad: Vec::with_capacity((192 + 6) * 64),
            h: Vec::with_capacity(192 * 384),
            dw_buf: Vec::with_capacity(192 * 384),
            res_buf: Vec::with_capacity(192 * 384),
            attn_scores: Vec::with_capacity(192),
            pooled: Vec::with_capacity(1152),
            trunk_in: Vec::with_capacity(384),
            feat: Vec::with_capacity(320),
        }
    }
}

impl Stage2Spans {
    pub fn resolve(bundle: &LectBundle) -> Result<Option<Self>, String> {
        let meta = match &bundle.header.stage2 {
            Some(m) => m,
            None => return Ok(None),
        };
        let mut blocks = Vec::with_capacity(meta.num_dilated_blocks);
        for i in 0..meta.num_dilated_blocks {
            let dil = *meta.dilations.get(i).unwrap_or(&(1usize << (i + 1)));
            blocks.push(DilatedBlockSpans {
                dilation: dil,
                dw_w: WeightBuf::resolve(bundle, &format!("s2.blk{i}.dw_w"))?,
                dw_b: bundle.span(&format!("s2.blk{i}.dw_b"), "f32")?,
                pw_w: WeightBuf::resolve(bundle, &format!("s2.blk{i}.pw_w"))?,
                pw_b: bundle.span(&format!("s2.blk{i}.pw_b"), "f32")?,
                norm_w: bundle.span(&format!("s2.blk{i}.norm_w"), "f32")?,
                norm_b: bundle.span(&format!("s2.blk{i}.norm_b"), "f32")?,
            });
        }
        let attn_b_sp = bundle.span("s2.attn_b", "f32")?;
        let attn_b = bundle.slice_f32(attn_b_sp)[0];
        let (noise_w, noise_b) = if meta.has_noise_head {
            let nw = bundle.span("s2.noise_w", "f32")?;
            let nb_sp = bundle.span("s2.noise_b", "f32")?;
            (Some(nw), bundle.slice_f32(nb_sp)[0])
        } else {
            (None, 0.0)
        };
        Ok(Some(Self {
            embed_w: WeightBuf::resolve(bundle, "s2.embed_w")?,
            conv3_w: WeightBuf::resolve(bundle, "s2.conv3_w")?,
            conv5_w: WeightBuf::resolve(bundle, "s2.conv5_w")?,
            conv7_w: WeightBuf::resolve(bundle, "s2.conv7_w")?,
            conv_b: bundle.span("s2.conv_b", "f32")?,
            norm1_w: bundle.span("s2.norm1_w", "f32")?,
            norm1_b: bundle.span("s2.norm1_b", "f32")?,
            blocks,
            attn_w: bundle.span("s2.attn_w", "f32")?,
            attn_b,
            proj_ln_w: bundle.span("s2.proj_ln_w", "f32")?,
            proj_ln_b: bundle.span("s2.proj_ln_b", "f32")?,
            proj_w: WeightBuf::resolve(bundle, "s2.proj_w")?,
            proj_b: bundle.span("s2.proj_b", "f32")?,
            struct_w: WeightBuf::resolve(bundle, "s2.struct_w")?,
            struct_b: bundle.span("s2.struct_b", "f32")?,
            trunk_ln_w: bundle.span("s2.trunk_ln_w", "f32")?,
            trunk_ln_b: bundle.span("s2.trunk_ln_b", "f32")?,
            trunk_w: WeightBuf::resolve(bundle, "s2.trunk_w")?,
            trunk_b: bundle.span("s2.trunk_b", "f32")?,
            cls_w: WeightBuf::resolve(bundle, "s2.cls_w")?,
            cls_b: bundle.span("s2.cls_b", "f32")?,
            noise_w,
            noise_b,
            byte_embed_dim: meta.byte_embed_dim,
            branch_channels: meta.branch_channels,
            cnn_out_dim: meta.cnn_out_dim,
            hidden_dim: meta.hidden_dim,
            struct_dim: bundle.header.struct_dim,
            num_classes: bundle.header.num_classes,
            max_bytes: meta.max_bytes,
            inv_temp: 1.0 / meta.temperature,
        }))
    }

    pub fn forward(
        &self,
        bundle: &LectBundle,
        byte_ids: &[u16],
        struct_feats: &[f32],
        ws: &mut Stage2Workspace,
        out_logits: &mut Vec<f32>,
    ) -> Option<f32> {
        let e_dim = self.byte_embed_dim;
        let b_ch = self.branch_channels;
        let c_tot = b_ch * 3;
        let valid_len = byte_ids.iter().take_while(|&&b| b != BYTE_PAD_ID).count();

        ws.pooled.clear();
        ws.pooled.resize(c_tot * 3, 0.0f32);

        if valid_len > 0 {
            let embed_w = self.embed_w.as_slice(bundle);
            let conv3_w = self.conv3_w.as_slice(bundle);
            let conv5_w = self.conv5_w.as_slice(bundle);
            let conv7_w = self.conv7_w.as_slice(bundle);
            let conv_b = bundle.slice_f32(self.conv_b);
            let norm1_w = bundle.slice_f32(self.norm1_w);
            let norm1_b = bundle.slice_f32(self.norm1_b);
            let attn_w = bundle.slice_f32(self.attn_w);

            // 1. Zero-padded embedding lookup
            ws.x_pad.clear();
            ws.x_pad.resize((valid_len + 6) * e_dim, 0.0f32);
            for (t, &b) in byte_ids.iter().enumerate().take(valid_len) {
                let bid = b as usize;
                let src = &embed_w[bid * e_dim..(bid + 1) * e_dim];
                let dst = &mut ws.x_pad[(t + 3) * e_dim..(t + 4) * e_dim];
                dst.copy_from_slice(src);
            }

            // 2. Multi-scale conv3/conv5/conv7 via strided zero-copy sgemm
            ws.h.clear();
            ws.h.resize(valid_len * c_tot, 0.0f32);
            unsafe {
                matrixmultiply::sgemm(
                    valid_len,
                    3 * e_dim,
                    b_ch,
                    1.0,
                    ws.x_pad.as_ptr().add(2 * e_dim),
                    e_dim as isize,
                    1,
                    conv3_w.as_ptr(),
                    b_ch as isize,
                    1,
                    0.0,
                    ws.h.as_mut_ptr(),
                    c_tot as isize,
                    1,
                );
                matrixmultiply::sgemm(
                    valid_len,
                    5 * e_dim,
                    b_ch,
                    1.0,
                    ws.x_pad.as_ptr().add(e_dim),
                    e_dim as isize,
                    1,
                    conv5_w.as_ptr(),
                    b_ch as isize,
                    1,
                    0.0,
                    ws.h.as_mut_ptr().add(b_ch),
                    c_tot as isize,
                    1,
                );
                matrixmultiply::sgemm(
                    valid_len,
                    7 * e_dim,
                    b_ch,
                    1.0,
                    ws.x_pad.as_ptr(),
                    e_dim as isize,
                    1,
                    conv7_w.as_ptr(),
                    b_ch as isize,
                    1,
                    0.0,
                    ws.h.as_mut_ptr().add(2 * b_ch),
                    c_tot as isize,
                    1,
                );
            }

            for t in 0..valid_len {
                let row = &mut ws.h[t * c_tot..(t + 1) * c_tot];
                for c in 0..c_tot {
                    row[c] += conv_b[c];
                }
                layernorm_silu_inplace(row, norm1_w, norm1_b);
            }

            // 3. Stacked residual dilated depthwise-separable conv blocks
            ws.dw_buf.resize(valid_len * c_tot, 0.0f32);
            ws.res_buf.resize(valid_len * c_tot, 0.0f32);
            for blk in &self.blocks {
                let dw_w = blk.dw_w.as_slice(bundle);
                let dw_b = bundle.slice_f32(blk.dw_b);
                let pw_w = blk.pw_w.as_slice(bundle);
                let pw_b = bundle.slice_f32(blk.pw_b);
                let norm_w = bundle.slice_f32(blk.norm_w);
                let norm_b = bundle.slice_f32(blk.norm_b);
                let dil = blk.dilation as isize;

                for t in 0..valid_len {
                    let dst = &mut ws.dw_buf[t * c_tot..(t + 1) * c_tot];
                    dst.copy_from_slice(dw_b);
                    for j in 0..5usize {
                        let src_t = (t as isize) + ((j as isize) - 2) * dil;
                        if src_t >= 0 && (src_t as usize) < valid_len {
                            let s_row = &ws.h[(src_t as usize) * c_tot..((src_t as usize) + 1) * c_tot];
                            let w_row = &dw_w[j * c_tot..(j + 1) * c_tot];
                            fmadd_slice(dst, s_row, w_row);
                        }
                    }
                    silu_inplace(dst);
                }

                unsafe {
                    matrixmultiply::sgemm(
                        valid_len,
                        c_tot,
                        c_tot,
                        1.0,
                        ws.dw_buf.as_ptr(),
                        c_tot as isize,
                        1,
                        pw_w.as_ptr(),
                        c_tot as isize,
                        1,
                        0.0,
                        ws.res_buf.as_mut_ptr(),
                        c_tot as isize,
                        1,
                    );
                }

                for t in 0..valid_len {
                    let h_row = &mut ws.h[t * c_tot..(t + 1) * c_tot];
                    let r_row = &ws.res_buf[t * c_tot..(t + 1) * c_tot];
                    for c in 0..c_tot {
                        h_row[c] += r_row[c] + pw_b[c];
                    }
                    layernorm_silu_inplace(h_row, norm_w, norm_b);
                }
            }

            // 4. Masked Mean + Max + Attention tri-pooling
            let (mean_p, rest) = ws.pooled.split_at_mut(c_tot);
            let (max_p, attn_p) = rest.split_at_mut(c_tot);
            max_p.fill(f32::NEG_INFINITY);

            ws.attn_scores.clear();
            ws.attn_scores.reserve(valid_len);
            let mut max_sc = f32::NEG_INFINITY;
            for t in 0..valid_len {
                let row = &ws.h[t * c_tot..(t + 1) * c_tot];
                for c in 0..c_tot {
                    let v = row[c];
                    mean_p[c] += v;
                    if v > max_p[c] {
                        max_p[c] = v;
                    }
                }
                let sc = dot_f32(row, attn_w) + self.attn_b;
                if sc > max_sc {
                    max_sc = sc;
                }
                ws.attn_scores.push(sc);
            }
            let inv_l = 1.0f32 / (valid_len as f32);
            for v in mean_p.iter_mut() {
                *v *= inv_l;
            }
            let mut sum_exp = 0.0f32;
            for sc in ws.attn_scores.iter_mut() {
                *sc = (*sc - max_sc).exp();
                sum_exp += *sc;
            }
            let inv_exp = 1.0f32 / sum_exp;
            for t in 0..valid_len {
                let w = ws.attn_scores[t] * inv_exp;
                let row = &ws.h[t * c_tot..(t + 1) * c_tot];
                for c in 0..c_tot {
                    attn_p[c] += row[c] * w;
                }
            }
        }

        // 5. Encoder proj + Struct proj + Trunk + Classifier + Noise Head (AVX2 dot + SiLU)
        let proj_ln_w = bundle.slice_f32(self.proj_ln_w);
        let proj_ln_b = bundle.slice_f32(self.proj_ln_b);
        let proj_w = self.proj_w.as_slice(bundle);
        let proj_b = bundle.slice_f32(self.proj_b);
        let struct_w = self.struct_w.as_slice(bundle);
        let struct_b = bundle.slice_f32(self.struct_b);
        let trunk_ln_w = bundle.slice_f32(self.trunk_ln_w);
        let trunk_ln_b = bundle.slice_f32(self.trunk_ln_b);
        let trunk_w = self.trunk_w.as_slice(bundle);
        let trunk_b = bundle.slice_f32(self.trunk_b);
        let cls_w = self.cls_w.as_slice(bundle);
        let cls_b = bundle.slice_f32(self.cls_b);

        layernorm_inplace(&mut ws.pooled, proj_ln_w, proj_ln_b);
        let st_out_dim = struct_b.len();
        ws.trunk_in.clear();
        ws.trunk_in.resize(self.cnn_out_dim + st_out_dim, 0.0f32);
        let p_in = c_tot * 3;
        for o in 0..self.cnn_out_dim {
            let row = &proj_w[o * p_in..(o + 1) * p_in];
            ws.trunk_in[o] = dot_f32(&ws.pooled, row) + proj_b[o];
        }
        let st_in = &struct_feats[..self.struct_dim];
        for o in 0..st_out_dim {
            let row = &struct_w[o * self.struct_dim..(o + 1) * self.struct_dim];
            ws.trunk_in[self.cnn_out_dim + o] = dot_f32(st_in, row) + struct_b[o];
        }
        silu_inplace(&mut ws.trunk_in);

        layernorm_inplace(&mut ws.trunk_in, trunk_ln_w, trunk_ln_b);
        ws.feat.clear();
        ws.feat.resize(self.hidden_dim, 0.0f32);
        let t_in_dim = ws.trunk_in.len();
        for o in 0..self.hidden_dim {
            let row = &trunk_w[o * t_in_dim..(o + 1) * t_in_dim];
            ws.feat[o] = dot_f32(&ws.trunk_in, row) + trunk_b[o];
        }
        silu_inplace(&mut ws.feat);

        out_logits.clear();
        out_logits.resize(self.num_classes, 0.0f32);
        let h_dim = self.hidden_dim;
        for c in 0..self.num_classes {
            let row = &cls_w[c * h_dim..(c + 1) * h_dim];
            out_logits[c] = (dot_f32(&ws.feat, row) + cls_b[c]) * self.inv_temp;
        }

        self.noise_w.map(|nw_sp| {
            let nw = bundle.slice_f32(nw_sp);
            let nl = dot_f32(&ws.feat, nw) + self.noise_b;
            1.0f32 / (1.0f32 + (-nl.clamp(-20.0, 20.0)).exp())
        })
    }
}
