//! Stage-2 native inference: Pre-resolved Length-Invariant LayerNorm Dual-Head ByteCNN
//! with AVX2+FMA fused operators & dynamic INT8 `VPMADDUBSW` GEMM/GEMV acceleration.

use crate::bundle::{LectBundle, TensorSpan};
use crate::features::BYTE_PAD_ID;
use crate::qgemm::{
    PackedI8Matrix, QuantizedByteEmbed, gemm_u7_i8_strided, gemv_u7_i8_bias_scale,
};
use crate::simd::{
    add_bias_layernorm_silu_rows, add_res_bias_layernorm_silu_rows, dot_f32,
    dw_conv5_silu_quantize_u7_rows, dw_conv5_silu_rows, gemv_f32_bias_scale, has_fast_qgemm,
    layernorm_f32_inplace, silu_inplace, tri_pool_rows,
};
use crate::stage1::f16_to_f32;

/// Zero-copy mmap f32 tensor OR one-time open-decoded f16->f32 owned weight buffer.
pub enum WeightBuf {
    Mmap(TensorSpan),
    Owned(Vec<f32>),
}

impl WeightBuf {
    fn resolve(bundle: &LectBundle, name: &str, expected_len: usize) -> Result<Self, String> {
        let td = bundle
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor: {name}"))?;
        if td.dtype == "f32" {
            Ok(Self::Mmap(bundle.span_exact(name, "f32", expected_len)?))
        } else if td.dtype == "f16" {
            let sp = bundle.span_exact(name, "f16", expected_len)?;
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

/// Dense matrix weight stored as cache-friendly packed INT8 on AVX2 CPUs (4× less RAM + faster GEMM)
/// or portable FP32 on non-AVX2 architectures.
pub enum DenseWeight {
    PackedI8(PackedI8Matrix),
    Float32(WeightBuf),
}

impl DenseWeight {
    fn resolve_kn(bundle: &LectBundle, name: &str, k: usize, n: usize, use_i8: bool) -> Result<Self, String> {
        let expected = k
            .checked_mul(n)
            .ok_or_else(|| format!("Tensor {name} shape {k}x{n} overflow"))?;
        let wb = WeightBuf::resolve(bundle, name, expected)?;
        if use_i8 {
            Ok(Self::PackedI8(PackedI8Matrix::from_kn_f32(wb.as_slice(bundle), k, n)))
        } else {
            Ok(Self::Float32(wb))
        }
    }

    fn resolve_nk(bundle: &LectBundle, name: &str, n: usize, k: usize, use_i8: bool) -> Result<Self, String> {
        let expected = n
            .checked_mul(k)
            .ok_or_else(|| format!("Tensor {name} shape {n}x{k} overflow"))?;
        let wb = WeightBuf::resolve(bundle, name, expected)?;
        if use_i8 {
            Ok(Self::PackedI8(PackedI8Matrix::from_nk_f32(wb.as_slice(bundle), n, k)))
        } else {
            Ok(Self::Float32(wb))
        }
    }
}

pub enum EmbedTable {
    QuantizedU7(QuantizedByteEmbed),
    Float32(WeightBuf),
}

pub struct DilatedBlockSpans {
    pub dilation: usize,
    pub dw_w: WeightBuf,
    pub dw_b: TensorSpan,
    pub pw_w: DenseWeight,
    pub pw_b: TensorSpan,
    pub norm_w: TensorSpan,
    pub norm_b: TensorSpan,
}

/// Pre-resolved Stage-2 spans cached once at engine open (zero per-call HashMap/String work).
pub struct Stage2Spans {
    pub embed_w: EmbedTable,
    pub conv3_w: DenseWeight,
    pub conv5_w: DenseWeight,
    pub conv7_w: DenseWeight,
    pub conv_b: TensorSpan,
    pub norm1_w: TensorSpan,
    pub norm1_b: TensorSpan,
    pub blocks: Vec<DilatedBlockSpans>,
    pub attn_w: TensorSpan,
    pub attn_b: f32,
    pub proj_ln_w: TensorSpan,
    pub proj_ln_b: TensorSpan,
    pub proj_w: DenseWeight,
    pub proj_b: TensorSpan,
    pub struct_w: WeightBuf,
    pub struct_b: TensorSpan,
    pub trunk_ln_w: TensorSpan,
    pub trunk_ln_b: TensorSpan,
    pub trunk_w: DenseWeight,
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
    pub x_pad_u8: Vec<u8>,
    pub h: Vec<f32>,
    pub dw_buf: Vec<f32>,
    pub res_buf: Vec<f32>,
    pub a_q: Vec<u8>,
    pub a_min: Vec<f32>,
    pub a_scale: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub pooled: Vec<f32>,
    pub trunk_in: Vec<f32>,
    pub feat: Vec<f32>,
    pub gemv_q: Vec<u8>,
}

impl Default for Stage2Workspace {
    fn default() -> Self {
        Self {
            x_pad: Vec::with_capacity((192 + 6) * 64),
            x_pad_u8: Vec::with_capacity((192 + 6) * 64),
            h: Vec::with_capacity(192 * 480),
            dw_buf: Vec::with_capacity(480),
            res_buf: Vec::with_capacity(192 * 480),
            a_q: Vec::with_capacity(192 * 480),
            a_min: Vec::with_capacity(192),
            a_scale: Vec::with_capacity(192),
            attn_scores: Vec::with_capacity(192),
            pooled: Vec::with_capacity(1440),
            trunk_in: Vec::with_capacity(384),
            feat: Vec::with_capacity(320),
            gemv_q: Vec::with_capacity(1440),
        }
    }
}

impl Stage2Spans {
    pub fn resolve(bundle: &LectBundle) -> Result<Option<Self>, String> {
        let meta = match &bundle.header.stage2 {
            Some(m) => m,
            None => return Ok(None),
        };
        if meta.byte_embed_dim == 0
            || meta.branch_channels == 0
            || meta.cnn_out_dim == 0
            || meta.hidden_dim == 0
            || meta.max_bytes == 0
            || meta.max_bytes > 65_536
            || meta.num_dilated_blocks > 32
        {
            return Err(format!(
                "Invalid stage2 dimensions (embed={}, branch={}, cnn_out={}, hidden={}, max_bytes={}, blocks={})",
                meta.byte_embed_dim,
                meta.branch_channels,
                meta.cnn_out_dim,
                meta.hidden_dim,
                meta.max_bytes,
                meta.num_dilated_blocks
            ));
        }
        if !meta.temperature.is_finite()
            || meta.temperature <= 0.0
            || !(1.0 / meta.temperature).is_finite()
            || !meta.rel_thresh.is_finite()
            || !meta.noise_thresh.is_finite()
        {
            return Err("Invalid stage2 temperature or threshold parameters".to_string());
        }
        let use_i8 = has_fast_qgemm();
        let use_i8_stem = use_i8;
        let e_dim = meta.byte_embed_dim;
        let b_ch = meta.branch_channels;
        let c_tot = b_ch.checked_mul(3).ok_or("stage2 c_tot overflow")?;
        let c_tot_3 = c_tot.checked_mul(3).ok_or("stage2 pooled dim overflow")?;
        let dw_len = c_tot.checked_mul(5).ok_or("stage2 dw_w size overflow")?;
        let struct_b = bundle.span("s2.struct_b", "f32")?;
        let st_out_dim = struct_b.elem_len;
        if st_out_dim == 0 {
            return Err("s2.struct_b must be non-empty".to_string());
        }
        let struct_w_len = st_out_dim
            .checked_mul(bundle.header.struct_dim)
            .ok_or("s2.struct_w size overflow")?;
        let trunk_in_dim = meta
            .cnn_out_dim
            .checked_add(st_out_dim)
            .ok_or("stage2 trunk_in_dim overflow")?;
        let cls_w_len = bundle
            .header
            .num_classes
            .checked_mul(meta.hidden_dim)
            .ok_or("s2.cls_w size overflow")?;
        let embed_rows = (BYTE_PAD_ID as usize) + 1;
        let embed_len = embed_rows
            .checked_mul(e_dim)
            .ok_or("s2.embed_w size overflow")?;
        let k3 = e_dim.checked_mul(3).ok_or("s2.conv3_w dim overflow")?;
        let k5 = e_dim.checked_mul(5).ok_or("s2.conv5_w dim overflow")?;
        let k7 = e_dim.checked_mul(7).ok_or("s2.conv7_w dim overflow")?;
        if k7 > 131_072 || c_tot_3 > 131_072 || trunk_in_dim > 131_072 || meta.hidden_dim > 131_072
        {
            return Err("stage2 GEMM/GEMV dimension exceeds safe INT8 accumulator bound".to_string());
        }

        let mut blocks = Vec::with_capacity(meta.num_dilated_blocks);
        for i in 0..meta.num_dilated_blocks {
            let dil = match meta.dilations.get(i).copied() {
                Some(d) => d,
                None => 1usize
                    .checked_shl((i + 1) as u32)
                    .ok_or_else(|| format!("Default dilation shift overflow at block {i}"))?,
            };
            if dil == 0 || dil > 65_536 {
                return Err(format!("Invalid stage2 block {i} dilation: {dil}"));
            }
            blocks.push(DilatedBlockSpans {
                dilation: dil,
                dw_w: WeightBuf::resolve(bundle, &format!("s2.blk{i}.dw_w"), dw_len)?,
                dw_b: bundle.span_exact(&format!("s2.blk{i}.dw_b"), "f32", c_tot)?,
                pw_w: DenseWeight::resolve_kn(bundle, &format!("s2.blk{i}.pw_w"), c_tot, c_tot, use_i8)?,
                pw_b: bundle.span_exact(&format!("s2.blk{i}.pw_b"), "f32", c_tot)?,
                norm_w: bundle.span_exact(&format!("s2.blk{i}.norm_w"), "f32", c_tot)?,
                norm_b: bundle.span_exact(&format!("s2.blk{i}.norm_b"), "f32", c_tot)?,
            });
        }
        let attn_b_sp = bundle.span_exact("s2.attn_b", "f32", 1)?;
        let attn_b = bundle.slice_f32(attn_b_sp)[0];
        if !attn_b.is_finite() {
            return Err("s2.attn_b must be finite".to_string());
        }
        let (noise_w, noise_b) = if meta.has_noise_head {
            let nw = bundle.span_exact("s2.noise_w", "f32", meta.hidden_dim)?;
            let nb_sp = bundle.span_exact("s2.noise_b", "f32", 1)?;
            let nb = bundle.slice_f32(nb_sp)[0];
            if !nb.is_finite() {
                return Err("s2.noise_b must be finite".to_string());
            }
            (Some(nw), nb)
        } else {
            (None, 0.0)
        };

        let embed_wb = WeightBuf::resolve(bundle, "s2.embed_w", embed_len)?;
        let embed_w = if use_i8_stem {
            EmbedTable::QuantizedU7(QuantizedByteEmbed::from_f32(embed_wb.as_slice(bundle)))
        } else {
            EmbedTable::Float32(embed_wb)
        };

        Ok(Some(Self {
            embed_w,
            conv3_w: DenseWeight::resolve_kn(bundle, "s2.conv3_w", k3, b_ch, use_i8_stem)?,
            conv5_w: DenseWeight::resolve_kn(bundle, "s2.conv5_w", k5, b_ch, use_i8_stem)?,
            conv7_w: DenseWeight::resolve_kn(bundle, "s2.conv7_w", k7, b_ch, use_i8_stem)?,
            conv_b: bundle.span_exact("s2.conv_b", "f32", c_tot)?,
            norm1_w: bundle.span_exact("s2.norm1_w", "f32", c_tot)?,
            norm1_b: bundle.span_exact("s2.norm1_b", "f32", c_tot)?,
            blocks,
            attn_w: bundle.span_exact("s2.attn_w", "f32", c_tot)?,
            attn_b,
            proj_ln_w: bundle.span_exact("s2.proj_ln_w", "f32", c_tot_3)?,
            proj_ln_b: bundle.span_exact("s2.proj_ln_b", "f32", c_tot_3)?,
            proj_w: DenseWeight::resolve_nk(bundle, "s2.proj_w", meta.cnn_out_dim, c_tot_3, use_i8)?,
            proj_b: bundle.span_exact("s2.proj_b", "f32", meta.cnn_out_dim)?,
            struct_w: WeightBuf::resolve(bundle, "s2.struct_w", struct_w_len)?,
            struct_b,
            trunk_ln_w: bundle.span_exact("s2.trunk_ln_w", "f32", trunk_in_dim)?,
            trunk_ln_b: bundle.span_exact("s2.trunk_ln_b", "f32", trunk_in_dim)?,
            trunk_w: DenseWeight::resolve_nk(
                bundle,
                "s2.trunk_w",
                meta.hidden_dim,
                trunk_in_dim,
                use_i8,
            )?,
            trunk_b: bundle.span_exact("s2.trunk_b", "f32", meta.hidden_dim)?,
            cls_w: WeightBuf::resolve(bundle, "s2.cls_w", cls_w_len)?,
            cls_b: bundle.span_exact("s2.cls_b", "f32", bundle.header.num_classes)?,
            noise_w,
            noise_b,
            byte_embed_dim: e_dim,
            branch_channels: b_ch,
            cnn_out_dim: meta.cnn_out_dim,
            hidden_dim: meta.hidden_dim,
            struct_dim: bundle.header.struct_dim,
            num_classes: bundle.header.num_classes,
            max_bytes: meta.max_bytes,
            inv_temp: 1.0 / meta.temperature,
        }))
    }

    #[inline]
    fn run_stem(&self, bundle: &LectBundle, byte_ids: &[u16], valid_len: usize, ws: &mut Stage2Workspace) {
        let e_dim = self.byte_embed_dim;
        let b_ch = self.branch_channels;
        let c_tot = b_ch * 3;
        let h_len = valid_len * c_tot;
        ws.h.resize(h_len, 0.0f32);

        match (&self.embed_w, &self.conv3_w, &self.conv5_w, &self.conv7_w) {
            (
                EmbedTable::QuantizedU7(eq),
                DenseWeight::PackedI8(c3),
                DenseWeight::PackedI8(c5),
                DenseWeight::PackedI8(c7),
            ) => {
                let x_len = (valid_len + 6) * e_dim;
                // Keep 4 trailing zero-code slack bytes so 4-byte SIMD k_pad reads stay in bounds
                // even when e_dim is not a multiple of 4.
                ws.x_pad_u8.resize(x_len + 4, eq.zero_q);
                ws.x_pad_u8[..3 * e_dim].fill(eq.zero_q);
                ws.x_pad_u8[(valid_len + 3) * e_dim..x_len + 4].fill(eq.zero_q);
                for (t, &b) in byte_ids.iter().enumerate().take(valid_len) {
                    let bid = b as usize;
                    ws.x_pad_u8[(t + 3) * e_dim..(t + 4) * e_dim]
                        .copy_from_slice(&eq.table_q[bid * e_dim..(bid + 1) * e_dim]);
                }
                let a_min = eq.a_min;
                let a_sc = eq.a_scale;
                unsafe {
                    gemm_u7_i8_strided(
                        valid_len,
                        ws.x_pad_u8.as_ptr().add(2 * e_dim),
                        e_dim,
                        &a_min,
                        &a_sc,
                        0,
                        c3,
                        ws.h.as_mut_ptr(),
                        c_tot,
                    );
                    gemm_u7_i8_strided(
                        valid_len,
                        ws.x_pad_u8.as_ptr().add(e_dim),
                        e_dim,
                        &a_min,
                        &a_sc,
                        0,
                        c5,
                        ws.h.as_mut_ptr().add(b_ch),
                        c_tot,
                    );
                    gemm_u7_i8_strided(
                        valid_len,
                        ws.x_pad_u8.as_ptr(),
                        e_dim,
                        &a_min,
                        &a_sc,
                        0,
                        c7,
                        ws.h.as_mut_ptr().add(2 * b_ch),
                        c_tot,
                    );
                }
            }
            (
                EmbedTable::Float32(ew),
                DenseWeight::Float32(c3),
                DenseWeight::Float32(c5),
                DenseWeight::Float32(c7),
            ) => {
                let embed_w = ew.as_slice(bundle);
                let conv3_w = c3.as_slice(bundle);
                let conv5_w = c5.as_slice(bundle);
                let conv7_w = c7.as_slice(bundle);
                let x_len = (valid_len + 6) * e_dim;
                ws.x_pad.resize(x_len, 0.0f32);
                ws.x_pad[..3 * e_dim].fill(0.0);
                ws.x_pad[(valid_len + 3) * e_dim..x_len].fill(0.0);
                for (t, &b) in byte_ids.iter().enumerate().take(valid_len) {
                    let bid = b as usize;
                    ws.x_pad[(t + 3) * e_dim..(t + 4) * e_dim]
                        .copy_from_slice(&embed_w[bid * e_dim..(bid + 1) * e_dim]);
                }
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
            }
            _ => unreachable!("Stem embed and conv weights share quantization mode"),
        }
    }

    #[inline]
    fn run_dw_and_pw(
        &self,
        bundle: &LectBundle,
        blk: &DilatedBlockSpans,
        valid_len: usize,
        c_tot: usize,
        ws: &mut Stage2Workspace,
    ) {
        let dw_w = blk.dw_w.as_slice(bundle);
        let dw_b = bundle.slice_f32(blk.dw_b);
        let h_len = valid_len * c_tot;
        match &blk.pw_w {
            DenseWeight::PackedI8(pm) => {
                // Fused L1-pinned dw_conv5 + SiLU + u7 quantization (zero 368 KB dw_buf L2 round-trip!)
                dw_conv5_silu_quantize_u7_rows(
                    &ws.h[..h_len],
                    dw_w,
                    dw_b,
                    valid_len,
                    c_tot,
                    pm.k_pad,
                    blk.dilation,
                    &mut ws.dw_buf,
                    &mut ws.a_q,
                    &mut ws.a_min,
                    &mut ws.a_scale,
                );
                unsafe {
                    gemm_u7_i8_strided(
                        valid_len,
                        ws.a_q.as_ptr(),
                        pm.k_pad,
                        ws.a_min.as_ptr(),
                        ws.a_scale.as_ptr(),
                        1,
                        pm,
                        ws.res_buf.as_mut_ptr(),
                        c_tot,
                    );
                }
            }
            DenseWeight::Float32(wb) => {
                ws.dw_buf.resize(h_len, 0.0f32);
                dw_conv5_silu_rows(
                    &ws.h[..h_len],
                    dw_w,
                    dw_b,
                    &mut ws.dw_buf[..h_len],
                    valid_len,
                    c_tot,
                    blk.dilation,
                );
                let w = wb.as_slice(bundle);
                unsafe {
                    matrixmultiply::sgemm(
                        valid_len,
                        c_tot,
                        c_tot,
                        1.0,
                        ws.dw_buf.as_ptr(),
                        c_tot as isize,
                        1,
                        w.as_ptr(),
                        c_tot as isize,
                        1,
                        0.0,
                        ws.res_buf.as_mut_ptr(),
                        c_tot as isize,
                        1,
                    );
                }
            }
        }
    }

    #[inline]
    fn run_head(
        &self,
        bundle: &LectBundle,
        struct_feats: &[f32],
        c_tot: usize,
        ws: &mut Stage2Workspace,
        out_logits: &mut Vec<f32>,
    ) -> Option<f32> {
        let proj_ln_w = bundle.slice_f32(self.proj_ln_w);
        let proj_ln_b = bundle.slice_f32(self.proj_ln_b);
        let proj_b = bundle.slice_f32(self.proj_b);
        let struct_w = self.struct_w.as_slice(bundle);
        let struct_b = bundle.slice_f32(self.struct_b);
        let trunk_ln_w = bundle.slice_f32(self.trunk_ln_w);
        let trunk_ln_b = bundle.slice_f32(self.trunk_ln_b);
        let trunk_b = bundle.slice_f32(self.trunk_b);
        let cls_w = self.cls_w.as_slice(bundle);
        let cls_b = bundle.slice_f32(self.cls_b);

        layernorm_f32_inplace(&mut ws.pooled[..c_tot * 3], proj_ln_w, proj_ln_b);
        let st_out_dim = struct_b.len();
        ws.trunk_in.resize(self.cnn_out_dim + st_out_dim, 0.0f32);
        match &self.proj_w {
            DenseWeight::PackedI8(pm) => {
                gemv_u7_i8_bias_scale(
                    &ws.pooled[..c_tot * 3],
                    pm,
                    proj_b,
                    &mut ws.trunk_in[..self.cnn_out_dim],
                    1.0,
                    &mut ws.gemv_q,
                );
            }
            DenseWeight::Float32(wb) => {
                gemv_f32_bias_scale(
                    &ws.pooled[..c_tot * 3],
                    wb.as_slice(bundle),
                    proj_b,
                    &mut ws.trunk_in[..self.cnn_out_dim],
                    1.0,
                );
            }
        }
        gemv_f32_bias_scale(
            &struct_feats[..self.struct_dim],
            struct_w,
            struct_b,
            &mut ws.trunk_in[self.cnn_out_dim..self.cnn_out_dim + st_out_dim],
            1.0,
        );
        silu_inplace(&mut ws.trunk_in);

        layernorm_f32_inplace(&mut ws.trunk_in, trunk_ln_w, trunk_ln_b);
        ws.feat.resize(self.hidden_dim, 0.0f32);
        match &self.trunk_w {
            DenseWeight::PackedI8(pm) => {
                gemv_u7_i8_bias_scale(&ws.trunk_in, pm, trunk_b, &mut ws.feat, 1.0, &mut ws.gemv_q);
            }
            DenseWeight::Float32(wb) => {
                gemv_f32_bias_scale(&ws.trunk_in, wb.as_slice(bundle), trunk_b, &mut ws.feat, 1.0);
            }
        }
        silu_inplace(&mut ws.feat);

        out_logits.resize(self.num_classes, 0.0f32);
        gemv_f32_bias_scale(&ws.feat, cls_w, cls_b, out_logits, self.inv_temp);

        self.noise_w.map(|nw_sp| {
            let nw = bundle.slice_f32(nw_sp);
            let nl = dot_f32(&ws.feat, nw) + self.noise_b;
            1.0f32 / (1.0f32 + (-nl.clamp(-20.0, 20.0)).exp())
        })
    }

    pub fn forward(
        &self,
        bundle: &LectBundle,
        byte_ids: &[u16],
        struct_feats: &[f32],
        ws: &mut Stage2Workspace,
        out_logits: &mut Vec<f32>,
    ) -> Option<f32> {
        let c_tot = self.branch_channels * 3;
        let valid_len = byte_ids.iter().take_while(|&&b| b != BYTE_PAD_ID).count();
        ws.pooled.resize(c_tot * 3, 0.0f32);

        if valid_len > 0 {
            let conv_b = bundle.slice_f32(self.conv_b);
            let norm1_w = bundle.slice_f32(self.norm1_w);
            let norm1_b = bundle.slice_f32(self.norm1_b);
            let attn_w = bundle.slice_f32(self.attn_w);
            let h_len = valid_len * c_tot;

            // 1-2. Stem embed + conv3/5/7 + fused bias/LN/SiLU
            self.run_stem(bundle, byte_ids, valid_len, ws);
            add_bias_layernorm_silu_rows(&mut ws.h[..h_len], valid_len, c_tot, conv_b, norm1_w, norm1_b);

            // 3. Stacked residual dilated depthwise-separable conv blocks
            ws.res_buf.resize(h_len, 0.0f32);
            for blk in &self.blocks {
                let pw_b = bundle.slice_f32(blk.pw_b);
                let norm_w = bundle.slice_f32(blk.norm_w);
                let norm_b = bundle.slice_f32(blk.norm_b);

                self.run_dw_and_pw(bundle, blk, valid_len, c_tot, ws);
                add_res_bias_layernorm_silu_rows(
                    &mut ws.h[..h_len],
                    &ws.res_buf[..h_len],
                    valid_len,
                    c_tot,
                    pw_b,
                    norm_w,
                    norm_b,
                );
            }

            // 4. Fused AVX2 Mean + Max + Attention tri-pooling
            tri_pool_rows(
                &ws.h[..h_len],
                attn_w,
                self.attn_b,
                valid_len,
                c_tot,
                &mut ws.attn_scores,
                &mut ws.pooled[..c_tot * 3],
            );
        } else {
            ws.pooled[..c_tot * 3].fill(0.0);
        }

        self.run_head(bundle, struct_feats, c_tot, ws, out_logits)
    }
}
