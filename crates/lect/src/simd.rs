//! Runtime-dispatched AVX2+FMA, ARM64 NEON, and WebAssembly `simd128` microkernels
//! with clean portable scalar fallbacks.

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
use std::sync::OnceLock;

#[inline]
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), allow(dead_code))]
pub fn has_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn has_aarch64_dotprod() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Whether this CPU supports hardware-accelerated packed `u7 x i8` GEMM/GEMV.
#[inline]
pub fn has_fast_qgemm() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        has_avx2_fma()
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        true
    }
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        false
    }
}

#[inline]
#[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), allow(dead_code))]
pub fn has_avx2_fma_f16c() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static FLAG: OnceLock<bool> = OnceLock::new();
        *FLAG.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
pub fn silu_scalar(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    x / (1.0 + (-xc).exp())
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && a.len() >= 16 {
        return unsafe { dot_f32_avx2(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if a.len() >= 8 {
        return unsafe { crate::simd_neon::dot_f32_neon(a, b) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if a.len() >= 8 {
        return unsafe { crate::simd_wasm::dot_f32_wasm(a, b) };
    }
    dot_f32_scalar(a, b)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let k = i * 4;
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for k in (chunks * 4)..n {
        sum += a[k] * b[k];
    }
    sum
}

/// Accumulate `acc[i] += (row_i8[i] as f32) * scale` across `acc.len()`.
#[inline]
pub fn acc_i8_scaled(acc: &mut [f32], row: &[i8], scale: f32) {
    debug_assert_eq!(acc.len(), row.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && acc.len() >= 8 {
        unsafe { acc_i8_scaled_avx2(acc, row, scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if acc.len() >= 16 {
        unsafe { crate::simd_neon::acc_i8_scaled_neon(acc, row, scale) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if acc.len() >= 16 {
        unsafe { crate::simd_wasm::acc_i8_scaled_wasm(acc, row, scale) };
        return;
    }
    for (a, &q) in acc.iter_mut().zip(row.iter()) {
        *a += (q as f32) * scale;
    }
}

/// Accumulate block-16 packed unsigned 4-bit nibbles `acc[i] += (q_u4[i] as f32) * scale`.
/// Layout per 16 dims (8 packed bytes): byte `k` (0..8) stores dim `k` in low nibble and dim `k+8` in high nibble.
#[inline]
pub fn acc_u4_scaled(acc: &mut [f32], packed: &[u8], scale: f32) {
    debug_assert_eq!(acc.len(), packed.len() * 2);
    debug_assert_eq!(acc.len() % 16, 0);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && acc.len() >= 16 {
        unsafe { acc_u4_scaled_avx2(acc, packed, scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if acc.len() >= 16 {
        unsafe { crate::simd_neon::acc_u4_scaled_neon(acc, packed, scale) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if acc.len() >= 16 {
        unsafe { crate::simd_wasm::acc_u4_scaled_wasm(acc, packed, scale) };
        return;
    }
    let blocks = acc.len() / 16;
    for b in 0..blocks {
        let base_a = b * 16;
        let base_p = b * 8;
        for k in 0..8 {
            let byte = packed[base_p + k];
            acc[base_a + k] += ((byte & 0x0F) as f32) * scale;
            acc[base_a + 8 + k] += ((byte >> 4) as f32) * scale;
        }
    }
}

/// Full register-pinned mean-pooled UINT4 asymmetric EmbeddingBag with SIMD acceleration.
/// Specialized fast path for `d_emb == 48` (holds all accumulators in CPU vector registers).
#[inline]
pub fn emb_bag_u4_mean(
    acc: &mut [f32],
    hash_ids: &[u32],
    emb_q: &[u8],
    emb_scale: &[u16],
    emb_min: &[u16],
    f16_fallback: fn(u16) -> f32,
) {
    let d_emb = acc.len();
    if hash_ids.is_empty() {
        acc.fill(0.0);
        return;
    }
    let inv_n = 1.0f32 / (hash_ids.len() as f32);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if d_emb == 48 && has_avx2_fma_f16c() {
        assert!(emb_scale.len() == emb_min.len());
        assert!(emb_q.len() >= emb_scale.len() * 24);
        assert!(hash_ids.iter().all(|&id| (id as usize) < emb_scale.len()));
        unsafe { emb_bag_u4_48_avx2_f16c(acc, hash_ids, emb_q, emb_scale, emb_min, inv_n) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if d_emb == 48 {
        assert!(emb_scale.len() == emb_min.len());
        assert!(emb_q.len() >= emb_scale.len() * 24);
        assert!(hash_ids.iter().all(|&id| (id as usize) < emb_scale.len()));
        unsafe {
            crate::simd_neon::emb_bag_u4_48_neon(
                acc, hash_ids, emb_q, emb_scale, emb_min, inv_n, f16_fallback,
            )
        };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if d_emb == 48 {
        assert!(emb_scale.len() == emb_min.len());
        assert!(emb_q.len() >= emb_scale.len() * 24);
        assert!(hash_ids.iter().all(|&id| (id as usize) < emb_scale.len()));
        unsafe {
            crate::simd_wasm::emb_bag_u4_48_wasm(
                acc, hash_ids, emb_q, emb_scale, emb_min, inv_n, f16_fallback,
            )
        };
        return;
    }
    acc.fill(0.0);
    let row_bytes = d_emb / 2;
    let mut sum_min = 0.0f32;
    for &hid in hash_ids {
        let idx = hid as usize;
        let sc = f16_fallback(emb_scale[idx]);
        sum_min += f16_fallback(emb_min[idx]);
        let base = idx * row_bytes;
        acc_u4_scaled(acc, &emb_q[base..base + row_bytes], sc);
    }
    for a in acc.iter_mut() {
        *a = (*a + sum_min) * inv_n;
    }
}

/// Full register-pinned mean-pooled INT8 EmbeddingBag with hardware F16C + L3 prefetching.
#[inline]
pub fn emb_bag_i8_mean(
    acc: &mut [f32],
    hash_ids: &[u32],
    emb_q: &[i8],
    emb_scale: &[u16],
    f16_fallback: fn(u16) -> f32,
) {
    let d_emb = acc.len();
    if hash_ids.is_empty() {
        acc.fill(0.0);
        return;
    }
    let inv_n = 1.0f32 / (hash_ids.len() as f32);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if (d_emb == 48 || d_emb == 64) && has_avx2_fma_f16c() {
        assert!(emb_q.len() >= emb_scale.len() * d_emb);
        assert!(hash_ids.iter().all(|&id| (id as usize) < emb_scale.len()));
        unsafe { emb_bag_i8_avx2_f16c(acc, hash_ids, emb_q, emb_scale, inv_n) };
        return;
    }
    acc.fill(0.0);
    for &hid in hash_ids {
        let idx = hid as usize;
        let sc = f16_fallback(emb_scale[idx]);
        let base = idx * d_emb;
        acc_i8_scaled(acc, &emb_q[base..base + d_emb], sc);
    }
    for a in acc.iter_mut() {
        *a *= inv_n;
    }
}

/// 4-row unrolled AVX2+FMA GEMV: `out[o] = (dot(x, W[o]) + bias[o]) * out_scale`.
#[inline]
pub fn gemv_f32_bias_scale(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    out_scale: f32,
) {
    let n_out = out.len();
    let d_in = x.len();
    debug_assert_eq!(w.len(), n_out * d_in);
    debug_assert_eq!(bias.len(), n_out);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && d_in >= 16 {
        unsafe { gemv_f32_avx2(x, w, bias, out, out_scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if d_in >= 8 {
        unsafe { crate::simd_neon::gemv_f32_neon(x, w, bias, out, out_scale) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if d_in >= 8 {
        unsafe { crate::simd_wasm::gemv_f32_wasm(x, w, bias, out, out_scale) };
        return;
    }
    for o in 0..n_out {
        let row = &w[o * d_in..(o + 1) * d_in];
        out[o] = (dot_f32_scalar(x, row) + bias[o]) * out_scale;
    }
}

/// Vectorized LayerNorm in-place: `x[i] = (x[i] - mean) * inv_std * w[i] + b[i]`.
#[inline]
pub fn layernorm_f32_inplace(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && n >= 16 {
        unsafe { layernorm_f32_avx2(x, w, b) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if n >= 8 {
        unsafe { crate::simd_neon::layernorm_f32_neon(x, w, b) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if n >= 8 {
        unsafe { crate::simd_wasm::layernorm_f32_wasm(x, w, b) };
        return;
    }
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

/// Fast AVX2 softmax writing probabilities into `out` (reuses capacity, zero heap allocation).
#[inline]
pub fn softmax_f32_into(logits: &[f32], out: &mut [f32]) {
    debug_assert_eq!(logits.len(), out.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && logits.len() >= 16 {
        unsafe { softmax_f32_avx2(logits, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if logits.len() >= 8 {
        unsafe { crate::simd_neon::softmax_f32_neon(logits, out) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if logits.len() >= 8 {
        unsafe { crate::simd_wasm::softmax_f32_wasm(logits, out) };
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for (o, &v) in out.iter_mut().zip(logits.iter()) {
        let e = (v - max_v).exp();
        *o = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for o in out.iter_mut() {
        *o *= inv;
    }
}

/// Apply `x[i] = silu(x[i])` in-place with 8-wide AVX2 polynomial exp (~1e-6 max error).
#[inline]
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && x.len() >= 8 {
        unsafe { silu_inplace_avx2(x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if x.len() >= 8 {
        unsafe { crate::simd_neon::silu_inplace_neon(x) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if x.len() >= 8 {
        unsafe { crate::simd_wasm::silu_inplace_wasm(x) };
        return;
    }
    for v in x.iter_mut() {
        *v = silu_scalar(*v);
    }
}

/// Apply `row[c] += bias[c]`, LayerNorm, and SiLU in-place over `[rows, cols]` (single AVX2 dispatch).
pub fn add_bias_layernorm_silu_rows(
    h: &mut [f32],
    rows: usize,
    cols: usize,
    bias: &[f32],
    nw: &[f32],
    nb: &[f32],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && cols >= 16 {
        debug_assert!(h.len() >= rows * cols);
        debug_assert!(bias.len() >= cols && nw.len() >= cols && nb.len() >= cols);
        unsafe { add_bias_layernorm_silu_rows_avx2(h, rows, cols, bias, nw, nb) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if cols >= 8 {
        debug_assert!(h.len() >= rows * cols);
        debug_assert!(bias.len() >= cols && nw.len() >= cols && nb.len() >= cols);
        unsafe { crate::simd_neon::add_bias_layernorm_silu_rows_neon(h, rows, cols, bias, nw, nb) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if cols >= 8 {
        debug_assert!(h.len() >= rows * cols);
        debug_assert!(bias.len() >= cols && nw.len() >= cols && nb.len() >= cols);
        unsafe { crate::simd_wasm::add_bias_layernorm_silu_rows_wasm(h, rows, cols, bias, nw, nb) };
        return;
    }
    for t in 0..rows {
        let row = &mut h[t * cols..(t + 1) * cols];
        let mut sum = 0.0f32;
        for c in 0..cols {
            let v = row[c] + bias[c];
            row[c] = v;
            sum += v;
        }
        let mean = sum / (cols as f32);
        let mut var = 0.0f32;
        for &v in row.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var / (cols as f32) + 1e-5f32).sqrt();
        for c in 0..cols {
            row[c] = silu_scalar((row[c] - mean) * inv_std * nw[c] + nb[c]);
        }
    }
}

/// Apply `h[t,c] += res[t,c] + bias[c]`, LayerNorm, and SiLU in-place over `[rows, cols]`.
pub fn add_res_bias_layernorm_silu_rows(
    h: &mut [f32],
    res: &[f32],
    rows: usize,
    cols: usize,
    bias: &[f32],
    nw: &[f32],
    nb: &[f32],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && cols >= 16 {
        debug_assert!(h.len() >= rows * cols && res.len() >= rows * cols);
        debug_assert!(bias.len() >= cols && nw.len() >= cols && nb.len() >= cols);
        unsafe { add_res_bias_layernorm_silu_rows_avx2(h, res, rows, cols, bias, nw, nb) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if cols >= 8 {
        debug_assert!(h.len() >= rows * cols && res.len() >= rows * cols);
        debug_assert!(bias.len() >= cols && nw.len() >= cols && nb.len() >= cols);
        unsafe {
            crate::simd_neon::add_res_bias_layernorm_silu_rows_neon(h, res, rows, cols, bias, nw, nb)
        };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if cols >= 8 {
        debug_assert!(h.len() >= rows * cols && res.len() >= rows * cols);
        debug_assert!(bias.len() >= cols && nw.len() >= cols && nb.len() >= cols);
        unsafe {
            crate::simd_wasm::add_res_bias_layernorm_silu_rows_wasm(h, res, rows, cols, bias, nw, nb)
        };
        return;
    }
    for t in 0..rows {
        let h_row = &mut h[t * cols..(t + 1) * cols];
        let r_row = &res[t * cols..(t + 1) * cols];
        let mut sum = 0.0f32;
        for c in 0..cols {
            let v = h_row[c] + r_row[c] + bias[c];
            h_row[c] = v;
            sum += v;
        }
        let mean = sum / (cols as f32);
        let mut var = 0.0f32;
        for &v in h_row.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var / (cols as f32) + 1e-5f32).sqrt();
        for c in 0..cols {
            h_row[c] = silu_scalar((h_row[c] - mean) * inv_std * nw[c] + nb[c]);
        }
    }
}

/// Fused 1-pass dilated 5-tap depthwise conv + bias + SiLU over `[rows, cols]`.
/// Accumulates all active taps in registers before applying SiLU and writing `dst` ONCE.
pub fn dw_conv5_silu_rows(
    h: &[f32],
    dw_w: &[f32],
    dw_b: &[f32],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
    dilation: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && cols >= 16 {
        debug_assert!(h.len() >= rows * cols && dst.len() >= rows * cols);
        debug_assert!(dw_w.len() >= 5 * cols && dw_b.len() >= cols);
        unsafe { dw_conv5_silu_rows_avx2(h, dw_w, dw_b, dst, rows, cols, dilation) };
        return;
    }
    let dil = dilation as isize;
    for t in 0..rows {
        let out = &mut dst[t * cols..(t + 1) * cols];
        out.copy_from_slice(&dw_b[..cols]);
        for j in 0..5usize {
            let src_t = (t as isize) + ((j as isize) - 2) * dil;
            if src_t >= 0 && (src_t as usize) < rows {
                let s_row = &h[(src_t as usize) * cols..((src_t as usize) + 1) * cols];
                let w_row = &dw_w[j * cols..(j + 1) * cols];
                for c in 0..cols {
                    out[c] += s_row[c] * w_row[c];
                }
            }
        }
        for v in out.iter_mut() {
            *v = silu_scalar(*v);
        }
    }
}

/// Fused 1-pass dilated 5-tap depthwise conv + bias + SiLU + per-row `u7` quantization.
/// Eliminates the `L * C * 4` byte intermediate `dw_buf` L2 write/read round-trip completely!
#[allow(clippy::too_many_arguments)]
pub fn dw_conv5_silu_quantize_u7_rows(
    h: &[f32],
    dw_w: &[f32],
    dw_b: &[f32],
    rows: usize,
    cols: usize,
    k_pad: usize,
    dilation: usize,
    row_tmp: &mut Vec<f32>,
    out_q: &mut Vec<u8>,
    out_min: &mut Vec<f32>,
    out_scale: &mut Vec<f32>,
) {
    row_tmp.resize(cols, 0.0f32);
    out_q.resize(rows * k_pad, 0u8);
    out_min.resize(rows, 0.0f32);
    out_scale.resize(rows, 0.0f32);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && cols >= 32 {
        debug_assert!(h.len() >= rows * cols);
        debug_assert!(dw_w.len() >= 5 * cols && dw_b.len() >= cols);
        unsafe {
            dw_conv5_silu_quantize_u7_rows_avx2(
                h, dw_w, dw_b, rows, cols, k_pad, dilation, row_tmp, out_q, out_min, out_scale,
            );
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if cols >= 16 {
        debug_assert!(h.len() >= rows * cols);
        debug_assert!(dw_w.len() >= 5 * cols && dw_b.len() >= cols);
        unsafe {
            crate::simd_neon::dw_conv5_silu_quantize_u7_rows_neon(
                h, dw_w, dw_b, rows, cols, k_pad, dilation, row_tmp, out_q, out_min, out_scale,
            );
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if cols >= 16 {
        debug_assert!(h.len() >= rows * cols);
        debug_assert!(dw_w.len() >= 5 * cols && dw_b.len() >= cols);
        unsafe {
            crate::simd_wasm::dw_conv5_silu_quantize_u7_rows_wasm(
                h, dw_w, dw_b, rows, cols, k_pad, dilation, row_tmp, out_q, out_min, out_scale,
            );
        }
        return;
    }
    let dil = dilation as isize;
    for t in 0..rows {
        row_tmp[..cols].copy_from_slice(&dw_b[..cols]);
        for j in 0..5usize {
            let src_t = (t as isize) + ((j as isize) - 2) * dil;
            if src_t >= 0 && (src_t as usize) < rows {
                let s_row = &h[(src_t as usize) * cols..((src_t as usize) + 1) * cols];
                let w_row = &dw_w[j * cols..(j + 1) * cols];
                for c in 0..cols {
                    row_tmp[c] += s_row[c] * w_row[c];
                }
            }
        }
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for v in row_tmp[..cols].iter_mut() {
            let s = silu_scalar(*v);
            *v = s;
            if s < lo {
                lo = s;
            }
            if s > hi {
                hi = s;
            }
        }
        let span = hi - lo;
        let dst = &mut out_q[t * k_pad..(t + 1) * k_pad];
        if span <= 1e-8 || !span.is_finite() {
            out_min[t] = lo;
            out_scale[t] = 0.0;
            dst.fill(0);
        } else {
            let sc = span / 127.0;
            let inv = 127.0 / span;
            out_min[t] = lo;
            out_scale[t] = sc;
            for c in 0..cols {
                dst[c] = ((row_tmp[c] - lo) * inv).round().clamp(0.0, 127.0) as u8;
            }
            dst[cols..k_pad].fill(0);
        }
    }
}

/// Fused AVX2 Mean + Max + Attention tri-pooling over `[rows, cols]` into `pooled[0..3*cols]`.
pub fn tri_pool_rows(
    h: &[f32],
    attn_w: &[f32],
    attn_b: f32,
    rows: usize,
    cols: usize,
    attn_scores: &mut Vec<f32>,
    pooled: &mut [f32],
) {
    debug_assert!(h.len() >= rows * cols && attn_w.len() >= cols && pooled.len() >= 3 * cols);
    attn_scores.resize(rows, 0.0f32);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && cols >= 16 {
        unsafe { tri_pool_rows_avx2(h, attn_w, attn_b, rows, cols, attn_scores, pooled) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if cols >= 8 {
        unsafe {
            crate::simd_neon::tri_pool_rows_neon(h, attn_w, attn_b, rows, cols, attn_scores, pooled)
        };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if cols >= 8 {
        unsafe {
            crate::simd_wasm::tri_pool_rows_wasm(h, attn_w, attn_b, rows, cols, attn_scores, pooled)
        };
        return;
    }
    let (mean_p, rest) = pooled.split_at_mut(cols);
    let (max_p, attn_p) = rest.split_at_mut(cols);
    mean_p.fill(0.0);
    max_p.fill(f32::NEG_INFINITY);
    attn_p.fill(0.0);
    for t in 0..rows {
        let row = &h[t * cols..(t + 1) * cols];
        let mut sc = attn_b;
        for c in 0..cols {
            let v = row[c];
            mean_p[c] += v;
            if v > max_p[c] {
                max_p[c] = v;
            }
            sc += v * attn_w[c];
        }
        attn_scores[t] = sc;
    }
    let inv_l = 1.0f32 / (rows as f32);
    for v in mean_p.iter_mut() {
        *v *= inv_l;
    }
    // Softmax attn_scores in-place via max/exp/norm
    let mut max_sc = f32::NEG_INFINITY;
    for &s in attn_scores.iter() {
        if s > max_sc {
            max_sc = s;
        }
    }
    let mut sum_exp = 0.0f32;
    for s in attn_scores.iter_mut() {
        *s = (*s - max_sc).exp();
        sum_exp += *s;
    }
    let inv_exp = 1.0f32 / sum_exp;
    for t in 0..rows {
        let w = attn_scores[t] * inv_exp;
        let row = &h[t * cols..(t + 1) * cols];
        for c in 0..cols {
            attn_p[c] += row[c] * w;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2_impl {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        unsafe {
            let n = a.len();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), acc3);
                i += 32;
            }
            while i + 8 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
                i += 8;
            }
            let s01 = _mm256_add_ps(acc0, acc1);
            let s23 = _mm256_add_ps(acc2, acc3);
            let s = _mm256_add_ps(s01, s23);
            let hi = _mm256_extractf128_ps(s, 1);
            let lo = _mm256_castps256_ps128(s);
            let sum128 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
            while i < n {
                total += *pa.add(i) * *pb.add(i);
                i += 1;
            }
            total
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn acc_i8_scaled_avx2(acc: &mut [f32], row: &[i8], scale: f32) {
        unsafe {
            let n = acc.len();
            let pa = acc.as_mut_ptr();
            let pr = row.as_ptr();
            let vsc = _mm256_set1_ps(scale);
            let mut i = 0usize;
            while i + 8 <= n {
                // Load 8 signed bytes into low 64 bits and sign-extend i8 -> i32 -> f32
                let raw64 = std::ptr::read_unaligned(pr.add(i) as *const i64);
                let v8 = _mm_cvtsi64_si128(raw64);
                let vi32 = _mm256_cvtepi8_epi32(v8);
                let vf32 = _mm256_cvtepi32_ps(vi32);
                let cur = _mm256_loadu_ps(pa.add(i));
                let next = _mm256_fmadd_ps(vf32, vsc, cur);
                _mm256_storeu_ps(pa.add(i), next);
                i += 8;
            }
            while i < n {
                *pa.add(i) += (*pr.add(i) as f32) * scale;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn acc_u4_scaled_avx2(acc: &mut [f32], packed: &[u8], scale: f32) {
        unsafe {
            let n = acc.len();
            let pa = acc.as_mut_ptr();
            let pp = packed.as_ptr();
            let vsc = _mm256_set1_ps(scale);
            let mask0f = _mm_set1_epi8(0x0F);
            let mut i = 0usize;
            let mut p = 0usize;
            while i + 16 <= n {
                let raw64 = std::ptr::read_unaligned(pp.add(p) as *const i64);
                let v8 = _mm_cvtsi64_si128(raw64);
                let lo8 = _mm_and_si128(v8, mask0f);
                let hi8 = _mm_and_si128(_mm_srli_epi16(v8, 4), mask0f);
                let vf_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
                let vf_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));
                let cur_lo = _mm256_loadu_ps(pa.add(i));
                let cur_hi = _mm256_loadu_ps(pa.add(i + 8));
                _mm256_storeu_ps(pa.add(i), _mm256_fmadd_ps(vf_lo, vsc, cur_lo));
                _mm256_storeu_ps(pa.add(i + 8), _mm256_fmadd_ps(vf_hi, vsc, cur_hi));
                i += 16;
                p += 8;
            }
        }
    }

    /// Fast 8-wide exp(x) for x in [-20, 20] using Cody-Waite range reduction + degree-5 minimax poly.
    /// Relative accuracy < 4e-6 everywhere on [-20, 20].
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn fast_exp_ps_avx2(x: __m256) -> __m256 {
        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let ln2_hi = _mm256_set1_ps(710.0_f32 / 1024.0_f32);
        let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4_f32);
        let k_f = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_fnmadd_ps(k_f, ln2_lo, _mm256_fnmadd_ps(k_f, ln2_hi, x));

        // Horner polynomial for exp(r) on [-ln2/2, ln2/2]
        let c5 = _mm256_set1_ps(1.0 / 120.0);
        let c4 = _mm256_set1_ps(1.0 / 24.0);
        let c3 = _mm256_set1_ps(1.0 / 6.0);
        let c2 = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);

        let mut p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, one);
        p = _mm256_fmadd_ps(p, r, one);

        // Multiply by 2^k via IEEE-754 exponent shift
        let k_i = _mm256_cvtps_epi32(k_f);
        let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(k_i, _mm256_set1_epi32(127)), 23);
        let pow2 = _mm256_castsi256_ps(exp_bits);
        _mm256_mul_ps(p, pow2)
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn silu_ps_avx2(v: __m256) -> __m256 {
        unsafe {
            let lo = _mm256_set1_ps(-20.0);
            let hi = _mm256_set1_ps(20.0);
            let one = _mm256_set1_ps(1.0);
            let two = _mm256_set1_ps(2.0);
            let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_min_ps(_mm256_max_ps(v, lo), hi));
            let ex = fast_exp_ps_avx2(neg_x);
            let denom = _mm256_add_ps(one, ex);
            // Fast 23-bit reciprocal via vrcpps + 1 Newton-Raphson FMA (avoids 8-cycle vdivps stall!)
            let r0 = _mm256_rcp_ps(denom);
            let r1 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(denom, r0, two));
            _mm256_mul_ps(v, r1)
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn silu_inplace_avx2(x: &mut [f32]) {
        unsafe {
            let n = x.len();
            let px = x.as_mut_ptr();
            let mut i = 0usize;
            while i + 8 <= n {
                let v = _mm256_loadu_ps(px.add(i));
                _mm256_storeu_ps(px.add(i), silu_ps_avx2(v));
                i += 8;
            }
            while i < n {
                *px.add(i) = super::silu_scalar(*px.add(i));
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    /// Register-pinned 48-dim UINT4 EmbeddingBag with hardware F16C & L3 prefetching.
    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn emb_bag_u4_48_avx2_f16c(
        acc: &mut [f32],
        hash_ids: &[u32],
        emb_q: &[u8],
        emb_scale: &[u16],
        emb_min: &[u16],
        inv_n: f32,
    ) {
        unsafe {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mask0f = _mm_set1_epi8(0x0F);
            let mut sum_min = 0.0f32;

            let pq = emb_q.as_ptr();
            let psc = emb_scale.as_ptr();
            let pmn = emb_min.as_ptr();
            let len = hash_ids.len();

            // Prime L1/L2 prefetch pipeline for first few random hash buckets
            let pre_init = len.min(8);
            for j in 0..pre_init {
                let p_idx = *hash_ids.get_unchecked(j) as usize;
                _mm_prefetch(pq.add(p_idx * 24) as *const i8, _MM_HINT_T0);
                _mm_prefetch(psc.add(p_idx) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pmn.add(p_idx) as *const i8, _MM_HINT_T0);
            }

            for i in 0..len {
                if i + 8 < len {
                    let next_idx = *hash_ids.get_unchecked(i + 8) as usize;
                    _mm_prefetch(pq.add(next_idx * 24) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(psc.add(next_idx) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(pmn.add(next_idx) as *const i8, _MM_HINT_T0);
                }
                let idx = *hash_ids.get_unchecked(i) as usize;
                // Decode both f16 scale and min in ONE F16C instruction
                let sc_bits = *psc.add(idx) as u32;
                let mn_bits = *pmn.add(idx) as u32;
                let packed_h = (mn_bits << 16) | sc_bits;
                let pair_f = _mm_cvtph_ps(_mm_cvtsi32_si128(packed_h as i32));
                let vsc = _mm256_broadcastss_ps(pair_f);
                sum_min += _mm_cvtss_f32(_mm_shuffle_ps(pair_f, pair_f, 1));

                let row = pq.add(idx * 24);
                // Blocks 0 & 1 combined (dims 0..32, bytes 0..16) in one 128-bit load
                let v16 = _mm_loadu_si128(row as *const __m128i);
                let lo01 = _mm_and_si128(v16, mask0f);
                let hi01 = _mm_and_si128(_mm_srli_epi16(v16, 4), mask0f);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo01)), vsc, a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi01)), vsc, a1);
                let lo1 = _mm_srli_si128::<8>(lo01);
                let hi1 = _mm_srli_si128::<8>(hi01);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), vsc, a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), vsc, a3);

                // Block 2 (dims 32..48, bytes 16..24)
                let v8_2 = _mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(16) as *const i64));
                let lo2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(v8_2, mask0f)));
                let hi2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(v8_2, 4), mask0f)));
                a4 = _mm256_fmadd_ps(lo2, vsc, a4);
                a5 = _mm256_fmadd_ps(hi2, vsc, a5);
            }

            let vmin = _mm256_set1_ps(sum_min);
            let vinv = _mm256_set1_ps(inv_n);
            let pa = acc.as_mut_ptr();
            _mm256_storeu_ps(pa, _mm256_mul_ps(_mm256_add_ps(a0, vmin), vinv));
            _mm256_storeu_ps(pa.add(8), _mm256_mul_ps(_mm256_add_ps(a1, vmin), vinv));
            _mm256_storeu_ps(pa.add(16), _mm256_mul_ps(_mm256_add_ps(a2, vmin), vinv));
            _mm256_storeu_ps(pa.add(24), _mm256_mul_ps(_mm256_add_ps(a3, vmin), vinv));
            _mm256_storeu_ps(pa.add(32), _mm256_mul_ps(_mm256_add_ps(a4, vmin), vinv));
            _mm256_storeu_ps(pa.add(40), _mm256_mul_ps(_mm256_add_ps(a5, vmin), vinv));
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn emb_bag_i8_avx2_f16c(
        acc: &mut [f32],
        hash_ids: &[u32],
        emb_q: &[i8],
        emb_scale: &[u16],
        inv_n: f32,
    ) {
        unsafe {
            let d_emb = acc.len();
            let pq = emb_q.as_ptr();
            let psc = emb_scale.as_ptr();
            let len = hash_ids.len();
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();

            for i in 0..len {
                if i + 4 < len {
                    let next_idx = *hash_ids.get_unchecked(i + 4) as usize;
                    _mm_prefetch(pq.add(next_idx * d_emb), _MM_HINT_T0);
                    _mm_prefetch(psc.add(next_idx) as *const i8, _MM_HINT_T0);
                }
                let idx = *hash_ids.get_unchecked(i) as usize;
                let sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*psc.add(idx) as i32)));
                let vsc = _mm256_set1_ps(sc);
                let row = pq.add(idx * d_emb);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row as *const i64)))), vsc, a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(8) as *const i64)))), vsc, a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(16) as *const i64)))), vsc, a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(24) as *const i64)))), vsc, a3);
                a4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(32) as *const i64)))), vsc, a4);
                a5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(40) as *const i64)))), vsc, a5);
                if d_emb == 64 {
                    a6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(48) as *const i64)))), vsc, a6);
                    a7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(row.add(56) as *const i64)))), vsc, a7);
                }
            }
            let vinv = _mm256_set1_ps(inv_n);
            let pa = acc.as_mut_ptr();
            _mm256_storeu_ps(pa, _mm256_mul_ps(a0, vinv));
            _mm256_storeu_ps(pa.add(8), _mm256_mul_ps(a1, vinv));
            _mm256_storeu_ps(pa.add(16), _mm256_mul_ps(a2, vinv));
            _mm256_storeu_ps(pa.add(24), _mm256_mul_ps(a3, vinv));
            _mm256_storeu_ps(pa.add(32), _mm256_mul_ps(a4, vinv));
            _mm256_storeu_ps(pa.add(40), _mm256_mul_ps(a5, vinv));
            if d_emb == 64 {
                _mm256_storeu_ps(pa.add(48), _mm256_mul_ps(a6, vinv));
                _mm256_storeu_ps(pa.add(56), _mm256_mul_ps(a7, vinv));
            }
        }
    }

    /// 4-row unrolled AVX2+FMA GEMV reusing `x` across 4 simultaneous output rows.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn gemv_f32_avx2(
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        out: &mut [f32],
        out_scale: f32,
    ) {
        unsafe {
            let n_out = out.len();
            let d_in = x.len();
            let px = x.as_ptr();
            let pw = w.as_ptr();
            let pb = bias.as_ptr();
            let po = out.as_mut_ptr();

            let mut o = 0usize;
            while o + 4 <= n_out {
                let r0 = pw.add(o * d_in);
                let r1 = pw.add((o + 1) * d_in);
                let r2 = pw.add((o + 2) * d_in);
                let r3 = pw.add((o + 3) * d_in);

                let mut s0a = _mm256_setzero_ps();
                let mut s1a = _mm256_setzero_ps();
                let mut s2a = _mm256_setzero_ps();
                let mut s3a = _mm256_setzero_ps();
                let mut s0b = _mm256_setzero_ps();
                let mut s1b = _mm256_setzero_ps();
                let mut s2b = _mm256_setzero_ps();
                let mut s3b = _mm256_setzero_ps();

                let mut k = 0usize;
                while k + 16 <= d_in {
                    let xv0 = _mm256_loadu_ps(px.add(k));
                    let xv1 = _mm256_loadu_ps(px.add(k + 8));
                    s0a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r0.add(k)), s0a);
                    s1a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r1.add(k)), s1a);
                    s2a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r2.add(k)), s2a);
                    s3a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r3.add(k)), s3a);
                    s0b = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(r0.add(k + 8)), s0b);
                    s1b = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(r1.add(k + 8)), s1b);
                    s2b = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(r2.add(k + 8)), s2b);
                    s3b = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(r3.add(k + 8)), s3b);
                    k += 16;
                }
                s0a = _mm256_add_ps(s0a, s0b);
                s1a = _mm256_add_ps(s1a, s1b);
                s2a = _mm256_add_ps(s2a, s2b);
                s3a = _mm256_add_ps(s3a, s3b);
                while k + 8 <= d_in {
                    let xv0 = _mm256_loadu_ps(px.add(k));
                    s0a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r0.add(k)), s0a);
                    s1a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r1.add(k)), s1a);
                    s2a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r2.add(k)), s2a);
                    s3a = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(r3.add(k)), s3a);
                    k += 8;
                }
                // 4-way parallel horizontal sum of s0a..s3a into one __m128
                let t01 = _mm256_hadd_ps(s0a, s1a);
                let t23 = _mm256_hadd_ps(s2a, s3a);
                let t0123 = _mm256_hadd_ps(t01, t23);
                let sums4 = _mm_add_ps(
                    _mm256_castps256_ps128(t0123),
                    _mm256_extractf128_ps(t0123, 1),
                );
                if k == d_in {
                    let b4 = _mm_loadu_ps(pb.add(o));
                    let res = _mm_mul_ps(_mm_add_ps(sums4, b4), _mm_set1_ps(out_scale));
                    _mm_storeu_ps(po.add(o), res);
                } else {
                    let mut tmp = [0.0f32; 4];
                    _mm_storeu_ps(tmp.as_mut_ptr(), sums4);
                    let mut t0 = tmp[0];
                    let mut t1 = tmp[1];
                    let mut t2 = tmp[2];
                    let mut t3 = tmp[3];
                    while k < d_in {
                        let xv = *px.add(k);
                        t0 += xv * *r0.add(k);
                        t1 += xv * *r1.add(k);
                        t2 += xv * *r2.add(k);
                        t3 += xv * *r3.add(k);
                        k += 1;
                    }
                    *po.add(o) = (t0 + *pb.add(o)) * out_scale;
                    *po.add(o + 1) = (t1 + *pb.add(o + 1)) * out_scale;
                    *po.add(o + 2) = (t2 + *pb.add(o + 2)) * out_scale;
                    *po.add(o + 3) = (t3 + *pb.add(o + 3)) * out_scale;
                }
                o += 4;
            }
            while o < n_out {
                let row = std::slice::from_raw_parts(pw.add(o * d_in), d_in);
                *po.add(o) = (dot_f32_avx2(x, row) + *pb.add(o)) * out_scale;
                o += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn layernorm_f32_avx2(x: &mut [f32], w: &[f32], b: &[f32]) {
        unsafe {
            let n = x.len();
            let px = x.as_mut_ptr();
            let pw = w.as_ptr();
            let pb = b.as_ptr();
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(px.add(i)));
                s1 = _mm256_add_ps(s1, _mm256_loadu_ps(px.add(i + 8)));
                i += 16;
            }
            s0 = _mm256_add_ps(s0, s1);
            while i + 8 <= n {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(px.add(i)));
                i += 8;
            }
            let mut sum = hsum256_ps(s0);
            while i < n {
                sum += *px.add(i);
                i += 1;
            }
            let mean = sum / (n as f32);
            let vmean = _mm256_set1_ps(mean);
            let mut v0 = _mm256_setzero_ps();
            let mut v1 = _mm256_setzero_ps();
            i = 0;
            while i + 16 <= n {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean);
                let d1 = _mm256_sub_ps(_mm256_loadu_ps(px.add(i + 8)), vmean);
                v0 = _mm256_fmadd_ps(d0, d0, v0);
                v1 = _mm256_fmadd_ps(d1, d1, v1);
                i += 16;
            }
            v0 = _mm256_add_ps(v0, v1);
            while i + 8 <= n {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean);
                v0 = _mm256_fmadd_ps(d0, d0, v0);
                i += 8;
            }
            let mut var = hsum256_ps(v0);
            while i < n {
                let d = *px.add(i) - mean;
                var += d * d;
                i += 1;
            }
            let inv_std = 1.0f32 / (var / (n as f32) + 1e-5f32).sqrt();
            let vinv = _mm256_set1_ps(inv_std);
            i = 0;
            while i + 16 <= n {
                let n0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean), vinv);
                let n1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(i + 8)), vmean), vinv);
                _mm256_storeu_ps(px.add(i), _mm256_fmadd_ps(n0, _mm256_loadu_ps(pw.add(i)), _mm256_loadu_ps(pb.add(i))));
                _mm256_storeu_ps(px.add(i + 8), _mm256_fmadd_ps(n1, _mm256_loadu_ps(pw.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8))));
                i += 16;
            }
            while i + 8 <= n {
                let n0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean), vinv);
                _mm256_storeu_ps(px.add(i), _mm256_fmadd_ps(n0, _mm256_loadu_ps(pw.add(i)), _mm256_loadu_ps(pb.add(i))));
                i += 8;
            }
            while i < n {
                *px.add(i) = (*px.add(i) - mean) * inv_std * *pw.add(i) + *pb.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn softmax_f32_avx2(logits: &[f32], out: &mut [f32]) {
        unsafe {
            let n = logits.len();
            let pl = logits.as_ptr();
            let po = out.as_mut_ptr();
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 8 <= n {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(pl.add(i)));
                i += 8;
            }
            let hi = _mm256_extractf128_ps(vmax, 1);
            let lo = _mm256_castps256_ps128(vmax);
            let m128 = _mm_max_ps(lo, hi);
            let m64 = _mm_max_ps(m128, _mm_movehdup_ps(m128));
            let mut max_v = _mm_cvtss_f32(_mm_max_ss(m64, _mm_movehl_ps(m64, m64)));
            while i < n {
                let v = *pl.add(i);
                if v > max_v {
                    max_v = v;
                }
                i += 1;
            }

            let vmax_b = _mm256_set1_ps(max_v);
            let vlo = _mm256_set1_ps(-80.0);
            let mut vsum = _mm256_setzero_ps();
            i = 0;
            while i + 8 <= n {
                let x = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(pl.add(i)), vmax_b), vlo);
                let ex = fast_exp_ps_avx2(x);
                _mm256_storeu_ps(po.add(i), ex);
                vsum = _mm256_add_ps(vsum, ex);
                i += 8;
            }
            let mut sum = hsum256_ps(vsum);
            while i < n {
                let ex = (*pl.add(i) - max_v).max(-80.0).exp();
                *po.add(i) = ex;
                sum += ex;
                i += 1;
            }

            let inv = 1.0f32 / sum;
            let vinv = _mm256_set1_ps(inv);
            i = 0;
            while i + 8 <= n {
                _mm256_storeu_ps(po.add(i), _mm256_mul_ps(_mm256_loadu_ps(po.add(i)), vinv));
                i += 8;
            }
            while i < n {
                *po.add(i) *= inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn add_bias_layernorm_silu_rows_avx2(
        h: &mut [f32],
        rows: usize,
        cols: usize,
        bias: &[f32],
        nw: &[f32],
        nb: &[f32],
    ) {
        unsafe {
            let ph = h.as_mut_ptr();
            let pb = bias.as_ptr();
            let pnw = nw.as_ptr();
            let pnb = nb.as_ptr();
            let inv_cols = 1.0f32 / (cols as f32);

            for t in 0..rows {
                let row = ph.add(t * cols);
                // Pass 1: row[c] += bias[c] and compute mean
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 16 <= cols {
                    let v0 = _mm256_add_ps(_mm256_loadu_ps(row.add(c)), _mm256_loadu_ps(pb.add(c)));
                    let v1 = _mm256_add_ps(_mm256_loadu_ps(row.add(c + 8)), _mm256_loadu_ps(pb.add(c + 8)));
                    _mm256_storeu_ps(row.add(c), v0);
                    _mm256_storeu_ps(row.add(c + 8), v1);
                    s0 = _mm256_add_ps(s0, v0);
                    s1 = _mm256_add_ps(s1, v1);
                    c += 16;
                }
                s0 = _mm256_add_ps(s0, s1);
                while c + 8 <= cols {
                    let v0 = _mm256_add_ps(_mm256_loadu_ps(row.add(c)), _mm256_loadu_ps(pb.add(c)));
                    _mm256_storeu_ps(row.add(c), v0);
                    s0 = _mm256_add_ps(s0, v0);
                    c += 8;
                }
                let mut sum = hsum256_ps(s0);
                while c < cols {
                    let v = *row.add(c) + *pb.add(c);
                    *row.add(c) = v;
                    sum += v;
                    c += 1;
                }
                let mean = sum * inv_cols;
                let vmean = _mm256_set1_ps(mean);

                // Pass 2: exact centered variance sum((v - mean)^2) on L1D-hot row (zero cancellation)
                let mut q0 = _mm256_setzero_ps();
                let mut q1 = _mm256_setzero_ps();
                c = 0;
                while c + 16 <= cols {
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(row.add(c)), vmean);
                    let d1 = _mm256_sub_ps(_mm256_loadu_ps(row.add(c + 8)), vmean);
                    q0 = _mm256_fmadd_ps(d0, d0, q0);
                    q1 = _mm256_fmadd_ps(d1, d1, q1);
                    c += 16;
                }
                q0 = _mm256_add_ps(q0, q1);
                while c + 8 <= cols {
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(row.add(c)), vmean);
                    q0 = _mm256_fmadd_ps(d0, d0, q0);
                    c += 8;
                }
                let mut var_sum = hsum256_ps(q0);
                while c < cols {
                    let d = *row.add(c) - mean;
                    var_sum += d * d;
                    c += 1;
                }
                let inv_std = 1.0f32 / (var_sum * inv_cols + 1e-5f32).sqrt();
                let vinv = _mm256_set1_ps(inv_std);

                // Pass 3: LayerNorm affine + fast SiLU (row is L1D-hot!)
                c = 0;
                while c + 16 <= cols {
                    let n0 = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row.add(c)), vmean), vinv),
                        _mm256_loadu_ps(pnw.add(c)),
                        _mm256_loadu_ps(pnb.add(c)),
                    );
                    let n1 = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row.add(c + 8)), vmean), vinv),
                        _mm256_loadu_ps(pnw.add(c + 8)),
                        _mm256_loadu_ps(pnb.add(c + 8)),
                    );
                    _mm256_storeu_ps(row.add(c), silu_ps_avx2(n0));
                    _mm256_storeu_ps(row.add(c + 8), silu_ps_avx2(n1));
                    c += 16;
                }
                while c + 8 <= cols {
                    let n0 = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row.add(c)), vmean), vinv),
                        _mm256_loadu_ps(pnw.add(c)),
                        _mm256_loadu_ps(pnb.add(c)),
                    );
                    _mm256_storeu_ps(row.add(c), silu_ps_avx2(n0));
                    c += 8;
                }
                while c < cols {
                    *row.add(c) = super::silu_scalar((*row.add(c) - mean) * inv_std * *pnw.add(c) + *pnb.add(c));
                    c += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn add_res_bias_layernorm_silu_rows_avx2(
        h: &mut [f32],
        res: &[f32],
        rows: usize,
        cols: usize,
        bias: &[f32],
        nw: &[f32],
        nb: &[f32],
    ) {
        unsafe {
            let ph = h.as_mut_ptr();
            let pr = res.as_ptr();
            let pb = bias.as_ptr();
            let pnw = nw.as_ptr();
            let pnb = nb.as_ptr();
            let inv_cols = 1.0f32 / (cols as f32);

            for t in 0..rows {
                let h_row = ph.add(t * cols);
                let r_row = pr.add(t * cols);
                // Pass 1: h_row[c] += r_row[c] + bias[c] and compute mean
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 16 <= cols {
                    let v0 = _mm256_add_ps(
                        _mm256_loadu_ps(h_row.add(c)),
                        _mm256_add_ps(_mm256_loadu_ps(r_row.add(c)), _mm256_loadu_ps(pb.add(c))),
                    );
                    let v1 = _mm256_add_ps(
                        _mm256_loadu_ps(h_row.add(c + 8)),
                        _mm256_add_ps(_mm256_loadu_ps(r_row.add(c + 8)), _mm256_loadu_ps(pb.add(c + 8))),
                    );
                    _mm256_storeu_ps(h_row.add(c), v0);
                    _mm256_storeu_ps(h_row.add(c + 8), v1);
                    s0 = _mm256_add_ps(s0, v0);
                    s1 = _mm256_add_ps(s1, v1);
                    c += 16;
                }
                s0 = _mm256_add_ps(s0, s1);
                while c + 8 <= cols {
                    let v0 = _mm256_add_ps(
                        _mm256_loadu_ps(h_row.add(c)),
                        _mm256_add_ps(_mm256_loadu_ps(r_row.add(c)), _mm256_loadu_ps(pb.add(c))),
                    );
                    _mm256_storeu_ps(h_row.add(c), v0);
                    s0 = _mm256_add_ps(s0, v0);
                    c += 8;
                }
                let mut sum = hsum256_ps(s0);
                while c < cols {
                    let v = *h_row.add(c) + *r_row.add(c) + *pb.add(c);
                    *h_row.add(c) = v;
                    sum += v;
                    c += 1;
                }
                let mean = sum * inv_cols;
                let vmean = _mm256_set1_ps(mean);

                // Pass 2: exact centered variance sum((v - mean)^2) on L1D-hot row
                let mut q0 = _mm256_setzero_ps();
                let mut q1 = _mm256_setzero_ps();
                c = 0;
                while c + 16 <= cols {
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(h_row.add(c)), vmean);
                    let d1 = _mm256_sub_ps(_mm256_loadu_ps(h_row.add(c + 8)), vmean);
                    q0 = _mm256_fmadd_ps(d0, d0, q0);
                    q1 = _mm256_fmadd_ps(d1, d1, q1);
                    c += 16;
                }
                q0 = _mm256_add_ps(q0, q1);
                while c + 8 <= cols {
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(h_row.add(c)), vmean);
                    q0 = _mm256_fmadd_ps(d0, d0, q0);
                    c += 8;
                }
                let mut var_sum = hsum256_ps(q0);
                while c < cols {
                    let d = *h_row.add(c) - mean;
                    var_sum += d * d;
                    c += 1;
                }
                let inv_std = 1.0f32 / (var_sum * inv_cols + 1e-5f32).sqrt();
                let vinv = _mm256_set1_ps(inv_std);

                // Pass 3: affine + fast SiLU (h_row is L1D-hot!)
                c = 0;
                while c + 16 <= cols {
                    let n0 = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(h_row.add(c)), vmean), vinv),
                        _mm256_loadu_ps(pnw.add(c)),
                        _mm256_loadu_ps(pnb.add(c)),
                    );
                    let n1 = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(h_row.add(c + 8)), vmean), vinv),
                        _mm256_loadu_ps(pnw.add(c + 8)),
                        _mm256_loadu_ps(pnb.add(c + 8)),
                    );
                    _mm256_storeu_ps(h_row.add(c), silu_ps_avx2(n0));
                    _mm256_storeu_ps(h_row.add(c + 8), silu_ps_avx2(n1));
                    c += 16;
                }
                while c + 8 <= cols {
                    let n0 = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(h_row.add(c)), vmean), vinv),
                        _mm256_loadu_ps(pnw.add(c)),
                        _mm256_loadu_ps(pnb.add(c)),
                    );
                    _mm256_storeu_ps(h_row.add(c), silu_ps_avx2(n0));
                    c += 8;
                }
                while c < cols {
                    *h_row.add(c) = super::silu_scalar((*h_row.add(c) - mean) * inv_std * *pnw.add(c) + *pnb.add(c));
                    c += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dw_conv5_silu_rows_avx2(
        h: &[f32],
        dw_w: &[f32],
        dw_b: &[f32],
        dst: &mut [f32],
        rows: usize,
        cols: usize,
        dilation: usize,
    ) {
        unsafe {
            let ph = h.as_ptr();
            let pw = dw_w.as_ptr();
            let pb = dw_b.as_ptr();
            let pd = dst.as_mut_ptr();
            let dil = dilation as isize;

            for t in 0..rows {
                let mut s_ptrs = [std::ptr::null::<f32>(); 5];
                let mut w_ptrs = [std::ptr::null::<f32>(); 5];
                let mut ntaps = 0usize;
                for j in 0..5usize {
                    let src_t = (t as isize) + ((j as isize) - 2) * dil;
                    if src_t >= 0 && (src_t as usize) < rows {
                        s_ptrs[ntaps] = ph.add((src_t as usize) * cols);
                        w_ptrs[ntaps] = pw.add(j * cols);
                        ntaps += 1;
                    }
                }
                let out_row = pd.add(t * cols);
                let mut c = 0usize;
                if ntaps == 5 {
                    let (s0, s1, s2, s3, s4) = (s_ptrs[0], s_ptrs[1], s_ptrs[2], s_ptrs[3], s_ptrs[4]);
                    let (w0, w1, w2, w3, w4) = (w_ptrs[0], w_ptrs[1], w_ptrs[2], w_ptrs[3], w_ptrs[4]);
                    while c + 16 <= cols {
                        let mut a0 = _mm256_loadu_ps(pb.add(c));
                        let mut a1 = _mm256_loadu_ps(pb.add(c + 8));
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s0.add(c)), _mm256_loadu_ps(w0.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s0.add(c + 8)), _mm256_loadu_ps(w0.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s1.add(c)), _mm256_loadu_ps(w1.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s1.add(c + 8)), _mm256_loadu_ps(w1.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s2.add(c)), _mm256_loadu_ps(w2.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s2.add(c + 8)), _mm256_loadu_ps(w2.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s3.add(c)), _mm256_loadu_ps(w3.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s3.add(c + 8)), _mm256_loadu_ps(w3.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s4.add(c)), _mm256_loadu_ps(w4.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s4.add(c + 8)), _mm256_loadu_ps(w4.add(c + 8)), a1);
                        _mm256_storeu_ps(out_row.add(c), silu_ps_avx2(a0));
                        _mm256_storeu_ps(out_row.add(c + 8), silu_ps_avx2(a1));
                        c += 16;
                    }
                } else {
                    while c + 16 <= cols {
                        let mut a0 = _mm256_loadu_ps(pb.add(c));
                        let mut a1 = _mm256_loadu_ps(pb.add(c + 8));
                        for k in 0..ntaps {
                            let sk = s_ptrs[k];
                            let wk = w_ptrs[k];
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(sk.add(c)), _mm256_loadu_ps(wk.add(c)), a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(sk.add(c + 8)), _mm256_loadu_ps(wk.add(c + 8)), a1);
                        }
                        _mm256_storeu_ps(out_row.add(c), silu_ps_avx2(a0));
                        _mm256_storeu_ps(out_row.add(c + 8), silu_ps_avx2(a1));
                        c += 16;
                    }
                }
                while c + 8 <= cols {
                    let mut a0 = _mm256_loadu_ps(pb.add(c));
                    for k in 0..ntaps {
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_ptrs[k].add(c)), _mm256_loadu_ps(w_ptrs[k].add(c)), a0);
                    }
                    _mm256_storeu_ps(out_row.add(c), silu_ps_avx2(a0));
                    c += 8;
                }
                while c < cols {
                    let mut a = *pb.add(c);
                    for k in 0..ntaps {
                        a += *s_ptrs[k].add(c) * *w_ptrs[k].add(c);
                    }
                    *out_row.add(c) = super::silu_scalar(a);
                    c += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dw_conv5_silu_quantize_u7_rows_avx2(
        h: &[f32],
        dw_w: &[f32],
        dw_b: &[f32],
        rows: usize,
        cols: usize,
        k_pad: usize,
        dilation: usize,
        row_tmp: &mut [f32],
        out_q: &mut [u8],
        out_min: &mut [f32],
        out_scale: &mut [f32],
    ) {
        unsafe {
            let ph = h.as_ptr();
            let pw = dw_w.as_ptr();
            let pb = dw_b.as_ptr();
            let ptmp = row_tmp.as_mut_ptr();
            let pq_base = out_q.as_mut_ptr();
            let pmin = out_min.as_mut_ptr();
            let psc = out_scale.as_mut_ptr();
            let dil = dilation as isize;
            let vzero = _mm256_setzero_si256();
            let v127 = _mm256_set1_epi32(127);
            let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

            for t in 0..rows {
                let mut s_ptrs = [std::ptr::null::<f32>(); 5];
                let mut w_ptrs = [std::ptr::null::<f32>(); 5];
                let mut ntaps = 0usize;
                for j in 0..5usize {
                    let src_t = (t as isize) + ((j as isize) - 2) * dil;
                    if src_t >= 0 && (src_t as usize) < rows {
                        s_ptrs[ntaps] = ph.add((src_t as usize) * cols);
                        w_ptrs[ntaps] = pw.add(j * cols);
                        ntaps += 1;
                    }
                }

                // Pass 1: compute 5-tap dw_conv + fast SiLU into 1.9 KB L1-pinned `row_tmp` while tracking min/max
                let mut vmin0 = _mm256_set1_ps(f32::INFINITY);
                let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
                let mut vmin1 = vmin0;
                let mut vmax1 = vmax0;
                let mut c = 0usize;
                if ntaps == 5 {
                    let (s0, s1, s2, s3, s4) = (s_ptrs[0], s_ptrs[1], s_ptrs[2], s_ptrs[3], s_ptrs[4]);
                    let (w0, w1, w2, w3, w4) = (w_ptrs[0], w_ptrs[1], w_ptrs[2], w_ptrs[3], w_ptrs[4]);
                    while c + 16 <= cols {
                        let mut a0 = _mm256_loadu_ps(pb.add(c));
                        let mut a1 = _mm256_loadu_ps(pb.add(c + 8));
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s0.add(c)), _mm256_loadu_ps(w0.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s0.add(c + 8)), _mm256_loadu_ps(w0.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s1.add(c)), _mm256_loadu_ps(w1.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s1.add(c + 8)), _mm256_loadu_ps(w1.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s2.add(c)), _mm256_loadu_ps(w2.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s2.add(c + 8)), _mm256_loadu_ps(w2.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s3.add(c)), _mm256_loadu_ps(w3.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s3.add(c + 8)), _mm256_loadu_ps(w3.add(c + 8)), a1);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s4.add(c)), _mm256_loadu_ps(w4.add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s4.add(c + 8)), _mm256_loadu_ps(w4.add(c + 8)), a1);
                        let y0 = silu_ps_avx2(a0);
                        let y1 = silu_ps_avx2(a1);
                        vmin0 = _mm256_min_ps(vmin0, y0);
                        vmax0 = _mm256_max_ps(vmax0, y0);
                        vmin1 = _mm256_min_ps(vmin1, y1);
                        vmax1 = _mm256_max_ps(vmax1, y1);
                        _mm256_storeu_ps(ptmp.add(c), y0);
                        _mm256_storeu_ps(ptmp.add(c + 8), y1);
                        c += 16;
                    }
                } else {
                    while c + 16 <= cols {
                        let mut a0 = _mm256_loadu_ps(pb.add(c));
                        let mut a1 = _mm256_loadu_ps(pb.add(c + 8));
                        for k in 0..ntaps {
                            let sk = s_ptrs[k];
                            let wk = w_ptrs[k];
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(sk.add(c)), _mm256_loadu_ps(wk.add(c)), a0);
                            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(sk.add(c + 8)), _mm256_loadu_ps(wk.add(c + 8)), a1);
                        }
                        let y0 = silu_ps_avx2(a0);
                        let y1 = silu_ps_avx2(a1);
                        vmin0 = _mm256_min_ps(vmin0, y0);
                        vmax0 = _mm256_max_ps(vmax0, y0);
                        vmin1 = _mm256_min_ps(vmin1, y1);
                        vmax1 = _mm256_max_ps(vmax1, y1);
                        _mm256_storeu_ps(ptmp.add(c), y0);
                        _mm256_storeu_ps(ptmp.add(c + 8), y1);
                        c += 16;
                    }
                }
                vmin0 = _mm256_min_ps(vmin0, vmin1);
                vmax0 = _mm256_max_ps(vmax0, vmax1);
                while c + 8 <= cols {
                    let mut a0 = _mm256_loadu_ps(pb.add(c));
                    for k in 0..ntaps {
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_ptrs[k].add(c)), _mm256_loadu_ps(w_ptrs[k].add(c)), a0);
                    }
                    let y0 = silu_ps_avx2(a0);
                    vmin0 = _mm256_min_ps(vmin0, y0);
                    vmax0 = _mm256_max_ps(vmax0, y0);
                    _mm256_storeu_ps(ptmp.add(c), y0);
                    c += 8;
                }
                let min128 = _mm_min_ps(_mm256_castps256_ps128(vmin0), _mm256_extractf128_ps(vmin0, 1));
                let min64 = _mm_min_ps(min128, _mm_movehdup_ps(min128));
                let mut lo = _mm_cvtss_f32(_mm_min_ss(min64, _mm_movehl_ps(min64, min64)));

                let max128 = _mm_max_ps(_mm256_castps256_ps128(vmax0), _mm256_extractf128_ps(vmax0, 1));
                let max64 = _mm_max_ps(max128, _mm_movehdup_ps(max128));
                let mut hi = _mm_cvtss_f32(_mm_max_ss(max64, _mm_movehl_ps(max64, max64)));

                while c < cols {
                    let mut a = *pb.add(c);
                    for k in 0..ntaps {
                        a += *s_ptrs[k].add(c) * *w_ptrs[k].add(c);
                    }
                    let y = super::silu_scalar(a);
                    *ptmp.add(c) = y;
                    if y < lo {
                        lo = y;
                    }
                    if y > hi {
                        hi = y;
                    }
                    c += 1;
                }

                // Pass 2: quantize L1-hot `row_tmp` straight into `out_q[t * k_pad..]` (32-wide!)
                let pq = pq_base.add(t * k_pad);
                let span = hi - lo;
                if span <= 1e-8 || !span.is_finite() {
                    *pmin.add(t) = lo;
                    *psc.add(t) = 0.0;
                    std::ptr::write_bytes(pq, 0, k_pad);
                    continue;
                }
                let sc = span / 127.0;
                let inv = 127.0 / span;
                *pmin.add(t) = lo;
                *psc.add(t) = sc;
                let vlo = _mm256_set1_ps(lo);
                let vinv = _mm256_set1_ps(inv);
                c = 0;
                while c + 32 <= cols {
                    let f0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ptmp.add(c)), vlo), vinv);
                    let f1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ptmp.add(c + 8)), vlo), vinv);
                    let f2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ptmp.add(c + 16)), vlo), vinv);
                    let f3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ptmp.add(c + 24)), vlo), vinv);
                    let i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f0), vzero), v127);
                    let i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f1), vzero), v127);
                    let i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f2), vzero), v127);
                    let i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f3), vzero), v127);
                    let packed = _mm256_permutevar8x32_epi32(
                        _mm256_packus_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3)),
                        perm,
                    );
                    _mm256_storeu_si256(pq.add(c) as *mut __m256i, packed);
                    c += 32;
                }
                while c < cols {
                    *pq.add(c) = ((*ptmp.add(c) - lo) * inv).round().clamp(0.0, 127.0) as u8;
                    c += 1;
                }
                while c < k_pad {
                    *pq.add(c) = 0;
                    c += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn tri_pool_rows_avx2(
        h: &[f32],
        attn_w: &[f32],
        attn_b: f32,
        rows: usize,
        cols: usize,
        attn_scores: &mut [f32],
        pooled: &mut [f32],
    ) {
        unsafe {
            let ph = h.as_ptr();
            let paw = attn_w.as_ptr();
            let pmean = pooled.as_mut_ptr();
            let pmax = pooled.as_mut_ptr().add(cols);
            let pattn = pooled.as_mut_ptr().add(2 * cols);

            // Initialize mean_p = 0, max_p = -inf, attn_p = 0
            let vzero = _mm256_setzero_ps();
            let vninf = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut c = 0usize;
            while c + 8 <= cols {
                _mm256_storeu_ps(pmean.add(c), vzero);
                _mm256_storeu_ps(pmax.add(c), vninf);
                _mm256_storeu_ps(pattn.add(c), vzero);
                c += 8;
            }
            while c < cols {
                *pmean.add(c) = 0.0;
                *pmax.add(c) = f32::NEG_INFINITY;
                *pattn.add(c) = 0.0;
                c += 1;
            }

            // Pass 1: fused mean + max + attn dot product per row
            let mut max_sc = f32::NEG_INFINITY;
            for t in 0..rows {
                let row = ph.add(t * cols);
                let mut d0 = _mm256_setzero_ps();
                let mut d1 = _mm256_setzero_ps();
                c = 0;
                while c + 16 <= cols {
                    let r0 = _mm256_loadu_ps(row.add(c));
                    let r1 = _mm256_loadu_ps(row.add(c + 8));
                    _mm256_storeu_ps(pmean.add(c), _mm256_add_ps(_mm256_loadu_ps(pmean.add(c)), r0));
                    _mm256_storeu_ps(pmean.add(c + 8), _mm256_add_ps(_mm256_loadu_ps(pmean.add(c + 8)), r1));
                    _mm256_storeu_ps(pmax.add(c), _mm256_max_ps(_mm256_loadu_ps(pmax.add(c)), r0));
                    _mm256_storeu_ps(pmax.add(c + 8), _mm256_max_ps(_mm256_loadu_ps(pmax.add(c + 8)), r1));
                    d0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(paw.add(c)), d0);
                    d1 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(paw.add(c + 8)), d1);
                    c += 16;
                }
                d0 = _mm256_add_ps(d0, d1);
                while c + 8 <= cols {
                    let r0 = _mm256_loadu_ps(row.add(c));
                    _mm256_storeu_ps(pmean.add(c), _mm256_add_ps(_mm256_loadu_ps(pmean.add(c)), r0));
                    _mm256_storeu_ps(pmax.add(c), _mm256_max_ps(_mm256_loadu_ps(pmax.add(c)), r0));
                    d0 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(paw.add(c)), d0);
                    c += 8;
                }
                let mut sc = attn_b + hsum256_ps(d0);
                while c < cols {
                    let v = *row.add(c);
                    *pmean.add(c) += v;
                    if v > *pmax.add(c) {
                        *pmax.add(c) = v;
                    }
                    sc += v * *paw.add(c);
                    c += 1;
                }
                if sc > max_sc {
                    max_sc = sc;
                }
                *attn_scores.get_unchecked_mut(t) = sc;
            }

            // Scale mean_p by 1 / rows
            let inv_l = 1.0f32 / (rows as f32);
            let vinv_l = _mm256_set1_ps(inv_l);
            c = 0;
            while c + 8 <= cols {
                _mm256_storeu_ps(pmean.add(c), _mm256_mul_ps(_mm256_loadu_ps(pmean.add(c)), vinv_l));
                c += 8;
            }
            while c < cols {
                *pmean.add(c) *= inv_l;
                c += 1;
            }

            // Softmax attn_scores
            let mut sum_exp = 0.0f32;
            let pa_sc = attn_scores.as_mut_ptr();
            let vmax = _mm256_set1_ps(max_sc);
            let vlo = _mm256_set1_ps(-80.0);
            let mut vsum = _mm256_setzero_ps();
            let mut t = 0usize;
            while t + 8 <= rows {
                let x = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(pa_sc.add(t)), vmax), vlo);
                let ex = fast_exp_ps_avx2(x);
                _mm256_storeu_ps(pa_sc.add(t), ex);
                vsum = _mm256_add_ps(vsum, ex);
                t += 8;
            }
            sum_exp += hsum256_ps(vsum);
            while t < rows {
                let ex = (*pa_sc.add(t) - max_sc).max(-80.0).exp();
                *pa_sc.add(t) = ex;
                sum_exp += ex;
                t += 1;
            }
            let inv_exp = 1.0f32 / sum_exp;

            // Pass 2: attention weighted sum across rows
            for t in 0..rows {
                let w = *pa_sc.add(t) * inv_exp;
                let vw = _mm256_set1_ps(w);
                let row = ph.add(t * cols);
                c = 0;
                while c + 16 <= cols {
                    let a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c)), vw, _mm256_loadu_ps(pattn.add(c)));
                    let a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c + 8)), vw, _mm256_loadu_ps(pattn.add(c + 8)));
                    _mm256_storeu_ps(pattn.add(c), a0);
                    _mm256_storeu_ps(pattn.add(c + 8), a1);
                    c += 16;
                }
                while c + 8 <= cols {
                    let a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c)), vw, _mm256_loadu_ps(pattn.add(c)));
                    _mm256_storeu_ps(pattn.add(c), a0);
                    c += 8;
                }
                while c < cols {
                    *pattn.add(c) += *row.add(c) * w;
                    c += 1;
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use avx2_impl::{
    acc_i8_scaled_avx2, acc_u4_scaled_avx2, add_bias_layernorm_silu_rows_avx2,
    add_res_bias_layernorm_silu_rows_avx2, dot_f32_avx2, dw_conv5_silu_quantize_u7_rows_avx2,
    dw_conv5_silu_rows_avx2, emb_bag_i8_avx2_f16c, emb_bag_u4_48_avx2_f16c, gemv_f32_avx2,
    layernorm_f32_avx2, silu_inplace_avx2, softmax_f32_avx2, tri_pool_rows_avx2,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_add_bias_ln_silu_ref(
        h: &mut [f32],
        rows: usize,
        cols: usize,
        bias: &[f32],
        nw: &[f32],
        nb: &[f32],
    ) {
        let inv = 1.0f64 / (cols as f64);
        for t in 0..rows {
            let row = &mut h[t * cols..(t + 1) * cols];
            let mut sum = 0.0f64;
            for c in 0..cols {
                row[c] += bias[c];
                sum += row[c] as f64;
            }
            let mean = sum * inv;
            let mut var = 0.0f64;
            for &v in row.iter() {
                let d = (v as f64) - mean;
                var += d * d;
            }
            let inv_std = 1.0f64 / (var * inv + 1e-5f64).sqrt();
            for c in 0..cols {
                let norm = ((row[c] as f64) - mean) * inv_std * (nw[c] as f64) + (nb[c] as f64);
                row[c] = silu_scalar(norm as f32);
            }
        }
    }

    #[test]
    fn layernorm_two_pass_matches_f64_reference_under_large_mean() {
        // Large mean + tiny variance would suffer catastrophic cancellation in single-pass E[x^2]-E[x]^2.
        let rows = 3usize;
        let cols = 192usize;
        let mut h_simd = vec![0.0f32; rows * cols];
        let mut bias = vec![0.0f32; cols];
        let mut nw = vec![1.0f32; cols];
        let mut nb = vec![0.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                let offset = if r == 1 { 5000.0 } else { 0.5 };
                h_simd[r * cols + c] = offset + ((c as f32) * 0.013).sin() * 0.05;
            }
        }
        for c in 0..cols {
            bias[c] = ((c as f32) * 0.07).cos() * 0.02;
            nw[c] = 0.8 + 0.4 * ((c as f32) * 0.11).sin().abs();
            nb[c] = ((c as f32) * 0.05).sin() * 0.1;
        }

        let mut h_ref = h_simd.clone();
        scalar_add_bias_ln_silu_ref(&mut h_ref, rows, cols, &bias, &nw, &nb);
        add_bias_layernorm_silu_rows(&mut h_simd, rows, cols, &bias, &nw, &nb);

        let max_diff_all = h_simd
            .iter()
            .zip(h_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_normal = h_simd[..cols]
            .iter()
            .zip(h_ref[..cols].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Normal scale matches f64 reference to ~1e-5; extreme 100_000:1 mean/std row stays
        // within f32 mean-rounding (~1e-3) instead of suffering single-pass catastrophic cancellation (> 1.0).
        assert!(max_diff_normal < 1e-5, "normal LayerNorm diff too large: {max_diff_normal}");
        assert!(max_diff_all < 2e-3, "large-mean LayerNorm diff too large: {max_diff_all}");
    }
}
