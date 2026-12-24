//! High-throughput AVX2 (`VPMADDUBSW`), ARM64 NEON (`SDOT` / `vmull_s8`), and WebAssembly
//! `simd128` (`i32x4_dot_i16x8`) INT8 GEMM & GEMV microkernels.
//!
//! Uses mathematically saturation-free `u7 [0, 127]` activations × symmetric per-channel
//! `i8 [-127, 127]` weights (`2 * 127 * 127 = 32,258 <= 32,767`, zero `i16` saturation ever).
//! Weights are packed once at model load into cache-line-aligned `16N × 4K` panels (64 B/tile),
//! shrinking Stage-2 working weights by 4× so they stay resident in L1/L2 cache.

#![cfg_attr(
    not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )),
    allow(dead_code, unused_variables, unused_imports)
)]

#[cfg(target_arch = "aarch64")]
use crate::simd::has_aarch64_dotprod;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::simd::has_avx2_fma;

/// Packed symmetric per-output-channel INT8 matrix for `[M, K] × [K, N] -> [M, N]`.
///
/// Memory layout: `[n_panels][k_blocks][2][8][4]` bytes (`64` bytes per `(nb, kb)` tile):
/// - First 32 bytes: cols `nb*16 .. nb*16+8`, each col holds 4 consecutive `K` weights.
/// - Next 32 bytes:  cols `nb*16+8 .. nb*16+16`, each col holds 4 consecutive `K` weights.
pub struct PackedI8Matrix {
    pub k_orig: usize,
    pub k_pad: usize,
    pub n_orig: usize,
    pub n_pad: usize,
    pub data: Vec<i8>,
    pub scale_w: Vec<f32>,
    /// Precomputed `scale_w[n] * sum_k(q_w[k, n])` for zero-cost asymmetric `a_min` offset correction.
    pub col_sum_w: Vec<f32>,
}

impl PackedI8Matrix {
    /// Pack from row-major `[K, N]` weights (`w[k * n_orig + n]`, e.g. `pw_w`, `conv3/5/7`).
    pub fn from_kn_f32(w: &[f32], k_orig: usize, n_orig: usize) -> Self {
        debug_assert_eq!(w.len(), k_orig * n_orig);
        let k_pad = (k_orig + 3) & !3;
        let n_pad = (n_orig + 15) & !15;
        let n_panels = n_pad / 16;
        let k_blocks = k_pad / 4;

        let mut data = vec![0i8; n_panels * k_blocks * 64];
        let mut scale_w = vec![0.0f32; n_pad];
        let mut col_sum_w = vec![0.0f32; n_pad];

        for n in 0..n_orig {
            let mut max_abs = 0.0f32;
            for k in 0..k_orig {
                let a = w[k * n_orig + n].abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs <= 1e-8 {
                continue;
            }
            let sc = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            scale_w[n] = sc;

            let nb = n / 16;
            let n_in = n % 16;
            let half = n_in / 8;
            let lane = n_in % 8;
            let panel_base = nb * k_blocks * 64;

            let mut sum_q = 0i32;
            for k in 0..k_orig {
                let q = (w[k * n_orig + n] * inv).round().clamp(-127.0, 127.0) as i8;
                sum_q += q as i32;
                let kb = k / 4;
                let k_in = k % 4;
                let off = panel_base + kb * 64 + half * 32 + lane * 4 + k_in;
                data[off] = q;
            }
            col_sum_w[n] = (sum_q as f32) * sc;
        }

        Self {
            k_orig,
            k_pad,
            n_orig,
            n_pad,
            data,
            scale_w,
            col_sum_w,
        }
    }

    /// Pack from transposed row-major `[N, K]` weights (`w[n * k_orig + k]`, e.g. `proj_w`, `trunk_w`, `fc1_w`, `fc2_w`).
    pub fn from_nk_f32(w: &[f32], n_orig: usize, k_orig: usize) -> Self {
        debug_assert_eq!(w.len(), n_orig * k_orig);
        let k_pad = (k_orig + 3) & !3;
        let n_pad = (n_orig + 15) & !15;
        let n_panels = n_pad / 16;
        let k_blocks = k_pad / 4;

        let mut data = vec![0i8; n_panels * k_blocks * 64];
        let mut scale_w = vec![0.0f32; n_pad];
        let mut col_sum_w = vec![0.0f32; n_pad];

        for n in 0..n_orig {
            let row = &w[n * k_orig..(n + 1) * k_orig];
            let mut max_abs = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs <= 1e-8 {
                continue;
            }
            let sc = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            scale_w[n] = sc;

            let nb = n / 16;
            let n_in = n % 16;
            let half = n_in / 8;
            let lane = n_in % 8;
            let panel_base = nb * k_blocks * 64;

            let mut sum_q = 0i32;
            for (k, &v) in row.iter().enumerate() {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                sum_q += q as i32;
                let kb = k / 4;
                let k_in = k % 4;
                let off = panel_base + kb * 64 + half * 32 + lane * 4 + k_in;
                data[off] = q;
            }
            col_sum_w[n] = (sum_q as f32) * sc;
        }

        Self {
            k_orig,
            k_pad,
            n_orig,
            n_pad,
            data,
            scale_w,
            col_sum_w,
        }
    }
}

/// Pre-quantized byte embedding table (`257 × e_dim`) in `u7 [0, 127]` with exact `0.0` pad code.
pub struct QuantizedByteEmbed {
    pub table_q: Vec<u8>,
    pub a_min: f32,
    pub a_scale: f32,
    pub zero_q: u8,
}

impl QuantizedByteEmbed {
    pub fn from_f32(embed_w: &[f32]) -> Self {
        let mut lo = 0.0f32;
        let mut hi = 0.0f32;
        for &v in embed_w {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        // Choose scale & zero_q so `0.0` maps to an EXACT integer code `zero_q` in [0, 127]
        let span = (hi - lo).max(1e-6);
        let raw_sc = span / 126.0; // leave 1 step slack for exact zero snapping
        let zero_q = ((-lo) / raw_sc).round().clamp(0.0, 127.0) as u8;
        let sc_lo = if zero_q > 0 { (-lo) / (zero_q as f32) } else { raw_sc };
        let sc_hi = if zero_q < 127 {
            hi / ((127 - zero_q) as f32)
        } else {
            raw_sc
        };
        let a_scale = sc_lo.max(sc_hi).max(1e-8);
        let a_min = -(zero_q as f32) * a_scale;
        let inv_sc = 1.0f32 / a_scale;

        let mut table_q = Vec::with_capacity(embed_w.len());
        for &v in embed_w {
            let q = ((v - a_min) * inv_sc).round().clamp(0.0, 127.0) as u8;
            table_q.push(q);
        }
        Self {
            table_q,
            a_min,
            a_scale,
            zero_q,
        }
    }
}

/// Strided AVX2 INT8 GEMM: `C[m, n] = sum_k A_deq[m, k] * W_deq[k, n]`.
///
/// - `a_stride`: byte stride between rows of `a_q` (`k_pad` for `pw_conv`, `e_dim` for `conv3/5/7`).
/// - `a_meta_stride`: `1` for per-row `(a_min[m], a_scale[m])`, `0` for uniform `(a_min[0], a_scale[0])`.
/// - `c_stride`: float stride between rows of `c_out`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_u7_i8_strided(
    m: usize,
    a_q: *const u8,
    a_stride: usize,
    a_min: *const f32,
    a_scale: *const f32,
    a_meta_stride: usize,
    b: &PackedI8Matrix,
    c_out: *mut f32,
    c_stride: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        unsafe {
            avx2_qgemm::gemm_u7_i8_avx2(
                m,
                a_q,
                a_stride,
                a_min,
                a_scale,
                a_meta_stride,
                b,
                c_out,
                c_stride,
            );
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_dotprod() {
            unsafe {
                neon_qgemm::gemm_u7_i8_neon_sdot(
                    m,
                    a_q,
                    a_stride,
                    a_min,
                    a_scale,
                    a_meta_stride,
                    b,
                    c_out,
                    c_stride,
                );
            }
        } else {
            unsafe {
                neon_qgemm::gemm_u7_i8_neon_asimd(
                    m,
                    a_q,
                    a_stride,
                    a_min,
                    a_scale,
                    a_meta_stride,
                    b,
                    c_out,
                    c_stride,
                );
            }
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe {
            wasm_qgemm::gemm_u7_i8_wasm(
                m,
                a_q,
                a_stride,
                a_min,
                a_scale,
                a_meta_stride,
                b,
                c_out,
                c_stride,
            );
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        unreachable!("PackedI8Matrix is only created when has_fast_qgemm() is true");
    }
}

/// Single-row INT8 GEMV: `out[n] = (dot(x, W[:, n]) + bias[n]) * out_scale`.
#[inline]
pub fn gemv_u7_i8_bias_scale(
    x: &[f32],
    b: &PackedI8Matrix,
    bias: &[f32],
    out: &mut [f32],
    out_scale: f32,
    q_scratch: &mut Vec<u8>,
) {
    debug_assert_eq!(x.len(), b.k_orig);
    debug_assert_eq!(out.len(), b.n_orig);
    debug_assert_eq!(bias.len(), b.n_orig);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        unsafe {
            avx2_qgemm::gemv_u7_i8_avx2(x, b, bias, out, out_scale, q_scratch);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_dotprod() {
            unsafe {
                neon_qgemm::gemv_u7_i8_neon_sdot(x, b, bias, out, out_scale, q_scratch);
            }
        } else {
            unsafe {
                neon_qgemm::gemv_u7_i8_neon_asimd(x, b, bias, out, out_scale, q_scratch);
            }
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe {
            wasm_qgemm::gemv_u7_i8_wasm(x, b, bias, out, out_scale, q_scratch);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        unreachable!("PackedI8Matrix is only created when has_fast_qgemm() is true");
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2_qgemm {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::PackedI8Matrix;

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn quantize_one_row_u7_avx2(
        px: *const f32,
        k_orig: usize,
        k_pad: usize,
        pq: *mut u8,
    ) -> (f32, f32) {
        unsafe {
            let mut vmin0 = _mm256_set1_ps(f32::INFINITY);
            let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut vmin1 = vmin0;
            let mut vmax1 = vmax0;
            let mut k = 0usize;
            while k + 16 <= k_orig {
                let v0 = _mm256_loadu_ps(px.add(k));
                let v1 = _mm256_loadu_ps(px.add(k + 8));
                vmin0 = _mm256_min_ps(vmin0, v0);
                vmax0 = _mm256_max_ps(vmax0, v0);
                vmin1 = _mm256_min_ps(vmin1, v1);
                vmax1 = _mm256_max_ps(vmax1, v1);
                k += 16;
            }
            vmin0 = _mm256_min_ps(vmin0, vmin1);
            vmax0 = _mm256_max_ps(vmax0, vmax1);
            while k + 8 <= k_orig {
                let v0 = _mm256_loadu_ps(px.add(k));
                vmin0 = _mm256_min_ps(vmin0, v0);
                vmax0 = _mm256_max_ps(vmax0, v0);
                k += 8;
            }
            let min128 = _mm_min_ps(_mm256_castps256_ps128(vmin0), _mm256_extractf128_ps(vmin0, 1));
            let min64 = _mm_min_ps(min128, _mm_movehdup_ps(min128));
            let mut lo = _mm_cvtss_f32(_mm_min_ss(min64, _mm_movehl_ps(min64, min64)));

            let max128 = _mm_max_ps(_mm256_castps256_ps128(vmax0), _mm256_extractf128_ps(vmax0, 1));
            let max64 = _mm_max_ps(max128, _mm_movehdup_ps(max128));
            let mut hi = _mm_cvtss_f32(_mm_max_ss(max64, _mm_movehl_ps(max64, max64)));

            while k < k_orig {
                let v = *px.add(k);
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                k += 1;
            }

            let span = hi - lo;
            if span <= 1e-8 || !span.is_finite() {
                std::ptr::write_bytes(pq, 0, k_pad);
                return (lo, 0.0);
            }
            let sc = span / 127.0;
            let inv = 127.0 / span;
            let vlo = _mm256_set1_ps(lo);
            let vinv = _mm256_set1_ps(inv);
            let vzero = _mm256_setzero_si256();
            let v127 = _mm256_set1_epi32(127);
            let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

            k = 0;
            while k + 32 <= k_orig {
                let f0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(k)), vlo), vinv);
                let f1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(k + 8)), vlo), vinv);
                let f2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(k + 16)), vlo), vinv);
                let f3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px.add(k + 24)), vlo), vinv);
                let i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f0), vzero), v127);
                let i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f1), vzero), v127);
                let i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f2), vzero), v127);
                let i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f3), vzero), v127);
                let p01 = _mm256_packs_epi32(i0, i1);
                let p23 = _mm256_packs_epi32(i2, i3);
                let packed = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm);
                _mm256_storeu_si256(pq.add(k) as *mut __m256i, packed);
                k += 32;
            }
            while k < k_orig {
                *pq.add(k) = ((*px.add(k) - lo) * inv).round().clamp(0.0, 127.0) as u8;
                k += 1;
            }
            while k < k_pad {
                *pq.add(k) = 0;
                k += 1;
            }
            (lo, sc)
        }
    }

    /// 4×16 register-blocked AVX2 `VPMADDUBSW + VPMADDWD` GEMM microkernel.
    /// Streams each 16-col B panel (7.5 KB for K=480) straight out of L1D across all M rows.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_u7_i8_avx2(
        m: usize,
        a_q: *const u8,
        a_stride: usize,
        a_min: *const f32,
        a_scale: *const f32,
        a_meta_stride: usize,
        b: &PackedI8Matrix,
        c_out: *mut f32,
        c_stride: usize,
    ) {
        unsafe {
            let k_blocks = b.k_pad / 4;
            let n_panels = b.n_pad / 16;
            let n_orig = b.n_orig;
            let pb_base = b.data.as_ptr();
            let psw = b.scale_w.as_ptr();
            let pcs = b.col_sum_w.as_ptr();
            let ones16 = _mm256_set1_epi16(1);

            for nb in 0..n_panels {
                let n0 = nb * 16;
                let panel = pb_base.add(nb * k_blocks * 64);
                let vsw0 = _mm256_loadu_ps(psw.add(n0));
                let vsw1 = _mm256_loadu_ps(psw.add(n0 + 8));
                let vcs0 = _mm256_loadu_ps(pcs.add(n0));
                let vcs1 = _mm256_loadu_ps(pcs.add(n0 + 8));
                let full_n = n0 + 16 <= n_orig;

                let mut mi = 0usize;
                while mi + 4 <= m {
                    let a0 = a_q.add(mi * a_stride);
                    let a1 = a_q.add((mi + 1) * a_stride);
                    let a2 = a_q.add((mi + 2) * a_stride);
                    let a3 = a_q.add((mi + 3) * a_stride);

                    let mut c00 = _mm256_setzero_si256();
                    let mut c01 = _mm256_setzero_si256();
                    let mut c10 = _mm256_setzero_si256();
                    let mut c11 = _mm256_setzero_si256();
                    let mut c20 = _mm256_setzero_si256();
                    let mut c21 = _mm256_setzero_si256();
                    let mut c30 = _mm256_setzero_si256();
                    let mut c31 = _mm256_setzero_si256();

                    let mut kb = 0usize;
                    let mut bp = panel;
                    while kb + 2 <= k_blocks {
                        let k0 = kb * 4;
                        // Unroll step 0
                        let b0 = _mm256_loadu_si256(bp as *const __m256i);
                        let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);

                        let av0 = _mm256_set1_epi32(std::ptr::read_unaligned(a0.add(k0) as *const i32));
                        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(_mm256_maddubs_epi16(av0, b0), ones16));
                        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(_mm256_maddubs_epi16(av0, b1), ones16));

                        let av1 = _mm256_set1_epi32(std::ptr::read_unaligned(a1.add(k0) as *const i32));
                        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(_mm256_maddubs_epi16(av1, b0), ones16));
                        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(_mm256_maddubs_epi16(av1, b1), ones16));

                        let av2 = _mm256_set1_epi32(std::ptr::read_unaligned(a2.add(k0) as *const i32));
                        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(_mm256_maddubs_epi16(av2, b0), ones16));
                        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(_mm256_maddubs_epi16(av2, b1), ones16));

                        let av3 = _mm256_set1_epi32(std::ptr::read_unaligned(a3.add(k0) as *const i32));
                        c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(_mm256_maddubs_epi16(av3, b0), ones16));
                        c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(_mm256_maddubs_epi16(av3, b1), ones16));

                        // Unroll step 1
                        let k1 = k0 + 4;
                        let b2 = _mm256_loadu_si256(bp.add(64) as *const __m256i);
                        let b3 = _mm256_loadu_si256(bp.add(96) as *const __m256i);

                        let av0b = _mm256_set1_epi32(std::ptr::read_unaligned(a0.add(k1) as *const i32));
                        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(_mm256_maddubs_epi16(av0b, b2), ones16));
                        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(_mm256_maddubs_epi16(av0b, b3), ones16));

                        let av1b = _mm256_set1_epi32(std::ptr::read_unaligned(a1.add(k1) as *const i32));
                        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(_mm256_maddubs_epi16(av1b, b2), ones16));
                        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(_mm256_maddubs_epi16(av1b, b3), ones16));

                        let av2b = _mm256_set1_epi32(std::ptr::read_unaligned(a2.add(k1) as *const i32));
                        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(_mm256_maddubs_epi16(av2b, b2), ones16));
                        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(_mm256_maddubs_epi16(av2b, b3), ones16));

                        let av3b = _mm256_set1_epi32(std::ptr::read_unaligned(a3.add(k1) as *const i32));
                        c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(_mm256_maddubs_epi16(av3b, b2), ones16));
                        c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(_mm256_maddubs_epi16(av3b, b3), ones16));

                        bp = bp.add(128);
                        kb += 2;
                    }
                    while kb < k_blocks {
                        let k0 = kb * 4;
                        let b0 = _mm256_loadu_si256(bp as *const __m256i);
                        let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);

                        let av0 = _mm256_set1_epi32(std::ptr::read_unaligned(a0.add(k0) as *const i32));
                        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(_mm256_maddubs_epi16(av0, b0), ones16));
                        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(_mm256_maddubs_epi16(av0, b1), ones16));

                        let av1 = _mm256_set1_epi32(std::ptr::read_unaligned(a1.add(k0) as *const i32));
                        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(_mm256_maddubs_epi16(av1, b0), ones16));
                        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(_mm256_maddubs_epi16(av1, b1), ones16));

                        let av2 = _mm256_set1_epi32(std::ptr::read_unaligned(a2.add(k0) as *const i32));
                        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(_mm256_maddubs_epi16(av2, b0), ones16));
                        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(_mm256_maddubs_epi16(av2, b1), ones16));

                        let av3 = _mm256_set1_epi32(std::ptr::read_unaligned(a3.add(k0) as *const i32));
                        c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(_mm256_maddubs_epi16(av3, b0), ones16));
                        c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(_mm256_maddubs_epi16(av3, b1), ones16));

                        bp = bp.add(64);
                        kb += 1;
                    }

                    // Dequantize & store 4 rows × 16 cols
                    let accs = [(c00, c01), (c10, c11), (c20, c21), (c30, c31)];
                    for (r, &(lo_i, hi_i)) in accs.iter().enumerate() {
                        let row_idx = mi + r;
                        let meta_idx = row_idx * a_meta_stride;
                        let vsa = _mm256_set1_ps(*a_scale.add(meta_idx));
                        let vmin = _mm256_set1_ps(*a_min.add(meta_idx));
                        let f0 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(lo_i),
                            _mm256_mul_ps(vsa, vsw0),
                            _mm256_mul_ps(vmin, vcs0),
                        );
                        let f1 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(hi_i),
                            _mm256_mul_ps(vsa, vsw1),
                            _mm256_mul_ps(vmin, vcs1),
                        );
                        let dst = c_out.add(row_idx * c_stride + n0);
                        if full_n {
                            _mm256_storeu_ps(dst, f0);
                            _mm256_storeu_ps(dst.add(8), f1);
                        } else {
                            let mut tmp = [0.0f32; 16];
                            _mm256_storeu_ps(tmp.as_mut_ptr(), f0);
                            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), f1);
                            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, n_orig - n0);
                        }
                    }
                    mi += 4;
                }

                // Remainder rows (1..3)
                while mi < m {
                    let a0 = a_q.add(mi * a_stride);
                    let mut c00 = _mm256_setzero_si256();
                    let mut c01 = _mm256_setzero_si256();
                    let mut bp = panel;
                    for kb in 0..k_blocks {
                        let k0 = kb * 4;
                        let b0 = _mm256_loadu_si256(bp as *const __m256i);
                        let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);
                        let av0 = _mm256_set1_epi32(std::ptr::read_unaligned(a0.add(k0) as *const i32));
                        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(_mm256_maddubs_epi16(av0, b0), ones16));
                        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(_mm256_maddubs_epi16(av0, b1), ones16));
                        bp = bp.add(64);
                    }
                    let meta_idx = mi * a_meta_stride;
                    let vsa = _mm256_set1_ps(*a_scale.add(meta_idx));
                    let vmin = _mm256_set1_ps(*a_min.add(meta_idx));
                    let f0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(c00),
                        _mm256_mul_ps(vsa, vsw0),
                        _mm256_mul_ps(vmin, vcs0),
                    );
                    let f1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(c01),
                        _mm256_mul_ps(vsa, vsw1),
                        _mm256_mul_ps(vmin, vcs1),
                    );
                    let dst = c_out.add(mi * c_stride + n0);
                    if full_n {
                        _mm256_storeu_ps(dst, f0);
                        _mm256_storeu_ps(dst.add(8), f1);
                    } else {
                        let mut tmp = [0.0f32; 16];
                        _mm256_storeu_ps(tmp.as_mut_ptr(), f0);
                        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), f1);
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, n_orig - n0);
                    }
                    mi += 1;
                }
            }
        }
    }

    /// 1×32 unrolled AVX2 INT8 GEMV: `out[n] = (dot(x, W[:, n]) + bias[n]) * out_scale`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn gemv_u7_i8_avx2(
        x: &[f32],
        b: &PackedI8Matrix,
        bias: &[f32],
        out: &mut [f32],
        out_scale: f32,
        q_scratch: &mut Vec<u8>,
    ) {
        unsafe {
            let k_orig = b.k_orig;
            let k_pad = b.k_pad;
            let k_blocks = k_pad / 4;
            let n_panels = b.n_pad / 16;
            let n_orig = b.n_orig;

            q_scratch.resize(k_pad, 0u8);
            let (a_min, a_scale) = quantize_one_row_u7_avx2(x.as_ptr(), k_orig, k_pad, q_scratch.as_mut_ptr());

            let pa = q_scratch.as_ptr();
            let pb_base = b.data.as_ptr();
            let psw = b.scale_w.as_ptr();
            let pcs = b.col_sum_w.as_ptr();
            let pbias = bias.as_ptr();
            let po = out.as_mut_ptr();

            let ones16 = _mm256_set1_epi16(1);
            let vsa = _mm256_set1_ps(a_scale);
            let vmin = _mm256_set1_ps(a_min);
            let vout_sc = _mm256_set1_ps(out_scale);

            let mut nb = 0usize;
            // Process 2 panels (32 output cols) simultaneously to reuse `av` across 4×8 lanes
            while nb + 2 <= n_panels && (nb + 2) * 16 <= n_orig {
                let n0 = nb * 16;
                let p0 = pb_base.add(nb * k_blocks * 64);
                let p1 = pb_base.add((nb + 1) * k_blocks * 64);

                let mut c0 = _mm256_setzero_si256();
                let mut c1 = _mm256_setzero_si256();
                let mut c2 = _mm256_setzero_si256();
                let mut c3 = _mm256_setzero_si256();

                for kb in 0..k_blocks {
                    let av = _mm256_set1_epi32(std::ptr::read_unaligned(pa.add(kb * 4) as *const i32));
                    let bp0 = p0.add(kb * 64);
                    let bp1 = p1.add(kb * 64);
                    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(bp0 as *const __m256i)), ones16));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(bp0.add(32) as *const __m256i)), ones16));
                    c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(bp1 as *const __m256i)), ones16));
                    c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(bp1.add(32) as *const __m256i)), ones16));
                }

                let accs = [(c0, 0usize), (c1, 8), (c2, 16), (c3, 24)];
                for &(ci, off) in &accs {
                    let idx = n0 + off;
                    let dot = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(ci),
                        _mm256_mul_ps(vsa, _mm256_loadu_ps(psw.add(idx))),
                        _mm256_fmadd_ps(vmin, _mm256_loadu_ps(pcs.add(idx)), _mm256_loadu_ps(pbias.add(idx))),
                    );
                    _mm256_storeu_ps(po.add(idx), _mm256_mul_ps(dot, vout_sc));
                }
                nb += 2;
            }

            while nb < n_panels {
                let n0 = nb * 16;
                let p0 = pb_base.add(nb * k_blocks * 64);
                let mut c0 = _mm256_setzero_si256();
                let mut c1 = _mm256_setzero_si256();
                for kb in 0..k_blocks {
                    let av = _mm256_set1_epi32(std::ptr::read_unaligned(pa.add(kb * 4) as *const i32));
                    let bp0 = p0.add(kb * 64);
                    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(bp0 as *const __m256i)), ones16));
                    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_loadu_si256(bp0.add(32) as *const __m256i)), ones16));
                }
                if n0 + 16 <= n_orig {
                    let d0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(c0),
                        _mm256_mul_ps(vsa, _mm256_loadu_ps(psw.add(n0))),
                        _mm256_fmadd_ps(vmin, _mm256_loadu_ps(pcs.add(n0)), _mm256_loadu_ps(pbias.add(n0))),
                    );
                    let d1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(c1),
                        _mm256_mul_ps(vsa, _mm256_loadu_ps(psw.add(n0 + 8))),
                        _mm256_fmadd_ps(vmin, _mm256_loadu_ps(pcs.add(n0 + 8)), _mm256_loadu_ps(pbias.add(n0 + 8))),
                    );
                    _mm256_storeu_ps(po.add(n0), _mm256_mul_ps(d0, vout_sc));
                    _mm256_storeu_ps(po.add(n0 + 8), _mm256_mul_ps(d1, vout_sc));
                } else {
                    let mut tmp = [0.0f32; 16];
                    let f0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(c0),
                        _mm256_mul_ps(vsa, _mm256_loadu_ps(psw.add(n0))),
                        _mm256_mul_ps(vmin, _mm256_loadu_ps(pcs.add(n0))),
                    );
                    let f1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(c1),
                        _mm256_mul_ps(vsa, _mm256_loadu_ps(psw.add(n0 + 8))),
                        _mm256_mul_ps(vmin, _mm256_loadu_ps(pcs.add(n0 + 8))),
                    );
                    _mm256_storeu_ps(tmp.as_mut_ptr(), f0);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), f1);
                    let rem = n_orig - n0;
                    for (j, &val) in tmp.iter().enumerate().take(rem) {
                        *po.add(n0 + j) = (val + *pbias.add(n0 + j)) * out_scale;
                    }
                }
                nb += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_qgemm {
    use std::arch::aarch64::*;

    use super::PackedI8Matrix;

    #[inline]
    unsafe fn quantize_one_row_u7_neon(
        px: *const f32,
        k_orig: usize,
        k_pad: usize,
        pq: *mut u8,
    ) -> (f32, f32) {
        unsafe {
            let mut vmin = vdupq_n_f32(f32::INFINITY);
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            let mut k = 0usize;
            while k + 4 <= k_orig {
                let v = vld1q_f32(px.add(k));
                vmin = vminq_f32(vmin, v);
                vmax = vmaxq_f32(vmax, v);
                k += 4;
            }
            let mut lo = vminvq_f32(vmin);
            let mut hi = vmaxvq_f32(vmax);
            while k < k_orig {
                let v = *px.add(k);
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                k += 1;
            }
            let span = hi - lo;
            if span <= 1e-8 || !span.is_finite() {
                std::ptr::write_bytes(pq, 0, k_pad);
                return (lo, 0.0);
            }
            let sc = span / 127.0;
            let inv = 127.0 / span;
            let vlo = vdupq_n_f32(lo);
            let vzero = vdupq_n_s32(0);
            let v127 = vdupq_n_s32(127);
            k = 0;
            while k + 16 <= k_orig {
                let i0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(px.add(k)), vlo), inv)), vzero), v127);
                let i1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(px.add(k + 4)), vlo), inv)), vzero), v127);
                let i2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(px.add(k + 8)), vlo), inv)), vzero), v127);
                let i3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(px.add(k + 12)), vlo), inv)), vzero), v127);
                let p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                let p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_u8(pq.add(k), vcombine_u8(vqmovun_s16(p01), vqmovun_s16(p23)));
                k += 16;
            }
            while k < k_orig {
                *pq.add(k) = ((*px.add(k) - lo) * inv).round().clamp(0.0, 127.0) as u8;
                k += 1;
            }
            while k < k_pad {
                *pq.add(k) = 0;
                k += 1;
            }
            (lo, sc)
        }
    }

    #[inline(always)]
    unsafe fn store_panel16_neon(
        acc: [int32x4_t; 4],
        am: f32,
        asc: f32,
        psw: *const f32,
        pcs: *const f32,
        out: *mut f32,
        n0: usize,
        n_orig: usize,
    ) {
        unsafe {
            let vmin = vdupq_n_f32(am);
            let vsa = vdupq_n_f32(asc);
            if n0 + 16 <= n_orig {
                for j in 0..4usize {
                    let off = n0 + j * 4;
                    let sw = vmulq_f32(vsa, vld1q_f32(psw.add(off)));
                    let base = vmulq_f32(vmin, vld1q_f32(pcs.add(off)));
                    vst1q_f32(out.add(off), vfmaq_f32(base, vcvtq_f32_s32(acc[j]), sw));
                }
            } else {
                let mut tmp = [0.0f32; 16];
                for j in 0..4usize {
                    let off = n0 + j * 4;
                    let sw = vmulq_f32(vsa, vld1q_f32(psw.add(off)));
                    let base = vmulq_f32(vmin, vld1q_f32(pcs.add(off)));
                    vst1q_f32(tmp.as_mut_ptr().add(j * 4), vfmaq_f32(base, vcvtq_f32_s32(acc[j]), sw));
                }
                let rem = n_orig - n0;
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), out.add(n0), rem);
            }
        }
    }

    /// Stable inline-assembly wrapper for ARMv8.2+ `SDOT` (avoids unstable `stdarch_neon_dotprod`).
    #[inline]
    #[target_feature(enable = "dotprod")]
    unsafe fn sdot_s32_s8(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        unsafe {
            std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    /// ARM64 `SDOT` (`sdot v.4s, v.16b, v.16b`) 2×16 register-blocked GEMM using the exact `16N×4K` packed tiles.
    /// Since `u7` activations are in `[0, 127]`, they reinterpret identically as signed `i8`!
    #[target_feature(enable = "dotprod")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_u7_i8_neon_sdot(
        m: usize,
        a_q: *const u8,
        a_stride: usize,
        a_min: *const f32,
        a_scale: *const f32,
        a_meta_stride: usize,
        b: &PackedI8Matrix,
        c_out: *mut f32,
        c_stride: usize,
    ) {
        unsafe {
            let k_blocks = b.k_pad / 4;
            let n_panels = b.n_pad / 16;
            let n_orig = b.n_orig;
            let pb = b.data.as_ptr();
            let psw = b.scale_w.as_ptr();
            let pcs = b.col_sum_w.as_ptr();

            for nb in 0..n_panels {
                let n0 = nb * 16;
                let panel = pb.add(nb * k_blocks * 64);
                let mut row = 0usize;
                while row + 2 <= m {
                    let ar0 = a_q.add(row * a_stride);
                    let ar1 = a_q.add((row + 1) * a_stride);
                    let mut c0 = [vdupq_n_s32(0); 4];
                    let mut c1 = [vdupq_n_s32(0); 4];
                    for kb in 0..k_blocks {
                        let a0 = vreinterpretq_s8_u32(vdupq_n_u32(std::ptr::read_unaligned(ar0.add(kb * 4) as *const u32)));
                        let a1 = vreinterpretq_s8_u32(vdupq_n_u32(std::ptr::read_unaligned(ar1.add(kb * 4) as *const u32)));
                        let bp = panel.add(kb * 64);
                        for j in 0..4usize {
                            let bv = vld1q_s8(bp.add(j * 16));
                            c0[j] = sdot_s32_s8(c0[j], a0, bv);
                            c1[j] = sdot_s32_s8(c1[j], a1, bv);
                        }
                    }
                    let m0 = row * a_meta_stride;
                    let m1 = (row + 1) * a_meta_stride;
                    store_panel16_neon(c0, *a_min.add(m0), *a_scale.add(m0), psw, pcs, c_out.add(row * c_stride), n0, n_orig);
                    store_panel16_neon(c1, *a_min.add(m1), *a_scale.add(m1), psw, pcs, c_out.add((row + 1) * c_stride), n0, n_orig);
                    row += 2;
                }
                if row < m {
                    let ar0 = a_q.add(row * a_stride);
                    let mut c0 = [vdupq_n_s32(0); 4];
                    for kb in 0..k_blocks {
                        let a0 = vreinterpretq_s8_u32(vdupq_n_u32(std::ptr::read_unaligned(ar0.add(kb * 4) as *const u32)));
                        let bp = panel.add(kb * 64);
                        for j in 0..4usize {
                            c0[j] = sdot_s32_s8(c0[j], a0, vld1q_s8(bp.add(j * 16)));
                        }
                    }
                    let m0 = row * a_meta_stride;
                    store_panel16_neon(c0, *a_min.add(m0), *a_scale.add(m0), psw, pcs, c_out.add(row * c_stride), n0, n_orig);
                }
            }
        }
    }

    /// Portable ARMv8.0 NEON (`asimd`-only, no `dotprod` required) `u7×i8` GEMM fallback.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_u7_i8_neon_asimd(
        m: usize,
        a_q: *const u8,
        a_stride: usize,
        a_min: *const f32,
        a_scale: *const f32,
        a_meta_stride: usize,
        b: &PackedI8Matrix,
        c_out: *mut f32,
        c_stride: usize,
    ) {
        unsafe {
            let k_blocks = b.k_pad / 4;
            let n_panels = b.n_pad / 16;
            let n_orig = b.n_orig;
            let pb = b.data.as_ptr();
            let psw = b.scale_w.as_ptr();
            let pcs = b.col_sum_w.as_ptr();

            for nb in 0..n_panels {
                let n0 = nb * 16;
                let panel = pb.add(nb * k_blocks * 64);
                for row in 0..m {
                    let ar = a_q.add(row * a_stride);
                    let mut acc = [vdupq_n_s32(0); 4];
                    for kb in 0..k_blocks {
                        let av = vreinterpretq_s8_u32(vdupq_n_u32(std::ptr::read_unaligned(ar.add(kb * 4) as *const u32)));
                        let a_lo = vget_low_s8(av);
                        let bp = panel.add(kb * 64);
                        for j in 0..4usize {
                            let bv = vld1q_s8(bp.add(j * 16));
                            let p01 = vpaddlq_s16(vmull_s8(a_lo, vget_low_s8(bv)));
                            let p23 = vpaddlq_s16(vmull_s8(a_lo, vget_high_s8(bv)));
                            acc[j] = vaddq_s32(acc[j], vpaddq_s32(p01, p23));
                        }
                    }
                    let mi = row * a_meta_stride;
                    store_panel16_neon(acc, *a_min.add(mi), *a_scale.add(mi), psw, pcs, c_out.add(row * c_stride), n0, n_orig);
                }
            }
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn gemv_u7_i8_neon_sdot(
        x: &[f32],
        b: &PackedI8Matrix,
        bias: &[f32],
        out: &mut [f32],
        out_scale: f32,
        q_scratch: &mut Vec<u8>,
    ) {
        unsafe {
            q_scratch.resize(b.k_pad, 0u8);
            let (a_min, a_scale) = quantize_one_row_u7_neon(x.as_ptr(), b.k_orig, b.k_pad, q_scratch.as_mut_ptr());
            gemm_u7_i8_neon_sdot(
                1,
                q_scratch.as_ptr(),
                b.k_pad,
                &a_min,
                &a_scale,
                0,
                b,
                out.as_mut_ptr(),
                b.n_orig,
            );
            for (o, &bi) in out.iter_mut().zip(bias.iter()) {
                *o = (*o + bi) * out_scale;
            }
        }
    }

    pub unsafe fn gemv_u7_i8_neon_asimd(
        x: &[f32],
        b: &PackedI8Matrix,
        bias: &[f32],
        out: &mut [f32],
        out_scale: f32,
        q_scratch: &mut Vec<u8>,
    ) {
        unsafe {
            q_scratch.resize(b.k_pad, 0u8);
            let (a_min, a_scale) = quantize_one_row_u7_neon(x.as_ptr(), b.k_orig, b.k_pad, q_scratch.as_mut_ptr());
            gemm_u7_i8_neon_asimd(
                1,
                q_scratch.as_ptr(),
                b.k_pad,
                &a_min,
                &a_scale,
                0,
                b,
                out.as_mut_ptr(),
                b.n_orig,
            );
            for (o, &bi) in out.iter_mut().zip(bias.iter()) {
                *o = (*o + bi) * out_scale;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_qgemm {
    use std::arch::wasm32::*;

    use super::PackedI8Matrix;

    #[inline]
    unsafe fn quantize_one_row_u7_wasm(
        px: *const f32,
        k_orig: usize,
        k_pad: usize,
        pq: *mut u8,
    ) -> (f32, f32) {
        unsafe {
            let mut vmin = f32x4_splat(f32::INFINITY);
            let mut vmax = f32x4_splat(f32::NEG_INFINITY);
            let mut k = 0usize;
            while k + 4 <= k_orig {
                let v = v128_load(px.add(k) as *const v128);
                vmin = f32x4_min(vmin, v);
                vmax = f32x4_max(vmax, v);
                k += 4;
            }
            let mut lo = f32x4_extract_lane::<0>(vmin)
                .min(f32x4_extract_lane::<1>(vmin))
                .min(f32x4_extract_lane::<2>(vmin))
                .min(f32x4_extract_lane::<3>(vmin));
            let mut hi = f32x4_extract_lane::<0>(vmax)
                .max(f32x4_extract_lane::<1>(vmax))
                .max(f32x4_extract_lane::<2>(vmax))
                .max(f32x4_extract_lane::<3>(vmax));
            while k < k_orig {
                let v = *px.add(k);
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                k += 1;
            }
            let span = hi - lo;
            if span <= 1e-8 || !span.is_finite() {
                std::ptr::write_bytes(pq, 0, k_pad);
                return (lo, 0.0);
            }
            let sc = span / 127.0;
            let inv = 127.0 / span;
            let vlo = f32x4_splat(lo);
            let vinv = f32x4_splat(inv);
            let vzero = i32x4_splat(0);
            let v127 = i32x4_splat(127);
            k = 0;
            while k + 16 <= k_orig {
                let i0 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(px.add(k) as *const v128), vlo), vinv))), vzero), v127);
                let i1 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(px.add(k + 4) as *const v128), vlo), vinv))), vzero), v127);
                let i2 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(px.add(k + 8) as *const v128), vlo), vinv))), vzero), v127);
                let i3 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(px.add(k + 12) as *const v128), vlo), vinv))), vzero), v127);
                let p01 = i16x8_narrow_i32x4(i0, i1);
                let p23 = i16x8_narrow_i32x4(i2, i3);
                v128_store(pq.add(k) as *mut v128, u8x16_narrow_i16x8(p01, p23));
                k += 16;
            }
            while k < k_orig {
                *pq.add(k) = ((*px.add(k) - lo) * inv).round().clamp(0.0, 127.0) as u8;
                k += 1;
            }
            while k < k_pad {
                *pq.add(k) = 0;
                k += 1;
            }
            (lo, sc)
        }
    }

    /// WASM `simd128` `i32x4_dot_i16x8` GEMM with shuffle-free inner K-loop!
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_u7_i8_wasm(
        m: usize,
        a_q: *const u8,
        a_stride: usize,
        a_min: *const f32,
        a_scale: *const f32,
        a_meta_stride: usize,
        b: &PackedI8Matrix,
        c_out: *mut f32,
        c_stride: usize,
    ) {
        unsafe {
            let k_blocks = b.k_pad / 4;
            let n_panels = b.n_pad / 16;
            let n_orig = b.n_orig;
            let pb = b.data.as_ptr();
            let psw = b.scale_w.as_ptr();
            let pcs = b.col_sum_w.as_ptr();

            for nb in 0..n_panels {
                let n0 = nb * 16;
                let panel = pb.add(nb * k_blocks * 64);
                for row in 0..m {
                    let ar = a_q.add(row * a_stride);
                    let mut lo = [i32x4_splat(0); 4];
                    let mut hi = [i32x4_splat(0); 4];
                    for kb in 0..k_blocks {
                        let a_word = std::ptr::read_unaligned(ar.add(kb * 4) as *const u32);
                        let va_i16 = u16x8_extend_low_u8x16(u32x4_splat(a_word));
                        let bp = panel.add(kb * 64);
                        for j in 0..4usize {
                            let vb = v128_load(bp.add(j * 16) as *const v128);
                            lo[j] = i32x4_add(lo[j], i32x4_dot_i16x8(va_i16, i16x8_extend_low_i8x16(vb)));
                            hi[j] = i32x4_add(hi[j], i32x4_dot_i16x8(va_i16, i16x8_extend_high_i8x16(vb)));
                        }
                    }
                    let mi = row * a_meta_stride;
                    let vmin = f32x4_splat(*a_min.add(mi));
                    let vsa = f32x4_splat(*a_scale.add(mi));
                    let out = c_out.add(row * c_stride);
                    if n0 + 16 <= n_orig {
                        for j in 0..4usize {
                            let even = i32x4_shuffle::<0, 2, 4, 6>(lo[j], hi[j]);
                            let odd = i32x4_shuffle::<1, 3, 5, 7>(lo[j], hi[j]);
                            let sum_i32 = i32x4_add(even, odd);
                            let off = n0 + j * 4;
                            let sw = f32x4_mul(vsa, v128_load(psw.add(off) as *const v128));
                            let base = f32x4_mul(vmin, v128_load(pcs.add(off) as *const v128));
                            v128_store(
                                out.add(off) as *mut v128,
                                f32x4_add(base, f32x4_mul(f32x4_convert_i32x4(sum_i32), sw)),
                            );
                        }
                    } else {
                        let mut tmp = [0.0f32; 16];
                        for j in 0..4usize {
                            let even = i32x4_shuffle::<0, 2, 4, 6>(lo[j], hi[j]);
                            let odd = i32x4_shuffle::<1, 3, 5, 7>(lo[j], hi[j]);
                            let sum_i32 = i32x4_add(even, odd);
                            let off = n0 + j * 4;
                            let sw = f32x4_mul(vsa, v128_load(psw.add(off) as *const v128));
                            let base = f32x4_mul(vmin, v128_load(pcs.add(off) as *const v128));
                            v128_store(
                                tmp.as_mut_ptr().add(j * 4) as *mut v128,
                                f32x4_add(base, f32x4_mul(f32x4_convert_i32x4(sum_i32), sw)),
                            );
                        }
                        let rem = n_orig - n0;
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), out.add(n0), rem);
                    }
                }
            }
        }
    }

    pub unsafe fn gemv_u7_i8_wasm(
        x: &[f32],
        b: &PackedI8Matrix,
        bias: &[f32],
        out: &mut [f32],
        out_scale: f32,
        q_scratch: &mut Vec<u8>,
    ) {
        unsafe {
            q_scratch.resize(b.k_pad, 0u8);
            let (a_min, a_scale) = quantize_one_row_u7_wasm(x.as_ptr(), b.k_orig, b.k_pad, q_scratch.as_mut_ptr());
            gemm_u7_i8_wasm(
                1,
                q_scratch.as_ptr(),
                b.k_pad,
                &a_min,
                &a_scale,
                0,
                b,
                out.as_mut_ptr(),
                b.n_orig,
            );
            for (o, &bi) in out.iter_mut().zip(bias.iter()) {
                *o = (*o + bi) * out_scale;
            }
        }
    }
}
