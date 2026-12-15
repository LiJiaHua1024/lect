//! Runtime-dispatched AVX2+FMA SIMD microkernels with clean portable scalar fallbacks.

use std::sync::OnceLock;

#[inline]
pub fn has_avx2_fma() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    })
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
        // Safety: runtime-checked AVX2+FMA support and equal slice lengths.
        return unsafe { dot_f32_avx2(a, b) };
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
        // Safety: runtime-checked AVX2+FMA support and equal slice lengths.
        unsafe { acc_i8_scaled_avx2(acc, row, scale) };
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
        // Safety: runtime-checked AVX2+FMA support and validated block-16 lengths.
        unsafe { acc_u4_scaled_avx2(acc, packed, scale) };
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

/// Accumulate `dst[i] += src[i] * w[i]` across contiguous slices (dilated dw_conv).
#[inline]
pub fn fmadd_slice(dst: &mut [f32], src: &[f32], w: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert_eq!(dst.len(), w.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && dst.len() >= 8 {
        // Safety: runtime-checked AVX2+FMA support and equal slice lengths.
        unsafe { fmadd_slice_avx2(dst, src, w) };
        return;
    }
    for i in 0..dst.len() {
        dst[i] += src[i] * w[i];
    }
}

/// Apply `x[i] = silu(x[i])` in-place with 8-wide AVX2 polynomial exp (~1e-6 max error).
#[inline]
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && x.len() >= 8 {
        // Safety: runtime-checked AVX2+FMA support.
        unsafe { silu_inplace_avx2(x) };
        return;
    }
    for v in x.iter_mut() {
        *v = silu_scalar(*v);
    }
}

/// Apply LayerNorm + SiLU in-place over contiguous channel slice `x`.
#[inline]
pub fn layernorm_silu_inplace(x: &mut [f32], w: &[f32], b: &[f32]) {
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
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() && n >= 8 {
        // Safety: runtime-checked AVX2+FMA support and equal lengths.
        unsafe { layernorm_affine_silu_avx2(x, w, b, mean, inv_std) };
        return;
    }
    for i in 0..n {
        x[i] = silu_scalar((x[i] - mean) * inv_std * w[i] + b[i]);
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

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn fmadd_slice_avx2(dst: &mut [f32], src: &[f32], w: &[f32]) {
        unsafe {
            let n = dst.len();
            let pd = dst.as_mut_ptr();
            let ps = src.as_ptr();
            let pw = w.as_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let d0 = _mm256_loadu_ps(pd.add(i));
                let s0 = _mm256_loadu_ps(ps.add(i));
                let w0 = _mm256_loadu_ps(pw.add(i));
                _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(s0, w0, d0));

                let d1 = _mm256_loadu_ps(pd.add(i + 8));
                let s1 = _mm256_loadu_ps(ps.add(i + 8));
                let w1 = _mm256_loadu_ps(pw.add(i + 8));
                _mm256_storeu_ps(pd.add(i + 8), _mm256_fmadd_ps(s1, w1, d1));
                i += 16;
            }
            while i + 8 <= n {
                let d0 = _mm256_loadu_ps(pd.add(i));
                let s0 = _mm256_loadu_ps(ps.add(i));
                let w0 = _mm256_loadu_ps(pw.add(i));
                _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(s0, w0, d0));
                i += 8;
            }
            while i < n {
                *pd.add(i) += *ps.add(i) * *pw.add(i);
                i += 1;
            }
        }
    }

    /// Fast 8-wide exp(x) for x in [-20, 20] using Cody-Waite range reduction + degree-5 minimax poly.
    /// Relative accuracy < 2e-6 everywhere on [-20, 20].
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
            let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_min_ps(_mm256_max_ps(v, lo), hi));
            let ex = fast_exp_ps_avx2(neg_x);
            _mm256_div_ps(v, _mm256_add_ps(one, ex))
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

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn layernorm_affine_silu_avx2(
        x: &mut [f32],
        w: &[f32],
        b: &[f32],
        mean: f32,
        inv_std: f32,
    ) {
        unsafe {
            let n = x.len();
            let px = x.as_mut_ptr();
            let pw = w.as_ptr();
            let pb = b.as_ptr();
            let vmean = _mm256_set1_ps(mean);
            let vinv = _mm256_set1_ps(inv_std);
            let mut i = 0usize;
            while i + 8 <= n {
                let vx = _mm256_loadu_ps(px.add(i));
                let vw = _mm256_loadu_ps(pw.add(i));
                let vb = _mm256_loadu_ps(pb.add(i));
                let vn = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(vx, vmean), vinv), vw, vb);
                _mm256_storeu_ps(px.add(i), silu_ps_avx2(vn));
                i += 8;
            }
            while i < n {
                *px.add(i) = super::silu_scalar((*px.add(i) - mean) * inv_std * *pw.add(i) + *pb.add(i));
                i += 1;
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use avx2_impl::{
    acc_i8_scaled_avx2, acc_u4_scaled_avx2, dot_f32_avx2, fmadd_slice_avx2, layernorm_affine_silu_avx2,
    silu_inplace_avx2,
};
