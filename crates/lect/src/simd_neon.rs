//! ARM64 NEON (`asimd`) SIMD microkernels for Stage-1 and Stage-2 inference.

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

use crate::simd::silu_scalar;

#[inline(always)]
unsafe fn fast_exp_ps_neon(x: float32x4_t) -> float32x4_t {
    unsafe {
        let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
        let ln2_hi = vdupq_n_f32(710.0_f32 / 1024.0_f32);
        let ln2_lo = vdupq_n_f32(-2.121_944_4e-4_f32);
        let k_f = vrndnq_f32(vmulq_f32(x, log2e));
        let r = vfmsq_f32(vfmsq_f32(x, k_f, ln2_hi), k_f, ln2_lo);

        let c5 = vdupq_n_f32(1.0 / 120.0);
        let c4 = vdupq_n_f32(1.0 / 24.0);
        let c3 = vdupq_n_f32(1.0 / 6.0);
        let c2 = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);

        let mut p = vfmaq_f32(c4, c5, r);
        p = vfmaq_f32(c3, p, r);
        p = vfmaq_f32(c2, p, r);
        p = vfmaq_f32(one, p, r);
        p = vfmaq_f32(one, p, r);

        let k_i = vcvtnq_s32_f32(k_f);
        let exp_bits = vshlq_n_s32::<23>(vaddq_s32(k_i, vdupq_n_s32(127)));
        vmulq_f32(p, vreinterpretq_f32_s32(exp_bits))
    }
}

#[inline(always)]
unsafe fn silu_ps_neon(v: float32x4_t) -> float32x4_t {
    unsafe {
        let lo = vdupq_n_f32(-20.0);
        let hi = vdupq_n_f32(20.0);
        let one = vdupq_n_f32(1.0);
        let xc = vminq_f32(vmaxq_f32(v, lo), hi);
        let neg_xc = vnegq_f32(xc);
        let denom = vaddq_f32(one, fast_exp_ps_neon(neg_xc));
        let mut r = vrecpeq_f32(denom);
        r = vmulq_f32(r, vrecpsq_f32(denom, r));
        r = vmulq_f32(r, vrecpsq_f32(denom, r));
        vmulq_f32(v, r)
    }
}

pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
            i += 16;
        }
        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        while i + 4 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(s0);
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

pub unsafe fn acc_i8_scaled_neon(acc: &mut [f32], row: &[i8], scale: f32) {
    unsafe {
        let n = acc.len();
        let pa = acc.as_mut_ptr();
        let pr = row.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let v16 = vld1q_s8(pr.add(i));
            let lo8 = vmovl_s8(vget_low_s8(v16));
            let hi8 = vmovl_s8(vget_high_s8(v16));
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8)));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8)));
            let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8)));
            vst1q_f32(pa.add(i), vfmaq_n_f32(vld1q_f32(pa.add(i)), f0, scale));
            vst1q_f32(pa.add(i + 4), vfmaq_n_f32(vld1q_f32(pa.add(i + 4)), f1, scale));
            vst1q_f32(pa.add(i + 8), vfmaq_n_f32(vld1q_f32(pa.add(i + 8)), f2, scale));
            vst1q_f32(pa.add(i + 12), vfmaq_n_f32(vld1q_f32(pa.add(i + 12)), f3, scale));
            i += 16;
        }
        while i < n {
            *pa.add(i) += (*pr.add(i) as f32) * scale;
            i += 1;
        }
    }
}

pub unsafe fn acc_u4_scaled_neon(acc: &mut [f32], packed: &[u8], scale: f32) {
    unsafe {
        let n = acc.len();
        let pa = acc.as_mut_ptr();
        let pp = packed.as_ptr();
        let mask0f = vdup_n_u8(0x0F);
        let mut i = 0usize;
        let mut p = 0usize;
        while i + 16 <= n {
            let v8 = vld1_u8(pp.add(p));
            let lo_u16 = vmovl_u8(vand_u8(v8, mask0f));
            let hi_u16 = vmovl_u8(vshr_n_u8::<4>(v8));
            let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16)));
            let f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16)));
            let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16)));
            let f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16)));
            vst1q_f32(pa.add(i), vfmaq_n_f32(vld1q_f32(pa.add(i)), f0, scale));
            vst1q_f32(pa.add(i + 4), vfmaq_n_f32(vld1q_f32(pa.add(i + 4)), f1, scale));
            vst1q_f32(pa.add(i + 8), vfmaq_n_f32(vld1q_f32(pa.add(i + 8)), f2, scale));
            vst1q_f32(pa.add(i + 12), vfmaq_n_f32(vld1q_f32(pa.add(i + 12)), f3, scale));
            i += 16;
            p += 8;
        }
    }
}

/// Register-pinned 12-vector NEON UINT4 EmbeddingBag for `d_emb == 48`.
pub unsafe fn emb_bag_u4_48_neon(
    acc: &mut [f32],
    hash_ids: &[u32],
    emb_q: &[u8],
    emb_scale: &[u16],
    emb_min: &[u16],
    inv_n: f32,
    f16_fn: fn(u16) -> f32,
) {
    unsafe {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut a4 = vdupq_n_f32(0.0);
        let mut a5 = vdupq_n_f32(0.0);
        let mut a6 = vdupq_n_f32(0.0);
        let mut a7 = vdupq_n_f32(0.0);
        let mut a8 = vdupq_n_f32(0.0);
        let mut a9 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);

        let mask0f = vdup_n_u8(0x0F);
        let pq = emb_q.as_ptr();
        let mut sum_min = 0.0f32;

        for &hid in hash_ids {
            let idx = hid as usize;
            let sc = f16_fn(emb_scale[idx]);
            sum_min += f16_fn(emb_min[idx]);
            let base = pq.add(idx * 24);

            let b0 = vld1_u8(base);
            let lo0 = vmovl_u8(vand_u8(b0, mask0f));
            let hi0 = vmovl_u8(vshr_n_u8::<4>(b0));
            a0 = vfmaq_n_f32(a0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo0))), sc);
            a1 = vfmaq_n_f32(a1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo0))), sc);
            a2 = vfmaq_n_f32(a2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi0))), sc);
            a3 = vfmaq_n_f32(a3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi0))), sc);

            let b1 = vld1_u8(base.add(8));
            let lo1 = vmovl_u8(vand_u8(b1, mask0f));
            let hi1 = vmovl_u8(vshr_n_u8::<4>(b1));
            a4 = vfmaq_n_f32(a4, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo1))), sc);
            a5 = vfmaq_n_f32(a5, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo1))), sc);
            a6 = vfmaq_n_f32(a6, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi1))), sc);
            a7 = vfmaq_n_f32(a7, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi1))), sc);

            let b2 = vld1_u8(base.add(16));
            let lo2 = vmovl_u8(vand_u8(b2, mask0f));
            let hi2 = vmovl_u8(vshr_n_u8::<4>(b2));
            a8 = vfmaq_n_f32(a8, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo2))), sc);
            a9 = vfmaq_n_f32(a9, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo2))), sc);
            a10 = vfmaq_n_f32(a10, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi2))), sc);
            a11 = vfmaq_n_f32(a11, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi2))), sc);
        }

        let vmin = vdupq_n_f32(sum_min);
        let pa = acc.as_mut_ptr();
        vst1q_f32(pa, vmulq_n_f32(vaddq_f32(a0, vmin), inv_n));
        vst1q_f32(pa.add(4), vmulq_n_f32(vaddq_f32(a1, vmin), inv_n));
        vst1q_f32(pa.add(8), vmulq_n_f32(vaddq_f32(a2, vmin), inv_n));
        vst1q_f32(pa.add(12), vmulq_n_f32(vaddq_f32(a3, vmin), inv_n));
        vst1q_f32(pa.add(16), vmulq_n_f32(vaddq_f32(a4, vmin), inv_n));
        vst1q_f32(pa.add(20), vmulq_n_f32(vaddq_f32(a5, vmin), inv_n));
        vst1q_f32(pa.add(24), vmulq_n_f32(vaddq_f32(a6, vmin), inv_n));
        vst1q_f32(pa.add(28), vmulq_n_f32(vaddq_f32(a7, vmin), inv_n));
        vst1q_f32(pa.add(32), vmulq_n_f32(vaddq_f32(a8, vmin), inv_n));
        vst1q_f32(pa.add(36), vmulq_n_f32(vaddq_f32(a9, vmin), inv_n));
        vst1q_f32(pa.add(40), vmulq_n_f32(vaddq_f32(a10, vmin), inv_n));
        vst1q_f32(pa.add(44), vmulq_n_f32(vaddq_f32(a11, vmin), inv_n));
    }
}

pub unsafe fn gemv_f32_neon(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], out_scale: f32) {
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
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            let mut k = 0usize;
            while k + 4 <= d_in {
                let xv = vld1q_f32(px.add(k));
                s0 = vfmaq_f32(s0, xv, vld1q_f32(r0.add(k)));
                s1 = vfmaq_f32(s1, xv, vld1q_f32(r1.add(k)));
                s2 = vfmaq_f32(s2, xv, vld1q_f32(r2.add(k)));
                s3 = vfmaq_f32(s3, xv, vld1q_f32(r3.add(k)));
                k += 4;
            }
            let mut a0 = vaddvq_f32(s0);
            let mut a1 = vaddvq_f32(s1);
            let mut a2 = vaddvq_f32(s2);
            let mut a3 = vaddvq_f32(s3);
            while k < d_in {
                let xv = *px.add(k);
                a0 += xv * *r0.add(k);
                a1 += xv * *r1.add(k);
                a2 += xv * *r2.add(k);
                a3 += xv * *r3.add(k);
                k += 1;
            }
            *po.add(o) = (a0 + *pb.add(o)) * out_scale;
            *po.add(o + 1) = (a1 + *pb.add(o + 1)) * out_scale;
            *po.add(o + 2) = (a2 + *pb.add(o + 2)) * out_scale;
            *po.add(o + 3) = (a3 + *pb.add(o + 3)) * out_scale;
            o += 4;
        }
        while o < n_out {
            let row = std::slice::from_raw_parts(pw.add(o * d_in), d_in);
            *po.add(o) = (dot_f32_neon(x, row) + *pb.add(o)) * out_scale;
            o += 1;
        }
    }
}

pub unsafe fn layernorm_f32_neon(x: &mut [f32], w: &[f32], b: &[f32]) {
    unsafe {
        let n = x.len();
        let px = x.as_mut_ptr();
        let pw = w.as_ptr();
        let pb = b.as_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            s0 = vaddq_f32(s0, vld1q_f32(px.add(i)));
            s1 = vaddq_f32(s1, vld1q_f32(px.add(i + 4)));
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(s0, s1));
        while i < n {
            sum += *px.add(i);
            i += 1;
        }
        let mean = sum / (n as f32);
        let vmean = vdupq_n_f32(mean);
        let mut v0 = vdupq_n_f32(0.0);
        let mut v1 = vdupq_n_f32(0.0);
        i = 0;
        while i + 8 <= n {
            let d0 = vsubq_f32(vld1q_f32(px.add(i)), vmean);
            let d1 = vsubq_f32(vld1q_f32(px.add(i + 4)), vmean);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
            i += 8;
        }
        let mut var = vaddvq_f32(vaddq_f32(v0, v1));
        while i < n {
            let d = *px.add(i) - mean;
            var += d * d;
            i += 1;
        }
        let inv_std = 1.0f32 / (var / (n as f32) + 1e-5f32).sqrt();
        let vinv = vdupq_n_f32(inv_std);
        i = 0;
        while i + 8 <= n {
            let n0 = vmulq_f32(vsubq_f32(vld1q_f32(px.add(i)), vmean), vinv);
            let n1 = vmulq_f32(vsubq_f32(vld1q_f32(px.add(i + 4)), vmean), vinv);
            vst1q_f32(px.add(i), vfmaq_f32(vld1q_f32(pb.add(i)), n0, vld1q_f32(pw.add(i))));
            vst1q_f32(
                px.add(i + 4),
                vfmaq_f32(vld1q_f32(pb.add(i + 4)), n1, vld1q_f32(pw.add(i + 4))),
            );
            i += 8;
        }
        while i < n {
            *px.add(i) = (*px.add(i) - mean) * inv_std * *pw.add(i) + *pb.add(i);
            i += 1;
        }
    }
}

pub unsafe fn silu_inplace_neon(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let px = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            vst1q_f32(px.add(i), silu_ps_neon(vld1q_f32(px.add(i))));
            i += 4;
        }
        while i < n {
            *px.add(i) = silu_scalar(*px.add(i));
            i += 1;
        }
    }
}

pub unsafe fn softmax_f32_neon(logits: &[f32], out: &mut [f32]) {
    unsafe {
        let n = logits.len();
        let pl = logits.as_ptr();
        let po = out.as_mut_ptr();
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 4 <= n {
            vmax = vmaxq_f32(vmax, vld1q_f32(pl.add(i)));
            i += 4;
        }
        let mut max_v = vmaxvq_f32(vmax);
        while i < n {
            let v = *pl.add(i);
            if v > max_v {
                max_v = v;
            }
            i += 1;
        }
        let vmax_b = vdupq_n_f32(max_v);
        let vlo = vdupq_n_f32(-80.0);
        let mut vsum = vdupq_n_f32(0.0);
        i = 0;
        while i + 4 <= n {
            let x = vmaxq_f32(vsubq_f32(vld1q_f32(pl.add(i)), vmax_b), vlo);
            let ex = fast_exp_ps_neon(x);
            vst1q_f32(po.add(i), ex);
            vsum = vaddq_f32(vsum, ex);
            i += 4;
        }
        let mut sum = vaddvq_f32(vsum);
        while i < n {
            let ex = (*pl.add(i) - max_v).max(-80.0).exp();
            *po.add(i) = ex;
            sum += ex;
            i += 1;
        }
        let inv = 1.0f32 / sum;
        i = 0;
        while i + 4 <= n {
            vst1q_f32(po.add(i), vmulq_n_f32(vld1q_f32(po.add(i)), inv));
            i += 4;
        }
        while i < n {
            *po.add(i) *= inv;
            i += 1;
        }
    }
}

pub unsafe fn add_bias_layernorm_silu_rows_neon(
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
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c + 8 <= cols {
                let v0 = vaddq_f32(vld1q_f32(row.add(c)), vld1q_f32(pb.add(c)));
                let v1 = vaddq_f32(vld1q_f32(row.add(c + 4)), vld1q_f32(pb.add(c + 4)));
                vst1q_f32(row.add(c), v0);
                vst1q_f32(row.add(c + 4), v1);
                s0 = vaddq_f32(s0, v0);
                s1 = vaddq_f32(s1, v1);
                c += 8;
            }
            let mut sum = vaddvq_f32(vaddq_f32(s0, s1));
            while c < cols {
                let v = *row.add(c) + *pb.add(c);
                *row.add(c) = v;
                sum += v;
                c += 1;
            }
            let mean = sum * inv_cols;
            let vmean = vdupq_n_f32(mean);
            let mut q0 = vdupq_n_f32(0.0);
            let mut q1 = vdupq_n_f32(0.0);
            c = 0;
            while c + 8 <= cols {
                let d0 = vsubq_f32(vld1q_f32(row.add(c)), vmean);
                let d1 = vsubq_f32(vld1q_f32(row.add(c + 4)), vmean);
                q0 = vfmaq_f32(q0, d0, d0);
                q1 = vfmaq_f32(q1, d1, d1);
                c += 8;
            }
            let mut var_sum = vaddvq_f32(vaddq_f32(q0, q1));
            while c < cols {
                let d = *row.add(c) - mean;
                var_sum += d * d;
                c += 1;
            }
            let inv_std = 1.0f32 / (var_sum * inv_cols + 1e-5f32).sqrt();
            let vinv = vdupq_n_f32(inv_std);
            c = 0;
            while c + 8 <= cols {
                let n0 = vfmaq_f32(
                    vld1q_f32(pnb.add(c)),
                    vmulq_f32(vsubq_f32(vld1q_f32(row.add(c)), vmean), vinv),
                    vld1q_f32(pnw.add(c)),
                );
                let n1 = vfmaq_f32(
                    vld1q_f32(pnb.add(c + 4)),
                    vmulq_f32(vsubq_f32(vld1q_f32(row.add(c + 4)), vmean), vinv),
                    vld1q_f32(pnw.add(c + 4)),
                );
                vst1q_f32(row.add(c), silu_ps_neon(n0));
                vst1q_f32(row.add(c + 4), silu_ps_neon(n1));
                c += 8;
            }
            while c < cols {
                *row.add(c) = silu_scalar((*row.add(c) - mean) * inv_std * *pnw.add(c) + *pnb.add(c));
                c += 1;
            }
        }
    }
}

pub unsafe fn add_res_bias_layernorm_silu_rows_neon(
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
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c + 8 <= cols {
                let v0 = vaddq_f32(
                    vld1q_f32(h_row.add(c)),
                    vaddq_f32(vld1q_f32(r_row.add(c)), vld1q_f32(pb.add(c))),
                );
                let v1 = vaddq_f32(
                    vld1q_f32(h_row.add(c + 4)),
                    vaddq_f32(vld1q_f32(r_row.add(c + 4)), vld1q_f32(pb.add(c + 4))),
                );
                vst1q_f32(h_row.add(c), v0);
                vst1q_f32(h_row.add(c + 4), v1);
                s0 = vaddq_f32(s0, v0);
                s1 = vaddq_f32(s1, v1);
                c += 8;
            }
            let mut sum = vaddvq_f32(vaddq_f32(s0, s1));
            while c < cols {
                let v = *h_row.add(c) + *r_row.add(c) + *pb.add(c);
                *h_row.add(c) = v;
                sum += v;
                c += 1;
            }
            let mean = sum * inv_cols;
            let vmean = vdupq_n_f32(mean);
            let mut q0 = vdupq_n_f32(0.0);
            let mut q1 = vdupq_n_f32(0.0);
            c = 0;
            while c + 8 <= cols {
                let d0 = vsubq_f32(vld1q_f32(h_row.add(c)), vmean);
                let d1 = vsubq_f32(vld1q_f32(h_row.add(c + 4)), vmean);
                q0 = vfmaq_f32(q0, d0, d0);
                q1 = vfmaq_f32(q1, d1, d1);
                c += 8;
            }
            let mut var_sum = vaddvq_f32(vaddq_f32(q0, q1));
            while c < cols {
                let d = *h_row.add(c) - mean;
                var_sum += d * d;
                c += 1;
            }
            let inv_std = 1.0f32 / (var_sum * inv_cols + 1e-5f32).sqrt();
            let vinv = vdupq_n_f32(inv_std);
            c = 0;
            while c + 8 <= cols {
                let n0 = vfmaq_f32(
                    vld1q_f32(pnb.add(c)),
                    vmulq_f32(vsubq_f32(vld1q_f32(h_row.add(c)), vmean), vinv),
                    vld1q_f32(pnw.add(c)),
                );
                let n1 = vfmaq_f32(
                    vld1q_f32(pnb.add(c + 4)),
                    vmulq_f32(vsubq_f32(vld1q_f32(h_row.add(c + 4)), vmean), vinv),
                    vld1q_f32(pnw.add(c + 4)),
                );
                vst1q_f32(h_row.add(c), silu_ps_neon(n0));
                vst1q_f32(h_row.add(c + 4), silu_ps_neon(n1));
                c += 8;
            }
            while c < cols {
                *h_row.add(c) =
                    silu_scalar((*h_row.add(c) - mean) * inv_std * *pnw.add(c) + *pnb.add(c));
                c += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dw_conv5_silu_quantize_u7_rows_neon(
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
        let vzero_i = vdupq_n_s32(0);
        let v127_i = vdupq_n_s32(127);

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
            let mut vmin = vdupq_n_f32(f32::INFINITY);
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            let mut c = 0usize;
            while c + 4 <= cols {
                let mut acc = vld1q_f32(pb.add(c));
                for k in 0..ntaps {
                    acc = vfmaq_f32(acc, vld1q_f32(s_ptrs[k].add(c)), vld1q_f32(w_ptrs[k].add(c)));
                }
                let y = silu_ps_neon(acc);
                vst1q_f32(ptmp.add(c), y);
                vmin = vminq_f32(vmin, y);
                vmax = vmaxq_f32(vmax, y);
                c += 4;
            }
            let mut lo = vminvq_f32(vmin);
            let mut hi = vmaxvq_f32(vmax);
            while c < cols {
                let mut a = *pb.add(c);
                for k in 0..ntaps {
                    a += *s_ptrs[k].add(c) * *w_ptrs[k].add(c);
                }
                let y = silu_scalar(a);
                *ptmp.add(c) = y;
                if y < lo {
                    lo = y;
                }
                if y > hi {
                    hi = y;
                }
                c += 1;
            }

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
            let vlo = vdupq_n_f32(lo);
            c = 0;
            while c + 16 <= cols {
                let i0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(ptmp.add(c)), vlo), inv)), vzero_i), v127_i);
                let i1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(ptmp.add(c + 4)), vlo), inv)), vzero_i), v127_i);
                let i2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(ptmp.add(c + 8)), vlo), inv)), vzero_i), v127_i);
                let i3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_n_f32(vsubq_f32(vld1q_f32(ptmp.add(c + 12)), vlo), inv)), vzero_i), v127_i);
                let p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                let p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_u8(pq.add(c), vcombine_u8(vqmovun_s16(p01), vqmovun_s16(p23)));
                c += 16;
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

pub unsafe fn tri_pool_rows_neon(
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
        let vzero = vdupq_n_f32(0.0);
        let vninf = vdupq_n_f32(f32::NEG_INFINITY);
        let mut c = 0usize;
        while c + 4 <= cols {
            vst1q_f32(pmean.add(c), vzero);
            vst1q_f32(pmax.add(c), vninf);
            vst1q_f32(pattn.add(c), vzero);
            c += 4;
        }
        while c < cols {
            *pmean.add(c) = 0.0;
            *pmax.add(c) = f32::NEG_INFINITY;
            *pattn.add(c) = 0.0;
            c += 1;
        }

        let mut max_sc = f32::NEG_INFINITY;
        for t in 0..rows {
            let row = ph.add(t * cols);
            let mut d0 = vdupq_n_f32(0.0);
            let mut d1 = vdupq_n_f32(0.0);
            c = 0;
            while c + 8 <= cols {
                let r0 = vld1q_f32(row.add(c));
                let r1 = vld1q_f32(row.add(c + 4));
                vst1q_f32(pmean.add(c), vaddq_f32(vld1q_f32(pmean.add(c)), r0));
                vst1q_f32(pmean.add(c + 4), vaddq_f32(vld1q_f32(pmean.add(c + 4)), r1));
                vst1q_f32(pmax.add(c), vmaxq_f32(vld1q_f32(pmax.add(c)), r0));
                vst1q_f32(pmax.add(c + 4), vmaxq_f32(vld1q_f32(pmax.add(c + 4)), r1));
                d0 = vfmaq_f32(d0, r0, vld1q_f32(paw.add(c)));
                d1 = vfmaq_f32(d1, r1, vld1q_f32(paw.add(c + 4)));
                c += 8;
            }
            let mut sc = attn_b + vaddvq_f32(vaddq_f32(d0, d1));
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

        let inv_l = 1.0f32 / (rows as f32);
        c = 0;
        while c + 4 <= cols {
            vst1q_f32(pmean.add(c), vmulq_n_f32(vld1q_f32(pmean.add(c)), inv_l));
            c += 4;
        }
        while c < cols {
            *pmean.add(c) *= inv_l;
            c += 1;
        }

        let mut sum_exp = 0.0f32;
        for s in attn_scores.iter_mut() {
            let ex = (*s - max_sc).max(-80.0).exp();
            *s = ex;
            sum_exp += ex;
        }
        let inv_exp = 1.0f32 / sum_exp;
        for t in 0..rows {
            let w = attn_scores[t] * inv_exp;
            let row = ph.add(t * cols);
            c = 0;
            while c + 8 <= cols {
                vst1q_f32(pattn.add(c), vfmaq_n_f32(vld1q_f32(pattn.add(c)), vld1q_f32(row.add(c)), w));
                vst1q_f32(
                    pattn.add(c + 4),
                    vfmaq_n_f32(vld1q_f32(pattn.add(c + 4)), vld1q_f32(row.add(c + 4)), w),
                );
                c += 8;
            }
            while c < cols {
                *pattn.add(c) += *row.add(c) * w;
                c += 1;
            }
        }
    }
}
