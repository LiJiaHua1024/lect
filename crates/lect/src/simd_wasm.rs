//! WebAssembly `simd128` microkernels for browser / edge WASM inference.

#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

use crate::simd::silu_scalar;

#[inline(always)]
fn hsum_f32x4(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v)
        + f32x4_extract_lane::<1>(v)
        + f32x4_extract_lane::<2>(v)
        + f32x4_extract_lane::<3>(v)
}

#[inline(always)]
fn hmin_f32x4(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v)
        .min(f32x4_extract_lane::<1>(v))
        .min(f32x4_extract_lane::<2>(v))
        .min(f32x4_extract_lane::<3>(v))
}

#[inline(always)]
fn hmax_f32x4(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v)
        .max(f32x4_extract_lane::<1>(v))
        .max(f32x4_extract_lane::<2>(v))
        .max(f32x4_extract_lane::<3>(v))
}

#[inline(always)]
fn fast_exp_ps_wasm(x: v128) -> v128 {
    let log2e = f32x4_splat(std::f32::consts::LOG2_E);
    let ln2_hi = f32x4_splat(710.0_f32 / 1024.0_f32);
    let ln2_lo = f32x4_splat(-2.121_944_4e-4_f32);
    let k_f = f32x4_nearest(f32x4_mul(x, log2e));
    let r = f32x4_sub(f32x4_sub(x, f32x4_mul(k_f, ln2_hi)), f32x4_mul(k_f, ln2_lo));

    let c5 = f32x4_splat(1.0 / 120.0);
    let c4 = f32x4_splat(1.0 / 24.0);
    let c3 = f32x4_splat(1.0 / 6.0);
    let c2 = f32x4_splat(0.5);
    let one = f32x4_splat(1.0);

    let mut p = f32x4_add(f32x4_mul(c5, r), c4);
    p = f32x4_add(f32x4_mul(p, r), c3);
    p = f32x4_add(f32x4_mul(p, r), c2);
    p = f32x4_add(f32x4_mul(p, r), one);
    p = f32x4_add(f32x4_mul(p, r), one);

    let k_i = i32x4_trunc_sat_f32x4(k_f);
    let pow2 = i32x4_shl(i32x4_add(k_i, i32x4_splat(127)), 23);
    f32x4_mul(p, pow2)
}

#[inline(always)]
fn silu_ps_wasm(v: v128) -> v128 {
    let lo = f32x4_splat(-20.0);
    let hi = f32x4_splat(20.0);
    let one = f32x4_splat(1.0);
    let xc = f32x4_min(f32x4_max(v, lo), hi);
    let denom = f32x4_add(one, fast_exp_ps_wasm(f32x4_neg(xc)));
    f32x4_div(v, denom)
}

pub unsafe fn dot_f32_wasm(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            s0 = f32x4_add(
                s0,
                f32x4_mul(v128_load(pa.add(i) as *const v128), v128_load(pb.add(i) as *const v128)),
            );
            s1 = f32x4_add(
                s1,
                f32x4_mul(
                    v128_load(pa.add(i + 4) as *const v128),
                    v128_load(pb.add(i + 4) as *const v128),
                ),
            );
            i += 8;
        }
        s0 = f32x4_add(s0, s1);
        while i + 4 <= n {
            s0 = f32x4_add(
                s0,
                f32x4_mul(v128_load(pa.add(i) as *const v128), v128_load(pb.add(i) as *const v128)),
            );
            i += 4;
        }
        let mut sum = hsum_f32x4(s0);
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

pub unsafe fn acc_i8_scaled_wasm(acc: &mut [f32], row: &[i8], scale: f32) {
    unsafe {
        let n = acc.len();
        let pa = acc.as_mut_ptr();
        let pr = row.as_ptr();
        let vsc = f32x4_splat(scale);
        let mut i = 0usize;
        while i + 16 <= n {
            let v16 = v128_load(pr.add(i) as *const v128);
            let lo8 = i16x8_extend_low_i8x16(v16);
            let hi8 = i16x8_extend_high_i8x16(v16);
            let f0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo8));
            let f1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo8));
            let f2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi8));
            let f3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi8));
            v128_store(
                pa.add(i) as *mut v128,
                f32x4_add(v128_load(pa.add(i) as *const v128), f32x4_mul(f0, vsc)),
            );
            v128_store(
                pa.add(i + 4) as *mut v128,
                f32x4_add(v128_load(pa.add(i + 4) as *const v128), f32x4_mul(f1, vsc)),
            );
            v128_store(
                pa.add(i + 8) as *mut v128,
                f32x4_add(v128_load(pa.add(i + 8) as *const v128), f32x4_mul(f2, vsc)),
            );
            v128_store(
                pa.add(i + 12) as *mut v128,
                f32x4_add(v128_load(pa.add(i + 12) as *const v128), f32x4_mul(f3, vsc)),
            );
            i += 16;
        }
        while i < n {
            *pa.add(i) += (*pr.add(i) as f32) * scale;
            i += 1;
        }
    }
}

pub unsafe fn acc_u4_scaled_wasm(acc: &mut [f32], packed: &[u8], scale: f32) {
    unsafe {
        let n = acc.len();
        let pa = acc.as_mut_ptr();
        let pp = packed.as_ptr();
        let vsc = f32x4_splat(scale);
        let mask0f = u8x16_splat(0x0F);
        let mut i = 0usize;
        let mut p = 0usize;
        while i + 16 <= n {
            let v8 = v128_load64_zero(pp.add(p) as *const u64);
            let lo_u16 = u16x8_extend_low_u8x16(v128_and(v8, mask0f));
            let hi_u16 = u16x8_extend_low_u8x16(v128_and(u16x8_shr(v8, 4), mask0f));
            let f0 = f32x4_convert_u32x4(u32x4_extend_low_u16x8(lo_u16));
            let f1 = f32x4_convert_u32x4(u32x4_extend_high_u16x8(lo_u16));
            let f2 = f32x4_convert_u32x4(u32x4_extend_low_u16x8(hi_u16));
            let f3 = f32x4_convert_u32x4(u32x4_extend_high_u16x8(hi_u16));
            v128_store(
                pa.add(i) as *mut v128,
                f32x4_add(v128_load(pa.add(i) as *const v128), f32x4_mul(f0, vsc)),
            );
            v128_store(
                pa.add(i + 4) as *mut v128,
                f32x4_add(v128_load(pa.add(i + 4) as *const v128), f32x4_mul(f1, vsc)),
            );
            v128_store(
                pa.add(i + 8) as *mut v128,
                f32x4_add(v128_load(pa.add(i + 8) as *const v128), f32x4_mul(f2, vsc)),
            );
            v128_store(
                pa.add(i + 12) as *mut v128,
                f32x4_add(v128_load(pa.add(i + 12) as *const v128), f32x4_mul(f3, vsc)),
            );
            i += 16;
            p += 8;
        }
    }
}

pub unsafe fn emb_bag_u4_48_wasm(
    acc: &mut [f32],
    hash_ids: &[u32],
    emb_q: &[u8],
    emb_scale: &[u16],
    emb_min: &[u16],
    inv_n: f32,
    f16_fn: fn(u16) -> f32,
) {
    unsafe {
        let mut a = [f32x4_splat(0.0); 12];
        let mask0f = u8x16_splat(0x0F);
        let pq = emb_q.as_ptr();
        let mut sum_min = 0.0f32;
        for &hid in hash_ids {
            let idx = hid as usize;
            let vsc = f32x4_splat(f16_fn(emb_scale[idx]));
            sum_min += f16_fn(emb_min[idx]);
            let base = pq.add(idx * 24);
            for blk in 0..3usize {
                let v8 = v128_load64_zero(base.add(blk * 8) as *const u64);
                let lo_u16 = u16x8_extend_low_u8x16(v128_and(v8, mask0f));
                let hi_u16 = u16x8_extend_low_u8x16(v128_and(u16x8_shr(v8, 4), mask0f));
                let off = blk * 4;
                a[off] = f32x4_add(a[off], f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(lo_u16)), vsc));
                a[off + 1] = f32x4_add(a[off + 1], f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(lo_u16)), vsc));
                a[off + 2] = f32x4_add(a[off + 2], f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(hi_u16)), vsc));
                a[off + 3] = f32x4_add(a[off + 3], f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(hi_u16)), vsc));
            }
        }
        let vmin = f32x4_splat(sum_min);
        let vinv = f32x4_splat(inv_n);
        let pa = acc.as_mut_ptr();
        for (i, &av) in a.iter().enumerate() {
            v128_store(pa.add(i * 4) as *mut v128, f32x4_mul(f32x4_add(av, vmin), vinv));
        }
    }
}

pub unsafe fn gemv_f32_wasm(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], out_scale: f32) {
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
            let mut s0 = f32x4_splat(0.0);
            let mut s1 = f32x4_splat(0.0);
            let mut s2 = f32x4_splat(0.0);
            let mut s3 = f32x4_splat(0.0);
            let mut k = 0usize;
            while k + 4 <= d_in {
                let xv = v128_load(px.add(k) as *const v128);
                s0 = f32x4_add(s0, f32x4_mul(xv, v128_load(r0.add(k) as *const v128)));
                s1 = f32x4_add(s1, f32x4_mul(xv, v128_load(r1.add(k) as *const v128)));
                s2 = f32x4_add(s2, f32x4_mul(xv, v128_load(r2.add(k) as *const v128)));
                s3 = f32x4_add(s3, f32x4_mul(xv, v128_load(r3.add(k) as *const v128)));
                k += 4;
            }
            let mut a0 = hsum_f32x4(s0);
            let mut a1 = hsum_f32x4(s1);
            let mut a2 = hsum_f32x4(s2);
            let mut a3 = hsum_f32x4(s3);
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
            *po.add(o) = (dot_f32_wasm(x, row) + *pb.add(o)) * out_scale;
            o += 1;
        }
    }
}

pub unsafe fn layernorm_f32_wasm(x: &mut [f32], w: &[f32], b: &[f32]) {
    unsafe {
        let n = x.len();
        let px = x.as_mut_ptr();
        let pw = w.as_ptr();
        let pb = b.as_ptr();
        let mut s0 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            s0 = f32x4_add(s0, v128_load(px.add(i) as *const v128));
            i += 4;
        }
        let mut sum = hsum_f32x4(s0);
        while i < n {
            sum += *px.add(i);
            i += 1;
        }
        let mean = sum / (n as f32);
        let vmean = f32x4_splat(mean);
        let mut v0 = f32x4_splat(0.0);
        i = 0;
        while i + 4 <= n {
            let d = f32x4_sub(v128_load(px.add(i) as *const v128), vmean);
            v0 = f32x4_add(v0, f32x4_mul(d, d));
            i += 4;
        }
        let mut var = hsum_f32x4(v0);
        while i < n {
            let d = *px.add(i) - mean;
            var += d * d;
            i += 1;
        }
        let inv_std = 1.0f32 / (var / (n as f32) + 1e-5f32).sqrt();
        let vinv = f32x4_splat(inv_std);
        i = 0;
        while i + 4 <= n {
            let nv = f32x4_mul(f32x4_sub(v128_load(px.add(i) as *const v128), vmean), vinv);
            let outv = f32x4_add(
                f32x4_mul(nv, v128_load(pw.add(i) as *const v128)),
                v128_load(pb.add(i) as *const v128),
            );
            v128_store(px.add(i) as *mut v128, outv);
            i += 4;
        }
        while i < n {
            *px.add(i) = (*px.add(i) - mean) * inv_std * *pw.add(i) + *pb.add(i);
            i += 1;
        }
    }
}

pub unsafe fn silu_inplace_wasm(x: &mut [f32]) {
    unsafe {
        let n = x.len();
        let px = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            v128_store(px.add(i) as *mut v128, silu_ps_wasm(v128_load(px.add(i) as *const v128)));
            i += 4;
        }
        while i < n {
            *px.add(i) = silu_scalar(*px.add(i));
            i += 1;
        }
    }
}

pub unsafe fn softmax_f32_wasm(logits: &[f32], out: &mut [f32]) {
    unsafe {
        let n = logits.len();
        let pl = logits.as_ptr();
        let po = out.as_mut_ptr();
        let mut vmax = f32x4_splat(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 4 <= n {
            vmax = f32x4_max(vmax, v128_load(pl.add(i) as *const v128));
            i += 4;
        }
        let mut max_v = hmax_f32x4(vmax);
        while i < n {
            let v = *pl.add(i);
            if v > max_v {
                max_v = v;
            }
            i += 1;
        }
        let vmax_b = f32x4_splat(max_v);
        let vlo = f32x4_splat(-80.0);
        let mut vsum = f32x4_splat(0.0);
        i = 0;
        while i + 4 <= n {
            let x = f32x4_max(f32x4_sub(v128_load(pl.add(i) as *const v128), vmax_b), vlo);
            let ex = fast_exp_ps_wasm(x);
            v128_store(po.add(i) as *mut v128, ex);
            vsum = f32x4_add(vsum, ex);
            i += 4;
        }
        let mut sum = hsum_f32x4(vsum);
        while i < n {
            let ex = (*pl.add(i) - max_v).max(-80.0).exp();
            *po.add(i) = ex;
            sum += ex;
            i += 1;
        }
        let vinv = f32x4_splat(1.0f32 / sum);
        let inv = 1.0f32 / sum;
        i = 0;
        while i + 4 <= n {
            v128_store(po.add(i) as *mut v128, f32x4_mul(v128_load(po.add(i) as *const v128), vinv));
            i += 4;
        }
        while i < n {
            *po.add(i) *= inv;
            i += 1;
        }
    }
}

pub unsafe fn add_bias_layernorm_silu_rows_wasm(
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
            let mut s0 = f32x4_splat(0.0);
            let mut c = 0usize;
            while c + 4 <= cols {
                let v0 = f32x4_add(v128_load(row.add(c) as *const v128), v128_load(pb.add(c) as *const v128));
                v128_store(row.add(c) as *mut v128, v0);
                s0 = f32x4_add(s0, v0);
                c += 4;
            }
            let mut sum = hsum_f32x4(s0);
            while c < cols {
                let v = *row.add(c) + *pb.add(c);
                *row.add(c) = v;
                sum += v;
                c += 1;
            }
            let mean = sum * inv_cols;
            let vmean = f32x4_splat(mean);
            let mut q0 = f32x4_splat(0.0);
            c = 0;
            while c + 4 <= cols {
                let d0 = f32x4_sub(v128_load(row.add(c) as *const v128), vmean);
                q0 = f32x4_add(q0, f32x4_mul(d0, d0));
                c += 4;
            }
            let mut var_sum = hsum_f32x4(q0);
            while c < cols {
                let d = *row.add(c) - mean;
                var_sum += d * d;
                c += 1;
            }
            let inv_std = 1.0f32 / (var_sum * inv_cols + 1e-5f32).sqrt();
            let vinv = f32x4_splat(inv_std);
            c = 0;
            while c + 4 <= cols {
                let nv = f32x4_mul(f32x4_sub(v128_load(row.add(c) as *const v128), vmean), vinv);
                let aff = f32x4_add(
                    f32x4_mul(nv, v128_load(pnw.add(c) as *const v128)),
                    v128_load(pnb.add(c) as *const v128),
                );
                v128_store(row.add(c) as *mut v128, silu_ps_wasm(aff));
                c += 4;
            }
            while c < cols {
                *row.add(c) = silu_scalar((*row.add(c) - mean) * inv_std * *pnw.add(c) + *pnb.add(c));
                c += 1;
            }
        }
    }
}

pub unsafe fn add_res_bias_layernorm_silu_rows_wasm(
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
            let mut s0 = f32x4_splat(0.0);
            let mut c = 0usize;
            while c + 4 <= cols {
                let v0 = f32x4_add(
                    v128_load(h_row.add(c) as *const v128),
                    f32x4_add(v128_load(r_row.add(c) as *const v128), v128_load(pb.add(c) as *const v128)),
                );
                v128_store(h_row.add(c) as *mut v128, v0);
                s0 = f32x4_add(s0, v0);
                c += 4;
            }
            let mut sum = hsum_f32x4(s0);
            while c < cols {
                let v = *h_row.add(c) + *r_row.add(c) + *pb.add(c);
                *h_row.add(c) = v;
                sum += v;
                c += 1;
            }
            let mean = sum * inv_cols;
            let vmean = f32x4_splat(mean);
            let mut q0 = f32x4_splat(0.0);
            c = 0;
            while c + 4 <= cols {
                let d0 = f32x4_sub(v128_load(h_row.add(c) as *const v128), vmean);
                q0 = f32x4_add(q0, f32x4_mul(d0, d0));
                c += 4;
            }
            let mut var_sum = hsum_f32x4(q0);
            while c < cols {
                let d = *h_row.add(c) - mean;
                var_sum += d * d;
                c += 1;
            }
            let inv_std = 1.0f32 / (var_sum * inv_cols + 1e-5f32).sqrt();
            let vinv = f32x4_splat(inv_std);
            c = 0;
            while c + 4 <= cols {
                let nv = f32x4_mul(f32x4_sub(v128_load(h_row.add(c) as *const v128), vmean), vinv);
                let aff = f32x4_add(
                    f32x4_mul(nv, v128_load(pnw.add(c) as *const v128)),
                    v128_load(pnb.add(c) as *const v128),
                );
                v128_store(h_row.add(c) as *mut v128, silu_ps_wasm(aff));
                c += 4;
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
pub unsafe fn dw_conv5_silu_quantize_u7_rows_wasm(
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
        let vzero_i = i32x4_splat(0);
        let v127_i = i32x4_splat(127);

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
            let mut vmin = f32x4_splat(f32::INFINITY);
            let mut vmax = f32x4_splat(f32::NEG_INFINITY);
            let mut c = 0usize;
            while c + 4 <= cols {
                let mut acc = v128_load(pb.add(c) as *const v128);
                for k in 0..ntaps {
                    acc = f32x4_add(
                        acc,
                        f32x4_mul(
                            v128_load(s_ptrs[k].add(c) as *const v128),
                            v128_load(w_ptrs[k].add(c) as *const v128),
                        ),
                    );
                }
                let y = silu_ps_wasm(acc);
                v128_store(ptmp.add(c) as *mut v128, y);
                vmin = f32x4_min(vmin, y);
                vmax = f32x4_max(vmax, y);
                c += 4;
            }
            let mut lo = hmin_f32x4(vmin);
            let mut hi = hmax_f32x4(vmax);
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
            let vlo = f32x4_splat(lo);
            let vinv = f32x4_splat(inv);
            c = 0;
            while c + 16 <= cols {
                let i0 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(ptmp.add(c) as *const v128), vlo), vinv))), vzero_i), v127_i);
                let i1 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(ptmp.add(c + 4) as *const v128), vlo), vinv))), vzero_i), v127_i);
                let i2 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(ptmp.add(c + 8) as *const v128), vlo), vinv))), vzero_i), v127_i);
                let i3 = i32x4_min(i32x4_max(i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_sub(v128_load(ptmp.add(c + 12) as *const v128), vlo), vinv))), vzero_i), v127_i);
                let p01 = i16x8_narrow_i32x4(i0, i1);
                let p23 = i16x8_narrow_i32x4(i2, i3);
                v128_store(pq.add(c) as *mut v128, u8x16_narrow_i16x8(p01, p23));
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

pub unsafe fn tri_pool_rows_wasm(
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
        let vzero = f32x4_splat(0.0);
        let vninf = f32x4_splat(f32::NEG_INFINITY);
        let mut c = 0usize;
        while c + 4 <= cols {
            v128_store(pmean.add(c) as *mut v128, vzero);
            v128_store(pmax.add(c) as *mut v128, vninf);
            v128_store(pattn.add(c) as *mut v128, vzero);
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
            let mut d0 = f32x4_splat(0.0);
            c = 0;
            while c + 4 <= cols {
                let r0 = v128_load(row.add(c) as *const v128);
                v128_store(pmean.add(c) as *mut v128, f32x4_add(v128_load(pmean.add(c) as *const v128), r0));
                v128_store(pmax.add(c) as *mut v128, f32x4_max(v128_load(pmax.add(c) as *const v128), r0));
                d0 = f32x4_add(d0, f32x4_mul(r0, v128_load(paw.add(c) as *const v128)));
                c += 4;
            }
            let mut sc = attn_b + hsum_f32x4(d0);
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
        let vinv_l = f32x4_splat(inv_l);
        c = 0;
        while c + 4 <= cols {
            v128_store(pmean.add(c) as *mut v128, f32x4_mul(v128_load(pmean.add(c) as *const v128), vinv_l));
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
            let vw = f32x4_splat(w);
            let row = ph.add(t * cols);
            c = 0;
            while c + 4 <= cols {
                let cur = v128_load(pattn.add(c) as *const v128);
                let addv = f32x4_mul(v128_load(row.add(c) as *const v128), vw);
                v128_store(pattn.add(c) as *mut v128, f32x4_add(cur, addv));
                c += 4;
            }
            while c < cols {
                *pattn.add(c) += *row.add(c) * w;
                c += 1;
            }
        }
    }
}
