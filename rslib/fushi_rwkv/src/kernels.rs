// Copyright: Fushi & Hayaki contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

//! Compute kernels for RWKV-7 inference, with three selectable variants for
//! empirical head-to-head A/B/C benchmarking:
//! - VariantA: Pure Rust algorithmic engine (portable baseline/fallback)
//! - VariantB: + Apple Accelerate `cblas_sgemm` (`CblasTrans`, 50% weight RAM)
//!             + `vForce` (`vvexpf`, `vvtanhf`) + shared-entity query GEMM
//! - VariantC: + Hand-tuned ARM64 NEON WKV/dot/norm kernels + zero-alloc
//!             single-row fast path (`append_one`)

/// Selectable optimization tier for controlled A/B/C benchmarking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineVariant {
    /// Pure Rust algorithmic (unified Big/Small/Tiny, zero-copy query, algebraic WKV).
    VariantA,
    /// Variant A + Apple Accelerate `cblas_sgemm` / `vForce` + shared-entity query GEMM.
    VariantB,
    /// Variant B + ARM64 NEON WKV/dot/norm kernels + zero-alloc single-row `step_one`.
    VariantC,
}

impl Default for EngineVariant {
    fn default() -> Self {
        Self::VariantC
    }
}

/// `exp(-0.5)` rounded to f32: exact identity
/// `exp(-exp(-0.5 - softplus(-x))) == exp(-exp(-0.5) * sigmoid(x))`.
pub(crate) const DECAY_SCALE: f32 = 0.606_530_67;

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
pub(crate) fn decay_scalar(x: f32) -> f32 {
    (-DECAY_SCALE * sigmoid(x)).exp()
}

// ---------------------------------------------------------------------------
// Apple Accelerate (macOS + iOS)
// ---------------------------------------------------------------------------

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod accel {
    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;
    const CHUNK: usize = 1024;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
        fn vvexpf(y: *mut f32, x: *const f32, n: *const i32);
        fn vvtanhf(y: *mut f32, x: *const f32, n: *const i32);
    }

    /// `C[m, n] = A[m, k] * B[n, k]^T` (PyTorch `[out, in]` weight layout, zero transpose copy!).
    #[inline]
    pub fn sgemm_nt(a: &[f32], b_trans: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
        debug_assert_eq!(a.len(), m * k);
        debug_assert_eq!(b_trans.len(), n * k);
        debug_assert_eq!(c.len(), m * n);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b_trans.as_ptr(),
                k as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
    }

    #[inline]
    fn exp_into(src: &[f32], dst: &mut [f32]) {
        let len = src.len() as i32;
        unsafe { vvexpf(dst.as_mut_ptr(), src.as_ptr(), &len) };
    }

    pub fn tanh_in_place(values: &mut [f32]) {
        let mut buf = [0.0f32; CHUNK];
        for chunk in values.chunks_mut(CHUNK) {
            let n = chunk.len();
            buf[..n].copy_from_slice(chunk);
            let len = n as i32;
            unsafe { vvtanhf(chunk.as_mut_ptr(), buf.as_ptr(), &len) };
        }
    }

    pub fn sigmoid_in_place(values: &mut [f32]) {
        let mut neg = [0.0f32; CHUNK];
        let mut ex = [0.0f32; CHUNK];
        for chunk in values.chunks_mut(CHUNK) {
            let n = chunk.len();
            for (d, &v) in neg[..n].iter_mut().zip(chunk.iter()) {
                *d = -v.abs();
            }
            exp_into(&neg[..n], &mut ex[..n]);
            for (v, &e) in chunk.iter_mut().zip(&ex[..n]) {
                *v = if *v >= 0.0 {
                    1.0 / (1.0 + e)
                } else {
                    e / (1.0 + e)
                };
            }
        }
    }

    pub fn silu_in_place(values: &mut [f32]) {
        let mut gate = [0.0f32; CHUNK];
        for chunk in values.chunks_mut(CHUNK) {
            let n = chunk.len();
            gate[..n].copy_from_slice(chunk);
            sigmoid_in_place(&mut gate[..n]);
            for (v, &g) in chunk.iter_mut().zip(&gate[..n]) {
                *v *= g;
            }
        }
    }

    pub fn decay_in_place(values: &mut [f32]) {
        let mut exp_arg = [0.0f32; CHUNK];
        for chunk in values.chunks_mut(CHUNK) {
            let n = chunk.len();
            sigmoid_in_place(chunk);
            for (d, &v) in exp_arg[..n].iter_mut().zip(chunk.iter()) {
                *d = -super::DECAY_SCALE * v;
            }
            exp_into(&exp_arg[..n], chunk);
        }
    }
}

// ---------------------------------------------------------------------------
// ARM64 NEON hand-tuned kernels (Variant C)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        while i + 4 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        let mut acc = vaddvq_f32(s0);
        while i < n {
            acc += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        acc
    }

    /// NEON read-only WKV head query: `out = S * u + beta * vv` for `k` multiple of 16 (K=16 or K=32).
    #[inline(always)]
    pub unsafe fn wkv_query_head(
        s: &[f32],
        r: &[f32],
        kk: &[f32],
        vv: &[f32],
        w: &[f32],
        a: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        debug_assert!(k == 16 || k == 32);
        let mut u = [0.0f32; 32];
        // Compute beta = sum(kk * a * r)
        let mut b0 = vdupq_n_f32(0.0);
        let mut j = 0;
        while j < k {
            let vk = vld1q_f32(kk.as_ptr().add(j));
            let va = vld1q_f32(a.as_ptr().add(j));
            let vr = vld1q_f32(r.as_ptr().add(j));
            b0 = vfmaq_f32(b0, vmulq_f32(vk, va), vr);
            j += 4;
        }
        let beta = vaddvq_f32(b0);
        let vneg_beta = vdupq_n_f32(-beta);
        j = 0;
        while j < k {
            let vw = vld1q_f32(w.as_ptr().add(j));
            let vr = vld1q_f32(r.as_ptr().add(j));
            let vk = vld1q_f32(kk.as_ptr().add(j));
            let vu = vfmaq_f32(vmulq_f32(vw, vr), vneg_beta, vk);
            vst1q_f32(u.as_mut_ptr().add(j), vu);
            j += 4;
        }

        // Single matrix-vector multiply S @ u + beta * vv (4 rows unrolled for ILP)
        let sp = s.as_ptr();
        let up = u.as_ptr();
        let vvp = vv.as_ptr();
        let op = out.as_mut_ptr();
        if k == 16 {
            let u0 = vld1q_f32(up);
            let u1 = vld1q_f32(up.add(4));
            let u2 = vld1q_f32(up.add(8));
            let u3 = vld1q_f32(up.add(12));
            let mut i = 0;
            while i < 16 {
                let r0 = sp.add(i * 16);
                let mut a0 = vmulq_f32(vld1q_f32(r0), u0);
                a0 = vfmaq_f32(a0, vld1q_f32(r0.add(4)), u1);
                a0 = vfmaq_f32(a0, vld1q_f32(r0.add(8)), u2);
                a0 = vfmaq_f32(a0, vld1q_f32(r0.add(12)), u3);

                let r1 = sp.add((i + 1) * 16);
                let mut a1 = vmulq_f32(vld1q_f32(r1), u0);
                a1 = vfmaq_f32(a1, vld1q_f32(r1.add(4)), u1);
                a1 = vfmaq_f32(a1, vld1q_f32(r1.add(8)), u2);
                a1 = vfmaq_f32(a1, vld1q_f32(r1.add(12)), u3);

                *op.add(i) = vaddvq_f32(a0) + beta * *vvp.add(i);
                *op.add(i + 1) = vaddvq_f32(a1) + beta * *vvp.add(i + 1);
                i += 2;
            }
        } else {
            let u0 = vld1q_f32(up);
            let u1 = vld1q_f32(up.add(4));
            let u2 = vld1q_f32(up.add(8));
            let u3 = vld1q_f32(up.add(12));
            let u4 = vld1q_f32(up.add(16));
            let u5 = vld1q_f32(up.add(20));
            let u6 = vld1q_f32(up.add(24));
            let u7 = vld1q_f32(up.add(28));
            for i in 0..32 {
                let rp = sp.add(i * 32);
                let mut a0 = vmulq_f32(vld1q_f32(rp), u0);
                let mut a1 = vmulq_f32(vld1q_f32(rp.add(4)), u1);
                a0 = vfmaq_f32(a0, vld1q_f32(rp.add(8)), u2);
                a1 = vfmaq_f32(a1, vld1q_f32(rp.add(12)), u3);
                a0 = vfmaq_f32(a0, vld1q_f32(rp.add(16)), u4);
                a1 = vfmaq_f32(a1, vld1q_f32(rp.add(20)), u5);
                a0 = vfmaq_f32(a0, vld1q_f32(rp.add(24)), u6);
                a1 = vfmaq_f32(a1, vld1q_f32(rp.add(28)), u7);
                *op.add(i) = vaddvq_f32(vaddq_f32(a0, a1)) + beta * *vvp.add(i);
            }
        }
    }

    /// In-place NEON WKV head commit step: updates `s` and writes `out = s_new * r`.
    #[inline(always)]
    pub unsafe fn wkv_commit_head(
        s: &mut [f32],
        r: &[f32],
        kk: &[f32],
        vv: &[f32],
        w: &[f32],
        a: &[f32],
        out: &mut [f32],
        k: usize,
    ) {
        debug_assert!(k == 16 || k == 32);
        let mut kb = [0.0f32; 32];
        let mut j = 0;
        while j < k {
            let vkb = vmulq_f32(vld1q_f32(kk.as_ptr().add(j)), vld1q_f32(a.as_ptr().add(j)));
            vst1q_f32(kb.as_mut_ptr().add(j), vkb);
            j += 4;
        }
        let sp = s.as_mut_ptr();
        let kkp = kk.as_ptr();
        let kbp = kb.as_ptr();
        let wp = w.as_ptr();
        let rp = r.as_ptr();
        let vvp = vv.as_ptr();
        let op = out.as_mut_ptr();
        if k == 16 {
            let kk0 = vld1q_f32(kkp);
            let kk1 = vld1q_f32(kkp.add(4));
            let kk2 = vld1q_f32(kkp.add(8));
            let kk3 = vld1q_f32(kkp.add(12));
            let kb0 = vld1q_f32(kbp);
            let kb1 = vld1q_f32(kbp.add(4));
            let kb2 = vld1q_f32(kbp.add(8));
            let kb3 = vld1q_f32(kbp.add(12));
            let w0 = vld1q_f32(wp);
            let w1 = vld1q_f32(wp.add(4));
            let w2 = vld1q_f32(wp.add(8));
            let w3 = vld1q_f32(wp.add(12));
            let r0 = vld1q_f32(rp);
            let r1 = vld1q_f32(rp.add(4));
            let r2 = vld1q_f32(rp.add(8));
            let r3 = vld1q_f32(rp.add(12));
            for i in 0..16 {
                let row = sp.add(i * 16);
                let s0 = vld1q_f32(row);
                let s1 = vld1q_f32(row.add(4));
                let s2 = vld1q_f32(row.add(8));
                let s3 = vld1q_f32(row.add(12));
                let mut sk = vmulq_f32(s0, kk0);
                sk = vfmaq_f32(sk, s1, kk1);
                sk = vfmaq_f32(sk, s2, kk2);
                sk = vfmaq_f32(sk, s3, kk3);
                let delta = vdupq_n_f32(*vvp.add(i) - vaddvq_f32(sk));
                let n0 = vfmaq_f32(vmulq_f32(s0, w0), delta, kb0);
                let n1 = vfmaq_f32(vmulq_f32(s1, w1), delta, kb1);
                let n2 = vfmaq_f32(vmulq_f32(s2, w2), delta, kb2);
                let n3 = vfmaq_f32(vmulq_f32(s3, w3), delta, kb3);
                vst1q_f32(row, n0);
                vst1q_f32(row.add(4), n1);
                vst1q_f32(row.add(8), n2);
                vst1q_f32(row.add(12), n3);
                let mut acc = vmulq_f32(n0, r0);
                acc = vfmaq_f32(acc, n1, r1);
                acc = vfmaq_f32(acc, n2, r2);
                acc = vfmaq_f32(acc, n3, r3);
                *op.add(i) = vaddvq_f32(acc);
            }
        } else {
            for i in 0..32 {
                let row = sp.add(i * 32);
                let mut sk0 = vdupq_n_f32(0.0);
                let mut sk1 = vdupq_n_f32(0.0);
                let mut j = 0;
                while j < 32 {
                    sk0 = vfmaq_f32(sk0, vld1q_f32(row.add(j)), vld1q_f32(kkp.add(j)));
                    sk1 = vfmaq_f32(sk1, vld1q_f32(row.add(j + 4)), vld1q_f32(kkp.add(j + 4)));
                    j += 8;
                }
                let delta = vdupq_n_f32(*vvp.add(i) - vaddvq_f32(vaddq_f32(sk0, sk1)));
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                j = 0;
                while j < 32 {
                    let n0 = vfmaq_f32(
                        vmulq_f32(vld1q_f32(row.add(j)), vld1q_f32(wp.add(j))),
                        delta,
                        vld1q_f32(kbp.add(j)),
                    );
                    let n1 = vfmaq_f32(
                        vmulq_f32(vld1q_f32(row.add(j + 4)), vld1q_f32(wp.add(j + 4))),
                        delta,
                        vld1q_f32(kbp.add(j + 4)),
                    );
                    vst1q_f32(row.add(j), n0);
                    vst1q_f32(row.add(j + 4), n1);
                    acc0 = vfmaq_f32(acc0, n0, vld1q_f32(rp.add(j)));
                    acc1 = vfmaq_f32(acc1, n1, vld1q_f32(rp.add(j + 4)));
                    j += 8;
                }
                *op.add(i) = vaddvq_f32(vaddq_f32(acc0, acc1));
            }
        }
    }

    /// NEON group/layer norm on a single vector where `group` is a multiple of 4.
    #[inline(always)]
    pub unsafe fn norm(
        x: &[f32],
        y: &mut [f32],
        weight: &[f32],
        bias: &[f32],
        group: usize,
        eps: f32,
    ) {
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        let wp = weight.as_ptr();
        let bp = bias.as_ptr();
        let inv_n = 1.0 / group as f32;
        let groups = x.len() / group;
        for g in 0..groups {
            let base = g * group;
            let mut sum = vdupq_n_f32(0.0);
            let mut j = 0;
            while j < group {
                sum = vaddq_f32(sum, vld1q_f32(xp.add(base + j)));
                j += 4;
            }
            let mean = vaddvq_f32(sum) * inv_n;
            let vmean = vdupq_n_f32(mean);
            let mut var = vdupq_n_f32(0.0);
            j = 0;
            while j < group {
                let d = vsubq_f32(vld1q_f32(xp.add(base + j)), vmean);
                var = vfmaq_f32(var, d, d);
                j += 4;
            }
            let inv = 1.0 / (vaddvq_f32(var) * inv_n + eps).sqrt();
            let vinv = vdupq_n_f32(inv);
            j = 0;
            while j < group {
                let d = vsubq_f32(vld1q_f32(xp.add(base + j)), vmean);
                let out = vfmaq_f32(
                    vld1q_f32(bp.add(base + j)),
                    vmulq_f32(d, vinv),
                    vld1q_f32(wp.add(base + j)),
                );
                vst1q_f32(yp.add(base + j), out);
                j += 4;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch helpers across Variant A / B / C
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn dot(a: &[f32], b: &[f32], variant: EngineVariant) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if variant == EngineVariant::VariantC {
        return unsafe { neon::dot(a, b) };
    }
    let _ = variant;
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Matrix multiply `C[m, n] = A[m, k] * B[n, k]^T` (PyTorch weight layout).
/// Uses Apple Accelerate AMX `cblas_sgemm` on Variant B/C (macOS & iOS).
pub(crate) fn matmul_nt(
    a: &[f32],
    b_trans: &[f32],
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
    variant: EngineVariant,
) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if variant != EngineVariant::VariantA && m >= 4 && (n >= 16 || k >= 64) {
        accel::sgemm_nt(a, b_trans, m, n, k, c);
        return;
    }
    // Portable fallback / Variant A / small-m fast path (parallelized across rows for large batches)
    if m >= 64 && (n >= 16 || k >= 64) {
        use rayon::prelude::*;
        c.par_chunks_exact_mut(n)
            .zip(a.par_chunks_exact(k))
            .for_each(|(yr, xr)| {
                for (o, dst) in yr.iter_mut().enumerate() {
                    *dst = dot(xr, &b_trans[o * k..(o + 1) * k], variant);
                }
            });
        return;
    }
    for row in 0..m {
        let xr = &a[row * k..(row + 1) * k];
        let yr = &mut c[row * n..(row + 1) * n];
        for (o, dst) in yr.iter_mut().enumerate() {
            *dst = dot(xr, &b_trans[o * k..(o + 1) * k], variant);
        }
    }
}

pub(crate) fn sigmoid_batch(values: &mut [f32], variant: EngineVariant) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if variant != EngineVariant::VariantA && values.len() >= 16 {
        if values.len() >= 16_384 {
            use rayon::prelude::*;
            values
                .par_chunks_mut(4096)
                .for_each(accel::sigmoid_in_place);
        } else {
            accel::sigmoid_in_place(values);
        }
        return;
    }
    let _ = variant;
    for v in values {
        *v = sigmoid(*v);
    }
}

pub(crate) fn tanh_batch(values: &mut [f32], variant: EngineVariant) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if variant != EngineVariant::VariantA && values.len() >= 16 {
        if values.len() >= 16_384 {
            use rayon::prelude::*;
            values.par_chunks_mut(4096).for_each(accel::tanh_in_place);
        } else {
            accel::tanh_in_place(values);
        }
        return;
    }
    let _ = variant;
    for v in values {
        *v = v.tanh();
    }
}

pub(crate) fn silu_batch(values: &mut [f32], variant: EngineVariant) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if variant != EngineVariant::VariantA && values.len() >= 16 {
        if values.len() >= 16_384 {
            use rayon::prelude::*;
            values.par_chunks_mut(4096).for_each(accel::silu_in_place);
        } else {
            accel::silu_in_place(values);
        }
        return;
    }
    let _ = variant;
    for v in values {
        *v *= sigmoid(*v);
    }
}

pub(crate) fn decay_batch(values: &mut [f32], variant: EngineVariant) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if variant != EngineVariant::VariantA && values.len() >= 16 {
        if values.len() >= 16_384 {
            use rayon::prelude::*;
            values.par_chunks_mut(4096).for_each(accel::decay_in_place);
        } else {
            accel::decay_in_place(values);
        }
        return;
    }
    let _ = variant;
    for v in values {
        *v = decay_scalar(*v);
    }
}

#[inline(always)]
pub(crate) fn norm_vec(
    x: &[f32],
    y: &mut [f32],
    weight: &[f32],
    bias: &[f32],
    group: usize,
    eps: f32,
    variant: EngineVariant,
) {
    #[cfg(target_arch = "aarch64")]
    if variant == EngineVariant::VariantC && group % 4 == 0 {
        unsafe { neon::norm(x, y, weight, bias, group, eps) };
        return;
    }
    let _ = variant;
    for (g, (xs, ys)) in x
        .chunks_exact(group)
        .zip(y.chunks_exact_mut(group))
        .enumerate()
    {
        let n = group as f32;
        let mean = xs.iter().sum::<f32>() / n;
        let var = xs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + eps).sqrt();
        let off = g * group;
        for (j, (&xv, yv)) in xs.iter().zip(ys.iter_mut()).enumerate() {
            *yv = (xv - mean) * inv * weight[off + j] + bias[off + j];
        }
    }
}

/// Zero-state read-only query shortcut: when `S == 0`,
/// `S_new * r = (vv * kb^T) * r = (kb · r) * vv`. O(K) instead of O(K²)!
#[inline(always)]
pub(crate) fn wkv_query_zero_state(r: &[f32], kk: &[f32], vv: &[f32], a: &[f32], out: &mut [f32]) {
    let mut beta = 0.0f32;
    for j in 0..r.len() {
        beta += kk[j] * a[j] * r[j];
    }
    for i in 0..r.len() {
        out[i] = beta * vv[i];
    }
}

/// Algebraic 1-matvec read-only WKV query:
/// `out = S * (w*r - (kb·r)*kk) + (kb·r)*vv` (5x fewer flops than materializing S_new!).
#[inline(always)]
pub(crate) fn wkv_query_head(
    s: &[f32],
    r: &[f32],
    kk: &[f32],
    vv: &[f32],
    w: &[f32],
    a: &[f32],
    out: &mut [f32],
    k: usize,
    variant: EngineVariant,
) {
    #[cfg(target_arch = "aarch64")]
    if variant == EngineVariant::VariantC && (k == 16 || k == 32) {
        unsafe { neon::wkv_query_head(s, r, kk, vv, w, a, out, k) };
        return;
    }
    let _ = variant;
    let mut beta = 0.0f32;
    for j in 0..k {
        beta += kk[j] * a[j] * r[j];
    }
    let mut u = [0.0f32; 32];
    for j in 0..k {
        u[j] = w[j] * r[j] - beta * kk[j];
    }
    for i in 0..k {
        let row = &s[i * k..(i + 1) * k];
        let mut acc = 0.0f32;
        for j in 0..k {
            acc += row[j] * u[j];
        }
        out[i] = acc + beta * vv[i];
    }
}

/// Batched shared-entity read-only WKV query via single GEMM:
/// Computes `Y[m, k] = U[m, k] * S[k, k]^T`, then adds `beta[t] * vv[t]`!
/// Used on Variant B & C when an entity (User/Preset/Deck) has `m >= 8` query rows.
pub(crate) fn wkv_query_head_batched(
    s: &[f32],
    u_buf: &[f32],
    betas: &[f32],
    vv_rows: &[&[f32]],
    out_flat: &mut [f32],
    m: usize,
    k: usize,
    variant: EngineVariant,
) {
    matmul_nt(u_buf, s, m, k, k, out_flat, variant);
    for t in 0..m {
        let beta = betas[t];
        let vv = vv_rows[t];
        let dst = &mut out_flat[t * k..(t + 1) * k];
        for i in 0..k {
            dst[i] += beta * vv[i];
        }
    }
}

/// In-place WKV commit step: updates `s` and writes `out = s_new * r`.
#[inline(always)]
pub(crate) fn wkv_commit_head(
    s: &mut [f32],
    r: &[f32],
    kk: &[f32],
    vv: &[f32],
    w: &[f32],
    a: &[f32],
    out: &mut [f32],
    k: usize,
    variant: EngineVariant,
) {
    #[cfg(target_arch = "aarch64")]
    if variant == EngineVariant::VariantC && (k == 16 || k == 32) {
        unsafe { neon::wkv_commit_head(s, r, kk, vv, w, a, out, k) };
        return;
    }
    let _ = variant;
    let mut kb = [0.0f32; 32];
    for j in 0..k {
        kb[j] = kk[j] * a[j];
    }
    for i in 0..k {
        let row = &mut s[i * k..(i + 1) * k];
        let mut s_kk = 0.0f32;
        for j in 0..k {
            s_kk += row[j] * kk[j];
        }
        let delta = vv[i] - s_kk;
        let mut acc = 0.0f32;
        for j in 0..k {
            let v = row[j] * w[j] + delta * kb[j];
            row[j] = v;
            acc += v * r[j];
        }
        out[i] = acc;
    }
}
