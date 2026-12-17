//! Lane-independent f64 vector helpers: f64x2 on wasm32 (simd128) and on
//! x86_64 (SSE2, always present there), scalar elsewhere. Every path computes
//! exactly `d[i] - f * s[i]` per element (a rounded product, then a rounded
//! difference: no FMA), so wasm and native give the same bits.

#[cfg(any(target_arch = "wasm32", target_arch = "x86_64"))]
use v2::*;

/// Two f64 lanes, mul/sub only (the ops the kernels need, nothing fused).
#[cfg(target_arch = "wasm32")]
mod v2 {
    pub use core::arch::wasm32::{f64x2_mul, f64x2_splat, f64x2_sub, v128, v128_load, v128_store};
}

/// The same five operations on SSE2 (unaligned loads: fronts are f64-aligned only).
#[cfg(target_arch = "x86_64")]
mod v2 {
    use core::arch::x86_64::*;
    #[allow(non_camel_case_types)]
    pub type v128 = __m128d;
    #[inline(always)] pub unsafe fn v128_load(p: *const v128) -> v128 { _mm_loadu_pd(p as *const f64) }
    #[inline(always)] pub unsafe fn v128_store(p: *mut v128, a: v128) { _mm_storeu_pd(p as *mut f64, a) }
    #[inline(always)] pub fn f64x2_splat(x: f64) -> v128 { unsafe { _mm_set1_pd(x) } }
    #[inline(always)] pub fn f64x2_sub(a: v128, b: v128) -> v128 { unsafe { _mm_sub_pd(a, b) } }
    #[inline(always)] pub fn f64x2_mul(a: v128, b: v128) -> v128 { unsafe { _mm_mul_pd(a, b) } }
}

/// d[0..n] -= f * s[0..n]   (d and s must not overlap)
#[inline(always)]
pub unsafe fn sub_scaled(d: *mut f64, s: *const f64, f: f64, n: usize) {
    let mut j = 0;
    #[cfg(any(target_arch = "wasm32", target_arch = "x86_64"))]
    {
        let fv = f64x2_splat(f);
        while j + 4 <= n {
            let a0 = v128_load(d.add(j) as *const v128);
            let a1 = v128_load(d.add(j + 2) as *const v128);
            let b0 = v128_load(s.add(j) as *const v128);
            let b1 = v128_load(s.add(j + 2) as *const v128);
            v128_store(d.add(j) as *mut v128, f64x2_sub(a0, f64x2_mul(fv, b0)));
            v128_store(d.add(j + 2) as *mut v128, f64x2_sub(a1, f64x2_mul(fv, b1)));
            j += 4;
        }
    }
    while j < n {
        *d.add(j) -= f * *s.add(j);
        j += 1;
    }
}

/// Swap d[0..n] and s[0..n] (no overlap).
#[inline(always)]
pub unsafe fn swap(a: *mut f64, b: *mut f64, n: usize) {
    let mut j = 0;
    #[cfg(any(target_arch = "wasm32", target_arch = "x86_64"))]
    while j + 2 <= n {
        let x = v128_load(a.add(j) as *const v128);
        let y = v128_load(b.add(j) as *const v128);
        v128_store(a.add(j) as *mut v128, y);
        v128_store(b.add(j) as *mut v128, x);
        j += 2;
    }
    while j < n {
        core::ptr::swap(a.add(j), b.add(j));
        j += 1;
    }
}

/// Rank-r update of two rows over n columns, register-blocked:
///   for each column s: for t in 0..r (ascending): row_x[s] -= fx[t] * u_t[s], skipped where fx[t] == 0
/// u_t = u.add(t * ld). The per-element operation sequence is exactly the
/// reference loop's (t ascending, same skips), only the loop nest is turned
/// inside out so 8 columns of both rows stay in registers across all t.
#[inline(always)]
pub unsafe fn rank_update_2(ra: *mut f64, rb: *mut f64, fa: &[f64], fb: &[f64], u: *const f64, ld: usize, n: usize) {
    debug_assert_eq!(fa.len(), fb.len());
    let r = fa.len();
    let mut s = 0;
    #[cfg(any(target_arch = "wasm32", target_arch = "x86_64"))]
    while s + 8 <= n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            v128_load(ra.add(s) as *const v128), v128_load(ra.add(s + 2) as *const v128),
            v128_load(ra.add(s + 4) as *const v128), v128_load(ra.add(s + 6) as *const v128),
        );
        let (mut b0, mut b1, mut b2, mut b3) = (
            v128_load(rb.add(s) as *const v128), v128_load(rb.add(s + 2) as *const v128),
            v128_load(rb.add(s + 4) as *const v128), v128_load(rb.add(s + 6) as *const v128),
        );
        for t in 0..r {
            let (x, y) = (*fa.get_unchecked(t), *fb.get_unchecked(t));
            if x == 0.0 && y == 0.0 {
                continue;
            }
            let ut = u.add(t * ld + s);
            let u0 = v128_load(ut as *const v128);
            let u1 = v128_load(ut.add(2) as *const v128);
            let u2 = v128_load(ut.add(4) as *const v128);
            let u3 = v128_load(ut.add(6) as *const v128);
            if x != 0.0 {
                let xv = f64x2_splat(x);
                a0 = f64x2_sub(a0, f64x2_mul(xv, u0));
                a1 = f64x2_sub(a1, f64x2_mul(xv, u1));
                a2 = f64x2_sub(a2, f64x2_mul(xv, u2));
                a3 = f64x2_sub(a3, f64x2_mul(xv, u3));
            }
            if y != 0.0 {
                let yv = f64x2_splat(y);
                b0 = f64x2_sub(b0, f64x2_mul(yv, u0));
                b1 = f64x2_sub(b1, f64x2_mul(yv, u1));
                b2 = f64x2_sub(b2, f64x2_mul(yv, u2));
                b3 = f64x2_sub(b3, f64x2_mul(yv, u3));
            }
        }
        v128_store(ra.add(s) as *mut v128, a0);
        v128_store(ra.add(s + 2) as *mut v128, a1);
        v128_store(ra.add(s + 4) as *mut v128, a2);
        v128_store(ra.add(s + 6) as *mut v128, a3);
        v128_store(rb.add(s) as *mut v128, b0);
        v128_store(rb.add(s + 2) as *mut v128, b1);
        v128_store(rb.add(s + 4) as *mut v128, b2);
        v128_store(rb.add(s + 6) as *mut v128, b3);
        s += 8;
    }
    // tail columns: the reference order, column by column
    while s < n {
        let (mut a, mut b) = (*ra.add(s), *rb.add(s));
        for t in 0..r {
            let (x, y) = (*fa.get_unchecked(t), *fb.get_unchecked(t));
            let ut = *u.add(t * ld + s);
            if x != 0.0 {
                a -= x * ut;
            }
            if y != 0.0 {
                b -= y * ut;
            }
        }
        *ra.add(s) = a;
        *rb.add(s) = b;
        s += 1;
    }
}

/// rank_update_2 for a single row.
#[inline(always)]
pub unsafe fn rank_update_1(ra: *mut f64, fa: &[f64], u: *const f64, ld: usize, n: usize) {
    let r = fa.len();
    let mut s = 0;
    #[cfg(any(target_arch = "wasm32", target_arch = "x86_64"))]
    while s + 8 <= n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            v128_load(ra.add(s) as *const v128), v128_load(ra.add(s + 2) as *const v128),
            v128_load(ra.add(s + 4) as *const v128), v128_load(ra.add(s + 6) as *const v128),
        );
        for t in 0..r {
            let x = *fa.get_unchecked(t);
            if x == 0.0 {
                continue;
            }
            let ut = u.add(t * ld + s);
            let xv = f64x2_splat(x);
            a0 = f64x2_sub(a0, f64x2_mul(xv, v128_load(ut as *const v128)));
            a1 = f64x2_sub(a1, f64x2_mul(xv, v128_load(ut.add(2) as *const v128)));
            a2 = f64x2_sub(a2, f64x2_mul(xv, v128_load(ut.add(4) as *const v128)));
            a3 = f64x2_sub(a3, f64x2_mul(xv, v128_load(ut.add(6) as *const v128)));
        }
        v128_store(ra.add(s) as *mut v128, a0);
        v128_store(ra.add(s + 2) as *mut v128, a1);
        v128_store(ra.add(s + 4) as *mut v128, a2);
        v128_store(ra.add(s + 6) as *mut v128, a3);
        s += 8;
    }
    while s < n {
        let mut a = *ra.add(s);
        for t in 0..r {
            let x = *fa.get_unchecked(t);
            if x != 0.0 {
                a -= x * *u.add(t * ld + s);
            }
        }
        *ra.add(s) = a;
        s += 1;
    }
}

/// rank_update_2's contract for four rows, 4 columns per register block
/// (8 accumulators: fits x64's 16 vector registers with the u loads).
#[inline(always)]
pub unsafe fn rank_update_4(rows: [*mut f64; 4], f: [&[f64]; 4], u: *const f64, ld: usize, n: usize) {
    let r = f[0].len();
    let mut s = 0;
    #[cfg(any(target_arch = "wasm32", target_arch = "x86_64"))]
    while s + 4 <= n {
        let mut acc = [[f64x2_splat(0.0); 2]; 4];
        for q in 0..4 {
            acc[q][0] = v128_load(rows[q].add(s) as *const v128);
            acc[q][1] = v128_load(rows[q].add(s + 2) as *const v128);
        }
        for t in 0..r {
            let x = [*f[0].get_unchecked(t), *f[1].get_unchecked(t), *f[2].get_unchecked(t), *f[3].get_unchecked(t)];
            let ut = u.add(t * ld + s);
            let u0 = v128_load(ut as *const v128);
            let u1 = v128_load(ut.add(2) as *const v128);
            for q in 0..4 {
                if x[q] != 0.0 {
                    let xv = f64x2_splat(x[q]);
                    acc[q][0] = f64x2_sub(acc[q][0], f64x2_mul(xv, u0));
                    acc[q][1] = f64x2_sub(acc[q][1], f64x2_mul(xv, u1));
                }
            }
        }
        for q in 0..4 {
            v128_store(rows[q].add(s) as *mut v128, acc[q][0]);
            v128_store(rows[q].add(s + 2) as *mut v128, acc[q][1]);
        }
        s += 4;
    }
    while s < n {
        for q in 0..4 {
            let mut a = *rows[q].add(s);
            for t in 0..r {
                let x = *f[q].get_unchecked(t);
                if x != 0.0 {
                    a -= x * *u.add(t * ld + s);
                }
            }
            *rows[q].add(s) = a;
        }
        s += 1;
    }
}
