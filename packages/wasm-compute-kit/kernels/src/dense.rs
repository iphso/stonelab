//! Dense f64 kernels for direct sparse solvers (multifrontal LU) and anything
//! else that factors small-to-medium dense blocks on the CPU.

use crate::simd::{rank_update_1, rank_update_2, rank_update_4, sub_scaled, swap};

/// Panel width of the blocked LU. Part of the arithmetic, not just speed: the
/// panel/trailing split decides which updates are applied where (the TS
/// reference uses the same value).
pub const LU_NB: usize = 32;
const ROWS4: bool = true;

/// Partial-pivoting LU of the first `k` columns of the m x m row-major `f`,
/// pivots chosen among rows 0..k-1 only (a multifrontal front's own rows),
/// whole rows swapped (LAPACK getrf order). On return f holds L11\U11 | U12 in
/// rows 0..k-1, L21 in rows k..m-1 columns 0..k-1, and the Schur complement in
/// the trailing (m-k) x (m-k) block. perm[p] = the row swapped with p.
///
/// Returns -1 on success, else the own column with no pivot (`!(|max| > tiny)`,
/// so NaN fails too); f is then partially factored.
///
/// Same arithmetic, operation for operation, as the blocked TS reference
/// (StoneLab's frontal.ts denseFrontLU): bitwise identical results.
pub unsafe fn lu_front(f: *mut f64, m: usize, k: usize, perm: *mut i32, tiny: f64) -> i32 {
    lu_front_mt(f, m, k, perm, tiny, 1)
}

/// lu_front with the trailing updates on up to `threads` threads (native builds; wasm and
/// threads = 1 run one): bitwise the same result.
pub unsafe fn lu_front_mt(f: *mut f64, m: usize, k: usize, perm: *mut i32, tiny: f64, threads: usize) -> i32 {
    let threads = if cfg!(target_arch = "wasm32") { 1 } else { threads };
    let row = |i: usize| f.add(i * m);
    let mut fa = [0.0f64; LU_NB];
    let mut p0 = 0;
    while p0 < k {
        let p1 = (p0 + LU_NB).min(k);
        // ---- panel: columns p0..p1-1, rows p0..m-1, updates confined to the panel
        for p in p0..p1 {
            let mut ip = p;
            let mut amax = (*row(p).add(p)).abs();
            for i in p + 1..k {
                let v = (*row(i).add(p)).abs();
                if v > amax {
                    amax = v;
                    ip = i;
                }
            }
            if !(amax > tiny) {
                return p as i32;
            }
            *perm.add(p) = ip as i32;
            if ip != p {
                swap(row(p), row(ip), m);
            }
            let prow = row(p);
            let inv = 1.0 / *prow.add(p);
            for i in p + 1..m {
                let ri = row(i);
                *ri.add(p) *= inv;
                let fi = *ri.add(p);
                if fi == 0.0 {
                    continue;
                }
                sub_scaled(ri.add(p + 1), prow.add(p + 1), fi, p1 - p - 1);
            }
        }
        if p1 >= m {
            break;
        }
        let n = m - p1;
        // ---- U12 = L11^-1 A12: row p takes rows p0..p-1 (already final), in order
        for p in p0 + 1..p1 {
            let r = p - p0;
            for t in 0..r {
                fa[t] = *row(p).add(p0 + t);
            }
            rank_update_1(row(p).add(p1), &fa[..r], row(p0).add(p1), m, n);
        }
        // ---- trailing update: rows p1..m-1, columns p1..m-1, rank p1 - p0
        let r = p1 - p0;
        let rows = m - p1;
        let nth = if threads > 1 && rows >= 64 && (rows * n * r) as f64 >= PAR_MIN_FLOPS { threads } else { 1 };
        if nth <= 1 {
            trailing(f, m, p0, p1, p1, m);
        } else {
            // row chunks of a multiple of 4 (the last one to m): the rows group as in one pass
            let chunk = (rows.div_ceil(nth) + 3) / 4 * 4;
            let fp = SendPtr(f);
            std::thread::scope(|sc| {
                let mut a = p1;
                while a < m {
                    let b = (a + chunk).min(m);
                    if b == m {
                        trailing(fp.get(), m, p0, p1, a, b);
                    } else {
                        sc.spawn(move || trailing(fp.get(), m, p0, p1, a, b));
                    }
                    a = b;
                }
            });
        }
        p0 = p1;
    }
    -1
}

/// The trailing update of rows a..b (rows p1..m-1 overall, columns p1..m-1) by the panel
/// p0..p1: four rows at a time, then two, then one. Rows are independent, so any split of
/// p1..m into pieces of a multiple of four rows (the last to m) gives the same bits.
#[inline]
unsafe fn trailing(f: *mut f64, m: usize, p0: usize, p1: usize, a: usize, b: usize) {
    let row = |i: usize| f.add(i * m);
    let n = m - p1;
    let r = p1 - p0;
    let u = row(p0).add(p1);
    let mut fa = [0.0f64; LU_NB];
    let mut fb = [0.0f64; LU_NB];
    let mut i = a;
    if ROWS4 {
        let mut fc = [0.0f64; LU_NB];
        let mut fd = [0.0f64; LU_NB];
        while i + 3 < b {
            for t in 0..r {
                fa[t] = *row(i).add(p0 + t);
                fb[t] = *row(i + 1).add(p0 + t);
                fc[t] = *row(i + 2).add(p0 + t);
                fd[t] = *row(i + 3).add(p0 + t);
            }
            rank_update_4([row(i).add(p1), row(i + 1).add(p1), row(i + 2).add(p1), row(i + 3).add(p1)],
                          [&fa[..r], &fb[..r], &fc[..r], &fd[..r]], u, m, n);
            i += 4;
        }
    }
    while i + 1 < b {
        for t in 0..r {
            fa[t] = *row(i).add(p0 + t);
            fb[t] = *row(i + 1).add(p0 + t);
        }
        rank_update_2(row(i).add(p1), row(i + 1).add(p1), &fa[..r], &fb[..r], u, m, n);
        i += 2;
    }
    if i < b {
        for t in 0..r {
            fa[t] = *row(i).add(p0 + t);
        }
        rank_update_1(row(i).add(p1), &fa[..r], u, m, n);
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f64);
unsafe impl Send for SendPtr {}
impl SendPtr {
    fn get(self) -> *mut f64 { self.0 }
}

/// Least trailing-update work (multiply-adds) of one panel worth splitting over threads.
const PAR_MIN_FLOPS: f64 = 4e6;

#[no_mangle]
pub unsafe extern "C" fn wck_lu_front(f: *mut f64, m: usize, k: usize, perm: *mut i32, tiny: f64) -> i32 {
    lu_front(f, m, k, perm, tiny)
}

/// f[off[t]] += v[t] for t in 0..n (sequential: repeated offsets add in order).
#[no_mangle]
pub unsafe extern "C" fn wck_scatter_add(f: *mut f64, off: *const i32, v: *const f64, n: usize) {
    for t in 0..n {
        *f.add(*off.add(t) as usize) += *v.add(t);
    }
}

/// Extend-add of a child's contribution block: f[map[r]*m + map[q]] += c[r*mc + q].
#[no_mangle]
pub unsafe extern "C" fn wck_extend_add(f: *mut f64, m: usize, c: *const f64, map: *const i32, mc: usize) {
    for r in 0..mc {
        let fr = f.add(*map.add(r) as usize * m);
        let cr = c.add(r * mc);
        for q in 0..mc {
            *fr.add(*map.add(q) as usize) += *cr.add(q);
        }
    }
}

/// After lu_front: copy U | L21 packed (k*m values of rows 0..k-1, then L21 as
/// (m-k) x k) to `out`, and the Schur complement ((m-k) x (m-k)) to `schur`
/// (may be null when m == k).
#[no_mangle]
pub unsafe extern "C" fn wck_front_pack(f: *const f64, m: usize, k: usize, out: *mut f64, schur: *mut f64) {
    core::ptr::copy_nonoverlapping(f, out, k * m);
    let lo = out.add(k * m);
    let mc = m - k;
    for i in 0..mc {
        core::ptr::copy_nonoverlapping(f.add((i + k) * m), lo.add(i * k), k);
        if !schur.is_null() {
            core::ptr::copy_nonoverlapping(f.add((i + k) * m + k), schur.add(i * mc), mc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference loop nest (unblocked trailing loop, as in frontal.ts).
    fn reference(f: &mut [f64], m: usize, k: usize, perm: &mut [i32], tiny: f64) -> i32 {
        let mut p0 = 0;
        while p0 < k {
            let p1 = (p0 + LU_NB).min(k);
            for p in p0..p1 {
                let (mut ip, mut amax) = (p, f[p * m + p].abs());
                for i in p + 1..k {
                    let v = f[i * m + p].abs();
                    if v > amax { amax = v; ip = i; }
                }
                if !(amax > tiny) { return p as i32; }
                perm[p] = ip as i32;
                if ip != p { for s in 0..m { f.swap(p * m + s, ip * m + s); } }
                let inv = 1.0 / f[p * m + p];
                for i in p + 1..m {
                    f[i * m + p] *= inv;
                    let fi = f[i * m + p];
                    if fi == 0.0 { continue; }
                    for s in p + 1..p1 { f[i * m + s] -= fi * f[p * m + s]; }
                }
            }
            if p1 >= m { break; }
            for p in p0..p1 { for t in p0..p {
                let x = f[p * m + t];
                if x == 0.0 { continue; }
                for s in p1..m { f[p * m + s] -= x * f[t * m + s]; }
            } }
            for i in p1..m { for t in p0..p1 {
                let x = f[i * m + t];
                if x == 0.0 { continue; }
                for s in p1..m { f[i * m + s] -= x * f[t * m + s]; }
            } }
            p0 = p1;
        }
        -1
    }

    #[test]
    fn matches_reference_bitwise() {
        let mut seed = 12345u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 11) as f64) / (1u64 << 53) as f64 - 0.5 };
        for &(m, k) in &[(1, 1), (5, 3), (33, 33), (70, 40), (130, 97), (64, 0), (200, 65)] {
            let mut a: Vec<f64> = (0..m * m).map(|i| if i % 7 == 3 { 0.0 } else { rnd() }).collect();
            for i in 0..m { a[i * m + i] += 4.0; }
            let mut b = a.clone();
            let (mut pa, mut pb) = (vec![0i32; k.max(1)], vec![0i32; k.max(1)]);
            let ra = unsafe { lu_front(a.as_mut_ptr(), m, k, pa.as_mut_ptr(), 1e-14) };
            let rb = reference(&mut b, m, k, &mut pb, 1e-14);
            assert_eq!(ra, rb);
            assert_eq!(pa, pb);
            for (x, y) in a.iter().zip(&b) { assert_eq!(x.to_bits(), y.to_bits(), "m={m} k={k}"); }
        }
    }

    #[test]
    fn threaded_trailing_update_is_bitwise() {
        let mut seed = 777u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 11) as f64) / (1u64 << 53) as f64 - 0.5 };
        for &(m, k, th) in &[(700, 300, 8), (513, 513, 3), (900, 97, 5), (650, 0, 4)] {
            let mut a: Vec<f64> = (0..m * m).map(|i| if i % 5 == 1 { 0.0 } else { rnd() }).collect();
            for i in 0..m { a[i * m + i] += 4.0; }
            let mut b = a.clone();
            let (mut pa, mut pb) = (vec![0i32; k.max(1)], vec![0i32; k.max(1)]);
            let ra = unsafe { lu_front(a.as_mut_ptr(), m, k, pa.as_mut_ptr(), 1e-14) };
            let rb = unsafe { lu_front_mt(b.as_mut_ptr(), m, k, pb.as_mut_ptr(), 1e-14, th) };
            assert_eq!(ra, rb);
            assert_eq!(pa, pb);
            for (x, y) in a.iter().zip(&b) { assert_eq!(x.to_bits(), y.to_bits(), "m={m} k={k} threads={th}"); }
        }
    }
}
