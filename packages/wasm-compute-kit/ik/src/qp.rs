//! The always-feasible QP of one differential IK step:
//!
//!   min_v  1/2 v'Pv + c'v + sum_i rho_i * max(0, g_i'v - h_i)
//!
//! P is SPD (the task normal equations plus regularization), every inequality is elastic: held
//! exactly while the penalty rho_i exceeds its multiplier, relaxed (L1) when the rows conflict.
//! That is ElastiQP's problem class. For the sizes a skeleton gives (n <~ 80 variables, a few
//! dozen screened rows) the Lagrange dual is the cheapest exact route: rho*max(0,x) =
//! max_{0<=z<=rho} z*x, so the dual is a *box*-constrained QP in z,
//!
//!   min_{0<=z<=rho}  1/2 |u + W'z|^2 + h'z,     P = LL', w_i = L^-1 g_i, u = L^-1 c,
//!   v = -L^-T (u + W'z),
//!
//! solved by a projected-Newton active-set method on Q = WW' (Bertsekas; the boxQP of iLQR
//! controllers): Newton on the free set, projected Armijo search, a handful of iterations to the
//! exact solution. Box duals have no feasibility phase and warm-start trivially from last frame's z.

/// a . b with four partial sums: Rust keeps a single accumulator's order (no reassociation), which
/// serializes the loop on the add latency and stops it vectorizing (f64x2 in wasm simd128).
#[inline(always)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut s = [0.0f64; 4];
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (x, y) in (&mut ca).zip(&mut cb) {
        s[0] += x[0] * y[0]; s[1] += x[1] * y[1]; s[2] += x[2] * y[2]; s[3] += x[3] * y[3];
    }
    let mut t = (s[0] + s[2]) + (s[1] + s[3]);
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) { t += x * y; }
    t
}

/// In-place dense Cholesky of the n x n row-major SPD matrix `a` (lower triangle used, L left
/// there). Pivots below `eps` are clamped (never fails; the caller regularizes P anyway).
pub fn cholesky(a: &mut [f64], n: usize, eps: f64) {
    for i in 0..n {
        let ri = i * n;
        for j in 0..=i {
            let rj = j * n;
            let s = a[ri + j] - dot(&a[ri..ri + j], &a[rj..rj + j]);
            if j == i {
                a[ri + i] = if s > eps { s.sqrt() } else { eps.sqrt() };
            } else {
                a[ri + j] = s / a[rj + j];
            }
        }
    }
}

/// x <- L^-1 x, starting at the first nonzero `from` (entries before it are zero and stay zero).
pub fn forward(l: &[f64], n: usize, x: &mut [f64], from: usize) {
    for i in from..n {
        let ri = i * n;
        let s = x[i] - dot(&l[ri + from..ri + i], &x[from..i]);
        x[i] = s / l[ri + i];
    }
}

/// x <- L^-T x (row-oriented: each row of L is read contiguously).
pub fn backward(l: &[f64], n: usize, x: &mut [f64]) {
    for i in (0..n).rev() {
        let ri = i * n;
        let xi = x[i] / l[ri + i];
        x[i] = xi;
        if xi != 0.0 { for k in 0..i { x[k] -= l[ri + k] * xi; } }
    }
}

/// One inequality row g'v <= h, g sparse (column indices ascending, values).
pub struct Row { pub cols: Vec<u16>, pub vals: Vec<f64>, pub h: f64, pub rho: f64, pub key: u32 }

pub struct Scratch { pub w: Vec<f64>, pub q: Vec<f64>, pub r: Vec<f64>, pub g: Vec<f64>, pub h: Vec<f64>,
                     pub d: Vec<f64>, pub zn: Vec<f64>, pub free: Vec<usize>, pub y: Vec<f64>, pub u: Vec<f64> }

impl Scratch {
    pub fn new() -> Scratch {
        Scratch { w: Vec::new(), q: Vec::new(), r: Vec::new(), g: Vec::new(), h: Vec::new(), d: Vec::new(), zn: Vec::new(),
                  free: Vec::new(), y: Vec::new(), u: Vec::new() }
    }
}

impl Default for Scratch { fn default() -> Self { Scratch::new() } }

pub struct QpOut { pub sweeps: u32, pub converged: bool }

fn quad(q: &[f64], m: usize, r: &[f64], z: &[f64]) -> f64 {
    let mut f = 0.0;
    for i in 0..m {
        let mut qi = 0.0;
        for j in 0..m { qi += q[i * m + j] * z[j]; }
        f += z[i] * (0.5 * qi + r[i]);
    }
    f
}

/// min 1/2 z'Qz + r'z over 0 <= z <= hi (Q m x m PSD, row-major). z: warm start in, solution out.
pub fn box_qp(q: &[f64], m: usize, r: &[f64], hi: &[f64], z: &mut [f64], s: &mut Scratch, max_iter: u32, tol: f64) -> QpOut {
    for i in 0..m { z[i] = z[i].clamp(0.0, hi[i]); }
    if m == 0 { return QpOut { sweeps: 0, converged: true }; }
    let mut f = quad(q, m, r, z);
    // a whisker of proximal regularization: opposing rows (a twist's upper and lower bound) make Q singular
    let mut tr = 0.0;
    for i in 0..m { tr += q[i * m + i]; }
    let reg = 1e-12 * (tr / m as f64).max(1e-300);
    let mut it = 0;
    let mut converged = false;
    s.g.resize(m, 0.0); s.d.resize(m, 0.0); s.zn.resize(m, 0.0);
    while it < max_iter {
        it += 1;
        for i in 0..m {
            let mut gi = r[i];
            for j in 0..m { gi += q[i * m + j] * z[j]; }
            s.g[i] = gi;
        }
        s.free.clear();
        let mut gn = 0.0f64;
        for i in 0..m {
            let at_lo = z[i] <= 0.0 && s.g[i] > 0.0;
            let at_hi = z[i] >= hi[i] && s.g[i] < 0.0;
            if !(at_lo || at_hi) { s.free.push(i); gn = gn.max(s.g[i].abs()); }
        }
        if s.free.is_empty() || gn <= tol { converged = true; break; }
        // Newton direction on the free set
        let nf = s.free.len();
        s.h.clear(); s.h.resize(nf * nf, 0.0);
        for (a, &i) in s.free.iter().enumerate() {
            for (b, &j) in s.free.iter().enumerate() { s.h[a * nf + b] = q[i * m + j]; }
            s.h[a * nf + a] += reg;
        }
        cholesky(&mut s.h, nf, reg.max(1e-300));
        let mut dfree: Vec<f64> = s.free.iter().map(|&i| -s.g[i]).collect();
        forward(&s.h, nf, &mut dfree, 0);
        backward(&s.h, nf, &mut dfree);
        for x in s.d.iter_mut() { *x = 0.0; }
        for (a, &i) in s.free.iter().enumerate() { s.d[i] = dfree[a]; }
        // projected Armijo search
        let gd: f64 = (0..m).map(|i| s.g[i] * s.d[i]).sum();
        let mut step = 1.0;
        let mut accepted = false;
        while step > 1e-10 {
            for i in 0..m { s.zn[i] = (z[i] + step * s.d[i]).clamp(0.0, hi[i]); }
            let fnew = quad(q, m, r, &s.zn);
            let lin: f64 = (0..m).map(|i| s.g[i] * (s.zn[i] - z[i])).sum();
            if fnew <= f + 0.1 * lin.min(step * gd) + 1e-15 * f.abs() || fnew < f - 1e-14 * f.abs().max(1.0) && fnew <= f {
                z.copy_from_slice(&s.zn);
                let df = f - fnew;
                f = fnew;
                accepted = true;
                if df <= 1e-14 * f.abs().max(1e-30) { converged = true; }
                break;
            }
            step *= 0.5;
        }
        if !accepted || converged { converged = true; break; }
    }
    QpOut { sweeps: it, converged }
}

/// Solve with P already factored (L in `l`). `c` is the linear term, `z` holds the warm start on
/// entry and the multipliers on exit (one per row), v receives the step.
///
/// Most screened rows are slack at the solution, and the dual's cost is in forming w_i = L^-1 g_i
/// per row (m n^2 / 2). So: predict the active set (rows warm-started active, or violated by the
/// unconstrained step), solve the dual on it, and add any row the step still violates. Rows left
/// out have z = 0, which is optimal exactly when they hold at v (their dual gradient is >= 0).
pub fn solve_factored(l: &[f64], n: usize, c: &[f64], rows: &[Row], z: &mut [f64], v: &mut Vec<f64>,
                      s: &mut Scratch, max_iter: u32, tol: f64) -> QpOut {
    let m = rows.len();
    let viol = |r: &Row, v: &[f64]| -> f64 {
        let mut d = 0.0;
        for (k, &col) in r.cols.iter().enumerate() { d += r.vals[k] * v[col as usize]; }
        d - r.h
    };
    // unconstrained step
    v.clear(); v.extend_from_slice(c);
    forward(l, n, v, 0);
    for x in v.iter_mut() { *x = -*x; }
    backward(l, n, v);
    let mut set: Vec<usize> = (0..m).filter(|&i| z[i] > 0.0 || viol(&rows[i], v) > 0.0).collect();
    for i in 0..m { if !set.contains(&i) { z[i] = 0.0; } }
    let mut out = QpOut { sweeps: 0, converged: true };
    if set.is_empty() { return out; }
    for _round in 0..8 {
        let o = solve_set(l, n, c, rows, &set, z, v, s, max_iter, tol);
        out.sweeps += o.sweeps;
        out.converged = o.converged;
        let before = set.len();
        for i in 0..m {
            if !set.contains(&i) && viol(&rows[i], v) > 1e-9 * (1.0 + rows[i].h.abs()) { set.push(i); }
        }
        if set.len() == before { break; }
        set.sort_unstable();
    }
    out
}

/// The box dual over the rows `set` only (the others held at z = 0).
fn solve_set(l: &[f64], n: usize, c: &[f64], all: &[Row], set: &[usize], z: &mut [f64], v: &mut Vec<f64>,
             s: &mut Scratch, max_iter: u32, tol: f64) -> QpOut {
    let m = set.len();
    let rows: Vec<&Row> = set.iter().map(|&i| &all[i]).collect();
    s.u.clear(); s.u.extend_from_slice(c);
    forward(l, n, &mut s.u, 0);
    s.w.clear(); s.w.resize(m * n, 0.0);
    for (i, row) in rows.iter().enumerate() {
        let wi = &mut s.w[i * n..(i + 1) * n];
        for (k, &col) in row.cols.iter().enumerate() { wi[col as usize] = row.vals[k]; }
        let from = row.cols.first().map(|&c| c as usize).unwrap_or(n);
        forward(l, n, wi, from);
    }
    // Q = WW', r = Wu + h (the dual's gradient at z = 0)
    let mut q = std::mem::take(&mut s.q);
    let mut r = std::mem::take(&mut s.r);
    q.clear(); q.resize(m * m, 0.0);
    r.clear(); r.resize(m, 0.0);
    let mut hi = Vec::with_capacity(m);
    for i in 0..m {
        let wi = &s.w[i * n..(i + 1) * n];
        // rows' leading zeros survive the forward solve: start each dot at the later first nonzero
        let fi = rows[i].cols.first().map(|&c| c as usize).unwrap_or(n);
        for j in 0..=i {
            let wj = &s.w[j * n..(j + 1) * n];
            let fj = rows[j].cols.first().map(|&c| c as usize).unwrap_or(n);
            let mut d = 0.0;
            for k in fi.max(fj)..n { d += wi[k] * wj[k]; }
            q[i * m + j] = d; q[j * m + i] = d;
        }
        let mut d = rows[i].h;
        for k in fi..n { d += wi[k] * s.u[k]; }
        r[i] = d;
        hi.push(rows[i].rho);
    }
    let mut zs: Vec<f64> = set.iter().map(|&i| z[i]).collect();
    let out = box_qp(&q, m, &r, &hi, &mut zs, s, max_iter, tol);
    for (k, &i) in set.iter().enumerate() { z[i] = zs[k]; }
    s.q = q; s.r = r;
    s.y.clear(); s.y.extend_from_slice(&s.u);
    for (k0, &i) in set.iter().enumerate() {
        if z[i] != 0.0 { let wi = &s.w[k0 * n..(k0 + 1) * n]; for k in 0..n { s.y[k] += z[i] * wi[k]; } }
    }
    v.clear(); v.extend(s.y.iter().map(|x| -x));
    backward(l, n, v);
    out
}
