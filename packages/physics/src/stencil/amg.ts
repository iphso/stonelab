// Aggregation algebraic multigrid for the symmetric face-conductance operator (the flow's pressure
// correction): f64 CPU. Geometric pairwise coarsening (mg.ts) merges cells across thin fins and
// channel walls, so on a cold plate its coarse levels describe the geometry badly and MG-PCG needs
// 150-230 iterations for the f64 projection (40% of a solve). Aggregation follows the matrix instead.
//
// Method (Notay 2010, "An aggregation-based algebraic multigrid method", ETNA 37; Notay & Vassilevski
// 2008 for the K-cycle):
//   - pairwise aggregation by strongest negative coupling, applied twice per level (aggregates of up
//     to 4 cells), strong = -a_ij >= 0.25 max_k(-a_ik);
//   - piecewise-constant prolongation, Galerkin coarse matrices P^T A P;
//   - K-cycle: on each coarse level two flexible-CG steps preconditioned by the next level, which
//     recovers the convergence that the plain V-cycle loses with unsmoothed aggregation;
//   - symmetric Gauss-Seidel smoothing (one forward sweep before, one backward after);
//   - a dense Cholesky solve below `coarsest` unknowns.
// Rows without off-diagonal entries (solid cells inside the fluid box: identity rows) are solved by
// their diagonal and kept out of the hierarchy.
// The cycle is nonlinear (the inner CG steps), so the outer iteration is flexible CG (`fcg`).

import { periodicLinks, type FaceStencil } from "./faces.js";
import type { SolveResult } from "./krylov.js";

interface Csr { n: number; ptr: Int32Array; col: Int32Array; val: Float64Array; diag: Float64Array }

interface AmgLevel { A: Csr; agg?: Int32Array; nc?: number }

export interface AmgHierarchy {
  levels: AmgLevel[];
  /** Apply one K-cycle to r (residual, in operator storage), z = approximate A^-1 r. */
  precond: (r: Float64Array, z: Float64Array) => void;
  /** Operator complexity: total nonzeros over the finest level's. */
  complexity: number;
}

/** CSR of the face operator over the rows that have neighbours; `map` gives operator index -> row. */
function toCsr(op: FaceStencil): { A: Csr; rows: Int32Array; map: Int32Array } {
  const { nx, ny, nz } = op.grid;
  const n = nx * ny * nz;
  const nb = (c: number, out: number[], g: number[]) => {
    out.length = 0; g.length = 0;
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    const fx = (ii: number) => ii + (nx + 1) * (j + ny * k), fy = (jj: number) => i + nx * (jj + (ny + 1) * k), fz = (kk: number) => i + nx * (j + ny * kk);
    if (i > 0 && op.gx[fx(i)]! > 0) { out.push(c - 1); g.push(op.gx[fx(i)]!); }
    if (i < nx - 1 && op.gx[fx(i + 1)]! > 0) { out.push(c + 1); g.push(op.gx[fx(i + 1)]!); }
    if (j > 0 && op.gy[fy(j)]! > 0) { out.push(c - nx); g.push(op.gy[fy(j)]!); }
    if (j < ny - 1 && op.gy[fy(j + 1)]! > 0) { out.push(c + nx); g.push(op.gy[fy(j + 1)]!); }
    if (k > 0 && op.gz[fz(k)]! > 0) { out.push(c - nx * ny); g.push(op.gz[fz(k)]!); }
    if (k < nz - 1 && op.gz[fz(k + 1)]! > 0) { out.push(c + nx * ny); g.push(op.gz[fz(k + 1)]!); }
    const wr = wrap.get(c);
    if (wr) for (let q = 0; q < wr.length; q += 2) { out.push(wr[q]!); g.push(wr[q + 1]!); }
  };
  // Periodic wrap links (faces.ts periodicLinks), per cell: [neighbour, conductance, ...].
  const wrap = new Map<number, number[]>();
  periodicLinks(op, (P, N, v) => {
    if (P === N) return;
    (wrap.get(P) ?? wrap.set(P, []).get(P)!).push(N, v);
    (wrap.get(N) ?? wrap.set(N, []).get(N)!).push(P, v);
  });
  const map = new Int32Array(n).fill(-1);
  const rowsL: number[] = [];
  const o: number[] = [], g: number[] = [];
  for (let c = 0; c < n; c++) { nb(c, o, g); if (o.length) { map[c] = rowsL.length; rowsL.push(c); } }
  const m = rowsL.length, ptr = new Int32Array(m + 1), col: number[] = [], val: number[] = [], diag = new Float64Array(m);
  for (let r = 0; r < m; r++) {
    const c = rowsL[r]!;
    nb(c, o, g);
    diag[r] = op.diag[c]!;
    for (let q = 0; q < o.length; q++) { col.push(map[o[q]!]!); val.push(-g[q]!); }
    ptr[r + 1] = col.length;
  }
  return { A: { n: m, ptr, col: Int32Array.from(col), val: Float64Array.from(val), diag }, rows: Int32Array.from(rowsL), map };
}

/** One pass of pairwise aggregation; returns aggregate per row and the count. */
function pairwise(A: Csr, beta: number): [Int32Array, number] {
  const agg = new Int32Array(A.n).fill(-1);
  let nc = 0;
  for (let i = 0; i < A.n; i++) {
    if (agg[i]! >= 0) continue;
    let mx = 0;
    for (let q = A.ptr[i]!; q < A.ptr[i + 1]!; q++) mx = Math.max(mx, -A.val[q]!);
    let best = -1, bv = 0;
    for (let q = A.ptr[i]!; q < A.ptr[i + 1]!; q++) {
      const j = A.col[q]!, v = -A.val[q]!;
      if (j !== i && agg[j]! < 0 && v >= beta * mx && v > bv) { bv = v; best = j; }
    }
    if (best < 0) continue; // left for the second sweep
    agg[i] = nc; agg[best] = nc; nc++;
  }
  // Rows with no free strong neighbour pair with their strongest free neighbour of any strength, or
  // join the aggregate of their strongest neighbour (singletons stall the coarsening on anisotropic
  // grids: 56k -> 9k cells and stuck on the cold plate).
  for (let i = 0; i < A.n; i++) {
    if (agg[i]! >= 0) continue;
    let best = -1, bv = 0, join = -1, jv = 0;
    for (let q = A.ptr[i]!; q < A.ptr[i + 1]!; q++) {
      const j = A.col[q]!, v = -A.val[q]!;
      if (j === i) continue;
      if (agg[j]! < 0 && v > bv) { bv = v; best = j; }
      if (agg[j]! >= 0 && v > jv) { jv = v; join = j; }
    }
    if (best >= 0) { agg[i] = nc; agg[best] = nc; nc++; }
    else if (join >= 0 && jv >= beta * bv) agg[i] = agg[join]!;
    else agg[i] = nc++;
  }
  return [agg, nc];
}

/** Galerkin coarse matrix for piecewise-constant aggregation. */
function galerkin(A: Csr, agg: Int32Array, nc: number): Csr {
  const diag = new Float64Array(nc);
  const rowsets: Map<number, number>[] = Array.from({ length: nc }, () => new Map());
  for (let i = 0; i < A.n; i++) {
    const I = agg[i]!;
    diag[I] = diag[I]! + A.diag[i]!;
    for (let q = A.ptr[i]!; q < A.ptr[i + 1]!; q++) {
      const J = agg[A.col[q]!]!;
      if (J === I) diag[I] = diag[I]! + A.val[q]!;
      else rowsets[I]!.set(J, (rowsets[I]!.get(J) ?? 0) + A.val[q]!);
    }
  }
  const ptr = new Int32Array(nc + 1);
  for (let I = 0; I < nc; I++) ptr[I + 1] = ptr[I]! + rowsets[I]!.size;
  const col = new Int32Array(ptr[nc]!), val = new Float64Array(ptr[nc]!);
  for (let I = 0; I < nc; I++) { let q = ptr[I]!; for (const [J, v] of rowsets[I]!) { col[q] = J; val[q++] = v; } }
  return { n: nc, ptr, col, val, diag };
}

const spmv = (A: Csr, x: Float64Array, y: Float64Array) => {
  for (let i = 0; i < A.n; i++) { let s = A.diag[i]! * x[i]!; for (let q = A.ptr[i]!; q < A.ptr[i + 1]!; q++) s += A.val[q]! * x[A.col[q]!]!; y[i] = s; }
};
const dot = (a: Float64Array, b: Float64Array, n: number) => { let s = 0; for (let i = 0; i < n; i++) s += a[i]! * b[i]!; return s; };

function gsSweep(A: Csr, x: Float64Array, b: Float64Array, forward: boolean) {
  for (let t = 0; t < A.n; t++) {
    const i = forward ? t : A.n - 1 - t;
    let s = b[i]!;
    for (let q = A.ptr[i]!; q < A.ptr[i + 1]!; q++) s -= A.val[q]! * x[A.col[q]!]!;
    x[i] = s / A.diag[i]!;
  }
}

function cholesky(A: Csr): (b: Float64Array, x: Float64Array) => void {
  const n = A.n, L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) { L[i * n + i] = A.diag[i]!; for (let q = A.ptr[i]!; q < A.ptr[i + 1]!; q++) L[i * n + A.col[q]!] = L[i * n + A.col[q]!]! + A.val[q]!; }
  for (let j = 0; j < n; j++) {
    let d = L[j * n + j]!;
    for (let k = 0; k < j; k++) d -= L[j * n + k]! ** 2;
    // A singular coarsest matrix (a closed domain) is regularised by its own scale.
    d = Math.sqrt(Math.max(d, 1e-14 * Math.abs(L[j * n + j]!) + 1e-300));
    L[j * n + j] = d;
    for (let i = j + 1; i < n; i++) { let s = L[i * n + j]!; for (let k = 0; k < j; k++) s -= L[i * n + k]! * L[j * n + k]!; L[i * n + j] = s / d; }
  }
  return (b, x) => {
    for (let i = 0; i < n; i++) { let s = b[i]!; for (let k = 0; k < i; k++) s -= L[i * n + k]! * x[k]!; x[i] = s / L[i * n + i]!; }
    for (let i = n - 1; i >= 0; i--) { let s = x[i]!; for (let k = i + 1; k < n; k++) s -= L[k * n + i]! * x[k]!; x[i] = s / L[i * n + i]!; }
  };
}

export function buildAmg(op: FaceStencil, opts: { beta?: number; coarsest?: number; maxLevels?: number } = {}): AmgHierarchy {
  const beta = opts.beta ?? 0.25, coarsest = opts.coarsest ?? 400;
  const { A: A0, rows, map } = toCsr(op);
  const levels: AmgLevel[] = [{ A: A0 }];
  while (levels.length < (opts.maxLevels ?? 20)) {
    const L = levels[levels.length - 1]!;
    if (L.A.n <= coarsest) break;
    const [a1, n1] = pairwise(L.A, beta);
    const A1 = galerkin(L.A, a1, n1);
    const [a2, n2] = pairwise(A1, beta);
    if (n2 > 0.9 * L.A.n) break; // no longer coarsening
    const agg = new Int32Array(L.A.n);
    for (let i = 0; i < L.A.n; i++) agg[i] = a2[a1[i]!]!;
    L.agg = agg; L.nc = n2;
    levels.push({ A: galerkin(L.A, agg, n2) });
  }
  const last = levels[levels.length - 1]!.A;
  const direct = last.n <= 1500 ? cholesky(last) : null;
  const nnz = (A: Csr) => A.n + A.ptr[A.n]!;
  const complexity = levels.reduce((s, L) => s + nnz(L.A), 0) / nnz(A0);
  // Work vectors per level.
  const W = levels.map((L) => ({ x: new Float64Array(L.A.n), r: new Float64Array(L.A.n), t: new Float64Array(L.A.n) }));
  const Wc = levels.map((L) => ({ v: new Float64Array(L.A.n), w: new Float64Array(L.A.n), v2: new Float64Array(L.A.n), w2: new Float64Array(L.A.n), rt: new Float64Array(L.A.n), e: new Float64Array(L.A.n) }));

  /** x = cycle_l(b) (x is overwritten). */
  const cycle = (l: number, b: Float64Array, x: Float64Array): void => {
    const L = levels[l]!, A = L.A;
    if (l === levels.length - 1) {
      if (direct) { direct(b, x); return; }
      x.fill(0); for (let s = 0; s < 20; s++) { gsSweep(A, x, b, true); gsSweep(A, x, b, false); }
      return;
    }
    const w = W[l]!;
    x.fill(0);
    gsSweep(A, x, b, true);
    spmv(A, x, w.t);
    for (let i = 0; i < A.n; i++) w.r[i] = b[i]! - w.t[i]!;
    const C = levels[l + 1]!.A, c = Wc[l + 1]!, agg = L.agg!;
    const rc = W[l + 1]!.r;
    rc.fill(0);
    for (let i = 0; i < A.n; i++) rc[agg[i]!] = rc[agg[i]!]! + w.r[i]!;
    const ec = c.e;
    if (l + 1 === levels.length - 1) cycle(l + 1, rc, ec);
    else {
      // K-cycle: two flexible-CG steps on the coarse system.
      const n = C.n;
      cycle(l + 1, rc, c.v);
      spmv(C, c.v, c.w);
      const rho1 = dot(c.v, rc, n), a1 = dot(c.v, c.w, n);
      const t = rho1 / a1;
      for (let i = 0; i < n; i++) c.rt[i] = rc[i]! - t * c.w[i]!;
      if (Math.sqrt(dot(c.rt, c.rt, n)) <= 0.25 * Math.sqrt(dot(rc, rc, n))) { for (let i = 0; i < n; i++) ec[i] = t * c.v[i]!; }
      else {
        // The next level's cycle overwrites its own work vectors, so keep v, w, rt here.
        const v = Float64Array.from(c.v), wv = Float64Array.from(c.w), rt = Float64Array.from(c.rt);
        cycle(l + 1, rt, c.v2);
        spmv(C, c.v2, c.w2);
        const gam = dot(c.v2, wv, n), bet = dot(c.v2, c.w2, n), a2 = bet - (gam * gam) / a1, rho2 = dot(c.v2, rt, n);
        const k1 = rho1 / a1 - (gam * rho2) / (a1 * a2), k2 = rho2 / a2;
        for (let i = 0; i < n; i++) ec[i] = k1 * v[i]! + k2 * c.v2[i]!;
      }
    }
    for (let i = 0; i < A.n; i++) x[i] = x[i]! + ec[agg[i]!]!;
    gsSweep(A, x, b, false);
  };

  const rIn = new Float64Array(A0.n), zIn = new Float64Array(A0.n);
  const precond = (r: Float64Array, z: Float64Array) => {
    for (let q = 0; q < rows.length; q++) rIn[q] = r[rows[q]!]!;
    cycle(0, rIn, zIn);
    for (let c = 0; c < z.length; c++) { const q = map[c]!; z[c] = q >= 0 ? zIn[q]! : r[c]! / op.diag[c]!; }
  };
  return { levels, precond, complexity };
}

/** Flexible CG (one-term recurrence, FCG(1)): for a nonlinear preconditioner such as the K-cycle.
 *  Same interface and stopping rule as krylov.ts pcg: relative residual ||r|| / ||b||. */
export function fcg(op: FaceStencil, apply: (x: Float64Array, y: Float64Array) => void, b: Float64Array, x: Float64Array,
  opts: { tol: number; maxIter: number; precond: (r: Float64Array, z: Float64Array) => void }): SolveResult {
  const n = b.length;
  const r = new Float64Array(n), z = new Float64Array(n), p = new Float64Array(n), q = new Float64Array(n);
  apply(x, q);
  for (let i = 0; i < n; i++) r[i] = b[i]! - q[i]!;
  const bn = Math.sqrt(dot(b, b, n)) || 1;
  let rn = Math.sqrt(dot(r, r, n)), it = 0, pq = 0;
  let first = true;
  void op;
  for (; it < opts.maxIter && rn > opts.tol * bn; it++) {
    opts.precond(r, z);
    if (first) { p.set(z); first = false; }
    else {
      // beta = -(z . q_prev) / (p_prev . q_prev): q holds A p_prev.
      const beta = -dot(z, q, n) / pq;
      for (let i = 0; i < n; i++) p[i] = z[i]! + beta * p[i]!;
    }
    apply(p, q);
    pq = dot(p, q, n);
    if (!(pq > 0)) break; // breakdown: the caller falls back
    const alpha = dot(p, r, n) / pq;
    for (let i = 0; i < n; i++) { x[i] = x[i]! + alpha * p[i]!; r[i] = r[i]! - alpha * q[i]!; }
    rn = Math.sqrt(dot(r, r, n));
  }
  // The true residual, recomputed (as krylov.ts pcg reports it).
  apply(x, q);
  let e = 0;
  for (let i = 0; i < n; i++) e += (b[i]! - q[i]!) ** 2;
  const rel = Math.sqrt(e) / bn;
  return { iterations: it, relResidual: rel, converged: rel <= opts.tol * 1.01 };
}
