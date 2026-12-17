// f64 CPU Krylov solvers for 7-point face operators: conjugate gradients (SPD; preconditioned by a
// symmetric Gauss-Seidel sweep or any SPD preconditioner, e.g. multigrid) and BiCGStab (non-symmetric,
// right-preconditioned, for advective operators). These are the references the GPU path is checked
// against; convergence is judged on the true f64 residual, ||b - A x||_2 <= tol ||b||_2.

import { applyFaces, type FaceStencil } from "./faces.js";

export type Preconditioner = (r: Float64Array, z: Float64Array) => void;

export interface SolveResult {
  iterations: number;
  /** Final ||b - A x|| / ||b||, recomputed from scratch. */
  relResidual: number;
  converged: boolean;
}

/** One forward then one backward Gauss-Seidel sweep for A z = r from z = 0: SPD for SPD A. */
export function sgsPreconditioner(op: FaceStencil): Preconditioner {
  const { nx, ny, nz } = op.grid;
  const nxy = nx * ny;
  const sweep = (r: Float64Array, z: Float64Array, forward: boolean) => {
    const n = nx * ny * nz;
    for (let s = 0; s < n; s++) {
      const c = forward ? s : n - 1 - s;
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / nxy);
      let acc = r[c]!;
      const fx = (nx + 1) * (j + ny * k);
      if (i > 0) acc += op.gx[fx + i]! * z[c - 1]!;
      if (i < nx - 1) acc += op.gx[fx + i + 1]! * z[c + 1]!;
      const fy = i + nx * (j + (ny + 1) * k);
      if (j > 0) acc += op.gy[fy]! * z[c - nx]!;
      if (j < ny - 1) acc += op.gy[fy + nx]! * z[c + nx]!;
      if (k > 0) acc += op.gz[c]! * z[c - nxy]!;
      if (k < nz - 1) acc += op.gz[c + nxy]! * z[c + nxy]!;
      z[c] = acc / op.diag[c]!;
    }
  };
  return (r, z) => {
    z.fill(0);
    sweep(r, z, true);
    sweep(r, z, false);
  };
}

export function pcg(
  op: FaceStencil,
  b: Float64Array,
  x: Float64Array,
  opts: { tol?: number; maxIter?: number; precond?: Preconditioner } = {},
): SolveResult {
  const n = b.length;
  const tol = opts.tol ?? 1e-12;
  const maxIter = opts.maxIter ?? 10_000;
  const M = opts.precond ?? sgsPreconditioner(op);
  const r = new Float64Array(n), z = new Float64Array(n), d = new Float64Array(n), q = new Float64Array(n);
  const dot = (a: Float64Array, c: Float64Array) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += a[i]! * c[i]!;
    return s;
  };
  const bnorm = Math.sqrt(dot(b, b)) || 1;
  let it = 0;
  let rel = Infinity;
  // Best iterate so far: past the round-off floor, CG (with an inexact preconditioner) can break down
  // and diverge; the result is then the best x seen, not the last one.
  let bestRel = Infinity;
  const xBest = new Float64Array(n);
  // Restart from the true residual if the recursive one claims convergence the true one does not.
  for (let restart = 0; restart < 4 && it < maxIter; restart++) {
    applyFaces(op, x, q);
    for (let i = 0; i < n; i++) r[i] = b[i]! - q[i]!;
    rel = Math.sqrt(dot(r, r)) / bnorm;
    if (rel <= tol) break;
    it = cgLoop(it);
  }
  // The true final residual (the loop above only measures it at each restart); fall back to the best
  // iterate if the last is worse.
  applyFaces(op, x, q);
  for (let i = 0; i < n; i++) r[i] = b[i]! - q[i]!;
  rel = Math.sqrt(dot(r, r)) / bnorm;
  if (!(rel <= bestRel) && bestRel < Infinity) {
    x.set(xBest);
    applyFaces(op, x, q);
    for (let i = 0; i < n; i++) r[i] = b[i]! - q[i]!;
    rel = Math.sqrt(dot(r, r)) / bnorm;
  }
  return { iterations: it, relResidual: rel, converged: rel <= tol };

  function cgLoop(it0: number): number {
  let it = it0;
  M(r, z);
  d.set(z);
  let rz = dot(r, z);
  let rel = Math.sqrt(dot(r, r)) / bnorm;
  while (rel > tol && it < maxIter) {
    applyFaces(op, d, q);
    const dq = dot(d, q);
    // Breakdown: a right side at round-off (an already-conservative field) leaves d.q = 0 or not
    // positive, and alpha = 0/0 would turn x into NaN. Stop with the current x.
    if (!(dq > 0) || !(rz > 0)) break;
    const alpha = rz / dq;
    for (let i = 0; i < n; i++) {
      x[i] = x[i]! + (alpha * d[i]!);
      r[i] = r[i]! - (alpha * q[i]!);
    }
    it++;
    // Residual replacement every 50 iterations keeps the recursive residual honest.
    if (it % 50 === 0) {
      applyFaces(op, x, q);
      for (let i = 0; i < n; i++) r[i] = b[i]! - q[i]!;
    }
    rel = Math.sqrt(dot(r, r)) / bnorm;
    if (rel <= tol) break;
    if (rel < 0.5 * bestRel) { bestRel = rel; xBest.set(x); }
    else if (rel > 1e3 * bestRel || !Number.isFinite(rel)) break; // diverging: stop, keep the best
    M(r, z);
    const rzNew = dot(r, z);
    const beta = rzNew / rz;
    rz = rzNew;
    for (let i = 0; i < n; i++) d[i] = z[i]! + beta * d[i]!;
  }
  return it;
  }
}

/** BiCGStab with a right preconditioner; true-residual check at the end. */
export function bicgstab(
  apply: (x: Float64Array, y: Float64Array) => void,
  b: Float64Array,
  x: Float64Array,
  M: Preconditioner,
  tol: number,
  maxIter = 500,
  /** Also stop once the residual has dropped by this factor from its initial value. */
  reduction = 0,
): { iterations: number; rel: number } {
  const n = b.length;
  const r = new Float64Array(n), r0 = new Float64Array(n), p = new Float64Array(n), v = new Float64Array(n);
  const s = new Float64Array(n), t = new Float64Array(n), ph = new Float64Array(n), sh = new Float64Array(n);
  const dot = (a: Float64Array, c: Float64Array) => { let q = 0; for (let i = 0; i < n; i++) q += a[i]! * c[i]!; return q; };
  const bn = Math.sqrt(dot(b, b)) || 1;
  apply(x, r);
  for (let i = 0; i < n; i++) r[i] = b[i]! - r[i]!;
  r0.set(r);
  let rho = 1, alpha = 1, omega = 1;
  let it = 0;
  let rel = Math.sqrt(dot(r, r)) / bn;
  const target = Math.max(tol, reduction * rel);
  while (rel > target && it < maxIter) {
    const rhoN = dot(r0, r);
    if (rhoN === 0) break;
    const beta = (rhoN / rho) * (alpha / omega);
    rho = rhoN;
    for (let i = 0; i < n; i++) p[i] = r[i]! + beta * (p[i]! - omega * v[i]!);
    M(p, ph);
    apply(ph, v);
    alpha = rho / dot(r0, v);
    for (let i = 0; i < n; i++) s[i] = r[i]! - alpha * v[i]!;
    M(s, sh);
    apply(sh, t);
    const tt = dot(t, t);
    omega = tt > 0 ? dot(t, s) / tt : 0;
    for (let i = 0; i < n; i++) {
      x[i] = x[i]! + (alpha * ph[i]! + omega * sh[i]!);
      r[i] = s[i]! - omega * t[i]!;
    }
    it++;
    if (it % 25 === 0) {
      apply(x, t);
      for (let i = 0; i < n; i++) r[i] = b[i]! - t[i]!;
    }
    rel = Math.sqrt(dot(r, r)) / bn;
    if (omega === 0) break;
  }
  apply(x, t);
  for (let i = 0; i < n; i++) r[i] = b[i]! - t[i]!;
  return { iterations: it, rel: Math.sqrt(dot(r, r)) / bn };
}
