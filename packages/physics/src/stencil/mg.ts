// Multigrid preconditioner for the face-conductance operator (f64 CPU reference; the GPU version
// mirrors its level structure). Coarse cells aggregate 2 (or 1) fine cells per axis, so every level
// stays a 7-point face operator in the same storage as the finest.
//
// Coarse face conductances, two options:
//   "galerkin": P^T A P with piecewise-constant P -- the coarse face is the sum of the fine faces it
//               covers. Exact Galerkin for this P, but twice too stiff for a smooth field, so the
//               coarse correction under-shoots by ~2x;
//   "series":   each fine "tube" from one aggregate centre to the next is a series path (half of
//               each aggregate's internal face resistance plus the crossing face's), and the tubes
//               add in parallel. For a homogeneous medium it equals rediscretisation on the coarse
//               grid; across a thin layer of water between copper it keeps the layer's resistance,
//               which arithmetic averaging of conductances would wash out.
// Smoothers: red-black point Gauss-Seidel (what a GPU runs) or red-black line Gauss-Seidel along
// one axis (lines solved exactly by the Thomas algorithm; also parallel across lines on a GPU).
//
// Advection (the energy equation): a level may carry signed advective conductances F = cp m (W/K,
// positive along +axis) per face, discretised upwind: the coefficient to the lower neighbour is
// g + max(F, 0), to the upper g + max(-F, 0), and the diagonal adds each face's outflow. Coarse F is
// the sum of the fine F crossing the coarse face (Galerkin for piecewise-constant transfers), so
// coarse levels carry the same mass flow. The operator is then non-symmetric: use it inside BiCGStab.

import type { FaceStencil } from "./faces.js";
import type { Preconditioner } from "./krylov.js";

export interface Level {
  nx: number;
  ny: number;
  nz: number;
  gx: Float64Array;
  gy: Float64Array;
  gz: Float64Array;
  /** Boundary conductance per cell: a conductance to a known value through the cell's own
   *  half-width, so coarsening puts it in series with the aggregate's internal resistance. */
  gb: Float64Array;
  /** Cell-local diagonal terms that are not conductances through the cell: advective outflow through
   *  the domain boundary, linearised sources, relaxation and penalty terms. Coarsening sums them onto
   *  the aggregate as they are. (Folding them into gb put them in series with half a cell of
   *  conduction, which all but removed a port's outflow from the coarse diagonal: coarse rows at an
   *  outlet lost diagonal dominance and the f32 GPU V-cycle diverged on an imported plate.) */
  sp?: Float64Array;
  diag: Float64Array;
  /** Signed advective conductances per face (same layout as g), W/K; absent for pure diffusion. */
  fx?: Float64Array;
  fy?: Float64Array;
  fz?: Float64Array;
  /** Periodic axes of a fine operator (coldplate/energy.ts): the conductance and advection of the wrap
   *  face are stored at both index 0 and index n along the axis (so fillDiag counts it for cells 0 and
   *  n - 1); applyEnergy and vanLeerCorrection add the link. The smoothers and coarse levels treat it as
   *  a boundary sink, which is adequate for a preconditioner. `jump`: the solution rises by this much
   *  per period along `jumpAxis` (streamwise-periodic temperature: T(x + L) = T(x) + jump). */
  periodic?: readonly [boolean, boolean, boolean];
  jumpAxis?: number;
  jump?: number;
  /** Fine-to-coarse map per axis (to the next level), absent on the coarsest. */
  mapX?: Int32Array;
  mapY?: Int32Array;
  mapZ?: Int32Array;
}

export interface MgOptions {
  coarse?: "galerkin" | "series";
  smoother?: "rbgs" | "line-x" | "line-y" | "line-z" | "line-xz" | "line-xyz";
  /** Sweeps before and after the coarse correction. */
  sweeps?: number;
  /** Stop coarsening at this many cells (solved directly). */
  coarsest?: number;
  /** Axes allowed to coarsen; default all. Each axis stops when it reaches one cell. */
  semi?: (lvl: Level, depth: number) => [boolean, boolean, boolean];
}

/**
 * Semi-coarsening by coupling strength: coarsen an axis only while its total face conductance is at
 * least `ratio` of the strongest axis's. Strongly coupled axes coarsen first, which is what lets a
 * point smoother work on high-aspect cells.
 */
export function strengthSemi(ratio = 0.25): (L: Level) => [boolean, boolean, boolean] {
  return (L) => {
    const F = [L.fx, L.fy, L.fz];
    const s = [L.gx, L.gy, L.gz].map((g, a) => {
      let t = 0;
      const f = F[a];
      for (let i = 0; i < g.length; i++) t += g[i]! + (f ? Math.abs(f[i]!) : 0);
      return t / Math.max(1, L.nx * L.ny * L.nz);
    });
    const m = Math.max(...s);
    return [s[0]! >= ratio * m, s[1]! >= ratio * m, s[2]! >= ratio * m];
  };
}

export function levelFromOperator(op: FaceStencil): Level {
  const { nx, ny, nz } = op.grid;
  return { nx, ny, nz, gx: op.gx, gy: op.gy, gz: op.gz, gb: op.gbSum, diag: op.diag, ...(op.periodic ? { periodic: op.periodic } : {}) };
}

const fxI = (L: Level, i: number, j: number, k: number) => i + (L.nx + 1) * (j + L.ny * k);
const fyI = (L: Level, i: number, j: number, k: number) => i + L.nx * (j + (L.ny + 1) * k);
const fzI = (L: Level, i: number, j: number, k: number) => i + L.nx * (j + L.ny * k);

function pairMap(n: number): [Int32Array, number] {
  const m = new Int32Array(n);
  for (let i = 0; i < n; i++) m[i] = i >> 1;
  return [m, (n + 1) >> 1];
}
function identityMap(n: number): [Int32Array, number] {
  return [Int32Array.from({ length: n }, (_, i) => i), n];
}

/** Coarsens a level; also records the maps on `f`. */
export function coarsen(f: Level, axes: [boolean, boolean, boolean], mode: "galerkin" | "series"): Level {
  const [mx, Nx] = axes[0] && f.nx > 1 ? pairMap(f.nx) : identityMap(f.nx);
  const [my, Ny] = axes[1] && f.ny > 1 ? pairMap(f.ny) : identityMap(f.ny);
  const [mz, Nz] = axes[2] && f.nz > 1 ? pairMap(f.nz) : identityMap(f.nz);
  f.mapX = mx;
  f.mapY = my;
  f.mapZ = mz;
  const C: Level = {
    nx: Nx, ny: Ny, nz: Nz,
    gx: new Float64Array((Nx + 1) * Ny * Nz), gy: new Float64Array(Nx * (Ny + 1) * Nz), gz: new Float64Array(Nx * Ny * (Nz + 1)),
    gb: new Float64Array(Nx * Ny * Nz), diag: new Float64Array(Nx * Ny * Nz),
  };
  if (f.sp) {
    const sp = (C.sp = new Float64Array(Nx * Ny * Nz));
    for (let k = 0; k < f.nz; k++)
      for (let j = 0; j < f.ny; j++)
        for (let i = 0; i < f.nx; i++) { const q = mx[i]! + Nx * (my[j]! + Ny * mz[k]!); sp[q] = sp[q]! + f.sp[i + f.nx * (j + f.ny * k)]!; }
  }
  if (f.fx) {
    C.fx = new Float64Array(C.gx.length);
    C.fy = new Float64Array(C.gy.length);
    C.fz = new Float64Array(C.gz.length);
    for (let k = 0; k < f.nz; k++)
      for (let j = 0; j < f.ny; j++)
        for (let i = 1; i < f.nx; i++) if (mx[i - 1] !== mx[i]) C.fx[mx[i]! + (Nx + 1) * (my[j]! + Ny * mz[k]!)] = C.fx[mx[i]! + (Nx + 1) * (my[j]! + Ny * mz[k]!)]! + (f.fx[fxI(f, i, j, k)]!);
    for (let k = 0; k < f.nz; k++)
      for (let j = 1; j < f.ny; j++)
        for (let i = 0; i < f.nx; i++) if (my[j - 1] !== my[j]) C.fy[mx[i]! + Nx * (my[j]! + (Ny + 1) * mz[k]!)] = C.fy[mx[i]! + Nx * (my[j]! + (Ny + 1) * mz[k]!)]! + (f.fy![fyI(f, i, j, k)]!);
    for (let k = 1; k < f.nz; k++)
      for (let j = 0; j < f.ny; j++)
        for (let i = 0; i < f.nx; i++) if (mz[k - 1] !== mz[k]) C.fz[mx[i]! + Nx * (my[j]! + Ny * mz[k]!)] = C.fz[mx[i]! + Nx * (my[j]! + Ny * mz[k]!)]! + (f.fz![fzI(f, i, j, k)]!);
  }
  // Resistance from a fine cell's aggregate centre to the aggregate's face, along one axis: half of
  // the aggregate's internal face resistance when the aggregate has two cells along it, else 0.
  const halfInternal = (g: Float64Array, idxOf: (a: number) => number, a: number, map: Int32Array, nAxis: number) => {
    if (mode === "galerkin") return 0;
    const A = map[a]!;
    const lo = a > 0 && map[a - 1] === A ? a : a + 1 < nAxis && map[a + 1] === A ? a + 1 : -1;
    if (lo < 0) return 0;
    const gi = g[idxOf(lo)]!;
    return gi > 0 ? 0.5 / gi : 0;
  };
  // x faces of the coarse grid: fine faces i where mx[i-1] != mx[i].
  for (let k = 0; k < f.nz; k++)
    for (let j = 0; j < f.ny; j++)
      for (let i = 1; i < f.nx; i++) {
        if (mx[i - 1] === mx[i]) continue;
        const g = f.gx[fxI(f, i, j, k)]!;
        if (g === 0) continue;
        const r = 1 / g + halfInternal(f.gx, (a) => fxI(f, a, j, k), i - 1, mx, f.nx) + halfInternal(f.gx, (a) => fxI(f, a, j, k), i, mx, f.nx);
        C.gx[mx[i]! + (Nx + 1) * (my[j]! + Ny * mz[k]!)] = C.gx[mx[i]! + (Nx + 1) * (my[j]! + Ny * mz[k]!)]! + (1 / r);
      }
  for (let k = 0; k < f.nz; k++)
    for (let j = 1; j < f.ny; j++)
      for (let i = 0; i < f.nx; i++) {
        if (my[j - 1] === my[j]) continue;
        const g = f.gy[fyI(f, i, j, k)]!;
        if (g === 0) continue;
        const r = 1 / g + halfInternal(f.gy, (a) => fyI(f, i, a, k), j - 1, my, f.ny) + halfInternal(f.gy, (a) => fyI(f, i, a, k), j, my, f.ny);
        C.gy[mx[i]! + Nx * (my[j]! + (Ny + 1) * mz[k]!)] = C.gy[mx[i]! + Nx * (my[j]! + (Ny + 1) * mz[k]!)]! + (1 / r);
      }
  for (let k = 1; k < f.nz; k++)
    for (let j = 0; j < f.ny; j++)
      for (let i = 0; i < f.nx; i++) {
        if (mz[k - 1] === mz[k]) continue;
        const g = f.gz[fzI(f, i, j, k)]!;
        if (g === 0) continue;
        const r = 1 / g + halfInternal(f.gz, (a) => fzI(f, i, j, a), k - 1, mz, f.nz) + halfInternal(f.gz, (a) => fzI(f, i, j, a), k, mz, f.nz);
        C.gz[mx[i]! + Nx * (my[j]! + Ny * mz[k]!)] = C.gz[mx[i]! + Nx * (my[j]! + Ny * mz[k]!)]! + (1 / r);
      }
  // Boundary conductances: in series with the path from the aggregate centre (only the axis normal
  // to the boundary matters; we do not know which, so use the largest internal half-resistance of
  // the cell -- conservative for a preconditioner -- in "series" mode).
  for (let k = 0; k < f.nz; k++)
    for (let j = 0; j < f.ny; j++)
      for (let i = 0; i < f.nx; i++) {
        const gb = f.gb[i + f.nx * (j + f.ny * k)]!;
        if (gb === 0) continue;
        let r = 1 / gb;
        if (mode === "series") {
          // Boundary faces sit on the domain's outer cells; take the normal axis from position.
          let extra = 0;
          if (i === 0 || i === f.nx - 1) extra = Math.max(extra, halfInternal(f.gx, (a) => fxI(f, a, j, k), i, mx, f.nx));
          if (j === 0 || j === f.ny - 1) extra = Math.max(extra, halfInternal(f.gy, (a) => fyI(f, i, a, k), j, my, f.ny));
          if (k === 0 || k === f.nz - 1) extra = Math.max(extra, halfInternal(f.gz, (a) => fzI(f, i, j, a), k, mz, f.nz));
          r += extra;
        }
        C.gb[mx[i]! + Nx * (my[j]! + Ny * mz[k]!)] = C.gb[mx[i]! + Nx * (my[j]! + Ny * mz[k]!)]! + (1 / r);
      }
  fillDiag(C);
  return C;
}

export function fillDiag(L: Level): void {
  const { nx, ny, nz } = L;
  L.diag.set(L.gb);
  if (L.sp) for (let c = 0; c < L.diag.length; c++) L.diag[c] = L.diag[c]! + L.sp[c]!;
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        L.diag[c] = L.diag[c]! + (L.gx[fxI(L, i, j, k)]! + L.gx[fxI(L, i + 1, j, k)]! + L.gy[fyI(L, i, j, k)]! + L.gy[fyI(L, i, j + 1, k)]! + L.gz[fzI(L, i, j, k)]! + L.gz[fzI(L, i, j, k + 1)]!);
        if (L.fx) {
          // Outflow through each face (interior faces only; boundary F is zero by construction).
          L.diag[c] = L.diag[c]! + Math.max(-L.fx[fxI(L, i, j, k)]!, 0) + Math.max(L.fx[fxI(L, i + 1, j, k)]!, 0)
            + Math.max(-L.fy![fyI(L, i, j, k)]!, 0) + Math.max(L.fy![fyI(L, i, j + 1, k)]!, 0)
            + Math.max(-L.fz![fzI(L, i, j, k)]!, 0) + Math.max(L.fz![fzI(L, i, j, k + 1)]!, 0);
        }
      }
}

/** Coefficient to the lower / upper neighbour across a face with conductance g and advection F. */
const cLo = (g: number, F: number | undefined) => g + (F !== undefined && F > 0 ? F : 0);
const cHi = (g: number, F: number | undefined) => g + (F !== undefined && F < 0 ? -F : 0);

/** sum_nb g x_nb for cell (i, j, k). */
function offsum(L: Level, x: Float64Array, i: number, j: number, k: number): number {
  const { nx, ny, nz } = L;
  const c = i + nx * (j + ny * k);
  let s = 0;
  if (!L.fx) {
    if (i > 0) s += L.gx[fxI(L, i, j, k)]! * x[c - 1]!;
    if (i < nx - 1) s += L.gx[fxI(L, i + 1, j, k)]! * x[c + 1]!;
    if (j > 0) s += L.gy[fyI(L, i, j, k)]! * x[c - nx]!;
    if (j < ny - 1) s += L.gy[fyI(L, i, j + 1, k)]! * x[c + nx]!;
    if (k > 0) s += L.gz[fzI(L, i, j, k)]! * x[c - nx * ny]!;
    if (k < nz - 1) s += L.gz[fzI(L, i, j, k + 1)]! * x[c + nx * ny]!;
    return s;
  }
  const fx = L.fx, fy = L.fy!, fz = L.fz!;
  if (i > 0) { const f = fxI(L, i, j, k); s += cLo(L.gx[f]!, fx[f]) * x[c - 1]!; }
  if (i < nx - 1) { const f = fxI(L, i + 1, j, k); s += cHi(L.gx[f]!, fx[f]) * x[c + 1]!; }
  if (j > 0) { const f = fyI(L, i, j, k); s += cLo(L.gy[f]!, fy[f]) * x[c - nx]!; }
  if (j < ny - 1) { const f = fyI(L, i, j + 1, k); s += cHi(L.gy[f]!, fy[f]) * x[c + nx]!; }
  if (k > 0) { const f = fzI(L, i, j, k); s += cLo(L.gz[f]!, fz[f]) * x[c - nx * ny]!; }
  if (k < nz - 1) { const f = fzI(L, i, j, k + 1); s += cHi(L.gz[f]!, fz[f]) * x[c + nx * ny]!; }
  return s;
}

function residualL(L: Level, x: Float64Array, b: Float64Array, r: Float64Array): void {
  const { nx, ny, nz } = L;
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        r[c] = b[c]! - L.diag[c]! * x[c]! + offsum(L, x, i, j, k);
      }
}

function rbgs(L: Level, x: Float64Array, b: Float64Array, colors: number[]): void {
  const { nx, ny, nz } = L;
  for (const color of colors)
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = (j + k + color) & 1; i < nx; i += 2) {
          const c = i + nx * (j + ny * k);
          if (L.diag[c]! > 0) x[c] = (b[c]! + offsum(L, x, i, j, k)) / L.diag[c]!;
        }
}

/** Red-black line Gauss-Seidel along `axis`: lines coloured by the parity of their other two indices. */
function lineGs(L: Level, x: Float64Array, b: Float64Array, axis: 0 | 1 | 2, colors: number[], work: Float64Array[]): void {
  const { nx, ny, nz } = L;
  const dims = [nx, ny, nz];
  const m = dims[axis]!;
  const [a2, a3] = axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1];
  const [lo, di, rhs] = work as [Float64Array, Float64Array, Float64Array];
  const up = work[5]!;
  const stride = axis === 0 ? 1 : axis === 1 ? nx : nx * ny;
  for (const color of colors)
    for (let q = 0; q < dims[a3]!; q++)
      for (let p = (q + color) & 1; p < dims[a2]!; p += 2) {
        const ijk = [0, 0, 0];
        ijk[a2] = p;
        ijk[a3] = q;
        // Assemble the tridiagonal: diag, couplings along the line, rhs with off-line neighbours.
        for (let t = 0; t < m; t++) {
          ijk[axis] = t;
          const [i, j, k] = ijk as [number, number, number];
          const c = i + nx * (j + ny * k);
          let s = b[c]! + offsum(L, x, i, j, k);
          // Remove the along-line terms (they become matrix entries).
          const [gLo, FLo] = t > 0 ? faceAlong(L, axis, i, j, k) : [0, 0];
          const [gHi, FHi] = t < m - 1 ? faceAlong(L, axis, i + (axis === 0 ? 1 : 0), j + (axis === 1 ? 1 : 0), k + (axis === 2 ? 1 : 0)) : [0, 0];
          const aLo = t > 0 ? cLo(gLo, FLo) : 0, aHi = t < m - 1 ? cHi(gHi, FHi) : 0;
          if (t > 0) s -= aLo * x[c - stride]!;
          if (t < m - 1) s -= aHi * x[c + stride]!;
          lo[t] = aLo; // coupling to t-1
          up[t] = aHi; // coupling to t+1
          di[t] = L.diag[c]!;
          rhs[t] = s;
        }
        // Thomas: rows -lo[t] x[t-1] + di[t] x[t] - up[t] x[t+1] = rhs[t].
        const cp = work[3]!, dp = work[4]!;
        cp[0] = -up[0]! / di[0]!;
        dp[0] = rhs[0]! / di[0]!;
        for (let t = 1; t < m; t++) {
          const den = di[t]! + lo[t]! * cp[t - 1]!;
          cp[t] = -up[t]! / den;
          dp[t] = (rhs[t]! + lo[t]! * dp[t - 1]!) / den;
        }
        let v = dp[m - 1]!;
        ijk[axis] = m - 1;
        x[ijk[0]! + nx * (ijk[1]! + ny * ijk[2]!)] = v;
        for (let t = m - 2; t >= 0; t--) {
          v = dp[t]! - cp[t]! * v;
          ijk[axis] = t;
          x[ijk[0]! + nx * (ijk[1]! + ny * ijk[2]!)] = v;
        }
      }
}

function faceAlong(L: Level, axis: number, i: number, j: number, k: number): [number, number] {
  if (axis === 0) { const f = fxI(L, i, j, k); return [L.gx[f]!, L.fx ? L.fx[f]! : 0]; }
  if (axis === 1) { const f = fyI(L, i, j, k); return [L.gy[f]!, L.fy ? L.fy[f]! : 0]; }
  const f = fzI(L, i, j, k);
  return [L.gz[f]!, L.fz ? L.fz[f]! : 0];
}

/** Dense LU (partial pivoting) of the coarsest level; rows of all-zero (decoupled) cells are identity. */
function denseFactor(L: Level): (b: Float64Array, x: Float64Array) => void {
  const n = L.nx * L.ny * L.nz;
  const A = new Float64Array(n * n);
  const e = new Float64Array(n), col = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    e.fill(0);
    e[c] = 1;
    residualL(L, e, new Float64Array(n), col); // col = -A e
    for (let r = 0; r < n; r++) A[r * n + c] = -col[r]!;
  }
  for (let i = 0; i < n; i++) {
    let zero = true;
    for (let j = 0; j < n; j++) if (A[i * n + j] !== 0) { zero = false; break; }
    if (zero) A[i * n + i] = 1;
  }
  const piv = new Int32Array(n);
  for (let k = 0; k < n; k++) {
    let p = k, best = Math.abs(A[k * n + k]!);
    for (let r = k + 1; r < n; r++) if (Math.abs(A[r * n + k]!) > best) { best = Math.abs(A[r * n + k]!); p = r; }
    piv[k] = p;
    if (p !== k) for (let j = 0; j < n; j++) { const t = A[k * n + j]!; A[k * n + j] = A[p * n + j]!; A[p * n + j] = t; }
    const d = A[k * n + k]! || 1e-300;
    for (let r = k + 1; r < n; r++) {
      const f = (A[r * n + k]! /= d);
      if (f !== 0) for (let j = k + 1; j < n; j++) A[r * n + j] = A[r * n + j]! - (f * A[k * n + j]!);
    }
  }
  return (b, x) => {
    x.set(b.subarray(0, n));
    for (let k = 0; k < n; k++) { const p = piv[k]!; if (p !== k) { const t = x[k]!; x[k] = x[p]!; x[p] = t; } }
    for (let i = 0; i < n; i++) { let s = x[i]!; for (let k = 0; k < i; k++) s -= A[i * n + k]! * x[k]!; x[i] = s; }
    for (let i = n - 1; i >= 0; i--) { let s = x[i]!; for (let k = i + 1; k < n; k++) s -= A[i * n + k]! * x[k]!; x[i] = s / (A[i * n + i]! || 1e-300); }
  };
}

export interface MgHierarchy {
  levels: Level[];
  precond: Preconditioner;
  /** Total cells over all levels / fine cells. */
  complexity: number;
}

export function buildMg(op: FaceStencil | Level, opts: MgOptions = {}): MgHierarchy {
  const mode = opts.coarse ?? "series";
  const coarsest = opts.coarsest ?? 512;
  const sweeps = opts.sweeps ?? 2;
  const smoother = opts.smoother ?? "rbgs";
  const levels: Level[] = ["grid" in op ? levelFromOperator(op) : op];
  for (let depth = 0; ; depth++) {
    const L = levels[levels.length - 1]!;
    const n = L.nx * L.ny * L.nz;
    if (n <= coarsest) break;
    const axes = opts.semi ? opts.semi(L, depth) : ([true, true, true] as [boolean, boolean, boolean]);
    const ax: [boolean, boolean, boolean] = [axes[0] && L.nx > 1, axes[1] && L.ny > 1, axes[2] && L.nz > 1];
    if (!ax.some(Boolean)) break;
    levels.push(coarsen(L, ax, mode));
  }
  const solveCoarse = denseFactor(levels[levels.length - 1]!);
  const maxLine = Math.max(...levels.map((L) => Math.max(L.nx, L.ny, L.nz)));
  const work = Array.from({ length: 6 }, () => new Float64Array(maxLine));
  const xs = levels.map((L) => new Float64Array(L.nx * L.ny * L.nz));
  const bs = levels.map((L) => new Float64Array(L.nx * L.ny * L.nz));
  const rs = levels.map((L) => new Float64Array(L.nx * L.ny * L.nz));

  const smooth = (L: Level, x: Float64Array, b: Float64Array, forward: boolean) => {
    const colors = forward ? [0, 1] : [1, 0];
    const lineAxes: (0 | 1 | 2)[] =
      smoother === "line-x" ? [0] : smoother === "line-y" ? [1] : smoother === "line-z" ? [2] : smoother === "line-xz" ? [0, 2] : smoother === "line-xyz" ? [0, 1, 2] : [];
    if (lineAxes.length === 0) return rbgs(L, x, b, colors);
    const order = forward ? lineAxes : [...lineAxes].reverse();
    for (const a of order) lineGs(L, x, b, a, colors, work);
  };

  const vcycle = (l: number) => {
    const L = levels[l]!, x = xs[l]!, b = bs[l]!;
    if (l === levels.length - 1) return solveCoarse(b, x);
    x.fill(0);
    for (let s = 0; s < sweeps; s++) smooth(L, x, b, true);
    const r = rs[l]!;
    residualL(L, x, b, r);
    const C = levels[l + 1]!;
    const bc = bs[l + 1]!;
    bc.fill(0);
    const { nx, ny, nz } = L;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) bc[L.mapX![i]! + C.nx * (L.mapY![j]! + C.ny * L.mapZ![k]!)] = bc[L.mapX![i]! + C.nx * (L.mapY![j]! + C.ny * L.mapZ![k]!)]! + (r[i + nx * (j + ny * k)]!);
    vcycle(l + 1);
    const xc = xs[l + 1]!;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) x[i + nx * (j + ny * k)] = x[i + nx * (j + ny * k)]! + (xc[L.mapX![i]! + C.nx * (L.mapY![j]! + C.ny * L.mapZ![k]!)]!);
    for (let s = 0; s < sweeps; s++) smooth(L, x, b, false);
  };

  const n0 = levels[0]!.nx * levels[0]!.ny * levels[0]!.nz;
  return {
    levels,
    complexity: levels.reduce((s, L) => s + L.nx * L.ny * L.nz, 0) / n0,
    precond: (r, z) => {
      bs[0]!.set(r);
      vcycle(0);
      z.set(xs[0]!);
    },
  };
}
