/** A plain-TypeScript mirror of GridPoissonSolver's algorithm (poisson.ts): the same
 * operator, the same multigrid hierarchy and V-cycle, the same preconditioned CG. It exists
 * to unit-test the *method* -- convergence rates, symmetry, the sealed-domain handling --
 * without a GPU; test/gpu checks the WGSL against it on a real GPU (npm run test:gpu).
 *
 * Problem: A x = b on a cell-centred nx*ny*nz grid, where for every unknown cell c
 *   (A x)_c = sum over its 6 faces f of beta_f * (x_c - [neighbour unknown] * x_nb).
 * beta_f = 0 closes a face (solid wall); a face to a non-unknown neighbour acts as a
 * Dirichlet boundary at 0. beta is packed MAC-style: u faces ((nx+1)*ny*nz), then v, then w. */

export type Dims = readonly [number, number, number];
/** Per-axis periodicity (see GridPoissonOptions.periodic). */
export type Periodic = readonly [boolean, boolean, boolean];

export interface Level {
  dims: Dims;
  flags: Uint8Array; // 1 = unknown
  beta: Float32Array; // packed faces
  /** Periodic axes: neighbour indices wrap, and the face layout keeps its n + 1 faces per line
   * with face n the same face as face 0 (face n's own coefficient is never read). */
  periodic?: Periodic;
}

/** c wrapped into [0, n) along the periodic axes (unchanged elsewhere). */
function wrap(d: Dims, p: Periodic | undefined, c: [number, number, number]): [number, number, number] {
  if (!p) return c;
  return [0, 1, 2].map((a) => (p[a] ? ((c[a]! % d[a]!) + d[a]!) % d[a]! : c[a]!)) as [number, number, number];
}

export function faceCounts(d: Dims): [number, number, number] {
  return [(d[0] + 1) * d[1] * d[2], d[0] * (d[1] + 1) * d[2], d[0] * d[1] * (d[2] + 1)];
}

export function faceIndex(d: Dims, axis: number, i: number, j: number, k: number): number {
  const [nu, nv] = faceCounts(d);
  const fd: [number, number, number] = [d[0], d[1], d[2]];
  fd[axis]! += 1;
  const off = axis === 0 ? 0 : axis === 1 ? nu : nu + nv;
  return off + i + fd[0] * (j + fd[1] * k);
}

const cellIndex = (d: Dims, i: number, j: number, k: number) => i + d[0] * (j + d[1] * k);

/** Coarse dims for the next level down. */
export function coarsen(d: Dims): Dims {
  return [Math.ceil(d[0] / 2), Math.ceil(d[1] / 2), Math.ceil(d[2] / 2)];
}

/** Level dims, finest first: halve until the grid is small (max side <= 4) or 8 levels. A
 * periodic axis must stay even to coarsen (an odd period can't pair its cells across the wrap),
 * so the hierarchy stops at the first level with an odd periodic side. */
export function levelDims(d: Dims, periodic?: Periodic): Dims[] {
  const out: Dims[] = [d];
  while (out.length < 8) {
    const last = out[out.length - 1]!;
    if (Math.max(...last) <= 4 || Math.min(...last) < 2) break;
    if (periodic && last.some((n, a) => periodic[a] && n % 2 !== 0)) break;
    out.push(coarsen(last));
  }
  return out;
}

function forCells(d: Dims, fn: (i: number, j: number, k: number) => void): void {
  for (let k = 0; k < d[2]; k++) for (let j = 0; j < d[1]; j++) for (let i = 0; i < d[0]; i++) fn(i, j, k);
}

const NEIGHBOURS: readonly [number, number, number, number, number][] = [
  // [axis, di, dj, dk, face offset along axis (0 = lower face, 1 = upper face)]
  [0, -1, 0, 0, 0],
  [0, 1, 0, 0, 1],
  [1, 0, -1, 0, 0],
  [1, 0, 1, 0, 1],
  [2, 0, 0, -1, 0],
  [2, 0, 0, 1, 1],
];

/** Index of the face (axis, i, j, k), wrapped along the level's periodic axes. */
function faceAt(level: Level, axis: number, i: number, j: number, k: number): number {
  const [a, b, c] = wrap(level.dims, level.periodic, [i, j, k]);
  return faceIndex(level.dims, axis, a, b, c);
}

export function applyA(level: Level, x: ArrayLike<number>, out: Float32Array | Float64Array): void {
  const d = level.dims;
  const p = level.periodic;
  forCells(d, (i, j, k) => {
    const c = cellIndex(d, i, j, k);
    if (!level.flags[c]) {
      out[c] = 0;
      return;
    }
    let sum = 0;
    for (const [axis, di, dj, dk, up] of NEIGHBOURS) {
      const f = faceAt(level, axis, axis === 0 ? i + up : i, axis === 1 ? j + up : j, axis === 2 ? k + up : k);
      const b = level.beta[f]!;
      if (b === 0) continue;
      const [ni, nj, nk] = wrap(d, p, [i + di, j + dj, k + dk]);
      const inside = ni >= 0 && nj >= 0 && nk >= 0 && ni < d[0] && nj < d[1] && nk < d[2];
      const nb = inside && level.flags[cellIndex(d, ni, nj, nk)] ? x[cellIndex(d, ni, nj, nk)]! : 0;
      sum += b * (x[c]! - nb);
    }
    out[c] = sum;
  });
}

export function inverseDiagonal(level: Level): Float32Array {
  const d = level.dims;
  const out = new Float32Array(d[0] * d[1] * d[2]);
  forCells(d, (i, j, k) => {
    const c = cellIndex(d, i, j, k);
    if (!level.flags[c]) return;
    let diag = 0;
    for (const [axis, , , , up] of NEIGHBOURS) {
      diag += level.beta[faceAt(level, axis, axis === 0 ? i + up : i, axis === 1 ? j + up : j, axis === 2 ? k + up : k)]!;
    }
    out[c] = diag > 0 ? 1 / diag : 0;
  });
  return out;
}

/** Coarse level from a fine one: a coarse cell is unknown if any child is; a coarse face's
 * coefficient is the mean of the (up to) four fine faces tiling it -- rediscretization in the
 * dx^2-scaled form the operator uses (see restrict's factor of 1/2). */
export function coarsenLevel(fine: Level): Level {
  const fd = fine.dims;
  const cd = coarsen(fd);
  const flags = new Uint8Array(cd[0] * cd[1] * cd[2]);
  forCells(cd, (I, J, K) => {
    let any = 0;
    for (let n = 0; n < 8; n++) {
      const i = 2 * I + (n & 1);
      const j = 2 * J + ((n >> 1) & 1);
      const k = 2 * K + ((n >> 2) & 1);
      if (i < fd[0] && j < fd[1] && k < fd[2] && fine.flags[cellIndex(fd, i, j, k)]) any = 1;
    }
    flags[cellIndex(cd, I, J, K)] = any;
  });
  const [cu, cv, cw] = faceCounts(cd);
  const beta = new Float32Array(cu + cv + cw);
  for (let axis = 0; axis < 3; axis++) {
    const fdims: [number, number, number] = [cd[0], cd[1], cd[2]];
    fdims[axis]! += 1;
    forCells(fdims, (I, J, K) => {
      const C = [I, J, K];
      let sum = 0;
      for (let n = 0; n < 4; n++) {
        const f = [0, 0, 0];
        f[axis] = 2 * C[axis]!;
        const others = [0, 1, 2].filter((a) => a !== axis);
        f[others[0]!] = 2 * C[others[0]!]! + (n & 1);
        f[others[1]!] = 2 * C[others[1]!]! + ((n >> 1) & 1);
        const ffd: [number, number, number] = [fd[0], fd[1], fd[2]];
        ffd[axis]! += 1;
        if (f[0]! < ffd[0] && f[1]! < ffd[1] && f[2]! < ffd[2]) sum += fine.beta[faceAt(fine, axis, f[0]!, f[1]!, f[2]!)]!;
      }
      beta[faceIndex(cd, axis, I, J, K)] = sum / 4;
    });
  }
  return fine.periodic ? { dims: cd, flags, beta, periodic: fine.periodic } : { dims: cd, flags, beta };
}

/** Damped-Jacobi weight: 6/7, the optimal smoothing weight for the 7-point Laplacian (2/3 is
 * the 1D one). On Tide's real free-surface solves (CPU experiments, then the GPU) it cut
 * the iterations to r.z 1e-6 by 20-25% -- dam break 8-9 -> 6-7, glugging 9 -> 7 -- at no
 * cost per iteration. 0.9 is no better, 0.95 worse, and 1 (undamped) far worse. */
export const SMOOTH_OMEGA = 6 / 7;
/** Damped-Jacobi sweeps on the coarsest level. Even, so the GPU's ping-pong leaves the
 * coarsest result in the level's output buffer. The coarsest grid is a few dozen cells: 4
 * sweeps preconditioned Tide's real solves as well as 16 (same residual after 20 CG
 * iterations), 4% faster per solve. */
export const COARSEST_SWEEPS = 4;

/** Red-black Gauss-Seidel sweeps before and after the coarse correction (the "rbgs" smoother). */
export const RBGS_SWEEPS = 2;

/** One in-place Gauss-Seidel sweep over the cells with (i + j + k) % 2 === color. */
function sweepColor(level: Level, invDiag: Float32Array, b: Float32Array, x: Float32Array, color: number): void {
  const ax = new Float32Array(x.length);
  applyA(level, x, ax);
  forCells(level.dims, (i, j, k) => {
    const c = cellIndex(level.dims, i, j, k);
    if (level.flags[c] && (i + j + k) % 2 === color) x[c]! += invDiag[c]! * (b[c]! - ax[c]!);
  });
}

/** The "rbgs" V-cycle: (R B)^sweeps from zero, coarse correction, (B R)^sweeps. Levels with at
 * most `tailCells` cells (never level 0) use the damped-Jacobi cycle, as on the GPU. */
export function vCycleRbgs(levels: Level[], invDiags: Float32Array[], b: Float32Array, options: { sweeps?: number; tailCells?: number } = {}, l = 0): Float32Array {
  const level = levels[l]!;
  const invDiag = invDiags[l]!;
  if (l > 0 && b.length <= (options.tailCells ?? 1024)) return vCycle(levels, invDiags, b, l);
  const x = new Float32Array(b.length);
  const sweeps = options.sweeps ?? RBGS_SWEEPS;
  const pre = (n: number) => {
    for (let s = 0; s < n; s++) for (const color of [0, 1]) sweepColor(level, invDiag, b, x, color);
  };
  const post = (n: number) => {
    for (let s = 0; s < n; s++) for (const color of [1, 0]) sweepColor(level, invDiag, b, x, color);
  };
  if (l === levels.length - 1) {
    pre(COARSEST_SWEEPS);
    post(COARSEST_SWEEPS);
    return x;
  }
  pre(sweeps);
  const ax = new Float32Array(b.length);
  applyA(level, x, ax);
  const cd = levels[l + 1]!.dims;
  const bc = new Float32Array(cd[0] * cd[1] * cd[2]);
  forCells(level.dims, (i, j, k) => {
    const c = cellIndex(level.dims, i, j, k);
    if (level.flags[c]) bc[cellIndex(cd, i >> 1, j >> 1, k >> 1)]! += 0.5 * (b[c]! - ax[c]!);
  });
  const xc = vCycleRbgs(levels, invDiags, bc, options, l + 1);
  forCells(level.dims, (i, j, k) => {
    const c = cellIndex(level.dims, i, j, k);
    if (level.flags[c]) x[c]! += xc[cellIndex(cd, i >> 1, j >> 1, k >> 1)]!;
  });
  post(sweeps);
  return x;
}

function smooth(level: Level, invDiag: Float32Array, b: Float32Array, xIn: Float32Array | null, xOut: Float32Array): void {
  const n = xOut.length;
  const ax = new Float32Array(n);
  if (xIn) applyA(level, xIn, ax);
  for (let c = 0; c < n; c++) {
    xOut[c] = level.flags[c] ? (xIn ? xIn[c]! : 0) + SMOOTH_OMEGA * invDiag[c]! * (b[c]! - ax[c]!) : 0;
  }
}

/** One symmetric V-cycle, z ~ A^-1 r: pre = 2 damped-Jacobi sweeps from zero, residual,
 * restrict (b_c = 1/2 * sum of child residuals), recurse, prolong (piecewise constant, added),
 * post = 2 sweeps; the coarsest level does COARSEST_SWEEPS sweeps from zero. Symmetric by
 * construction (Jacobi is self-adjoint, restriction is 1/2 prolongation^T), so it's a valid
 * CG preconditioner. */
export function vCycle(levels: Level[], invDiags: Float32Array[], r: Float32Array, l: number = 0): Float32Array {
  const level = levels[l]!;
  const invDiag = invDiags[l]!;
  const n = r.length;
  let xa = new Float32Array(n);
  let xb = new Float32Array(n);
  if (l === levels.length - 1) {
    smooth(level, invDiag, r, null, xa);
    for (let s = 1; s < COARSEST_SWEEPS; s++) {
      smooth(level, invDiag, r, xa, xb);
      [xa, xb] = [xb, xa];
    }
    return xa;
  }
  smooth(level, invDiag, r, null, xa);
  smooth(level, invDiag, r, xa, xb);
  const ax = new Float32Array(n);
  applyA(level, xb, ax);
  const res = new Float32Array(n);
  for (let c = 0; c < n; c++) res[c] = level.flags[c] ? r[c]! - ax[c]! : 0;
  const fd = level.dims;
  const coarse = levels[l + 1]!;
  const cd = coarse.dims;
  const bc = new Float32Array(cd[0] * cd[1] * cd[2]);
  forCells(fd, (i, j, k) => {
    const c = cellIndex(fd, i, j, k);
    if (level.flags[c]) bc[cellIndex(cd, i >> 1, j >> 1, k >> 1)]! += 0.5 * res[c]!;
  });
  const xc = vCycle(levels, invDiags, bc, l + 1);
  forCells(fd, (i, j, k) => {
    const c = cellIndex(fd, i, j, k);
    if (level.flags[c]) xb[c]! += xc[cellIndex(cd, i >> 1, j >> 1, k >> 1)]!;
  });
  smooth(level, invDiag, r, xb, xa);
  smooth(level, invDiag, r, xa, xb);
  return xb;
}

export interface SolveResult {
  x: Float32Array;
  iterations: number;
  /** ||b - A x|| / ||b|| at exit. */
  relativeResidual: number;
}

const dot = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s;
};

/** Preconditioned CG, with the same conventions as the GPU solver: sealed (singular) systems
 * get their right-hand side's mean over unknowns removed first; the solve stops once r.z has
 * dropped by `relativeRz`. */
export function solveReference(
  fine: Level,
  b: Float32Array,
  options: { preconditioner: "multigrid" | "jacobi"; maxIterations: number; relativeRz?: number; singular?: boolean; smoother?: "jacobi" | "rbgs" },
): SolveResult {
  const n = b.length;
  const levels = [fine];
  if (options.preconditioner === "multigrid") {
    for (const _ of levelDims(fine.dims, fine.periodic).slice(1)) levels.push(coarsenLevel(levels[levels.length - 1]!));
  }
  const invDiags = levels.map(inverseDiagonal);
  const rhs = Float32Array.from(b, (v, c) => (fine.flags[c] ? v : 0));
  if (options.singular) {
    let sum = 0;
    let count = 0;
    for (let c = 0; c < n; c++) if (fine.flags[c]) (sum += rhs[c]!), count++;
    for (let c = 0; c < n; c++) if (fine.flags[c]) rhs[c]! -= sum / count;
  }
  const precondition = (r: Float32Array) =>
    options.preconditioner === "multigrid" ? (options.smoother === "rbgs" ? vCycleRbgs : vCycle)(levels, invDiags, r) : Float32Array.from(r, (v, c) => v * invDiags[0]![c]!);
  const x = new Float32Array(n);
  const r = Float32Array.from(rhs);
  let z = precondition(r);
  const d = Float32Array.from(z);
  let rz = dot(r, z);
  const rz0 = rz;
  const q = new Float32Array(n);
  const bNorm = Math.sqrt(dot(rhs, rhs)) || 1;
  let it = 0;
  for (; it < options.maxIterations; it++) {
    if (rz <= (options.relativeRz ?? 1e-10) * rz0) break;
    applyA(fine, d, q);
    const alpha = rz / dot(d, q);
    for (let c = 0; c < n; c++) {
      x[c]! += alpha * d[c]!;
      r[c]! -= alpha * q[c]!;
    }
    z = precondition(r);
    const rzNew = dot(r, z);
    const beta = rzNew / rz;
    rz = rzNew;
    for (let c = 0; c < n; c++) d[c] = z[c]! + beta * d[c]!;
  }
  const ax = new Float32Array(n);
  applyA(fine, x, ax);
  let res = 0;
  for (let c = 0; c < n; c++) if (fine.flags[c]) res += (rhs[c]! - ax[c]!) ** 2;
  return { x, iterations: it, relativeResidual: Math.sqrt(res) / bNorm };
}

/** ||b - A x|| / ||b|| over the unknowns, accumulated in double precision -- the true
 * residual of a float32 GPU solution. `singular`: b's mean over the unknowns is removed first,
 * as the solver does (x itself may carry any constant; A ignores it on a sealed domain). */
export function relativeResidual(level: Level, b: ArrayLike<number>, x: ArrayLike<number>, singular = false): number {
  const n = b.length;
  let mean = 0;
  if (singular) {
    let count = 0;
    for (let c = 0; c < n; c++) if (level.flags[c]) (mean += b[c]!), count++;
    mean /= Math.max(count, 1);
  }
  const ax = new Float64Array(n);
  applyA(level, x, ax);
  let res = 0;
  let norm = 0;
  for (let c = 0; c < n; c++) {
    if (!level.flags[c]) continue;
    const bc = b[c]! - mean;
    res += (bc - ax[c]!) ** 2;
    norm += bc * bc;
  }
  return Math.sqrt(res) / (Math.sqrt(norm) || 1);
}

/** Deterministic pseudo-random numbers in [0, 1) (mulberry32). */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * A synthetic test problem shaped like a fluid pressure solve: a box with every outer face
 * closed (or an open, Dirichlet top), an optional solid slab across the middle with a round
 * hole (the glugging geometry), and a spherical "bubble" of density `airDensity` in liquid of
 * density 1 (beta = 1/rho per face).
 */
export function syntheticProblem(d: Dims, options: { airDensity?: number; slab?: boolean; open?: boolean } = {}): Level {
  const airDensity = options.airDensity ?? 1;
  const [nu, nv, nw] = faceCounts(d);
  const beta = new Float32Array(nu + nv + nw);
  const flags = new Uint8Array(d[0] * d[1] * d[2]).fill(1);
  const solid = (i: number, j: number, k: number) =>
    options.slab === true && j === Math.floor(d[1] / 2) && (i - d[0] / 2) ** 2 + (k - d[2] / 2) ** 2 > (d[0] / 5) ** 2;
  const rho = (x: number, y: number, z: number) =>
    (x - d[0] * 0.5) ** 2 + (y - d[1] * 0.3) ** 2 + (z - d[2] * 0.5) ** 2 < (d[0] * 0.25) ** 2 ? airDensity : 1;
  forCells(d, (i, j, k) => {
    if (solid(i, j, k)) flags[cellIndex(d, i, j, k)] = 0;
  });
  for (let axis = 0; axis < 3; axis++) {
    const fd: [number, number, number] = [d[0], d[1], d[2]];
    fd[axis]! += 1;
    for (let k = 0; k < fd[2]; k++)
      for (let j = 0; j < fd[1]; j++)
        for (let i = 0; i < fd[0]; i++) {
          const c = [i, j, k];
          const m = [i, j, k];
          m[axis]! -= 1;
          const inside = (p: number[]) => p.every((v, a) => v >= 0 && v < d[a]!);
          const top = options.open === true && axis === 1 && j === d[1];
          const closed = (!inside(c) && !top) || !inside(m) || (inside(c) && solid(c[0]!, c[1]!, c[2]!)) || solid(m[0]!, m[1]!, m[2]!);
          const fc = [i + (axis === 0 ? 0 : 0.5), j + (axis === 1 ? 0 : 0.5), k + (axis === 2 ? 0 : 0.5)];
          beta[faceIndex(d, axis, i, j, k)] = closed ? 0 : 1 / rho(fc[0]!, fc[1]!, fc[2]!);
        }
  }
  return { dims: d, flags, beta };
}

/** A random right-hand side on the unknowns (zero elsewhere). */
export function randomRhs(level: Level, seed: number): Float32Array {
  const rand = seededRandom(seed);
  return Float32Array.from(level.flags, (f) => (f ? rand() - 0.5 : 0));
}

/**
 * A periodic test problem: a periodic pipe -- cells inside a circle of `radius` cells about the
 * x-y centre, periodic along z, closed elsewhere (the pressure solve of a periodic-pipe flow) --
 * or, with radius 0, a box periodic along every axis. beta = `beta` (per axis) on every face
 * between two unknowns, 0 on the rest. Every such system is singular (no Dirichlet face).
 */
export function periodicProblem(d: Dims, options: { radius?: number; beta?: readonly [number, number, number] } = {}): Level {
  const radius = options.radius ?? 0;
  const periodic: Periodic = radius > 0 ? [false, false, true] : [true, true, true];
  const bAxis = options.beta ?? [1, 1, 1];
  const flags = new Uint8Array(d[0] * d[1] * d[2]);
  forCells(d, (i, j, k) => {
    const inside = radius <= 0 || (i + 0.5 - d[0] / 2) ** 2 + (j + 0.5 - d[1] / 2) ** 2 < radius * radius;
    flags[cellIndex(d, i, j, k)] = inside ? 1 : 0;
  });
  const [nu, nv, nw] = faceCounts(d);
  const beta = new Float32Array(nu + nv + nw);
  for (let axis = 0; axis < 3; axis++) {
    const fd: [number, number, number] = [d[0], d[1], d[2]];
    fd[axis]! += 1;
    forCells(fd, (i, j, k) => {
      const hi = wrap(d, periodic, [i, j, k]);
      const lo = wrap(d, periodic, [axis === 0 ? i - 1 : i, axis === 1 ? j - 1 : j, axis === 2 ? k - 1 : k]);
      const ok = (c: [number, number, number]) => c.every((v, a) => v >= 0 && v < d[a]!) && flags[cellIndex(d, c[0], c[1], c[2])] === 1;
      // Face n of a periodic axis is face 0 (never read); give it the same value anyway.
      beta[faceIndex(d, axis, i, j, k)] = ok(hi) && ok(lo) ? bAxis[axis]! : 0;
    });
  }
  return { dims: d, flags, beta, periodic };
}
