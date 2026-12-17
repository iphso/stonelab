// Fully developed, inertialess MHD flow in a rectangular duct with thin conducting walls
// (arbitrary conductance ratio per wall) in a transverse field: the 2-D cross-section
// problem for axial velocity u and induced axial field b (nondimensional form in
// analytic.ts). Vertex-centred finite volumes on a tensor grid graded into the Hartmann
// (1/Ha) and side (Ha^-1/2) layers; the thin-wall condition c db/dn + b = 0 enters as a
// Robin flux on the boundary half-cells. One sparse direct solve (the EHD tier's
// multifrontal LU, ../ehd/linsolve.ts).
//
// Matching wall pairs are exploited: same c on both side walls -> only x >= 0 is solved (u, b
// even in x); same c on both Hartmann walls -> only y >= 0 (u even, b odd in y). The result
// is mirrored to the full section.

import { GridSolver, type Layout } from "../ehd/linsolve.js";
import { SparseBuilder } from "../ehd/sparse.js";
import { clusterAtEnd, clusterBothEnds } from "./grid.js";

export interface DuctGridOptions {
  /** Cells per half-width along B. Default 64 when the Hartmann walls match (half solved),
   * 48 otherwise (the whole width, 96 cells, is solved). */
  ny?: number;
  /** Cells per half-width across B. Default 64 when the side walls match, 48 otherwise. */
  nx?: number;
  /** First cell at a Hartmann wall = (1/Ha) / this. Default 8. */
  hartmannRes?: number;
  /** First cell at a side wall = Ha^-1/2 / this. Default 20. */
  sideRes?: number;
}

export interface DuctProblem {
  /** Hartmann number, B a sqrt(sigma/mu), a = half-width along B. */
  Ha: number;
  /** Aspect ratio lambda = b/a (half-width across B over half-width along B). */
  lambda: number;
  /** Wall conductance ratio of the Hartmann walls (perpendicular to B), c = sigma_w t_w/(sigma a):
   * one value for both, or [y = -1 wall, y = +1 wall]. 0 insulating, Infinity perfectly conducting. */
  cHartmann: number | [number, number];
  /** Same for the side walls (parallel to B), also referred to a (NOT b): [x = -lambda, x = +lambda]. */
  cSide: number | [number, number];
  grid?: DuctGridOptions;
  /** Solve the full section even when wall pairs match (checks; up to 4x the unknowns). */
  fullDomain?: boolean;
}

export interface DuctSolution {
  Ha: number;
  lambda: number;
  /** Node coordinates of the full cross-section (nondimensional, by a). */
  x: Float64Array;
  y: Float64Array;
  /** u* and b* at nodes, row-major [j * x.length + i] (j along y = along B). */
  u: Float64Array;
  b: Float64Array;
  /** Mean of u* (= U mu / (G a^2)). */
  umean: number;
  /** Max of u-star, and u-star at the duct centre. */
  umax: number;
  ucentre: number;
  /** k_p = G / (sigma U B^2) = 1/(Ha^2 umean); NaN at Ha = 0. */
  kp: number;
  /** Poiseuille-type friction number G a^2 / (mu U) = 1/umean (finite at Ha = 0). */
  frictionNumber: number;
  /** Fraction of the flow rate carried within one side-layer thickness (Ha^-1/2, min 0.1) of the side walls. */
  sideLayerFlowFraction: number;
  unknowns: number;
  ms: number;
}

type Edge = { kind: "wall"; c: number } | { kind: "sym" };

const pair = (v: number | [number, number]): [number, number] => (Array.isArray(v) ? v : [v, v]);

/** Solve the 2-D cross-section problem. */
export function solveDuct(p: DuctProblem): DuctSolution {
  const t0 = performance.now();
  const { Ha, lambda } = p;
  if (!(Ha >= 0) || !(lambda > 0)) throw new Error("solveDuct: need Ha >= 0, lambda > 0");
  const [cB, cT] = pair(p.cHartmann), [cL, cR] = pair(p.cSide);
  for (const c of [cB, cT, cL, cR]) if (!(c >= 0)) throw new Error("solveDuct: wall conductance must be >= 0");
  const g = p.grid ?? {};
  const symX = cL === cR && !p.fullDomain, symY = cB === cT && !p.fullDomain;
  // ~0.05 % on k_p either way (validation.json gridConvergence); the unsymmetric axes get fewer
  // cells per half so a fully unsymmetric section stays ~0.3 s on the TS path (~0.1 s on wasm)
  const ny = g.ny ?? (symY ? 64 : 48), nx = g.nx ?? (symX ? 64 : 48);
  const dH = Ha > 0 ? 1 / Ha : Infinity, dS = Ha > 0 ? 1 / Math.sqrt(Ha) : Infinity;
  const h0y = Math.min(dH / (g.hartmannRes ?? 8), 0.5 / ny), h0x = Math.min(dS / (g.sideRes ?? 20), 0.5 * lambda / nx);
  // u is even and b even in x when the side walls match; u even and b odd in y when the
  // Hartmann walls match: solve only the x >= 0 and/or y >= 0 part
  const xs = symX ? clusterAtEnd(lambda, nx, h0x) : clusterBothEnds(lambda, 2 * nx, h0x);
  const ys = symY ? clusterAtEnd(1, ny, h0y) : clusterBothEnds(1, 2 * ny, h0y);
  const left: Edge = symX ? { kind: "sym" } : { kind: "wall", c: cL }, right: Edge = { kind: "wall", c: cR };
  const bottom: Edge = symY ? { kind: "sym" } : { kind: "wall", c: cB }, top: Edge = { kind: "wall", c: cT };
  const { u, b } = assembleAndSolve(Ha, xs, ys, left, right, bottom, top);

  // mean over the solved domain (the CV areas tile it exactly)
  const NX = xs.length, NY = ys.length;
  const wx = cvWidths(xs), wy = cvWidths(ys);
  let q = 0, area = 0, qSide = 0;
  const dSide = Math.min(Math.max(dS, 0), 0.1 * lambda);
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const w = wx[i]! * wy[j]!, v = u[j * NX + i]!;
    q += v * w; area += w;
    if (lambda - Math.abs(xs[i]!) <= Math.max(dSide, 1e-12)) qSide += v * w;
  }
  const umean = q / area;

  // full-section output
  const X = symX ? mirror(xs) : xs, Y = symY ? mirror(ys) : ys;
  const NXf = X.length, NYf = Y.length;
  const Uf = new Float64Array(NXf * NYf), Bf = new Float64Array(NXf * NYf);
  for (let J = 0; J < NYf; J++) for (let I = 0; I < NXf; I++) {
    const i = symX ? Math.abs(I - (NX - 1)) : I, j = symY ? Math.abs(J - (NY - 1)) : J;
    Uf[J * NXf + I] = u[j * NX + i]!;
    Bf[J * NXf + I] = (symY && J < NY - 1 ? -1 : 1) * b[j * NX + i]!;
  }
  let umax = 0;
  for (const v of Uf) umax = Math.max(umax, v);
  const ic = Math.floor(X.length / 2), jc = Math.floor(Y.length / 2);
  return {
    Ha, lambda, x: X, y: Y, u: Uf, b: Bf, umean, umax, ucentre: Uf[jc * X.length + ic]!,
    kp: Ha > 0 ? 1 / (Ha * Ha * umean) : NaN, frictionNumber: 1 / umean,
    sideLayerFlowFraction: qSide / q,
    unknowns: 2 * NX * NY, ms: performance.now() - t0,
  };
}

function mirror(h: Float64Array): Float64Array {
  const n = h.length, out = new Float64Array(2 * n - 1);
  for (let i = 0; i < n; i++) { out[n - 1 + i] = h[i]!; out[n - 1 - i] = -h[i]!; }
  return out;
}

/** Control-volume widths of a vertex-centred 1-D grid (half cells at the ends). */
export function cvWidths(x: Float64Array): Float64Array {
  const n = x.length, w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 * ((i < n - 1 ? x[i + 1]! : x[i]!) - (i > 0 ? x[i - 1]! : x[i]!));
  return w;
}

function assembleAndSolve(Ha: number, xs: Float64Array, ys: Float64Array, left: Edge, right: Edge, bottom: Edge, top: Edge):
  { u: Float64Array; b: Float64Array } {
  const NX = xs.length, NY = ys.length, N = NX * NY;
  const wx = cvWidths(xs), wy = cvWidths(ys);
  const A = new SparseBuilder(2 * N, 14 * 2 * N);
  const rhs = new Float64Array(2 * N);
  const cellI = new Int32Array(2 * N), cellJ = new Int32Array(2 * N);
  const isWall = (e: Edge) => e.kind === "wall";
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const p = j * NX + i, ru = 2 * p, rb = 2 * p + 1;
    cellI[ru] = cellI[rb] = i; cellJ[ru] = cellJ[rb] = j;
    const onL = i === 0, onR = i === NX - 1, onB = j === 0, onT = j === NY - 1;
    const wallNode = (onL && isWall(left)) || (onR && isWall(right)) || (onB && isWall(bottom)) || (onT && isWall(top));
    // neighbours: [index, coefficient (face length / distance)]
    const nb: [number, number][] = [];
    if (!onL) nb.push([p - 1, wy[j]! / (xs[i]! - xs[i - 1]!)]);
    if (!onR) nb.push([p + 1, wy[j]! / (xs[i + 1]! - xs[i]!)]);
    if (!onB) nb.push([p - NX, wx[i]! / (ys[j]! - ys[j - 1]!)]);
    if (!onT) nb.push([p + NX, wx[i]! / (ys[j + 1]! - ys[j]!)]);
    // Ha * integral of d/dy over the CV = Ha * wx * (face_N - face_S), face = mean of the two nodes
    // (node value at a domain edge)
    const haTerm = (row: number, off: 0 | 1) => {
      const k = Ha * wx[i]!;
      if (!onT) { A.add(row, 2 * (p + NX) + off, 0.5 * k); A.add(row, 2 * p + off, 0.5 * k); } else A.add(row, 2 * p + off, k);
      if (!onB) { A.add(row, 2 * (p - NX) + off, -0.5 * k); A.add(row, 2 * p + off, -0.5 * k); } else A.add(row, 2 * p + off, -k);
    };
    // u row
    if (wallNode) A.add(ru, ru, 1);
    else {
      let d = 0;
      for (const [q, cf] of nb) { A.add(ru, 2 * q, cf); d += cf; }
      A.add(ru, ru, -d);
      haTerm(ru, 1);
      rhs[ru] = -wx[i]! * wy[j]!;
    }
    // b row
    const dirichletB = (onB && bottom.kind === "sym") || (onT && top.kind === "sym") ||
      [[onL, left], [onR, right], [onB, bottom], [onT, top]].some(([on, e]) => on && (e as Edge).kind === "wall" && (e as { c: number }).c === 0);
    if (dirichletB) A.add(rb, rb, 1);
    else {
      let d = 0;
      for (const [q, cf] of nb) { A.add(rb, 2 * q + 1, cf); d += cf; }
      // Robin: integral of db/dn over a wall face = -(b/c) * face length
      const robin = (on: boolean, e: Edge, len: number) => { if (on && e.kind === "wall" && e.c !== Infinity) d += len / e.c; };
      robin(onL, left, wy[j]!); robin(onR, right, wy[j]!); robin(onB, bottom, wx[i]!); robin(onT, top, wx[i]!);
      A.add(rb, rb, -d);
      haTerm(rb, 0);
    }
  }
  const layout: Layout = { cellI, cellJ, ni: NX, nj: NY, periodicJ: false };
  const sol = new GridSolver(layout).solve(A.toCSC(), rhs);
  const u = new Float64Array(N), b = new Float64Array(N);
  for (let p = 0; p < N; p++) { u[p] = sol[2 * p]!; b[p] = sol[2 * p + 1]!; }
  return { u, b };
}
