// Thermally fully developed heat transfer in a duct with an MHD velocity profile (laminar,
// no buoyancy; the velocity comes from duct.ts, so the MHD modification enters entirely
// through u(x, y): flattened core, Hartmann layers, side-layer jets).
//
// Energy per unit length with a constant axial bulk gradient (all heat that enters is
// carried off axially):  k lap T = rho cp u dTb/dz - q'''.  Nondimensional, lengths by a:
//   lap theta = (u/umean) S - s(x, y),   S = (int s dA + int g dl) / A,
// with g the flux into the fluid on each wall (k dtheta/dn_in = g). theta is reported
// relative to the mixed-mean (bulk) value. Units: theta = (T - Tb) k / (q0 a) for whatever
// flux scale q0 the caller uses for g and s a / q0 (channel.ts does the dimensional bookkeeping).
//
// Two modes:
//   "H1":   all four walls isothermal around the perimeter (axially uniform heat input,
//           peripherally uniform wall temperature), no volumetric heating -> Nu.
//   "flux": prescribed flux on each wall (0 = adiabatic) and optional volumetric heating
//           -> wall-temperature excess over bulk, per-wall Nu.

import { GridSolver, type Layout } from "../ehd/linsolve.js";
import { SparseBuilder } from "../ehd/sparse.js";
import { cvWidths, type DuctSolution } from "./duct.js";

export type WallName = "bottom" | "top" | "left" | "right";   // y = -1, y = +1, x = -lambda, x = +lambda

export interface HeatOptions {
  mode: "H1" | "flux";
  /** flux mode: flux into the fluid on each wall (nondimensional, see header). Missing = adiabatic. */
  wallFlux?: Partial<Record<WallName, number>>;
  /** flux mode: volumetric heating s(x, y) (nondimensional, x, y by a). */
  volumetric?: (x: number, y: number) => number;
}

export interface WallStats { mean: number; max: number; flux: number; nu: number }

export interface HeatSolution {
  /** theta - theta_bulk at the duct solution's nodes, row-major like DuctSolution.u. */
  theta: Float64Array;
  /** Hydraulic diameter (by a): 4A/P. */
  Dh: number;
  /** H1: Nu = h Dh / k with h = mean wall flux / (Tw - Tb). flux mode: NaN. */
  Nu: number;
  /** Per wall: mean and max theta - theta_b, applied flux, and Nu_w = g Dh / (mean theta_w - theta_b). */
  walls: Record<WallName, WallStats>;
  /** Max of theta - theta_b anywhere (hot spot over bulk). */
  maxTheta: number;
  ms: number;
}

export function solveHeat(d: DuctSolution, o: HeatOptions): HeatSolution {
  const t0 = performance.now();
  const xs = d.x, ys = d.y, NX = xs.length, NY = ys.length, N = NX * NY;
  const wx = cvWidths(xs), wy = cvWidths(ys);
  const lambda = d.lambda, area = 4 * lambda, perim = 4 * (1 + lambda), Dh = 4 * area / perim;
  const g: Record<WallName, number> = { bottom: 0, top: 0, left: 0, right: 0, ...(o.mode === "flux" ? o.wallFlux : {}) };
  const s = new Float64Array(N);
  let srcTot = 0;
  if (o.mode === "flux" && o.volumetric) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const v = o.volumetric(xs[i]!, ys[j]!);
    s[j * NX + i] = v; srcTot += v * wx[i]! * wy[j]!;
  }
  const S = o.mode === "H1" ? 1 : (srcTot + 2 * lambda * (g.bottom + g.top) + 2 * (g.left + g.right)) / area;
  if (o.mode === "flux" && !(Math.abs(S) > 0)) throw new Error("solveHeat: no net heat input");

  const A = new SparseBuilder(N, 6 * N);
  const rhs = new Float64Array(N);
  const cellI = new Int32Array(N), cellJ = new Int32Array(N);
  const pin = Math.floor(NY / 2) * NX + Math.floor(NX / 2);   // flux mode: theta fixed here (pure Neumann)
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const p = j * NX + i;
    cellI[p] = i; cellJ[p] = j;
    const onL = i === 0, onR = i === NX - 1, onB = j === 0, onT = j === NY - 1;
    if ((o.mode === "H1" && (onL || onR || onB || onT)) || (o.mode === "flux" && p === pin)) { A.add(p, p, 1); continue; }
    let dg = 0;
    const link = (q: number, cf: number) => { A.add(p, q, cf); dg += cf; };
    if (!onL) link(p - 1, wy[j]! / (xs[i]! - xs[i - 1]!));
    if (!onR) link(p + 1, wy[j]! / (xs[i + 1]! - xs[i]!));
    if (!onB) link(p - NX, wx[i]! / (ys[j]! - ys[j - 1]!));
    if (!onT) link(p + NX, wx[i]! / (ys[j + 1]! - ys[j]!));
    A.add(p, p, -dg);
    // int lap theta = int (u/umean S - s) - (wall flux in)
    let r = (d.u[p]! / d.umean * S - s[p]!) * wx[i]! * wy[j]!;
    if (onL) r -= g.left * wy[j]!;
    if (onR) r -= g.right * wy[j]!;
    if (onB) r -= g.bottom * wx[i]!;
    if (onT) r -= g.top * wx[i]!;
    rhs[p] = r;
  }
  const layout: Layout = { cellI, cellJ, ni: NX, nj: NY, periodicJ: false };
  const th = new GridSolver(layout).solve(A.toCSC(), rhs);
  // bulk (mixed-mean) temperature
  let num = 0, den = 0;
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const p = j * NX + i, w = d.u[p]! * wx[i]! * wy[j]!; num += w * th[p]!; den += w; }
  const tb = num / den;
  let maxTheta = -Infinity;
  for (let p = 0; p < N; p++) { th[p] = th[p]! - tb; maxTheta = Math.max(maxTheta, th[p]!); }

  const wallStats = (idx: (k: number) => number, len: number, w: Float64Array, flux: number): WallStats => {
    let m = 0, mx = -Infinity, L = 0;
    for (let k = 0; k < len; k++) { const v = th[idx(k)]!; m += v * w[k]!; L += w[k]!; mx = Math.max(mx, v); }
    m /= L;
    return { mean: m, max: mx, flux, nu: flux !== 0 ? flux * Dh / m : NaN };
  };
  const walls: Record<WallName, WallStats> = {
    bottom: wallStats((k) => k, NX, wx, g.bottom),
    top: wallStats((k) => (NY - 1) * NX + k, NX, wx, g.top),
    left: wallStats((k) => k * NX, NY, wy, g.left),
    right: wallStats((k) => k * NX + NX - 1, NY, wy, g.right),
  };
  // H1: walls at 0 (before the bulk shift), mean wall flux = A S / P
  const Nu = o.mode === "H1" ? (area * S / perim) * Dh / walls.bottom.mean : NaN;
  return { theta: th, Dh, Nu, walls, maxTheta, ms: performance.now() - t0 };
}
