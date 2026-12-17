// Dispersed gas in a liquid flow: drift-flux transport of the gas volume fraction on the RANS
// grid, and the buoyancy that drives the liquid (gas-stirred ladles, gas-evolving electrodes).
//
//   gas:      steady  div(alpha (v + u_s e_z)) - div(D grad alpha) = s
//             v the liquid velocity on the RANS faces, u_s the bubbles' rise velocity relative to
//             the liquid (constant), D = nu_t / sigma + D0 (turbulent dispersion of the bubbles),
//             s the gas made or injected per unit volume (m^3 gas / m^3 / s, at local pressure).
//             Upwind finite volumes on the cells; walls pass nothing; the top edge, if it is a
//             free surface, passes alpha u_s out (the gas leaves; the liquid does not).
//   liquid:   Boussinesq mixture: body acceleration g alpha / (1 - alpha) upward on the liquid,
//             fed to solveRans as `force`. Coupled by Picard iteration with under-relaxed alpha.
//
// This is the "homogeneous plume" model of gas-stirred vessels (Sahai & Guthrie; Johansen &
// Boysan) on the same axisymmetric grid. Not modelled: bubble-induced turbulence, lift and
// wall-lubrication forces, bubble size distributions, compressibility of the gas with depth.

import { GridSolver, type Layout } from "../ehd/linsolve";
import { SparseBuilder } from "../ehd/sparse";
import { solveRans, type AxiGrid, type RansOptions, type RansResult } from "./rans";

export interface DriftOptions {
  /** Bubble rise velocity relative to the liquid, m/s. */
  slip: number;
  /** Turbulent Schmidt number of the bubbles (dispersion nu_t / sigma). */
  sigma: number;
  /** Floor dispersion, m^2/s. */
  D0: number;
  /** Gas leaves through the grid's top edge. */
  topOpen: boolean;
  /** Void fraction cap (numerical guard against gas trapped under a horizontal surface). */
  alphaMax: number;
  /** Bubble diameter, m: adds Sato's bubble-induced dispersion C_b alpha d_b u_s (C_b = 0.6,
   * Sato & Sekoguchi 1975) to the turbulent one. 0 = off. Uses the previous alpha (Picard). */
  dBubble: number;
  /** Previous void fraction, for the bubble-induced term. */
  alphaPrev?: Float64Array;
}
export const DRIFT_DEFAULTS: DriftOptions = { slip: 0.25, sigma: 1, D0: 1e-6, topOpen: true, alphaMax: 0.7, dBubble: 0 };

/** Gas volume fraction per cell (NaN outside the fluid) for a given liquid flow and gas source
 * (m^3/s of gas per cell, index j * nr + i). Also the gas leaving through the top, m^3/s. */
export function gasFraction(flow: Pick<RansResult, "grid" | "u" | "w" | "nut">, source: Float64Array, opts: Partial<DriftOptions> = {}): { alpha: Float64Array; outflow: number } {
  const o = { ...DRIFT_DEFAULTS, ...opts };
  const g = flow.grid, { nr, nz, h, fluid } = g;
  const cells: number[] = [];
  for (let c = 0; c < nr * nz; c++) if (fluid[c]) cells.push(c);
  const idx = new Int32Array(nr * nz).fill(-1);
  cells.forEach((c, a) => { idx[c] = a; });
  const R = (i: number) => g.r0 + (i + 0.5) * h, rA = (i: number) => 2 * Math.PI * (g.r0 + i * h) * h, zA = (i: number) => 2 * Math.PI * R(i) * h;
  const isF = (i: number, j: number) => i >= 0 && i < nr && j >= 0 && j < nz && fluid[j * nr + i] === 1;
  const B = new SparseBuilder(cells.length, 8 * cells.length), rhs = new Float64Array(cells.length);
  const diag = new Float64Array(cells.length);
  const Dc = (c: number) => (Number.isFinite(flow.nut[c]!) ? flow.nut[c]! : 0) / o.sigma + o.D0
    + (o.dBubble > 0 && o.alphaPrev && Number.isFinite(o.alphaPrev[c]!) ? 0.6 * o.alphaPrev[c]! * o.dBubble * o.slip : 0);
  // face between cell A (low side) and B (high side) with outward-from-A volumetric flux F
  const face = (a: number, b: number, F: number, D: number) => {
    // A: + max(F,0) alpha_A - max(-F,0) alpha_B + D (alpha_A - alpha_B)
    diag[a] += Math.max(F, 0) + D; B.add(a, b, -(Math.max(-F, 0) + D));
    diag[b] += Math.max(-F, 0) + D; B.add(b, a, -(Math.max(F, 0) + D));
  };
  let topA = 0;
  for (const c of cells) {
    const i = c % nr, j = (c / nr) | 0, a = idx[c]!;
    rhs[a] += source[c]!;
    if (isF(i + 1, j)) {
      const F = flow.u[j * (nr + 1) + i + 1]! * rA(i + 1), D = 0.5 * (Dc(c) + Dc(c + 1)) * rA(i + 1) / h;
      face(a, idx[c + 1]!, F, D);
    }
    if (isF(i, j + 1)) {
      const F = (flow.w[(j + 1) * nr + i]! + o.slip) * zA(i), D = 0.5 * (Dc(c) + Dc(c + nr)) * zA(i) / h;
      face(a, idx[c + nr]!, F, D);
    } else if (j === nz - 1 && o.topOpen) { diag[a] += o.slip * zA(i); topA += zA(i); }
  }
  for (let a = 0; a < cells.length; a++) B.add(a, a, diag[a]!);
  const layout: Layout = { cellI: Int32Array.from(cells, (c) => c % nr), cellJ: Int32Array.from(cells, (c) => (c / nr) | 0), ni: nr, nj: nz, periodicJ: false };
  const x = new GridSolver(layout).solve(B.toCSC(), rhs, false) as Float64Array;
  const alpha = new Float64Array(nr * nz).fill(NaN);
  let out = 0;
  for (const c of cells) {
    const v = Math.min(Math.max(x[idx[c]!]!, 0), o.alphaMax);
    alpha[c] = v;
    if (((c / nr) | 0) === nz - 1 && o.topOpen) out += v * o.slip * zA(c % nr);
  }
  void topA;
  return { alpha, outflow: out };
}

/** Cell value at a face position (R, Z): the mean of the fluid cells sharing that face. */
export function faceSampler(g: AxiGrid, field: Float64Array) {
  return (Rp: number, Zp: number) => {
    const x = (Rp - g.r0) / g.h - 0.5, y = (Zp - g.z0) / g.h - 0.5;
    const i0 = Math.floor(x + 1e-9), j0 = Math.floor(y + 1e-9);
    const is = Math.abs(x - Math.round(x)) < 1e-6 ? [Math.round(x)] : [i0, i0 + 1];
    const js = Math.abs(y - Math.round(y)) < 1e-6 ? [Math.round(y)] : [j0, j0 + 1];
    let s = 0, n = 0;
    for (const i of is) for (const j of js) {
      if (i < 0 || i >= g.nr || j < 0 || j >= g.nz) continue;
      const v = field[j * g.nr + i]!;
      if (Number.isFinite(v)) { s += v; n++; }
    }
    return n ? s / n : 0;
  };
}

export interface BubblyResult { flow: RansResult; alpha: Float64Array; outflow: number; iterations: number; history: number[] }

/** Gas-driven liquid flow: Picard between the drift-flux gas and the RANS liquid. */
export function solveBubbly(grid: AxiGrid, source: Float64Array, opts: {
  rans?: Partial<RansOptions>; drift?: Partial<DriftOptions>; g?: number; outer?: number; relax?: number; tol?: number; vRef?: number;
  /** Bubble-induced turbulence, C_k of Pfleger & Becker (2001): k source C_k alpha g u_s (the
   * buoyancy work on the slipping gas, dissipated in the wakes). 0 = off (default). */
  bit?: number;
} = {}): BubblyResult {
  const gAcc = opts.g ?? 9.81, outer = opts.outer ?? 40, relax = opts.relax ?? 0.5, tol = opts.tol ?? 1e-3;
  const vRef = opts.vRef ?? 0.1, slip = opts.drift?.slip ?? DRIFT_DEFAULTS.slip;
  // first guess: gas rising straight up at the slip velocity
  const still = { grid, u: new Float64Array((grid.nr + 1) * grid.nz), w: new Float64Array(grid.nr * (grid.nz + 1)), nut: new Float64Array(grid.nr * grid.nz) };
  let { alpha } = gasFraction(still, source, opts.drift);
  let flow: RansResult | undefined, outflow = 0;
  const history: number[] = [];
  let it = 0;
  for (; it < outer; it++) {
    const a = alpha, sample = faceSampler(grid, a);
    flow = solveRans(grid, [], {
      closure: "k-epsilon", freeSlipTop: true, vRef, kInit: 1e-4 * vRef * vRef, maxIter: 60, tol: 1e-4,
      ...opts.rans, init: flow, force: (Rp, Zp) => { const al = sample(Rp, Zp); return [0, gAcc * al / (1 - al)]; },
      ...(opts.bit ? { turbSource: (Rp: number, Zp: number) => opts.bit! * gAcc * sample(Rp, Zp) * slip } : {}),
    });
    const next = gasFraction(flow, source, { ...opts.drift, alphaPrev: a });
    outflow = next.outflow;
    let d = 0, m = 0;
    for (let c = 0; c < a.length; c++) if (Number.isFinite(a[c]!)) { d = Math.max(d, Math.abs(next.alpha[c]! - a[c]!)); m = Math.max(m, a[c]!); }
    const rel = d / Math.max(m, 1e-12);
    history.push(rel);
    alpha = a.map((v, c) => (Number.isFinite(v) ? relax * next.alpha[c]! + (1 - relax) * v : v));
    if (it > 1 && rel < tol) { it++; break; }
  }
  return { flow: flow!, alpha, outflow, iterations: it, history };
}
