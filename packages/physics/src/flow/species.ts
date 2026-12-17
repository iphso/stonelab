// A dissolved species carried by a RANS flow: steady convection, turbulent + molecular diffusion,
// a first-order volumetric sink, and mass exchange with the walls through a transfer coefficient.
//
//   div(v c) - div(D_eff grad c) + S c = 0          on the fluid cells
//   D_eff = nu_t / Sct + D + Db                     (Db: optional extra dispersion per cell,
//                                                    e.g. bubble-induced, 0.6 alpha d_b u_s)
//   boundary face:  inward flux = k (c_w - c_cell) A   if `boundary` returns { k, cw }; else no flux
//
// Upwind finite volumes on the RANS cells (the same scheme as flow/drift). The walls' transfer
// coefficient is the caller's: `wallMassTransfer` gives the turbulent one from the wall cell's k
// (u_tau = Cmu^1/4 k^1/2) and the Shaw & Hanratty (1977) high-Sc law K+ = 0.0889 Sc^-0.704.
//
// Used for the back-reaction: dissolved metal leaves the cathode/metal at its solubility and is
// consumed at the anode, in the anode gas, or at a free surface under Cl2/CO2. The loss current is
// n F times the species consumed, which is linear in the solubility, so a cell's geometry and flow
// fix the loss up to one scale factor.

import { GridSolver, type Layout } from "../ehd/linsolve";
import { SparseBuilder } from "../ehd/sparse";
import type { RansResult } from "./rans";

export interface BoundaryFace {
  /** "r": face between cells (i-1, j) and (i, j); "z": between (i, j-1) and (i, j). */
  dir: "r" | "z"; i: number; j: number;
  /** The fluid cell on this face, index j * nr + i. */
  cell: number;
  /** Face centre and area (m^2, full revolution). */
  R: number; Z: number; area: number;
  /** Outward normal from the fluid, +1 or -1 along dir. */
  sign: number;
}

/** Stephan & Vogt (1979) mass-transfer coefficient (m/s) at a gas-evolving electrode:
 * k = 0.925 sqrt(V_G d_b / nu) Sc^0.487 D / d_b, with V_G the superficial gas velocity (m/s) over
 * the evolving face and d_b the bubble diameter (m). */
export function stephanVogtK(VG: number, dB: number, nu: number, D: number): number {
  return (0.925 * Math.sqrt((VG * dB) / nu) * Math.pow(nu / D, 0.487) * D) / dB;
}

/** Higbie penetration coefficient (m/s) at a bubble's interface: k_L = 2 sqrt(D u_s / (pi d_b)),
 * with u_s the bubble slip velocity (m/s). */
export function higbieK(D: number, slip: number, dB: number): number {
  return 2 * Math.sqrt((D * slip) / (Math.PI * dB));
}

/** Bubble-liquid exchange on a drift-flux solution, as solveSpecies' `sink` and `Dextra`: the
 * first-order sink k_L a with interfacial area a = 6 alpha / d_b (Higbie k_L), and Sato's
 * bubble-induced dispersion 0.6 alpha d_b u_s (the term drift.ts adds to the momentum). Cells
 * outside `fluid` get 0. */
export function bubbleExchange(alpha: Float64Array, fluid: ArrayLike<number | boolean>, o: { D: number; slip: number; dB: number }): { sink: Float64Array; Dextra: Float64Array } {
  const kL = higbieK(o.D, o.slip, o.dB);
  const sink = new Float64Array(alpha.length), Dextra = new Float64Array(alpha.length);
  for (let c = 0; c < alpha.length; c++) {
    if (!fluid[c]) continue;
    const a = alpha[c]!;
    sink[c] = (kL * 6 * a) / o.dB;
    Dextra[c] = 0.6 * a * o.dB * o.slip;
  }
  return { sink, Dextra };
}

export interface SpeciesOptions {
  /** Molecular diffusivity, m^2/s. */
  D: number;
  /** Turbulent Schmidt number. */
  Sct: number;
  /** Extra dispersion per cell, m^2/s (index j * nr + i). */
  Dextra?: Float64Array;
  /** First-order sink per cell, 1/s. */
  sink?: Float64Array;
  /** Wall exchange: transfer coefficient k (m/s) and wall concentration, or null for no flux. */
  boundary: (f: BoundaryFace) => { k: number; cw: number } | null;
}

export interface SpeciesResult {
  c: Float64Array;
  /** Total consumed by the volumetric sink, per unit c (same units as c * m^3/s). */
  sinkTotal: number;
  /** Net inflow per boundary face (c * m^3/s), in the order the faces were visited. */
  faces: { face: BoundaryFace; flux: number }[];
}

type Flow = Pick<RansResult, "grid" | "u" | "w" | "nut">;

export function boundaryFaces(g: Flow["grid"]): BoundaryFace[] {
  const { nr, nz, h, fluid } = g, out: BoundaryFace[] = [];
  const isF = (i: number, j: number) => i >= 0 && i < nr && j >= 0 && j < nz && fluid[j * nr + i] === 1;
  for (let j = 0; j < nz; j++) for (let i = 0; i < nr; i++) {
    if (!isF(i, j)) continue;
    const c = j * nr + i, Rc = g.r0 + (i + 0.5) * h, Zc = g.z0 + (j + 0.5) * h;
    const rl = g.r0 + i * h, rh = g.r0 + (i + 1) * h;
    if (!isF(i - 1, j) && rl > 0) out.push({ dir: "r", i, j, cell: c, R: rl, Z: Zc, area: 2 * Math.PI * rl * h, sign: -1 });
    if (!isF(i + 1, j)) out.push({ dir: "r", i: i + 1, j, cell: c, R: rh, Z: Zc, area: 2 * Math.PI * rh * h, sign: 1 });
    if (!isF(i, j - 1)) out.push({ dir: "z", i, j, cell: c, R: Rc, Z: g.z0 + j * h, area: 2 * Math.PI * Rc * h, sign: -1 });
    if (!isF(i, j + 1)) out.push({ dir: "z", i, j: j + 1, cell: c, R: Rc, Z: g.z0 + (j + 1) * h, area: 2 * Math.PI * Rc * h, sign: 1 });
  }
  return out;
}

/** Turbulent wall mass-transfer coefficient (m/s) for a face from the k of its fluid cell. */
export function wallMassTransfer(flow: Pick<RansResult, "k">, nu: number, D: number, Cmu = 0.09) {
  const Sc = nu / D;
  return (f: BoundaryFace) => {
    const k = flow.k[f.cell]!;
    const ut = Cmu ** 0.25 * Math.sqrt(Math.max(Number.isFinite(k) ? k : 0, 0));
    return 0.0889 * ut * Math.pow(Sc, -0.704);
  };
}

export function solveSpecies(flow: Flow, o: SpeciesOptions): SpeciesResult {
  const g = flow.grid, { nr, nz, h, fluid } = g;
  const cells: number[] = [];
  for (let c = 0; c < nr * nz; c++) if (fluid[c]) cells.push(c);
  const idx = new Int32Array(nr * nz).fill(-1);
  cells.forEach((c, a) => { idx[c] = a; });
  const R = (i: number) => g.r0 + (i + 0.5) * h, rA = (i: number) => 2 * Math.PI * (g.r0 + i * h) * h, zA = (i: number) => 2 * Math.PI * R(i) * h;
  const isF = (i: number, j: number) => i >= 0 && i < nr && j >= 0 && j < nz && fluid[j * nr + i] === 1;
  const Dc = (c: number) => (Number.isFinite(flow.nut[c]!) ? flow.nut[c]! : 0) / o.Sct + o.D + (o.Dextra && Number.isFinite(o.Dextra[c]!) ? o.Dextra[c]! : 0);
  const B = new SparseBuilder(cells.length, 8 * cells.length), rhs = new Float64Array(cells.length), diag = new Float64Array(cells.length);
  const face = (a: number, b: number, F: number, D: number) => {
    diag[a] += Math.max(F, 0) + D; B.add(a, b, -(Math.max(-F, 0) + D));
    diag[b] += Math.max(-F, 0) + D; B.add(b, a, -(Math.max(F, 0) + D));
  };
  for (const c of cells) {
    const i = c % nr, j = (c / nr) | 0, a = idx[c]!;
    if (o.sink) diag[a] += Math.max(o.sink[c]!, 0) * zA(i) * h;   // cell volume 2 pi R h^2
    if (isF(i + 1, j)) face(a, idx[c + 1]!, flow.u[j * (nr + 1) + i + 1]! * rA(i + 1), 0.5 * (Dc(c) + Dc(c + 1)) * rA(i + 1) / h);
    if (isF(i, j + 1)) face(a, idx[c + nr]!, flow.w[(j + 1) * nr + i]! * zA(i), 0.5 * (Dc(c) + Dc(c + nr)) * zA(i) / h);
  }
  const bf = boundaryFaces(g).map((f) => ({ f, b: o.boundary(f) }));
  for (const { f, b } of bf) {
    if (!b || !(b.k > 0)) continue;
    const a = idx[f.cell]!;
    diag[a] += b.k * f.area; rhs[a] += b.k * f.area * b.cw;
  }
  for (let a = 0; a < cells.length; a++) B.add(a, a, diag[a]!);
  const layout: Layout = { cellI: Int32Array.from(cells, (c) => c % nr), cellJ: Int32Array.from(cells, (c) => (c / nr) | 0), ni: nr, nj: nz, periodicJ: false };
  const x = new GridSolver(layout).solve(B.toCSC(), rhs, false) as Float64Array;
  const c = new Float64Array(nr * nz).fill(NaN);
  for (const q of cells) c[q] = x[idx[q]!]!;
  let sinkTotal = 0;
  if (o.sink) for (const q of cells) sinkTotal += Math.max(o.sink[q]!, 0) * c[q]! * zA(q % nr) * h;
  const faces = bf.map(({ f, b }) => ({ face: f, flux: b && b.k > 0 ? b.k * f.area * (b.cw - c[f.cell]!) : 0 }));
  return { c, sinkTotal, faces };
}
