// Electrostatics for Solver3D's EHD stage (docs/solver3d.md section 13): the potential between
// electrodes held at fixed voltages -- the grounded tube, discs or a rod on the axis -- on the
// solver's periodic cell grid, solved by the same MGPCG as the pressure (poisson.ts).
//
//   -lap(phi) = rho / eps0 in the gas,  phi = V_e on electrode e.
//
// Discretisation: the cell-centred 7-point operator, with every link that crosses an electrode cut
// at the crossing (Shortley-Weller in Gibou et al.'s symmetric form, J. Comput. Phys. 176, 2002):
// the cut link's coefficient beta/theta (theta = the crossing's fraction of the link) goes on the
// cell's diagonal and beta/theta * V_e on its right-hand side, with no off-diagonal term. The
// operator stays symmetric positive definite, second-order in phi, and fits the pressure solve's
// level format unchanged (the cut terms are its per-cell Dirichlet diagonal, `dir`).
//
// Crossings are found per link by sphere tracing the electrodes' (exact) signed distances, not by
// classifying cell centres: a disc thinner than a cell (t = 0.5 mm against h = 0.7-1.5 mm) has no
// cell centre inside it, but every z link through it must still end on it. Both cells of such a
// link get their own cut, so the disc is a sheet the potential cannot leak through.
//
// Electrode charge: Gauss over the cut links, Q_e = eps0 * sum A (V_e - phi_c) / (theta d). Summing
// the discrete equations over the gas shows this equals the flux through any closed surface of
// regular faces around the electrode, so it is as accurate as phi (and the charges of all the
// electrodes sum to the enclosed space charge, exactly up to the solve's tolerance).

import { coarsenHierarchy, type GridGeom, type PoissonLevel } from "./geometry.js";

export const EPS0 = 8.8541878128e-12;

export interface Electrode {
  name: string;
  potential: number;
  /** Signed distance to the electrode surface, negative inside (exact, or a lower bound: sphere tracing). */
  sdf: (x: number, y: number, z: number) => number;
  /** Optional potential varying over the electrode (per unit potential scale), evaluated at each cut
   * link's crossing; replaces `potential` in the boundary terms (nested.ts boxes: the frame carries the
   * parent solution). Not used by the ion transport (IonCorona reads `potential`). */
  potentialAt?: (x: number, y: number, z: number) => number;
}

/** The tube wall at radius R (the electrode is everything outside). */
export function tubeElectrode(R: number, potential = 0): Electrode {
  return { name: "tube", potential, sdf: (x, y) => R - Math.hypot(x, y) };
}

/** A rod of radius a on the axis. */
export function rodElectrode(a: number, potential: number): Electrode {
  return { name: "rod", potential, sdf: (x, y) => Math.hypot(x, y) - a };
}

/** A thin disc on the axis at height z0 with a fully rounded edge (curvature radius t/2), the same
 * capsule-of-revolution as stonelab.ehd.disc_sdf; periodic in z with period lz (0: not periodic). */
export function discElectrode(z0: number, radius: number, thickness: number, potential: number, lz = 0, name = "disc"): Electrode {
  const a = 0.5 * thickness;
  const rEnd = radius - a;
  return {
    name,
    potential,
    sdf: (x, y, z) => {
      const r = Math.hypot(x, y);
      let dz = z - z0;
      if (lz > 0) dz -= lz * Math.round(dz / lz);
      return Math.hypot(r - Math.min(r, rEnd), dz) - a;
    },
  };
}

/** One cut link: the gas cell, the electrode it ends on, the link's face area, and the distance from
 * the cell centre to the crossing (theta * d). Axis 0/1/2 = x/y/z, sign = direction of the electrode. */
export interface Cuts {
  cell: Int32Array;
  electrode: Int32Array;
  area: Float32Array;
  dist: Float64Array;
  axis: Int8Array;
  sign: Int8Array;
  count: number;
}

export interface ElectroSystem {
  geom: GridGeom;
  electrodes: Electrode[];
  hierarchy: PoissonLevel[];
  /** The boundary part of the right-hand side, sum over cuts of beta/theta * V_e (per unit potential scale). */
  rhsBoundary: Float32Array;
  /** 1 where the cell centre is in the gas (an unknown). */
  gas: Uint8Array;
  cuts: Cuts;
}

export interface ElectroOptions {
  /** Crossings closer than thetaMin * d to the cell centre are moved out to it (conditioning; the
   * axisymmetric solver uses 0.05 too). */
  thetaMin?: number;
  maxLevels?: number;
}

export function buildElectrostatics(g: GridGeom, electrodes: Electrode[], opts: ElectroOptions = {}): ElectroSystem {
  const thetaMin = opts.thetaMin ?? 0.05;
  const { nx, ny, nz, h, hz, origin } = g;
  const n = nx * ny * nz;
  const ne = electrodes.length;
  const sdfMin = (x: number, y: number, z: number): [number, number] => {
    let best = Infinity, who = -1;
    for (let e = 0; e < ne; e++) {
      const s = electrodes[e]!.sdf(x, y, z);
      if (s < best) { best = s; who = e; }
    }
    return [best, who];
  };
  const cx = (i: number) => origin[0] + (i + 0.5) * h;
  const cy = (j: number) => origin[1] + (j + 0.5) * h;
  const cz = (k: number) => origin[2] + (k + 0.5) * hz;
  const gas = new Uint8Array(n);
  const sd = new Float64Array(n);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    const [s] = sdfMin(cx(i), cy(j), cz(k));
    sd[c] = s;
    if (s > 0) gas[c] = 1;
  }
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
    if (gas[nx * (j + ny * k)] || gas[nx - 1 + nx * (j + ny * k)]) throw new Error("buildElectrostatics: gas at the box edge (x)");
  }
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    if (gas[i + nx * ny * k] || gas[i + nx * (ny - 1 + ny * k)]) throw new Error("buildElectrostatics: gas at the box edge (y)");
  }

  // March from (x, y, z) along unit axis direction for at most d; returns [t, electrode] of the first
  // crossing or null.
  const eps = 1e-5 * Math.min(h, hz);
  const trace = (x: number, y: number, z: number, axis: number, sgn: number, d: number, s0: number): [number, number] | null => {
    let t = s0;
    for (let it = 0; it < 200 && t < d; it++) {
      const px = axis === 0 ? x + sgn * t : x, py = axis === 1 ? y + sgn * t : y, pz = axis === 2 ? z + sgn * t : z;
      const [s, who] = sdfMin(px, py, pz);
      if (s < eps) return [t, who];
      t += s;
    }
    return null;
  };

  const coef = new Float32Array(4 * n);
  const dir = new Float32Array(n);
  const rhs = new Float32Array(n);
  const cut = { cell: [] as number[], electrode: [] as number[], area: [] as number[], dist: [] as number[], axis: [] as number[], sign: [] as number[] };
  const beta = [1 / (h * h), 1 / (h * h), 1 / (hz * hz)];
  const len = [h, h, hz];
  const area = [h * hz, h * hz, h * h];
  const addCut = (c: number, axis: number, sgn: number, t: number, e: number) => {
    const theta = Math.max(t / len[axis]!, thetaMin);
    const b = beta[axis]! / theta;
    dir[c] = dir[c]! + b;
    const el = electrodes[e]!;
    let ve = el.potential;
    if (el.potentialAt) {
      const ci = c % nx, cj = Math.floor(c / nx) % ny, ck = Math.floor(c / (nx * ny));
      const p = [cx(ci), cy(cj), cz(ck)];
      p[axis] = p[axis]! + sgn * t;
      ve = el.potentialAt(p[0]!, p[1]!, p[2]!);
    }
    rhs[c] = rhs[c]! + b * ve;
    cut.cell.push(c); cut.electrode.push(e); cut.area.push(area[axis]!); cut.dist.push(theta * len[axis]!); cut.axis.push(axis); cut.sign.push(sgn);
  };
  const nearest = (x: number, y: number, z: number) => sdfMin(x, y, z)[1];
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    const P = [cx(i), cy(j), cz(k)] as const;
    for (let axis = 0; axis < 3; axis++) {
      const ii = axis === 0 ? (i + 1) % nx : i, jj = axis === 1 ? (j + 1) % ny : j, kk = axis === 2 ? (k + 1) % nz : k;
      const q = ii + nx * (jj + ny * kk);
      const d = len[axis]!;
      const gp = gas[c] === 1, gq = gas[q] === 1;
      if (!gp && !gq) continue;
      // Quick reject: both ends farther from every electrode than the link is long.
      if (gp && gq && sd[c]! >= d && sd[q]! >= d) { coef[4 * q + axis] = beta[axis]!; continue; }
      const Q = [P[0] + (axis === 0 ? h : 0), P[1] + (axis === 1 ? h : 0), P[2] + (axis === 2 ? hz : 0)] as const;
      const fromP = gp ? trace(P[0], P[1], P[2], axis, +1, d, Math.max(sd[c]!, 0)) : null;
      const fromQ = gq ? trace(Q[0], Q[1], Q[2], axis, -1, d, Math.max(sd[q]!, 0)) : null;
      if (gp && gq && !fromP && !fromQ) { coef[4 * q + axis] = beta[axis]!; continue; }
      // A gas end whose trace missed although the other end is solid (a grazing crossing): the crossing
      // is at the far end, on the electrode there.
      if (gp) addCut(c, axis, +1, fromP ? fromP[0] : d, fromP ? fromP[1] : nearest(Q[0], Q[1], Q[2]));
      if (gq) addCut(q, axis, -1, fromQ ? fromQ[0] : d, fromQ ? fromQ[1] : nearest(P[0], P[1], P[2]));
    }
  }
  // Diagonal = the six regular faces + the cut terms.
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = i + nx * (j + ny * k);
    if (!gas[c]) continue;
    const ip = ((i + 1) % nx) + nx * (j + ny * k);
    const jp = i + nx * (((j + 1) % ny) + ny * k);
    const kp = i + nx * (j + ny * ((k + 1) % nz));
    coef[4 * c + 3] = coef[4 * c]! + coef[4 * ip]! + coef[4 * c + 1]! + coef[4 * jp + 1]! + coef[4 * c + 2]! + coef[4 * kp + 2]! + dir[c]!;
  }
  let unknowns = 0;
  for (let c = 0; c < n; c++) if (gas[c]) unknowns++;
  const fine: PoissonLevel = { dims: [nx, ny, nz], factor: [1, 1, 1], coef, dir, unknowns, singular: false };
  const hierarchy = coarsenHierarchy(fine, h, hz, opts.maxLevels ?? 10, true);
  const cuts: Cuts = {
    cell: Int32Array.from(cut.cell), electrode: Int32Array.from(cut.electrode), area: Float32Array.from(cut.area),
    dist: Float64Array.from(cut.dist), axis: Int8Array.from(cut.axis), sign: Int8Array.from(cut.sign), count: cut.cell.length,
  };
  return { geom: g, electrodes, hierarchy, rhsBoundary: rhs, gas, cuts };
}

/** Right-hand side for a space charge rho (C/m^3, per cell; may be omitted): boundary terms + rho/eps0. */
export function electroRhs(sys: ElectroSystem, rho?: Float32Array, potentialScale = 1): Float32Array {
  const b = new Float32Array(sys.rhsBoundary.length);
  for (let c = 0; c < b.length; c++) {
    if (!sys.gas[c]) continue;
    b[c] = potentialScale * sys.rhsBoundary[c]! + (rho ? rho[c]! / EPS0 : 0);
  }
  return b;
}

/** Charge on each electrode (C, in the periodic cell) from a solved potential. */
export function electrodeCharges(sys: ElectroSystem, phi: Float32Array, potentialScale = 1): number[] {
  const q = new Array<number>(sys.electrodes.length).fill(0);
  const { cuts } = sys;
  for (let m = 0; m < cuts.count; m++) {
    const e = cuts.electrode[m]!;
    q[e]! += (EPS0 * cuts.area[m]! * (potentialScale * sys.electrodes[e]!.potential - phi[cuts.cell[m]!]!)) / cuts.dist[m]!;
  }
  return q;
}
