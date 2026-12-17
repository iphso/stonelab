// Steady axisymmetric conduction on a logically rectangular, curvilinear (R, Z) band:
//   div(k(T) grad T) + q''' = 0,   volume element 2 pi R dA.
//
// Mesh: (ni x nj) quadrilateral cells; i runs through the band's thickness, j along it
// (optionally periodic: a closed ring such as a vessel wall around the plasma). Nodes
// are (ni+1) x nj' with nj' = nj (periodic) or nj+1, node (i, j) at index i*nj' + j.
// Finite volumes, two-point fluxes between cell centroids. The flux is exact for a
// mesh whose grid lines cross at right angles (normal offsets of a smooth curve).
// Otherwise, non-orthogonality enters as a consistency error.
//
// Boundary faces take a mixed condition per face, heat INTO the body
//   Q = A [ q + h (T_inf - T_face) ]
// which covers a given flux (h = 0), a film (Robin), and a near-Dirichlet (large h).
//
// Temperature-dependent k by Picard iteration (k at the cell temperature). The sparse
// system goes to StoneLab's GridSolver (ehd/linsolve.ts): nested-dissection
// multifrontal LU on the grid layout (periodic direction cut twice), with the
// previous factorization reused as a GMRES preconditioner on later Picard steps.
// It runs on wasm-compute-kit's Multifrontal when a frontal engine is installed
// (setFrontalEngine), and on the TS path otherwise.
//
// Generic: knows nothing about fusion.

import { GridSolver } from "../ehd/linsolve";
import { SparseBuilder } from "../ehd/sparse";
import { conductivity, type Conductivity } from "./materials.js";

export interface AxisymBand {
  ni: number;
  nj: number;
  periodic: boolean;
  /** Node coordinates (m), (ni+1) x nj' row-major in i. */
  R: Float64Array;
  Z: Float64Array;
  materials: readonly Conductivity[];
  /** Material index per cell (i*nj + j). */
  matOf: Uint8Array;
}

/** Per-face mixed boundary data, heat into the body = A [q + h (Tinf - Tface)]. */
export interface BoundaryData { h: Float64Array; Tinf: Float64Array; q: Float64Array }

export function boundary(n: number, h = 0, Tinf = 0, q = 0): BoundaryData {
  return { h: new Float64Array(n).fill(h), Tinf: new Float64Array(n).fill(Tinf), q: new Float64Array(n).fill(q) };
}

export interface BandGeometry {
  /** Per cell: centroid and volume (2 pi Rc x area, exact by Pappus). */
  Rc: Float64Array; Zc: Float64Array; vol: Float64Array;
  /** Radial faces (constant i, (ni+1) x nj): area of revolution, and the normal
   * distances to the centroids of the cell below (i-1) and above (i). */
  aI: Float64Array; dIlo: Float64Array; dIhi: Float64Array;
  /** Along-band faces (constant j, ni x njF with njF = nj (periodic) or nj+1). */
  aJ: Float64Array; dJlo: Float64Array; dJhi: Float64Array;
  njN: number; njF: number;
}

const TWO_PI = 2 * Math.PI;

export function bandGeometry(b: AxisymBand): BandGeometry {
  const { ni, nj, periodic, R, Z } = b;
  const njN = periodic ? nj : nj + 1, njF = njN;
  const node = (i: number, j: number) => i * njN + (periodic ? ((j % nj) + nj) % nj : j);
  const nc = ni * nj;
  const Rc = new Float64Array(nc), Zc = new Float64Array(nc), vol = new Float64Array(nc);
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) {
    // polygon (shoelace) area and centroid of the quad n00 n01 n11 n10
    const ids = [node(i, j), node(i, j + 1), node(i + 1, j + 1), node(i + 1, j)];
    let A = 0, cx = 0, cz = 0;
    for (let k = 0; k < 4; k++) {
      const p = ids[k], q = ids[(k + 1) & 3];
      const cr = R[p] * Z[q] - R[q] * Z[p];
      A += cr; cx += (R[p] + R[q]) * cr; cz += (Z[p] + Z[q]) * cr;
    }
    A *= 0.5; cx /= 6 * A; cz /= 6 * A;
    const c = i * nj + j;
    Rc[c] = cx; Zc[c] = cz; vol[c] = TWO_PI * cx * Math.abs(A);
  }
  // distance from a centroid to the line through face (p, q), measured along the face normal
  const dist = (c: number, p: number, q: number) => {
    const ex = R[q] - R[p], ez = Z[q] - Z[p], L = Math.hypot(ex, ez);
    return Math.abs((Rc[c] - R[p]) * ez - (Zc[c] - Z[p]) * ex) / L;
  };
  const faceArea = (p: number, q: number) => TWO_PI * 0.5 * (R[p] + R[q]) * Math.hypot(R[q] - R[p], Z[q] - Z[p]);
  const aI = new Float64Array((ni + 1) * nj), dIlo = new Float64Array((ni + 1) * nj), dIhi = new Float64Array((ni + 1) * nj);
  for (let i = 0; i <= ni; i++) for (let j = 0; j < nj; j++) {
    const p = node(i, j), q = node(i, j + 1), f = i * nj + j;
    aI[f] = faceArea(p, q);
    dIlo[f] = i > 0 ? dist((i - 1) * nj + j, p, q) : 0;
    dIhi[f] = i < ni ? dist(i * nj + j, p, q) : 0;
  }
  const aJ = new Float64Array(ni * njF), dJlo = new Float64Array(ni * njF), dJhi = new Float64Array(ni * njF);
  for (let i = 0; i < ni; i++) for (let j = 0; j < njF; j++) {
    const p = node(i, j), q = node(i + 1, j), f = i * njF + j;
    aJ[f] = faceArea(p, q);
    const jl = periodic ? (j - 1 + nj) % nj : j - 1, jh = periodic ? j % nj : j;
    dJlo[f] = jl >= 0 && jl < nj ? dist(i * nj + jl, p, q) : 0;
    dJhi[f] = jh < nj ? dist(i * nj + jh, p, q) : 0;
  }
  return { Rc, Zc, vol, aI, dIlo, dIhi, aJ, dJlo, dJhi, njN, njF };
}

export interface AxisymProblem {
  band: AxisymBand;
  geom?: BandGeometry;
  /** Heat generated per cell, W (the caller integrates its source over the cell). */
  sourceW: Float64Array;
  /** Boundaries: inner (i = 0) and outer (i = ni) faces, nj each; ends (j = 0 / nj, ni
   * each) for a non-periodic band (default adiabatic). */
  inner: BoundaryData;
  outer: BoundaryData;
  start?: BoundaryData;
  end?: BoundaryData;
}

export interface AxisymSolution {
  T: Float64Array; // per cell
  /** Temperatures on radial faces ((ni+1) x nj): boundary faces from the mixed
   * condition, interior faces from flux continuity between the two cells. */
  Tface: Float64Array;
  /** Heat into the body through each inner / outer boundary face, W. */
  Qinner: Float64Array;
  Qouter: Float64Array;
  picard: number;
  /** (sum of sources + boundary heat) / sum of |terms|: the discrete energy balance. */
  energyResidual: number;
  geom: BandGeometry;
}

/** Solve the band. `T0` seeds Picard (default 900 K). tol: max |dT| between Picard steps. */
export function solveAxisym(p: AxisymProblem, opts: { T0?: Float64Array | number; tol?: number; maxPicard?: number; solver?: GridSolver } = {}): AxisymSolution {
  const b = p.band, g = p.geom ?? bandGeometry(b);
  const { ni, nj, periodic } = b, njF = g.njF, n = ni * nj;
  const tol = opts.tol ?? 1e-6, maxPicard = opts.maxPicard ?? 50;
  const T = typeof opts.T0 === "object" ? Float64Array.from(opts.T0) : new Float64Array(n).fill(opts.T0 ?? 900);
  const kc = new Float64Array(n);
  const cellI = new Int32Array(n), cellJ = new Int32Array(n);
  for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) { cellI[i * nj + j] = i; cellJ[i * nj + j] = j; }
  const solver = opts.solver ?? new GridSolver({ cellI, cellJ, ni, nj, periodicJ: periodic });
  const rhs = new Float64Array(n);
  const bcCond = (k: number, d: number, h: number) => (h > 0 ? 1 / (d / k + 1 / h) : 0); // W/m^2/K per area
  // share of a face's imposed flux q that enters the cell (the rest leaves through the film)
  const qShare = (k: number, d: number, h: number) => (k / d) / (k / d + h);
  let it = 0;
  for (; it < maxPicard; it++) {
    for (let c = 0; c < n; c++) kc[c] = conductivity(b.materials[b.matOf[c]], T[c]);
    const sb = new SparseBuilder(n, 5 * n, true);
    rhs.set(p.sourceW);
    // radial faces
    for (let i = 0; i <= ni; i++) for (let j = 0; j < nj; j++) {
      const f = i * nj + j, A = g.aI[f];
      if (i > 0 && i < ni) {
        const lo = (i - 1) * nj + j, hi = i * nj + j;
        const G = A / (g.dIlo[f] / kc[lo] + g.dIhi[f] / kc[hi]);
        sb.add(lo, lo, G); sb.add(hi, hi, G); sb.add(lo, hi, -G); sb.add(hi, lo, -G);
      } else {
        const c = i === 0 ? j : (ni - 1) * nj + j, bd = i === 0 ? p.inner : p.outer;
        const d = i === 0 ? g.dIhi[f] : g.dIlo[f];
        const G = A * bcCond(kc[c], d, bd.h[j]);
        sb.add(c, c, G);
        rhs[c] += G * bd.Tinf[j] + A * bd.q[j] * qShare(kc[c], d, bd.h[j]);
      }
    }
    // along-band faces
    for (let i = 0; i < ni; i++) for (let j = 0; j < njF; j++) {
      const f = i * njF + j, A = g.aJ[f];
      const isEnd = !periodic && (j === 0 || j === nj);
      if (!isEnd) {
        const lo = i * nj + (periodic ? (j - 1 + nj) % nj : j - 1), hi = i * nj + (periodic ? j % nj : j);
        const G = A / (g.dJlo[f] / kc[lo] + g.dJhi[f] / kc[hi]);
        sb.add(lo, lo, G); sb.add(hi, hi, G); sb.add(lo, hi, -G); sb.add(hi, lo, -G);
      } else {
        const bd = j === 0 ? p.start : p.end;
        if (!bd) continue;
        const c = i * nj + (j === 0 ? 0 : nj - 1), d = j === 0 ? g.dJhi[f] : g.dJlo[f];
        const G = A * bcCond(kc[c], d, bd.h[i]);
        sb.add(c, c, G);
        rhs[c] += G * bd.Tinf[i] + A * bd.q[i] * qShare(kc[c], d, bd.h[i]);
      }
    }
    const x = solver.solve(sb.toCSC(), rhs, it > 0);
    let dmax = 0;
    for (let c = 0; c < n; c++) { dmax = Math.max(dmax, Math.abs(x[c] - T[c])); T[c] = x[c]; }
    if (dmax < tol) { it++; break; }
  }
  if (it >= maxPicard) throw new Error("thermal: axisymmetric Picard iteration did not converge");
  // post-processing with k at the converged temperatures
  for (let c = 0; c < n; c++) kc[c] = conductivity(b.materials[b.matOf[c]], T[c]);
  const Tface = new Float64Array((ni + 1) * nj), Qinner = new Float64Array(nj), Qouter = new Float64Array(nj);
  let sum = 0, mag = 0;
  for (let c = 0; c < n; c++) { sum += p.sourceW[c]; mag += Math.abs(p.sourceW[c]); }
  for (let j = 0; j < nj; j++) {
    for (let i = 0; i <= ni; i++) {
      const f = i * nj + j;
      if (i > 0 && i < ni) {
        const lo = (i - 1) * nj + j, hi = i * nj + j, a = kc[lo] / g.dIlo[f], c2 = kc[hi] / g.dIhi[f];
        Tface[f] = (a * T[lo] + c2 * T[hi]) / (a + c2);
        continue;
      }
      const c = i === 0 ? j : (ni - 1) * nj + j, bd = i === 0 ? p.inner : p.outer, d = i === 0 ? g.dIhi[f] : g.dIlo[f];
      const kd = kc[c] / d, h = bd.h[j];
      // face balance: kd (Tc - Tf) + h (Tinf - Tf) + q = 0
      const Tf = (kd * T[c] + h * bd.Tinf[j] + bd.q[j]) / (kd + h);
      Tface[f] = Tf;
      const Q = g.aI[f] * (bd.q[j] + h * (bd.Tinf[j] - Tf));
      if (i === 0) Qinner[j] = Q; else Qouter[j] = Q;
      sum += Q; mag += Math.abs(Q);
    }
  }
  for (const [bd, isStart] of [[p.start, true], [p.end, false]] as const) {
    if (periodic || !bd) continue;
    for (let i = 0; i < ni; i++) {
      const j = isStart ? 0 : nj, f = i * njF + j, c = i * nj + (isStart ? 0 : nj - 1);
      const kd = kc[c] / (isStart ? g.dJhi[f] : g.dJlo[f]), h = bd.h[i];
      const Tf = (kd * T[c] + h * bd.Tinf[i] + bd.q[i]) / (kd + h);
      const Q = g.aJ[f] * (bd.q[i] + h * (bd.Tinf[i] - Tf));
      sum += Q; mag += Math.abs(Q);
    }
  }
  return { T, Tface, Qinner, Qouter, picard: it, energyResidual: mag > 0 ? sum / mag : 0, geom: g };
}

/** A band of normal offsets from a curve: node (i, j) = (R_j, Z_j) + depth_i (nR_j, nZ_j).
 * depths ascending (ni+1 values); layerOf[i] is the material index of cell row i. */
export function offsetBand(
  curve: { R: Float64Array; Z: Float64Array; nR: Float64Array; nZ: Float64Array },
  depths: Float64Array, periodic: boolean, materials: readonly Conductivity[], layerOf: Uint8Array,
): AxisymBand {
  const njN = curve.R.length, ni = depths.length - 1, nj = periodic ? njN : njN - 1;
  const R = new Float64Array((ni + 1) * njN), Z = new Float64Array((ni + 1) * njN);
  for (let i = 0; i <= ni; i++) for (let j = 0; j < njN; j++) {
    R[i * njN + j] = curve.R[j] + depths[i] * curve.nR[j];
    Z[i * njN + j] = curve.Z[j] + depths[i] * curve.nZ[j];
  }
  const matOf = new Uint8Array(ni * nj);
  for (let i = 0; i < ni; i++) matOf.fill(layerOf[i], i * nj, (i + 1) * nj);
  return { ni, nj, periodic, R, Z, materials, matOf };
}
