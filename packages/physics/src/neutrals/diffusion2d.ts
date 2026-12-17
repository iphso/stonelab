/** Steady 2-D diffusive (fluid) neutral gas on the poloidal plane of an axisymmetric vessel.
 *
 *   (1/R) d/dR (R D dn/dR) + d/dZ (D dn/dZ) - k n + S = 0        inside the wall polygon
 *
 * n: neutral density (m^-3); D: diffusivity (m^2/s), typically T_n / (m nu) with nu = n_e (<sv>_cx +
 * <sv>_iz), capped at the free-streaming value in near-vacuum; k: local loss rate (ionisation, s^-1);
 * S: source (recycling, recombination, puffing; m^-3 s^-1). At the wall each face absorbs
 * (1 - albedo) of the one-way thermal flux n vbar / 4 (albedo 1 = reflecting; pumps < 1).
 * This is the fluid-neutral model of UEDGE / SOLPS ("diffusive neutrals"), not Monte Carlo.
 * Finite volume on a masked Cartesian (R, Z) grid; direct sparse LU with nested dissection. */
import { type Polygon2, contains } from "../numeric/geom2d";
import { SparseBuilder, SparseLU, nestedDissection } from "../ehd/sparse";

export interface NeutralGridSpec {
  R0: number; R1: number; Z0: number; Z1: number;
  nR: number; nZ: number;
  /** Vessel wall (closed polygon); cells whose centre lies inside are unknowns. */
  wall: Polygon2;
  /** Solid structures inside the vessel (baffles, domes, pump-duct walls): cells whose centre lies in
   * any of them are excluded, so their faces become wall faces (albedo applies there too). */
  obstacles?: Polygon2[];
  /** Open volumes outside the wall polygon that belong to the vessel (pump plena, ducts the published
   * limiter contour leaves out). Cells in any of them are unknowns unless an obstacle covers them. */
  additions?: Polygon2[];
}

export interface NeutralSolveInput {
  /** Per-cell diffusivity (m^2/s), loss rate (1/s) and source (m^-3 s^-1), length nR*nZ (index i*nZ+j). */
  D: Float64Array;
  k: Float64Array;
  S: Float64Array;
  /** Neutral mean speed (m/s) for the wall absorption flux. */
  vbar: number;
  /** Albedo of the wall face next to cell (i, j) (default 1 everywhere: reflecting). */
  albedo?: (R: number, Z: number) => number;
  /** Of what a wall face absorbs, the fraction that comes back as another species (e.g. atoms that
   * recombine on the wall into molecules); reported per cell as wallReturn. Default 0. */
  returnFraction?: (R: number, Z: number) => number;
}

export interface NeutralSolution {
  n: Float64Array;
  /** Particle balance (per radian of toroidal angle): source, volumetric loss, wall absorption. */
  balance: { source: number; loss: number; wall: number; residual: number };
  /** Particles absorbed through the wall faces of each cell (s^-1 per radian). */
  wallFlux: Float64Array;
  /** The part of wallFlux that returns as another species (returnFraction); the rest is pumped. */
  wallReturn: Float64Array;
}

export class NeutralGrid2D {
  readonly nR: number; readonly nZ: number;
  readonly dR: number; readonly dZ: number;
  readonly Rc: Float64Array; readonly Zc: Float64Array;
  /** Unknown index per cell (-1 outside the wall). */
  readonly index: Int32Array;
  readonly nUnknown: number;
  private readonly order: Int32Array;
  private readonly spec: NeutralGridSpec;

  constructor(spec: NeutralGridSpec) {
    this.spec = spec;
    const { R0, R1, Z0, Z1, nR, nZ } = spec;
    this.nR = nR; this.nZ = nZ;
    this.dR = (R1 - R0) / nR; this.dZ = (Z1 - Z0) / nZ;
    this.Rc = Float64Array.from({ length: nR }, (_, i) => R0 + (i + 0.5) * this.dR);
    this.Zc = Float64Array.from({ length: nZ }, (_, j) => Z0 + (j + 0.5) * this.dZ);
    this.index = new Int32Array(nR * nZ).fill(-1);
    let m = 0;
    const ci: number[] = [], cj: number[] = [];
    for (let i = 0; i < nR; i++) for (let j = 0; j < nZ; j++) {
      if ((contains(spec.wall, this.Rc[i], this.Zc[j]) || (spec.additions ?? []).some((a) => contains(a, this.Rc[i], this.Zc[j]))) && !(spec.obstacles ?? []).some((o) => contains(o, this.Rc[i], this.Zc[j]))) { this.index[i * nZ + j] = m++; ci.push(i); cj.push(j); }
    }
    this.nUnknown = m;
    this.order = nestedDissection(Int32Array.from(ci), Int32Array.from(cj), nR, nZ);
  }

  /** Cell (i, j) containing (R, Z), or -1 if outside the grid. */
  cellAt(R: number, Z: number): number {
    const i = Math.floor((R - this.spec.R0) / this.dR), j = Math.floor((Z - this.spec.Z0) / this.dZ);
    if (i < 0 || j < 0 || i >= this.nR || j >= this.nZ) return -1;
    return i * this.nZ + j;
  }

  solve(inp: NeutralSolveInput): NeutralSolution {
    const { nR, nZ, dR, dZ, Rc, index } = this;
    const N = this.nUnknown;
    const A = new SparseBuilder(N, 6 * N);
    const b = new Float64Array(N);
    const albedo = inp.albedo ?? (() => 1);
    const wallRate = new Float64Array(nR * nZ);
    const returnRate = new Float64Array(nR * nZ); // absorption coefficient (m^3/s per rad) per cell, for the balance
    // Unknown equation (times cell volume R dR dZ, per radian): sum of face outflows + k n V = S V.
    for (let i = 0; i < nR; i++) for (let j = 0; j < nZ; j++) {
      const c = i * nZ + j, u = index[c];
      if (u < 0) continue;
      const V = Rc[i] * dR * dZ;
      let diag = inp.k[c] * V;
      const faces: [number, number, number, number, number][] = [
        // neighbour (ni, nj), face area (per rad), centre distance, face R, face Z
        [i - 1, j, (Rc[i] - dR / 2) * dZ, dR, 0],
        [i + 1, j, (Rc[i] + dR / 2) * dZ, dR, 0],
        [i, j - 1, Rc[i] * dR, dZ, 1],
        [i, j + 1, Rc[i] * dR, dZ, 1],
      ];
      for (const [ni, nj, area, dist, isZ] of faces) {
        const inside = ni >= 0 && nj >= 0 && ni < nR && nj < nZ && index[ni * nZ + nj] >= 0;
        if (inside) {
          const cn = ni * nZ + nj;
          const Df = (2 * inp.D[c] * inp.D[cn]) / Math.max(inp.D[c] + inp.D[cn], 1e-300); // harmonic mean
          const g = (Df * area) / dist;
          diag += g;
          A.add(u, index[cn], -g);
        } else {
          // Wall face: absorbed one-way flux (1 - a) n vbar / 4, with the diffusion resistance of the
          // half cell in series (so a perfectly absorbing face is not an infinite sink).
          const fR = isZ ? Rc[i] : Rc[i] + (ni - i) * dR / 2, fZ = isZ ? this.Zc[j] + (nj - j) * dZ / 2 : this.Zc[j];
          const a = albedo(fR, fZ);
          if (a < 1) {
            const kw = ((1 - a) * inp.vbar) / 4;
            const kd = (2 * inp.D[c]) / dist;
            const g = (area * kw * kd) / (kw + kd);
            diag += g;
            wallRate[c] += g;
            if (inp.returnFraction) returnRate[c] += g * inp.returnFraction(fR, fZ);
          }
        }
      }
      A.add(u, u, diag);
      b[u] = inp.S[c] * V;
    }
    const x = SparseLU.factor(A.toCSC(), this.order).solve(b);
    const n = new Float64Array(nR * nZ);
    let source = 0, loss = 0, wall = 0;
    const wallFlux = new Float64Array(nR * nZ), wallReturn = new Float64Array(nR * nZ);
    for (let c = 0; c < nR * nZ; c++) {
      const u = index[c];
      if (u < 0) continue;
      n[c] = x[u];
      const V = Rc[Math.floor(c / nZ)] * dR * dZ;
      source += inp.S[c] * V;
      loss += inp.k[c] * x[u] * V;
      wall += wallRate[c] * x[u];
      wallFlux[c] = wallRate[c] * x[u];
      wallReturn[c] = returnRate[c] * x[u];
    }
    return { n, wallFlux, wallReturn, balance: { source, loss, wall, residual: (source - loss - wall) / Math.max(source, 1e-300) } };
  }
}
