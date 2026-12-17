// Conservative cell-centred conduction on a Grid3, assembled per face in f64.
//
// Each interior face carries one conductance g = A / (d_P/k_P + R'' + d_N/k_N): the series
// resistance of the two half cells plus any contact resistance R'' between their materials. With
// material interfaces on grid faces (see grid.ts) this is exact for the 1-D flux through the face,
// whatever the conductivity ratio, so a composite wall is reproduced to round-off on any grid.
// Boundary faces add a conductance to the diagonal and a known term to the right side:
//   temperature T_b:  g = A / (d_P/k_P + R''),            b += g T_b
//   convection h, T∞: g = A / (d_P/k_P + R'' + 1/h),      b += g T∞
//   heat flux q'':    (no conductance),                   b += q'' A    (q'' > 0 into the domain)
// The cell equation is  sum_f g_f (T_P - T_N) + sum_b g_b T_P = sum_b g_b T_b + Q_b + S_P,  an SPD
// M-matrix. Its rows sum to the boundary conductance only, so a constant offset T_ref moves to the
// right side exactly: A (T - T_ref) = b - g_b,sum T_ref. That is what the f32 GPU path solves.

import { Grid3, type Box } from "./grid.js";
import { applyFaces } from "../stencil/faces.js";

export type Side = "x-" | "x+" | "y-" | "y+" | "z-" | "z+";

export interface Material {
  name: string;
  /** Thermal conductivity, W/(m K): isotropic, or [kx, ky, kz] along the grid axes (layered
   * boards, vapour chambers, or a test wall that conducts around a duct but not along it). */
  k: number | readonly [number, number, number];
  /** Volumetric heat capacity rho c, J/(m^3 K): transient energy steps only (energy.ts cellCapacity). */
  rhoCp?: number;
}

/** A boundary value: a constant, or a function of the face-centre position (metres). */
export type BoundaryValue = number | ((x: number, y: number, z: number) => number);

export type BoundaryKind =
  | { kind: "temperature"; T: BoundaryValue }
  | { kind: "convection"; h: number; Tinf: BoundaryValue }
  | { kind: "flux"; q: BoundaryValue };

/** A boundary condition on part of one side of the domain. Later patches override earlier ones. */
export type BoundaryPatch = BoundaryKind & {
  name: string;
  side: Side;
  /** Region on the side, in the side's two tangential coordinates in axis order (x-sides: y then z;
   * y-sides: x then z; z-sides: x then y): [u0, u1, v0, v1]. Faces whose centres are inside get the
   * patch. Absent: the whole side. */
  rect?: readonly [number, number, number, number];
  /** Contact resistance between the cell material and the boundary, m^2 K / W (e.g. a TIM layer). */
  R?: number;
};

export interface VolumeSource {
  name: string;
  box: Box;
  /** Either total power (W, spread uniformly over the box volume) or power density (W/m^3). */
  power?: number;
  density?: number;
}

export interface ConductionProblem {
  grid: Grid3;
  materials: readonly Material[];
  /** Material index per cell. */
  mat: Uint8Array;
  /** Contact resistances between material pairs, m^2 K / W. */
  contacts?: readonly { a: number; b: number; R: number }[];
  /** Unlisted boundary faces are adiabatic. */
  boundaries?: readonly BoundaryPatch[];
  sources?: readonly VolumeSource[];
  /** Per-cell source, W/m^3, added to `sources` (used by manufactured solutions). */
  sourceDensity?: Float64Array;
  /** Per-cell isotropic conductivity overriding the material's where finite (NaN elsewhere): a
   * temperature-dependent coolant k, updated between couplings. */
  kCell?: Float64Array;
  /** Cut-cell interfaces (FlowProblem.wallDist, 6 per cell): where a cell has an entry towards a
   *  neighbour, the material interface between their centres sits that far from this cell's centre
   *  instead of on the shared face, and the series resistance splits there. */
  wallDist?: Float32Array;
  /** Per-cell conductivity for the cell's own half of a face to a different material, and of a
   *  temperature or convection boundary face, where finite (NaN elsewhere): the thermal wall function
   *  of a turbulent coolant cell (turbulence/sst.ts thermalWallConductivity), which replaces the
   *  cell-centre k + rho cp nu_t / Pr_t across the wall layer. */
  kWall?: Float64Array;
  /** Periodic axes: cells n - 1 and 0 conduct through the wrap face (stored at face index 0). */
  periodic?: readonly [boolean, boolean, boolean];
}

/** The assembled operator: interior face conductances, boundary faces, right side. */
export interface FaceOperator {
  grid: Grid3;
  /** Interior face conductances, W/K; boundary entries are zero. Index: x faces i + (nx+1)(j + ny k),
   * y faces i + nx (j + (ny+1) k), z faces i + nx (j + ny k), with the face index along its axis
   * running 0..n. */
  gx: Float64Array;
  gy: Float64Array;
  gz: Float64Array;
  /** Diagonal: sum of interior and boundary conductances. */
  diag: Float64Array;
  /** Per-cell sum of boundary conductances (the rows' sums). */
  gbSum: Float64Array;
  /** Periodic axes (stencil/faces.ts): the face at index 0 along such an axis links cells n - 1 and 0. */
  periodic?: readonly [boolean, boolean, boolean];
  /** Right side with absolute temperatures, W. */
  b: Float64Array;
  /** Cell sources, W (part of b, kept for the audit). */
  source: Float64Array;
  /** Boundary faces that carry a condition: cell, conductance (0 for flux), boundary temperature,
   * fixed heat (W, flux patches), patch index. */
  bCell: Int32Array;
  bG: Float64Array;
  bT: Float64Array;
  bQ: Float64Array;
  bPatch: Int16Array;
  patchNames: string[];
  sourceNames: string[];
  /** Source power per named source, W. */
  sourcePower: number[];
}

export function assembleConduction(p: ConductionProblem): FaceOperator {
  const g = p.grid;
  const { nx, ny, nz, n } = g;
  if (p.mat.length !== n) throw new Error("assembleConduction: mat length != cell count");
  const nm = p.materials.length;
  const kOf = p.materials.map((m) => {
    const kk = typeof m.k === "number" ? [m.k, m.k, m.k] : m.k;
    if (!kk.every((v) => v > 0)) throw new Error(`material ${m.name}: k must be positive`);
    return kk;
  });
  for (let c = 0; c < n; c++) if (p.mat[c]! >= nm) throw new Error(`cell ${c}: material ${p.mat[c]} undefined`);
  const Rc = new Float64Array(nm * nm);
  for (const ct of p.contacts ?? []) {
    if (!(ct.R >= 0)) throw new Error("contact resistance must be >= 0");
    Rc[ct.a * nm + ct.b] = ct.R;
    Rc[ct.b * nm + ct.a] = ct.R;
  }
  // Conductivity per cell per axis.
  const kA = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
  for (let c = 0; c < n; c++) for (let a = 0; a < 3; a++) kA[a]![c] = kOf[p.mat[c]!]![a]!;
  if (p.kCell) for (let c = 0; c < n; c++) { const kc = p.kCell[c]!; if (Number.isFinite(kc)) { if (!(kc > 0)) throw new Error(`cell ${c}: k must be positive`); kA[0]![c] = kA[1]![c] = kA[2]![c] = kc; } }

  const gx = new Float64Array((nx + 1) * ny * nz);
  const gy = new Float64Array(nx * (ny + 1) * nz);
  const gz = new Float64Array(nx * ny * (nz + 1));
  const diag = new Float64Array(n);
  let k = kA[0]!;
  const wd = p.wallDist, kw = p.kWall;
  let ax = 0;
  const ser = (P: number, N: number, dP: number, dN: number) => {
    if (wd) {
      // Cut-cell interface: P's wall distance towards + or N's towards -.
      const wP = wd[6 * P + 2 * ax + 1]!, wN = wd[6 * N + 2 * ax]!;
      const d = dP + dN;
      if (wP > 0) { dP = Math.min(wP, 0.999 * d); dN = d - dP; }
      else if (wN > 0) { dN = Math.min(wN, 0.999 * d); dP = d - dN; }
    }
    const mP = p.mat[P]!, mN = p.mat[N]!;
    let kP = k[P]!, kN = k[N]!;
    if (kw && mP !== mN) {
      if (Number.isFinite(kw[P]!)) kP = kw[P]!;
      if (Number.isFinite(kw[N]!)) kN = kw[N]!;
    }
    return dP / kP + Rc[mP * nm + mN]! + dN / kN;
  };

  k = kA[0]!;
  for (let kk = 0; kk < nz; kk++)
    for (let j = 0; j < ny; j++)
      for (let i = 1; i < nx; i++) {
        const P = g.idx(i - 1, j, kk), N = P + 1;
        const v = (g.dy[j]! * g.dz[kk]!) / ser(P, N, 0.5 * g.dx[i - 1]!, 0.5 * g.dx[i]!);
        gx[i + (nx + 1) * (j + ny * kk)] = v;
        diag[P] += v;
        diag[N] += v;
      }
  k = kA[1]!;
  ax = 1;
  for (let kk = 0; kk < nz; kk++)
    for (let j = 1; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const P = g.idx(i, j - 1, kk), N = P + nx;
        const v = (g.dx[i]! * g.dz[kk]!) / ser(P, N, 0.5 * g.dy[j - 1]!, 0.5 * g.dy[j]!);
        gy[i + nx * (j + (ny + 1) * kk)] = v;
        diag[P] += v;
        diag[N] += v;
      }
  k = kA[2]!;
  ax = 2;
  for (let kk = 1; kk < nz; kk++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const P = g.idx(i, j, kk - 1), N = P + nx * ny;
        const v = (g.dx[i]! * g.dy[j]!) / ser(P, N, 0.5 * g.dz[kk - 1]!, 0.5 * g.dz[kk]!);
        gz[i + nx * (j + ny * kk)] = v;
        diag[P] += v;
        diag[N] += v;
      }

  // Periodic wrap faces (index 0 along the axis): cell n - 1 to cell 0.
  const per = p.periodic;
  if (per?.[0] && nx > 1) { k = kA[0]!; ax = 0; for (let kk = 0; kk < nz; kk++) for (let j = 0; j < ny; j++) { const P = g.idx(nx - 1, j, kk), N = g.idx(0, j, kk); const v = (g.dy[j]! * g.dz[kk]!) / ser(P, N, 0.5 * g.dx[nx - 1]!, 0.5 * g.dx[0]!); gx[(nx + 1) * (j + ny * kk)] = v; diag[P] += v; diag[N] += v; } }
  if (per?.[1] && ny > 1) { k = kA[1]!; ax = 1; for (let kk = 0; kk < nz; kk++) for (let i = 0; i < nx; i++) { const P = g.idx(i, ny - 1, kk), N = g.idx(i, 0, kk); const v = (g.dx[i]! * g.dz[kk]!) / ser(P, N, 0.5 * g.dy[ny - 1]!, 0.5 * g.dy[0]!); gy[i + nx * (ny + 1) * kk] = v; diag[P] += v; diag[N] += v; } }
  if (per?.[2] && nz > 1) { k = kA[2]!; ax = 2; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const P = g.idx(i, j, nz - 1), N = g.idx(i, j, 0); const v = (g.dx[i]! * g.dy[j]!) / ser(P, N, 0.5 * g.dz[nz - 1]!, 0.5 * g.dz[0]!); gz[i + nx * j] = v; diag[P] += v; diag[N] += v; } }
  for (const side of p.boundaries ?? []) if (per?.["xyz".indexOf(side.side[0]!)]) throw new Error(`conduction: patch ${side.name} on a periodic side`);

  // Boundary faces: last matching patch wins.
  const patches = p.boundaries ?? [];
  const bCell: number[] = [], bG: number[] = [], bT: number[] = [], bQ: number[] = [], bPatch: number[] = [];
  const gbSum = new Float64Array(n);
  const b = new Float64Array(n);
  const sides: Side[] = ["x-", "x+", "y-", "y+", "z-", "z+"];
  for (const side of sides) {
    const axis = side[0] as "x" | "y" | "z";
    const hi = side[1] === "+";
    const [na, nb] = axis === "x" ? [ny, nz] : axis === "y" ? [nx, nz] : [nx, ny];
    const [ua, ub] = axis === "x" ? [g.yc, g.zc] : axis === "y" ? [g.xc, g.zc] : [g.xc, g.yc];
    const [da, db] = axis === "x" ? [g.dy, g.dz] : axis === "y" ? [g.dx, g.dz] : [g.dx, g.dy];
    const onSide = patches.map((pt, idx) => ({ pt, idx })).filter(({ pt }) => pt.side === side);
    if (onSide.length === 0) continue;
    for (let bI = 0; bI < nb; bI++)
      for (let aI = 0; aI < na; aI++) {
        let hit = -1;
        for (const { pt, idx } of onSide) {
          const r = pt.rect;
          if (!r || (ua[aI]! >= r[0] && ua[aI]! <= r[1] && ub[bI]! >= r[2] && ub[bI]! <= r[3])) hit = idx;
        }
        if (hit < 0) continue;
        const pt = patches[hit]!;
        const cell =
          axis === "x" ? g.idx(hi ? nx - 1 : 0, aI, bI) : axis === "y" ? g.idx(aI, hi ? ny - 1 : 0, bI) : g.idx(aI, bI, hi ? nz - 1 : 0);
        const area = da[aI]! * db[bI]!;
        const dn = 0.5 * (axis === "x" ? g.dx[hi ? nx - 1 : 0]! : axis === "y" ? g.dy[hi ? ny - 1 : 0]! : g.dz[hi ? nz - 1 : 0]!);
        const kb = kw && Number.isFinite(kw[cell]!) ? kw[cell]! : kA[axis === "x" ? 0 : axis === "y" ? 1 : 2]![cell]!;
        const rWall = dn / kb + (pt.R ?? 0);
        const ci = cell % nx, cj = Math.floor(cell / nx) % ny, ck = Math.floor(cell / (nx * ny));
        const fxp = axis === "x" ? (hi ? g.xf[nx]! : g.xf[0]!) : g.xc[ci]!;
        const fyp = axis === "y" ? (hi ? g.yf[ny]! : g.yf[0]!) : g.yc[cj]!;
        const fzp = axis === "z" ? (hi ? g.zf[nz]! : g.zf[0]!) : g.zc[ck]!;
        const val = (v: BoundaryValue) => (typeof v === "number" ? v : v(fxp, fyp, fzp));
        let gb = 0, Tb = 0, Q = 0;
        if (pt.kind === "temperature") {
          gb = area / rWall;
          Tb = val(pt.T);
        } else if (pt.kind === "convection") {
          if (!(pt.h > 0)) throw new Error(`patch ${pt.name}: h must be positive`);
          gb = area / (rWall + 1 / pt.h);
          Tb = val(pt.Tinf);
        } else {
          Q = val(pt.q) * area;
        }
        bCell.push(cell);
        bG.push(gb);
        bT.push(Tb);
        bQ.push(Q);
        bPatch.push(hit);
        gbSum[cell] += gb;
        diag[cell] += gb;
        b[cell] += gb * Tb + Q;
      }
  }

  const source = new Float64Array(n);
  if (p.sourceDensity) for (let c = 0; c < n; c++) source[c] = p.sourceDensity[c]! * g.volume(c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny)));
  const sourcePower: number[] = [];
  for (const s of p.sources ?? []) {
    const [i0, i1] = Grid3.range(g.xc, s.box[0], s.box[1]);
    const [j0, j1] = Grid3.range(g.yc, s.box[2], s.box[3]);
    const [k0, k1] = Grid3.range(g.zc, s.box[4], s.box[5]);
    let vol = 0;
    for (let kk = k0; kk < k1; kk++) for (let j = j0; j < j1; j++) for (let i = i0; i < i1; i++) vol += g.volume(i, j, kk);
    if (!(vol > 0)) throw new Error(`source ${s.name}: box contains no cell centres`);
    const q3 = s.density ?? (s.power ?? 0) / vol;
    for (let kk = k0; kk < k1; kk++) for (let j = j0; j < j1; j++) for (let i = i0; i < i1; i++) source[g.idx(i, j, kk)] += q3 * g.volume(i, j, kk);
    sourcePower.push(q3 * vol);
  }
  for (let c = 0; c < n; c++) b[c] += source[c]!;

  return {
    grid: g, gx, gy, gz, diag, gbSum, b, source,
    bCell: Int32Array.from(bCell), bG: Float64Array.from(bG), bT: Float64Array.from(bT), bQ: Float64Array.from(bQ), bPatch: Int16Array.from(bPatch),
    patchNames: patches.map((pt) => pt.name), sourceNames: (p.sources ?? []).map((s) => s.name), sourcePower,
    ...(per?.some((x) => x) ? { periodic: per } : {}),
  };
}

/** y = A x. */
export function applyOperator(op: FaceOperator, x: Float64Array, y: Float64Array): void {
  applyFaces(op, x, y);
}

/** r = b - A x, with b optionally shifted for a reference temperature (x relative to Tref). */
export function residual(op: FaceOperator, x: Float64Array, r: Float64Array, Tref = 0): void {
  applyOperator(op, x, r);
  for (let c = 0; c < r.length; c++) r[c] = op.b[c]! - Tref * op.gbSum[c]! - r[c]!;
}

/** Right side for the relative unknown theta = T - Tref. */
export function relativeRhs(op: FaceOperator, Tref: number): Float64Array {
  const out = new Float64Array(op.b.length);
  for (let c = 0; c < out.length; c++) out[c] = op.b[c]! - Tref * op.gbSum[c]!;
  return out;
}

export interface EnergyAudit {
  /** Heat into the domain through each boundary patch, W (adiabatic faces carry none). */
  patchHeat: number[];
  /** Power of each named volume source, W, and the total of all cell sources. */
  sourcePower: number[];
  sourceTotal: number;
  /** Sum of every boundary inflow and source, W: zero for an exact steady solution. */
  net: number;
  /** Heat throughput: the total of all positive contributions, W. */
  throughput: number;
  /** net / throughput. */
  closure: number;
  /** Largest cell imbalance |b - A T|, W, relative to the throughput. */
  maxCellImbalance: number;
}

/**
 * Energy balance of a temperature field in f64, from the boundary fluxes and sources -- it does not
 * trust the solver's residual. Boundary heat for a face with conductance g is g (T_b - T_P) + Q.
 */
export function auditEnergy(op: FaceOperator, T: Float64Array | Float32Array, Tref = 0): EnergyAudit {
  const patchHeat = op.patchNames.map(() => 0);
  let pos = 0;
  let net = 0;
  for (let f = 0; f < op.bCell.length; f++) {
    const q = op.bG[f]! * (op.bT[f]! - (T[op.bCell[f]!]! + Tref)) + op.bQ[f]!;
    patchHeat[op.bPatch[f]!]! += q;
    net += q;
    if (q > 0) pos += q;
  }
  let sourceTotal = 0;
  for (let c = 0; c < op.source.length; c++) {
    const s = op.source[c]!;
    sourceTotal += s;
    net += s;
    if (s > 0) pos += s;
  }
  const x = Float64Array.from(T);
  if (Tref !== 0) for (let c = 0; c < x.length; c++) x[c] += Tref;
  const r = new Float64Array(x.length);
  residual(op, x, r);
  let rmax = 0;
  for (let c = 0; c < r.length; c++) rmax = Math.max(rmax, Math.abs(r[c]!));
  return {
    patchHeat,
    sourcePower: op.sourcePower,
    sourceTotal,
    net,
    throughput: pos,
    closure: pos > 0 ? net / pos : 0,
    maxCellImbalance: pos > 0 ? rmax / pos : rmax,
  };
}
