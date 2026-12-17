// Shared cold-plate test geometries.
import type { ConductionProblem } from "../../src/coldplate/conduction";
import { Grid3, axisFaces, paintBox, type Segment } from "../../src/coldplate/grid";
import { boxMesh, cylinderMesh, importPlate, type ImportedPlate } from "../../src/coldplate/geometry";

/**
 * Conduction section of a skived plate: 10 copper fins (0.1 mm) between 0.2 mm water-filled
 * channels 2 mm tall, a 2 mm base and 1 mm lid, 20 mm long; heater flux `q` on the middle half of
 * the base, convection `h` to 300 K on the lid. Fin-aligned, stretched grid (aspect up to ~25).
 */
export function skivedSection(o: { finCells?: number; water?: boolean; scale?: number; q?: number; h?: number } = {}): ConductionProblem {
  const finCells = o.finCells ?? 2, scale = o.scale ?? 1;
  const nFins = 10, wf = 0.1e-3, wc = 0.2e-3;
  const xs: Segment[] = [];
  for (let f = 0; f < nFins; f++) xs.push({ length: wf, n: finCells }, { length: wc, n: 8 * scale, cluster: "both", beta: 1.5 });
  xs.push({ length: wf, n: finCells });
  const grid = new Grid3(
    axisFaces(xs),
    axisFaces([{ length: 20e-3, n: 32 * scale }]),
    axisFaces([
      { length: 2e-3, n: 8 * scale, cluster: "end", beta: 1 },
      { length: 2e-3, n: 16 * scale, cluster: "both", beta: 1.5 },
      { length: 1e-3, n: 4 * scale },
    ]),
  );
  const mat = new Uint8Array(grid.n);
  if (o.water ?? true)
    for (let f = 0; f < nFins; f++) {
      const x0 = (f + 1) * wf + f * wc;
      paintBox(grid, mat, [x0, x0 + wc, 0, 20e-3, 2e-3, 4e-3], 1);
    }
  const W = grid.xf[grid.nx]!;
  return {
    grid, mat, materials: [{ name: "copper", k: 390 }, { name: "water", k: 0.6 }],
    boundaries: [
      { name: "heater", side: "z-", kind: "flux", q: o.q ?? 5e5, rect: [0, W, 5e-3, 15e-3] },
      { name: "sink", side: "z+", kind: "convection", h: o.h ?? 1e4, Tinf: 300 },
    ],
  };
}

import { FlowSolver } from "../../src/coldplate/flow";
import { assembleEnergy, auditEnergyBalance, solveEnergy } from "../../src/coldplate/energy";

/**
 * Square duct (Dh = 1) at Re 10, Pr 10, uniform inlet: fully developed Fanning fRe, and Nu_T (walls
 * at fixed T) or Nu_H1 (a wall 0.1 Dh thick that conducts around the duct, k/k_f = 1e5, but not
 * along it, heated by a uniform outer flux). Returns fRe, Nu at x/Dh = `at`, and the energy closure.
 */
export function squareDuct(o: { m: number; L: number; mode: "T" | "H1"; at: number }) {
  const { m, L, mode } = o;
  const H = 1, rho = 1, mu = 0.1, U = 1, cp = 1, kf = 0.01;
  const shell = mode === "H1" ? 0.1 : 0;
  const cross: Segment[] = shell > 0
    ? [{ length: shell, n: 2 }, { length: H, n: m, cluster: "both", beta: 1.2 }, { length: shell, n: 2 }]
    : [{ length: H, n: m, cluster: "both", beta: 1.2 }];
  const grid = new Grid3(axisFaces([{ length: L, n: Math.round((5 * m * L) / 20), cluster: "start", beta: 1.2 }]), axisFaces(cross), axisFaces(cross));
  const mat = new Uint8Array(grid.n);
  if (shell > 0) {
    mat.fill(1);
    paintBox(grid, mat, [0, L, shell, shell + H, shell, shell + H], 0);
  }
  const fluid = Uint8Array.from(mat, (v) => (v === 0 ? 1 : 0));
  const flow = new FlowSolver({ grid, fluid, rho, mu, boundaries: [{ name: "in", side: "x-", kind: "inlet", velocity: U }, { name: "out", side: "x+", kind: "outlet", p: 0 }] });
  const fr = flow.solve({ tol: 1e-9, maxOuter: 3000 });
  const walls = ["y-", "y+", "z-", "z+"] as const;
  const q = 1;
  const boundaries = mode === "T"
    ? walls.map((side) => ({ name: side, side, kind: "temperature" as const, T: 1 }))
    : walls.map((side) => ({ name: side, side, kind: "flux" as const, q }));
  const op = assembleEnergy({
    conduction: { grid, mat, materials: [{ name: "fluid", k: kf }, { name: "wall", k: [1e-9, 1e3, 1e3] }], boundaries },
    flow, cp, Tin: 0,
  });
  const er = solveEnergy(op, { scheme: "vanleer" });
  const T = er.T;
  const audit = auditEnergyBalance(op, T);
  const inFluid = (f: Float64Array) => {
    const r: number[] = [];
    for (let j = 0; j < f.length - 1; j++) { const c = 0.5 * (f[j]! + f[j + 1]!); if (c > shell && c < shell + H) r.push(j); }
    return r;
  };
  const J = inFluid(grid.yf), K = inFluid(grid.zf);
  const u = flow.vel[0]!;
  let i = 0;
  while (grid.xc[i]! < o.at) i++;
  let num = 0, den = 0;
  for (const k of K) for (const j of J) {
    const uc = 0.5 * (u[i + (grid.nx + 1) * (j + grid.ny * k)]! + u[i + 1 + (grid.nx + 1) * (j + grid.ny * k)]!);
    const A = grid.dy[j]! * grid.dz[k]!;
    num += uc * T[grid.idx(i, j, k)]! * A;
    den += uc * A;
  }
  const Tb = num / den;
  let qw: number, Tw: number;
  if (mode === "T") {
    let Q = 0;
    for (let f = 0; f < op.cond.bCell.length; f++) { const c = op.cond.bCell[f]!; if (c % grid.nx === i) Q += op.cond.bG[f]! * (op.cond.bT[f]! - T[c]!); }
    qw = Q / (4 * H * grid.dx[i]!);
    Tw = 1;
  } else {
    qw = (q * 4 * (H + 2 * shell)) / (4 * H);
    let s = 0, cnt = 0;
    const jl = J[0]! - 1, jh = J[J.length - 1]! + 1, kl = K[0]! - 1, kh = K[K.length - 1]! + 1;
    for (const k of K) for (const j of [jl, jh]) { s += T[grid.idx(i, j, k)]! * grid.dz[k]!; cnt += grid.dz[k]!; }
    for (const j of J) for (const k of [kl, kh]) { s += T[grid.idx(i, j, k)]! * grid.dy[j]!; cnt += grid.dy[j]!; }
    Tw = s / cnt;
  }
  // fRe from the pressure gradient between 0.4 L and 0.6 L.
  const pAt = (ii: number) => { let a = 0, A = 0; for (const k of K) for (const j of J) { const dA = grid.dy[j]! * grid.dz[k]!; a += flow.p[grid.idx(ii, j, k)]! * dA; A += dA; } return a / A; };
  let i1 = 0; while (grid.xc[i1]! < 0.4 * L) i1++;
  let i2 = i1; while (grid.xc[i2]! < 0.6 * L) i2++;
  const dpdx = (pAt(i2) - pAt(i1)) / (grid.xc[i2]! - grid.xc[i1]!);
  return { fRe: ((-dpdx * H) / (2 * rho * U * U)) * ((rho * U * H) / mu), Nu: (qw * H) / (kf * (Tw - Tb)), closure: audit.closure, flowConverged: fr.converged, energy: er };
}

/**
 * Round pipe, D 2 mm, Re 10, 10 mm long, imported from meshes at D/h 8 (1 mm cells along it), with
 * stair-stepped or cut-cell walls. `dpdxError(p)`: developed dp/dx (x 4.5 -> 8.5 mm) over
 * Hagen-Poiseuille, minus 1. Stepped -8.7%, cut cells -3.6% (2026-12-05).
 */
export function roundPipe(cut: boolean | "apertures"): { p: ImportedPlate; dpdxError: (pres: Float64Array) => number } {
  const D = 2e-3, R = D / 2, L = 10e-3, mu = 1e-3, rho = 1000, U = (10 * mu) / (rho * D);
  const p = importPlate({
    parts: [{ name: "block", mesh: boxMesh([0, L * 1e3, -1.5, 1.5, -1.5, 1.5]), material: 0 }, { name: "bore", mesh: cylinderMesh(0, 0, L * 1e3, 0, 0, R * 1e3, 256), material: 1 }],
    units: "mm", materials: [{ name: "steel", k: 16 }, { name: "water", k: 0.6 }], fluidMaterial: 1,
    coolant: { name: "water (const)", rho, cp: 4180, k: 0.6, mu }, Tin: 300,
    ports: [{ side: "x-", kind: "inlet", flowRate: U * Math.PI * R * R, extend: 0 }, { side: "x+", kind: "outlet", extend: 0 }],
    heaters: [], cellSize: [1e-3, D / 8, D / 8], minCells: 1, cutCells: cut,
  });
  const g = p.grid;
  const pAt = (pres: Float64Array, i: number) => {
    let s = 0, A = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(i, j, k); if (p.mat[c] === 1) { s += pres[c]! * g.dy[j]! * g.dz[k]!; A += g.dy[j]! * g.dz[k]!; } }
    return s / A;
  };
  return { p, dpdxError: (pres) => (pAt(pres, 4) - pAt(pres, 8)) / (g.xc[8]! - g.xc[4]!) / ((8 * mu * U) / (R * R)) - 1 };
}
