// Transient conduction with progressive activation (f64 CPU reference).
//
// Voxels enter the solve when they are deposited, carrying the deposit's enthalpy; nothing is solved
// in the air. Backward Euler on the cold plate's face operator, with its multigrid-preconditioned CG:
//   (C/dt + K + G_b) T^{n+1} = C/dt T^n + G_b T_inf.
// Every face of an active voxel against an empty one loses heat by convection plus linearized
// radiation; the bottom conducts to the bed. The stair-step surface of a curved bead has more area
// than the bead (a horizontal round strand: 4/pi times), so `areaFactor` corrects exposed faces; the
// right value is geometry dependent and is 1 unless the caller knows better.
// Heat capacity and conductivity are constants here; polymer volume in a voxel is taken to arrive at
// the voxel's first deposit.

import { Grid3, uniformFaces } from "../../coldplate/grid.js";
import type { FaceOperator } from "../../coldplate/conduction.js";
import { pcg } from "../../stencil/krylov.js";
import { buildMg } from "../../stencil/mg.js";
import type { Deposit } from "./deposit.js";

export const SIGMA = 5.670374419e-8;

export interface ThermalMaterial { k: number; rho: number; cp: number; emissivity: number }

export interface ThermalOptions {
  material: ThermalMaterial;
  /** Air temperature, degC, and convection coefficient, W/m^2/K; may follow time (fan). */
  Tinf: number;
  h: number | ((t: number) => number);
  /** Bed temperature, degC, and contact conductance, W/m^2/K. Infinity: perfect contact. */
  bed?: { T: number; hc: number };
  dt: number;
  tEnd: number;
  areaFactor?: number;
  tol?: number;
  /** Rate integrated over time at every face between voxels of different beads (e.g. 1/tau_weld(T)). */
  interfaceRate?: (T: number) => number;
  onStep?: (t: number, s: ThermalState) => void;
}

export interface ThermalState {
  T: Float64Array;
  active: Uint8Array;
  peak: Float64Array;
  /** Time integral of interfaceRate on the lower x, y, z face of each voxel. */
  weld: [Float64Array, Float64Array, Float64Array];
  /** On the lower x, y, z face of each voxel where two beads meet: the temperature of the voxel already there when
   *  the other one landed (degC), NaN elsewhere. The weld model (weld.ts) resolves the first second from it. */
  landing: [Float64Array, Float64Array, Float64Array];
  /** Joules, relative to Tinf: brought in by deposits, lost to air, lost to bed, stored now. */
  energy: { deposited: number; air: number; bed: number; stored: number };
  steps: number;
  cgIterations: number;
}

export function solveThermal(d: Deposit, o: ThermalOptions): ThermalState {
  const { nx, ny, nz, h: dx, origin } = d.grid;
  const n = nx * ny * nz, nxy = nx * ny;
  const grid = new Grid3(uniformFaces(origin[0], origin[0] + nx * dx, nx), uniformFaces(origin[1], origin[1] + ny * dx, ny), uniformFaces(origin[2], origin[2] + nz * dx, nz));
  const { k, rho, cp, emissivity } = o.material;
  const A = dx * dx;
  const C = new Float64Array(n);
  for (let c = 0; c < n; c++) C[c] = d.phi[c]! * rho * cp * dx ** 3;
  const order = Array.from({ length: n }, (_, c) => c).filter((c) => d.phi[c]! > 1e-6 && d.tFirst[c]! < Infinity).sort((a, b) => d.tFirst[a]! - d.tFirst[b]!);
  const active = new Uint8Array(n), th = new Float64Array(n); // theta = T - Tinf
  const st: ThermalState = {
    T: new Float64Array(n).fill(o.Tinf), active, peak: new Float64Array(n).fill(-Infinity),
    weld: [new Float64Array(n), new Float64Array(n), new Float64Array(n)],
    landing: [new Float64Array(n).fill(NaN), new Float64Array(n).fill(NaN), new Float64Array(n).fill(NaN)],
    energy: { deposited: 0, air: 0, bed: 0, stored: 0 }, steps: 0, cgIterations: 0,
  };
  const op: FaceOperator = {
    grid, gx: new Float64Array((nx + 1) * ny * nz), gy: new Float64Array(nx * (ny + 1) * nz), gz: new Float64Array(nxy * (nz + 1)),
    diag: new Float64Array(n), gbSum: new Float64Array(n), b: new Float64Array(n), source: new Float64Array(n),
    bCell: new Int32Array(0), bG: new Float64Array(0), bT: new Float64Array(0), bQ: new Float64Array(0), bPatch: new Int16Array(0),
    patchNames: [], sourceNames: [], sourcePower: [],
  };
  const gAir = new Float64Array(n), gBed = new Float64Array(n), faces = new Uint8Array(n), g0 = new Float64Array(n);
  const bedG = o.bed ? A / (dx / (2 * k) + 1 / o.bed.hc) : 0;
  const thBed = o.bed ? o.bed.T - o.Tinf : 0;
  // A partly filled voxel conducts in proportion to its fill (its fill shape is unresolved).
  const cond = (a: number, c: number) => (active[a] && active[c] ? (2 * k * dx) / (1 / d.phi[a]! + 1 / d.phi[c]!) : 0);
  const assemble = () => {
    g0.fill(0); faces.fill(0); gBed.fill(0);
    for (let c = 0; c < n; c++) {
      const i = c % nx, j = Math.floor(c / nx) % ny, kk = Math.floor(c / nxy);
      if (i > 0) { const g = cond(c - 1, c); op.gx[i + (nx + 1) * (j + ny * kk)] = g; g0[c] += g; g0[c - 1] += g; }
      if (j > 0) { const g = cond(c - nx, c); op.gy[i + nx * (j + (ny + 1) * kk)] = g; g0[c] += g; g0[c - nx] += g; }
      if (kk > 0) { const g = cond(c - nxy, c); op.gz[c] = g; g0[c] += g; g0[c - nxy] += g; }
      if (!active[c]) continue;
      if (kk === 0 && o.bed) gBed[c] = bedG;
      const off = (inside: boolean, q: number) => (!inside || !active[q] ? 1 : 0);
      faces[c] = off(i > 0, c - 1) + off(i < nx - 1, c + 1) + off(j > 0, c - nx) + off(j < ny - 1, c + nx) + off(kk < nz - 1, c + nxy) + (kk === 0 && o.bed ? 0 : off(kk > 0, c - nxy));
    }
  };
  const x = new Float64Array(n), rhs = new Float64Array(n);
  const dt = o.dt, K0 = o.Tinf + 273.15, area = A * (o.areaFactor ?? 1);
  let next = 0, t = 0;
  const N = Math.round(o.tEnd / dt);
  for (let s = 1; s <= N; s++) {
    t = s * dt;
    let grew = false;
    while (next < order.length && d.tFirst[order[next]!]! <= t) {
      const c = order[next++]!;
      const ci = c % nx, cj = Math.floor(c / nx) % ny, ck = Math.floor(c / nxy);
      // Faces with a neighbour already there, of another bead: lower faces of c, or the neighbour's lower face.
      const nbr: [number, number, number][] = [[ci > 0 ? c - 1 : -1, 0, c], [cj > 0 ? c - nx : -1, 1, c], [ck > 0 ? c - nxy : -1, 2, c],
        [ci < nx - 1 ? c + 1 : -1, 0, c + 1], [cj < ny - 1 ? c + nx : -1, 1, c + nx], [ck < nz - 1 ? c + nxy : -1, 2, c + nxy]];
      for (const [q, a, f] of nbr) if (q >= 0 && active[q] && d.bead[q] !== d.bead[c]) st.landing[a]![f] = st.T[q]!;
      active[c] = 1; th[c] = d.T[c]! - o.Tinf; x[c] = th[c]!; st.peak[c] = d.T[c]!; st.T[c] = d.T[c]!;
      st.energy.deposited += C[c]! * th[c]!; grew = true;
    }
    if (grew || s === 1) assemble();
    const h = typeof o.h === "number" ? o.h : o.h(t);
    for (let c = 0; c < n; c++) {
      if (!active[c]) { op.diag[c] = 1; rhs[c] = 0; x[c] = 0; op.gbSum[c] = 1; continue; }
      const Ts = th[c]! + K0;
      const hr = emissivity * SIGMA * (Ts * Ts + K0 * K0) * (Ts + K0);
      gAir[c] = faces[c]! * area / (dx / (2 * k) + 1 / Math.max(h + hr, 1e-12));
      op.gbSum[c] = C[c]! / dt + gAir[c]! + gBed[c]!;
      op.diag[c] = g0[c]! + op.gbSum[c]!;
      rhs[c] = (C[c]! / dt) * th[c]! + gBed[c]! * thBed;
    }
    if (next > 0) {
      // Short steps are diagonally dominant (the default SGS preconditioner suffices); multigrid pays
      // for itself only when conduction crosses many voxels per step.
      const fo = (k * dt) / (rho * cp * dx * dx);
      const r = pcg(op, rhs, x, { tol: o.tol ?? 1e-10, precond: fo > 30 ? buildMg(op).precond : undefined });
      if (!r.converged) throw new Error(`thermal step ${s}: CG stopped at ${r.relResidual}`);
      st.cgIterations += r.iterations;
    }
    let stored = 0;
    for (let c = 0; c < n; c++) if (active[c]) {
      st.energy.air += gAir[c]! * x[c]! * dt; st.energy.bed += gBed[c]! * (x[c]! - thBed) * dt;
      th[c] = x[c]!; stored += C[c]! * th[c]!;
      st.T[c] = th[c]! + o.Tinf;
      if (st.T[c]! > st.peak[c]!) st.peak[c] = st.T[c]!;
    }
    st.energy.stored = stored;
    if (o.interfaceRate) for (let c = 0; c < n; c++) {
      if (!active[c]) continue;
      const i = c % nx, j = Math.floor(c / nx) % ny;
      const nb = [i > 0 ? c - 1 : -1, j > 0 ? c - nx : -1, c >= nxy ? c - nxy : -1];
      for (let a = 0; a < 3; a++) { const q = nb[a]!; if (q >= 0 && active[q] && d.bead[q] !== d.bead[c]) st.weld[a]![c] += o.interfaceRate(0.5 * (st.T[q]! + st.T[c]!)) * dt; }
    }
    st.steps = s;
    o.onStep?.(t, st);
  }
  return st;
}
