// Conjugate energy equation (f64 CPU reference): one temperature per cell across solid and fluid.
//
//   sum_f [ g_f (T_P - T_N) + F_f,out T_f ] + boundary terms = sources,
//
// where g_f is the conduction face conductance (conduction.ts: series resistance, contact
// resistance, exact across the solid-fluid interface) and F_f = cp rho u_f A_f is the advective
// conductance through the face, taken from the staggered velocities -- the same face fluxes the flow
// solver's continuity sees, so the energy balance closes to round-off. The face temperature T_f is
// upwind in the matrix plus a deferred correction to a bounded second-order value (van Leer limiter
// on the upwind-side gradient), iterated to convergence.
//
// Inlet faces bring cp m T_in (no diffusive flux); outlet faces carry cp m T_P out. All other
// thermal boundaries come from the conduction problem (heater flux, convection, fixed T).

import { assembleConduction, type ConductionProblem, type FaceOperator } from "./conduction.js";
import type { FlowSolver } from "./flow.js";
import { buildMg, fillDiag, strengthSemi, type Level, type MgOptions } from "../stencil/mg.js";
import { bicgstab } from "../stencil/krylov.js";
export { bicgstab };

export interface EnergyProblem {
  conduction: ConductionProblem;
  /** A converged flow on the same grid. */
  flow: FlowSolver;
  /** Fluid specific heat, J/(kg K) (density comes from the flow problem). */
  cp: number;
  /** Inlet temperature, K. */
  Tin: number;
  /** "upwind" (first order) or "vanleer" (bounded second order, default). */
  scheme?: "upwind" | "vanleer";
}

// Periodic flows (FlowProblem.periodic): the conduction and advection of each wrap face link cells
// n - 1 and 0. With streamwise-periodic driving (FlowProblem.drive) the temperature is periodic up to a
// rise per period, T(x + L) = T(x) + dT (Patankar, Liu & Sparrow 1977, the uniform-heat-input case),
// dT = Q / (m cp) with Q the heat into one period: fixed for flux and source heating, iterated with
// the field when temperature or convection boundaries take part. With no such boundary the level of T
// is free; it is set so that the bulk temperature at the periodic plane is Tin.

export interface EnergyOperator {
  cond: FaceOperator;
  level: Level;
  /** Right side: conduction sources/boundaries + inlet advection. */
  b: Float64Array;
  /** Boundary advection per cell: inflow cp m (W/K, from T_in) and outflow cp m (W/K). */
  inflow: Float64Array;
  outflow: Float64Array;
  Tin: number;
  /** Streamwise-periodic temperature: axis, m cp (W/K) through the periodic plane; the rise per
   *  period is level.jump. */
  periodic?: { axis: number; mcp: number };
}

export function assembleEnergy(p: EnergyProblem): EnergyOperator {
  const fl = p.flow;
  const per = fl.per;
  const anyPer = per.some((x) => x);
  const cond = assembleConduction(anyPer && !p.conduction.periodic ? { ...p.conduction, periodic: per } : p.conduction);
  const g = cond.grid;
  const { nx, ny, nz, n } = g;
  const rcp = fl.prob.rho * p.cp;
  const D = [g.dx, g.dy, g.dz];
  const N = [nx, ny, nz];
  const F = [new Float64Array(cond.gx.length), new Float64Array(cond.gy.length), new Float64Array(cond.gz.length)];
  const inflow = new Float64Array(n), outflow = new Float64Array(n);
  for (let a = 0; a < 3; a++) {
    const [d0, d1, d2] = fl.fd[a]!;
    const [b1, b2] = a === 0 ? [1, 2] : a === 1 ? [0, 2] : [0, 1];
    const u = fl.vel[a]!;
    for (let k = 0; k < d2; k++)
      for (let j = 0; j < d1; j++)
        for (let i = 0; i < d0; i++) {
          const f = i + d0 * (j + d1 * k);
          const vel = u[f]!;
          if (vel === 0) continue;
          const ijk = [i, j, k];
          const Fv = rcp * vel * D[b1]![ijk[b1]!]! * D[b2]![ijk[b2]!]! * (fl.prob.apert ? fl.prob.apert[a][f]! : 1);
          const t = ijk[a]!;
          if ((t > 0 || per[a]) && t < N[a]!) {
            F[a]![f] = Fv; // (face 0 of a periodic axis: the wrap face)
            continue;
          }
          if (per[a]) continue; // face n of a periodic axis: the same face as 0
          // Domain boundary face of a fluid cell: inlet or outlet.
          const ci = [...ijk];
          ci[a] = t === 0 ? 0 : N[a]! - 1;
          const c = g.idx(ci[0]!, ci[1]!, ci[2]!);
          const into = t === 0 ? Fv : -Fv; // advective conductance into the domain
          if (into > 0) inflow[c] += into;
          else outflow[c] -= into;
        }
  }
  // Periodic: the wrap face's entries also at index n (see Level.periodic).
  const G = [cond.gx, cond.gy, cond.gz].map((x) => (anyPer ? Float64Array.from(x) : x));
  if (anyPer)
    for (let a = 0; a < 3; a++) {
      if (!per[a]) continue;
      const [d0, d1, d2] = fl.fd[a]!;
      const s = a === 0 ? 1 : a === 1 ? d0 : d0 * d1;
      for (let k = 0; k < (a === 2 ? 1 : d2); k++)
        for (let j = 0; j < (a === 1 ? 1 : d1); j++)
          for (let i = 0; i < (a === 0 ? 1 : d0); i++) {
            const f = i + d0 * (j + d1 * k);
            G[a]![f + N[a]! * s] = G[a]![f]!;
            F[a]![f + N[a]! * s] = F[a]![f]!;
          }
    }
  const level: Level = {
    nx, ny, nz, gx: G[0]!, gy: G[1]!, gz: G[2]!, fx: F[0], fy: F[1], fz: F[2],
    gb: Float64Array.from(cond.gbSum), sp: outflow, diag: new Float64Array(n),
    ...(anyPer ? { periodic: per } : {}),
  };
  fillDiag(level);
  const b = new Float64Array(n);
  for (let c = 0; c < n; c++) b[c] = cond.b[c]! + inflow[c]! * p.Tin;
  const dr = fl.prob.drive;
  if (dr) {
    level.jumpAxis = dr.axis;
    level.jump = 0;
    return { cond, level, b, inflow, outflow, Tin: p.Tin, periodic: { axis: dr.axis, mcp: p.cp * fl.periodicMassFlow() } };
  }
  return { cond, level, b, inflow, outflow, Tin: p.Tin };
}

const fxI = (L: Level, i: number, j: number, k: number) => i + (L.nx + 1) * (j + L.ny * k);
const fyI = (L: Level, i: number, j: number, k: number) => i + L.nx * (j + (L.ny + 1) * k);
const fzI = (L: Level, i: number, j: number, k: number) => i + L.nx * (j + L.ny * k);

/** y = A x for the energy operator (upwind advection + conduction). */
export function applyEnergy(L: Level, x: Float64Array, y: Float64Array): void {
  const { nx, ny, nz } = L;
  for (let c = 0; c < y.length; c++) y[c] = L.diag[c]! * x[c]!;
  const fx = L.fx!, fy = L.fy!, fz = L.fz!;
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 1; i < nx; i++) {
        const f = fxI(L, i, j, k), P = i - 1 + nx * (j + ny * k), Nn = P + 1;
        const gg = L.gx[f]!, Fv = fx[f]!;
        y[P] -= (gg + Math.max(-Fv, 0)) * x[Nn]!;
        y[Nn] -= (gg + Math.max(Fv, 0)) * x[P]!;
      }
  for (let k = 0; k < nz; k++)
    for (let j = 1; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const f = fyI(L, i, j, k), Nn = i + nx * (j + ny * k), P = Nn - nx;
        const gg = L.gy[f]!, Fv = fy[f]!;
        y[P] -= (gg + Math.max(-Fv, 0)) * x[Nn]!;
        y[Nn] -= (gg + Math.max(Fv, 0)) * x[P]!;
      }
  const nxy = nx * ny;
  for (let k = 1; k < nz; k++)
    for (let c = 0; c < nxy; c++) {
      const f = c + nxy * k, Nn = f, P = Nn - nxy;
      const gg = L.gz[f]!, Fv = fz[f]!;
      y[P] -= (gg + Math.max(-Fv, 0)) * x[Nn]!;
      y[Nn] -= (gg + Math.max(Fv, 0)) * x[P]!;
    }
  if (L.periodic) wrapFaces(L, (P, Nn, gg, Fv) => {
    y[P] -= (gg + Math.max(-Fv, 0)) * x[Nn]!;
    y[Nn] -= (gg + Math.max(Fv, 0)) * x[P]!;
  });
}

/** The wrap faces of a periodic level: cb(lower cell n - 1, upper cell 0, g, F, axis). */
export function wrapFaces(L: Level, cb: (P: number, N: number, g: number, F: number, axis: number) => void): void {
  const per = L.periodic;
  if (!per) return;
  const { nx, ny, nz } = L;
  if (per[0]) for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) { const f = fxI(L, 0, j, k); cb(nx - 1 + nx * (j + ny * k), nx * (j + ny * k), L.gx[f]!, L.fx![f]!, 0); }
  if (per[1]) for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { const f = fyI(L, i, 0, k); cb(i + nx * (ny - 1 + ny * k), i + nx * ny * k, L.gy[f]!, L.fy![f]!, 1); }
  if (per[2]) for (let c = 0; c < nx * ny; c++) cb(c + nx * ny * (nz - 1), c, L.gz[c]!, L.fz![c]!, 2);
}

/** Right-side terms of the periodic temperature rise: the wrap neighbour of cell n - 1 is T_0 + jump,
 *  that of cell 0 is T_{n-1} - jump. Adds them to b. */
export function addJump(L: Level, b: Float64Array): void {
  const dT = L.jump ?? 0;
  if (!dT) return;
  wrapFaces(L, (P, Nn, gg, Fv, a) => {
    if (a !== L.jumpAxis) return;
    b[P] += (gg + Math.max(-Fv, 0)) * dT;
    b[Nn] -= (gg + Math.max(Fv, 0)) * dT;
  });
}

/**
 * Deferred-correction source for the van Leer face value: for each advective face, the flux
 * F (T_f - T_upwind) leaves the upwind cell and enters the downwind one.
 */
export function vanLeerCorrection(L: Level, T: Float64Array, out: Float64Array): void {
  out.fill(0);
  const { nx, ny, nz } = L;
  const strides = [1, nx, nx * ny];
  const dims = [nx, ny, nz];
  const Fs = [L.fx!, L.fy!, L.fz!];
  const idx = [fxI, fyI, fzI];
  const per = L.periodic;
  for (let a = 0; a < 3; a++) {
    const s = strides[a]!, Fa = Fs[a]!, n = dims[a]!;
    const pa = !!per?.[a] && n > 1;
    const jmp = pa && L.jumpAxis === a ? L.jump ?? 0 : 0;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const ijk = [i, j, k];
          const t = ijk[a]!;
          if (t === 0 && !pa) continue;
          const Fv = Fa[idx[a]!(L, i, j, k)]!;
          if (Fv === 0) continue;
          const base = i + nx * (j + ny * k) - t * s;
          // Cell at unwrapped position tt along a, and its temperature in this face's frame.
          const cellAt = (tt: number) => base + (((tt % n) + n) % n) * s;
          const Tat = (tt: number) => T[cellAt(tt)]! + jmp * Math.floor(tt / n);
          const [tU, tD, tUU] = Fv > 0 ? [t - 1, t, t - 2] : [t, t - 1, t + 1];
          if (!pa && (tUU < 0 || tUU >= n)) continue; // no far-upwind cell: stay upwind
          const U = cellAt(tU), Dn = cellAt(tD);
          const dTd = Tat(tD) - Tat(tU);
          const dTu = Tat(tU) - Tat(tUU);
          // van Leer: T_f = T_U + 0.5 psi(r) (T_D - T_U), psi(r) (T_D - T_U) = 2 dTu dTd / (dTu + dTd) when same sign.
          let lim = 0;
          if (dTu * dTd > 0) lim = (dTu * dTd) / (dTu + dTd);
          const corr = Math.abs(Fv) * lim; // F (T_f - T_U), F taken along the flow
          out[U] -= corr;
          out[Dn] += corr;
        }
  }
}

/** One transient energy step (solveEnergy `transient`). */
export interface TransientStep {
  cap: Float64Array;
  dt: number;
  old: Float64Array;
  old2?: Float64Array;
  heatScale?: number;
}

/** Heat capacity per cell, J/K: each material's volumetric rho c (Material.rhoCp, J/(m^3 K)) times the
 *  cell volume; `coolant` (rho cp of the coolant) for the fluid material's cells when given. */
export function cellCapacity(p: ConductionProblem, coolant?: { material: number; rhoCp: number }): Float64Array {
  const g = p.grid, out = new Float64Array(g.n);
  for (let k = 0; k < g.nz; k++)
    for (let j = 0; j < g.ny; j++)
      for (let i = 0; i < g.nx; i++) {
        const c = g.idx(i, j, k), m = p.mat[c]!;
        const rc = coolant && m === coolant.material ? coolant.rhoCp : p.materials[m]!.rhoCp;
        if (rc === undefined) throw new Error(`cellCapacity: material ${p.materials[m]!.name} has no rhoCp`);
        out[c] = rc * g.volume(i, j, k);
      }
  return out;
}

export interface EnergyResult {
  T: Float64Array;
  /** Deferred-correction iterations and the final relative change of T. */
  outer: number;
  change: number;
  linearIterations: number[];
}

/**
 * Solves the energy equation, relative to Tin (theta = T - Tin keeps magnitudes small; the operator's
 * row sums are not exactly zero with a non-exact mass balance, so b is shifted by Tin A 1 exactly).
 */
export function solveEnergy(
  op: EnergyOperator,
  opts: {
    scheme?: "upwind" | "vanleer";
    tol?: number;
    maxOuter?: number;
    linTol?: number;
    mg?: MgOptions;
    anderson?: number;
    /** Starting temperature field (K), e.g. the previous coupling's: the deferred correction then
     * starts from the converged limiter state instead of from upwind. */
    initial?: Float64Array;
    /** One time step of the transient energy equation (heat capacity, frozen flow): `cap` the heat
     *  capacity per cell, J/K (cellCapacity), `old` the temperature a step back (and `old2` two steps
     *  back for BDF2), K; `heatScale` multiplies the heaters (volume sources and flux patches) for this
     *  step (a power pulse). */
    transient?: TransientStep;
  } = {},
): EnergyResult {
  const L = op.level;
  const n = L.nx * L.ny * L.nz;
  const pj = op.periodic;
  const tr = opts.transient;
  if (tr && pj) throw new Error("solveEnergy: transient steps of a streamwise-periodic temperature are not supported");
  // Transient: rho c V / dt (x 1.5 for BDF2) on the diagonal, as a cell-local term (Level.sp).
  const a0 = tr ? Float64Array.from(tr.cap, (C) => ((tr.old2 ? 1.5 : 1) * C) / tr.dt) : null;
  if (a0) {
    if (!L.sp) L.sp = new Float64Array(n);
    for (let c = 0; c < n; c++) { L.sp[c] = L.sp[c]! + a0[c]!; L.diag[c] = L.diag[c]! + a0[c]!; }
  }
  // Streamwise-periodic: heat into one period (W) at temperature T (theta + Tin), for the rise per period.
  const fixedHeat = (() => { let q = 0; for (let f = 0; f < op.cond.bCell.length; f++) q += op.cond.bQ[f]!; for (const v of op.cond.source) q += v; return q; })();
  const tDependent = op.cond.bG.some((v) => v > 0);
  const heatIn = (theta: Float64Array) => { let q = fixedHeat; for (let f = 0; f < op.cond.bCell.length; f++) q += op.cond.bG[f]! * (op.cond.bT[f]! - op.Tin - theta[op.cond.bCell[f]!]!); return q; };
  // No temperature or convection boundary: T is defined up to a constant. A conductance from one
  // cell to theta = 0 removes the null space without carrying heat (the system is consistent: the
  // anchor flux is zero at the solution, whatever its conductance). It goes in Level.sp, which the
  // multigrid carries onto its coarse levels: on the diagonal alone the coarse levels stayed singular
  // and the V-cycle blew up (|z| ~ 1e13 on the conjugate square duct).
  let anchor = -1, anchorG = 0;
  if (pj && !tDependent) {
    anchor = 0;
    for (let c = 0; c < n; c++) if (L.diag[c]! > L.diag[anchor]!) anchor = c;
    anchorG = L.diag[anchor]!;
    L.diag[anchor] = L.diag[anchor]! + anchorG;
    if (!L.sp) L.sp = new Float64Array(n);
    L.sp[anchor] = L.sp[anchor]! + anchorG;
  }
  if (pj) L.jump = pj.mcp > 0 ? heatIn(new Float64Array(n)) / pj.mcp : 0;
  const ones = new Float64Array(n).fill(1), rowSum = new Float64Array(n);
  applyEnergy(L, ones, rowSum);
  const b0 = new Float64Array(n);
  for (let c = 0; c < n; c++) b0[c] = op.b[c]! - op.Tin * rowSum[c]!;
  if (tr) {
    // Time terms: Euler C/dt T_n; BDF2 C/dt (2 T_n - T_n-1 / 2), absolute temperatures (the Tin A 1
    // shift above already holds the diagonal's share of Tin).
    for (let c = 0; c < n; c++) {
      const Cd = tr.cap[c]! / tr.dt;
      b0[c] += tr.old2 ? Cd * (2 * tr.old[c]! - 0.5 * tr.old2[c]!) : Cd * tr.old[c]!;
    }
    // Heater power scale: the volume sources and flux patches are in b once; add (s - 1) of them.
    const s1 = (tr.heatScale ?? 1) - 1;
    if (s1 !== 0) {
      for (let c = 0; c < n; c++) b0[c] += s1 * op.cond.source[c]!;
      for (let f = 0; f < op.cond.bCell.length; f++) b0[op.cond.bCell[f]!] += s1 * op.cond.bQ[f]!;
    }
  }
  const bJ = new Float64Array(n);
  // z-line smoothing: on a cold-plate stack (copper / coolant / lid, long cells along the flow) it cut
  // the first energy solve from 222 to 72 BiCGStab iterations vs point red-black GS (Qu & Mudawar cell).
  const mg = buildMg(L, { coarse: "series", semi: strengthSemi(0.25), smoother: "line-z", ...opts.mg });
  const theta = new Float64Array(n);
  const init = opts.initial ?? tr?.old;
  if (init) for (let c = 0; c < n; c++) theta[c] = init[c]! - op.Tin;
  const corr = new Float64Array(n), rhs = new Float64Array(n);
  const apply = (x: Float64Array, y: Float64Array) => applyEnergy(L, x, y);
  const its: number[] = [];
  const scheme = opts.scheme ?? "vanleer";
  const maxOuter = scheme === "upwind" && !(pj && tDependent) ? 1 : opts.maxOuter ?? 50;
  let change = 0, outer = 0;
  const prev = new Float64Array(n);
  // Anderson acceleration is available but off by default: on the Qu & Mudawar cell it did not reduce
  // the pass count (46-50 vs 45) and raised linear iterations -- the limiter makes the map non-smooth.
  const depth = opts.anderson ?? 0;
  const Xs: Float64Array[] = [], Gs: Float64Array[] = [];
  /** Replaces g (= G(x)) by the Anderson mixture of the last `depth` iterates. */
  const anderson = (x: Float64Array, g: Float64Array) => {
    Xs.push(Float64Array.from(x));
    Gs.push(Float64Array.from(g));
    if (Xs.length > depth + 1) { Xs.shift(); Gs.shift(); }
    const m = Xs.length - 1;
    if (m < 1) return;
    // Residuals f_i = G_i - X_i; minimise ||f_m - sum gamma_j (f_{j+1} - f_j)||.
    const f = Xs.map((xx, i) => { const r = new Float64Array(n); const gg = Gs[i]!; for (let c = 0; c < n; c++) r[c] = gg[c]! - xx[c]!; return r; });
    const dF = Array.from({ length: m }, (_, j) => { const d = new Float64Array(n); for (let c = 0; c < n; c++) d[c] = f[j + 1]![c]! - f[j]![c]!; return d; });
    const A = new Float64Array(m * m), rhsA = new Float64Array(m);
    for (let a = 0; a < m; a++) {
      for (let bb = 0; bb <= a; bb++) { let t = 0; for (let c = 0; c < n; c++) t += dF[a]![c]! * dF[bb]![c]!; A[a * m + bb] = t; A[bb * m + a] = t; }
      let t = 0; for (let c = 0; c < n; c++) t += dF[a]![c]! * f[m]![c]!; rhsA[a] = t;
    }
    let tr = 0; for (let a = 0; a < m; a++) tr += A[a * m + a]!;
    for (let a = 0; a < m; a++) A[a * m + a] += 1e-12 * tr + 1e-300;
    const gam = solveSmall(A, rhsA, m);
    if (!gam) return;
    // g_new = G_m - sum gamma_j (G_{j+1} - G_j)
    for (let j = 0; j < m; j++) { const gj = gam[j]!; if (gj === 0) continue; const G1 = Gs[j + 1]!, G0 = Gs[j]!; for (let c = 0; c < n; c++) g[c] -= gj * (G1[c]! - G0[c]!); }
  };
  for (; outer < maxOuter; outer++) {
    if (pj && tDependent && outer > 0) L.jump = heatIn(theta) / pj.mcp;
    if (scheme === "vanleer" && (outer > 0 || opts.initial)) vanLeerCorrection(L, theta, corr);
    bJ.fill(0);
    addJump(L, bJ);
    for (let c = 0; c < n; c++) rhs[c] = b0[c]! + corr[c]! + bJ[c]!;
    prev.set(theta);
    // Inexact deferred correction: the first (upwind) solve to 1e-6, then each pass only reduces its
    // initial residual 100-fold; the passes converge together with the limiter (checked by the
    // change in T), and the final passes are cheap because theta is already close.
    const r = bicgstab(apply, rhs, theta, mg.precond, opts.linTol ?? 1e-11, 500, outer === 0 && !opts.initial ? 1e-6 : 1e-2);
    its.push(r.iterations);
    let dmax = 0, tmax = 0;
    for (let c = 0; c < n; c++) {
      dmax = Math.max(dmax, Math.abs(theta[c]! - prev[c]!));
      tmax = Math.max(tmax, Math.abs(theta[c]!));
    }
    change = tmax > 0 ? dmax / tmax : 0;
    if ((outer > 0 || opts.initial) && change < (opts.tol ?? 1e-9)) {
      outer++;
      break;
    }
    // Anderson acceleration of the deferred-correction fixed point theta -> G(theta).
    if (scheme === "vanleer" && depth > 0 && outer > 0) anderson(prev, theta);
  }
  if (a0) for (let c = 0; c < n; c++) { L.sp![c] = L.sp![c]! - a0[c]!; L.diag[c] = L.diag[c]! - a0[c]!; }
  if (anchor >= 0) {
    L.diag[anchor] = L.diag[anchor]! - anchorG;
    L.sp![anchor] = L.sp![anchor]! - anchorG;
    // Level: bulk temperature at the periodic plane = Tin.
    let sF = 0, sFT = 0;
    wrapFaces(L, (P, Nn, _g, Fv, a) => {
      if (a !== pj!.axis) return;
      sF += Math.abs(Fv);
      sFT += Math.abs(Fv) * 0.5 * (theta[P]! - L.jump! + theta[Nn]!); // the face value
    });
    const sh = sF > 0 ? sFT / sF : 0;
    for (let c = 0; c < n; c++) theta[c] -= sh;
  }
  const T = new Float64Array(n);
  for (let c = 0; c < n; c++) T[c] = theta[c]! + op.Tin;
  return { T, outer, change, linearIterations: its };
}

export interface EnergyAuditResult {
  /** Heat in through each conduction patch, W. */
  patchHeat: number[];
  sources: number;
  /** cp m T carried out through outlets minus cp m T_in brought in at inlets, W. */
  advectedOut: number;
  /** patches + sources - advectedOut: zero for a converged solution (the interior advective and
   * deferred-correction fluxes cancel face by face). */
  net: number;
  closure: number;
}

export function auditEnergyBalance(op: EnergyOperator, T: Float64Array): EnergyAuditResult {
  const c = op.cond;
  const patchHeat = c.patchNames.map(() => 0);
  let pos = 0, net = 0;
  for (let f = 0; f < c.bCell.length; f++) {
    const q = c.bG[f]! * (c.bT[f]! - T[c.bCell[f]!]!) + c.bQ[f]!;
    patchHeat[c.bPatch[f]!] += q;
    net += q;
    if (q > 0) pos += q;
  }
  let sources = 0;
  for (let i = 0; i < c.source.length; i++) sources += c.source[i]!;
  net += sources;
  if (sources > 0) pos += sources;
  let adv = 0;
  for (let i = 0; i < T.length; i++) adv += op.outflow[i]! * T[i]! - op.inflow[i]! * op.Tin;
  if (op.periodic) adv += op.periodic.mcp * (op.level.jump ?? 0); // carried out of the period by the rise
  net -= adv;
  return { patchHeat, sources, advectedOut: adv, net, closure: pos > 0 ? net / pos : net };
}

/** Gaussian elimination with partial pivoting for a small dense system; null if singular. */
function solveSmall(A: Float64Array, b: Float64Array, m: number): Float64Array | null {
  const M = Float64Array.from(A), x = Float64Array.from(b);
  for (let k = 0; k < m; k++) {
    let p = k;
    for (let r = k + 1; r < m; r++) if (Math.abs(M[r * m + k]!) > Math.abs(M[p * m + k]!)) p = r;
    if (M[p * m + k] === 0) return null;
    if (p !== k) {
      for (let j = 0; j < m; j++) { const t = M[k * m + j]!; M[k * m + j] = M[p * m + j]!; M[p * m + j] = t; }
      const t = x[k]!; x[k] = x[p]!; x[p] = t;
    }
    for (let r = k + 1; r < m; r++) {
      const f = M[r * m + k]! / M[k * m + k]!;
      for (let j = k; j < m; j++) M[r * m + j] -= f * M[k * m + j]!;
      x[r] -= f * x[k]!;
    }
  }
  for (let k = m - 1; k >= 0; k--) {
    let t = x[k]!;
    for (let j = k + 1; j < m; j++) t -= M[k * m + j]! * x[j]!;
    x[k] = t / M[k * m + k]!;
  }
  return x;
}
