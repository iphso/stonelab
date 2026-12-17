/** Axisymmetric RANS + Lagrangian spray condenser: a port of
 * stonelab.spray_cfd.SprayCFD (src/stonelab/spray_cfd.py has the physics
 * and the measurements behind every choice). Arrays are flat row-major:
 * (nr, nz) cell fields at i * nz + j; u (nr, nz + 1) at i * (nz + 1) + j;
 * v (nr + 1, nz) at i * nz + j; mist bins (nb, nr, nz) at b * nr * nz + i * nz + j.
 *
 * In step with the Python reference as of 2026-12 (fcd4a34): mist and fog liquid solved with w, h,
 * the drop and film temperatures in one implicit system, the mist's sensible heat, the scalar
 * envelope, film dry-out, scavenged mist following its collectors' fate, averaged spray outputs, exact
 * boundary-flux bookkeeping, the dp / source-averaging stopping test, and the wall-transfer options
 * (local molecular properties, film resistance, mist phoresis, gravity vector). Not ported (all
 * opt-in in the Python): turbulence="sst", solve_transient, coupling="patankar", anderson,
 * fog_model="kohler". */

import { GridSolver } from "../ehd/linsolve";
import { type CSC, matVec, SparseBuilder } from "../ehd/sparse";
import {
  coreGradedRadialFaces, CP_A, CP_L, CP_V, cunningham, D_MOL, dpSatDT, dropRates, E_BREAKDOWN_V_M, EPS0, G, gradedRadialFaces,
  hMoist, type Inlet, type Injector, K_G, kLiquid, L0, latent, lognormalBins, M_W, MU_G, muLiquid, NOZZLE_CD, NU_G, P_ATM, pSat,
  PUMP_EFF, pvFromW, R_FOG0, R_U, R_V, RHO_L, rhoDry, S_ACT, SC_T, surfaceTension, terminalVelocity, transferNumbers,
  vaporDiffusivity, wetBulb, wFromPv, wSat,
} from "./thermo";
import { FATES, N_FATES, trace, type TraceResult } from "./trace";

/** m: a mist bin whose mean drop has evaporated below this has lost its drops (spray_cfd.A_MIST_MIN). */
export const A_MIST_MIN = 1e-7;

export interface CFDConfig {
  nr: number; dz: number; drWall: number; growth: number;
  /** > 0: core_graded_radial_faces (exact wall cell, uniform core of this width; nr follows) */
  drCore: number;
  nMistBins: number; nSprayBins: number; nPerBin: number;
  outerIters: number; minOuter: number; simplePerOuter: number; simpleFirst: number;
  relaxSrc: number; alphaU: number; alphaP: number; tol: number; srcTol: number;
  /** pressure drop steady to this (relative, per outer iteration, twice running) */
  dpTol: number;
  /** spray sources as the running mean of the traces from outer iteration k > 0; -1: from where dp and w_out stall; 0: never */
  srcAverage: number; stallWindow: number;
  /** averaged sources: fresh traces' mean relative gap to them inside 2 sigma / sqrt(n) + this */
  avgGapTol: number;
  /** > 0: a capped iteration with dp and w_out bands under this reports 'settling' instead of 'oscillating' */
  settleBand: number;
  linScale: number; warmStart: boolean; seed: number;
  cfl: number; dtMax: number; tMax: number; maxSteps: number;
  wallU: number; filmMinWetting: number; TAmb: number; buoyancy: boolean;
  /** spray-drop heat/mass transfer: Ranz-Marshall lumped, or Abramzon-Sirignano film + finite conductivity */
  dropModel: "ranz" | "as_conduction";
  nozzleCd: number;
  /** mist scavenged by spray drops follows the fate of the drop that caught it (false: the old separate sink) */
  mistScavengeFate: boolean;
  /** the drop model's cell-to-cell capacity transfers routed through neighbouring cells only */
  adjacentTransfers: boolean;
  /** (gx, gy, gz), m/s^2; z = tube axis, +z = gas flow */
  gravity: [number, number, number];
  /** Nusselt/Kutateladze film conduction in series with wallU */
  filmResistance: boolean;
  /** "constant": one D_MOL on the inlet dry-air density (Le = 1); "local": rho_d(T, w) D_v(T) and k(T, x_v) / cp */
  molecularProps: "constant" | "local";
  /** thermophoresis + diffusiophoresis/Stefan drift of the mist toward a cold, condensing wall */
  mistPhoresis: boolean;
}
export const DEFAULT_CFD: CFDConfig = {
  nr: 24, dz: 0.0125, drWall: 6e-5, growth: 1.35, drCore: 0, nMistBins: 5, nSprayBins: 5, nPerBin: 200,
  outerIters: 30, minOuter: 8, simplePerOuter: 25, simpleFirst: 60, relaxSrc: 0.5, alphaU: 0.6, alphaP: 0.3,
  tol: 3e-4, srcTol: 0.02, dpTol: 1e-3, srcAverage: -1, stallWindow: 8, avgGapTol: 2e-3, settleBand: 0,
  linScale: 1, warmStart: true, seed: 0, cfl: 0.5, dtMax: 0.01, tMax: 30, maxSteps: 30000,
  wallU: 0, filmMinWetting: 0, TAmb: 25, buoyancy: true, dropModel: "ranz", nozzleCd: NOZZLE_CD, mistScavengeFate: true,
  adjacentTransfers: false, gravity: [0, 0, -G], filmResistance: false, molecularProps: "constant", mistPhoresis: false,
};

export function mixingLength(y: number, R: number, uStar: number): number {
  const s = 1 - Math.min(Math.max(y / R, 0), 1);
  return R * (0.14 - 0.08 * s * s - 0.06 * s ** 4) * (1 - Math.exp(-y * uStar / NU_G / 26));
}

/** Thermophoretic coefficient K (v = -K nu grad T / T) of a water drop of radius a in air at T_C
 * (Talbot, Cheng, Schefer & Willis 1980; spray_cfd.thermophoretic_K). */
export function thermophoreticK(a: number, T_C: number): number {
  const T = T_C + 273.15;
  const lam = MU_G / P_ATM * Math.sqrt(Math.PI * 8.314 * T / (2 * 0.02897));
  const Kn = lam / Math.max(a, 1e-9);
  const kr = K_G / 0.6, Cs = 1.17, Ct = 2.18, Cm = 1.14;
  return 2 * Cs * (kr + Ct * Kn) * (1 + Kn * (1.2 + 0.41 * Math.exp(-0.88 / Kn))) / ((1 + 3 * Cm * Kn) * (1 + 2 * kr + 2 * Ct * Kn));
}

/** [h (W/m^2K), delta (m), Re_f] across a falling film carrying G kg/s over `perimeter` at T_C: local Nusselt thickness,
 * Kutateladze's wavy-laminar factor above Re_f 30; no film: h infinite (spray_cfd.film_conductance). */
export function filmConductance(G_: number, perimeter: number, T_C: number, g = G): [number, number, number] {
  const Gam = Math.max(G_, 0) / perimeter;
  const mu = muLiquid(T_C), kl = kLiquid(T_C);
  const delta = (3 * mu * Gam / (RHO_L ** 2 * g)) ** (1 / 3);
  const Re = 4 * Gam / mu;
  const wavy = Re > 30 ? Math.max(0.8 * (Math.max(Re, 1e-12) / 4) ** 0.11, 1) : 1;
  return [delta > 0 ? kl / Math.max(delta, 1e-300) * wavy : Infinity, delta, Re];
}

/** Developed profile of this turbulence model: u and nu_t at rc, tau_w, friction factor (spray_cfd.developed_pipe). */
export function developedPipe(R: number, U: number, rc: Float64Array, rho: number) {
  const nn = 4001, rr = Float64Array.from({ length: nn }, (_, k) => R * k / (nn - 1));
  const prof = (tauW: number) => {
    const us = Math.sqrt(tauW / rho);
    const g = new Float64Array(nn), lm = new Float64Array(nn);
    for (let k = 0; k < nn; k++) {
      const tau = tauW * rr[k] / R;
      lm[k] = mixingLength(R - rr[k], R, us);
      g[k] = lm[k] > 1e-12 ? (-NU_G + Math.sqrt(NU_G ** 2 + 4 * lm[k] ** 2 * tau / rho)) / (2 * Math.max(lm[k], 1e-12) ** 2) : tau / (rho * NU_G);
    }
    const cum = new Float64Array(nn);
    for (let k = 1; k < nn; k++) cum[k] = cum[k - 1] + 0.5 * (g[k] + g[k - 1]) * (rr[k] - rr[k - 1]);
    const u = cum.map(c => cum[nn - 1] - c);
    let Ub = 0;
    for (let k = 1; k < nn; k++) Ub += 0.5 * (u[k] * rr[k] + u[k - 1] * rr[k - 1]) * (rr[k] - rr[k - 1]);
    Ub *= 2 / (R * R);
    return { u, g, lm, Ub };
  };
  let lo = 1e-6, hi = 50.0;
  for (let k = 0; k < 80; k++) { const mid = Math.sqrt(lo * hi); if (prof(mid).Ub < U) lo = mid; else hi = mid; }
  const tauW = Math.sqrt(lo * hi);
  const { u, g, lm, Ub } = prof(tauW);
  for (let k = 0; k < nn; k++) u[k] *= U / Ub;
  const nut = lm.map((l, k) => l * l * g[k]);
  const f = 8 * tauW / (rho * U * U);
  return { u: interpArr(rc, rr, u), nut: interpArr(rc, rr, nut), tauW, f };
}

function interpArr(x: Float64Array, xp: Float64Array, fp: Float64Array): Float64Array {
  return x.map(v => {
    if (v <= xp[0]) return fp[0];
    if (v >= xp[xp.length - 1]) return fp[fp.length - 1];
    let lo = 0, hi = xp.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= v) lo = m; else hi = m; }
    return fp[lo] + (fp[hi] - fp[lo]) * (v - xp[lo]) / (xp[hi] - xp[lo]);
  });
}

/** numpy.gradient along one axis of an (n0, n1) array with coordinates x (edge_order = 1). */
export function gradient(F: Float64Array, n0: number, n1: number, x: Float64Array, axis: 0 | 1): Float64Array {
  const out = new Float64Array(n0 * n1), n = axis === 0 ? n0 : n1;
  const at = (a: number, b: number) => (axis === 0 ? a * n1 + b : b * n1 + a);
  const m = axis === 0 ? n1 : n0;
  if (n < 2) return out;
  for (let b = 0; b < m; b++) {
    out[at(0, b)] = (F[at(1, b)] - F[at(0, b)]) / (x[1] - x[0]);
    out[at(n - 1, b)] = (F[at(n - 1, b)] - F[at(n - 2, b)]) / (x[n - 1] - x[n - 2]);
    for (let k = 1; k < n - 1; k++) {
      const d1 = x[k] - x[k - 1], d2 = x[k + 1] - x[k];
      const a = -d2 / (d1 * (d1 + d2)), bb = (d2 - d1) / (d1 * d2), c = d1 / (d2 * (d1 + d2));
      out[at(k, b)] = a * F[at(k - 1, b)] + bb * F[at(k, b)] + c * F[at(k + 1, b)];
    }
  }
  return out;
}

/** numpy.polyfit(t, v, 1) residual test: the linear trend across the samples is inside their scatter (spray_cfd._no_trend). */
export function noTrend(v: number[]): boolean {
  const n = v.length;
  let st = 0, sv = 0; for (let k = 0; k < n; k++) { st += k; sv += v[k]; }
  const tm = st / n, vm = sv / n;
  let stt = 0, stv = 0; for (let k = 0; k < n; k++) { stt += (k - tm) ** 2; stv += (k - tm) * (v[k] - vm); }
  const slope = stt > 0 ? stv / stt : 0, icpt = vm - slope * tm;
  const res = v.map((x, k) => x - (slope * k + icpt));
  const rm = res.reduce((s, x) => s + x, 0) / n;
  const sd = Math.sqrt(res.reduce((s, x) => s + (x - rm) ** 2, 0) / n);
  return Math.abs(slope) * (n - 1) < 2 * sd;
}

/** Direction reversals of v larger than frac of its range (spray_cfd._reversals). */
export function reversals(v: number[], frac = 0.25): number {
  if (v.length < 3) return 0;
  const thr = frac * (Math.max(...v) - Math.min(...v));
  if (!(thr > 0)) return 0;
  let n = 0, d = 0, hi = v[0], lo = v[0];
  for (const x of v.slice(1)) {
    hi = Math.max(hi, x); lo = Math.min(lo, x);
    if (d >= 0 && x < hi - thr) { n += d === 1 ? 1 : 0; d = -1; lo = x; }
    else if (d <= 0 && x > lo + thr) { n += d === -1 ? 1 : 0; d = 1; hi = x; }
  }
  return n;
}

/** A monotone creep, not a cycle (spray_cfd._drifting). */
export function drifting(v: number[], k: number, skip: number): boolean {
  return v.length >= skip + k && !noTrend(v.slice(-k)) && reversals(v.slice(skip)) <= 1;
}

/** CSR transfer matrix (capacity flux cell -> cell), relaxable. */
export interface Transfer { n: number; rowPtr: Int32Array; col: Int32Array; val: Float64Array }
export function transferCombine(a: Transfer, fa: number, b: Transfer, fb: number): Transfer {
  const n = a.n, rowPtr = new Int32Array(n + 1), col: number[] = [], val: number[] = [];
  const acc = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    acc.clear();
    for (let p = a.rowPtr[i]; p < a.rowPtr[i + 1]; p++) acc.set(a.col[p], (acc.get(a.col[p]) ?? 0) + fa * a.val[p]);
    for (let p = b.rowPtr[i]; p < b.rowPtr[i + 1]; p++) acc.set(b.col[p], (acc.get(b.col[p]) ?? 0) + fb * b.val[p]);
    for (const [c, v] of [...acc.entries()].sort((x, y) => x[0] - y[0])) { col.push(c); val.push(v); }
    rowPtr[i + 1] = col.length;
  }
  return { n, rowPtr, col: Int32Array.from(col), val: Float64Array.from(val) };
}

export interface Sources {
  Sw: Float64Array; Aw: Float64Array; Sh: Float64Array; Bh: Float64Array; Fz: Float64Array; Fr: Float64Array; Cz: Float64Array; Cr: Float64Array;
  rhoq: Float64Array; liq: Float64Array; Au: Float64Array; Bu: Float64Array; Cap: Float64Array; CapT: Float64Array;
  inj: Float64Array; injT: Float64Array; out: Float64Array;
  phi: Transfer;
  collN: Float64Array; collV: Float64Array; collQ2: Float64Array;   // (nCls, nr, nz), per volume
  collVF: Float64Array;                                             // (N_FATES, nCls, nr, nz)
  wStar: Float64Array; hStar: Float64Array; uStar: Float64Array; vStar: Float64Array;
  collA: Float64Array;
}
const RELAXED: (keyof Sources)[] = ["Sw", "Aw", "Sh", "Bh", "Fz", "Fr", "Cz", "Cr", "rhoq", "liq", "Au", "Bu", "Cap", "CapT", "inj", "injT", "out",
  "collN", "collV", "collQ2", "collVF"];

export interface FilmState { T: Float64Array; wet: Uint8Array; Gin: Float64Array; Gout: Float64Array; drain: number; drainE: number; ambientLossW: number }

/** 5-point operator on an (nr, nz) block: aP x - aT x(j+1) - aB x(j-1) - aN x(i+1) - aS x(i-1). */
interface Op5 { aP: Float64Array; aT: Float64Array; aB: Float64Array; aN: Float64Array; aS: Float64Array }
interface ScalarOp extends Op5 { inlet: Float64Array; kwall: Float64Array; Fz: Float64Array }
/** A suspended liquid exchanging X = c (w - w_s) with the vapor, solved with w and h (see coupledSolve). */
interface Liquid { A: Op5; b: Float64Array; c: Float64Array; ws: Float64Array; wsT: Float64Array; X: Float64Array; inH: boolean }
interface MistOp { op: ScalarOp; kscV: Float64Array; kdep: Float64Array }

export interface Convergence {
  status: "converged" | "noise_floor" | "drifting" | "settling" | "oscillating"; converged: boolean; nOuter: number; window: number;
  wChange: number; flowRes: number; srcOk: boolean; dpChange: number; dpMean: number; dpBand: number; wOutMean: number; wOutBand: number;
  FzMean: number; FzBand: number; hoverMax: number; boundedCells: number; boundedTotal: number;
  history: { wOut: number[]; dp: number[]; Fz: number[]; hover: number[]; bounded: number[] };
  averagedFrom: number | null; nAveraged: number; gapFzMean: number; gapFzStd: number; gapShMean: number; gapShStd: number;
}

export interface SprayCFDResult {
  outlet: {
    vaporIn: number; mistIn: number; sprayIn: number; vaporOut: number; fogOut: number; mistOut: number; mistOutByBin: Float64Array;
    /** spray liquid leaving the top: drops + the mist they scavenged (mistScavengeFate) */
    sprayTop: number; sprayTopByCls: Float64Array; sprayTopDrops: number; mistScavengedByFate: Record<string, number> | null;
    totalIn: number; totalOut: number; outletTotalWaterFrac: number; vaporRemovedFrac: number;
    T_out: number; filmDrain: number; wallCondensation: number; mistScavenged: number; mistDeposited: number; dpPa: number; pumpW: number;
    heatAbsorbedW: number; wallHeatW: number; sprayFates: Record<string, number>; sprayCondensedFrac: number;
  };
  fates: Record<string, number>;
  diag: {
    waterResidual: number; energyResidual: number; flowResidual: number; history: number[]; nOuter: number; maxSupersat: number;
    momentumNumber: number; sprayWallFieldKVcm: number; sprayArcMargin: number; hoverFrac: number; traceSteps: number; uMin: number;
    recirculating: boolean; frictionFactorInlet: number; converged: boolean; convergence: Convergence | null;
    flooding: ReturnType<SprayCFD["flooding"]> | null; dpBudget: ReturnType<SprayCFD["dpBudget"]>; film: ReturnType<SprayCFD["filmDiagnostics"]>;
  };
  handoff: {
    gas: { w: Float64Array; T: Float64Array; l: Float64Array; N: Float64Array[]; M: Float64Array[]; G: Float64Array };
    spray: TraceResult["hand"]; rc: Float64Array; rf: Float64Array; ccn: number; rho0: number; fogTop: number; mistTopByBin: Float64Array;
  };
  fields: { T: Float64Array; w: Float64Array; S: Float64Array; l: Float64Array; u: Float64Array; v: Float64Array; nut: Float64Array; rc: Float64Array; zc: Float64Array; sprayLiq: Float64Array | null };
}

export interface Progress { outer: number; wOut: number; flowRes: number; spray: Record<string, number> | null; seconds: number }

const sumOf = (a: ArrayLike<number>) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k]; return s; };

export class SprayCFD {
  readonly R: number; readonly Ls: number; readonly L: number; readonly inlet: Inlet; readonly inj: Injector[]; readonly cfg: CFDConfig;
  readonly rf: Float64Array; readonly rc: Float64Array; readonly nr: number; readonly nz: number;
  readonly zf: Float64Array; readonly zc: Float64Array; readonly dzc: Float64Array; readonly drc: Float64Array; readonly ring: Float64Array; readonly vol: Float64Array;
  readonly T_in: number; readonly w_in: number; readonly rhoD: number; readonly rho0: number; readonly mdotAir: number;
  readonly uIn: Float64Array; readonly nutIn: Float64Array; readonly fDev: number; readonly uStar0: number;
  /** (gx, gy, gz); the gas and the mist see gz, the spray parcels all three, the mist settles transversely with |(gx, gy)| */
  readonly gravity: [number, number, number]; readonly gDefault: boolean; readonly gz: number; readonly gt: number;
  u: Float64Array; v: Float64Array; p: Float64Array; nut: Float64Array; T: Float64Array; w: Float64Array; l: Float64Array; h: Float64Array;
  readonly mistD0: Float64Array; readonly mistM0: Float64Array; readonly nb: number; readonly mistN0: Float64Array;
  N: Float64Array; M: Float64Array;
  readonly hIn: number; readonly rhoRef: number; readonly ns: number; readonly sprayD0: Float64Array[];
  filmState: FilmState;
  depM: Float64Array; depE: Float64Array;
  src: Sources | null = null;
  uStarZ: Float64Array;                      // per-z friction velocity (self._u_star)
  /** under-relaxed suspended-liquid load the momentum equation carries (self._load_b) */
  loadB: Float64Array | null = null;
  /** per spray parcel: the fate it met in the last trace (fate tagging of the scavenged mist) */
  lastState: Int32Array | null = null;
  // set during solves
  mistCond: Float64Array | null = null; mistDep: Float64Array | null = null; mistDepE: Float64Array | null = null; mistDepOwn: Float64Array | null = null;
  vsFace: Float64Array[] | null = null; scav: Float64Array | null = null;
  /** scavenged mist by its collectors' fate, kg/s per cell (N_FATES, nr, nz); and per class the part leaving the top */
  scavByFate: Float64Array | null = null; scavTopCls: Float64Array | null = null; scavEvap: Float64Array | null = null;
  scavEvapApplied = 0; scavEvapAppliedE = 0;
  wallVap: Float64Array | null = null; wallE: Float64Array | null = null;
  ShApplied: number | null = null; SwApplied = 0; TdEuler: Float64Array | null = null; Fz: Float64Array | null = null;
  nBounded = 0;
  phorParts: { vTh: Float64Array; vDp: Float64Array } | null = null;
  conv: { wChange: number; flowRes: number; srcOk: boolean; dpChange?: number; dpOk?: boolean; averagingOk?: boolean } | null = null;
  convergence: Convergence | null = null;
  private hvWall: Float64Array | null = null;
  private sprayAvg: { fates: Record<string, number>; topCls: Float64Array; depM: Float64Array; depE: Float64Array } | null = null;
  private solvers = new Map<string, GridSolver>();

  constructor(R: number, Lspray: number, Ltotal: number, inlet: Inlet, injectors: Injector[], cfg: Partial<CFDConfig> = {}) {
    const c = { ...DEFAULT_CFD, ...cfg };
    this.R = R; this.Ls = Lspray; this.L = Ltotal; this.inlet = inlet; this.inj = injectors; this.cfg = c;
    const g = c.gravity;
    if (g.length !== 3) throw new Error("CFDConfig.gravity: [gx, gy, gz]");
    this.gravity = [g[0], g[1], g[2]];
    this.gDefault = g[0] === 0 && g[1] === 0 && g[2] === -G;
    this.gz = g[2]; this.gt = Math.hypot(g[0], g[1]);
    this.rf = c.drCore > 0 ? coreGradedRadialFaces(R, c.drWall, c.growth, c.drCore) : gradedRadialFaces(R, c.nr, c.drWall, c.growth);
    this.nr = this.rf.length - 1;
    this.rc = Float64Array.from({ length: this.nr }, (_, i) => 0.5 * (this.rf[i + 1] + this.rf[i]));
    this.nz = Math.ceil(Ltotal / c.dz);
    const nr = this.nr, nz = this.nz;
    this.zf = Float64Array.from({ length: nz + 1 }, (_, j) => Ltotal * j / nz);
    this.zc = Float64Array.from({ length: nz }, (_, j) => 0.5 * (this.zf[j + 1] + this.zf[j]));
    this.dzc = Float64Array.from({ length: nz }, (_, j) => this.zf[j + 1] - this.zf[j]);
    this.drc = Float64Array.from({ length: nr }, (_, i) => this.rf[i + 1] - this.rf[i]);
    this.ring = Float64Array.from({ length: nr }, (_, i) => Math.PI * (this.rf[i + 1] ** 2 - this.rf[i] ** 2));
    this.vol = new Float64Array(nr * nz);
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) this.vol[i * nz + j] = this.ring[i] * this.dzc[j];
    this.T_in = inlet.T_C;
    this.w_in = wFromPv(inlet.RH * pSat(inlet.T_C));
    this.rhoD = rhoDry(this.T_in, this.w_in);
    this.rho0 = this.rhoD * (1 + this.w_in);
    this.mdotAir = this.rhoD * inlet.U * Math.PI * R * R;
    const dev = developedPipe(R, inlet.U, this.rc, this.rho0);
    let flux = 0; for (let i = 0; i < nr; i++) flux += dev.u[i] * this.ring[i];
    const sc = inlet.U * Math.PI * R * R / flux;
    this.uIn = dev.u.map(x => x * sc); this.nutIn = dev.nut; this.fDev = dev.f;
    this.uStar0 = Math.sqrt(dev.tauW / this.rho0);
    this.u = new Float64Array(nr * (nz + 1));
    for (let i = 0; i < nr; i++) for (let j = 0; j <= nz; j++) this.u[i * (nz + 1) + j] = this.uIn[i];
    this.v = new Float64Array((nr + 1) * nz);
    this.p = new Float64Array(nr * nz);
    this.nut = new Float64Array(nr * nz);
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) this.nut[i * nz + j] = this.nutIn[i];
    this.T = new Float64Array(nr * nz).fill(this.T_in);
    this.w = new Float64Array(nr * nz).fill(this.w_in);
    this.l = new Float64Array(nr * nz);
    this.h = new Float64Array(nr * nz).fill(hMoist(this.T_in, this.w_in));
    this.mistD0 = inlet.lwcKgM3 > 0 ? lognormalBins(inlet.mistMmd, inlet.mistGsd, c.nMistBins) : new Float64Array(0);
    this.mistM0 = this.mistD0.map(d => RHO_L * Math.PI * d ** 3 / 6);
    this.nb = this.mistD0.length;
    const lwcKg = inlet.lwcKgM3 / this.rhoD;
    this.mistN0 = this.mistM0.map(m => (lwcKg / Math.max(this.nb, 1)) / Math.max(m, 1e-300));
    const nc = nr * nz;
    this.N = new Float64Array(this.nb * nc); this.M = new Float64Array(this.nb * nc);
    for (let b = 0; b < this.nb; b++) for (let k = 0; k < nc; k++) { this.N[b * nc + k] = this.mistN0[b]; this.M[b * nc + k] = this.mistN0[b] * this.mistM0[b]; }
    this.hIn = this.h[0];
    let m0sum = 0; for (let b = 0; b < this.nb; b++) m0sum += this.M[b * nc];
    this.rhoRef = this.rho0 + this.rhoD * (this.nb ? m0sum : 0);
    this.ns = c.nSprayBins;
    this.sprayD0 = injectors.map(j => lognormalBins(j.dMmd, j.gsd ?? 1.5, this.ns));
    this.filmState = { T: new Float64Array(nz).fill(this.T_in), wet: new Uint8Array(nz), Gin: new Float64Array(nz), Gout: new Float64Array(nz), drain: 0, drainE: 0, ambientLossW: 0 };
    this.depM = new Float64Array(nz); this.depE = new Float64Array(nz);
    this.uStarZ = new Float64Array(nz).fill(this.uStar0);
  }

  private solver(ni: number, nj: number, extra = 0, film = false, perCell = 1): GridSolver {
    const key = `${ni}x${nj}x${perCell}+${film ? "f" : ""}`;
    let s = this.solvers.get(key);
    if (!s) {
      const n = perCell * ni * nj + (film ? nj : 0) + extra;
      const cellI = new Int32Array(n).fill(-1), cellJ = new Int32Array(n).fill(-1);
      for (let d = 0; d < perCell; d++) for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++) { const u = d * ni * nj + i * nj + j; cellI[u] = i; cellJ[u] = j; }
      if (film) for (let k = 0; k < nj; k++) { cellI[perCell * ni * nj + k] = ni - 1; cellJ[perCell * ni * nj + k] = k; }
      s = new GridSolver({ cellI, cellJ, ni, nj, periodicJ: false });
      this.solvers.set(key, s);
    }
    return s;
  }

  /** x = A \\ b as stonelab.gridsolve.solve: the frontal LU pivots statically, so on an ill-conditioned system
   * (the mist rows where a bin evaporates) check the residual and refine with the kept factorization. */
  private lin(s: GridSolver, A: CSC, b: Float64Array): Float64Array {
    const x = s.solve(A, b);
    const r = matVec(A, x), nrm = (v: Float64Array) => Math.sqrt(v.reduce((t, y) => t + y * y, 0));
    for (let k = 0; k < r.length; k++) r[k] = b[k] - r[k];
    if (nrm(r) <= 1e-9 * nrm(b)) return x;
    const dx = s.solve(A, r, true);
    for (let k = 0; k < x.length; k++) x[k] += dx[k];
    return x;
  }

  /** aP x = aT x(j+1) + aB x(j-1) + aN x(i+1) + aS x(i-1) + b on an (ni, nj) block (SprayCFD._solve5). */
  solve5(aP: Float64Array, aT: Float64Array, aB: Float64Array, aN: Float64Array, aS: Float64Array, b: Float64Array, ni: number, nj: number): Float64Array {
    return this.lin(this.solver(ni, nj), mat5(aP, aT, aB, aN, aS, ni, nj), b);
  }

  liquidInH(): Float64Array { return this.l; }
  liquidSuspended(): Float64Array {
    const nc = this.nr * this.nz, out = this.l.slice();
    for (let b = 0; b < this.nb; b++) for (let k = 0; k < nc; k++) out[k] += this.M[b * nc + k];
    return out;
  }
  /** suspended liquid whose weight the gas carries: the live field, or its under-relaxed copy (SprayCFD._buoyant_load) */
  buoyantLoad(): Float64Array { return this.loadB ?? this.liquidSuspended(); }
  diagnoseT(): Float64Array {
    for (let k = 0; k < this.T.length; k++) this.T[k] = (this.h[k] - this.w[k] * L0) / (CP_A + this.w[k] * CP_V + this.l[k] * CP_L);
    return this.T;
  }
  cellVelocity(): { uc: Float64Array; vc: Float64Array } {
    const nr = this.nr, nz = this.nz, uc = new Float64Array(nr * nz), vc = new Float64Array(nr * nz);
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
      uc[i * nz + j] = 0.5 * (this.u[i * (nz + 1) + j + 1] + this.u[i * (nz + 1) + j]);
      vc[i * nz + j] = 0.5 * (this.v[(i + 1) * nz + j] + this.v[i * nz + j]);
    }
    return { uc, vc };
  }

  updateTurbulence(relax = 0.5): void {
    const R = this.R, nr = this.nr, nz = this.nz;
    const { uc, vc } = this.cellVelocity();
    for (let j = 0; j < nz; j++) {
      const tw = MU_G * Math.abs(uc[(nr - 1) * nz + j]) / (R - this.rc[nr - 1]);
      this.uStarZ[j] = Math.sqrt(Math.max(tw, 1e-12) / this.rho0);
    }
    const dudr = gradient(uc, nr, nz, this.rc, 0);
    const dvdz = nz > 1 ? gradient(vc, nr, nz, this.zc, 1) : new Float64Array(nr * nz);
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
      const k = i * nz + j;
      const dudz = (this.u[i * (nz + 1) + j + 1] - this.u[i * (nz + 1) + j]) / this.dzc[j];
      const dvdr = (this.v[(i + 1) * nz + j] - this.v[i * nz + j]) / this.drc[i];
      const vr = vc[k] / this.rc[i];
      const S2 = 2 * (dudz * dudz + dvdr * dvdr + vr * vr) + (dudr[k] + dvdz[k]) ** 2;
      const lm = mixingLength(R - this.rc[i], R, this.uStarZ[j]);
      this.nut[k] = relax * lm * lm * Math.sqrt(S2) + (1 - relax) * this.nut[k];
    }
  }

  private muEff(): Float64Array { return this.nut.map(n => MU_G + this.rho0 * n); }

  /** Boussinesq body force per cell (N/m^3, +z) on the moist-air + suspended-liquid density. */
  private buoyancy(): Float64Array {
    const nc = this.nr * this.nz, fb = new Float64Array(nc);
    if (!this.cfg.buoyancy) return fb;
    const ls = this.buoyantLoad();
    for (let k = 0; k < nc; k++) {
      const d = (rhoDry(this.T[k], this.w[k]) * (1 + this.w[k]) + this.rhoD * ls[k]) - this.rhoRef;
      fb[k] = this.gDefault ? -d * G : d * this.gz;
    }
    return fb;
  }
  /** n_iter SIMPLE iterations with the current spray momentum sources (SprayCFD.simple). */
  simple(nIter: number): number[] {
    const { R, nr, nz, cfg: c, rho0, rf, rc, zc, dzc, drc, ring } = this;
    const src = this.src, resHist: number[] = [];
    const U1 = nz + 1;
    for (let it = 0; it < nIter; it++) {
      this.updateTurbulence();
      const mu = this.muEff();
      const u = this.u, v = this.v, p = this.p;
      const fb = this.buoyancy();
      // ---------------- u (z-faces j = 1..nz-1): an (nr, nz-1) system
      const nj = nz - 1, nu_ = nr * nj;
      const aT = new Float64Array(nu_), aB = new Float64Array(nu_), aN = new Float64Array(nu_), aS = new Float64Array(nu_), aP = new Float64Array(nu_), b = new Float64Array(nu_);
      const DoutArr = new Float64Array(nu_);
      for (let i = 0; i < nr - 1; i++) for (let jj = 0; jj < nj; jj++) {
        const J = jj + 1, dzu = zc[J] - zc[J - 1];
        const muRf = 0.25 * (mu[(i + 1) * nz + J - 1] + mu[(i + 1) * nz + J] + mu[i * nz + J - 1] + mu[i * nz + J]);
        DoutArr[i * nj + jj] = muRf * 2 * Math.PI * rf[i + 1] * dzu / (rc[i + 1] - rc[i]);
      }
      for (let i = 0; i < nr; i++) for (let jj = 0; jj < nj; jj++) {
        const J = jj + 1, k = i * nj + jj, A = ring[i], dzu = zc[J] - zc[J - 1];
        const FzTop = rho0 * 0.5 * (u[i * U1 + J] + u[i * U1 + J + 1]) * A;
        const FzBot = rho0 * 0.5 * (u[i * U1 + J - 1] + u[i * U1 + J]) * A;
        const vOut = 0.5 * (v[(i + 1) * nz + J - 1] + v[(i + 1) * nz + J]);
        const vIn = 0.5 * (v[i * nz + J - 1] + v[i * nz + J]);
        const FrOut = rho0 * vOut * 2 * Math.PI * rf[i + 1] * dzu;
        const FrIn = rho0 * vIn * 2 * Math.PI * rf[i] * dzu;
        const Dtop = mu[i * nz + J] * A / dzc[J], Dbot = mu[i * nz + J - 1] * A / dzc[J - 1];
        const Dout = DoutArr[k], Din = i > 0 ? DoutArr[(i - 1) * nj + jj] : 0;
        aT[k] = Dtop + Math.max(-FzTop, 0);
        aB[k] = Dbot + Math.max(FzBot, 0);
        aN[k] = i === nr - 1 ? 0 : Dout + Math.max(-FrOut, 0);
        aS[k] = i === 0 ? 0 : Din + Math.max(FrIn, 0);
        let ap = (Dtop + Math.max(FzTop, 0)) + (Dbot + Math.max(-FzBot, 0)) + (Dout + Math.max(FrOut, 0)) + (Din + Math.max(-FrIn, 0));
        if (i === nr - 1) ap += MU_G * 2 * Math.PI * R * dzu / (R - rc[nr - 1]) - Dout - Math.max(FrOut, 0);
        if (i === 0) ap -= Din + Math.max(-FrIn, 0);
        const volU = A * dzu;
        let bb = (p[i * nz + J - 1] - p[i * nz + J]) * A + 0.5 * (fb[i * nz + J - 1] + fb[i * nz + J]) * volU;
        if (src) {
          const Su = 0.5 * (src.Fz[i * nz + J - 1] + src.Fz[i * nz + J]), Cu = 0.5 * (src.Cz[i * nz + J - 1] + src.Cz[i * nz + J]);
          ap += Cu; bb += Su + Cu * src.uStar[i * U1 + J];
        }
        aP[k] = ap; b[k] = bb;
      }
      for (let i = 0; i < nr; i++) {
        b[i * nj] += aB[i * nj] * u[i * U1 + 0]; aB[i * nj] = 0;
        b[i * nj + nj - 1] += aT[i * nj + nj - 1] * u[i * U1 + nz]; aT[i * nj + nj - 1] = 0;
      }
      const aPr = aP.map(x => x / c.alphaU);
      for (let i = 0; i < nr; i++) for (let jj = 0; jj < nj; jj++) b[i * nj + jj] += (1 - c.alphaU) * aPr[i * nj + jj] * u[i * U1 + jj + 1];
      const un = this.solve5(aPr, aT, aB, aN, aS, b, nr, nj);
      const du = new Float64Array(nu_);
      for (let i = 0; i < nr; i++) for (let jj = 0; jj < nj; jj++) du[i * nj + jj] = ring[i] / aPr[i * nj + jj];
      // ---------------- v (r-faces i = 1..nr-1, all z cells): an (nr-1, nz) system
      const ni = nr - 1, nv = ni * nz;
      const aNv = new Float64Array(nv), aSv = new Float64Array(nv), aTv = new Float64Array(nv), aBv = new Float64Array(nv), aPv = new Float64Array(nv), bv = new Float64Array(nv);
      const Dt = new Float64Array(nv);
      for (let ii = 0; ii < ni; ii++) {
        const I = ii + 1, Av = Math.PI * (rc[I] ** 2 - rc[I - 1] ** 2);
        for (let j = 0; j < nz - 1; j++) {
          const muA = 0.5 * (mu[(I - 1) * nz + j] + mu[I * nz + j]), muB = 0.5 * (mu[(I - 1) * nz + j + 1] + mu[I * nz + j + 1]);
          Dt[ii * nz + j] = 0.5 * (muA + muB) * Av / (zc[j + 1] - zc[j]);
        }
      }
      for (let ii = 0; ii < ni; ii++) for (let j = 0; j < nz; j++) {
        const I = ii + 1, k = ii * nz + j;
        const Av = Math.PI * (rc[I] ** 2 - rc[I - 1] ** 2), dzv = dzc[j];
        const Fo = rho0 * 0.5 * (v[I * nz + j] + v[(I + 1) * nz + j]) * 2 * Math.PI * rc[I] * dzv;
        const Fi = rho0 * 0.5 * (v[(I - 1) * nz + j] + v[I * nz + j]) * 2 * Math.PI * rc[I - 1] * dzv;
        const wgt = (rf[I] - rc[I - 1]) / (rc[I] - rc[I - 1]);
        const uRf = (jj: number) => (1 - wgt) * u[(I - 1) * U1 + jj] + wgt * u[I * U1 + jj];
        const Ft = rho0 * uRf(j + 1) * Av, Fb = rho0 * uRf(j) * Av;
        const Do = mu[I * nz + j] * 2 * Math.PI * rc[I] * dzv / drc[I];
        const Di = mu[(I - 1) * nz + j] * 2 * Math.PI * rc[I - 1] * dzv / drc[I - 1];
        const muZf = 0.5 * (mu[(I - 1) * nz + j] + mu[I * nz + j]);
        const Dtk = Dt[k], Dbk = j > 0 ? Dt[k - 1] : 0;
        aNv[k] = ii === ni - 1 ? 0 : Do + Math.max(-Fo, 0);
        aSv[k] = ii === 0 ? 0 : Di + Math.max(Fi, 0);
        aTv[k] = j === nz - 1 ? 0 : Dtk + Math.max(-Ft, 0);
        aBv[k] = j === 0 ? 0 : Dbk + Math.max(Fb, 0);
        let ap = (Do + Math.max(Fo, 0)) + (Di + Math.max(-Fi, 0)) + (Dtk + Math.max(Ft, 0)) + (Dbk + Math.max(-Fb, 0));
        if (j === nz - 1) ap -= Dtk;
        if (j === 0) ap += muZf * Av / (0.5 * dzc[0]);
        ap += 2 * muZf * Av * dzv / rf[I] ** 2;
        let bb = (p[(I - 1) * nz + j] - p[I * nz + j]) * 2 * Math.PI * rf[I] * dzv;
        if (src) {
          const Sv = 0.5 * (src.Fr[(I - 1) * nz + j] + src.Fr[I * nz + j]), Cv = 0.5 * (src.Cr[(I - 1) * nz + j] + src.Cr[I * nz + j]);
          ap += Cv; bb += Sv + Cv * src.vStar[I * nz + j];
        }
        aPv[k] = ap; bv[k] = bb;
      }
      const aPvr = aPv.map(x => x / c.alphaU);
      for (let k = 0; k < nv; k++) bv[k] += (1 - c.alphaU) * aPvr[k] * v[(Math.floor(k / nz) + 1) * nz + (k % nz)];
      const vn = this.solve5(aPvr, aTv, aBv, aNv, aSv, bv, ni, nz);
      const dv = new Float64Array(nv);
      for (let ii = 0; ii < ni; ii++) for (let j = 0; j < nz; j++) dv[ii * nz + j] = 2 * Math.PI * rf[ii + 1] * dzc[j] / aPvr[ii * nz + j];
      // ---------------- pressure correction
      const us = u.slice(), vs = v.slice();
      for (let i = 0; i < nr; i++) for (let jj = 0; jj < nj; jj++) us[i * U1 + jj + 1] = un[i * nj + jj];
      for (let ii = 0; ii < ni; ii++) for (let j = 0; j < nz; j++) vs[(ii + 1) * nz + j] = vn[ii * nz + j];
      let mIn = 0, mLast = 0;
      for (let i = 0; i < nr; i++) { mIn += us[i * U1] * ring[i]; mLast += us[i * U1 + nz - 1] * ring[i]; }
      for (let i = 0; i < nr; i++) us[i * U1 + nz] = Math.abs(mLast) > 1e-12 ? us[i * U1 + nz - 1] * mIn / mLast : us[i * U1];
      const imb = new Float64Array(nr * nz);
      for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) imb[i * nz + j] = rho0 * ((us[i * U1 + j + 1] - us[i * U1 + j]) * ring[i]
        + vs[(i + 1) * nz + j] * 2 * Math.PI * rf[i + 1] * dzc[j] - vs[i * nz + j] * 2 * Math.PI * rf[i] * dzc[j]);
      const aTp = new Float64Array(nr * nz), aBp = new Float64Array(nr * nz), aNp = new Float64Array(nr * nz), aSp = new Float64Array(nr * nz);
      for (let i = 0; i < nr; i++) for (let jj = 0; jj < nj; jj++) { const val = rho0 * du[i * nj + jj] * ring[i]; aTp[i * nz + jj] = val; aBp[i * nz + jj + 1] = val; }
      for (let ii = 0; ii < ni; ii++) for (let j = 0; j < nz; j++) { const val = rho0 * dv[ii * nz + j] * 2 * Math.PI * rf[ii + 1] * dzc[j]; aNp[ii * nz + j] = val; aSp[(ii + 1) * nz + j] = val; }
      const aPp = new Float64Array(nr * nz);
      let apMax = 0;
      for (let k = 0; k < nr * nz; k++) { aPp[k] = aTp[k] + aBp[k] + aNp[k] + aSp[k]; apMax = Math.max(apMax, aPp[k]); }
      aPp[nr * nz - 1] += 1e3 * apMax;
      const pc = this.solve5(aPp, aTp, aBp, aNp, aSp, imb.map(x => -x), nr, nz);
      for (let i = 0; i < nr; i++) for (let jj = 0; jj < nj; jj++) { const J = jj + 1; us[i * U1 + J] += du[i * nj + jj] * (pc[i * nz + J - 1] - pc[i * nz + J]); }
      for (let ii = 0; ii < ni; ii++) for (let j = 0; j < nz; j++) { const I = ii + 1; vs[I * nz + j] += dv[ii * nz + j] * (pc[(I - 1) * nz + j] - pc[I * nz + j]); }
      mLast = 0; for (let i = 0; i < nr; i++) mLast += us[i * U1 + nz - 1] * ring[i];
      for (let i = 0; i < nr; i++) us[i * U1 + nz] = us[i * U1 + nz - 1] * mIn / mLast;
      this.u = us; this.v = vs;
      for (let k = 0; k < nr * nz; k++) this.p[k] = p[k] + c.alphaP * pc[k];
      let s = 0; for (const x of imb) s += Math.abs(x);
      resHist.push(s / (rho0 * mIn));
    }
    return resHist;
  }

  /** Upwind/central FV coefficients for a cell scalar (SprayCFD._scalar_operator), plus an optional drift: FzExtra
   * (nr, nz+1) at the z-faces, FrExtra (nr+1, nz) at the interior r-faces; gamMol (nr, nz): local molecular
   * transport (kg/m s) instead of rho_d D_MOL (the inlet face keeps the constant one). */
  scalarOperator(FzExtra: Float64Array | null = null, molecular = true, FrExtra: Float64Array | null = null, gamMol: Float64Array | null = null): ScalarOp {
    const { R, nr, nz, rf, rc, dzc, ring } = this;
    const rho0 = this.rhoD, U1 = nz + 1;
    const Fz = new Float64Array(nr * U1);
    for (let i = 0; i < nr; i++) for (let j = 0; j <= nz; j++) Fz[i * U1 + j] = rho0 * (this.u[i * U1 + j] + (FzExtra ? FzExtra[i * U1 + j] : 0)) * ring[i];
    const Dm = molecular ? D_MOL : 0;
    const GamIn = this.nut.map(n => rho0 * (Dm + n / SC_T));
    const Gam = gamMol ? this.nut.map((n, k) => gamMol[k] + rho0 * n / SC_T) : GamIn;
    const aT = new Float64Array(nr * nz), aB = new Float64Array(nr * nz), aN = new Float64Array(nr * nz), aS = new Float64Array(nr * nz), aP = new Float64Array(nr * nz);
    const inlet = new Float64Array(nr);
    for (let i = 0; i < nr; i++) {
      for (let j = 0; j < nz; j++) {
        const k = i * nz + j, Ft = Fz[i * U1 + j + 1], Fb = Fz[i * U1 + j];
        if (j < nz - 1) {
          const Dz = 0.5 * (Gam[k + 1] + Gam[k]) * ring[i] / (this.zc[j + 1] - this.zc[j]);
          aT[k] = Dz + Math.max(-Ft, 0); aP[k] += Dz + Math.max(Ft, 0);
        } else aP[k] += Math.max(Ft, 0);
        if (j > 0) {
          const Dz = 0.5 * (Gam[k] + Gam[k - 1]) * ring[i] / (this.zc[j] - this.zc[j - 1]);
          aB[k] = Dz + Math.max(Fb, 0); aP[k] += Dz + Math.max(-Fb, 0);
        } else {
          const Din = GamIn[i * nz] * ring[i] / (0.5 * dzc[0]);
          inlet[i] = Din + Math.max(Fb, 0);
          aP[k] += Din + Math.max(-Fb, 0);
        }
      }
    }
    for (let i = 0; i < nr - 1; i++) for (let j = 0; j < nz; j++) {
      const k = i * nz + j, kn = (i + 1) * nz + j;
      const vf = this.v[(i + 1) * nz + j] + (FrExtra ? FrExtra[(i + 1) * nz + j] : 0);
      const Fo = rho0 * vf * 2 * Math.PI * rf[i + 1] * dzc[j];
      const Dr = 0.5 * (Gam[kn] + Gam[k]) * 2 * Math.PI * rf[i + 1] * dzc[j] / (rc[i + 1] - rc[i]);
      aN[k] = Dr + Math.max(-Fo, 0); aP[k] += Dr + Math.max(Fo, 0);
      aS[kn] = Dr + Math.max(Fo, 0); aP[kn] += Dr + Math.max(-Fo, 0);
    }
    const kwall = gamMol ? dzc.map((d, j) => 2 * Math.PI * R * d * gamMol[(nr - 1) * nz + j] / (R - rc[nr - 1]))
      : dzc.map(d => 2 * Math.PI * R * d * rho0 * D_MOL / (R - rc[nr - 1]));
    return { aP, aT, aB, aN, aS, inlet, kwall, Fz };
  }

  /** Mean drop radius of mist bin b per cell (SprayCFD._mist_radius). */
  mistRadius(b: number): Float64Array {
    const nc = this.nr * this.nz, a = new Float64Array(nc);
    for (let k = 0; k < nc; k++) a[k] = Math.max((this.M[b * nc + k] / Math.max(this.N[b * nc + k], 1e-300) / (RHO_L * 4 / 3 * Math.PI)) ** (1 / 3), 1e-8);
    return a;
  }

  /** w, h, the drop and film temperatures and the suspended liquids (mist bins, fog) in one implicit system, then
   * the mist numbers (SprayCFD.solve_scalars). */
  solveScalars(sweeps = 2): void {
    const { nr, nz, nb } = this, nc = nr * nz, rho0 = this.rhoD, vol = this.vol, c = this.cfg;
    const op0 = this.scalarOperator();
    const { aP: aP0, aT, aB, aN, aS, inlet, kwall, Fz } = op0;
    const src = this.src, ccn = this.inlet.ccnPerM3 ?? 3e8;
    const U1 = nz + 1;
    for (let sw = 0; sw < sweeps; sw++) {
      const T = this.diagnoseT().slice();
      const rd = T.map((t, k) => rhoDry(t, this.w[k]));
      const D = T.map(vaporDiffusivity);
      // ---- mist transport operators (settling drift, scavenging, deposition) per bin, lagged state
      const mops: MistOp[] = [];
      const scavSplit: { KF: Float64Array; Kct: Float64Array }[] = [];
      const aM: Float64Array[] = [];
      if (nb) {
        this.vsFace = [];
        for (let b = 0; b < nb; b++) {
          const ak = this.mistRadius(b);
          aM.push(ak);
          const vs = ak.map(a => terminalVelocity(a) * (this.gDefault ? 1 : -this.gz / G));
          const vsFace = new Float64Array(nr * U1);
          for (let i = 0; i < nr; i++) {
            vsFace[i * U1] = vs[i * nz]; vsFace[i * U1 + nz] = vs[i * nz + nz - 1];
            for (let j = 1; j < nz; j++) vsFace[i * U1 + j] = 0.5 * (vs[i * nz + j] + vs[i * nz + j - 1]);
            // in the sublayer the gas is slower than the settling speed: drops keep drifting up at >= 20% of the gas velocity
            for (let j = 0; j <= nz; j++) { const uu = this.u[i * U1 + j]; if (uu > 0) vsFace[i * U1 + j] = Math.min(vsFace[i * U1 + j], 0.8 * uu); }
          }
          this.vsFace.push(vsFace);
          const vph = c.mistPhoresis ? this.phoreticDrift(ak) : null;
          const op = this.scalarOperator(vsFace.map(x => -x), false, vph);
          let ksc: Float64Array;
          if (src && c.mistScavengeFate) {
            const r = this.scavengeRate(ak, true);
            ksc = r.K;
            scavSplit.push({ KF: r.KF!.map((x, t) => rho0 * x * vol[t % nc]), Kct: r.Kct!.map((x, t) => rho0 * x * vol[t % nc]) });
          } else ksc = src ? this.scavengeRate(ak).K : new Float64Array(nc);
          const kdep = this.mistDeposition(ak);
          if (vph) for (let j = 0; j < nz; j++) kdep[(nr - 1) * nz + j] += rho0 * Math.max(vph[nr * nz + j], 0) * 2 * Math.PI * this.R * this.dzc[j];
          mops.push({ op, kscV: ksc.map((x, k) => rho0 * x * vol[k]), kdep });
        }
      }
      // ---- mist exchange linearization (wet-bulb sensitivity)
      const liq: Liquid[] = [];
      for (let b = 0; b < nb; b++) {
        const coef = new Float64Array(nc), wsEff = new Float64Array(nc), wsT = new Float64Array(nc);
        for (let k = 0; k < nc; k++) {
          const am = aM[b][k];
          const vt = terminalVelocity(am);
          const [nu, sh] = transferNumbers(am, vt, rd[k]);
          const Td = wetBulb(am, 0, T[k], this.w[k], nu, sh, 5);
          const [md] = dropRates(am, 0, Td, T[k], this.w[k], nu, sh);
          const g = 2 * Math.PI * am * sh * D[k] * rd[k];
          const beta = latent(Td) * dpSatDT(Td) / (R_V * (Td + 273.15)) / rd[k] * g / (2 * Math.PI * am * nu * K_G);
          const ge = g / (1 + beta);
          wsEff[k] = this.w[k] - md / Math.max(ge, 1e-300);
          coef[k] = rho0 * this.N[b * nc + k] * ge * vol[k];
          wsT[k] = dpSatDT(Td) / (R_V * (Td + 273.15)) / rd[k];
        }
        const { op, kscV, kdep } = mops[b];
        const bM = new Float64Array(nc);
        for (let i = 0; i < nr; i++) bM[i * nz] += op.inlet[i] * this.mistN0[b] * this.mistM0[b];
        liq.push({ A: { aP: op.aP.map((x, k) => x + kscV[k] + kdep[k]), aT: op.aT, aB: op.aB, aN: op.aN, aS: op.aS }, b: bM, c: coef, ws: wsEff, wsT,
          X: this.M.slice(b * nc, (b + 1) * nc), inH: false });
      }
      // ---- fog
      {
        const fcoef = new Float64Array(nc), wsf = new Float64Array(nc), wsTf = new Float64Array(nc);
        for (let k = 0; k < nc; k++) {
          const Sat = this.w[k] / wSat(T[k]);
          const fogOn = this.l[k] > 1e-9 || Sat > 1 + S_ACT;
          const rF = Math.max((3 * rho0 * this.l[k] / (4 * Math.PI * RHO_L * ccn)) ** (1 / 3), R_FOG0);
          const Tfg = wetBulb(rF, 0, T[k], this.w[k], 2, 2, 4);
          const [mf] = dropRates(rF, 0, Tfg, T[k], this.w[k], 2, 2);
          const gf = 2 * Math.PI * rF * 2 * D[k] * rd[k];
          const betaf = latent(Tfg) * dpSatDT(Tfg) / (R_V * (Tfg + 273.15)) / rd[k] * gf / (2 * Math.PI * rF * 2 * K_G);
          const gfe = gf / (1 + betaf);
          wsf[k] = this.w[k] - mf / Math.max(gfe, 1e-300);
          fcoef[k] = fogOn ? ccn * gfe * vol[k] : 0;
          wsTf[k] = dpSatDT(Tfg) / (R_V * (Tfg + 273.15)) / rd[k];
        }
        liq.push({ A: { aP: aP0, aT, aB, aN, aS }, b: new Float64Array(nc), c: fcoef, ws: wsf, wsT: wsTf, X: this.l.slice(), inH: true });
      }
      // ---- vapor + enthalpy (+ drop, film temperature, + suspended liquid): one implicit system
      const bw = new Float64Array(nc), bh = new Float64Array(nc);
      for (let i = 0; i < nr; i++) { bw[i * nz] += inlet[i] * this.w_in; bh[i * nz] += inlet[i] * this.hIn; }
      // mist caught by drops that then evaporate becomes vapour (lagged one sweep); its liquid enthalpy enters h
      const sev = this.scavEvap;
      if (sev && nb && c.mistScavengeFate) {
        let s = 0, sE = 0;
        for (let k = 0; k < nc; k++) { bw[k] += sev[k]; bh[k] += sev[k] * CP_L * T[k]; s += sev[k]; sE += sev[k] * CP_L * T[k]; }
        this.scavEvapApplied = s; this.scavEvapAppliedE = sE;
      } else { this.scavEvapApplied = 0; this.scavEvapAppliedE = 0; }
      let QT: Op5 | null = null;
      if (nb) {
        // the mist's sensible heat: mist carried in from a warmer cell gives that heat to the gas here (implicit in T)
        const q = this.mistHeatOperator(mops);
        QT = q.Q;
        for (let k = 0; k < nc; k++) bh[k] += q.b[k];
      }
      let out: { wn: Float64Array; hn: Float64Array; Xn: Float64Array[]; rates: Float64Array[] };
      if (c.molecularProps === "local") {
        const { opw, oph, Xh } = this.localOperators(T);
        out = this.coupledSolve(opw.aP, bw, oph.aP, bh, opw.aT, opw.aB, opw.aN, opw.aS, opw.kwall, liq, T, QT, oph, oph.kwall, Xh);
      } else if (c.molecularProps === "constant") {
        out = this.coupledSolve(aP0, bw, aP0.slice(), bh, aT, aB, aN, aS, kwall, liq, T, QT);
      } else throw new Error(`molecularProps ${c.molecularProps}: 'constant' or 'local'`);
      const bounded = this.boundScalars(out.wn, out.hn);
      this.w = bounded.w;
      this.l = out.Xn[out.Xn.length - 1].map(x => Math.max(x, 0));
      // ---- mist
      if (nb) {
        this.scav = new Float64Array(nb * nc);
        const mistCond = new Float64Array(nc);
        let mistDep: Float64Array = new Float64Array(nz);
        for (let b = 0; b < nb; b++) {
          const { op, kscV, kdep } = mops[b];
          const bN = new Float64Array(nc);
          for (let i = 0; i < nr; i++) bN[i * nz] += op.inlet[i] * this.mistN0[b];
          const Nn = this.solve5(op.aP.map((x, k) => x + kscV[k] + kdep[k]), op.aT, op.aB, op.aN, op.aS, bN, nr, nz).map(x => Math.max(x, 0));
          const Mn = out.Xn[b].map(x => Math.max(x, 0));
          for (let k = 0; k < nc; k++) {
            this.scav[b * nc + k] = kscV[k] * Mn[k];
            mistDep[k % nz] += kdep[k] * Mn[k];
            mistCond[k] += out.rates[b][k];
            // drops evaporated below A_MIST_MIN are gone: their number goes with them
            this.N[b * nc + k] = Math.min(Nn[k], Mn[k] / (RHO_L * 4 / 3 * Math.PI * A_MIST_MIN ** 3));
          }
          this.M.set(Mn, b * nc);
        }
        this.mistCond = mistCond;
        // deposited mist joins the wall film (at the near-wall gas temperature)
        this.mistDepOwn = mistDep.slice();
        let mistDepE = mistDep.map((d, j) => d * CP_L * this.T[(nr - 1) * nz + j]);
        if (scavSplit.length) {
          // scavenged mist follows its collectors: per fate, kg/s per cell
          const nCls = src!.collA.length;
          const sF = new Float64Array(N_FATES * nc), topC = new Float64Array(nCls);
          scavSplit.forEach(({ KF, Kct }, b) => {
            for (let f = 0; f < N_FATES; f++) for (let k = 0; k < nc; k++) sF[f * nc + k] += KF[f * nc + k] * this.M[b * nc + k];
            for (let cl = 0; cl < nCls; cl++) { let s = 0; for (let k = 0; k < nc; k++) s += Kct[cl * nc + k] * this.M[b * nc + k]; topC[cl] += s; }
          });
          this.scavByFate = sF; this.scavTopCls = topC;
          // caught by drops that hit the wall: into the film at the capture height
          const fw = FATES.indexOf("wall") * nc;
          mistDep = mistDep.slice(); mistDepE = mistDepE.slice();
          for (let k = 0; k < nc; k++) { mistDep[k % nz] += sF[fw + k]; mistDepE[k % nz] += sF[fw + k] * CP_L * this.T[k]; }
          const fe = FATES.indexOf("evaporated") * nc;
          this.scavEvap = sF.slice(fe, fe + nc);
        } else { this.scavByFate = null; this.scavTopCls = null; this.scavEvap = null; }
        this.mistDep = mistDep;
        this.mistDepE = mistDepE;
      }
      this.h = bounded.h;
      this.diagnoseT();
    }
    this.Fz = Fz;
  }

  /** (w operator, h operator, X) for molecularProps "local" (SprayCFD._local_operators): vapor diffuses with
   * rho_d(T, w) D_v(T), heat with k(T, x_v) / cp_m; X adds the vapor enthalpy h_v (Gamma_w - Gamma_h) grad w back,
   * face by face, as 5-point coefficients on w in the h rows (X x)_P = sum_f c_f (w_P - w_nb). */
  localOperators(T: Float64Array): { opw: ScalarOp; oph: ScalarOp; Xh: { dg: Float64Array; cT: Float64Array; cB: Float64Array; cN: Float64Array; cS: Float64Array } } {
    const { nr, nz } = this, nc = nr * nz;
    const gw = new Float64Array(nc), gh = new Float64Array(nc), hv = new Float64Array(nc);
    for (let k = 0; k < nc; k++) {
      const w = this.w[k];
      gw[k] = rhoDry(T[k], w) * vaporDiffusivity(T[k]);
      const xv = pvFromW(w) / P_ATM, TK = T[k] + 273.15;
      const kMix = (1 - xv) * 0.0241 * (TK / 273.15) ** 0.9 + xv * (1.0e-4 * TK - 0.0124);
      gh[k] = kMix / (CP_A + w * CP_V);
      hv[k] = L0 + CP_V * T[k];
    }
    const opw = this.scalarOperator(null, true, null, gw), oph = this.scalarOperator(null, true, null, gh);
    const dg = new Float64Array(nc), cT = new Float64Array(nc), cB = new Float64Array(nc), cN = new Float64Array(nc), cS = new Float64Array(nc);
    for (let i = 0; i < nr - 1; i++) for (let j = 0; j < nz; j++) {      // radial faces i | i+1
      const k = i * nz + j, kn = k + nz;
      const cc = 0.5 * (hv[k] + hv[kn]) * (opw.aN[k] - oph.aN[k]);
      dg[k] += cc; cN[k] += cc; dg[kn] += cc; cS[kn] += cc;
    }
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz - 1; j++) {      // axial faces j | j+1
      const k = i * nz + j, kt = k + 1;
      const cc = 0.5 * (hv[k] + hv[kt]) * (opw.aT[k] - oph.aT[k]);
      dg[k] += cc; cT[k] += cc; dg[kt] += cc; cB[kt] += cc;
    }
    this.hvWall = Float64Array.from({ length: nz }, (_, j) => hv[(nr - 1) * nz + j]);
    return { opw, oph, Xh: { dg, cT, cB, cN, cS } };
  }

  /** (Q, b): the heat the mist gives the gas, W per cell, = b - Q T (SprayCFD._mist_heat_operator): liquid carried in
   * from each neighbour (the FV links of that bin's operator, lagged M) arrives at the neighbour's temperature. */
  mistHeatOperator(mops: MistOp[]): { Q: Op5; b: Float64Array } {
    const { nr, nz } = this, nc = nr * nz;
    const cT = new Float64Array(nc), cB = new Float64Array(nc), cN = new Float64Array(nc), cS = new Float64Array(nc), dg = new Float64Array(nc);
    const b = new Float64Array(nc);
    mops.forEach(({ op }, bin) => {
      const M = (i: number, j: number) => this.M[bin * nc + i * nz + j];
      for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
        const k = i * nz + j;
        if (j < nz - 1) cT[k] += op.aT[k] * M(i, j + 1);
        if (j > 0) cB[k] += op.aB[k] * M(i, j - 1);
        if (i < nr - 1) cN[k] += op.aN[k] * M(i + 1, j);
        if (i > 0) cS[k] += op.aS[k] * M(i - 1, j);
      }
      for (let i = 0; i < nr; i++) {
        const mIn = op.inlet[i] * this.mistN0[bin] * this.mistM0[bin];
        dg[i * nz] += mIn;
        b[i * nz] += CP_L * mIn * this.T_in;
      }
    });
    for (let k = 0; k < nc; k++) dg[k] += cT[k] + cB[k] + cN[k] + cS[k];
    return { Q: { aP: dg.map(x => CP_L * x), aT: cT.map(x => CP_L * x), aB: cB.map(x => CP_L * x), aN: cN.map(x => CP_L * x), aS: cS.map(x => CP_L * x) }, b };
  }

  /** [in, back, out] kg/s per ring of a cell scalar X through the inlet and outlet faces, exactly as the FV operator
   * moves it (SprayCFD._boundary_flux). */
  boundaryFlux(X: Float64Array, Xin: number, extra: Float64Array | null = null, molecular = true): [Float64Array, Float64Array, Float64Array] {
    const { nr, nz, rhoD: rd, ring } = this, U1 = nz + 1;
    const fin = new Float64Array(nr), back = new Float64Array(nr), out = new Float64Array(nr);
    for (let i = 0; i < nr; i++) {
      const Gam = rd * ((molecular ? D_MOL : 0) + this.nut[i * nz] / SC_T);
      const Din = Gam * ring[i] / (0.5 * this.dzc[0]);
      const Fb = rd * (this.u[i * U1] + (extra ? extra[i * U1] : 0)) * ring[i];
      const Ft = rd * (this.u[i * U1 + nz] + (extra ? extra[i * U1 + nz] : 0)) * ring[i];
      fin[i] = (Din + Math.max(Fb, 0)) * Xin; back[i] = (Din + Math.max(-Fb, 0)) * X[i * nz]; out[i] = Math.max(Ft, 0) * X[i * nz + nz - 1];
    }
    return [fin, back, out];
  }

  /** Temperature at which the inlet air, evaporating water, saturates (h conserved) (SprayCFD._adiabatic_saturation_T). */
  adiabaticSaturationT(): number {
    const Ti = this.T_in, wi = this.w_in;
    if (wi >= wSat(Ti)) return Ti;
    const h0 = hMoist(Ti, wi);
    let lo = -40, hi = Ti;
    for (let k = 0; k < 60; k++) {
      const Tm = 0.5 * (lo + hi), ws = wSat(Tm);
      if (hMoist(Tm, ws) - (ws - wi) * CP_L * Tm > h0) hi = Tm; else lo = Tm;
    }
    return 0.5 * (lo + hi);
  }

  /** [T_lo, T_hi, w_lo, w_hi]: the states the gas can physically reach (SprayCFD._scalar_envelope). */
  scalarEnvelope(): [number, number, number, number] {
    const c = this.cfg;
    const Ts = [this.T_in, ...this.inj.filter(j => j.flowKgS > 0).map(j => j.T_C), ...(c.wallU > 0 ? [c.TAmb] : []), this.adiabaticSaturationT()];
    const Tlo = Math.min(...Ts) - 0.5, Thi = Math.max(...Ts) + 0.5;
    let lIn = 0; for (let b = 0; b < this.nb; b++) lIn += this.M[b * this.nr * this.nz];
    return [Tlo, Thi, 0.5 * Math.min(this.w_in, wSat(Tlo)), 1.1 * Math.max(this.w_in + lIn, wSat(Thi))];
  }

  /** The coupled solve held inside the physical envelope; counts the cells it moved (SprayCFD._bound_scalars). */
  boundScalars(w: Float64Array, h: Float64Array): { w: Float64Array; h: Float64Array } {
    const [Tlo, Thi, wlo, whi] = this.scalarEnvelope();
    const lq = this.liquidInH();
    let nBad = 0;
    const wo = w.slice(), ho = h.slice();
    for (let k = 0; k < w.length; k++) {
      const T = (h[k] - w[k] * L0) / (CP_A + w[k] * CP_V + lq[k] * CP_L);
      const bad = !Number.isFinite(T) || !Number.isFinite(w[k]) || T < Tlo || T > Thi || w[k] < wlo || w[k] > whi;
      if (!bad) continue;
      nBad++;
      const wb = Math.min(Math.max(Number.isFinite(w[k]) ? w[k] : this.w[k], wlo), whi);
      const Tb = Math.min(Math.max(Number.isFinite(T) ? T : this.T[k], Tlo), Thi);
      wo[k] = wb; ho[k] = hMoist(Tb, wb, lq[k]);
    }
    this.nBounded += nBad;
    return nBad ? { w: wo, h: ho } : { w, h };
  }

  /** Gas w and h, the spray's Eulerian drop temperature, the suspended liquids (mist bins, fog) and the wall-film
   * temperature in one sparse system (SprayCFD._coupled_solve). Each liquid L exchanges X = c (w - w_s(T)) with the
   * vapor; where it evaporates the rate is taken proportional to the liquid there (product rule about the lagged
   * state), so no more evaporates than is there, and the same X leaves the vapor row and enters the liquid row.
   * Mist is not in h: the liquid enthalpy cp_l T X it takes from h is in the h row. Unknowns, block by block:
   * w, h (, drop T), the liquids, then the film along the last row. */
  coupledSolve(aPw: Float64Array, bw: Float64Array, aPh: Float64Array, bh: Float64Array, aT: Float64Array, aB: Float64Array, aN: Float64Array, aS: Float64Array,
               kwall: Float64Array, liq: Liquid[], Tl: Float64Array, QT: Op5 | null, nbH: Op5 | null = null, kwallH: Float64Array | null = null,
               Xh: { dg: Float64Array; cT: Float64Array; cB: Float64Array; cN: Float64Array; cS: Float64Array } | null = null):
    { wn: Float64Array; hn: Float64Array; Xn: Float64Array[]; rates: Float64Array[] } {
    const src = this.src, { nr, nz } = this, n = nr * nz;
    const fs = this.filmState, U = this.cfg.wallU, Ta = this.cfg.TAmb;
    const kwH0 = kwallH ?? kwall;
    const perim = this.dzc.map(d => 2 * Math.PI * this.R * d);
    const wet = fs.wet;
    const widx = (k: number) => (nr - 1) * nz + k;
    const TfRef = fs.T;
    const cpmCell = this.w.map((w, k) => CP_A + w * CP_V + this.l[k] * CP_L);
    // coolant-side conductance seen by the film surface: wallU, or with filmResistance the film's conduction in series
    const Uc = new Float64Array(nz).fill(U);
    if (this.cfg.filmResistance && U > 0) {
      const gf = Math.hypot(...this.gravity);
      for (let k = 0; k < nz; k++) {
        const [hf] = filmConductance(fs.Gout[k], 2 * Math.PI * this.R, TfRef[k], Math.max(gf, 1e-6));
        Uc[k] = Number.isFinite(hf) ? 1 / (1 / U + 1 / hf) : U;
      }
    }
    const wwRef = new Float64Array(nz), wwp = new Float64Array(nz), hwRef = new Float64Array(nz), hwp = new Float64Array(nz);
    const kwW = new Float64Array(nz), kwH = new Float64Array(nz), actH = new Uint8Array(nz), cx = new Float64Array(nz);
    const mdep0 = this.mistDep ?? new Float64Array(nz);
    for (let k = 0; k < nz; k++) {
      const wsF = wSat(TfRef[k]), wspF = dpSatDT(TfRef[k]) * 0.622 * P_ATM / (P_ATM - pSat(TfRef[k])) ** 2;
      const wN = this.w[widx(k)];
      wwRef[k] = wet[k] ? wsF : wN;
      wwp[k] = wet[k] ? wspF : 0;
      hwRef[k] = hMoist(TfRef[k], wwRef[k]);
      hwp[k] = CP_A + wwRef[k] * CP_V + (L0 + CP_V * TfRef[k]) * wwp[k];
      let fwet = 1;
      if (this.cfg.filmMinWetting > 0) fwet = Math.min(Math.max(fs.Gout[k] / (this.cfg.filmMinWetting * 2 * Math.PI * this.R), 0.05), 1);
      // dry-out: an evaporating film cannot give off more than reaches it (film from above + deposit)
      const dem = kwall[k] * fwet * (wN - wsF);
      const sup = fs.Gin[k] + this.depM[k] + mdep0[k];
      if (wet[k] && dem < 0) fwet *= Math.min(Math.max(sup / Math.max(-dem, 1e-300), 0), 1);
      actH[k] = wet[k] || U > 0 ? 1 : 0;
      kwW[k] = wet[k] ? kwall[k] * fwet : 0;
      kwH[k] = actH[k] ? kwH0[k] * (wet[k] ? fwet : 1) : 0;
      // local molecular properties: the vapor's enthalpy crosses the wall half-cell at the vapor's conductance
      cx[k] = Xh && wet[k] ? this.hvWall![k] * (kwW[k] - kwH[k]) : 0;
    }
    const spray = src !== null && src.phi !== undefined;
    const npc = spray ? 3 : 2, nl = liq.length;
    const fo = (npc + nl) * n;      // film offset
    const N = fo + nz;
    const B = new SparseBuilder(N, (14 + 4 * nl) * n);
    const rw = bw.slice(), rh = bh.slice();
    const add5 = (row: number, col: number, o: Op5, scale = 1) => {
      for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
        const k = i * nz + j;
        B.add(row + k, col + k, scale * o.aP[k]);
        if (j < nz - 1) B.add(row + k, col + k + 1, -scale * o.aT[k]);
        if (j > 0) B.add(row + k, col + k - 1, -scale * o.aB[k]);
        if (i < nr - 1) B.add(row + k, col + k + nz, -scale * o.aN[k]);
        if (i > 0) B.add(row + k, col + k - nz, -scale * o.aS[k]);
      }
    };
    add5(0, 0, { aP: aPw, aT, aB, aN, aS });
    add5(n, n, { aP: aPh, ...(nbH ? { aT: nbH.aT, aB: nbH.aB, aN: nbH.aN, aS: nbH.aS } : { aT, aB, aN, aS }) });
    for (let k = 0; k < nz; k++) {
      B.add(widx(k), widx(k), kwW[k]); B.add(n + widx(k), n + widx(k), kwH[k]);
      rw[widx(k)] += kwW[k] * (wwRef[k] - wwp[k] * TfRef[k]);
      rh[widx(k)] += kwH[k] * (hwRef[k] - hwp[k] * TfRef[k]);
      if (Xh) rh[widx(k)] += cx[k] * (wwRef[k] - wwp[k] * TfRef[k]);
    }
    // film rows: Gin cp T_{k+1} + depE + kw_h (h_N - h_w(T_k)) - Uc P (T_k - Ta) = Gout cp T_k, vap live (product rule)
    const dep = this.depM.map((d, k) => d + mdep0[k]);
    const Gin = fs.Gin;
    const vapS = new Float64Array(nz), on = new Uint8Array(nz), akk = new Float64Array(nz);
    for (let k = 0; k < nz; k++) {
      vapS[k] = kwW[k] * (this.w[widx(k)] - wwRef[k]);
      akk[k] = (Gin[k] + dep[k]) * CP_L + kwH[k] * hwp[k] + Uc[k] * perim[k] + CP_L * vapS[k] - CP_L * TfRef[k] * kwW[k] * wwp[k] + cx[k] * wwp[k];
      on[k] = (actH[k] || fs.Gout[k] > 0 || dep[k] > 0) && akk[k] > 1e-9 ? 1 : 0;
    }
    const depE = this.depE.map((d, k) => d + (this.mistDepE ? this.mistDepE[k] : 0));
    const rf_ = new Float64Array(nz);
    for (let k = 0; k < nz; k++) {
      B.add(fo + k, fo + k, on[k] ? akk[k] : 1);
      if (k < nz - 1 && on[k] && on[k + 1] && Gin[k] > 0) B.add(fo + k, fo + k + 1, -Gin[k] * CP_L);
      rf_[k] = on[k] ? depE[k] + Uc[k] * perim[k] * Ta - kwH[k] * (hwRef[k] - hwp[k] * TfRef[k]) + CP_L * TfRef[k] * kwW[k] * (wwRef[k] - wwp[k] * TfRef[k])
        + CP_L * vapS[k] * TfRef[k] - cx[k] * (wwRef[k] - wwp[k] * TfRef[k])
        : this.T[widx(k)];
      if (on[k]) { B.add(fo + k, n + widx(k), -kwH[k]); B.add(fo + k, widx(k), CP_L * TfRef[k] * kwW[k] - cx[k]); }
      B.add(widx(k), fo + k, -kwW[k] * wwp[k]);
      B.add(n + widx(k), fo + k, -kwH[k] * hwp[k] - cx[k] * wwp[k]);
    }
    let rhsD: Float64Array | null = null, sp: { A: Float64Array; Bu: Float64Array; cpm: Float64Array; TdRef: Float64Array; wsRef: Float64Array; wsp: Float64Array; hv: Float64Array; dfw: Float64Array; dfh: Float64Array } | null = null;
    if (spray) {
      const s = src!;
      const A = s.Au, Bu = s.Bu, Cap = s.Cap;
      const cpm = new Float64Array(n), TgS = new Float64Array(n), TdRef = new Float64Array(n), wsRef = new Float64Array(n), wsp = new Float64Array(n), hv = new Float64Array(n), Lat = new Float64Array(n);
      for (let k = 0; k < n; k++) {
        cpm[k] = CP_A + s.wStar[k] * CP_V + this.l[k] * CP_L;
        TgS[k] = (s.hStar[k] - s.wStar[k] * L0) / cpm[k];
        TdRef[k] = Cap[k] > 0 ? s.CapT[k] / Math.max(Cap[k], 1e-300) : TgS[k];
        wsRef[k] = wSat(TdRef[k]);
        wsp[k] = dpSatDT(TdRef[k]) * 0.622 * P_ATM / (P_ATM - pSat(TdRef[k])) ** 2;
        hv[k] = L0 + CP_V * TgS[k];
        Lat[k] = latent(TdRef[k]);
      }
      const phi = s.phi;
      const outtot = new Float64Array(n);
      for (let i = 0; i < n; i++) { let t = 0; for (let p = phi.rowPtr[i]; p < phi.rowPtr[i + 1]; p++) t += phi.val[p]; outtot[i] = t + s.out[i]; }
      const has = new Uint8Array(n);
      for (let k = 0; k < n; k++) has[k] = outtot[k] + Bu[k] > 1e-12 ? 1 : 0;
      // Ddrop = diag(diagD) - diag(has) phi^T, built twice: alone (Td_E) and inside K
      const D1 = new SparseBuilder(n, 8 * n);
      const dd = 2 * n;
      for (let k = 0; k < n; k++) {
        const dg = has[k] ? outtot[k] + Bu[k] + Lat[k] * A[k] * wsp[k] : 1;
        D1.add(k, k, dg); B.add(dd + k, dd + k, dg);
      }
      for (let i = 0; i < n; i++) for (let p = phi.rowPtr[i]; p < phi.rowPtr[i + 1]; p++) {
        const j = phi.col[p];        // phi[i, j]: flux from i to j -> row j, column i
        if (!has[j]) continue;
        D1.add(j, i, -phi.val[p]); B.add(dd + j, dd + i, -phi.val[p]);
      }
      rhsD = new Float64Array(n);
      const rhsE = new Float64Array(n);
      for (let k = 0; k < n; k++) {
        const cst = Lat[k] * A[k] * (wsRef[k] - wsp[k] * TdRef[k]);
        rhsD[k] = has[k] ? s.injT[k] - cst : TdRef[k];
        rhsE[k] = rhsD[k] + (has[k] ? Bu[k] * TgS[k] + Lat[k] * A[k] * s.wStar[k] : 0);
      }
      const TdE = this.lin(this.solver(nr, nz), D1.toCSC(), rhsE);
      const dfw = new Float64Array(n), dfh = new Float64Array(n);
      for (let k = 0; k < n; k++) {
        const SvE = A[k] * (wsRef[k] + wsp[k] * (TdE[k] - TdRef[k]) - s.wStar[k]);
        const ShE = Bu[k] * (TdE[k] - TgS[k]) + hv[k] * SvE;
        dfw[k] = s.Sw[k] - SvE; dfh[k] = s.Sh[k] - ShE;
        B.add(k, k, A[k]);
        B.add(n + k, n + k, Bu[k] / cpm[k]);
        B.add(n + k, k, -Bu[k] * L0 / cpm[k] + hv[k] * A[k]);
        B.add(k, dd + k, -A[k] * wsp[k]);
        B.add(n + k, dd + k, -Bu[k] - hv[k] * A[k] * wsp[k]);
        if (has[k]) { B.add(dd + k, k, Bu[k] * L0 / cpm[k] - Lat[k] * A[k]); B.add(dd + k, n + k, -Bu[k] / cpm[k]); }
        rw[k] += A[k] * (wsRef[k] - wsp[k] * TdRef[k]) + dfw[k];
        rh[k] += hv[k] * A[k] * (wsRef[k] - wsp[k] * TdRef[k]) + dfh[k];
      }
      sp = { A, Bu, cpm, TdRef, wsRef, wsp, hv, dfw, dfh };
    }
    if (Xh) {
      // the vapor enthalpy's diffusion at the vapor's rate: interior faces + the wall half-cell, on w in the h rows
      add5(n, 0, { aP: Xh.dg, aT: Xh.cT, aB: Xh.cB, aN: Xh.cN, aS: Xh.cS });
      for (let k = 0; k < nz; k++) B.add(n + widx(k), widx(k), cx[k]);
    }
    // ---------------- suspended liquids: X = cw w + ch h + lam L + x0
    const rL: Float64Array[] = [], Lex: { cw: Float64Array; ch: Float64Array; lam: Float64Array; x0: Float64Array }[] = [];
    const w0 = this.w, h0 = this.h;
    liq.forEach((L, j) => {
      const off = (npc + j) * n;
      const cw = new Float64Array(n), ch = new Float64Array(n), lam = new Float64Array(n), x0 = new Float64Array(n);
      for (let k = 0; k < n; k++) {
        const c_ = L.c[k];
        // the drops' wet bulb follows the gas temperature T = (h - w L0) / cpm: w_s's sensitivities to w and h
        const sT = L.wsT[k] * c_ / cpmCell[k];
        cw[k] = c_ + sT * (L0 + CP_V * Tl[k]);
        ch[k] = -sT;
        const f0 = c_ * (w0[k] - L.ws[k]);
        const ev = f0 < 0 && c_ > 0;
        const cap = 1e6 * Math.abs(L.A.aP[k]);
        lam[k] = ev ? Math.max(f0 / Math.max(L.X[k], 1e-300), -cap) : 0;
        x0[k] = (ev ? 0 : f0) - cw[k] * w0[k] - ch[k] * h0[k];
        B.add(k, k, cw[k]); B.add(k, n + k, ch[k]); B.add(k, off + k, lam[k]);
        rw[k] -= x0[k];
        B.add(off + k, k, -cw[k]); B.add(off + k, n + k, -ch[k]); B.add(off + k, off + k, -lam[k]);
        if (!L.inH) {
          const cpT = CP_L * Tl[k];
          B.add(n + k, k, cpT * cw[k]); B.add(n + k, n + k, cpT * ch[k]); B.add(n + k, off + k, cpT * lam[k]);
          rh[k] -= cpT * x0[k];
        }
      }
      add5(off, off, L.A);
      rL.push(L.b.map((b, k) => b + x0[k]));
      Lex.push({ cw, ch, lam, x0 });
    });
    if (QT) {
      // the mist's sensible heat, implicit in T = (h - w L0) / cpm (h row: + QT T)
      for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
        const k = i * nz + j;
        const ent: [number, number][] = [[k, QT.aP[k]]];
        if (j < nz - 1) ent.push([k + 1, -QT.aT[k]]);
        if (j > 0) ent.push([k - 1, -QT.aB[k]]);
        if (i < nr - 1) ent.push([k + nz, -QT.aN[k]]);
        if (i > 0) ent.push([k - nz, -QT.aS[k]]);
        for (const [m, q] of ent) { B.add(n + k, n + m, q / cpmCell[m]); B.add(n + k, m, q * (-L0 / cpmCell[m])); }
      }
    }
    const rhs = new Float64Array(N);
    rhs.set(rw, 0); rhs.set(rh, n);
    if (spray) rhs.set(rhsD!, 2 * n);
    rL.forEach((r, j) => rhs.set(r, (npc + j) * n));
    rhs.set(rf_, fo);
    const x = this.lin(this.solver(nr, nz, 0, true, npc + nl), B.toCSC(), rhs);
    const wn = x.slice(0, n), hn = x.slice(n, 2 * n);
    let Tf = x.slice(fo, fo + nz);
    const Xn = liq.map((_, j) => x.slice((npc + j) * n, (npc + j + 1) * n));
    const rates = Lex.map(({ cw, ch, lam, x0 }, j) => wn.map((w, k) => cw[k] * w + ch[k] * hn[k] + lam[k] * Xn[j][k] + x0[k]));
    if (spray && sp) {
      const Tdn = x.slice(2 * n, 3 * n);
      this.TdEuler = Tdn;
      let Sh = 0, Sw = 0;
      for (let k = 0; k < n; k++) {
        const Tgn = (hn[k] - wn[k] * L0) / sp.cpm[k];
        const Sv = sp.A[k] * (sp.wsRef[k] + sp.wsp[k] * (Tdn[k] - sp.TdRef[k]) - wn[k]) + sp.dfw[k];
        Sh += sp.Bu[k] * (Tdn[k] - Tgn) + sp.hv[k] * (Sv - sp.dfw[k]) + sp.dfh[k];
        Sw += Sv;
      }
      this.ShApplied = Sh; this.SwApplied = Sw;
    }
    // wall fluxes (the linearized ones the system used) and the film's mass march
    this.wallVap = new Float64Array(nz); this.wallE = new Float64Array(nz);
    for (let k = 0; k < nz; k++) {
      const ww = wwRef[k] + wwp[k] * (Tf[k] - TfRef[k]), hw = hwRef[k] + hwp[k] * (Tf[k] - TfRef[k]);
      this.wallVap[k] = kwW[k] * (wn[widx(k)] - ww);
      this.wallE[k] = kwH[k] * (hn[widx(k)] - hw) + cx[k] * (wn[widx(k)] - ww);
    }
    const GinNew = new Float64Array(nz), GoutNew = new Float64Array(nz);
    let Gam = 0;
    for (let k = nz - 1; k >= 0; k--) {
      GinNew[k] = Gam;
      Gam = Math.max(Gam + this.depM[k] + mdep0[k] + this.wallVap[k], 0);
      GoutNew[k] = Gam;
    }
    Tf = Tf.map((t, k) => (on[k] ? t : this.T[widx(k)]));
    const wetNew = new Uint8Array(nz);
    let amb = 0;
    for (let k = 0; k < nz; k++) {
      // wet where film flows, or where a cooled dry wall has dropped below the local dew point
      wetNew[k] = GoutNew[k] > 1e-12 || (U > 0 && wSat(Tf[k]) < wn[widx(k)]) ? 1 : 0;
      if (on[k]) amb += Uc[k] * perim[k] * (Tf[k] - Ta);
    }
    this.filmState = { T: Tf, wet: wetNew, Gin: GinNew, Gout: GoutNew, drain: GoutNew[0], drainE: GoutNew[0] * CP_L * Tf[0], ambientLossW: amb };
    return { wn, hn, Xn, rates };
  }

  /** Wall deposition of mist of radius field a: interception + Wood turbulent deposition, + transverse settling
   * with a transverse gravity (SprayCFD._mist_deposition). */
  mistDeposition(a: Float64Array): Float64Array {
    const { nr, nz, R } = this, coef = new Float64Array(nr * nz);
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
      const k = i * nz + j;
      const fInt = Math.min(Math.max((this.rf[i + 1] - (R - a[k])) / this.drc[i], 0), 1);
      coef[k] += this.rhoD * this.vol[k] * fInt * 100;
    }
    for (let j = 0; j < nz; j++) {
      const aw = a[(nr - 1) * nz + j];
      const tauP = RHO_L * (2 * aw) ** 2 * cunningham(aw) / (18 * MU_G);
      const tp = tauP * this.uStarZ[j] ** 2 / NU_G;
      const vd = Math.min(4.5e-4 * tp * tp, 0.13) * this.uStarZ[j];
      coef[(nr - 1) * nz + j] += this.rhoD * vd * 2 * Math.PI * R * this.dzc[j];
    }
    if (this.gt > 0) for (let k = 0; k < nr * nz; k++) coef[k] += this.rhoD * this.vol[k] * (terminalVelocity(a[k]) * (this.gt / G)) * 2 / (Math.PI * R);
    return coef;
  }

  /** Radial phoretic drift (m/s, +r) of mist of radius field a on the r-faces (nr+1, nz): thermophoresis (Talbot 1980)
   * on the molecular T gradient + diffusiophoresis with Stefan flow (Waldmann & Schmitt 1966) from the solver's own
   * vapor flux (SprayCFD._phoretic_drift). */
  phoreticDrift(a: Float64Array, kP = 0.6): Float64Array {
    const { nr, nz, R, rc } = this, nc = nr * nz;
    const T = this.T, w = this.w, Tf = this.filmState.T;
    const local = this.cfg.molecularProps === "local";
    const wv = this.wallVap;
    const out = new Float64Array((nr + 1) * nz);
    const vTh = new Float64Array(nc), vDp = new Float64Array(nc);
    const nuAt = (k: number) => MU_G / (rhoDry(T[k], w[k]) * (1 + w[k]));
    const lamAt = (k: number) => MU_G / P_ATM * Math.sqrt(Math.PI * R_U * (T[k] + 273.15) / (2 * 0.02897));
    const gamAt = (k: number) => local ? rhoDry(T[k], w[k]) * vaporDiffusivity(T[k]) + this.rhoD * this.nut[k] / SC_T : this.rhoD * (D_MOL + this.nut[k] / SC_T);
    const kr = K_G / kP;
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
      const k = i * nz + j, wall = i === nr - 1, kn = k + nz;
      const dr = wall ? R - rc[nr - 1] : rc[i + 1] - rc[i];
      const Tnb = wall ? Tf[j] : T[kn];
      const TKf = 0.5 * ((T[k] + 273.15) + (Tnb + 273.15));
      const gT = (Tnb - T[k]) / dr;
      const af = wall ? a[k] : 0.5 * (a[kn] + a[k]);
      const nuf = wall ? nuAt(k) : 0.5 * (nuAt(kn) + nuAt(k));
      const lamf = wall ? lamAt(k) : 0.5 * (lamAt(kn) + lamAt(k));
      const kn_ = lamf / af;
      const Kth = 2 * 1.17 * cunningham(af) * (kr + 2.18 * kn_) / ((1 + 3 * 1.14 * kn_) * (1 + 2 * kr + 4.36 * kn_));
      vTh[k] = -Kth * nuf * gT / TKf;
      // vapor mass flux through the face, kg/(m^2 s), +r: the w operator's inside, the film's condensation at the wall
      let jv = 0;
      if (!wall) jv = -0.5 * (gamAt(kn) + gamAt(k)) * (w[kn] - w[k]) / dr;
      else if (wv && wv.length === nz) jv = wv[j] / (2 * Math.PI * R * this.dzc[j]);
      const wf = wall ? w[k] : 0.5 * (w[kn] + w[k]);
      const xv = (wf / 0.622) / (1 + wf / 0.622);
      const Mv = M_W, Ma = 0.02897;
      const Wf = Math.sqrt(Mv) / (xv * Math.sqrt(Mv) + (1 - xv) * Math.sqrt(Ma));
      vDp[k] = Wf * jv * R_U * TKf / (P_ATM * Mv);
      out[(i + 1) * nz + j] = vTh[k] + vDp[k];
    }
    this.phorParts = { vTh, vDp };
    return out;
  }

  /** 1/s loss rate of mist (radius field am) to spray collectors; byFate: also KF (N_FATES, nr, nz), that rate split
   * by the fate its collectors meet, and Kct (nCls, nr, nz), each class's part whose collectors leave the top
   * (SprayCFD._scavenge_rate). */
  scavengeRate(am: Float64Array, byFate = false): { K: Float64Array; KF: Float64Array | null; Kct: Float64Array | null } {
    const s = this.src!, nc = this.nr * this.nz, K = new Float64Array(nc);
    const ncls = s.collA.length;
    const KF = byFate ? new Float64Array(N_FATES * nc) : null, Kct = byFate ? new Float64Array(ncls * nc) : null;
    const vF = s.collVF;
    for (let c = 0; c < ncls; c++) {
      const ac = s.collA[c];
      let any = false;
      for (let k = 0; k < nc; k++) if (s.collN[c * nc + k] > 0) { any = true; break; }
      if (!any) continue;
      for (let k = 0; k < nc; k++) {
        const nC = s.collN[c * nc + k];
        const vr = Math.max(nC > 0 ? s.collV[c * nc + k] / Math.max(nC, 1e-300) : 0, 1e-3);
        const q2 = nC > 0 ? s.collQ2[c * nc + k] / Math.max(nC, 1e-300) : 0;
        const a = am[k];
        const stk = RHO_L * (2 * a) ** 2 * vr / (18 * MU_G * 2 * ac);
        const eImp = (stk / (stk + 0.25)) ** 2;
        const kim = q2 * a * a * cunningham(a) / (3 * Math.PI ** 2 * EPS0 * MU_G * (2 * ac) ** 5 * vr);
        const e = Math.min(eImp + Math.min((15 * Math.PI / 8 * kim) ** 0.4, 1), 1);
        const Kc = nC * e * Math.PI * (ac + a) ** 2 * vr;
        K[k] += Kc;
        if (byFate) {
          let tot = 0;
          if (vF) for (let f = 0; f < N_FATES; f++) tot += vF[(f * ncls + c) * nc + k];
          for (let f = 0; f < N_FATES; f++) {
            let fr = vF && tot > 0 ? vF[(f * ncls + c) * nc + k] / Math.max(tot, 1e-300) : 0;
            if (f === 3 && !(vF && tot > 0)) fr += 1;
            KF![f * nc + k] += fr * Kc;
            if (f === 0) Kct![c * nc + k] = fr * Kc;
          }
        }
      }
    }
    return { K, KF, Kct };
  }

  /** Space-charge radial field at r-faces from the spray's charge density (Gauss). (nr+1, nz) */
  gaussField(rhoq: Float64Array): Float64Array {
    const { nr, nz } = this, E = new Float64Array((nr + 1) * nz);
    for (let j = 0; j < nz; j++) {
      let enc = 0;
      for (let i = 0; i <= nr; i++) {
        if (i > 0) enc += rhoq[(i - 1) * nz + j] * this.ring[i - 1];
        E[i * nz + j] = this.rf[i] > 0 ? enc / (2 * Math.PI * EPS0 * Math.max(this.rf[i], 1e-12)) : 0;
      }
    }
    return E;
  }

  /** Gas above the lowest nozzle starts at the adiabatic air + spray mixing equilibrium (SprayCFD._warm_start). */
  warmStartGas(): void {
    let ms = 0, mT = 0;
    for (const j of this.inj) { ms += j.flowKgS; mT += j.flowKgS * j.T_C; }
    if (ms <= 0) return;
    const Ts = mT / ms;
    if (Ts >= this.T_in) return;
    const ma = this.mdotAir, Ti = this.T_in, wi = this.w_in;
    let lo = Ts, hi = Ti, Tf = 0;
    for (let k = 0; k < 60; k++) {
      Tf = 0.5 * (lo + hi);
      const wf = Math.min(wSat(Tf), wi);
      const rel = ma * (hMoist(Ti, wi) - hMoist(Tf, wf)) - ms * CP_L * (Tf - Ts) - ma * (wi - wf) * CP_L * Tf;
      if (rel > 0) lo = Tf; else hi = Tf;
    }
    const wf = Math.min(wSat(Tf), wi);
    let zmin = Infinity; for (const j of this.inj) if (j.flowKgS > 0) zmin = Math.min(zmin, j.z);
    for (let i = 0; i < this.nr; i++) for (let j = 0; j < this.nz; j++) if (this.zc[j] >= zmin) {
      const k = i * this.nz + j;
      this.w[k] = wf; this.h[k] = hMoist(Tf, wf) + this.l[k] * CP_L * Tf;
    }
    this.diagnoseT();
  }

  /** Running relaxation (weight om on the new trace) of the trace outputs that enter the water and energy balance;
   * om = 1 restarts it (SprayCFD._average_spray_outputs). */
  private averageSprayOutputs(om: number, fates: Record<string, number>, topCls: Float64Array, depM: Float64Array, depE: Float64Array) {
    const av = this.sprayAvg;
    if (om >= 1 || !av) this.sprayAvg = { fates: { ...fates }, topCls: topCls.slice(), depM: depM.slice(), depE: depE.slice() };
    else {
      const f: Record<string, number> = {};
      for (const [k, v] of Object.entries(fates)) f[k] = k !== "steps" ? om * v + (1 - om) * (av.fates[k] ?? v) : v;
      av.fates = f;
      av.topCls = av.topCls.map((x, k) => om * topCls[k] + (1 - om) * x);
      av.depM = av.depM.map((x, k) => om * depM[k] + (1 - om) * x);
      av.depE = av.depE.map((x, k) => om * depE[k] + (1 - om) * x);
    }
    const a = this.sprayAvg!;
    return { fates: { ...a.fates }, topCls: a.topCls.slice(), depM: a.depM.slice(), depE: a.depE.slice() };
  }

  /** The outer loop: trace -> SIMPLE -> scalars until the outlet humidity, the pressure drop, the flow and the applied
   * sources settle (and, once the sources are averaged, fresh traces show no systematic gap) (SprayCFD.solve). */
  solve(onProgress?: (p: Progress) => void, traceImpl: typeof trace = trace): SprayCFDResult {
    const c = this.cfg, { nr, nz } = this;
    const hasSpray = this.inj.some(j => j.flowKgS > 0);
    const nCls = this.inj.length * this.ns;
    const collA = new Float64Array(nCls);
    this.sprayD0.forEach((d, ji) => d.forEach((dd, b) => { collA[ji * this.ns + b] = dd / 2; }));
    let filmOut = { drain: 0, drainE: 0, ambientLossW: 0 };
    let fates: Record<string, number> | null = null, topCls: Float64Array = new Float64Array(nCls), hand: TraceResult["hand"] = null;
    let depM: Float64Array = new Float64Array(nz), depE: Float64Array = new Float64Array(nz);
    const hist: number[] = [], flowRes: number[] = [];
    const dpHist: number[] = [], fzHist: number[] = [], hovHist: number[] = [], boundedHist: number[] = [];
    let wPrev: number | null = null;
    const nOuter = hasSpray || c.wallU > 0 || this.nb ? c.outerIters : 2;
    if (hasSpray && c.warmStart) this.warmStartGas();
    let converged = false;
    let avgFrom: number | null = c.srcAverage > 0 ? c.srcAverage : null;
    const gaps: [number, number][] = [];      // per outer iteration from the 2nd trace on: (Fz, Sh) relative trace-vs-source gap
    const t0 = performance.now();
    let it = 0;
    for (it = 0; it < nOuter; it++) {
      this.nBounded = 0;
      if (hasSpray) {
        const Er = this.src ? this.gaussField(this.src.rhoq) : new Float64Array((nr + 1) * nz);
        const tr = traceImpl(this, c.seed, Er);
        this.lastState = tr.state;
        // the Patankar reference state is the one the trace SAW; it is never relaxed
        const ref = { wStar: this.w.slice(), hStar: this.h.slice(), uStar: this.u.slice(), vStar: this.v.slice() };
        const nw = { ...tr.acc, collN: tr.coll.n, collV: tr.coll.v, collQ2: tr.coll.q2, collVF: tr.coll.vF };
        let om = 1;
        if (!this.src) this.src = { ...nw, phi: tr.phi, ...ref, collA };
        else {
          om = c.relaxSrc;
          gaps.push([(sumOf(nw.Fz) - sumOf(this.src.Fz)) / Math.max(Math.abs(sumOf(this.src.Fz)), 1e-9),
            (sumOf(nw.Sh) - sumOf(this.src.Sh)) / Math.max(Math.abs(sumOf(this.src.Sh)), 1)]);
          if (avgFrom !== null && it >= avgFrom) om = Math.min(om, 1 / (it - avgFrom + 2));
          const s = this.src as unknown as Record<string, Float64Array>, nr_ = nw as unknown as Record<string, Float64Array>;
          for (const k of RELAXED) { const a = s[k], b = nr_[k]; for (let t = 0; t < a.length; t++) a[t] = om * b[t] + (1 - om) * a[t]; }
          this.src.phi = transferCombine(tr.phi, om, this.src.phi, 1 - om);
          Object.assign(this.src, ref);
          this.src.collA = collA;
        }
        // the spray's fates, top flow by class and wall deposit relaxed / averaged exactly like the sources the gas receives
        ({ fates, topCls, depM, depE } = this.averageSprayOutputs(om, tr.fates, tr.topByCls, tr.depM, tr.depE));
        hand = tr.hand;
      }
      for (const r of this.simple(it === 0 ? c.simpleFirst : c.simplePerOuter)) flowRes.push(r);
      this.depM = depM; this.depE = depE;
      this.solveScalars(2);
      if (this.nb) {
        // the weight of the mist the gas carries, under-relaxed from one outer iteration to the next
        const ld = this.liquidSuspended();
        this.loadB = this.loadB === null ? ld : ld.map((x, k) => 0.5 * x + 0.5 * this.loadB![k]);
      }
      filmOut = { drain: this.filmState.drain, drainE: this.filmState.drainE, ambientLossW: this.filmState.ambientLossW };
      const U1 = nz + 1;
      let fw = 0, fs = 0;
      for (let i = 0; i < nr; i++) { const F = this.Fz![i * U1 + nz]; fw += F * this.w[i * nz + nz - 1]; fs += F; }
      const wOut = fw / fs;
      hist.push(wOut);
      dpHist.push(this.dp());
      fzHist.push(this.src ? sumOf(this.src.Fz) : 0);
      hovHist.push(fates ? fates.hover / Math.max(fates.spray_in, 1e-300) : 0);
      boundedHist.push(this.nBounded);
      // converged: outlet humidity steady, flow converged, the gas receives the traced sources, dp steady
      let srcOk = true;
      if (this.src) {
        const ShD = sumOf(this.src.Sh);
        const ShG = this.ShApplied ?? ShD;
        srcOk = Math.abs(ShG - ShD) <= c.srcTol * Math.max(Math.abs(ShD), 1);
      }
      this.conv = { wChange: wPrev !== null ? Math.abs(wOut - wPrev) / this.w_in : Infinity, flowRes: flowRes[flowRes.length - 1], srcOk };
      const L = dpHist.length;
      const dpScale = Math.max(Math.abs(dpHist[L - 1]), 0.5 * this.rho0 * this.inlet.U ** 2);
      const dpOk = hasSpray || c.wallU > 0
        ? L >= 3 && Math.max(Math.abs(dpHist[L - 1] - dpHist[L - 2]), Math.abs(dpHist[L - 2] - dpHist[L - 3])) < c.dpTol * dpScale : true;
      this.conv.dpChange = L >= 2 ? Math.abs(dpHist[L - 1] - dpHist[L - 2]) / dpScale : Infinity;
      this.conv.dpOk = dpOk;
      let avgOk = true;
      if (avgFrom !== null && hasSpray) {
        const g = gaps.slice(Math.max(avgFrom - 1, 0));     // gaps[k] belongs to outer iteration k + 1
        avgOk = g.length >= 5 && [0, 1].every(d => {
          const xs = g.map(x => x[d]), m = sumOf(xs) / xs.length;
          const sd = Math.sqrt(sumOf(xs.map(x => (x - m) ** 2)) / xs.length);
          return Math.abs(m) <= 2 * sd / Math.sqrt(xs.length) + c.avgGapTol;
        });
      }
      this.conv.averagingOk = avgOk;
      onProgress?.({ outer: it, wOut, flowRes: flowRes[flowRes.length - 1], spray: fates, seconds: (performance.now() - t0) / 1e3 });
      converged = wPrev !== null && it + 1 >= Math.min(c.minOuter, nOuter) && Math.abs(wOut - wPrev) < c.tol * this.w_in
        && flowRes[flowRes.length - 1] < 1e-3 && srcOk && dpOk && avgOk;
      if (converged) break;
      const W = c.stallWindow;
      if (c.srcAverage < 0 && avgFrom === null && hasSpray && it + 1 >= c.minOuter && dpHist.length >= W)
        if ([dpHist, hist].every(v => noTrend(v.slice(-W)))) avgFrom = it + 1;
      wPrev = wOut;
    }
    const nIt = Math.min(it + 1, nOuter);
    this.convergence = this.convergenceReport(converged, hist, dpHist, fzHist, hovHist, boundedHist, flowRes);
    const g = gaps.slice(Math.max((avgFrom ?? 1) - 1, 0));
    const ms = (d: number) => { if (!g.length) return [0, 0]; const xs = g.map(x => x[d]), m = sumOf(xs) / xs.length; return [m, Math.sqrt(sumOf(xs.map(x => (x - m) ** 2)) / xs.length)]; };
    const [fm, fsd] = ms(0), [sm, ssd] = ms(1);
    Object.assign(this.convergence, { averagedFrom: avgFrom, nAveraged: avgFrom !== null ? g.length : 0, gapFzMean: fm, gapFzStd: fsd, gapShMean: sm, gapShStd: ssd });
    if (!fates) fates = { top: 0, bottom: 0, wall: 0, hover: 0, evaporated: 0, top_E: 0, bottom_E: 0, hover_E: 0, evaporated_E: 0, spray_in: 0, spray_in_E: 0, steps: 0 };
    return this.result(fates, topCls, hand, filmOut, hist, flowRes, nIt);
  }

  /** How the outer iteration ended (SprayCFD._convergence_report): converged, noise_floor, drifting, settling or oscillating. */
  private convergenceReport(converged: boolean, hist: number[], dpHist: number[], fzHist: number[], hovHist: number[], boundedHist: number[], flowRes: number[]): Convergence {
    const n = hist.length, k = Math.max(5, Math.floor(n / 4));
    const band = (v: number[]): [number, number] => {
      const x = v.slice(-k);
      if (!x.length) return [0, 0];
      const m = sumOf(x) / x.length;
      return [m, (Math.max(...x) - Math.min(...x)) / Math.max(Math.abs(m), 1e-300)];
    };
    const [dpM, dpB] = band(dpHist), [wM, wB] = band(hist), [fzM, fzB] = band(fzHist);
    let status: Convergence["status"];
    if (converged) status = "converged";
    else if (n >= 2 * k && dpB < 0.01 && wB < 0.01) status = "noise_floor";
    else if ([dpHist, hist].every(v => drifting(v, k, Math.min(this.cfg.minOuter, Math.floor(n / 4))) || band(v)[1] < 0.01)) status = "drifting";
    else if (n >= 2 * k && dpB < this.cfg.settleBand && wB < this.cfg.settleBand) status = "settling";
    else status = "oscillating";
    const cv = this.conv;
    return {
      status, converged, nOuter: n, window: Math.min(k, n), wChange: cv ? cv.wChange : 0, flowRes: flowRes.length ? flowRes[flowRes.length - 1] : 0,
      srcOk: cv ? cv.srcOk : true, dpChange: cv?.dpChange ?? 0, dpMean: dpM, dpBand: dpB, wOutMean: wM, wOutBand: wB, FzMean: fzM, FzBand: fzB,
      hoverMax: hovHist.length ? Math.max(...hovHist.slice(-k)) : 0, boundedCells: boundedHist.length ? boundedHist[boundedHist.length - 1] : 0,
      boundedTotal: sumOf(boundedHist), history: { wOut: hist.slice(), dp: dpHist.slice(), Fz: fzHist.slice(), hover: hovHist.slice(), bounded: boundedHist.slice() },
      averagedFrom: null, nAveraged: 0, gapFzMean: 0, gapFzStd: 0, gapShMean: 0, gapShStd: 0,
    };
  }

  /** Area-averaged inlet-to-outlet pressure drop (Pa). */
  dp(): number {
    let s = 0; for (let i = 0; i < this.nr; i++) s += (this.p[i * this.nz] - this.p[i * this.nz + this.nz - 1]) * this.ring[i];
    return s / (Math.PI * this.R ** 2);
  }

  /** The gas's axial momentum balance behind dp(), per unit tube area (Pa) (SprayCFD.dp_budget). */
  dpBudget() {
    const { nr, nz, R } = this, U1 = nz + 1, A = Math.PI * R ** 2;
    const { uc } = this.cellVelocity();
    let Fwall = 0; for (let j = 0; j < nz; j++) Fwall += MU_G * uc[(nr - 1) * nz + j] / (R - this.rc[nr - 1]) * 2 * Math.PI * R * this.dzc[j];
    let Fspray = 0, holdup = 0;
    if (this.src) {
      const s = this.src;
      for (let i = 0; i < nr; i++) for (let J = 1; J < nz; J++) {
        const Su = 0.5 * (s.Fz[i * nz + J - 1] + s.Fz[i * nz + J]), Cu = 0.5 * (s.Cz[i * nz + J - 1] + s.Cz[i * nz + J]);
        Fspray += Su + Cu * (s.uStar[i * U1 + J] - this.u[i * U1 + J]);
      }
      holdup = sumOf(s.liq);
    }
    let Fbuoy = 0;
    if (this.cfg.buoyancy) { const fb = this.buoyancy(); for (let k = 0; k < fb.length; k++) Fbuoy += fb[k] * this.vol[k]; }
    let mom = 0; for (let i = 0; i < nr; i++) mom += this.rho0 * (this.u[i * U1 + nz] ** 2 - this.u[i * U1] ** 2) * this.ring[i];
    const dp = this.dp();
    const out = { dp, wall: Fwall / A, spray: -Fspray / A, buoyancy: -Fbuoy / A, momentumFlux: mom / A, holdupKg: holdup, holdupWeight: holdup * G / A, closure: 0 };
    out.closure = dp - (out.wall + out.spray + out.buoyancy + out.momentumFlux);
    return out;
  }

  /** The falling film's regime from the converged film flow (SprayCFD.film_diagnostics). */
  filmDiagnostics() {
    const fs = this.filmState, nz = this.nz;
    if (!fs.Gout.some(g => g > 0)) return { ReFMax: 0, deltaMaxUm: 0, hFilmMin: Infinity, entrainmentRatio: 0 };
    const gf = Math.hypot(...this.gravity) || G;
    const h = new Float64Array(nz), d = new Float64Array(nz), Re = new Float64Array(nz);
    for (let k = 0; k < nz; k++) [h[k], d[k], Re[k]] = filmConductance(fs.Gout[k], 2 * Math.PI * this.R, fs.T[k], gf);
    let k = 0; for (let j = 1; j < nz; j++) if (Re[j] > Re[k]) k = j;
    const mu = muLiquid(fs.T[k]), sig = surfaceTension(fs.T[k]), rg = this.rho0;
    const Nmu = mu / Math.sqrt(RHO_L * sig * Math.sqrt(sig / (gf * (RHO_L - rg))));
    const jgOn = 11.78 * Nmu ** 0.8 * Math.max(Re[k], 1e-9) ** (-1 / 3) * sig / mu / Math.sqrt(rg / RHO_L);
    let hMin = Infinity; for (let j = 0; j < nz; j++) if (fs.Gout[j] > 0) hMin = Math.min(hMin, h[j]);
    return { ReFMax: Re[k], deltaMaxUm: Math.max(...d) * 1e6, hFilmMin: hMin, entrainmentRatio: Re[k] < 160 ? 0 : this.inlet.U / jgOn };
  }

  /** Approach to flooding of the counter-current spray, per drop size class (SprayCFD.flooding). */
  flooding() {
    const A = Math.PI * this.R ** 2, jG = this.inlet.U, rhoG = this.rho0, nc = this.nr * this.nz;
    const fr: number[] = [], jLs: number[] = [], vts: number[] = [], ds: number[] = [];
    let heldUp = 0, held = 0, free = 0;
    const { uc } = this.cellVelocity();
    const cn = this.src ? this.src.collN : null, ncls = this.src ? this.src.collA.length : 0;
    const al = Float64Array.from({ length: 3000 }, (_, k) => 1e-6 + (0.3 - 1e-6) * k / 2999);
    let k = 0;
    this.inj.forEach((j, ji) => {
      for (const d of this.sprayD0[ji]) {
        const vt = terminalVelocity(d / 2, rhoG);
        const jL = j.flowKgS / this.ns / RHO_L / A;
        const re = rhoG * vt * d / MU_G;
        const n = 4.45 * Math.max(re, 1) ** -0.1;
        const jlMax = (jg: number) => { let m = -Infinity; for (const a of al) m = Math.max(m, a * (vt * (1 - a) ** (n - 1) - jg / (1 - a))); return m; };
        let lo = 0, hi = vt, jgf: number;
        if (jL <= 0 || jlMax(0) < jL) jgf = 0;
        else {
          for (let it = 0; it < 50; it++) { const mid = 0.5 * (lo + hi); if (jlMax(mid) >= jL) lo = mid; else hi = mid; }
          jgf = lo;
        }
        fr.push(jG / Math.max(jgf, 1e-9)); jLs.push(jL); vts.push(vt); ds.push(d);
        free += j.flowKgS > 0 ? j.flowKgS / this.ns * j.z / vt : 0;
        if (cn && k < ncls) for (let t = 0; t < nc; t++) {
          const mass = cn[k * nc + t] * this.vol[t] * RHO_L * Math.PI / 6 * d ** 3;
          held += mass; if (uc[t] > vt) heldUp += mass;
        }
        k++;
      }
    });
    const tot = Math.max(sumOf(jLs), 1e-300);
    const order = ds.map((_, i) => i).sort((a, b) => ds[a] - ds[b]);
    const mm = fr.length ? order[Math.floor(fr.length / 2)] : 0;
    return {
      entrainedFrac: fr.length ? sumOf(jLs.filter((_, i) => fr[i] >= 1)) / tot : 0, floodRatioMm: fr.length ? fr[mm] : 0,
      floodRatioMax: fr.length ? Math.max(...fr) : 0, localUpdraftFrac: held > 0 ? heldUp / held : 0,
      holdupKg: this.src ? sumOf(this.src.liq) : 0, holdupFreeKg: free, byClass: { dUm: ds.map(x => x * 1e6), vT: vts, floodRatio: fr },
    };
  }

  private result(fates: Record<string, number>, topCls0: Float64Array, hand: TraceResult["hand"], filmOut: { drain: number; drainE: number; ambientLossW: number },
                 hist: number[], flowRes: number[], nIt: number): SprayCFDResult {
    const { nb, nr, nz } = this, nc = nr * nz, U1 = nz + 1;
    const fluxAt = (j: number) => Float64Array.from({ length: nr }, (_, i) => this.rho0 * this.u[i * U1 + j] * this.ring[i]);
    const dry = 1 / (1 + this.w_in);
    const Gout = fluxAt(nz).map(x => x * dry), Gin = fluxAt(0).map(x => x * dry);
    // boundary fluxes exactly as the scalar operator moves them (inlet diffusion included; an inflowing outlet ring carries nothing in)
    const vsf = this.vsFace;
    const [fwIn, fwBack, fwOut] = this.boundaryFlux(this.w, this.w_in);
    const vaporIn = sumOf(fwIn) - sumOf(fwBack), vaporOut = sumOf(fwOut);
    const [flIn, flBack, flOut] = this.boundaryFlux(this.l, 0);
    const fogOut = sumOf(flOut) + sumOf(flBack) - sumOf(flIn);
    const [fhIn, fhBack, fhOut] = this.boundaryFlux(this.h, this.hIn);
    let mistIn = 0, HmistIn = 0, HmistOut = 0;
    const mistOutB = new Float64Array(nb);
    if (nb && vsf) for (let b = 0; b < nb; b++) {
      const [mi, mb, mo] = this.boundaryFlux(this.M.subarray(b * nc, (b + 1) * nc), this.mistN0[b] * this.mistM0[b], vsf[b].map(x => -x), false);
      let sIn = 0, sH = 0, sO = 0, sHo = 0;
      for (let i = 0; i < nr; i++) {
        sIn += mi[i] - mb[i];
        sH += mi[i] * CP_L * this.T_in - mb[i] * CP_L * this.T[i * nz];
        sO += mo[i]; sHo += mo[i] * CP_L * this.T[i * nz + nz - 1];
      }
      mistIn += sIn; HmistIn += sH; mistOutB[b] = sO; HmistOut += sHo;
    }
    const mistOut = sumOf(mistOutB);
    const sprayIn = fates.spray_in;
    const scav = nb && this.scav ? sumOf(this.scav) : 0;
    const sF = nb ? this.scavByFate : null;
    let topCls = topCls0.slice();
    let scavF: Record<string, number> | null = null, scavSink = scav, scavSinkT: Float64Array | null = null;
    if (sF) {
      // scavenged mist follows its collectors: carried up leaves with the spray at the top, wall-bound is in the film
      // (drain), evaporated is in the vapor (applied one sweep lagged), bottom and hover leave as liquid
      scavF = Object.fromEntries(FATES.map((f, i) => [f, sumOf(sF.subarray(i * nc, (i + 1) * nc))]));
      scavSink = scavF.bottom + scavF.hover;
      scavSinkT = new Float64Array(nc);
      for (const f of ["top", "bottom", "hover"] as const) { const o = FATES.indexOf(f) * nc; for (let k = 0; k < nc; k++) scavSinkT[k] += sF[o + k]; }
      if (this.scavTopCls && this.scavTopCls.length === topCls.length) topCls = topCls.map((x, k) => x + this.scavTopCls![k]);
    } else if (nb && this.scav) {
      scavSinkT = new Float64Array(nc);
      for (let b = 0; b < nb; b++) for (let k = 0; k < nc; k++) scavSinkT[k] += this.scav[b * nc + k];
    }
    const sprayTop = fates.top + (scavF ? scavF.top : 0);
    const totalIn = vaporIn + mistIn;
    const totalOut = vaporOut + fogOut + mistOut + sprayTop;
    const wallCond = this.wallVap ? sumOf(this.wallVap) : 0;
    const waterRes = vaporIn + mistIn + sprayIn - totalOut - fates.bottom - fates.hover - filmOut.drain - scavSink - fates.evaporated;
    const Tout = sumOf(Gout.map((g, i) => g * this.T[i * nz + nz - 1])) / sumOf(Gout);
    const Hin = sumOf(fhIn) - sumOf(fhBack) + fates.spray_in_E + HmistIn;
    let scavE = 0; if (scavSinkT) for (let k = 0; k < nc; k++) scavE += scavSinkT[k] * CP_L * this.T[k];
    const Hout = sumOf(fhOut) + HmistOut + fates.top_E + fates.bottom_E + fates.hover_E + fates.evaporated_E + filmOut.drainE + filmOut.ambientLossW + scavE;
    const A = Math.PI * this.R ** 2;
    const dp = this.dp();
    const qDyn = 0.5 * this.rho0 * this.inlet.U ** 2;
    const FzSpray = this.src ? sumOf(this.src.Fz) : 0;
    let Emax = 0;
    if (this.src) for (const e of this.gaussField(this.src.rhoq)) Emax = Math.max(Emax, Math.abs(e));
    const S = this.w.map((w, k) => w / wSat(this.T[k]));
    let Smax = -Infinity; for (const x of S) Smax = Math.max(Smax, x);
    const pumpW = this.inj.reduce((s, j) => s + j.flowKgS / RHO_L * 0.5 * RHO_L * ((j.v0 ?? 10) / this.cfg.nozzleCd) ** 2, 0) / PUMP_EFF;
    const heatAbs = fates.bottom_E + filmOut.drainE + fates.top_E + fates.hover_E - fates.spray_in_E;
    let ks = 0; while (ks < this.zf.length && this.zf[ks] < this.Ls) ks++;    // searchsorted(zf, Ls)
    ks = Math.min(Math.max(ks, 1), nz);
    const Gls = fluxAt(ks).map(x => x * dry);
    let uMin = Infinity; for (const x of this.u) uMin = Math.min(uMin, x);
    const { uc, vc } = this.cellVelocity();
    const wcol = (F: Float64Array, j: number) => Float64Array.from({ length: nr }, (_, i) => F[i * nz + j]);
    const FATE_KEYS = ["top", "bottom", "wall", "hover", "evaporated"];
    return {
      outlet: {
        vaporIn, mistIn, sprayIn, vaporOut, fogOut, mistOut, mistOutByBin: mistOutB, sprayTop, sprayTopByCls: topCls, sprayTopDrops: fates.top,
        mistScavengedByFate: scavF, totalIn, totalOut, outletTotalWaterFrac: totalIn > 0 ? totalOut / totalIn : 1, vaporRemovedFrac: (vaporIn - vaporOut) / vaporIn,
        T_out: Tout, filmDrain: filmOut.drain, wallCondensation: wallCond, mistScavenged: scav, mistDeposited: this.mistDepOwn ? sumOf(this.mistDepOwn) : 0,
        dpPa: dp, pumpW, heatAbsorbedW: heatAbs, wallHeatW: filmOut.ambientLossW,
        // liquid reaching each fate per unit of spray injected: sums to 1 + sprayCondensedFrac
        sprayFates: Object.fromEntries(FATE_KEYS.map(k => [k, fates[k] / Math.max(sprayIn, 1e-12)])),
        sprayCondensedFrac: (FATE_KEYS.reduce((s, k) => s + fates[k], 0) - sprayIn) / Math.max(sprayIn, 1e-12),
      },
      fates,
      diag: {
        waterResidual: waterRes / Math.max(totalIn, 1e-12),
        energyResidual: (Hin - Hout) / Math.max(Math.abs(Hin - sumOf(Gin.map(g => g * CP_A * this.T_in))), 1e-9),
        flowResidual: flowRes.length ? flowRes[flowRes.length - 1] : 0, history: hist, nOuter: nIt, maxSupersat: Smax - 1,
        momentumNumber: Math.abs(FzSpray) / A / qDyn, sprayWallFieldKVcm: Emax / 1e5, sprayArcMargin: 1 - Emax / E_BREAKDOWN_V_M,
        hoverFrac: fates.hover / Math.max(sprayIn, 1e-12), traceSteps: fates.steps, uMin, recirculating: uMin < 0, frictionFactorInlet: this.fDev,
        converged: this.convergence ? this.convergence.converged : true, convergence: this.convergence,
        flooding: this.src ? this.flooding() : null, dpBudget: this.dpBudget(), film: this.filmDiagnostics(),
      },
      handoff: {
        gas: {
          w: wcol(this.w, ks - 1), T: wcol(this.T, ks - 1), l: wcol(this.l, ks - 1),
          N: Array.from({ length: nb }, (_, b) => Float64Array.from({ length: nr }, (_, i) => this.N[b * nc + i * nz + ks - 1])),
          M: Array.from({ length: nb }, (_, b) => Float64Array.from({ length: nr }, (_, i) => this.M[b * nc + i * nz + ks - 1])),
          G: Gls,
        },
        spray: hand, rc: this.rc, rf: this.rf, ccn: this.inlet.ccnPerM3 ?? 3e8, rho0: this.rho0, fogTop: fogOut, mistTopByBin: mistOutB,
      },
      fields: { T: this.T, w: this.w, S, l: this.l, u: uc, v: vc, nut: this.nut, rc: this.rc, zc: this.zc, sprayLiq: this.src ? this.src.liq.map((x, k) => x / this.vol[k]) : null },
    };
  }
}

/** 5-point matrix in (ni, nj) row-major (SprayCFD._mat5). */
export function mat5(aP: Float64Array, aT: Float64Array, aB: Float64Array, aN: Float64Array, aS: Float64Array, ni: number, nj: number): CSC {
  const n = ni * nj, B = new SparseBuilder(n, 5 * n);
  for (let k = 0; k < n; k++) {
    const j = k % nj;
    B.add(k, k, aP[k]);
    if (j < nj - 1) B.add(k, k + 1, -aT[k]);
    if (j > 0) B.add(k, k - 1, -aB[k]);
    if (k + nj < n) B.add(k, k + nj, -aN[k]);
    if (k - nj >= 0) B.add(k, k - nj, -aS[k]);
  }
  return B.toCSC();
}
