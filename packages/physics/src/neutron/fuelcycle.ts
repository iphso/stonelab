// Tritium fuel cycle -> the TBR a plant needs, by the residence-time model of Meschini et al.,
// Nucl. Fusion 63 (2023) 126005 (appendix A; itself after Abdou et al., Nucl. Fusion 61 (2021)
// 013001). Each component holds an inventory I_i that drains with residence time tau_i, loses a
// fraction eps_i per pass and decays; the plasma burns Nburn and is fuelled at Nburn / TBE.
//
//   required TBR: the smallest TBR for which storage never drops below the reserve
//   I_res = Nburn / TBE * q * t_res and holds 2 I_startup after the doubling time t_d
//   (their eqs 25, 37, 38). Start-up inventory: the least that keeps storage above I_res.
//
// Availability is the paper's pulse source averaged over a pulse (every plasma-side flow times
// AF); a residence-time-model script integrates the square wave and finds storage within 8 g of
// the averaged answer. The system is linear with constant coefficients, so it is propagated
// exactly (matrix exponential) and is affine in TBR: two propagations give every TBR.
//
// Reproduces the paper's table 6 TBR_r within 0.004 in all eight scenarios. Start-up inventory
// matches in the TBE = 0.1 scenarios (0.30-0.34 kg) but is 1.45 kg vs their 1.14 kg at baseline:
// here the inner-loop holdup (pumped flow x processing time) is ~0.3 kg, which their table does
// not seem to include, though their section 3.6 says DIR moves the start-up inventory a lot.
// Unstated in the paper, assumed here: membrane residence 1 h, TES efficiency 0.9 (both move
// TBR_r by < 0.005 over 0.1-10 h and 0.4-0.95).

const H = 3600, DAY = 86400, YR = 365.25 * 86400;
const LAMBDA = Math.LN2 / (12.32 * YR);

export interface FuelCycleParams {
  /** Tritium burn rate, kg/s (burnRateKgPerS: 8.89e-7 at 500 MW). */
  burnKgPerS: number;
  /** Tritium burn efficiency = fuelling efficiency x burn fraction. */
  tbe: number;
  /** Availability (fraction of time breeding). */
  af: number;
  /** Direct internal recycling: pumped fraction sent straight back to storage. */
  fDir: number;
  /** Processing time, fuel clean-up + isotope separation, h. */
  processingH: number;
  doublingYr: number;
  /** Reserve: run for reserveH on storage if a fraction reserveQ of the cycle fails. */
  reserveH: number;
  reserveQ: number;
  /** Non-radioactive loss per pass through a component. */
  loss: number;
  /** Extra loss per pass through the breeding zone (e.g. permeation out of the tank). */
  bzLoss: number;
  /** Residence times. */
  bzH: number; tesH: number; fwS: number; divS: number; hxS: number; pumpS: number; detritH: number; membraneH: number;
  tesEfficiency: number;
}

/** Default parameters: the residence times, efficiencies and margins of Meschini et al. 2023's reference case, at the
 * burn rate of a 500 MW D-T plant (StoneLab's example machine). */
export const FUEL_CYCLE_DEFAULTS: FuelCycleParams = {
  burnKgPerS: 8.89e-7, tbe: 0.02, af: 0.7, fDir: 0.3, processingH: 4, doublingYr: 2, reserveH: 24, reserveQ: 0.25,
  loss: 1e-4, bzLoss: 0, bzH: 1.25, tesH: 24, fwS: 1000, divS: 1000, hxS: 1000, pumpS: 600, detritH: 1, membraneH: 1,
  tesEfficiency: 0.9,
};

/** Burn rate, kg/s, at a fusion power (17.59 MeV per reaction). */
export const burnRateKgPerS = (fusionMW: number) => (fusionMW * 1e6 / (17.59 * 1.602176634e-13)) * 3.01605e-3 / 6.02214076e23;

// components, the paper's numbering 1-10, 12 (11, fuelling, is storage's outflow)
const C = { bz: 0, tes: 1, fw: 2, div: 3, hx: 4, ds: 5, vp: 6, fc: 7, iss: 8, st: 9, mem: 10 } as const;
const N = 11;
// HX -> BZ, FW channels, divertor channels, detritiation (table A.13); ISS -> detritiation
const F51 = 0.33, F53 = 0.33, F56 = 1e-4, F96 = 0.1, FP3 = 1e-4, FP4 = 1e-4;

function system(p: FuelCycleParams) {
  const tau = [p.bzH * H, p.tesH * H, p.fwS, p.divS, p.hxS, p.detritH * H, p.pumpS,
    p.processingH * H * 0.3 / 4, p.processingH * H * 3.7 / 4, Infinity, p.membraneH * H];
  const A = new Float64Array(N * N), b0 = new Float64Array(N), b1 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const eps = i === C.fw || i === C.div || i === C.st ? 0 : p.loss + (i === C.bz ? p.bzLoss : 0);
    A[i * N + i] = -((1 + eps) / tau[i]! + LAMBDA);
  }
  const flow = (s: number, d: number, f: number) => { A[d * N + s] += f / tau[s]!; };
  flow(C.fw, C.bz, 1); flow(C.div, C.bz, 1); flow(C.hx, C.bz, F51);
  flow(C.bz, C.tes, 1);
  flow(C.hx, C.fw, F53); flow(C.hx, C.div, 1 - F51 - F53 - F56);
  flow(C.tes, C.hx, 1 - p.tesEfficiency); flow(C.tes, C.mem, p.tesEfficiency);
  flow(C.hx, C.ds, F56); flow(C.iss, C.ds, F96);
  flow(C.vp, C.fc, 1 - p.fDir); flow(C.ds, C.iss, 1); flow(C.fc, C.iss, 1);
  flow(C.iss, C.st, 1 - F96); flow(C.vp, C.st, p.fDir); flow(C.mem, C.st, 1);
  const inj = p.burnKgPerS / p.tbe;
  b1[C.bz] = p.burnKgPerS * p.af;
  b0[C.fw] = FP3 * inj * p.af; b0[C.div] = FP4 * inj * p.af;
  b0[C.vp] = (1 - p.tbe - FP3 - FP4) * inj * p.af;
  b0[C.st] = -inj * p.af;
  return { A, b0, b1 };
}

function matmul(a: Float64Array, b: Float64Array, n: number): Float64Array {
  const c = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) {
    const v = a[i * n + k]!;
    if (v !== 0) for (let j = 0; j < n; j++) c[i * n + j] += v * b[k * n + j]!;
  }
  return c;
}

/** exp(M) by scaling and squaring with a [6/6] Pade approximant. */
export function expm(M: Float64Array, n: number): Float64Array {
  let norm = 0;
  for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += Math.abs(M[i * n + j]!); norm = Math.max(norm, s); }
  const sq = Math.max(0, Math.ceil(Math.log2(norm / 0.5)));
  const X = M.map((v) => v / 2 ** sq);
  const c = [1, 1 / 2, 5 / 44, 1 / 66, 1 / 792, 1 / 15840, 1 / 665280];
  const Nm = new Float64Array(n * n), D = new Float64Array(n * n);
  let P: Float64Array = new Float64Array(n * n); for (let i = 0; i < n; i++) P[i * n + i] = 1;
  for (let k = 0; k <= 6; k++) {
    if (k > 0) P = matmul(P, X, n);
    const sgn = k % 2 ? -1 : 1;
    for (let i = 0; i < n * n; i++) { Nm[i] += c[k]! * P[i]!; D[i] += sgn * c[k]! * P[i]!; }
  }
  let E = solve(D, Nm, n);
  for (let s = 0; s < sq; s++) E = matmul(E, E, n);
  return E;
}

/** D^-1 B by Gaussian elimination with partial pivoting. */
function solve(D: Float64Array, B: Float64Array, n: number): Float64Array {
  const a = D.slice(), x = B.slice();
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(a[i * n + k]!) > Math.abs(a[p * n + k]!)) p = i;
    if (p !== k) for (let j = 0; j < n; j++) {
      [a[k * n + j], a[p * n + j]] = [a[p * n + j]!, a[k * n + j]!];
      [x[k * n + j], x[p * n + j]] = [x[p * n + j]!, x[k * n + j]!];
    }
    for (let i = k + 1; i < n; i++) {
      const f = a[i * n + k]! / a[k * n + k]!;
      if (f === 0) continue;
      for (let j = k; j < n; j++) a[i * n + j] -= f * a[k * n + j]!;
      for (let j = 0; j < n; j++) x[i * n + j] -= f * x[k * n + j]!;
    }
  }
  for (let k = n - 1; k >= 0; k--) for (let j = 0; j < n; j++) {
    let s = x[k * n + j]!;
    for (let i = k + 1; i < n; i++) s -= a[k * n + i]! * x[i * n + j]!;
    x[k * n + j] = s / a[k * n + k]!;
  }
  return x;
}

/** Storage inventory on the grid ts for x' = A x + b, x(0) = 0 (exact, step by step). */
function storageResponse(A: Float64Array, b: Float64Array, ts: Float64Array): Float64Array {
  const n = N + 1, M = new Float64Array(n * n);
  for (let i = 0; i < N; i++) { for (let j = 0; j < N; j++) M[i * n + j] = A[i * N + j]!; M[i * n + N] = b[i]!; }
  const out = new Float64Array(ts.length);
  let z = new Float64Array(n); z[N] = 1;
  for (let k = 1; k < ts.length; k++) {
    const P = expm(M.map((v) => v * (ts[k]! - ts[k - 1]!)), n), z2 = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += P[i * n + j]! * z[j]!; z2[i] = s; }
    z = z2; out[k] = z[C.st]!;
  }
  return out;
}

function timeGrid(endS: number, n = 400): Float64Array {
  const t = new Float64Array(n + 1);
  for (let k = 0; k < n; k++) t[k + 1] = 60 * (endS / 60) ** (k / (n - 1));
  return t;
}

export interface FuelCycleResult {
  /** NaN when no TBR up to 3 reaches the doubling time. */
  tbrRequired: number;
  startupKg: number;
  reserveKg: number;
  /** When storage bottoms out, days. */
  inflectionDays: number;
  /** Storage inventory vs time at the required TBR, days and kg. */
  tDays: Float64Array;
  storageKg: Float64Array;
}

const reserveKg = (p: FuelCycleParams) => (p.burnKgPerS / p.tbe) * p.reserveQ * p.reserveH * H;

/** Response of storage to TBR (affine): h0 + TBR h1, plus decay of the start-up inventory g. */
function responses(p: FuelCycleParams, endS: number) {
  const ts = timeGrid(endS), { A, b0, b1 } = system(p);
  return { ts, h0: storageResponse(A, b0, ts), h1: storageResponse(A, b1, ts), g: ts.map((t) => Math.exp(-LAMBDA * t)) };
}

function startupFor(r: ReturnType<typeof responses>, tbr: number, ires: number, upTo = r.ts.length): number {
  let s = 0;
  for (let k = 0; k < upTo; k++) s = Math.max(s, (ires - r.h0[k]! - tbr * r.h1[k]!) / r.g[k]!);
  return s;
}

export function requiredTbr(over: Partial<FuelCycleParams> = {}): FuelCycleResult {
  const p = { ...FUEL_CYCLE_DEFAULTS, ...over }, ires = reserveKg(p);
  const r = responses(p, p.doublingYr * YR), last = r.ts.length - 1;
  const resid = (tbr: number) => {
    const i0 = startupFor(r, tbr, ires);
    return i0 * r.g[last]! + r.h0[last]! + tbr * r.h1[last]! - 2 * i0;
  };
  let lo = 1, hi = 3, tbr = NaN;
  if (resid(hi) >= 0) {
    for (let it = 0; it < 50 && hi - lo > 1e-7; it++) { const mid = 0.5 * (lo + hi); if (resid(mid) < 0) lo = mid; else hi = mid; }
    tbr = 0.5 * (lo + hi);
  }
  const t = Number.isFinite(tbr) ? tbr : 3, i0 = startupFor(r, t, ires);
  const storageKg = r.ts.map((_, k) => i0 * r.g[k]! + r.h0[k]! + t * r.h1[k]!);
  let kmin = 0; storageKg.forEach((v, k) => { if (v < storageKg[kmin]!) kmin = k; });
  return { tbrRequired: tbr, startupKg: i0, reserveKg: ires, inflectionDays: r.ts[kmin]! / DAY, tDays: r.ts.map((x) => x / DAY), storageKg };
}

/** The doubling time a plant with this TBR reaches (years; Infinity if storage never doubles within 100 yr). */
export function doublingTime(tbr: number, over: Partial<FuelCycleParams> = {}): { years: number; startupKg: number } {
  const p = { ...FUEL_CYCLE_DEFAULTS, ...over }, ires = reserveKg(p);
  const r = responses(p, 100 * YR);
  // the start-up inventory is set by the early dip (days), long before any doubling
  const i0 = startupFor(r, tbr, ires);
  for (let k = 1; k < r.ts.length; k++) {
    const s = i0 * r.g[k]! + r.h0[k]! + tbr * r.h1[k]!;
    if (r.ts[k]! > 30 * DAY && s >= 2 * i0) {
      const s0 = i0 * r.g[k - 1]! + r.h0[k - 1]! + tbr * r.h1[k - 1]!;
      const f = (2 * i0 - s0) / (s - s0);
      return { years: (r.ts[k - 1]! + f * (r.ts[k]! - r.ts[k - 1]!)) / YR, startupKg: i0 };
    }
  }
  return { years: Infinity, startupKg: i0 };
}
