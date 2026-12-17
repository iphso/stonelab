/** Moist-air and droplet thermodynamics: a port of stonelab.spray_tower's
 * constants and helpers (scalar functions; the Python ones are vectorized). */

export const P_ATM = 101325.0;
export const R_D = 287.05, R_V = 461.5, R_U = 8.314;
export const M_W = 0.018015;
export const CP_A = 1006.0, CP_V = 1860.0, CP_L = 4186.0;
export const L0 = 2.501e6;
export const RHO_L = 998.0;
export const EPS0 = 8.854e-12;            // spray_tower's value (stonelab.ehd uses 8.8541878128e-12)
export const EPS_R_W = 80.0;
export const G = 9.81;
export const MU_G = 1.81e-5;
export const K_G = 0.026;
export const PR = 0.71, SC = 0.60;
export const D_MOL = 2.4e-5;
export const SC_T = 0.85;
export const KAPPA = 0.41;
export const E_BREAKDOWN_V_M = 2.4e6;
export const S_ACT = 3e-3;
export const R_FOG0 = 0.5e-6;
export const CSANADY_BETA = 1.0;
export const PUMP_EFF = 0.6;
export const NOZZLE_CD = 0.85;             // nozzle velocity coefficient v0 / sqrt(2 dp / rho_l) for the pump pressure
export const NOZZLE_CD_TOKGOZ2019 = 0.67;  // measured on pressure-swirl atomizers (0.62-0.72; spray_tower.NOZZLE_CD_TOKGOZ2019)
export const NU_G = 1.6e-5;

export function pSat(T: number): number {
  T = Math.min(Math.max(T, -60), 150);
  return 611.21 * Math.exp((18.678 - T / 234.5) * (T / (257.14 + T)));
}
export const dpSatDT = (T: number) => (pSat(T + 1e-3) - pSat(T - 1e-3)) / (2 * 1e-3);
export const latent = (T: number) => L0 + (CP_V - CP_L) * T;
export const wFromPv = (pv: number) => 0.622 * pv / (P_ATM - pv);
export const pvFromW = (w: number) => w * P_ATM / (0.622 + w);
export const rhoDry = (T: number, w: number) => (P_ATM - pvFromW(w)) / (R_D * (T + 273.15));
export const surfaceTension = (T: number) => 0.0756 - 1.4e-4 * T;
export const vaporDiffusivity = (T: number) => 2.11e-5 * ((T + 273.15) / 273.15) ** 1.94;
export const wSat = (T: number) => wFromPv(pSat(T));
export const hMoist = (T: number, w: number, l = 0) => CP_A * T + w * (L0 + CP_V * T) + l * CP_L * T;

export function kelvinThomson(a: number, q: number, T: number): number {
  const term = 2 * surfaceTension(T) / a - (1 - 1 / EPS_R_W) * q * q / (32 * Math.PI ** 2 * EPS0 * a ** 4);
  return Math.exp(Math.min(Math.max(M_W / (RHO_L * R_U * (T + 273.15)) * term, -5), 5));
}
export const rayleighCharge = (a: number, T: number) => 8 * Math.PI * Math.sqrt(EPS0 * surfaceTension(T) * a ** 3);
export function cunningham(a: number): number { const kn = 0.066e-6 / a; return 1 + kn * (1.257 + 0.4 * Math.exp(-1.1 / kn)); }

export function terminalVelocity(a: number, rhoG = 1.15): number {
  let v = 2 * RHO_L * G * a * a / (9 * MU_G);
  for (let k = 0; k < 10; k++) { const re = rhoG * v * 2 * a / MU_G; v = 2 * RHO_L * G * a * a / (9 * MU_G * (1 + 0.15 * re ** 0.687)); }
  return v;
}

/** [nu, sh] Ranz-Marshall transfer numbers */
export function transferNumbers(a: number, vRel: number, rhoG: number): [number, number] {
  const re = rhoG * Math.abs(vRel) * 2 * a / MU_G, s = 0.6 * Math.sqrt(re);
  return [2 + s * PR ** (1 / 3), 2 + s * SC ** (1 / 3)];
}

/** [dm/dt (kg/s, + = condensation), convective heat into the drop (W)] */
export function dropRates(a: number, q: number, Td: number, Tg: number, w: number, nu: number, sh: number): [number, number] {
  const D = vaporDiffusivity(Tg);
  const rvInf = pvFromW(w) / (R_V * (Tg + 273.15));
  const rvS = pSat(Td) * kelvinThomson(a, q, Td) / (R_V * (Td + 273.15));
  return [2 * Math.PI * a * sh * D * (rvInf - rvS), 2 * Math.PI * a * nu * K_G * (Tg - Td)];
}

/** Quasi-steady drop temperature (Newton, `iters` steps from T0 or Tg - 0.5). */
export function wetBulb(a: number, q: number, Tg: number, w: number, nu: number, sh: number, iters = 6, T0?: number): number {
  const D = vaporDiffusivity(Tg);
  const rvInf = pvFromW(w) / (R_V * (Tg + 273.15));
  let Td = T0 === undefined ? Tg - 0.5 : T0;
  for (let k = 0; k < iters; k++) {
    const Tk = Td + 273.15, kt = kelvinThomson(a, q, Td);
    const rvS = pSat(Td) * kt / (R_V * Tk);
    const drv = dpSatDT(Td) * kt / (R_V * Tk) - rvS / Tk;
    const f = nu * K_G * (Tg - Td) + latent(Td) * sh * D * (rvInf - rvS);
    const df = -nu * K_G - latent(Td) * sh * D * drv;
    Td = Td - f / df;
  }
  return Td;
}

// ---- drop model "as_conduction" (CFDConfig.dropModel): Abramzon & Sirignano (1989) film model with Stefan
// flow, and finite liquid conductivity with internal circulation (spray_tower.film_as / conduction_lag)
export const kLiquid = (T: number) => 0.5706 + 1.756e-3 * T - 6.46e-6 * T * T;
export const muLiquid = (T: number) => 2.414e-5 * 10 ** (247.8 / (T + 133.15));
/** log(1 + B) / B, = 1 at B = 0. */
const ln1pOver = (B: number) => (Math.abs(B) < 1e-6 ? 1 - 0.5 * B : Math.log1p(B) / B);
const filmF = (B: number) => (1 + B) ** 0.7 * ln1pOver(B);

/** [effective nu, effective sh, chi]: the A-S film model as the (nu, sh) dropRates / wetBulb take, plus the
 * internal-circulation factor of the effective liquid conductivity (spray_tower.film_as). */
export function filmAs(a: number, q: number, vRel: number, rhoG: number, Td: number, w: number, nu0: number, sh0: number): [number, number, number] {
  const pvS = pSat(Td) * kelvinThomson(a, q, Td);
  const Ys = 0.622 * pvS / (P_ATM - 0.378 * pvS);
  const Yi = w / (1 + w);
  const BM = Math.max((Ys - Yi) / (1 - Ys), -0.9);
  const shS = 2 + (sh0 - 2) / filmF(BM);
  const cpG = (CP_A + w * CP_V) / (1 + w);
  const le = SC / PR;
  let nuS = nu0;
  for (let k = 0; k < 2; k++) {
    const BT = Math.max((1 + BM) ** (CP_V / cpG * shS / nuS / le) - 1, -0.9);
    nuS = 2 + (nu0 - 2) / filmF(BT);
  }
  const BT = Math.max((1 + BM) ** (CP_V / cpG * shS / nuS / le) - 1, -0.9);
  const re = rhoG * Math.abs(vRel) * 2 * a / MU_G;
  const us = Math.abs(vRel) * (MU_G / muLiquid(Td)) * 12.69 * Math.max(re, 1e-30) ** (1 / 3) / (1 + BT) / 32;
  const pe = 2 * a * us * RHO_L * CP_L / kLiquid(Td);
  const chi = 1.86 + 0.86 * Math.tanh(2.225 * Math.log10(Math.max(pe, 1e-30) / 30));
  return [nuS * ln1pOver(BT), shS * ln1pOver(BM) / (1 - Ys), chi];
}

/** f(Bi) - 1: the drop's thermal time with internal conduction is (1 + lag) times the gas-side one
 * (the sphere's slowest conduction mode, rational fit; spray_tower.conduction_lag). */
export function conductionLag(Bi: number): number {
  const c1 = 0.38955552, c2 = 0.15633566, c3 = 0.0620311;
  return (1 + (c1 + 0.2) * Bi + c2 * Bi * Bi + 3 / Math.PI ** 2 * c3 * Bi ** 3) / (1 + c1 * Bi + c3 * Bi * Bi) - 1;
}

/** Radial faces with an exact wall cell dr_wall, geometric growth up to a uniform core of width ~dr_core
 * (spray_tower.core_graded_radial_faces; CFDConfig.drCore). The cell count follows from the lengths. */
export function coreGradedRadialFaces(R: number, drWall: number, growth: number, drCore: number): Float64Array {
  const widths = [drWall];
  let sum = drWall;
  while (widths[widths.length - 1] * growth < drCore && sum + widths[widths.length - 1] * growth < R) {
    widths.push(widths[widths.length - 1] * growth);
    sum += widths[widths.length - 1];
  }
  // numpy sums the widths in order (cumsum / sum): the same order here
  let s = 0; for (const w of widths) s += w;
  const rest = R - s;
  const nCore = Math.max(1, Math.ceil(rest / drCore - 1e-9));
  for (let k = 0; k < nCore; k++) widths.push(rest / nCore);
  const edges = new Float64Array(widths.length + 1);
  let c = 0;
  edges[0] = R;
  for (let k = 0; k < widths.length; k++) { c += widths[k]; edges[k + 1] = R - c; }
  edges[widths.length] = 0;
  for (let k = 0; k < edges.length; k++) edges[k] = Math.min(Math.max(edges[k], 0), R);
  return edges.sort();
}

/** nr radial cells, geometric from the wall inward up to the uniform core size (graded_radial_faces). */
export function gradedRadialFaces(R: number, nr: number, drWall: number, growth: number): Float64Array {
  let widths = new Float64Array(nr);
  for (let it = 0; it < 60; it++) {
    widths = new Float64Array(nr);
    widths[0] = drWall;
    for (let k = 1; k < nr; k++) widths[k] = widths[k - 1] * growth;
    let before = 0;
    for (let k = 0; k < nr; k++) {
      const cap = (R - before) / (nr - k);
      if (widths[k] > cap) { for (let j = k; j < nr; j++) widths[j] = cap; break; }
      before += widths[k];
    }
    let sum = 0; for (const w of widths) sum += w;
    if (Math.abs(sum - R) < 1e-12 * R) break;
    // spray_tower rebuilds from the same dr_wall every pass, so the scaled widths of the
    // last pass are the result (the loop never converges unless the cap pass is exact)
    for (let k = 0; k < nr; k++) widths[k] *= R / sum;
  }
  const edges = new Float64Array(nr + 1);
  let c = 0;
  edges[0] = R;
  for (let k = 0; k < nr; k++) { c += widths[k]; edges[k + 1] = Math.min(Math.max(R - c, 0), R); }
  return edges.sort();
}

// ---- inverse normal CDF to scipy precision (lognormal_bins uses norm.ppf)
/** erfc, W. J. Cody's rational approximations (|rel err| < 1e-15). */
export function erfc(x: number): number {
  const ax = Math.abs(x);
  let r: number;
  if (ax < 0.5) {
    const t = x * x;
    const top = (((0.185777706184603153 * t + 3.16112374387056560) * t + 113.864154151050156) * t + 377.485237685302021) * t + 3209.37758913846947;
    const bot = (((t + 23.6012909523441209) * t + 244.024637934444173) * t + 1282.61652607737228) * t + 2844.23683343917062;
    return 1 - x * top / bot;
  } else if (ax < 4) {
    const top = (((((((2.15311535474403846e-8 * ax + 0.564188496988670089) * ax + 8.88314979438837594) * ax + 66.1191906371416295) * ax
      + 298.635138197400131) * ax + 881.952221241769090) * ax + 1712.04761263407058) * ax + 2051.07837782607147) * ax + 1230.33935479799725;
    const bot = (((((((ax + 15.7449261107098347) * ax + 117.693950891312499) * ax + 537.181101862009858) * ax + 1621.38957456669019) * ax
      + 3290.79923573345963) * ax + 4362.61909014324716) * ax + 3439.36767414372164) * ax + 1230.33935480374942;
    r = Math.exp(-ax * ax) * top / bot;
  } else {
    const z = 1 / (ax * ax);
    const top = ((((0.0163153871373020978 * z + 0.305326634961232344) * z + 0.360344899949804439) * z + 0.125781726111229246) * z + 0.0160837851487422766) * z + 6.58749161529837803e-4;
    const bot = ((((z + 2.56852019228982242) * z + 1.87295284992346725) * z + 0.527905102951428412) * z + 0.0605183413124413191) * z + 2.33520497626869185e-3;
    r = Math.exp(-ax * ax) / ax * (0.564189583547756287 - z * top / bot);
  }
  return x < 0 ? 2 - r : r;
}
const normCdf = (x: number) => 0.5 * erfc(-x / Math.SQRT2);

/** Acklam's inverse normal CDF refined by two Newton steps on the exact CDF. */
export function normPpf(p: number): number {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  let x: number;
  if (p < 0.02425) { const q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  else if (p > 1 - 0.02425) return -normPpf(1 - p);
  else { const q = p - 0.5, r = q * q; x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
  for (let k = 0; k < 2; k++) x -= (normCdf(x) - p) / (Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI));
  return x;
}

/** Diameters of n equal-mass lognormal bins (lognormal_bins). */
export function lognormalBins(mmd: number, gsd: number, n: number): Float64Array {
  return Float64Array.from({ length: n }, (_, k) => mmd * Math.exp(Math.log(Math.max(gsd, 1 + 1e-6)) * normPpf((k + 0.5) / n)));
}

export interface Injector {
  z: number; flowKgS: number; T_C: number; dMmd: number;
  gsd?: number; v0?: number; coneHalfAngleDeg?: number; rRing?: number; axisAngleDeg?: number;
  qFracRayleigh?: number; polarity?: number;
}

export interface Inlet {
  U: number; T_C: number; RH: number; lwcKgM3: number; mistMmd: number; mistGsd: number; ccnPerM3?: number;
}
