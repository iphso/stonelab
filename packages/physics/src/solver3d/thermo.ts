// Drop and humid-air thermodynamics for Solver3D's spray: a line-by-line port of stonelab.spray_tower
// (the Python reference: p_sat, dp_sat_dT, latent, rho_dry, vapor_diffusivity, kelvin_thomson,
// transfer_numbers, drop_rates, wet_bulb, k_liquid, mu_liquid, film_as, conduction_lag), as WGSL for
// the parcel kernel and as a TypeScript mirror for the unit tests against the Python functions
// (test/solver3d/thermo.test.ts, fixtures from test/solver3d/make_thermo_fixtures.py).
//
// One deliberate difference: dp_sat_dT is the analytic derivative (the Python's central difference
// with h = 1e-3 K loses ~4 digits in f32); the two agree to ~1e-6 relative in f64.

export const THERMO = {
  P_ATM: 101325.0,
  R_D: 287.05,
  R_V: 461.5,
  R_U: 8.314,
  M_W: 0.018015,
  CP_A: 1006.0,
  CP_V: 1860.0,
  CP_L: 4186.0,
  L0: 2.501e6,
  RHO_L: 998.0,
  EPS0: 8.854e-12,
  EPS_R_W: 80.0,
  MU_G: 1.81e-5,
  K_G: 0.026,
  PR: 0.71,
  SC: 0.6,
} as const;

const C = THERMO;

export const pSat = (T: number) => {
  const t = Math.min(Math.max(T, -60), 150);
  return 611.21 * Math.exp((18.678 - t / 234.5) * (t / (257.14 + t)));
};
export const dpSatdT = (T: number) => {
  const t = Math.min(Math.max(T, -60), 150);
  const d = -(1 / 234.5) * (t / (257.14 + t)) + (18.678 - t / 234.5) * (257.14 / (257.14 + t) ** 2);
  return pSat(t) * d;
};
export const latent = (T: number) => C.L0 + (C.CP_V - C.CP_L) * T;
export const pvFromW = (w: number) => (w * C.P_ATM) / (0.622 + w);
export const wFromPv = (pv: number) => (0.622 * pv) / (C.P_ATM - pv);
export const rhoDry = (T: number, w: number) => (C.P_ATM - pvFromW(w)) / (C.R_D * (T + 273.15));
export const surfaceTension = (T: number) => 0.0756 - 1.4e-4 * T;
export const vaporDiffusivity = (T: number) => 2.11e-5 * ((T + 273.15) / 273.15) ** 1.94;
export const kelvinThomson = (a: number, q: number, T: number) => {
  const term = (2 * surfaceTension(T)) / a - ((1 - 1 / C.EPS_R_W) * q * q) / (32 * Math.PI ** 2 * C.EPS0 * a ** 4);
  return Math.exp(Math.min(Math.max((C.M_W / (C.RHO_L * C.R_U * (T + 273.15))) * term, -5), 5));
};
export const transferNumbers = (a: number, vrel: number, rhoG: number): [number, number] => {
  const re = (rhoG * Math.abs(vrel) * 2 * a) / C.MU_G;
  const s = 0.6 * Math.sqrt(re);
  return [2 + s * C.PR ** (1 / 3), 2 + s * C.SC ** (1 / 3)];
};
export const dropRates = (a: number, q: number, Td: number, Tg: number, w: number, nu: number, sh: number): [number, number] => {
  const D = vaporDiffusivity(Tg);
  const rvInf = pvFromW(w) / (C.R_V * (Tg + 273.15));
  const rvS = (pSat(Td) * kelvinThomson(a, q, Td)) / (C.R_V * (Td + 273.15));
  return [2 * Math.PI * a * sh * D * (rvInf - rvS), 2 * Math.PI * a * nu * C.K_G * (Tg - Td)];
};
export const wetBulb = (a: number, q: number, Tg: number, w: number, nu: number, sh: number, iters = 6, T0?: number) => {
  const D = vaporDiffusivity(Tg);
  const rvInf = pvFromW(w) / (C.R_V * (Tg + 273.15));
  let Td = T0 ?? Tg - 0.5;
  for (let i = 0; i < iters; i++) {
    const Tk = Td + 273.15;
    const kt = kelvinThomson(a, q, Td);
    const rvS = (pSat(Td) * kt) / (C.R_V * Tk);
    const drv = (dpSatdT(Td) * kt) / (C.R_V * Tk) - rvS / Tk;
    const f = nu * C.K_G * (Tg - Td) + latent(Td) * sh * D * (rvInf - rvS);
    const df = -nu * C.K_G - latent(Td) * sh * D * drv;
    Td -= f / df;
  }
  return Td;
};
export const kLiquid = (T: number) => 0.5706 + 1.756e-3 * T - 6.46e-6 * T * T;
export const muLiquid = (T: number) => 2.414e-5 * 10 ** (247.8 / (T + 133.15));
const ln1pOver = (B: number) => (Math.abs(B) < 1e-6 ? 1 - 0.5 * B : Math.log1p(B) / B);
const filmF = (B: number) => (1 + B) ** 0.7 * ln1pOver(B);
export const filmAS = (a: number, q: number, vrel: number, rhoG: number, Td: number, _Tg: number, w: number, nu0: number, sh0: number): [number, number, number] => {
  const pvS = pSat(Td) * kelvinThomson(a, q, Td);
  const Ys = (0.622 * pvS) / (C.P_ATM - 0.378 * pvS);
  const Yi = w / (1 + w);
  const BM = Math.max((Ys - Yi) / (1 - Ys), -0.9);
  const shS = 2 + (sh0 - 2) / filmF(BM);
  const cpG = (C.CP_A + w * C.CP_V) / (1 + w);
  const le = C.SC / C.PR;
  let nuS = nu0;
  for (let i = 0; i < 2; i++) {
    const BT = Math.max((1 + BM) ** (((C.CP_V / cpG) * shS) / nuS / le) - 1, -0.9);
    nuS = 2 + (nu0 - 2) / filmF(BT);
  }
  const BT = Math.max((1 + BM) ** (((C.CP_V / cpG) * shS) / nuS / le) - 1, -0.9);
  const re = (rhoG * Math.abs(vrel) * 2 * a) / C.MU_G;
  const us = (Math.abs(vrel) * (C.MU_G / muLiquid(Td)) * 12.69 * Math.max(re, 1e-30) ** (1 / 3)) / (1 + BT) / 32;
  const pe = (2 * a * us * C.RHO_L * C.CP_L) / kLiquid(Td);
  const chi = 1.86 + 0.86 * Math.tanh(2.225 * Math.log10(Math.max(pe, 1e-30) / 30));
  return [nuS * ln1pOver(BT), (shS * ln1pOver(BM)) / (1 - Ys), chi];
};
export const conductionLag = (Bi: number) => {
  const [c1, c2, c3] = [0.38955552, 0.15633566, 0.0620311];
  return (1 + (c1 + 0.2) * Bi + c2 * Bi * Bi + (3 / Math.PI ** 2) * c3 * Bi ** 3) / (1 + c1 * Bi + c3 * Bi * Bi) - 1;
};


// ---- mist (spray_tower / spray_cfd mist helpers) ----
export const cunningham = (a: number) => {
  const kn = 0.066e-6 / a;
  return 1 + kn * (1.257 + 0.4 * Math.exp(-1.1 / kn));
};
/** spray_tower.terminal_velocity (10 Schiller-Naumann iterations, no Cunningham). */
export const terminalVelocity = (a: number, rhoG = 1.15) => {
  let v = (2 * C.RHO_L * 9.81 * a * a) / (9 * C.MU_G);
  for (let i = 0; i < 10; i++) {
    const re = (rhoG * v * 2 * a) / C.MU_G;
    v = (2 * C.RHO_L * 9.81 * a * a) / (9 * C.MU_G * (1 + 0.15 * re ** 0.687));
  }
  return v;
};
/** Talbot et al. (1980) thermophoretic coefficient K_th for radius a, mean free path lam, k_p. */
export const thermophoreticK = (a: number, lam: number, kp = 0.6) => {
  const kn = lam / a;
  const kr = C.K_G / kp;
  return (2 * 1.17 * cunningham(a) * (kr + 2.18 * kn)) / ((1 + 3 * 1.14 * kn) * (1 + 2 * kr + 4.36 * kn));
};
/** Wood (1981) turbulent deposition velocity, as spray_cfd._mist_deposition. */
export const woodDeposition = (a: number, uStar: number, nu = 1.6e-5) => {
  const tauP = (C.RHO_L * (2 * a) ** 2 * cunningham(a)) / (18 * C.MU_G);
  const tp = (tauP * uStar * uStar) / nu;
  return Math.min(4.5e-4 * tp * tp, 0.13) * uStar;
};
/** spray_cfd._scavenge_rate's collection efficiency of a mist drop a_m by a collector a_c at relative
 * speed vr with charge^2 q2 (impaction + image-charge attraction). */
export const scavengeEfficiency = (am: number, ac: number, vr: number, q2: number) => {
  const v = Math.max(vr, 1e-3);
  const stk = (C.RHO_L * (2 * am) ** 2 * v) / (18 * C.MU_G * 2 * ac);
  const eImp = (stk / (stk + 0.25)) ** 2;
  const kim = (q2 * am * am * cunningham(am)) / (3 * Math.PI ** 2 * C.EPS0 * C.MU_G * (2 * ac) ** 5 * v);
  return Math.min(eImp + Math.min(((15 * Math.PI) / 8 * kim) ** 0.4, 1.0), 1.0);
};

const f = (v: number) => {
  const s = String(v);
  return /[.eE]/.test(s) ? s : `${s}.0`;
};

/** The same functions in WGSL (f32). */
export const THERMO_WGSL = /* wgsl */ `
const P_ATM = ${f(C.P_ATM)};
const R_D = ${f(C.R_D)};
const R_V = ${f(C.R_V)};
const R_U = ${f(C.R_U)};
const M_W = ${f(C.M_W)};
const CP_A = ${f(C.CP_A)};
const CP_V = ${f(C.CP_V)};
const CP_L = ${f(C.CP_L)};
const L0 = ${f(C.L0)};
const RHO_LW = ${f(C.RHO_L)};
const EPS0 = ${f(C.EPS0)};
const EPS_R_W = ${f(C.EPS_R_W)};
const MU_G = ${f(C.MU_G)};
const K_G = ${f(C.K_G)};
const PR13 = ${f(C.PR ** (1 / 3))};
const SC13 = ${f(C.SC ** (1 / 3))};
const LE = ${f(C.SC / C.PR)};
const PI = 3.14159265358979;
fn pSat(T: f32) -> f32 { let t = clamp(T, -60.0, 150.0); return 611.21 * exp((18.678 - t / 234.5) * (t / (257.14 + t))); }
fn dpSatdT(T: f32) -> f32 {
  let t = clamp(T, -60.0, 150.0);
  let d = -(1.0 / 234.5) * (t / (257.14 + t)) + (18.678 - t / 234.5) * (257.14 / ((257.14 + t) * (257.14 + t)));
  return pSat(t) * d;
}
fn latentHeat(T: f32) -> f32 { return L0 + (CP_V - CP_L) * T; }
fn pvFromW(w: f32) -> f32 { return w * P_ATM / (0.622 + w); }
fn rhoDry(T: f32, w: f32) -> f32 { return (P_ATM - pvFromW(w)) / (R_D * (T + 273.15)); }
fn surfaceTension(T: f32) -> f32 { return 0.0756 - 1.4e-4 * T; }
fn vaporDiffusivity(T: f32) -> f32 { return 2.11e-5 * pow((T + 273.15) / 273.15, 1.94); }
fn kelvinThomson(a: f32, q: f32, T: f32) -> f32 {
  let term = 2.0 * surfaceTension(T) / a - (1.0 - 1.0 / EPS_R_W) * q * q / (32.0 * PI * PI * EPS0 * a * a * a * a);
  return exp(clamp(M_W / (RHO_LW * R_U * (T + 273.15)) * term, -5.0, 5.0));
}
fn transferNumbers(a: f32, vrel: f32, rhoG: f32) -> vec2f {
  let re = rhoG * abs(vrel) * 2.0 * a / MU_G;
  let s = 0.6 * sqrt(re);
  return vec2f(2.0 + s * PR13, 2.0 + s * SC13);
}
// (dm/dt, convective heat into the drop) at drop temperature Td.
fn dropRates(a: f32, q: f32, Td: f32, Tg: f32, w: f32, nu: f32, sh: f32) -> vec2f {
  let D = vaporDiffusivity(Tg);
  let rvInf = pvFromW(w) / (R_V * (Tg + 273.15));
  let rvS = pSat(Td) * kelvinThomson(a, q, Td) / (R_V * (Td + 273.15));
  return vec2f(2.0 * PI * a * sh * D * (rvInf - rvS), 2.0 * PI * a * nu * K_G * (Tg - Td));
}
fn wetBulb(a: f32, q: f32, Tg: f32, w: f32, nu: f32, sh: f32, iters: i32, T0: f32) -> f32 {
  let D = vaporDiffusivity(Tg);
  let rvInf = pvFromW(w) / (R_V * (Tg + 273.15));
  var Td = T0;
  for (var i = 0; i < iters; i++) {
    let Tk = Td + 273.15;
    let kt = kelvinThomson(a, q, Td);
    let rvS = pSat(Td) * kt / (R_V * Tk);
    let drv = dpSatdT(Td) * kt / (R_V * Tk) - rvS / Tk;
    let fv = nu * K_G * (Tg - Td) + latentHeat(Td) * sh * D * (rvInf - rvS);
    let df = -nu * K_G - latentHeat(Td) * sh * D * drv;
    Td = Td - fv / df;
  }
  return Td;
}
fn kLiquid(T: f32) -> f32 { return 0.5706 + 1.756e-3 * T - 6.46e-6 * T * T; }
fn muLiquid(T: f32) -> f32 { return 2.414e-5 * pow(10.0, 247.8 / (T + 133.15)); }
fn ln1pOver(B: f32) -> f32 { if (abs(B) < 1e-4) { return 1.0 - 0.5 * B + B * B / 3.0; } return log(1.0 + B) / B; }
fn filmF(B: f32) -> f32 { return pow(1.0 + B, 0.7) * ln1pOver(B); }
// Abramzon-Sirignano effective (nu, sh) and the internal-circulation factor chi.
fn filmAS(a: f32, q: f32, vrel: f32, rhoG: f32, Td: f32, Tg: f32, w: f32, nu0: f32, sh0: f32) -> vec3f {
  let pvS = pSat(Td) * kelvinThomson(a, q, Td);
  let Ys = 0.622 * pvS / (P_ATM - 0.378 * pvS);
  let Yi = w / (1.0 + w);
  let BM = max((Ys - Yi) / (1.0 - Ys), -0.9);
  let shS = 2.0 + (sh0 - 2.0) / filmF(BM);
  let cpG = (CP_A + w * CP_V) / (1.0 + w);
  var nuS = nu0;
  for (var i = 0; i < 2; i++) {
    let BTi = max(pow(1.0 + BM, CP_V / cpG * shS / nuS / LE) - 1.0, -0.9);
    nuS = 2.0 + (nu0 - 2.0) / filmF(BTi);
  }
  let BT = max(pow(1.0 + BM, CP_V / cpG * shS / nuS / LE) - 1.0, -0.9);
  let re = rhoG * abs(vrel) * 2.0 * a / MU_G;
  let us = abs(vrel) * (MU_G / muLiquid(Td)) * 12.69 * pow(max(re, 1e-30), 1.0 / 3.0) / (1.0 + BT) / 32.0;
  let pe = 2.0 * a * us * RHO_LW * CP_L / kLiquid(Td);
  let chi = 1.86 + 0.86 * tanh(2.225 * log(max(pe, 1e-30) / 30.0) / log(10.0));
  return vec3f(nuS * ln1pOver(BT), shS * ln1pOver(BM) / (1.0 - Ys), chi);
}
fn conductionLag(Bi: f32) -> f32 {
  let c1 = 0.38955552; let c2 = 0.15633566; let c3 = 0.0620311;
  return (1.0 + (c1 + 0.2) * Bi + c2 * Bi * Bi + 3.0 / (PI * PI) * c3 * Bi * Bi * Bi) / (1.0 + c1 * Bi + c3 * Bi * Bi) - 1.0;
}
fn cunningham(a: f32) -> f32 { let kn = 0.066e-6 / a; return 1.0 + kn * (1.257 + 0.4 * exp(-1.1 / kn)); }
fn terminalVelocity(a: f32, rhoG: f32) -> f32 {
  var v = 2.0 * RHO_LW * 9.81 * a * a / (9.0 * MU_G);
  for (var i = 0; i < 10; i++) {
    let re = rhoG * v * 2.0 * a / MU_G;
    v = 2.0 * RHO_LW * 9.81 * a * a / (9.0 * MU_G * (1.0 + 0.15 * pow(re, 0.687)));
  }
  return v;
}
fn thermophoreticK(a: f32, lam: f32) -> f32 {
  let kn = lam / a;
  let kr = K_G / 0.6;
  return 2.0 * 1.17 * cunningham(a) * (kr + 2.18 * kn) / ((1.0 + 3.0 * 1.14 * kn) * (1.0 + 2.0 * kr + 4.36 * kn));
}
fn woodDeposition(a: f32, uStar: f32, nu: f32) -> f32 {
  let tauP = RHO_LW * 4.0 * a * a * cunningham(a) / (18.0 * MU_G);
  let tp = tauP * uStar * uStar / nu;
  return min(4.5e-4 * tp * tp, 0.13) * uStar;
}
fn scavengeEfficiency(am: f32, ac: f32, vr: f32, q2: f32) -> f32 {
  let v = max(vr, 1e-3);
  let stk = RHO_LW * 4.0 * am * am * v / (18.0 * MU_G * 2.0 * ac);
  let eImp = (stk / (stk + 0.25)) * (stk / (stk + 0.25));
  let kim = q2 * am * am * cunningham(am) / (3.0 * PI * PI * EPS0 * MU_G * pow(2.0 * ac, 5.0) * v);
  return min(eImp + min(pow(15.0 * PI / 8.0 * kim, 0.4), 1.0), 1.0);
}
`;
