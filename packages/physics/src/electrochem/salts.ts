// Bath properties of rare-earth chloride/fluoride electrolytes. T in K, SI units, the shape of
// mhd/materials.ts. Pure-component correlations are Janz's NIST compilations (NSRDS-NBS 15,
// JPCRD 1974/1975), read from the NIST reprints (phoenix/data/literature.json, ids in each
// source string). Outside a correlation's range the value is extrapolated and `extrapolated`
// says so.
//
// Mixtures: kappa_mix = deviation x exp(sum x_i ln kappa_i) (ln-linear in mole fraction). The
// deviation is CALIBRATED on Potapov 2007's LiCl-NdCl3 series (12 compositions 5-90 mol %, 1073 K):
// 0.88, residual sigma_ln 0.05. Blind checks (phoenix/validation): (LiCl-KCl)eut + 80 mol % NdCl3
// (Salyulev 2018) within 1 % at 1000-1100 K; KCl-NdCl3 (Mochinaga 1991, fig-read) reads 5-23 % high.
// LiF in a chloride bath and DyCl3 mixtures are untested, so sigma_ln is 0.15 (covers the KCl
// residuals). The earlier uncalibrated default (0.6 with the Janz NdCl3 end-member) was ~1.6x low.
// Density mixes by additive molar volumes (good to 0.2 % for LiCl-KCl, literature.md).

import { ATOMIC_MASS } from "./faraday";

export interface Correlation {
  f: (T: number) => number;
  range: [number, number];
  source: string;
}

export interface SaltProps {
  name: string;
  M: number;            // kg/mol
  rho: Correlation;     // kg/m^3
  kappa: Correlation;   // S/m
  eta?: Correlation;    // Pa s
}

const M = (formula: Record<string, number>) => Object.entries(formula).reduce((s, [el, k]) => s + k * ATOMIC_MASS[el], 0) / 1000;

export const SALTS: Record<string, SaltProps> = {
  LiCl: {
    name: "LiCl", M: M({ Li: 1, Cl: 1 }),
    rho: { f: T => 1884.2 - 0.4328 * T, range: [894, 1054], source: "Janz, mp_licl_rho (verified)" },
    kappa: { f: T => -206.47 + 1.21271 * T - 0.00037641 * T * T, range: [917, 1056], source: "Janz, mp_licl_kappa (verified)" },
    eta: { f: T => 3.306e-5 * Math.exp(3526.03 / T), range: [902.9, 1082.9], source: "Janz, mp_licl_eta (verified)" },
  },
  KCl: {
    name: "KCl", M: M({ K: 1, Cl: 1 }),
    rho: { f: T => 2135.9 - 0.5831 * T, range: [1053, 1212], source: "Janz, mp_kcl_rho (verified)" },
    kappa: { f: T => -399.005 + 0.90222 * T - 0.0003 * T * T, range: [1063, 1198], source: "Janz, mp_kcl_kappa (verified)" },
    eta: { f: T => 4.984e-5 * Math.exp(3314.18 / T), range: [1056.5, 1202], source: "Janz, mp_kcl_eta (verified)" },
  },
  LiF: {
    name: "LiF", M: M({ Li: 1, F: 1 }),
    rho: { f: T => 2358.1 - 0.4902 * T, range: [1149, 1320], source: "Janz, mp_lif_rho (verified)" },
    kappa: { f: T => -1503.89 + 3.5354 * T - 0.00128145 * T * T, range: [1148.2, 1310.2], source: "Janz, mp_lif_kappa (verified)" },
    eta: { f: T => 1.8549e-4 * Math.exp(2823.04 / T), range: [1140, 1348], source: "Janz, mp_lif_eta (verified)" },
  },
  NdCl3: {
    name: "NdCl3", M: M({ Nd: 1, Cl: 3 }),
    rho: { f: T => 4264.2 - 0.93014 * T, range: [1082, 1272], source: "Janz, mp_ndcl3_rho (verified)" },
    // Potapov, Rycerz & Gaune-Escard 2007 (Z. Naturforsch. 62a 431, Table 2, +-2 %), not Janz's older
    // -201.8 + 0.2527 T, which reads 25 % lower at 1073 K and is inconsistent with Potapov's LiCl-NdCl3 series.
    kappa: { f: T => 100 * (-2.3342 + 3.5216e-3 * T - 0.44775e-6 * T * T), range: [1033, 1210], source: "Potapov 2007 Table 2 (verified, phoenix/data/validation_sources.md B1)" },
    eta: { f: T => 0.0412037 - 2.2755e-5 * T - 4.0865e-8 * T * T + 2.7019e-11 * T ** 3, range: [1160, 1240], source: "Janz, mp_ndcl3_eta (verified)" },
  },
  DyCl3: {
    name: "DyCl3", M: M({ Dy: 1, Cl: 3 }),
    rho: { f: T => 4266.8 - 0.6821 * T, range: [965, 1270], source: "Janz, mp_dycl3_rho (verified)" },
    kappa: { f: T => 177.23 - 0.71242 * T + 0.00087014 * T * T - 2.8983e-7 * T ** 3, range: [950, 1270], source: "Janz, mp_dycl3_kappa (verified)" },
    eta: { f: T => 0.046764 + 2.253e-6 * T - 8.651e-8 * T * T + 4.515e-11 * T ** 3, range: [1205, 1272], source: "Janz, mp_dycl3_eta (verified)" },
  },
  PrCl3: {
    name: "PrCl3", M: M({ Pr: 1, Cl: 3 }),
    rho: { f: T => 4012.0 - 0.74165 * T, range: [1102, 1257], source: "Janz, mp_prcl3_rho (verified)" },
    kappa: { f: T => 3617.0 * Math.exp(-4155.55 / T), range: [1097, 1238], source: "Janz, mp_prcl3_kappa (verified)" },
  },
};

export interface Value { value: number; extrapolated: boolean }

export function evalCorrelation(c: Correlation, T: number): Value {
  return { value: c.f(T), extrapolated: T < c.range[0] || T > c.range[1] };
}

/** Composition in mass fractions -> mole fractions. */
export function moleFractions(wt: Record<string, number>): Record<string, number> {
  const mol: Record<string, number> = {};
  let tot = 0;
  for (const [s, w] of Object.entries(wt)) { const m = w / SALTS[s].M; mol[s] = m; tot += m; }
  for (const s of Object.keys(mol)) mol[s] /= tot;
  return mol;
}

export interface MixProps {
  x: Record<string, number>;
  rho: number;
  kappa: number;
  /** Pa s. ESTIMATE: ln-linear in mole fraction over the components that have a viscosity
   * correlation (renormalised); NaN if none does. Pure-salt correlations are extrapolated below
   * their melting points, so treat it as a factor-of-~1.5 number. */
  eta: number;
  /** 1-sigma of ln(kappa) of the estimate. */
  sigmaLnKappa: number;
  extrapolated: string[];
}

export const MIX_DEVIATION = 0.88;
export const MIX_SIGMA_LN = 0.15;

export function mixture(wt: Record<string, number>, T: number, deviation = MIX_DEVIATION): MixProps {
  const x = moleFractions(wt);
  let Vm = 0, mass = 0, lnK = 0, lnEta = 0, xEta = 0;
  const extrapolated: string[] = [];
  for (const [s, xi] of Object.entries(x)) {
    const p = SALTS[s];
    const rho = evalCorrelation(p.rho, T), k = evalCorrelation(p.kappa, T);
    if (rho.extrapolated || k.extrapolated) extrapolated.push(s);
    Vm += xi * p.M / rho.value; mass += xi * p.M;
    lnK += xi * Math.log(Math.max(k.value, 1e-3));
    if (p.eta) { lnEta += xi * Math.log(Math.max(p.eta.f(T), 1e-5)); xEta += xi; }
  }
  return { x, rho: mass / Vm, kappa: deviation * Math.exp(lnK), eta: xEta > 0 ? Math.exp(lnEta / xEta) : NaN, sigmaLnKappa: MIX_SIGMA_LN, extrapolated };
}
