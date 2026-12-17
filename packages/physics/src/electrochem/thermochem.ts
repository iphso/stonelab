// Reversible cell voltages from standard Gibbs energies of formation (thermo_data.ts, generated
// from phoenix/data/literature.json: JANAF for the alkali halides and gases, Konings & Kovacs
// 2003 / Konings et al. 2014 for the RE compounds with the full dCp correction).
//
// An overall cell reaction is written as  sum(reactants) -> sum(products)  with n electrons.
// E0(T) = dG_r / (n F) is the standard decomposition voltage (positive = voltage the cell must
// supply). With activities: E_rev = E0 + (R T / n F) ln( prod(a_products^nu) / prod(a_reactants^nu) ).
// Elements in their standard state (Nd, Cl2, C, ...) have dfG = 0.
// Standard states: the RE salts are the crystalline solid (superheated above the melting point;
// the fusion correction, dH_fus (1 - T/Tm), is under 0.01 V within ~50 K of Tm -- see literature.md).

import { DFG } from "./thermo_data";
import { FARADAY, R_GAS } from "./kinetics";

export type Stoich = Record<string, number>;

export interface CellReaction {
  name: string;
  reactants: Stoich;
  products: Stoich;
  n: number;
}

const ELEMENTS = new Set(["Li", "K", "Na", "Nd", "Pr", "Dy", "Tb", "Fe", "C", "Cl2", "F2", "O2"]);

export function dfG(species: string, T: number): number {
  if (ELEMENTS.has(species)) return 0;
  const t = DFG[species];
  if (!t) throw new Error(`dfG: no Gibbs data for ${species}`);
  const { T: Ts, G } = t;
  if (T < Ts[0] || T > Ts[Ts.length - 1]) throw new Error(`dfG(${species}): T = ${T} K outside ${Ts[0]}-${Ts[Ts.length - 1]} K`);
  let k = 0;
  while (k < Ts.length - 2 && T > Ts[k + 1]) k++;
  const w = (T - Ts[k]) / (Ts[k + 1] - Ts[k]);
  return G[k] + w * (G[k + 1] - G[k]);
}

export function reactionGibbs(r: CellReaction, T: number): number {
  let g = 0;
  for (const [s, nu] of Object.entries(r.products)) g += nu * dfG(s, T);
  for (const [s, nu] of Object.entries(r.reactants)) g -= nu * dfG(s, T);
  return g;
}

/** Standard decomposition voltage, V. */
export function standardVoltage(r: CellReaction, T: number): number {
  return reactionGibbs(r, T) / (r.n * FARADAY);
}

/** Reversible voltage at activities (species absent from `a` are at unit activity; gases: a = p / 1 bar). */
export function reversibleVoltage(r: CellReaction, T: number, a: Record<string, number> = {}): number {
  let lnQ = 0;
  for (const [s, nu] of Object.entries(r.products)) lnQ += nu * Math.log(a[s] ?? 1);
  for (const [s, nu] of Object.entries(r.reactants)) lnQ -= nu * Math.log(a[s] ?? 1);
  return standardVoltage(r, T) + ((R_GAS * T) / (r.n * FARADAY)) * lnQ;
}

/** The cell reactions that matter for RE electrowinning, per metal. */
export const REACTIONS = {
  chloride: (M: string): CellReaction => ({ name: `${M}Cl3 -> ${M} + 3/2 Cl2`, reactants: { [`${M}Cl3`]: 1 }, products: { [M]: 1, Cl2: 1.5 }, n: 3 }),
  oxideCO: (M: string): CellReaction => ({ name: `${M}2O3 + 3C -> 2${M} + 3CO`, reactants: { [`${M}2O3`]: 1, C: 3 }, products: { [M]: 2, CO: 3 }, n: 6 }),
  oxideCO2: (M: string): CellReaction => ({ name: `${M}2O3 + 3/2C -> 2${M} + 3/2CO2`, reactants: { [`${M}2O3`]: 1, C: 1.5 }, products: { [M]: 2, CO2: 1.5 }, n: 6 }),
  fluorideCF4: (M: string): CellReaction => ({ name: `${M}F3 + 3/4C -> ${M} + 3/4CF4`, reactants: { [`${M}F3`]: 1, C: 0.75 }, products: { [M]: 1, CF4: 0.75 }, n: 3 }),
  fluorideC2F6: (M: string): CellReaction => ({ name: `${M}F3 + 1/2C -> ${M} + 1/4C2F6`, reactants: { [`${M}F3`]: 1, C: 0.5 }, products: { [M]: 1, C2F6: 0.25 }, n: 3 }),
  alkaliChloride: (A: string): CellReaction => ({ name: `${A}Cl -> ${A} + 1/2 Cl2`, reactants: { [`${A}Cl`]: 1 }, products: { [A]: 1, Cl2: 0.5 }, n: 1 }),
  boudouard: (): CellReaction => ({ name: "C + CO2 -> 2CO", reactants: { C: 1, CO2: 1 }, products: { CO: 2 }, n: 2 }),
};

/** Boudouard: equilibrium CO fraction y = pCO / (pCO + pCO2) at total pressure P (bar). Below it carbon deposits from CO. */
export function boudouardCOFraction(T: number, P = 1): number {
  const K = Math.exp(-reactionGibbs(REACTIONS.boudouard(), T) / (R_GAS * T));   // pCO^2 / pCO2
  // y^2 P / (1 - y) = K
  const a = P, b = K, c = -K;
  return (-b + Math.sqrt(b * b - 4 * a * c)) / (2 * a);
}
