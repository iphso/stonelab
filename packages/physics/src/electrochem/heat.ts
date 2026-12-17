// Heat balance of an electrolysis cell: is it self-heating, and at what size?
//
// Energy per mole of metal won (feed in at T0, products out at the bath temperature T):
//   E_hb = [ dH_r(T) + sum_feed nu * integral_T0^T Cp dT ] / (n F)          ("heat-balance voltage")
// dH_r(T) from formation enthalpies at T (Gibbs-Helmholtz on the same dfG(T) tables that give
// E_rev, so the two can never disagree). The RE salt tables are the crystalline compound,
// superheated above its melting point; the fusion enthalpy cancels between "heat the feed to
// a liquid" and "the liquid's dH_r is smaller by dH_fus", so the crystalline route is exact up
// to the (neglected) enthalpy of mixing in the bath.
//
// Heat released in the cell at current I, voltage V and current efficiency CE:
//   Q = I V - CE I E_hb
// (Every coulomb that does not end up as metal -- back-reaction, shuttle, recombination of the
// metal with Cl2 -- releases its full energy as heat.) Q > 0 heats the cell. If V < E_hb the
// cell is endothermic at any size and must be heated from outside (or run with a wider gap).
//
// Heat lost through the wall: a multilayer slab (thermal/slab) from the bath to the shell, then
// natural convection + radiation to the room (linearised radiation, iterated).

import { DFG, CP, type GibbsTable } from "./thermo_data";
import { FARADAY } from "./kinetics";
import { type CellReaction } from "./thermochem";
import { solveSlab, type SlabLayer } from "../thermal/slab";

const ELEMENTS = new Set(["Li", "K", "Na", "Nd", "Pr", "Dy", "Tb", "Fe", "C", "Cl2", "F2", "O2"]);
const SIGMA_SB = 5.670374419e-8;

/** H(T) = G - T dG/dT from a G(T) table: quadratic through the three nodes nearest T.
 * Exact for G = a + bT + cT^2; for the real tables (dCp small, 100 K rows) the error is < 1 kJ/mol. */
export function enthalpyFromGibbsTable(t: Pick<GibbsTable, "T" | "G">, T: number): number {
  const n = t.T.length;
  if (n < 3) throw new Error("enthalpyFromGibbsTable: need >= 3 rows");
  if (T < t.T[0] || T > t.T[n - 1]) throw new Error(`enthalpyFromGibbsTable: T = ${T} K outside ${t.T[0]}-${t.T[n - 1]} K`);
  // nearest interior node, but never let the stencil straddle the wide 298 -> 600 K gap above 600 K
  let k = 1;
  let best = Infinity;
  for (let i = 1; i < n - 1; i++) {
    if (T >= t.T[1] && i === 1 && t.T[1] - t.T[0] > 1.5 * (t.T[2] - t.T[1])) continue;
    const d = Math.abs(t.T[i] - T);
    if (d < best) { best = d; k = i; }
  }
  const [x0, x1, x2] = [t.T[k - 1], t.T[k], t.T[k + 1]];
  const [y0, y1, y2] = [t.G[k - 1], t.G[k], t.G[k + 1]];
  // Newton divided differences: G = y0 + d1 (T - x0) + d2 (T - x0)(T - x1)
  const d1 = (y1 - y0) / (x1 - x0);
  const d2 = ((y2 - y1) / (x2 - x1) - d1) / (x2 - x0);
  const G = y0 + d1 * (T - x0) + d2 * (T - x0) * (T - x1);
  const dG = d1 + d2 * (2 * T - x0 - x1);
  return G - T * dG;
}

/** Standard enthalpy of formation at T, J/mol (elements: 0). */
export function formationEnthalpy(species: string, T: number): number {
  if (ELEMENTS.has(species)) return 0;
  const t = DFG[species];
  if (!t) throw new Error(`formationEnthalpy: no data for ${species}`);
  return enthalpyFromGibbsTable(t, T);
}

export function reactionEnthalpy(r: CellReaction, T: number): number {
  let h = 0;
  for (const [s, nu] of Object.entries(r.products)) h += nu * formationEnthalpy(s, T);
  for (const [s, nu] of Object.entries(r.reactants)) h -= nu * formationEnthalpy(s, T);
  return h;
}

/** Thermoneutral voltage dH_r(T) / (n F): reactants and products all at T. */
export const thermoneutralVoltage = (r: CellReaction, T: number) => reactionEnthalpy(r, T) / (r.n * FARADAY);

/** integral_T0^T Cp dT of a crystalline compound, J/mol. Past the polynomial's range Cp is held
 * at its value at Tmax (flagged). */
export function sensibleHeat(species: string, T: number, T0 = 298.15): { H: number; extrapolated: boolean } {
  const p = CP[species];
  if (!p) throw new Error(`sensibleHeat: no Cp for ${species}`);
  const F = (x: number) => p.a * x + 0.5 * p.b * x * x - p.c / x + 2 * p.d * Math.sqrt(x);
  const cp = (x: number) => p.a + p.b * x + p.c / (x * x) + p.d / Math.sqrt(x);
  const Tm = Math.min(T, p.Tmax);
  let H = F(Tm) - F(T0);
  if (T > p.Tmax) H += cp(p.Tmax) * (T - p.Tmax);
  return { H, extrapolated: T > p.Tmax };
}

/** Heat-balance voltage: the cell voltage at which a cell at 100 % CE neither gains nor loses heat
 * with its feed entering at T0. `feed` lists reactants that enter cold (others enter at T). */
export function heatBalanceVoltage(r: CellReaction, T: number, feed: string[] = [], T0 = 298.15): { E: number; Etn: number; feedV: number; extrapolated: boolean } {
  const dH = reactionEnthalpy(r, T);
  let hf = 0, extrapolated = false;
  for (const s of feed) {
    const nu = r.reactants[s] ?? 0;
    const sh = sensibleHeat(s, T, T0);
    hf += nu * sh.H; extrapolated ||= sh.extrapolated;
  }
  const nF = r.n * FARADAY;
  return { E: (dH + hf) / nF, Etn: dH / nF, feedV: hf / nF, extrapolated };
}

/** Heat released in the cell, W (positive heats it). */
export const cellHeat = (I: number, V: number, ce: number, Ehb: number) => I * V - ce * I * Ehb;

/** Steady heat flux out through a wall, W/m^2: bath at Tin against the inner face, layers in order
 * from the inside, shell to a room at Tamb by natural convection hConv and grey radiation (emissivity).
 * Returns the flux and the shell temperature. */
export function wallHeatFlux(layers: SlabLayer[], Tin: number, Tamb: number, hConv = 10, emissivity = 0.8): { q: number; Tshell: number } {
  let Ts = Tamb + 0.2 * (Tin - Tamb);
  let q = 0;
  for (let it = 0; it < 50; it++) {
    const hRad = emissivity * SIGMA_SB * (Ts * Ts + Tamb * Tamb) * (Ts + Tamb);
    const s = solveSlab(layers, { kind: "temperature", T: Tin }, { kind: "convective", h: hConv + hRad, T: Tamb });
    q = s.qEnd[layers.length - 1];
    const Tn = s.tEnd[layers.length - 1];
    if (Math.abs(Tn - Ts) < 1e-6) { Ts = Tn; break; }
    Ts = 0.5 * (Ts + Tn);
  }
  return { q, Tshell: Ts };
}
