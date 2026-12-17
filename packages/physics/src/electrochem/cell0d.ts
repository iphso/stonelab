// Lumped (0-D) electrolysis cell: the voltage balance and the current efficiency.
//
//   V(I) = E_rev + eta_a(I / A_a) - eta_c(-I / A_c) + I (R_bath + R_ext)
//
// eta from kinetics.ts (Butler-Volmer with mass-transfer limits) at each electrode's mean current
// density; R_bath = G / (kappa L): G the dimensionless geometric resistance of the electrode
// layout per unit depth (current2d with fast kinetics, or an analytic layout), L the immersed
// length, kappa the bath conductivity times a gas-voidage factor for the anode bubble layer
// (Bruggeman, kappa_eff = kappa (1 - eps)^1.5).
//
// Current efficiency: the deposited metal back-reacts with the bath (RE + 2 RE3+ -> 3 RE2+;
// metal fog) and the reduced species is carried to the anode / headspace and re-oxidised. That
// loss runs at a rate set by mass transfer away from the cathode, roughly independent of the
// cell current, so it is a loss current I_loss = j_loss A_c (the Hall-Heroult picture):
//   CE = 1 - I_loss / I   (>= 0)
// which is why a small cell run at low current density has a poor CE and why CE improves with
// current density on scale-up -- until co-deposition of the alkali (Li) sets in, when the cathode
// potential reaches the alkali's: see coDepositionMargin.

import { type Reaction, solveSurfacePotential } from "./kinetics";

export interface Electrode {
  area: number;        // m^2
  i0: number;          // A/m^2
  alphaA: number;
  alphaC: number;
  /** Limiting current density for the electrode's reactant, A/m^2 (Infinity: not limited). */
  iLim?: number;
}

export interface Cell0D {
  T: number;
  Erev: number;        // V
  anode: Electrode;
  cathode: Electrode;
  Rbath: number;       // Ohm
  Rext: number;        // Ohm
  /** Back-reaction loss current density at the cathode, A/m^2. */
  jLoss: number;
}

const overReaction = (e: Electrode, anodic: boolean): Reaction => ({
  name: anodic ? "anode" : "cathode", n: 1, E0: 0, i0: e.i0, alphaA: e.alphaA, alphaC: e.alphaC,
  ...(anodic ? { LR: e.iLim, aO: 1 } : { LO: e.iLim, aR: 1 }),
});

export interface CellState {
  I: number; V: number;
  etaA: number; etaC: number; ohmic: number;
  jA: number; jC: number;
  ce: number;
}

export function cellAt(c: Cell0D, I: number): CellState {
  const jA = I / c.anode.area, jC = I / c.cathode.area;
  const etaA = solveSurfacePotential([overReaction(c.anode, true)], jA, c.T);
  const etaC = -solveSurfacePotential([overReaction(c.cathode, false)], -jC, c.T);
  const ohmic = I * (c.Rbath + c.Rext);
  const ce = I > 0 ? Math.max(0, 1 - (c.jLoss * c.cathode.area) / I) : 0;
  return { I, V: c.Erev + etaA + etaC + ohmic, etaA, etaC, ohmic, jA, jC, ce };
}

/** Current at a cell voltage (bisection on the monotone V(I)); 0 at or below E_rev, NaN past a limiting current. */
export function cellAtVoltage(c: Cell0D, V: number): CellState {
  if (V <= c.Erev) return cellAt(c, 0);
  let lo = 0, hi = 1;
  const v = (I: number) => cellAt(c, I).V;
  while (v(hi) < V) { hi *= 2; if (hi > 1e7 || Number.isNaN(v(hi))) return { ...cellAt(c, 0), I: NaN, V }; }
  for (let k = 0; k < 100; k++) {
    const m = 0.5 * (lo + hi), vm = v(m);
    if (Number.isNaN(vm) || vm > V) hi = m; else lo = m;
  }
  return cellAt(c, 0.5 * (lo + hi));
}

/** Specific energy, kWh per kg of metal: V / (CE * g_per_Ah). */
export function specificEnergy(V: number, ce: number, gramsPerAh: number): number {
  return V / (ce * gramsPerAh);
}

/** Bruggeman conductivity of a bath carrying gas voidage eps. */
export const bruggeman = (kappa: number, eps: number) => kappa * Math.pow(1 - eps, 1.5);

/** Two parallel rods (radii a1, a2, centre spacing d) in an unbounded bath: dimensionless
 * resistance G with R = G / (kappa L). Exact for equal radii (arccosh form); the unequal-radius
 * bipolar-coordinate form otherwise. */
export function twoRodG(a1: number, a2: number, d: number): number {
  const x1 = (d * d + a1 * a1 - a2 * a2) / (2 * d * a1), x2 = (d * d + a2 * a2 - a1 * a1) / (2 * d * a2);
  return (Math.acosh(x1) + Math.acosh(x2)) / (2 * Math.PI);
}
