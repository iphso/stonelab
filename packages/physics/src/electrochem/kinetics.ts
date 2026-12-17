// Electrode surface kinetics shared by every electrochem solver (0-D cell, current2d).
//
// Sign convention (Newman): anodic current positive = current leaving the metal into the
// electrolyte. Potentials are against one common reference (e.g. the Cl2/Cl- couple).
//
// One reaction  Red -> Ox + n e-  on a surface at metal-minus-solution potential dV, with
// eps = dV - E0 (E0 the formal potential at unit activities), written on a standard-state basis
// with surface activities and a film mass-transfer model (Newman & Thomas-Alyea 2004, sec. 8.3):
//   j = i0 [aR_s exp(alphaA f eps) - aO_s exp(-alphaC f eps)],    f = F / (R T)
//   aR_s = aR - j / LR,    aO_s = aO + j / LO
// aR, aO are bulk activities (concentrations over the reference); LR, LO the limiting current
// densities per unit activity (n F k_m c_ref; Infinity for a pure phase: a metal electrode, a
// gas at 1 atm). Solving the linear relation for j:
//   j = i0 (aR Ea - aO Ec) / (1 + i0 Ea / LR + i0 Ec / LO),   Ea = exp(alphaA f eps), Ec = exp(-alphaC f eps)
// Equilibrium is the Nernst potential E0 + ln(aO / aR) / ((alphaA + alphaC) f), so
// thermodynamic consistency asks alphaA + alphaC = n for a one-step reaction.
//
// Why this form and not "switch a branch off": a reaction whose product is absent from the bulk
// (Fe -> Fe2+ into a melt with no Fe2+) must still be self-limited. With aO = 0 the anodic rate
// at eps < 0 tends to LO exp(n f eps) -- the rate at which the Nernstian surface concentration
// can diffuse away -- not to i0 exp(alphaA f eps), the Tafel tail, which would let a floating
// Fe ladle corrode at tens of A/m^2 in zero field. (Found by the floating-ladle test.)

export const FARADAY = 96485.33212;   // C/mol
export const R_GAS = 8.314462618;     // J/mol/K

export interface Reaction {
  name: string;
  /** Electrons per formula unit. */
  n: number;
  /** Formal potential at unit activities vs the common reference, V. */
  E0: number;
  /** Exchange current density at unit activities, A/m^2. */
  i0: number;
  alphaA: number;
  alphaC: number;
  /** Bulk activities of the reduced and oxidised species (default 1). 0 = absent. */
  aR?: number;
  aO?: number;
  /** Limiting current density per unit activity, A/m^2 (default Infinity: a pure phase). */
  LR?: number;
  LO?: number;
  /** The species forms its own phase once its surface activity reaches 1 (a metal deposit
   * nucleating on a foreign substrate; Cl2 bubbles): the surface activity is capped at 1, and
   * past that point the reaction runs as if the pure phase were there. */
  capR?: boolean;
  capO?: boolean;
}

/** A surface is the list of reactions that can run on it; they share the metal potential. */
export type Surface = Reaction[];

export interface ReactionRate { j: number; dj: number }   // A/m^2 and dj/d(dV) (A/m^2/V)

/** Exponents are clipped here: beyond it the limiting current (or the solver's damping) governs. */
const EXP_CLIP = 80;
const clipExp = (x: number) => Math.exp(Math.max(-EXP_CLIP, Math.min(EXP_CLIP, x)));

export function reactionRate(r: Reaction, dV: number, T: number): ReactionRate {
  const f = FARADAY / (R_GAS * T);
  const eps = dV - r.E0;
  const Ea = r.i0 * clipExp(r.alphaA * f * eps), Ec = r.i0 * clipExp(-r.alphaC * f * eps);
  const dEa = r.alphaA * f * Ea, dEc = -r.alphaC * f * Ec;
  let aR = r.aR ?? 1, aO = r.aO ?? 1, LR = r.LR ?? Infinity, LO = r.LO ?? Infinity;
  const film = () => {
    const num = aR * Ea - aO * Ec, dnum = aR * dEa - aO * dEc;
    const den = 1 + Ea / LR + Ec / LO, dden = dEa / LR + dEc / LO;
    return { j: num / den, dj: (dnum * den - num * dden) / (den * den) };
  };
  let q = film();
  // a surface activity past 1 means the pure phase has formed: pin it at 1 and re-solve
  if (r.capR && aR - q.j / LR > 1) { aR = 1; LR = Infinity; q = film(); }
  if (r.capO && aO + q.j / LO > 1) { aO = 1; LO = Infinity; q = film(); }
  return q;
}

/** Nernst equilibrium potential of a reaction at its bulk activities (Infinity / -Infinity if one is absent). */
export function equilibriumPotential(r: Reaction, T: number): number {
  const f = FARADAY / (R_GAS * T);
  return r.E0 + Math.log((r.aO ?? 1) / (r.aR ?? 1)) / ((r.alphaA + r.alphaC) * f);
}

/** Net current density of a surface at metal-minus-solution potential dV (V). */
export function surfaceRate(s: Surface, dV: number, T: number): ReactionRate & { parts: number[] } {
  let j = 0, dj = 0;
  const parts: number[] = [];
  for (const r of s) {
    const q = reactionRate(r, dV, T);
    j += q.j; dj += q.dj; parts.push(q.j);
  }
  return { j, dj, parts };
}

/** Linearised charge-transfer resistance of one reaction at unit activities, Ohm m^2. */
export function chargeTransferResistance(r: Reaction, T: number): number {
  return (R_GAS * T) / (FARADAY * r.i0 * (r.alphaA + r.alphaC));
}

/** Solve surfaceRate(s, dV) = jTarget for dV by safeguarded Newton (bisection fallback). Returns
 * NaN when the target lies outside what the surface can carry (beyond a limiting current). */
export function solveSurfacePotential(s: Surface, jTarget: number, T: number, lo = -10, hi = 10): number {
  let a = lo, b = hi;
  const g = (x: number) => surfaceRate(s, x, T).j - jTarget;
  let ga = g(a);
  if (ga * g(b) > 0) return NaN;
  let x = 0.5 * (a + b);
  for (let it = 0; it < 300; it++) {
    const q = surfaceRate(s, x, T);
    const gx = q.j - jTarget;
    if (Math.abs(gx) <= 1e-12 * (1 + Math.abs(jTarget)) || b - a < 1e-13) return x;
    if ((gx < 0) === (ga < 0)) { a = x; ga = gx; } else { b = x; }
    const xn = q.dj > 0 ? x - gx / q.dj : NaN;
    x = xn > a && xn < b ? xn : 0.5 * (a + b);
  }
  return x;
}
