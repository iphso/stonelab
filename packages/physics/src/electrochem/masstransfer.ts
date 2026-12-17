// Mass transfer at an electrode by free (natural) convection: the boundary layer that sets the
// RE2+ shuttle loss and the limiting current, computed from the bath instead of fitted.
//
// Deposition depletes RECl3 at the cathode, so the salt there is lighter and rises along the
// electrode. For a vertical electrode of height L in laminar free convection (Sc >> 1) the
// measured correlation is
//   Sh = k L / D = 0.66 (Gr Sc)^(1/4),   Gr = g (drho/rho) L^3 / nu^2,   Sc = nu / D
// (Wilke, Eisenberg & Tobias, J. Electrochem. Soc. 100, 513 (1953): limiting currents of Cu
// deposition, 1e4 < Gr Sc < 1e12; the laminar similarity solution gives 0.670). Above Gr Sc ~ 1e12
// the flow turns turbulent and Sh = 0.31 (Gr Sc)^(1/3) (Fouad & Ibl 1960). The Nernst layer is
// delta = L / Sh.
//
// Below the limiting current the density difference itself depends on delta, through the surface
// depletion dc = j delta / (n F D), so delta is a fixed point. It is a contraction
// (delta ~ dc^(-1/4) ~ delta^(-1/4)), so plain iteration converges.
//
// A second species carried by the same flow (RE2+ diffusing away) sees a layer thinner or
// thicker by (D2/D)^(1/3) (the Leveque scaling of a thin diffusion layer in a shared velocity field).

import { FARADAY } from "./kinetics";

export interface FreeConvectionInput {
  /** Electrode height along gravity, m. */
  L: number;
  /** Deposition current density, A/m^2 (>= 0). */
  j: number;
  /** Electrons per ion reduced. */
  n: number;
  /** Diffusivity of the depleted species, m^2/s. */
  D: number;
  /** Bulk concentration of the depleted species, mol/m^3. */
  cBulk: number;
  /** Bulk density, kg/m^3, and its change per mol/m^3 of depletion (>0 if depletion lightens the salt). */
  rho: number;
  dRhoDc: number;
  /** Dynamic viscosity, Pa s. */
  eta: number;
  g?: number;
}

export interface FreeConvectionResult {
  delta: number;      // Nernst layer, m
  dc: number;         // surface depletion, mol/m^3
  Ra: number;         // Gr Sc
  Sh: number;
  Sc: number;
  jLim: number;       // limiting current density, A/m^2
  regime: "laminar" | "turbulent";
  limited: boolean;   // j at or above the limiting current
}

export const shFreeConvection = (Ra: number) => (Ra < 1e12 ? 0.66 * Math.pow(Ra, 0.25) : 0.31 * Math.pow(Ra, 1 / 3));

export function freeConvectionLayer(p: FreeConvectionInput): FreeConvectionResult {
  const g = p.g ?? 9.81, nu = p.eta / p.rho, Sc = nu / p.D;
  const at = (dc: number) => {
    const Ra = Math.max(1e-30, (g * (p.dRhoDc * dc) / p.rho) * p.L ** 3 / (nu * nu) * Sc);
    const Sh = shFreeConvection(Ra);
    return { Ra, Sh, delta: p.L / Sh };
  };
  const lim = at(p.cBulk);
  const jLim = (p.n * FARADAY * p.D * p.cBulk) / lim.delta;
  if (p.j >= jLim) return { delta: lim.delta, dc: p.cBulk, Ra: lim.Ra, Sh: lim.Sh, Sc, jLim, regime: lim.Ra < 1e12 ? "laminar" : "turbulent", limited: true };
  let delta = lim.delta, s = lim;
  for (let k = 0; k < 200; k++) {
    const dc = Math.min(p.cBulk, (p.j * delta) / (p.n * FARADAY * p.D));
    s = at(Math.max(dc, 1e-12 * p.cBulk));
    if (Math.abs(s.delta - delta) < 1e-10 * delta) { delta = s.delta; break; }
    delta = s.delta;
  }
  const dc = (p.j * delta) / (p.n * FARADAY * p.D);
  return { delta, dc, Ra: s.Ra, Sh: s.Sh, Sc, jLim, regime: s.Ra < 1e12 ? "laminar" : "turbulent", limited: false };
}

/** Layer seen by a second species with diffusivity D2 in the same convective flow. */
export const coLayer = (delta: number, D: number, D2: number) => delta * Math.cbrt(D2 / D);
