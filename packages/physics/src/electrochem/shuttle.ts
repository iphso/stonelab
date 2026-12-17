// Current-efficiency loss by the divalent-ion shuttle (Nd, Sm, Tm, ...; negligible for Dy/Tb/Pr whose
// III/II and II/0 couples nearly coincide).
//
// At the deposited metal, comproportionation  M + 2 M3+ -> 3 M2+  runs to equilibrium:
//   x2^3 / (f x3)^2 = K = exp(2 F Delta / R T),   Delta = E*(III/II) - E*(II/0)
// with x the mole fractions at the metal surface, x2 + x3 = x_tot, and f the fraction of M3+ left
// uncomplexed by fluoride (F- binds M3+ as MF6^3-, stabilising III against II; the II wave vanishes at
// F/M ~ 5-6 -- Kuznetsov 2022, Yuan 2024). The M2+ formed diffuses out through the cathode boundary
// layer and is re-oxidised (by dissolved Cl2 or at the anode); each M2+ carried away costs one
// faraday of deposit:
//   i_loss = F D2 c2_surface / delta,      CE = 1 - i_loss / j_c.
// The loss is a current density independent of j, so CE rises with current density, falls with
// stirring (smaller delta) and with temperature (D), and rises with F/M.

import { FARADAY, R_GAS } from "./kinetics";

/** Surface M2+ mole fraction in equilibrium with the metal. */
export function comproportionation(xTot: number, Delta: number, T: number, fFree = 1): { x2: number; x3: number; K: number } {
  const K = Math.exp((2 * FARADAY * Delta) / (R_GAS * T));
  const a = K * fFree * fFree;
  // solve x2^3 = a (xTot - x2)^2 on [0, xTot]: g increasing in x2
  const g = (x2: number) => x2 * x2 * x2 - a * (xTot - x2) * (xTot - x2);
  let lo = 0, hi = xTot;
  for (let k = 0; k < 200; k++) { const m = 0.5 * (lo + hi); if (g(m) > 0) hi = m; else lo = m; }
  const x2 = 0.5 * (lo + hi);
  return { x2, x3: xTot - x2, K };
}

/** Free (uncomplexed) fraction of M3+ at fluoride-to-metal ratio r: stoichiometric MF6^3- binding,
 * f = max(0, 1 - r / nCoord). CRUDE: the measured onset of single-wave behaviour (r ~ 5-6) is the only
 * calibration; real speciation is a distribution of MClxFy. */
export const fluorideFreeFraction = (r: number, nCoord = 6) => Math.max(0, 1 - r / nCoord);

/** Shuttle loss current density, A/m^2. c2 in mol/m^3, D in m^2/s, delta in m. */
export const shuttleLoss = (c2: number, D2: number, delta: number) => (FARADAY * D2 * c2) / delta;

export const shuttleCE = (jC: number, iLoss: number) => Math.max(0, 1 - iLoss / jC);

// Stripping coulometry (plate galvanostatically for tau, then hold a potential that strips the deposit and
// re-oxidises M2+ -> M3+) counts more than the metal: the M2+ that escaped during plating diffuses back and is
// re-oxidised, one faraday each, the same faraday it cost. With planar semi-infinite diffusion, M2+ released at a
// constant rate during plating and zero surface concentration while stripping, the recapture current relative to
// the plating escape rate, h(s), and the recaptured fraction R(s) depend only on s = (t - tau) / tau, not on D.
// R(1) = 0.636, R(2.5) = 0.750, R(4) = 0.797 (checked against an implicit finite-difference solve); R -> 1 slowly.

/** Recapture of escaped M2+ during stripping, on s = (t - tau)/tau in (0, sMax]: h (current / escape rate) and R
 * (cumulative recaptured fraction). Duhamel superposition with piecewise-constant fluxes, step ds. */
export function strippingRecapture(sMax = 4, ds = 1e-3): { s: Float64Array; h: Float64Array; R: Float64Array } {
  const nP = Math.round(1 / ds), N = nP + Math.ceil(sMax / ds);
  const g = new Float64Array(N), sq = new Float64Array(N + 1);
  for (let k = 0; k <= N; k++) sq[k] = Math.sqrt(k * ds);
  const a = 2 * sq[1] / Math.sqrt(Math.PI);           // surface concentration per unit flux over the current step (D = 1)
  const m = N - nP, s = new Float64Array(m), h = new Float64Array(m), R = new Float64Array(m);
  let cum = 0;
  for (let k = 0; k < N; k++) {
    if (k < nP) { g[k] = 1; continue; }
    // surface concentration from past steps: (2/sqrt(pi)) sum_i g_i [sqrt(t - t_i) - sqrt(t - t_{i+1})], t = (k+1) ds
    let A = 0;
    for (let i = 0; i < k; i++) A += g[i] * (sq[k + 1 - i] - sq[k - i]);
    g[k] = -(2 / Math.sqrt(Math.PI)) * A / a;            // flux that holds the surface at zero
    const j = k - nP; cum += -g[k] * ds;
    s[j] = (j + 1) * ds; h[j] = -g[k]; R[j] = cum;
  }
  return { s, h, R };
}

/** Recaptured fraction when stripping ends at s_end = t_strip / t_plate, or earlier when the recapture current falls
 * below `cutoff` times the plating escape current ("until the current reached zero" against a fixed floor). */
export function recapturedFraction(sEnd: number, cutoff = 0, rec = strippingRecapture(sEnd)): number {
  let r = 0;
  for (let j = 0; j < rec.s.length && rec.s[j] <= sEnd + 1e-12; j++) { if (rec.h[j] < cutoff) break; r = rec.R[j]; }
  return r;
}

/** Charge stripped / charge plated: the metal (true CE) plus the recaptured share of the M2+ that escaped. */
export const strippingCE = (ceTrue: number, recaptured: number) => ceTrue + (1 - ceTrue) * recaptured;
