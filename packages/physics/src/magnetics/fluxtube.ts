/** Scrape-off-layer flux-tube geometry along a traced field line: the quantities 1-D edge models
 * (two-point model, Lengyel, SD1D-style fluid solvers) take as input -- parallel length, the
 * field and major radius along the line, total and poloidal flux expansion, and where the line
 * passes each X-point. */

import type { CriticalPoint, Equilibrium, FieldLineTrace } from "./equilibrium";

export interface FluxTube {
  /** Parallel length from the start (m), the path, and the field along it. */
  L: Float64Array;
  R: Float64Array;
  Z: Float64Array;
  Bp: Float64Array;
  Bt: Float64Array;
  B: Float64Array;
  /** Flux-tube cross-section relative to the start: total = B0/B (A_perp ~ 1/B), poloidal =
   * (R Bp)_0 / (R Bp) (the flux-surface spacing). */
  totalExpansion: Float64Array;
  poloidalExpansion: Float64Array;
  /** Parallel length to the point of closest approach to each X-point, and that distance. */
  xPoints: { L: number; distance: number; point: CriticalPoint }[];
  /** Total length and strike-point quantities. */
  length: number;
  incidence?: number;
}

export function fluxTube(eq: Equilibrium, tr: FieldLineTrace, xPoints: CriticalPoint[] = eq.xPoints()): FluxTube {
  const n = tr.L.length;
  const Bp = new Float64Array(n), Bt = new Float64Array(n), B = new Float64Array(n);
  const tot = new Float64Array(n), pol = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const f = eq.field(tr.R[k], tr.Z[k]);
    Bp[k] = f.Bp; Bt[k] = f.Bt; B[k] = f.B;
  }
  for (let k = 0; k < n; k++) {
    tot[k] = B[0] / B[k];
    pol[k] = (tr.R[0] * Bp[0]) / (tr.R[k] * Bp[k]);
  }
  const xs = xPoints.map((point) => {
    let best = Infinity, L = 0;
    for (let k = 0; k < n; k++) {
      const d = Math.hypot(tr.R[k] - point.R, tr.Z[k] - point.Z);
      if (d < best) { best = d; L = tr.L[k]; }
    }
    return { L, distance: best, point };
  });
  return {
    L: tr.L, R: tr.R, Z: tr.Z, Bp, Bt, B, totalExpansion: tot, poloidalExpansion: pol, xPoints: xs,
    length: tr.L[n - 1], incidence: tr.incidence,
  };
}

/** Value of `arr` at parallel length L (linear between trace points). */
export function atLength(tube: FluxTube, arr: Float64Array, L: number): number {
  const { L: ls } = tube;
  let k = 0;
  while (k < ls.length - 2 && ls[k + 1] < L) k++;
  const t = Math.min(1, Math.max(0, (L - ls[k]) / (ls[k + 1] - ls[k])));
  return arr[k] + t * (arr[k + 1] - arr[k]);
}
