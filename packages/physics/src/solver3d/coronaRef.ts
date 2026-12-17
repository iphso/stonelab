// Closed-form corona references for the solver3d EHD checks (mirrors of stonelab.ehd's).

import { EPS0 } from "./electrostatics.js";

/** Peek's onset field (V/m) for a cylindrical conductor of curvature radius r (m); rel_air_density
 * is StoneLab's (1 at 20 C, 1 atm), converted to Peek's delta (1 at 25 C) as stonelab.ehd.peek_delta. */
export function peekOnsetField(r: number, relAirDensity = 1): number {
  const d = (relAirDensity * 298.15) / 293.15;
  return 3.1e6 * d * (1 + 0.0308 / Math.sqrt(d * r));
}

/** Exact unipolar coaxial corona under Kaptsov (stonelab.ehd.coaxial_kaptsov): current per unit
 * length I_L (A/m) between a rod (r0, at V) and a tube (R), and the field at r. */
export function coaxialKaptsov(V: number, r0: number, R: number, Eon: number, mu: number): { IL: number; field: (r: number) => number } {
  const fieldOf = (IL: number) => (r: number) => Math.sqrt((r0 * Eon / r) ** 2 + (IL / (2 * Math.PI * EPS0 * mu)) * (1 - (r0 / r) ** 2));
  const Von = Eon * r0 * Math.log(R / r0);
  if (V <= Von) return { IL: 0, field: (r) => V / (r * Math.log(R / r0)) };
  // integral of E dr on a log grid (Simpson in u = ln r: dr = r du)
  const gap = (IL: number) => {
    const E = fieldOf(IL);
    const n = 4000, a = Math.log(r0), b = Math.log(R), du = (b - a) / n;
    let s = 0;
    for (let i = 0; i <= n; i++) {
      const r = Math.exp(a + i * du);
      s += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) * E(r) * r;
    }
    return (s * du) / 3 - V;
  };
  let lo = 0, hi = 1e-9;
  while (gap(hi) < 0) hi *= 4;
  for (let it = 0; it < 200; it++) {
    const mid = 0.5 * (lo + hi);
    if (gap(mid) < 0) lo = mid; else hi = mid;
    if (hi - lo < 1e-12 * hi) break;
  }
  const IL = 0.5 * (lo + hi);
  return { IL, field: fieldOf(IL) };
}
