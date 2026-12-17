// Qu, Mudawar, Lee & Wereley (2006), J. Electronic Packaging 128:1-9: adiabatic water flow in one
// 222 x 694 um x 120 mm channel fed from, and draining into, 6.35 mm wide x 694 um deep x 12.7 mm long
// shallow plenums (Table 1; Fig. 4). Domain as in the paper: from half way along the inlet shallow
// plenum (fully developed duct profile there) to the end of the outlet shallow plenum, so the abrupt
// contraction and expansion are resolved rather than assumed. Half the width is modelled (symmetry at
// the channel's mid-plane). Measured: dp between the deep plenums (Fig. 12), micro-PIV velocities.

import type { FlowPatch } from "../flow.js";
import { Grid3, axisFaces, paintBox } from "../grid.js";

export const Q06 = { Wch: 222e-6, Hch: 694e-6, Lch: 0.12, Wp2: 6.35e-3, Lp2: 12.7e-3 } as const;
export const dh06 = (2 * Q06.Wch * Q06.Hch) / (Q06.Wch + Q06.Hch);

/** Fully developed velocity in a W x H rectangular duct (series; Shah & London), mean 1. */
export function ductProfile(W: number, H: number, terms = 25): (y: number, z: number) => number {
  // Solve u_yy + u_zz = -1 on [0,W] x [0,H] by the classic series in z, then normalise.
  const raw = (y: number, z: number) => {
    let s = 0;
    for (let n = 1; n <= 2 * terms; n += 2) {
      const a = (n * Math.PI) / H;
      const c = Math.cosh(a * (y - W / 2)) / Math.cosh((a * W) / 2);
      s += ((4 * H * H) / (Math.PI ** 3 * n ** 3)) * (1 - c) * Math.sin(a * z);
    }
    return s;
  };
  let mean = 0;
  const N = 200;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) mean += raw(((i + 0.5) * W) / N, ((j + 0.5) * H) / N);
  mean /= N * N;
  return (y, z) => raw(y, z) / mean;
}

export function qu2006Case(o: { Re: number; rho: number; mu: number; scale?: number }) {
  const s = o.scale ?? 1;
  const um = (o.Re * o.mu) / (o.rho * dh06);
  const Ap2 = Q06.Wp2 * Q06.Hch, Ach = Q06.Wch * Q06.Hch;
  const up2 = (um * Ach) / Ap2;
  const half = Q06.Wch / 2, yC = Q06.Wp2 / 2; // symmetry plane at the channel centre, y = Wp2 / 2
  const x0 = Q06.Lp2 / 2, x1 = x0 + Q06.Lch, x2 = x1 + Q06.Lp2;
  const n = (v: number) => Math.max(2, Math.round(v * s));
  const grid = new Grid3(
    axisFaces([
      { length: x0, n: n(10), cluster: "end", beta: 2 },
      { length: Q06.Lch, n: n(110), cluster: "start", beta: 3 },
      { length: Q06.Lp2, n: n(12), cluster: "start", beta: 2 },
    ]),
    axisFaces([
      { length: yC - half, n: n(18), cluster: "end", beta: 2.5 },
      { length: half, n: n(8), cluster: "start", beta: 1.2 },
    ]),
    axisFaces([{ length: Q06.Hch, n: n(20), cluster: "both", beta: 1.5 }]),
  );
  // Material 1 = fluid, 0 = solid beside the channel.
  const mat = new Uint8Array(grid.n).fill(1);
  paintBox(grid, mat, [x0, x1, 0, yC - half, 0, Q06.Hch], 0);
  const prof = ductProfile(Q06.Wp2, Q06.Hch);
  const boundaries: FlowPatch[] = [
    { name: "inlet", side: "x-", kind: "inlet", velocity: (_x, y, z) => up2 * prof(y, z) },
    { name: "outlet", side: "x+", kind: "outlet", p: 0 },
    { name: "mid", side: "y+", kind: "symmetry" },
  ];
  const fluid = Uint8Array.from(mat);
  return { grid, mat, fluid, boundaries, um, up2, x0, x1, x2 };
}
