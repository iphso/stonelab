// Boutin, Biotteau, Wei, Fan, Luo & Lefevre, "Experimental measurement of flow distribution in a
// parallel mini-channel fluidic network using PIV technique", HEFAT 2016 (open PDF, Univ. Pretoria
// repository). Z-type network carved in PMMA, uniform depth e = 2 mm:
//   inlet tube 5 mm wide, 50 mm long (along x) -> distributor 13 mm (x) x 90 mm (y) -> 15 straight
//   channels 2 mm wide, 60 mm long -> collector 13 x 90 mm -> outlet tube 5 mm wide, 100 mm long.
// The tubes sit at diagonally opposite corners: the inlet tube's wall is flush with the y = 0 end of
// the distributor and faces channel 1; the outlet tube's wall is flush with the y = 90 mm end of the
// collector. Channel pitch: the text says "evenly spaced at 4 mm between the axis of one and
// another", but the dimensioned drawing (Fig. 5a, to scale overall: 242 x 130 mm) shows the 15
// channels spanning ~86 of the 90 mm, i.e. a 6 mm pitch (4 mm walls) with 2 mm end margins, and the
// PIV streamline plot (Fig. 7) shows openings ~6 mm apart. `pitch` is therefore an input with both
// values tested; 6 mm is the default. The 1 mm corner fillets are not modelled (square corners).
// Water at ambient temperature: rho 998.2, mu 1.003e-3 (the paper's CFD values). Steady, isothermal.
// Half depth with a symmetry plane at mid-depth (z = 1 mm), or the full depth (`fullDepth`).

import type { FlowProblem } from "../flow.js";
import { Grid3, axisFaces, paintBox, type Segment } from "../grid.js";

export const BOUTIN = {
  depth: 2e-3, tubeW: 5e-3, tubeIn: 50e-3, tubeOut: 100e-3, manX: 13e-3, manY: 90e-3,
  nCh: 15, wCh: 2e-3, lCh: 60e-3, rho: 998.2, mu: 1.003e-3,
} as const;

export interface BoutinOptions {
  /** Total flow, L/min (paper: 0.18 laminar, 1.8). */
  lpm: number;
  /** Channel pitch, m (default 6e-3; the text's value is 4e-3). */
  pitch?: number;
  /** Grid scale (1: ~8 cells across a channel, 6 through the half depth). */
  scale?: number;
  /** Outlet tube length, m (default the paper's 100 mm). */
  outletTube?: number;
  /** Model the full 2 mm depth (both walls) instead of half depth + symmetry plane. */
  fullDepth?: boolean;
}

/** Segments between sorted breakpoints, ~h per cell (min 2), channels (in `fine`) with nFine cells. */
function segments(breaks: number[], h: number, fine: (a: number, b: number) => number | 0): Segment[] {
  const out: Segment[] = [];
  for (let i = 0; i + 1 < breaks.length; i++) {
    const a = breaks[i]!, b = breaks[i + 1]!, L = b - a;
    const nf = fine(a, b);
    out.push(nf ? { length: L, n: nf, cluster: "both", beta: 1.3 } : { length: L, n: Math.max(2, Math.round(L / h)) });
  }
  return out;
}

export function boutinCase(o: BoutinOptions): FlowProblem & { channels: [number, number][]; xMid: number; flowRate: number } {
  const B = BOUTIN, s = o.scale ?? 1, pitch = o.pitch ?? 6e-3;
  const span = (B.nCh - 1) * pitch + B.wCh, margin = (B.manY - span) / 2;
  if (margin < 0) throw new Error("boutinCase: channels do not fit the manifold");
  const channels: [number, number][] = Array.from({ length: B.nCh }, (_, k) => [margin + k * pitch, margin + k * pitch + B.wCh]);
  const x1 = B.tubeIn, x2 = x1 + B.manX, x3 = x2 + B.lCh, x4 = x3 + B.manX, x5 = x4 + (o.outletTube ?? B.tubeOut);
  const r = (v: number) => Math.round(v * 1e9) / 1e9;
  const yb = [...new Set([0, B.tubeW, B.manY - B.tubeW, B.manY, ...channels.flat()].map(r))].sort((a, b) => a - b);
  const nCh = Math.round(8 * s);
  const ys = segments(yb, 0.5e-3 / s, (a, b) => (channels.some(([c0, c1]) => Math.abs(c0 - a) < 1e-9 && Math.abs(c1 - b) < 1e-9) ? nCh : 0));
  const xs: Segment[] = [
    { length: x1, n: Math.round(30 * s), cluster: "end", beta: 2 },
    { length: B.manX, n: Math.round(20 * s), cluster: "both", beta: 1.3 },
    { length: B.lCh, n: Math.round(50 * s), cluster: "both", beta: 2 },
    { length: B.manX, n: Math.round(20 * s), cluster: "both", beta: 1.3 },
    { length: x5 - x4, n: Math.round(30 * s), cluster: "start", beta: 2.5 },
  ];
  const nz = Math.round(6 * s), full = o.fullDepth ?? false;
  const zs: Segment[] = full
    ? [{ length: B.depth, n: 2 * nz, cluster: "both", beta: 1.5 }]
    : [{ length: B.depth / 2, n: nz, cluster: "start", beta: 1.5 }];
  const grid = new Grid3(axisFaces(xs), axisFaces(ys), axisFaces(zs));
  const fluid = new Uint8Array(grid.n);
  const Z = full ? B.depth : B.depth / 2;
  paintBox(grid, fluid, [0, x1, 0, B.tubeW, 0, Z], 1);
  paintBox(grid, fluid, [x1, x2, 0, B.manY, 0, Z], 1);
  for (const [a, b] of channels) paintBox(grid, fluid, [x2, x3, a, b, 0, Z], 1);
  paintBox(grid, fluid, [x3, x4, 0, B.manY, 0, Z], 1);
  paintBox(grid, fluid, [x4, x5, B.manY - B.tubeW, B.manY, 0, Z], 1);
  const flowRate = (o.lpm * 1e-3) / 60;
  return {
    grid, fluid, rho: B.rho, mu: B.mu, channels, xMid: (x2 + x3) / 2, flowRate,
    boundaries: [
      { name: "inlet", side: "x-", kind: "inlet", velocity: flowRate / (B.tubeW * B.depth), rect: [0, B.tubeW, 0, Z] },
      { name: "outlet", side: "x+", kind: "outlet", p: 0, rect: [B.manY - B.tubeW, B.manY, 0, Z] },
      ...(full ? [] : [{ name: "mid-depth", side: "z+", kind: "symmetry" } as const]),
    ],
  };
}

/** Flow fraction sigma_k = Q_k / mean(Q) per channel, from u on the x face nearest mid-length. */
export function channelFractions(p: ReturnType<typeof boutinCase>, u: Float64Array): number[] {
  const g = p.grid;
  let iF = 0;
  for (let i = 0; i <= g.nx; i++) if (Math.abs(g.xf[i]! - p.xMid) < Math.abs(g.xf[iF]! - p.xMid)) iF = i;
  const X = g.nx + 1;
  const q = p.channels.map(([a, b]) => {
    let s = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) if (g.yc[j]! > a && g.yc[j]! < b) s += u[iF + X * (j + g.ny * k)]! * g.dy[j]! * g.dz[k]!;
    return s;
  });
  const m = q.reduce((a, b) => a + b, 0) / q.length;
  return q.map((v) => v / m);
}
