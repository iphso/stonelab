// The beads a print actually laid, per design cell, for the optimizer's crack index (TopoOpt.printed).
// The judge's own break field (the reconstruction's deposit, `plane` x `plane` voxels an element, welds at `weld`) is
// summed into the design cells: each cell's elements grouped by bead direction (15 deg bins) and lamina, the largest
// `most` groups kept with their share of the cell. The optimizer then designs against the seams, crossings and
// thin fills the print has, not against beads it assumes along each cell's own stress at nominal strength.
import type { Reconstruction } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField } from "@stonelab/physics/manufacturing/fdm/failure";
import type { TopoOpt } from "@stonelab/physics/solid/topopt";
import { H, NX, NY, NZ } from "./cases.js";
import { PLA_DESIGN } from "./evaluate.js";
import { AXES, type Program } from "../break/parts.js";

export function printedLaminae(r: Reconstruction, pose: Program["pose"], o: { weld?: number; plane?: number; most?: number } = {}): NonNullable<TopoOpt["printed"]> {
  if (pose !== "z") throw new Error("printed laminae: flat prints only (the optimizer's print plane is x, y)");
  const f = breakField(r.deposit, { ...PLA_DESIGN, weld: o.weld ?? 0.6 }, { plane: o.plane ?? 1 }), ax = AXES[pose], N = NX * NY * NZ, most = o.most ?? 4, BIN = Math.PI / 12;
  const groups: Map<number, { n: number; c: number; s: number; mat: number }>[] = Array.from({ length: N }, () => new Map());
  for (let q = 0; q < f.nx * f.ny * f.nz; q++) {
    const m = f.mat[q]!; if (m < 0) continue;
    const x = [f.origin[0] + f.h[0] * ((q % f.nx) + 0.5), f.origin[1] + f.h[1] * ((Math.floor(q / f.nx) % f.ny) + 0.5), f.origin[2] + f.h[2] * (Math.floor(q / (f.nx * f.ny)) + 0.5)], p = [0, 0, 0];
    x.forEach((v, i) => { p[ax[i]!] = v - (i < 2 ? 60 : 0); });
    const i = Math.floor(p[0]! / H), j = Math.floor(p[1]! / H), k = Math.floor(p[2]! / H); if (i < 0 || j < 0 || k < 0 || i >= NX || j >= NY || k >= NZ) continue;
    const a = f.angle[q]!, bin = Math.floor((((a % Math.PI) + Math.PI) % Math.PI) / BIN) % 12, key = bin + 12 * m, G = groups[i + NX * (j + NY * k)]!;
    const g = G.get(key) ?? { n: 0, c: 0, s: 0, mat: m }; g.n++; g.c += Math.cos(2 * a); g.s += Math.sin(2 * a); G.set(key, g);
  }
  const ptr = new Int32Array(N + 1), angle: number[] = [], T: number[] = [], w: number[] = [];
  for (let c = 0; c < N; c++) {
    const top = [...groups[c]!.values()].sort((a, b) => b.n - a.n).slice(0, most), all = top.reduce((s, g) => s + g.n, 0);
    for (const g of top) { const L = f.palette[g.mat]!; angle.push(0.5 * Math.atan2(g.s, g.c)); T.push(L.T[0], L.T[1], L.T[2]); w.push(g.n / all); }
    ptr[c + 1] = angle.length;
  }
  return { ptr, angle: Float64Array.from(angle), T: Float64Array.from(T), w: Float64Array.from(w) };
}
