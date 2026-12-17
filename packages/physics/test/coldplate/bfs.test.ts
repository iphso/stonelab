/**
 * Rung 8: backward-facing step, Re 800 (Gartling 1990): lower reattachment 6.10, upper separation
 * 4.85, upper reattachment 10.48. Full three-grid study in validation/coldplate/bfs_gartling
 * (Richardson within 1%); here the two coarser grids: every feature must move toward the reference
 * by more than half its coarse-grid error, and sit within 6% on the 240 x 40 grid.
 */
import { describe, expect, it } from "vitest";
import { FlowSolver } from "../../src/coldplate/flow";
import { Grid3, axisFaces, uniformFaces } from "../../src/coldplate/grid";

function step(mx: number, my: number): { lower: number; upperSep: number; upperRe: number; converged: boolean } {
  const grid = new Grid3(
    axisFaces([{ length: 15, n: Math.round(mx * 0.75), cluster: "start", beta: 1.2 }, { length: 15, n: Math.round(mx * 0.25), cluster: "start", beta: 1.5 }]),
    axisFaces([{ length: 0.5, n: my / 2, cluster: "both", beta: 1.2 }, { length: 0.5, n: my / 2, cluster: "both", beta: 1.2 }], -0.5),
    uniformFaces(0, 0.1, 1),
  );
  const s = new FlowSolver({
    grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 1 / 800,
    boundaries: [
      { name: "inlet", side: "x-", kind: "inlet", rect: [0, 0.5, -1, 1], velocity: (_x, y) => 24 * y * (0.5 - y) },
      { name: "outlet", side: "x+", kind: "outlet", p: 0 },
      { name: "z-", side: "z-", kind: "symmetry" },
      { name: "z+", side: "z+", kind: "symmetry" },
    ],
  });
  const r = s.solve({ tol: 1e-9, maxOuter: 10000 });
  const u = s.vel[0]!, X = grid.nx + 1;
  const crossings = (j: number) => {
    const out: { x: number; reattach: boolean }[] = [];
    for (let i = 1; i < grid.nx; i++) {
      const a = u[i + X * j]!, b = u[i + 1 + X * j]!;
      if (a < 0 !== b < 0) out.push({ x: grid.xf[i]! + (grid.xf[i + 1]! - grid.xf[i]!) * (a / (a - b)), reattach: a < 0 });
    }
    return out;
  };
  const lo = crossings(0).filter((c) => c.reattach && c.x > 1);
  const up = crossings(grid.ny - 1);
  return { lower: lo[0]?.x ?? NaN, upperSep: up.find((c) => !c.reattach)?.x ?? NaN, upperRe: up.find((c) => c.reattach)?.x ?? NaN, converged: r.converged };
}

describe("rung 8: backward-facing step, Re 800", () => {
  it("separation and reattachment converge toward Gartling (1990)", () => {
    const ref = { lower: 6.1, upperSep: 4.85, upperRe: 10.48 };
    const c = step(120, 20), f = step(240, 40);
    console.log(`BFS: lower ${c.lower.toFixed(3)} ${f.lower.toFixed(3)} (6.10); upper sep ${c.upperSep.toFixed(3)} ${f.upperSep.toFixed(3)} (4.85); upper reattach ${c.upperRe.toFixed(3)} ${f.upperRe.toFixed(3)} (10.48)`);
    expect(c.converged && f.converged).toBe(true);
    for (const k of ["lower", "upperSep", "upperRe"] as const) {
      const ec = Math.abs(c[k] - ref[k]), ef = Math.abs(f[k] - ref[k]);
      expect(ef).toBeLessThan(0.5 * ec);
      expect(ef / ref[k]).toBeLessThan(0.06);
    }
  }, 180_000);
});
