// FlowSolver.potentialInit (OpenFOAM's potentialFoam): the start field for high-Reynolds solves is the
// divergence-free, irrotational flow that carries the inflow to the outlets. Checked on a 2-D L-shaped
// duct (inlet on x-, outlet on y-, the inner corner solid): every cell conserves mass, the outlet carries
// the inflow, and the circulation round every interior node is zero.
import { describe, expect, it } from "vitest";
import { Grid3, axisFaces } from "../../src/coldplate/grid";
import { FlowSolver } from "../../src/coldplate/flow";

describe("flow: potential-flow start", () => {
  it("L-shaped duct: divergence-free, outlet carries the inflow, irrotational", () => {
    const n = 16, U = 0.3;
    const grid = new Grid3(axisFaces([{ length: 1, n }]), axisFaces([{ length: 1, n }]), axisFaces([{ length: 0.1, n: 1 }]));
    // Fluid: the top band y > 0.5 (inflow from x-) and the right band x > 0.5 (outflow to y-).
    const fluid = new Uint8Array(grid.n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) fluid[grid.idx(i, j, 0)] = grid.yc[j]! > 0.5 || grid.xc[i]! > 0.5 ? 1 : 0;
    const s = new FlowSolver({
      grid, fluid, rho: 1000, mu: 1e-3,
      boundaries: [
        { name: "in", side: "x-", kind: "inlet", velocity: U, rect: [0.5, 1, 0, 0.1] },
        { name: "out", side: "y-", kind: "outlet", p: 0, rect: [0.5, 1, 0, 0.1] },
        { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
      ],
    });
    const r = s.potentialInit(1e-12);
    expect(r.converged).toBe(true);
    const mimb = new Float64Array(grid.n);
    expect(s.massImbalance(mimb) / s.massScale()).toBeLessThan(1e-9);
    // Outflow through y = 0 (v < 0) equals the inflow U * 0.5 * 0.1.
    let qOut = 0;
    for (let i = 0; i < n; i++) qOut -= s.vel[1]![i]! * grid.dx[i]! * 0.1;
    expect(qOut / (U * 0.5 * 0.1)).toBeCloseTo(1, 8);
    // Circulation round each interior grid node whose four cells are fluid.
    const u = (i: number, j: number) => s.vel[0]![i + (n + 1) * j]!, v = (i: number, j: number) => s.vel[1]![i + n * j]!;
    let worst = 0;
    for (let j = 1; j < n; j++)
      for (let i = 1; i < n; i++) {
        if (![grid.idx(i - 1, j - 1, 0), grid.idx(i, j - 1, 0), grid.idx(i - 1, j, 0), grid.idx(i, j, 0)].every((c) => fluid[c])) continue;
        const circ = (u(i, j - 1) - u(i, j)) * grid.dx[0]! + (v(i, j) - v(i - 1, j)) * grid.dy[0]!;
        worst = Math.max(worst, Math.abs(circ) / (U * grid.dx[0]!));
      }
    expect(worst).toBeLessThan(1e-8);
    // Pressure is left as it was.
    expect(s.p.every((x) => x === 0)).toBe(true);
  });
});
