// Outlet patches with `totalPressure` (an opening, OpenFOAM's totalPressure): fluid drawn in through it
// arrives at static p0 - rho u^2 / 2. A frictionless channel from a still reservoir (opening at p0 = 0)
// to a static-pressure exit p_out reaches Bernoulli's speed sqrt(-2 p_out / rho).
import { describe, expect, it } from "vitest";
import { Grid3, axisFaces } from "../../src/coldplate/grid";
import { FlowSolver } from "../../src/coldplate/flow";

describe("flow: total-pressure openings", () => {
  it("frictionless channel between an opening (p0 = 0) and a static exit: U = sqrt(-2 p_out / rho)", () => {
    const rho = 1.2, pOut = -60;
    const grid = new Grid3(axisFaces([{ length: 1, n: 12 }]), axisFaces([{ length: 0.2, n: 4 }]), axisFaces([{ length: 0.2, n: 1 }]));
    const s = new FlowSolver({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu: 1e-3,
      boundaries: [
        { name: "open", side: "x-", kind: "outlet", p: 0, totalPressure: true },
        { name: "exit", side: "x+", kind: "outlet", p: pOut },
        { name: "y-", side: "y-", kind: "symmetry" }, { name: "y+", side: "y+", kind: "symmetry" },
        { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" },
      ],
    });
    s.vel[0]!.fill(1); // a moving start: from rest the momentum diagonal is the (tiny) viscous term alone
    const r = s.solve({ tol: 1e-10, maxOuter: 3000 });
    expect(r.converged).toBe(true);
    const U = Math.sqrt((-2 * pOut) / rho);
    for (let i = 0; i <= grid.nx; i++) expect(s.vel[0]![i]! / U).toBeCloseTo(1, 4);
  });
});
