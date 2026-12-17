// Porous zones (FlowProblem.porous, Darcy-Forchheimer): exact solutions on periodic cells.
import { describe, expect, it } from "vitest";
import { Grid3, axisFaces } from "../../src/coldplate/grid";
import { FlowSolver } from "../../src/coldplate/flow";

const sym = [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }] as const;

describe("flow: porous zones", () => {
  it("plug flow through a Darcy-Forchheimer medium: G = mu d U + rho f U^2 / 2 exactly", () => {
    const rho = 1000, mu = 1e-3, U = 0.05, d = 1e8, f = 2e3;
    const grid = new Grid3(axisFaces([{ length: 0.01, n: 4 }]), axisFaces([{ length: 0.01, n: 4 }]), axisFaces([{ length: 0.01, n: 1 }]));
    const s = new FlowSolver({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu,
      boundaries: [...sym, { name: "y-", side: "y-", kind: "symmetry" }, { name: "y+", side: "y+", kind: "symmetry" }],
      periodic: [true, false, false], drive: { axis: 0, massFlow: rho * U * 0.01 * 0.01 },
      porous: { zone: new Uint8Array(grid.n).fill(1), zones: [{ d: [d, d, d], f: [f, f, f] }] },
    });
    expect(s.solve({ tol: 1e-11, maxOuter: 2000 }).converged).toBe(true);
    expect(s.gradP / (mu * d * U + 0.5 * rho * f * U * U)).toBeCloseTo(1, 8);
  });

  it("Brinkman channel (porous between walls, H sqrt(d) = 10): profile and dp/dx against the exact solution", () => {
    const H = 1, mu = 0.1, rho = 1, U = 1, d = 100;
    const grid = new Grid3(axisFaces([{ length: 1, n: 4 }]), axisFaces([{ length: H, n: 48, cluster: "both", beta: 1.4 }]), axisFaces([{ length: 1, n: 1 }]));
    const s = new FlowSolver({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu, boundaries: [...sym],
      periodic: [true, false, false], drive: { axis: 0, massFlow: rho * U * H },
      porous: { zone: new Uint8Array(grid.n).fill(1), zones: [{ d: [d, d, d], f: [0, 0, 0] }] },
    });
    expect(s.solve({ tol: 1e-11, maxOuter: 4000 }).converged).toBe(true);
    const z = (Math.sqrt(d) * H) / 2;
    const G = (mu * d * U) / (1 - Math.tanh(z) / z);
    const exact = (y: number) => ((G / (mu * d)) * (1 - Math.cosh(Math.sqrt(d) * (y - H / 2)) / Math.cosh(z)));
    let emax = 0;
    for (let j = 0; j < grid.ny; j++) emax = Math.max(emax, Math.abs(s.vel[0]![5 * j]! - exact(grid.yc[j]!)));
    console.log(`Brinkman channel: G ${s.gradP.toFixed(5)} exact ${G.toFixed(5)}, max |u - exact| / U ${emax.toExponential(2)}`);
    expect(Math.abs(s.gradP / G - 1)).toBeLessThan(5e-3);
    expect(emax).toBeLessThan(5e-3 * U);
  });
});
