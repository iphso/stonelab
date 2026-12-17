// SST with the quadratic constitutive relation (SstOptions.qcr, QCR2000): no effect on a plane
// channel (the extra normal stresses are balanced by pressure), and the corner secondary flow of a
// square duct, towards the corner along the diagonal (validation/coldplate/square_duct, rung 19).
import { describe, expect, it } from "vitest";
import { Grid3, axisFaces } from "../../src/coldplate/grid";
import { FlowSolver } from "../../src/coldplate/flow";
import { SstModel } from "../../src/coldplate/rans";

const h = 0.01, rho = 1000, U = 1;

function run(duct: boolean, qcr: boolean, Re: number, n: number) {
  const mu = (rho * U * 2 * h) / Re;
  const ax = axisFaces([{ length: h, n, cluster: "start", beta: 2 }]);
  const grid = new Grid3(axisFaces([{ length: 0.5 * h, n: 2 }]), ax, duct ? ax : axisFaces([{ length: 0.1 * h, n: 1 }]));
  const flow = new FlowSolver({
    grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu,
    boundaries: duct
      ? [{ name: "cy", side: "y+", kind: "symmetry" }, { name: "cz", side: "z+", kind: "symmetry" }]
      : [{ name: "cy", side: "y+", kind: "symmetry" }, { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
    periodic: [true, false, false], drive: { axis: 0, massFlow: rho * U * h * (duct ? h : 0.1 * h) },
  });
  const sst = new SstModel(flow, { intensity: 0.05, length: 0.1 * h, omegaForm: "omega", qcr });
  sst.applyNearWall();
  for (let it = 0; it < 2000; it++) {
    const fr = flow.solve({ tol: 1e-12, maxOuter: 20, alphaU: 0.7 });
    const su = sst.update();
    if (su.dNut < 1e-6 && fr.history[fr.history.length - 1]![1] < 1e-8) break;
  }
  flow.solve({ tol: 1e-12, maxOuter: 300, alphaU: 0.7 });
  const { nx, ny } = grid;
  const j = grid.yc.findIndex((y) => y >= 0.5 * h);
  const v = 0.5 * (flow.vel[1]![nx * (j + (ny + 1) * j)]! + flow.vel[1]![nx * (j + 1 + (ny + 1) * j)]!);
  const w = 0.5 * (flow.vel[2]![nx * (j + ny * j)]! + flow.vel[2]![nx * (j + ny * (j + 1))]!);
  return { G: flow.gradP, diag: -(v + w) / Math.SQRT2 };
}

describe("SST + QCR2000", () => {
  it("plane channel: QCR leaves the friction unchanged", () => {
    const a = run(false, false, 20000, 24), b = run(false, true, 20000, 24);
    expect(Math.abs(b.G / a.G - 1)).toBeLessThan(1e-6);
  });

  it("square duct: secondary flow towards the corner along the diagonal, ~1% of U_b (none without QCR)", () => {
    const a = run(true, false, 17800, 16), b = run(true, true, 17800, 16);
    console.log(`duct Re_b 17800, n 16: diagonal velocity towards the corner ${(b.diag * 100).toFixed(3)}% U_b (linear ${a.diag.toExponential(1)}), G ${a.G.toFixed(2)} -> ${b.G.toFixed(2)}`);
    expect(Math.abs(a.diag)).toBeLessThan(1e-8);
    expect(b.diag).toBeGreaterThan(0.004);
    expect(b.diag).toBeLessThan(0.02);
  });
});
