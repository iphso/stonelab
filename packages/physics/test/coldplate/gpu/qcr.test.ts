/**
 * SST + QCR2000 on the GPU (gpuSst.ts sst/qcr-stress, sst/qcr-div into GpuSimplec's body-force slots):
 * the square-duct quadrant of rung 19 on one periodic cell; the GPU secondary flow and friction match
 * the f64 CPU model.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { FlowSolver, type FlowProblem } from "../../../src/coldplate/flow";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";
import { GpuSst } from "../../../src/coldplate/gpuSst";
import { SstModel } from "../../../src/coldplate/rans";
import { Grid3, axisFaces } from "../../../src/coldplate/grid";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const h = 0.01, rho = 1000, n = 16;
const problem = (): FlowProblem => {
  const ax = axisFaces([{ length: h, n, cluster: "start", beta: 2 }]);
  const grid = new Grid3(axisFaces([{ length: 0.5 * h, n: 2 }]), ax, ax);
  return {
    grid, fluid: new Uint8Array(grid.n).fill(1), rho, mu: (rho * 2 * h) / 17800,
    boundaries: [{ name: "cy", side: "y+", kind: "symmetry" }, { name: "cz", side: "z+", kind: "symmetry" }],
    periodic: [true, false, false], drive: { axis: 0, massFlow: rho * h * h },
  };
};
const diag = (f: FlowSolver) => {
  const j = f.g.yc.findIndex((y) => y >= 0.5 * h), nx = f.g.nx;
  const v = 0.5 * (f.vel[1]![nx * (j + (n + 1) * j)]! + f.vel[1]![nx * (j + 1 + (n + 1) * j)]!);
  const w = 0.5 * (f.vel[2]![nx * (j + n * j)]! + f.vel[2]![nx * (j + n * (j + 1))]!);
  return -(v + w) / Math.SQRT2;
};

describe.skipIf(!hasGpu)("SST + QCR on the GPU", () => {
  it("square duct: GPU secondary flow and gradP match the CPU model", async () => {
    const cf = new FlowSolver(problem());
    const cs = new SstModel(cf, { intensity: 0.05, length: 0.1 * h, omegaForm: "omega", qcr: true });
    cs.applyNearWall();
    for (let it = 0; it < 2000; it++) {
      const fr = cf.solve({ tol: 1e-12, maxOuter: 20, alphaU: 0.7 });
      if (cs.update().dNut < 1e-6 && fr.history[fr.history.length - 1]![1] < 1e-8) break;
    }
    const gf = new FlowSolver(problem());
    const ss = new SstModel(gf, { intensity: 0.05, length: 0.1 * h, omegaForm: "omega", qcr: true });
    ss.applyNearWall();
    const gs = new GpuSimplec(device, gf, { alphaU: 0.7 });
    gs.setMu(gf.mu);
    const gsst = await GpuSst.create(device, gs, ss);
    for (let it = 0; it < 2000; it++) {
      const fr = await gs.solve({ tol: 1e-9, maxOuter: 20, stall: 100000, project: false });
      if ((await gsst.update()).dNut < 1e-5 && fr.history[fr.history.length - 1]![1] < 1e-6) break;
    }
    await gsst.download();
    await gs.solve({ tol: 1e-9, maxOuter: 300, stall: 100000 });
    await gs.download();
    console.log(`QCR duct n ${n}: diagonal CPU ${diag(cf).toExponential(4)} GPU ${diag(gf).toExponential(4)}; gradP CPU ${cf.gradP.toFixed(3)} GPU ${gf.gradP.toFixed(3)}`);
    expect(diag(cf)).toBeGreaterThan(0.004);
    expect(Math.abs(diag(gf) / diag(cf) - 1)).toBeLessThan(0.01);
    expect(Math.abs(gf.gradP / cf.gradP - 1)).toBeLessThan(1e-3);
  }, 600_000);
});
