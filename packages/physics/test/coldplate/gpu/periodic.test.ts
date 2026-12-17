/**
 * Periodic boundaries on the GPU SIMPLEC (gpuSimplec.ts): streamwise-periodic plane Poiseuille at a
 * fixed mass flow, and the cut-cell cylinder array on one doubly periodic cell (cylinder on the cell
 * corners, cut by both wraps) -- the GPU drive (gradP) matches the f64 CPU solver.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { FlowSolver, type FlowProblem } from "../../../src/coldplate/flow";
import { cutCellApertures, cylinderMesh } from "../../../src/coldplate/geometry";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";
import { Grid3, axisFaces, uniformFaces } from "../../../src/coldplate/grid";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const both = async (prob: FlowProblem) => {
  const cpu = new FlowSolver(prob);
  cpu.solve({ tol: 1e-9, maxOuter: 20000 });
  const gs = new GpuSimplec(device, new FlowSolver(prob));
  const r = await gs.solve({ tol: 1e-6, maxOuter: 20000 });
  return { cpu: cpu.gradP, gpu: gs.cpu.gradP, r, gq: gs.cpu.periodicMassFlow() };
};

describe.skipIf(!hasGpu)("periodic boundaries, GPU SIMPLEC", () => {
  it("plane Poiseuille periodic along the flow: GPU gradP = CPU = 12 mu U / H^2", async () => {
    const grid = new Grid3(axisFaces([{ length: 2, n: 6 }]), axisFaces([{ length: 1, n: 24, cluster: "both", beta: 1.3 }]), axisFaces([{ length: 1, n: 1 }]));
    const res = await both({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 0.05,
      boundaries: [{ name: "zlo", side: "z-", kind: "symmetry" }, { name: "zhi", side: "z+", kind: "symmetry" }],
      periodic: [true, false, false], drive: { axis: 0, massFlow: 1 },
    });
    console.log(`periodic Poiseuille gradP: CPU ${res.cpu} GPU ${res.gpu} (exact 0.6), GPU ${res.r.outer} outer`);
    expect(Math.abs(res.gpu / res.cpu - 1)).toBeLessThan(1e-3);
    expect(res.gq).toBeCloseTo(1, 4);
  }, 120_000);

  it("cylinder array (c 0.1, cut cells, cylinder split by both wraps): GPU gradP = CPU", async () => {
    const L = 1, n = 32, h = L / n, a = Math.sqrt(0.1 / Math.PI);
    const grid = new Grid3(uniformFaces(0, L, n), uniformFaces(0, L, n), uniformFaces(0, h, 1));
    const meshes = [[0, 0], [L, 0], [0, L], [L, L]].map(([x, y]) => cylinderMesh(2, -1, 1, x!, y!, a, 1024));
    const ap = cutCellApertures(grid, () => true, meshes, 1);
    const res = await both({
      grid, fluid: ap.fluid, apert: ap.apert, vfrac: ap.vfrac, rho: 1e-4, mu: 1,
      boundaries: [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
      periodic: [true, true, false], drive: { axis: 0, massFlow: 1e-4 * h },
    });
    console.log(`cylinder array F/(mu U): CPU ${res.cpu} GPU ${res.gpu}, GPU ${res.r.outer} outer`);
    expect(Math.abs(res.gpu / res.cpu - 1)).toBeLessThan(2e-3);
  }, 120_000);

  it("porous Brinkman channel (Darcy zone between walls): GPU gradP = CPU", async () => {
    const grid = new Grid3(axisFaces([{ length: 1, n: 4 }]), axisFaces([{ length: 1, n: 48, cluster: "both", beta: 1.4 }]), axisFaces([{ length: 1, n: 1 }]));
    const res = await both({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 0.1,
      boundaries: [{ name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
      periodic: [true, false, false], drive: { axis: 0, massFlow: 1 },
      porous: { zone: new Uint8Array(grid.n).fill(1), zones: [{ d: [100, 100, 100], f: [2, 2, 2] }] },
    });
    console.log(`porous channel gradP: CPU ${res.cpu} GPU ${res.gpu}, GPU ${res.r.outer} outer`);
    expect(Math.abs(res.gpu / res.cpu - 1)).toBeLessThan(1e-3);
  }, 120_000);
});
