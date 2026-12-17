/**
 * Cut-cell walls on the GPU flow solver (gpuSimplec.ts): the D/h 8 round pipe of fixtures.roundPipe
 * gives the same developed dp/dx as the f64 CPU solver (to 0.3%), -3.6% from Hagen-Poiseuille
 * against -8.7% with stair-stepped walls. With cut-cell apertures (cutCellApertures: partial face
 * areas and cells, FlowProblem.apert) the bore's mass flux is the open area's and dp/dx is within 2% of
 * Hagen-Poiseuille for the flow actually carried, GPU as CPU.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { FlowSolver } from "../../../src/coldplate/flow";
import { cutCellApertures, cylinderMesh } from "../../../src/coldplate/geometry";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";
import { roundPipe } from "../fixtures";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe.skipIf(!hasGpu)("cut-cell walls, GPU SIMPLEC", () => {
  it("round pipe D/h 8: GPU matches CPU, cut cells beat stair steps", async () => {
    const run = async (cut: boolean) => {
      const { p, dpdxError } = roundPipe(cut);
      const prob = { grid: p.grid, fluid: p.mat.map((m) => (m === 1 ? 1 : 0)), rho: p.coolant.rho, mu: 1e-3, boundaries: p.flowBoundaries, wallDist: p.wallDist };
      const cpu = new FlowSolver(prob);
      cpu.solve({ tol: 1e-9, maxOuter: 4000 });
      const gs = new GpuSimplec(device, new FlowSolver(prob));
      await gs.solve({ tol: 1e-6, maxOuter: 4000 });
      return [dpdxError(cpu.p), dpdxError(gs.cpu.p)] as const;
    };
    const [cs, gst] = await run(false), [cc, gc] = await run(true);
    console.log(`round pipe D/h 8 dp/dx error: stepped CPU ${(cs * 100).toFixed(2)}% GPU ${(gst * 100).toFixed(2)}%; cut CPU ${(cc * 100).toFixed(2)}% GPU ${(gc * 100).toFixed(2)}%`);
    expect(Math.abs(gst - cs)).toBeLessThan(3e-3);
    expect(Math.abs(gc - cc)).toBeLessThan(3e-3);
    expect(Math.abs(gc)).toBeLessThan(0.04);
    expect(gst).toBeLessThan(-0.07);
  }, 120_000);

  it("round pipe D/h 8 with apertures: Hagen-Poiseuille for the carried flow, GPU matches CPU", async () => {
    const { p } = roundPipe(false);
    const g = p.grid, R = 1e-3, mu = 1e-3;
    const ap = cutCellApertures(g, () => true, [cylinderMesh(0, 0, 10, 0, 0, 1, 256)], 1e-3, 8, 0.02, true);
    const prob = { grid: g, fluid: ap.fluid, rho: p.coolant.rho, mu, boundaries: p.flowBoundaries, apert: ap.apert, vfrac: ap.vfrac };
    // Flow actually carried (inlet open areas) and the section-mean dp/dx between cells 4 and 8.
    const err = (fs: FlowSolver) => {
      let Q = 0;
      for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const f = 6 + (g.nx + 1) * (j + g.ny * k); Q += fs.vel[0]![f]! * ap.apert[0][f]! * g.dy[j]! * g.dz[k]!; }
      const pAt = (i: number) => { let s2 = 0, A = 0; for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(i, j, k); if (ap.fluid[c]) { const a = ap.vfrac[c]! * g.dy[j]! * g.dz[k]!; s2 += fs.p[c]! * a; A += a; } } return s2 / A; };
      const U = Q / (Math.PI * R * R);
      return (pAt(4) - pAt(8)) / (g.xc[8]! - g.xc[4]!) / ((8 * mu * U) / (R * R)) - 1;
    };
    const cpu = new FlowSolver(prob);
    cpu.solve({ tol: 1e-9, maxOuter: 4000 });
    const gs = new GpuSimplec(device, new FlowSolver(prob));
    await gs.solve({ tol: 1e-6, maxOuter: 4000 });
    const [ec, eg] = [err(cpu), err(gs.cpu)];
    console.log(`round pipe D/h 8 apertures: dp/dx error CPU ${(ec * 100).toFixed(2)}% GPU ${(eg * 100).toFixed(2)}% (${ap.cutFaces} cut faces)`);
    expect(Math.abs(eg - ec)).toBeLessThan(3e-3);
    expect(Math.abs(ec)).toBeLessThan(0.02);
  }, 120_000);
});
