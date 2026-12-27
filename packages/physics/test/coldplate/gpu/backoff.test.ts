/**
 * Divergence backoff of the steady GPU solve (GpuSimplec.solve): the Qu & Mudawar heat sink at Re 1454,
 * isothermal, from rest with the linear-upwind default blows up by outer ~80 at alphaU 0.8. The solve
 * must restore its starting state, relax harder and converge (2026-12-12: restart at 0.56, 310 outer).
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { quMudawarCase } from "../../../src/coldplate/cases/quMudawar2002";
import { FlowSolver } from "../../../src/coldplate/flow";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe.skipIf(!hasGpu)("GPU SIMPLEC divergence backoff", () => {
  it("Qu & Mudawar Re 1454 from rest: diverges at alphaU 0.8, restarts relaxed, converges", async () => {
    const p = quMudawarCase({ Re: 1454, qEff: 100, slotTop: 2e-3 });
    const muF = p.coolant.mu;
    const mu = new Float64Array(p.grid.n).fill(typeof muF === "number" ? muF : muF(p.Tin));
    const fluid = Uint8Array.from(p.mat, (m) => (m === p.fluidMaterial ? 1 : 0));
    const gs = new GpuSimplec(device, new FlowSolver({ grid: p.grid, fluid, rho: p.coolant.rho, mu, boundaries: p.flowBoundaries, wallDist: p.wallDist }));
    const logs: string[] = [];
    const r = await gs.solve({ tol: 1e-6, maxOuter: 3000, log: (s) => logs.push(s) });
    expect(logs.some((l) => l.includes("diverged"))).toBe(true);
    expect(r.converged).toBe(true);
    expect(r.projection![1]).toBeLessThan(1e-10);
  }, 120_000);
});
