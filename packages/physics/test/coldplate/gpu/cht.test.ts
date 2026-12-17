/**
 * Coupled CHT on the GPU (GPU SIMPLEC, inexact-Picard energy with a tight final solve) against the
 * f64 CPU path (solveCht) on a coarse Qu & Mudawar unit cell with mu(T) and k(T): same thermocouple
 * temperatures and pressure drop, and the same f64 energy closure.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { QM, quMudawarCase } from "../../../src/coldplate/cases/quMudawar2002";
import { sampleCells, solveCht, solveChtGpu } from "../../../src/coldplate/cht";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe.skipIf(!hasGpu)("GPU coupled CHT vs f64 CPU", () => {
  it("Qu & Mudawar cell, Re 864, 200 W/cm^2, scale 0.5: same TCs, dp and closure", async () => {
    const p = quMudawarCase({ Re: 864, qEff: 200, slotTop: 2e-3, scale: 0.5 });
    const tc = (T: Float64Array) => QM.tcX.map((x) => sampleCells(p.grid, T, x, QM.Ww + QM.Wch / 2, QM.tcZ) - 273.15);
    const dp = (pr: Float64Array) => {
      const g = p.grid;
      let a = 0, A = 0;
      for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(0, j, k); if (p.mat[c] === 1) { a += pr[c]! * g.dy[j]! * g.dz[k]!; A += g.dy[j]! * g.dz[k]!; } }
      return a / A;
    };
    const t0 = performance.now();
    const rc = solveCht(p, { flow: { tol: 1e-9 } });
    const t1 = performance.now();
    const rg = await solveChtGpu(device, p, { gpuFlow: { tol: 1e-7 } });
    const t2 = performance.now();
    const a = tc(rc.T), b = tc(rg.T);
    console.log(`grid ${p.grid.n} cells; CPU ${((t1 - t0) / 1e3).toFixed(1)} s ${rc.couplings} couplings, GPU ${((t2 - t1) / 1e3).toFixed(1)} s ${rg.couplings}; TC CPU ${a.map((t) => t.toFixed(3)).join(" ")} GPU ${b.map((t) => t.toFixed(3)).join(" ")}; dp ${dp(rc.flow.p).toFixed(1)} vs ${dp(rg.flow.p).toFixed(1)} Pa; closure ${rc.audit.closure.toExponential(1)} vs ${rg.audit.closure.toExponential(1)}`);
    a.forEach((t, i) => expect(Math.abs(b[i]! - t)).toBeLessThan(0.02));
    expect(Math.abs(dp(rg.flow.p) / dp(rc.flow.p) - 1)).toBeLessThan(1e-3);
    expect(Math.abs(rg.audit.closure)).toBeLessThan(1e-9);
  }, 300_000);
});
