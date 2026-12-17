/**
 * Rung 14 regression (validation/coldplate/boutin_2016): flow distribution among 15 channels of a
 * Z-type manifold at 0.18 L/min, coarse grid (216k cells, ~8 s). Recorded 2026-11-27 at scale 1:
 * sigma = 2.742 1.779 0.502 0.458 0.498 0.546 0.600 0.661 0.731 0.811 0.903 1.011 1.135 1.264 1.358.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { boutinCase, channelFractions } from "../../../src/coldplate/cases/boutin2016";
import { FlowSolver } from "../../../src/coldplate/flow";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const PIV = [2.72, 1.64, 0.57, 0.54, 0.56, 0.64, 0.67, 0.72, 0.71, 0.74, 0.85, 0.9, 1.04, 1.25, 1.39];
const RECORDED = [2.742, 1.779, 0.502, 0.458, 0.498, 0.546, 0.6, 0.661, 0.731, 0.811, 0.903, 1.011, 1.135, 1.264, 1.358];

describe.skipIf(!hasGpu)("Boutin 2016 manifold flow distribution", () => {
  it("0.18 L/min, 6 mm pitch, scale 1: V-shaped distribution, conservative, near PIV", async () => {
    const p = boutinCase({ lpm: 0.18 });
    const gs = new GpuSimplec(device, new FlowSolver(p));
    const r = await gs.solve({ tol: 1e-6, maxOuter: 20000 });
    const s = channelFractions(p, gs.cpu.vel[0]!);
    console.log(`outer ${r.outer}, mass ${r.projection![1].toExponential(1)}; sigma ${s.map((v) => v.toFixed(3)).join(" ")}`);
    expect(r.projection![1]).toBeLessThan(1e-12);
    s.forEach((v, i) => expect(Math.abs(v - RECORDED[i]!)).toBeLessThan(0.01));
    // Minimum at channel 4, as measured; every channel within 20% of the PIV value.
    expect(s.indexOf(Math.min(...s))).toBe(3);
    s.forEach((v, i) => expect(Math.abs(v / PIV[i]! - 1)).toBeLessThan(0.2));
  }, 120_000);
});
