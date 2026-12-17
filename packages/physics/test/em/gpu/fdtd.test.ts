import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { drivenEvolution, freeEvolution, openEvolution } from "../gpu-checks.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe("FdtdSolver on the GPU vs the f64 CPU reference", () => {
  it("steps a rough field through mixed dielectric, lossy and PEC cells", async () => {
    const { e, h } = await freeEvolution(device);
    // 300 f32 steps of an O(1) field: a few 1e-6 of its scale
    expect(e.abs / e.scale).toBeLessThan(2e-5);
    expect(h.abs / h.scale).toBeLessThan(2e-5);
  });

  it("drives a continuous source and averages E^2 like the reference", async () => {
    const { e, mean, probe, probeSamples } = await drivenEvolution(device);
    expect(e.abs / e.scale).toBeLessThan(1e-4);
    expect(mean.abs / mean.scale).toBeLessThan(1e-4);
    // the spectrum probe recorded every step but the newest (taken with the next H update), in order
    expect(probeSamples).toBe(399);
    expect(probe!.abs / probe!.scale).toBeLessThan(1e-4);
  });

  it("runs periodic sides, absorbing ends and a plane source like the reference", async () => {
    const { e, far } = await openEvolution(device);
    expect(far).toBeGreaterThan(1e-3);
    expect(e.abs / e.scale).toBeLessThan(1e-4);
  });
});
