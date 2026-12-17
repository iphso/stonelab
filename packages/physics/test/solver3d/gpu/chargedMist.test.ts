import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { bjerrum, ChargedMist, cunningham, E_CHARGE, FATE, ionMeanSpeed, MU_AIR, pauthenierSaturation, pipeFlow, uniformInlet, type AxiTable } from "../../../src/solver3d/chargedMist.js";
import { EPS0 } from "../../../src/solver3d/electrostatics.js";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const uniform = (Er: number, n: number): AxiTable => ({ nr: 2, nz: 2, dr: 1, dz: 1, data: new Float32Array(Array(4).fill([Er, 0, n, 0]).flat()) });

describe.skipIf(!hasGpu)("solver3d charged mist on the GPU", () => {
  it("Pauthenier and White charging match their exact solutions", async () => {
    const radii = [1e-6, 5e-6, 1e-5];
    const E = 5e5, n = 1e14, mu = 2e-4, t = 5e-3;
    for (const mode of ["field", "diffusion"] as const) {
      const p = uniformInlet(radii, [1, 1, 1], 1, 0.075, 0, () => 1);
      const mist = new ChargedMist(device, {
        R: 0.075, U: 2, z0: 0, z1: 1, field: { kind: "axi", table: uniform(mode === "field" ? E : 0, n) }, mobility: mu, polarity: 1,
        frozen: true, dtMax: 1e-4, maxSteps: Math.round(t / 1e-4), charging: { field: mode === "field", diffusion: mode === "diffusion" },
      }, p, 3);
      const res = await mist.run();
      mist.destroy();
      const tau = (4 * EPS0) / (n * E_CHARGE * mu);
      radii.forEach((a, m) => {
        const ref = mode === "field" ? (pauthenierSaturation(a, E) * t) / (t + tau)
          : E_CHARGE * (a / bjerrum()) * Math.log1p(Math.PI * a * ionMeanSpeed() * n * bjerrum() * t);
        expect(Math.abs(res.q[m]! / ref - 1)).toBeLessThan(2e-4);
      });
    }
  });

  it("Deutsch-Anderson with strong mixing, and exact closure", async () => {
    const R = 0.05, L = 2, U = 2, a = 5e-6, q0 = 4.1e-17, E = 2e5;
    const pf = pipeFlow(U, R);
    const p = uniformInlet([a], [1], 20000, R, 0, (r) => pf.Umax * Math.max(1 - r / R, 0) ** (1 / 7), 7, [q0]);
    const mist = new ChargedMist(device, { R, U, z0: 0, z1: L, field: { kind: "axi", table: uniform(E, 0) }, mobility: 2e-4, polarity: 1, gravityZ: 0 }, p, 1);
    const res = await mist.run();
    mist.destroy();
    let wall = 0, out = 0;
    res.state.forEach((s) => { if (s === FATE.WALL) wall++; else if (s === FATE.EXITED) out++; });
    expect(wall + out).toBe(20000);
    const w = (q0 * E * cunningham(a)) / (6 * Math.PI * MU_AIR * a);
    const da = 1 - Math.exp((-2 * w * L) / (R * U));
    // the axisymmetric reference tracker gives 0.179 here (Deutsch 0.178)
    expect(Math.abs(wall / 20000 - da)).toBeLessThan(0.015);
  });
});
