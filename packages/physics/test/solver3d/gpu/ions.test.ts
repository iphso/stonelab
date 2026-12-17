import { beforeAll, describe, expect, it } from "vitest";
import { createStorageBuffer, readBuffers, requestComputeDevice } from "webgpu-compute-kit";
import { coaxialKaptsov, peekOnsetField } from "../../../src/solver3d/coronaRef.js";
import { buildElectrostatics, rodElectrode, tubeElectrode } from "../../../src/solver3d/electrostatics.js";
import type { GridGeom } from "../../../src/solver3d/geometry.js";
import { IonCorona } from "../../../src/solver3d/ions.js";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe.skipIf(!hasGpu)("solver3d corona ions on the GPU", () => {
  it("coaxial Kaptsov corona from a resolved rod matches the exact current and wall field; none below onset", async () => {
    const N = 128, R = 0.1, a = 0.005, mu = 2e-4;
    const h = (2 * R) / (N - 6);
    const g: GridGeom = { nx: N, ny: N, nz: 4, h, hz: h, origin: [-0.5 * N * h, -0.5 * N * h, 0] };
    const Eon = peekOnsetField(a);
    const Von = Eon * a * Math.log(R / a);
    const sys = buildElectrostatics(g, [rodElectrode(a, 1), tubeElectrode(R, 0)]);
    const ions = new IonCorona(device, sys, { mobility: mu, polarity: 1, emitters: [{ electrode: 0, onsetField: Eon }] });
    const Lz = 4 * h;
    for (const f of [0.9, 1.5]) {
      const V = f * Von;
      ions.setPotentialScale(V);
      const res = await ions.solve({ sweeps: 100, poissonIters: 40, tol: 2e-4, maxOuter: 2000 });
      expect(res.converged).toBe(true);
      const ex = coaxialKaptsov(V, a, R, Eon, mu);
      const tube = res.segments.find((s) => s.electrode === 1)!;
      if (f < 1) {
        expect(res.emitted[0]).toBe(0);
        expect(res.collected[1]).toBe(0);
        continue;
      }
      expect(Math.abs(res.collected[1]! / Lz / ex.IL - 1)).toBeLessThan(0.02);
      expect(Math.abs(-tube.field / ex.field(R) - 1)).toBeLessThan(0.02);
      expect(Math.abs(res.collected[1]! / res.emitted[0]! - 1)).toBeLessThan(5e-3);
      expect(res.segments.find((s) => s.electrode === 0)!.ratio).toBeCloseTo(1, 3);
    }
    ions.destroy();
  });
  it("flow coupling: the Coulomb force on the gas integrates to I_L (r2 - r1) / mu over an annulus (coaxial Kaptsov)", async () => {
    // Exact for the coaxial corona: rho E 2 pi r = I_L / mu at every radius (the force per unit length
    // between r1 and r2 is I_L (r2 - r1) / mu, the ionic wind's pressure rise times area).
    const N = 128, R = 0.1, a = 0.005, mu = 2e-4, rhoAir = 1.2;
    const h = (2 * R) / (N - 6);
    const nz = 4;
    const g: GridGeom = { nx: N, ny: N, nz, h, hz: h, origin: [-0.5 * N * h, -0.5 * N * h, 0] };
    const Eon = peekOnsetField(a);
    const Von = Eon * a * Math.log(R / a);
    const sys = buildElectrostatics(g, [rodElectrode(a, 1), tubeElectrode(R, 0)]);
    const ions = new IonCorona(device, sys, { mobility: mu, polarity: 1, emitters: [{ electrode: 0, onsetField: Eon }] });
    const n = N * N * nz;
    const vel = [createStorageBuffer(device, 16 * n, 0, "vel0"), createStorageBuffer(device, 16 * n, 0, "vel1")] as const;
    const fsrc = createStorageBuffer(device, 16 * n, 0, "fsrc");
    ions.bindFlow(vel, fsrc, rhoAir);
    ions.setPotentialScale(1.5 * Von);
    const res = await ions.solve({ sweeps: 100, poissonIters: 40, tol: 2e-4, maxOuter: 2000 });
    expect(res.converged).toBe(true);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    ions.encodePullVelocity(pass, 0);
    ions.encodeForce(pass);
    ions.encodeAddForce(pass);
    pass.end();
    device.queue.submit([enc.finish()]);
    const [f, fs] = await readBuffers(device, [{ buffer: ions.force, byteLength: 16 * n }, { buffer: fsrc, byteLength: 16 * n }]);
    const at = (i: number, j: number, k: number) => i + N * (j + N * k);
    const r1 = 0.03, r2 = 0.08;
    let F = 0;
    for (let k = 0; k < nz; k++) for (let j = 1; j < N - 1; j++) for (let i = 1; i < N - 1; i++) {
      const x = g.origin[0] + (i + 0.5) * h, y = g.origin[1] + (j + 0.5) * h, r = Math.hypot(x, y);
      if (r < r1 || r >= r2) continue;
      const c = at(i, j, k);
      const fx = 0.5 * (f![4 * c]! + f![4 * at(i + 1, j, k)]!), fy = 0.5 * (f![4 * c + 1]! + f![4 * at(i, j + 1, k) + 1]!);
      F += ((fx * x + fy * y) / r) * rhoAir * h ** 3;
    }
    const IL = res.collected[1]! / (nz * h);
    expect(Math.abs(F / (nz * h) / (IL * (r2 - r1) / mu) - 1)).toBeLessThan(0.03);
    // fsrc started at zero, so fsrc += force leaves the force itself
    expect(fs![4 * at(N / 2 + 40, N / 2, 1)]).toBeCloseTo(f![4 * at(N / 2 + 40, N / 2, 1)]!, 6);
    for (const b of [...vel, fsrc]) b.destroy();
    ions.destroy();
  });
});
