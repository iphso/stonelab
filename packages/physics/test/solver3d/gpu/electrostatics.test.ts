import { beforeAll, describe, expect, it } from "vitest";
import { createStorageBuffer, readBuffers, requestComputeDevice } from "webgpu-compute-kit";
import { buildElectrostatics, discElectrode, electrodeCharges, electroRhs, EPS0, rodElectrode, tubeElectrode, type ElectroSystem } from "../../../src/solver3d/electrostatics.js";
import type { GridGeom } from "../../../src/solver3d/geometry.js";
import { PeriodicPoisson, SC } from "../../../src/solver3d/poisson.js";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

async function solve(sys: ElectroSystem): Promise<{ phi: Float32Array; conv: number }> {
  const { nx, ny, nz } = sys.geom;
  const n = nx * ny * nz;
  const xb = createStorageBuffer(device, 4 * n), bb = createStorageBuffer(device, 4 * n);
  device.queue.writeBuffer(bb, 0, electroRhs(sys) as Float32Array<ArrayBuffer>);
  const P = new PeriodicPoisson(device, sys.hierarchy, xb, bb, { tol: 1e-6, maxIter: 100, preSmooth: 2, coarsestSweeps: 64 });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  P.encode(pass);
  pass.end();
  device.queue.submit([enc.finish()]);
  const [x, sc] = await readBuffers(device, [{ buffer: xb, byteLength: 4 * n }, { buffer: P.scalars, byteLength: 4 * SC.COUNT }]);
  P.destroy();
  return { phi: x!, conv: sc![SC.CONV]! };
}

const box = (N: number, nz: number, h: number): GridGeom => ({ nx: N, ny: N, nz, h, hz: h, origin: [-0.5 * N * h, -0.5 * N * h, 0] });

describe.skipIf(!hasGpu)("solver3d electrostatics on the GPU", () => {
  it("coaxial rod in a tube: phi = V ln(R/r)/ln(R/a) and the exact charge", async () => {
    const R = 0.1425, a = 0.02, N = 128, h = (2 * R) / (N - 6);
    const g = box(N, 8, h);
    const sys = buildElectrostatics(g, [rodElectrode(a, 1), tubeElectrode(R, 0)]);
    const { phi, conv } = await solve(sys);
    expect(conv).toBeGreaterThan(0);
    let maxErr = 0;
    for (let k = 0; k < g.nz; k++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const c = i + N * (j + N * k);
      if (!sys.gas[c]) continue;
      const r = Math.hypot(g.origin[0] + (i + 0.5) * h, g.origin[1] + (j + 0.5) * h);
      maxErr = Math.max(maxErr, Math.abs(phi[c]! - Math.log(R / r) / Math.log(R / a)));
    }
    expect(maxErr).toBeLessThan(1e-3);
    const qExact = (2 * Math.PI * EPS0 * g.nz * h) / Math.log(R / a);
    const [qRod, qTube] = electrodeCharges(sys, phi);
    expect(Math.abs(qRod! / qExact - 1)).toBeLessThan(1e-3);
    expect(Math.abs(-qTube! / qExact - 1)).toBeLessThan(1e-3);
  });

  it("a disc thinner than a cell is a closed sheet, and the charges balance", async () => {
    const R = 0.1, s = 0.04, h = s / 16;
    const g = box(96, 16, h);
    // t = 0.4 mm against h = 2.5 mm, centred between two cell-centre planes
    const sys = buildElectrostatics(g, [discElectrode(s / 2, 0.05, 4e-4, 1, s), tubeElectrode(R, 0)]);
    const { phi, conv } = await solve(sys);
    expect(conv).toBeGreaterThan(0);
    const [qDisc, qTube] = electrodeCharges(sys, phi);
    expect(qDisc).toBeGreaterThan(0);
    expect(Math.abs((qDisc! + qTube!) / qDisc!)).toBeLessThan(2e-3);
    // the cells straddling the disc near the axis sit at ~V (the sheet does not leak)
    const k = 7, c = 48 + 96 * (48 + 96 * k);
    expect(sys.gas[c]).toBe(1);
    expect(phi[c]!).toBeGreaterThan(0.97);
  });
});
