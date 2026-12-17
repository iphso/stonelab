import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { frameAlong, isotropic, orthotropic, rotate, solveVoxels, type VoxelProblem } from "../../../src/solid/voxel";
import { solveVoxelsGpu } from "../../../src/solid/gpuVoxel";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => { if (hasGpu) ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } })); });

function beam(nx: number, ny: number, nz: number, hz?: number): VoxelProblem {
  const mat = new Int32Array(nx * ny * nz), scale = new Float64Array(mat.length).fill(1), eigen = new Float64Array(6 * mat.length), nn = (nx + 1) * (ny + 1) * (nz + 1);
  const C = orthotropic({ E1: 3e9, E2: 1.5e9, E3: 1.4e9, nu12: 0.3, nu13: 0.3, nu23: 0.35, G12: 7e8, G13: 7e8, G23: 5e8 });
  const palette = [isotropic(2e9, 0.35), rotate(C, frameAlong([1, 1, 0])), rotate(C, frameAlong([1, -1, 0]))];
  for (let c = 0; c < mat.length; c++) { const k = Math.floor(c / (nx * ny)), i = c % nx; mat[c] = i % 7 === 3 && k === 2 ? -1 : k % 3; scale[c] = 1 - 0.3 * ((c * 7919) % 11) / 11; eigen[6 * c] = 1e-4 * k; }
  const fixed = new Float64Array(3 * nn).fill(NaN), force = new Float64Array(3 * nn);
  for (let n = 0; n < nn; n++) { const i = n % (nx + 1); if (i === 0) fixed.fill(0, 3 * n, 3 * n + 3); if (i === nx) force[3 * n + 2] = -1e-2; }
  return { nx, ny, nz, h: 1e-3, hz, mat, palette, scale, eigen, fixed, force };
}

describe.skipIf(!hasGpu)("GPU voxel elasticity vs the f64 CPU reference", () => {
  it.each([[undefined], [7e-4]])("anisotropic, voided, eigenstrained beam (hz %s): same displacement, stress and reactions", async (hz) => {
    const p = beam(30, 6, 5, hz), a = solveVoxels(p, { tol: 1e-11 }), b = await solveVoxelsGpu(device, p, { tol: 1e-9 });
    const max = (x: Float64Array) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0), diff = (x: Float64Array, y: Float64Array) => x.reduce((m, v, i) => Math.max(m, Math.abs(v - y[i]!)), 0) / max(x);
    console.log(b.stats, "du", diff(a.u, b.u), "ds", diff(a.stress, b.stress), "dr", diff(a.reaction, b.reaction));
    expect(b.relResidual).toBeLessThan(1e-9);
    expect(diff(a.u, b.u)).toBeLessThan(1e-6); expect(diff(a.stress, b.stress)).toBeLessThan(1e-6); expect(diff(a.reaction, b.reaction)).toBeLessThan(1e-6);
  });
  it("a slender cantilever, where plain f32 CG diverges, converges to the CPU answer", async () => {
    const p = beam(150, 6, 4), a = solveVoxels(p, { tol: 1e-10, maxIter: 60000 }), b = await solveVoxelsGpu(device, p, { tol: 1e-7 });
    const max = (x: Float64Array) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    const du = a.u.reduce((m, v, i) => Math.max(m, Math.abs(v - b.u[i]!)), 0) / max(a.u);
    console.log(b.stats, "cpu", a.iterations, a.relResidual, "du", du);
    expect(a.relResidual).toBeLessThan(1e-9); expect(b.relResidual).toBeLessThan(1e-7); expect(du).toBeLessThan(1e-4);
    expect(b.iterations).toBeLessThan(1000);
  });
  it("timing: 128k voxels", async () => {
    const p = beam(200, 40, 16), t = performance.now(), b = await solveVoxelsGpu(device, p, { tol: 1e-5 });
    console.log("128k voxels", Math.round(performance.now() - t), "ms", b.stats);
    expect(b.relResidual).toBeLessThan(1e-5);
  });
});
