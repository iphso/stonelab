import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "../../../src/solid/gpuTopo.js";
import { solveVoxelsGpu } from "../../../src/solid/gpuVoxel.js";
import { isotropic, type VoxelProblem } from "../../../src/solid/voxel.js";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => { if (hasGpu) ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } })); });

function problem(scale: (x: number, y: number, z: number) => number, feet = false): VoxelProblem {
  const nx = 40, ny = 20, nz = 6, n = nx * ny * nz, mx = nx + 1, my = ny + 1, nn = mx * my * (nz + 1), fixed = new Float64Array(3 * nn).fill(NaN), force = new Float64Array(3 * nn), s = new Float64Array(n);
  for (let c = 0; c < n; c++) s[c] = scale(c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny)));
  for (let q = 0; q < nn; q++) { const i = q % mx, j = Math.floor(q / mx) % my; if (feet) { if (j === 0 && (i === 5 || i === 33)) { fixed.fill(0, 3 * q + 1, 3 * q + 3); if (i === 5) fixed[3 * q] = 0; } } else if (j === 0 && (i < 6 || i > 34)) fixed.fill(0, 3 * q, 3 * q + 3); if (j === ny && i === 20) { force[3 * q] = -3; force[3 * q + 2] = 1; } }
  return { nx, ny, nz, h: 2.5, mat: new Int32Array(n), palette: [isotropic(3000, 0.35)], scale: s, fixed, force };
}
describe.skipIf(!hasGpu)("multigrid solver for designs", () => {
  for (const [name, f, max, feet] of [["solid", () => 1, 25], ["a truss in near-void", (x: number, y: number) => (Math.abs(y - (20 - Math.abs(x - 20))) < 3 ? 1 : 1e-3), 120], ["feet on lines between coarse nodes", () => 1, 60, true]] as [string, (x: number, y: number) => number, number, boolean?][]) it(`${name}: matches the refined solver`, async () => {
    const p = problem(f, feet), t = new GpuTopo(device, 1e-4), a = (await t.solve(p)).u, b = (await solveVoxelsGpu(device, p, { tol: 1e-8 })).u;
    let d = 0, s = 0, ca = 0, cb = 0; for (let i = 0; i < a.length; i++) { d += (a[i]! - b[i]!) ** 2; s += b[i]! ** 2; ca += p.force![i]! * a[i]!; cb += p.force![i]! * b[i]!; }
    console.log(name, t.iterations, t.rel, Math.sqrt(d / s), ca / cb - 1);
    expect(Math.sqrt(d / s)).toBeLessThan(2e-3); expect(Math.abs(ca / cb - 1)).toBeLessThan(1e-3); expect(t.iterations).toBeLessThan(max); t.destroy();
  });
});
