import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { solveThermal } from "../../../src/manufacturing/fdm/thermal.js";
import { solveThermalGpu } from "../../../src/manufacturing/fdm/gpuThermal.js";
import type { Deposit } from "../../../src/manufacturing/fdm/deposit.js";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => { if (hasGpu) ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } })); });

/** A printed block: per layer, two roads side by side along x (one bead each, nozzle moving at v), a gap and partial
 *  fill here and there, so the comparison sees beads meeting, empty neighbours and fractional voxels. */
function block(): Deposit {
  const nx = 16, ny = 6, nz = 8, h = 0.4e-3, n = nx * ny * nz, v = 0.02;
  const phi = new Float32Array(n), tFirst = new Float64Array(n).fill(Infinity), bead = new Int32Array(n).fill(-1), T = new Float32Array(n);
  let t = 0, b = 0;
  for (let k = 0; k < nz; k++) for (let road = 0; road < 2; road++, b++) {
    for (let s = 0; s < nx; s++) {
      const i = (k + road) % 2 ? nx - 1 - s : s; // alternate direction
      for (let jj = 0; jj < 3; jj++) {
        const j = road * 3 + jj, c = i + nx * (j + ny * k);
        if (i === 7 && k === 3) continue; // a hole
        phi[c] = jj === 1 ? 1 : 0.7; tFirst[c] = t; bead[c] = b; T[c] = 205 + 3 * ((b * 7) % 4);
      }
      t += h / v;
    }
    t += 1.5; // travel
  }
  return { grid: { nx, ny, nz, h, origin: [0, 0, 0] }, phi, tFirst, tLast: tFirst.slice(), bead, orient: new Float32Array(6 * n), T, audit: { commanded: 0, placed: 0, outside: 0, overlap: 0, overfill: 0 } };
}

describe.skipIf(!hasGpu)("print thermal on the GPU", () => {
  const d = block();
  const o = { material: { k: 0.2, rho: 1240, cp: 1800, emissivity: 0.9 }, Tinf: 25, h: (t: number) => (t < 10 ? 10 : 50), bed: { T: 60, hc: 500 }, dt: 0.1, tEnd: 60 };
  const cpu = solveThermal(d, o);
  const diff = (a: Float64Array, b: Float64Array) => { let m = 0, cnt = 0; for (let c = 0; c < a.length; c++) { const x = a[c]!, y = b[c]!; if (Number.isNaN(x) !== Number.isNaN(y)) return Infinity; if (!Number.isNaN(x) && Number.isFinite(x)) { m = Math.max(m, Math.abs(x - y)); cnt++; } } return { m, cnt }; };

  it("matches the CPU reference: final field, peaks and every landing temperature", async () => {
    const gpu = await solveThermalGpu(device, d, o);
    expect([...gpu.active]).toEqual([...cpu.active]);

    const dT = diff(gpu.T, cpu.T) as { m: number }, dP = diff(gpu.peak, cpu.peak) as { m: number };
    const dL = [0, 1, 2].map((a) => diff(gpu.landing[a]!, cpu.landing[a]!) as { m: number; cnt: number });
    console.log(`T ${dT.m.toExponential(2)}  peak ${dP.m.toExponential(2)}  landing ${dL.map((x) => `${x.cnt}: ${x.m.toExponential(2)}`).join(", ")}  rho ${gpu.rho.toFixed(3)} K ${gpu.iterations} ${gpu.ms.toFixed(0)} ms`);
    expect(dT.m).toBeLessThan(0.02);
    expect(dP.m).toBeLessThan(0.02);
    expect(dL[0]!.cnt).toBe(0); // roads run along x: no two beads meet on an x face
    for (const x of dL.slice(1)) { expect(x.cnt).toBeGreaterThan(100); expect(x.m).toBeLessThan(0.02); }
  });

  it("the error follows the iteration count's bound: tighter tol, closer to the CPU", async () => {
    const loose = await solveThermalGpu(device, d, { ...o, tol: 1e-2 }), tight = await solveThermalGpu(device, d, { ...o, tol: 1e-7 });
    const eL = (diff(loose.T, cpu.T) as { m: number }).m, eT = (diff(tight.T, cpu.T) as { m: number }).m;
    console.log(`tol 1e-2: K ${loose.iterations}, max |dT| ${eL.toExponential(2)}; tol 1e-7: K ${tight.iterations}, ${eT.toExponential(2)}`);
    expect(tight.iterations).toBeGreaterThan(loose.iterations);
    expect(eT).toBeLessThan(eL);
    expect(eT).toBeLessThan(2e-3);
  });
});
