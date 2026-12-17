import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { createStorageBuffer, readBuffers, requestComputeDevice } from "webgpu-compute-kit";
import { resolveConfig } from "../src/solver3d/config.js";
import { buildHierarchy, buildMask, gridGeom, makeSdf } from "../src/solver3d/geometry.js";
import { PeriodicPoisson, SC } from "../src/solver3d/poisson.js";

await selectNvidiaGpu(1);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => console.log("ERR", e.message) });
const N = Number(process.argv[2] ?? 40), NZ = Number(process.argv[3] ?? 32);
const c = resolveConfig({ grid: { nx: N, ny: N, nz: NZ, h: 2.2 / N, hz: (2.2 / N) * Number(process.argv[5] ?? 1) }, geometry: { tube: { radius: 1 } }, fluid: { nu: 1 }, time: { tEnd: 1 } });
const g = gridGeom(c);
const mask = buildMask(g, makeSdf(c));
const H = buildHierarchy(g, mask);
console.log("levels", H.map((l) => l.dims.join("x") + ":" + l.unknowns).join(" "));
const n = g.nx * g.ny * g.nz;
const coef = H[0]!.coef;
const b = new Float32Array(n);
let s = 0, cnt = 0;
for (let i = 0; i < n; i++) if (coef[4 * i + 3]! > 0) { b[i] = Math.sin(i * 0.37) + Math.cos(i * 0.011); s += b[i]!; cnt++; }
for (let i = 0; i < n; i++) if (coef[4 * i + 3]! > 0) b[i]! -= s / cnt;
const xb = createStorageBuffer(device, 4 * n), bb = createStorageBuffer(device, 4 * n);
device.queue.writeBuffer(bb, 0, b);
const mb = createStorageBuffer(device, 4 * n);
device.queue.writeBuffer(mb, 0, mask);
const useMask = process.argv[6] !== "dense";
const P = new PeriodicPoisson(device, H, xb, bb, { tol: 1e-6, maxIter: Number(process.argv[4] ?? 50), preSmooth: 1, coarsestSweeps: 16 }, useMask ? { mask: mb, h: g.h, hz: g.hz } : undefined);
console.log("fine coefficients:", useMask ? "mask" : "dense");
const enc = device.createCommandEncoder();
const pass = enc.beginComputePass();
P.encode(pass);
pass.end();
device.queue.submit([enc.finish()]);
const [x, sc] = await readBuffers(device, [{ buffer: xb, byteLength: 4 * n }, { buffer: P.scalars, byteLength: 4 * SC.COUNT }]);
console.log("sc", Array.from(sc!).map((v) => v.toPrecision(4)).join(" "));
// CPU true residual
const nx = g.nx, ny = g.ny, nz = g.nz;
const at = (i: number, j: number, k: number) => ((i + nx) % nx) + nx * (((j + ny) % ny) + ny * ((k + nz) % nz));
let rr = 0, b2 = 0;
for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
  const ci = at(i, j, k);
  if (coef[4 * ci + 3]! <= 0) continue;
  const off = coef[4 * ci]! * x![at(i - 1, j, k)]! + coef[4 * at(i + 1, j, k)]! * x![at(i + 1, j, k)]! + coef[4 * ci + 1]! * x![at(i, j - 1, k)]! + coef[4 * at(i, j + 1, k) + 1]! * x![at(i, j + 1, k)]! + coef[4 * ci + 2]! * x![at(i, j, k - 1)]! + coef[4 * at(i, j, k + 1) + 2]! * x![at(i, j, k + 1)]!;
  const r = b[ci]! - (coef[4 * ci + 3]! * x![ci]! - off);
  rr += r * r; b2 += b[ci]! ** 2;
}
console.log("true rel residual", Math.sqrt(rr / b2));
// Timing: repeated solves from the converged x (warm), and from scratch with a fixed count.
for (const iters of [0, 10]) {
  const reps = 20;
  P.options.tol = 1e-30;
  const t0 = performance.now();
  for (let r = 0; r < reps; r++) {
    const e = device.createCommandEncoder();
    const ps = e.beginComputePass();
    P.encode(ps, iters);
    ps.end();
    device.queue.submit([e.finish()]);
  }
  const tc = performance.now();
  await device.queue.onSubmittedWorkDone();
  const t1 = performance.now();
  console.log(`iters ${iters}: ${((t1 - t0) / reps).toFixed(2)} ms/solve (CPU encode ${((tc - t0) / reps).toFixed(2)} ms)`);
}
