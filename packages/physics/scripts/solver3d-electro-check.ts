// Electrostatics gate (docs/solver3d.md, "EHD as built"): Solver3D electrostatics with Dirichlet electrodes.
//   vite-node scripts/solver3d-electro-check.ts -- coax <N> [gpu]
//       rod (a) in a grounded tube (R), periodic z: phi vs V ln(R/r)/ln(R/a), charge vs 2 pi eps0 V/ln(R/a)
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { createStorageBuffer, readBuffers, requestComputeDevice } from "webgpu-compute-kit";
import { buildElectrostatics, electrodeCharges, electroRhs, EPS0, rodElectrode, tubeElectrode, type ElectroSystem } from "../src/solver3d/electrostatics.js";
import type { GridGeom } from "../src/solver3d/geometry.js";
import { PeriodicPoisson, SC } from "../src/solver3d/poisson.js";

const [mode = "coax", a1, a2] = process.argv.slice(2);
const gpuArg = a2;
await selectNvidiaGpu(gpuArg ?? "1");
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => console.log("ERR", e.message) });


async function solve(sys: ElectroSystem, tol = 1e-6, maxIter = 400): Promise<{ phi: Float32Array; iters: number; conv: number; ms: number }> {
  const { nx, ny, nz } = sys.geom;
  const n = nx * ny * nz;
  const xb = createStorageBuffer(device, 4 * n), bb = createStorageBuffer(device, 4 * n);
  device.queue.writeBuffer(bb, 0, electroRhs(sys) as Float32Array<ArrayBuffer>);
  const P = new PeriodicPoisson(device, sys.hierarchy, xb, bb, { tol, maxIter, preSmooth: 2, coarsestSweeps: 64 });
  const t0 = performance.now();
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  P.encode(pass);
  pass.end();
  device.queue.submit([enc.finish()]);
  const [x, sc] = await readBuffers(device, [{ buffer: xb, byteLength: 4 * n }, { buffer: P.scalars, byteLength: 4 * SC.COUNT }]);
  const ms = performance.now() - t0;
  P.destroy();
  xb.destroy();
  bb.destroy();
  return { phi: x!, iters: sc![SC.ITER]!, conv: sc![SC.CONV]!, ms };
}

if (mode === "coax") {
  const N = Number(a1 ?? 128);
  const R = 0.1425, a = 0.02, V = 1;
  const h = (2 * R) / (N - 6);
  const g: GridGeom = { nx: N, ny: N, nz: 8, h, hz: h, origin: [-0.5 * N * h, -0.5 * N * h, 0] };
  const t0 = performance.now();
  const sys = buildElectrostatics(g, [rodElectrode(a, V), tubeElectrode(R, 0)]);
  const tb = performance.now() - t0;
  const { phi, iters, conv, ms } = await solve(sys);
  let maxErr = 0, l2 = 0, cnt = 0;
  for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
    const c = i + g.nx * (j + g.ny * k);
    if (!sys.gas[c]) continue;
    const r = Math.hypot(g.origin[0] + (i + 0.5) * h, g.origin[1] + (j + 0.5) * h);
    const e = Math.abs(phi[c]! - (V * Math.log(R / r)) / Math.log(R / a));
    maxErr = Math.max(maxErr, e);
    l2 += e * e;
    cnt++;
  }
  const Lz = g.nz * g.hz;
  const qExact = (2 * Math.PI * EPS0 * V * Lz) / Math.log(R / a);
  const [qRod, qTube] = electrodeCharges(sys, phi);
  console.log(JSON.stringify({
    mode, N, h_mm: h * 1e3, cellsAcrossRod: (2 * a) / h, levels: sys.hierarchy.map((l) => l.dims.join("x")), cuts: sys.cuts.count,
    iters, converged: conv > 0, buildMs: Math.round(tb), solveMs: Math.round(ms),
    phiMaxErrOverV: maxErr / V, phiRmsErrOverV: Math.sqrt(l2 / cnt) / V,
    qRodOverExact: qRod! / qExact - 1, qTubeOverExact: -qTube! / qExact - 1,
  }));
} else {
  throw new Error(`unknown mode ${mode} (coax)`);
}
process.exit(0);
