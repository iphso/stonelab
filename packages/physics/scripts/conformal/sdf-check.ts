// Checks the GPU signed-distance grid (conformal.ts) against closed forms:
// a circular torus (exact SDF) and a Miller D (the tokamak geometry's polygon SDF).
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { ConformalGeometry, millerSurface } from "../../src/neutron/conformal.js";
import { BlanketGeometry, EXAMPLE_BLANKET } from "../../src/neutron/geometry.js";
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice();

// 1. circular torus R0 = 600, a = 150 cm, with a fake 3-D (N = 1) zero column so the 3-D path runs
const torus = { nfp: 3, rc: [[0, 600, 0], [0, 150, 0]], zs: [[0, 0, 0], [0, 150, 0]] };
let t0 = performance.now();
const g = await ConformalGeometry.build(device, torus, {}, { gridCm: 3, phiCm: 8 });
console.log(`torus grid ${g.nr}x${g.nz}x${g.nphi} in ${((performance.now() - t0) / 1000).toFixed(2)} s`);
let worst = 0, worstGrid = 0;
for (let q = 0; q < 200000; q++) {
  const R = g.r0 + Math.random() * (g.rMax - g.r0), Z = (Math.random() * 2 - 1) * g.zMax * 0.98, ph = Math.random() * 6.283;
  const exact = Math.hypot(R - 600, Z) - 150;
  if (Math.abs(exact) > 300) continue;
  const d = g.distance(R * Math.cos(ph), R * Math.sin(ph), Z);
  worst = Math.max(worst, Math.abs(d - exact));
}
// node values themselves (no interpolation)
for (let k = 0; k < g.nphi; k += 7) for (let j = 0; j < g.nz; j += 3) for (let i = 0; i < g.nr; i += 3) {
  const R = g.r0 + i * g.h, Z = g.z0 + j * g.h, exact = Math.hypot(R - 600, Z) - 150;
  if (Math.abs(exact) > 300 || Math.hypot(R - 600, Z) < 1) continue;
  worstGrid = Math.max(worstGrid, Math.abs(g.sdf[k * g.nr * g.nz + j * g.nr + i]! - exact));
}
console.log(`torus: max |d - exact| interpolated ${worst.toFixed(3)} cm, at nodes ${worstGrid.toFixed(4)} cm`);
const V = g.volumes(), A = 4 * Math.PI ** 2 * 600;
const shell = (r0: number, r1: number) => 2 * Math.PI ** 2 * 600 * (r1 ** 2 - r0 ** 2) * 1e-6;
const e = [0, ...g.edges];
["fw", "vv_in", "channel", "be", "vv_out", "blanket"].forEach((n, i) => {
  const ex = shell(150 + e[i]!, 150 + e[i + 1]!);
  console.log(`  V ${n}: ${V[n]!.toFixed(3)} m3 vs ${ex.toFixed(3)} (${((V[n]! / ex - 1) * 100).toFixed(2)}%)`);
});
console.log(`  wall area ${g.wallArea().toFixed(2)} vs ${(A * 150 * 1e-4).toFixed(2)} m2`);

// 2. Miller D (the example build) vs the tokamak geometry's polygon SDF
const p = EXAMPLE_BLANKET;
const m = await ConformalGeometry.build(device, millerSurface(p.R0, p.a, p.kappa, p.delta), {}, { gridCm: 1 });
const b = new BlanketGeometry({}, 1);
let wm = 0;
for (let q = 0; q < 100000; q++) {
  const R = 200 + Math.random() * 260, Z = (Math.random() * 2 - 1) * 260;
  const d1 = m.distance(R, 0, Z), d2 = b.distance(R, Z);
  if (Math.abs(d2) < 60) wm = Math.max(wm, Math.abs(d1 - d2));
}
console.log(`Miller: max |conformal - polygon| within 60 cm of the wall ${wm.toFixed(3)} cm`);
device.destroy();
