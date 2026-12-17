// A ConStellaration boundary (nfp = 5) scaled to an 8 m reactor with the example
// conformal build (CONFORMAL_DEFAULTS): grid SDF vs a brute-force CPU distance, then GPU transport.
//   npx vite-node scripts/conformal/stellarator.ts [boundary.json] [R0 m]
import { readFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { ConformalGeometry, evalSurface, evaluateConformal, parseNeutpack, type NeutpackManifest } from "../../src/neutron/index.js";
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice();
const f = process.argv[2] ?? (process.env.STONELAB_DATA ? `${process.env.STONELAB_DATA}/output/vmec_jax_bench_boundary.json` : "");
if (!f) throw new Error("pass a boundary json, or set STONELAB_DATA to the data root holding output/vmec_jax_bench_boundary.json");
const R0 = Number(process.argv[3] ?? 8);
const b = JSON.parse(readFileSync(f, "utf8"));
const surf = { rc: b.r_cos as number[][], zs: b.z_sin as number[][], nfp: b.n_field_periods as number };
let t0 = performance.now();
const g = await ConformalGeometry.build(device, surf, {}, { majorRadiusM: R0, gridCm: Number(process.env.GRID ?? 3), phiCm: Number(process.env.PHI ?? 8) });
console.log(`grid ${g.nr}x${g.nz}x${g.nphi} = ${(g.sdf.length / 1e6).toFixed(1)}M in ${((performance.now() - t0) / 1000).toFixed(2)} s; R ${g.surfRmin.toFixed(0)}-${g.surfRmax.toFixed(0)} cm, |Z| <= ${g.surfZmax.toFixed(0)}`);
// brute force: dense surface samples over the whole torus, nearest + local refinement
const s = g.surface, nt = 360, np = 360 * s.nfp;
const P = new Float64Array(nt * np * 3);
for (let i = 0; i < nt; i++) for (let j = 0; j < np; j++) {
  const th = (2 * Math.PI * i) / nt, ph = (2 * Math.PI * j) / np, q = evalSurface(s, th, ph), o = 3 * (i * np + j);
  P[o] = q.R * Math.cos(ph); P[o + 1] = q.R * Math.sin(ph); P[o + 2] = q.Z;
}
let worst = 0, n = 0, signErr = 0;
const errs: number[] = [], near: number[] = [];
for (let k = 0; k < 400; k++) {
  // a point near the build: random surface point pushed along a random offset
  const th = Math.random() * 2 * Math.PI, ph = Math.random() * 2 * Math.PI, q = evalSurface(s, th, ph);
  const off = -40 + Math.random() * 250, ang = Math.random() * 2 * Math.PI;
  const Rr = q.R + off * Math.cos(ang) * 0.9, Zr = q.Z + off * Math.sin(ang) * 0.9;
  const x = Rr * Math.cos(ph), y = Rr * Math.sin(ph), z = Zr;
  let best = Infinity, bi = 0;
  for (let m = 0; m < P.length; m += 3) { const d = (P[m]! - x) ** 2 + (P[m + 1]! - y) ** 2 + (P[m + 2]! - z) ** 2; if (d < best) { best = d; bi = m / 3; } }
  // refine: minimise |X(theta, phi) - p| from the best sample by a small pattern search
  let tb = (2 * Math.PI * Math.floor(bi / np)) / nt, pb = (2 * Math.PI * (bi % np)) / np, step = 0.02;
  const dist2 = (th: number, phh: number) => { const q = evalSurface(s, th, phh); return (q.R * Math.cos(phh) - x) ** 2 + (q.R * Math.sin(phh) - y) ** 2 + (q.Z - z) ** 2; };
  let cur = dist2(tb, pb);
  while (step > 1e-7) {
    let moved = false;
    for (const [dt, dp] of [[step, 0], [-step, 0], [0, step], [0, -step]] as const) {
      const v = dist2(tb + dt, pb + dp);
      if (v < cur) { cur = v; tb += dt; pb += dp; moved = true; break; }
    }
    if (!moved) step /= 2;
  }
  const bf = Math.sqrt(cur), gd = g.distance(x, y, z);
  if (Math.abs(gd) < 2) continue;
  if (gd > 0 && gd < 30) near.push(Math.abs(Math.abs(gd) - bf));
  if (Math.abs(Math.abs(gd) - bf) > 0) { errs.push(Math.abs(Math.abs(gd) - bf)); worst = Math.max(worst, Math.abs(Math.abs(gd) - bf)); }
  n++;
}
errs.sort((a, c) => a - c);
near.sort((a, c) => a - c);
console.log(`0-30 cm outside the wall (${near.length} points): median ${near[near.length >> 1]!.toFixed(4)} cm, max ${near[near.length - 1]!.toFixed(4)} cm`);
console.log(`|grid| vs brute force over ${n} points: median ${errs[errs.length >> 1]!.toFixed(3)} cm, p95 ${errs[Math.floor(errs.length * 0.95)]!.toFixed(3)}, max ${worst.toFixed(3)} cm`);
const V = g.volumes();
console.log("volumes m3", Object.fromEntries(Object.entries(V).map(([k, v]) => [k, +v.toFixed(2)])), "wall", g.wallArea().toFixed(0), "m2");
if (!process.env.STONELAB_DATA) throw new Error("set STONELAB_DATA to the data root holding neutpack/VITAMIN-J-175_hist64");
const dir = `${process.env.STONELAB_DATA}/neutpack/VITAMIN-J-175_hist64`;
const man = JSON.parse(readFileSync(`${dir}/manifest.json`, "utf8")) as NeutpackManifest;
const bin = readFileSync(`${dir}/data.bin`);
const pack = parseNeutpack(man, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
t0 = performance.now();
const m = await evaluateConformal(device, pack, g, { fusionPowerMW: 2000 }, 2_000_000);
console.log(`TBR ${m.tbr.toFixed(4)} +- ${m.tbrErr.toFixed(4)}, M ${m.energyMultiplication.toFixed(3)}, wall load ${m.wallLoadMWm2.toFixed(2)} MW/m2, TF ${m.tfFluencePerFpy.toExponential(2)}/FPY, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
device.destroy();
