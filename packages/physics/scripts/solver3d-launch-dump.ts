// Dumps the parcels a config injects in one gas step (launch states), for comparing the injection
// with spray_cfd._spawn: npx vite-node scripts/solver3d-launch-dump.ts -- <config.json> [steps]
import { readFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { Solver3D } from "../src/solver3d/solver.js";

const args = process.argv.slice(2).filter((a) => a !== "--");
const cfg = JSON.parse(readFileSync(args[0]!, "utf8"));
const steps = Number(args[1] ?? 50);
await selectNvidiaGpu(1);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"] });
const s = new Solver3D(device, cfg);
const dt = 1.5e-3;
s.parcels!.inject(steps, dt);
const p = await s.parcels!.readParcels();
const rows: number[][] = [];
for (let k = 0; k < s.parcels!.capacity; k++) {
  if (p.pos[4 * k + 3] !== 1) continue;
  rows.push([p.pos[4 * k]!, p.pos[4 * k + 1]!, p.pos[4 * k + 2]!, p.vel[4 * k]!, p.vel[4 * k + 1]!, p.vel[4 * k + 2]!, p.prop[4 * k]!, p.prop[4 * k + 3]!, p.aux[4 * k + 1]!]);
}
const n = rows.length;
const sp = rows.map((r) => Math.hypot(r[3]!, r[4]!, r[5]!));
const cosz = rows.map((r, i) => r[5]! / sp[i]!);
const hist = new Array(20).fill(0);
for (const c of cosz) hist[Math.min(19, Math.max(0, Math.floor(((c + 1) / 0.2) * 20)))]++;
const cls = [...new Set(rows.map((r) => r[8]!))].sort();
const flow = cls.map((c) => rows.filter((r) => r[8] === c).reduce((t, r) => t + r[7]! * 998 * (4 / 3) * Math.PI * r[6]! ** 3, 0) / (steps * dt));
console.log(JSON.stringify({ n, d_classes: cls.map((c) => 2 * rows.find((r) => r[8] === c)![6]!), flow_by_class: flow, vz_over_v0_hist: hist,
  vh_mean: rows.reduce((t, r) => t + Math.hypot(r[3]!, r[4]!), 0) / n, vz_mean: rows.reduce((t, r) => t + r[5]!, 0) / n, speed: sp.reduce((a, b) => a + b, 0) / n,
  z0: rows[0]![2], r0: Math.hypot(rows[0]![0]!, rows[0]![1]!) }));
process.exit(0);
