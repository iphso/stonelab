// npm run memory [-- dambreak@80] [--gpu=auto]  (ALL=1 lists every buffer)
//
// GPU memory of a scene's solver and renderer, from every createBuffer/createTexture size
// summed by label, split into per grid cell, per particle slot and per surface voxel (by which
// count a buffer's size divides evenly -- approximate where counts coincide). The basis of
// main.ts's memory estimate (MEMORY_PER_CELL ...).
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { createSimulation } from "@stonelab/physics/liquid/setup";
import type { SceneKey } from "@stonelab/physics/liquid/scene";
import { nodeDevice } from "./common.js";
const device = await nodeDevice();
const sizes = new Map<string, number>();
const realBuf = device.createBuffer.bind(device);
device.createBuffer = (d: GPUBufferDescriptor) => { const k = (d.label ?? "?").replace(/[0-9]+/g, "#"); sizes.set(k, (sizes.get(k) ?? 0) + d.size); return realBuf(d); };
const realTex = device.createTexture.bind(device);
device.createTexture = (d: GPUTextureDescriptor) => {
  const s = d.size as number[]; const bpp = String(d.format).includes("rgba16") ? 8 : String(d.format).includes("rg16") || String(d.format).includes("32") || String(d.format).includes("8unorm") ? 4 : 4;
  const k = "tex " + (d.label ?? "?"); sizes.set(k, (sizes.get(k) ?? 0) + s[0]! * (s[1] ?? 1) * (s[2] ?? 1) * bpp); return realTex(d);
};
const [scene, res] = (process.argv.slice(2).find((a) => !a.startsWith("--")) ?? "dambreak@80").split("@");
const { solver } = createSimulation(device, scene as SceneKey, { res: res ? Number(res) : undefined, seed: 1 });
const r = new LiquidRenderer(device, "rgba8unorm", solver, solver.scene.glass);
await r.ready;
const g = solver.grid;
const total = [...sizes.values()].reduce((a, b) => a + b, 0);
console.log(`${scene}@${res}: ${g.nx}x${g.ny}x${g.nz} = ${g.numCells} cells, capacity ${solver.capacity} particles; total ${(total / 1e6).toFixed(0)} MB = ${(total / g.numCells).toFixed(0)} B/cell`);
const voxels = r.renderDims[0] * r.renderDims[1] * r.renderDims[2];
const cls = { cell: 0, particle: 0, voxel: 0, other: 0 } as Record<string, number>;
for (const [k, v] of [...sizes].sort((a, b) => b[1] - a[1])) {
  const per = (n: number) => v / n;
  const kind = Math.abs(per(solver.capacity) - Math.round(per(solver.capacity))) < 0.05 && per(solver.capacity) >= 1 && v > 1e6 ? "particle" : Math.abs(per(voxels) - Math.round(per(voxels))) < 0.05 && v > 1e6 ? "voxel" : v > 1e6 ? "cell" : "other";
  cls[kind] = (cls[kind] ?? 0) + v;
  if (process.env.ALL) console.log(`  ${(v / 1e6).toFixed(1).padStart(7)} MB  ${kind.padEnd(8)} ${(v / solver.capacity).toFixed(2).padStart(6)} B/slot ${(v / g.numCells).toFixed(2).padStart(6)} B/cell  ${k}`);
}
console.log(`  per cell ${(cls.cell! / g.numCells).toFixed(1)} B, per particle slot ${(cls.particle! / solver.capacity).toFixed(1)} B, per voxel ${(cls.voxel! / voxels).toFixed(1)} B, other ${(cls.other! / 1e6).toFixed(1)} MB`);
process.exit(0);
