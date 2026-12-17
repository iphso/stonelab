// Quick CPU preview of a procedural mesh: builds the container, its BVH and cavity bake, prints
// stats, writes an OBJ and a raycast preview (normals and masks) as PPM for a look without the GPU.
//   vite-node scripts/container-preview.ts -- <outdir> [seed] [20|40]
import { writeFileSync } from "node:fs";
import { shippingContainer, buildBvh, bakeCavity, intersect, toObj, bounds, CONTAINER_MATERIALS } from "../src/geometry/index.js";

const out = process.argv[2] ?? ".";
const seed = Number(process.argv[3] ?? 1);
const len = Number(process.argv[4] ?? 20) as 20 | 40;
let t = performance.now();
const m = shippingContainer({ seed, length: len });
const nt = m.indices.length / 3;
console.log(`container ${len} ft seed ${seed}: ${m.positions.length / 3} vertices, ${nt} triangles, ${(performance.now() - t).toFixed(0)} ms`);
const bb = bounds(m);
console.log(`bounds ${bb.lo.map((v) => v.toFixed(3))} .. ${bb.hi.map((v) => v.toFixed(3))}`);
const counts = new Map<number, number>();
for (const k of m.materials) counts.set(k, (counts.get(k) ?? 0) + 1);
console.log([...counts].map(([k, v]) => `${CONTAINER_MATERIALS[k]} ${v}`).join(", "));
t = performance.now();
const bvh = buildBvh(m);
console.log(`bvh ${bvh.nodeCount} nodes, ${(performance.now() - t).toFixed(0)} ms`);
t = performance.now();
bakeCavity(m, bvh, 0.12, 16);
console.log(`cavity bake ${(performance.now() - t).toFixed(0)} ms`);
writeFileSync(`${out}/container.obj`, toObj(m, [...CONTAINER_MATERIALS]));

// views: three-quarter from the door end, and a close-up of the door hardware
const views: { name: string; eye: number[]; at: number[]; fov: number }[] = [
  { name: "three-quarter", eye: [7.5, 2.2, 5.5], at: [0, 1.2, 0], fov: 45 },
  { name: "doors", eye: [4.6, 1.5, 1.2], at: [3.03, 1.15, 0.3], fov: 40 },
  { name: "corner", eye: [3.6, 2.9, 1.8], at: [3.0, 2.5, 1.15], fov: 35 },
  { name: "side", eye: [1.6, 1.7, 4.5], at: [1.8, 2.0, 1.2], fov: 40 },
  { name: "side-far", eye: [-1.6, 1.7, -4.5], at: [-1.8, 2.0, -1.2], fov: 40 },
];
const W = 960, H = 540;
const sun = [0.5, 0.7, 0.35];
{ const l = Math.hypot(sun[0]!, sun[1]!, sun[2]!); sun.forEach((v, i) => (sun[i] = v / l)); }
const tint = [[0.55, 0.12, 0.08], [0.5, 0.11, 0.07], [0.45, 0.45, 0.42], [0.6, 0.6, 0.6], [0.05, 0.05, 0.05], [0.12, 0.1, 0.08], [0.75, 0.75, 0.7], [0.85, 0.85, 0.82]];
for (const v of views) {
  const img = Buffer.alloc(W * H * 3);
  const f = [v.at[0]! - v.eye[0]!, v.at[1]! - v.eye[1]!, v.at[2]! - v.eye[2]!];
  const fl = Math.hypot(f[0]!, f[1]!, f[2]!); f.forEach((x, i) => (f[i] = x / fl));
  const r = [-f[2]!, 0, f[0]!]; const rl = Math.hypot(r[0]!, r[2]!); r[0]! /= 1; r[0] = r[0]! / rl; r[2] = r[2]! / rl;
  const u = [r[1]! * f[2]! - r[2]! * f[1]!, r[2]! * f[0]! - r[0]! * f[2]!, r[0]! * f[1]! - r[1]! * f[0]!];
  const k = Math.tan((v.fov * Math.PI) / 360);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const sx = ((x + 0.5) / W * 2 - 1) * k * (W / H), sy = (1 - (y + 0.5) / H * 2) * k;
    const d = [f[0]! + r[0]! * sx + u[0]! * sy, f[1]! + r[1]! * sx + u[1]! * sy, f[2]! + r[2]! * sx + u[2]! * sy];
    const dl = Math.hypot(d[0]!, d[1]!, d[2]!); d.forEach((q, i) => (d[i] = q / dl));
    const h = intersect(m, bvh, v.eye, d);
    let c = [0.55, 0.62, 0.7];
    if (d[1]! < 0) { const tg = -v.eye[1]! / d[1]!; if (tg < h.t) c = [0.3, 0.29, 0.27]; }
    if (h.tri >= 0) {
      const i0 = m.indices[3 * h.tri]!, i1 = m.indices[3 * h.tri + 1]!, i2 = m.indices[3 * h.tri + 2]!;
      const n = [0, 1, 2].map((q) => m.normals[3 * i0 + q]! + m.normals[3 * i1 + q]! + m.normals[3 * i2 + q]!);
      const nl = Math.hypot(n[0]!, n[1]!, n[2]!); n.forEach((q, i) => (n[i] = q / nl));
      if (n[0]! * d[0]! + n[1]! * d[1]! + n[2]! * d[2]! > 0) n.forEach((q, i) => (n[i] = -q));
      const p = [v.eye[0]! + d[0]! * h.t, v.eye[1]! + d[1]! * h.t, v.eye[2]! + d[2]! * h.t];
      const ndl = Math.max(0, n[0]! * sun[0]! + n[1]! * sun[1]! + n[2]! * sun[2]!);
      const sh = ndl > 0 && intersect(m, bvh, [p[0]! + n[0]! * 1e-3, p[1]! + n[1]! * 1e-3, p[2]! + n[2]! * 1e-3], sun).tri >= 0 ? 0 : 1;
      const cav = (m.cavity[i0]! + m.cavity[i1]! + m.cavity[i2]!) / 3;
      const wear = (m.wear[i0]! + m.wear[i1]! + m.wear[i2]!) / 3;
      const base = tint[m.materials[h.tri]!] ?? [1, 0, 1];
      c = base.map((b, i) => {
        const a = b * (1 - 0.6 * cav) + wear * 0.25;
        return a * (0.25 + 1.6 * ndl * sh) + (i === 2 ? 0.02 : 0);
      });
    }
    for (let q = 0; q < 3; q++) img[3 * (y * W + x) + q] = Math.max(0, Math.min(255, Math.round(255 * Math.pow(Math.max(c[q]!, 0), 1 / 2.2))));
  }
  writeFileSync(`${out}/${v.name}.ppm`, Buffer.concat([Buffer.from(`P6\n${W} ${H}\n255\n`), img]));
  console.log(`wrote ${v.name}`);
}
