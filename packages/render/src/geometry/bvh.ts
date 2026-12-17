// Bounding volume hierarchy over a triangle mesh: binned SAH (Wald 2007), built on the CPU.
//
// Flat layout, 8 words per node, ready to upload as a storage buffer:
//   f32 lo.x lo.y lo.z, u32 a, f32 hi.x hi.y hi.z, u32 count
//   count = 0: interior, children are nodes a and a + 1
//   count > 0: leaf, triangles order[a .. a + count)
// Node 0 is the root. `order` maps BVH triangle slots to the mesh's triangle indices.
import type { Mesh } from "./mesh.js";

export interface Bvh {
  nodes: ArrayBuffer; // 32 bytes per node
  nodeCount: number;
  order: Uint32Array;
}

const BINS = 16;
const LEAF = 4;

export function buildBvh(m: Mesh): Bvh {
  const nt = m.indices.length / 3;
  const P = m.positions;
  const I = m.indices;
  // per-triangle bounds and centroids
  const lo = new Float32Array(nt * 3);
  const hi = new Float32Array(nt * 3);
  const cen = new Float32Array(nt * 3);
  for (let t = 0; t < nt; t++) {
    for (let k = 0; k < 3; k++) {
      const a = P[3 * I[3 * t]! + k]!, b = P[3 * I[3 * t + 1]! + k]!, c = P[3 * I[3 * t + 2]! + k]!;
      lo[3 * t + k] = Math.min(a, b, c);
      hi[3 * t + k] = Math.max(a, b, c);
      cen[3 * t + k] = (a + b + c) / 3;
    }
  }
  const order = new Uint32Array(nt);
  for (let t = 0; t < nt; t++) order[t] = t;
  const maxNodes = Math.max(1, 2 * nt);
  const f = new Float32Array(maxNodes * 8);
  const u = new Uint32Array(f.buffer);
  let used = 1;

  const binLo = new Float32Array(BINS * 3);
  const binHi = new Float32Array(BINS * 3);
  const binN = new Uint32Array(BINS);
  const area = (x0: number, y0: number, z0: number, x1: number, y1: number, z1: number) => {
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    return dx < 0 ? 0 : dx * dy + dy * dz + dz * dx;
  };

  const stack: [number, number, number][] = [[0, 0, nt]];
  while (stack.length) {
    const [node, first, count] = stack.pop()!;
    // node bounds and centroid bounds
    let bx0 = Infinity, by0 = Infinity, bz0 = Infinity, bx1 = -Infinity, by1 = -Infinity, bz1 = -Infinity;
    let cx0 = Infinity, cy0 = Infinity, cz0 = Infinity, cx1 = -Infinity, cy1 = -Infinity, cz1 = -Infinity;
    for (let s = first; s < first + count; s++) {
      const t = order[s]!;
      bx0 = Math.min(bx0, lo[3 * t]!); by0 = Math.min(by0, lo[3 * t + 1]!); bz0 = Math.min(bz0, lo[3 * t + 2]!);
      bx1 = Math.max(bx1, hi[3 * t]!); by1 = Math.max(by1, hi[3 * t + 1]!); bz1 = Math.max(bz1, hi[3 * t + 2]!);
      cx0 = Math.min(cx0, cen[3 * t]!); cy0 = Math.min(cy0, cen[3 * t + 1]!); cz0 = Math.min(cz0, cen[3 * t + 2]!);
      cx1 = Math.max(cx1, cen[3 * t]!); cy1 = Math.max(cy1, cen[3 * t + 1]!); cz1 = Math.max(cz1, cen[3 * t + 2]!);
    }
    f[8 * node] = bx0; f[8 * node + 1] = by0; f[8 * node + 2] = bz0;
    f[8 * node + 4] = bx1; f[8 * node + 5] = by1; f[8 * node + 6] = bz1;
    const leaf = () => { u[8 * node + 3] = first; u[8 * node + 7] = count; };
    if (count <= LEAF) { leaf(); continue; }

    // binned SAH over the three axes
    const cl = [cx0, cy0, cz0], ch = [cx1, cy1, cz1];
    let bestCost = Infinity, bestAxis = -1, bestSplit = 0;
    for (let ax = 0; ax < 3; ax++) {
      const ext = ch[ax]! - cl[ax]!;
      if (ext <= 1e-9) continue;
      binLo.fill(Infinity); binHi.fill(-Infinity); binN.fill(0);
      const k = BINS / ext;
      for (let s = first; s < first + count; s++) {
        const t = order[s]!;
        const b = Math.min(BINS - 1, Math.floor((cen[3 * t + ax]! - cl[ax]!) * k));
        binN[b]!++;
        for (let q = 0; q < 3; q++) {
          binLo[3 * b + q] = Math.min(binLo[3 * b + q]!, lo[3 * t + q]!);
          binHi[3 * b + q] = Math.max(binHi[3 * b + q]!, hi[3 * t + q]!);
        }
      }
      // sweep from the left and from the right
      const leftA = new Float64Array(BINS), leftN = new Uint32Array(BINS);
      let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity, n = 0;
      for (let b = 0; b < BINS - 1; b++) {
        n += binN[b]!;
        x0 = Math.min(x0, binLo[3 * b]!); y0 = Math.min(y0, binLo[3 * b + 1]!); z0 = Math.min(z0, binLo[3 * b + 2]!);
        x1 = Math.max(x1, binHi[3 * b]!); y1 = Math.max(y1, binHi[3 * b + 1]!); z1 = Math.max(z1, binHi[3 * b + 2]!);
        leftA[b] = n ? area(x0, y0, z0, x1, y1, z1) : 0;
        leftN[b] = n;
      }
      x0 = y0 = z0 = Infinity; x1 = y1 = z1 = -Infinity; n = 0;
      for (let b = BINS - 1; b > 0; b--) {
        n += binN[b]!;
        x0 = Math.min(x0, binLo[3 * b]!); y0 = Math.min(y0, binLo[3 * b + 1]!); z0 = Math.min(z0, binLo[3 * b + 2]!);
        x1 = Math.max(x1, binHi[3 * b]!); y1 = Math.max(y1, binHi[3 * b + 1]!); z1 = Math.max(z1, binHi[3 * b + 2]!);
        const nl = leftN[b - 1]!;
        if (!nl || !n) continue;
        const cost = leftA[b - 1]! * nl + (n ? area(x0, y0, z0, x1, y1, z1) : 0) * n;
        if (cost < bestCost) { bestCost = cost; bestAxis = ax; bestSplit = b; }
      }
    }
    const parentCost = area(bx0, by0, bz0, bx1, by1, bz1) * count;
    if (bestAxis < 0 || (bestCost >= parentCost && count <= 2 * LEAF)) {
      if (bestAxis < 0 && count > LEAF) {
        // all centroids coincide: split the list in half
        bestAxis = 0;
        bestSplit = -1;
      } else { leaf(); continue; }
    }
    let mid: number;
    if (bestSplit < 0) mid = first + (count >> 1);
    else {
      const k = BINS / (ch[bestAxis]! - cl[bestAxis]!);
      let i = first, j = first + count - 1;
      while (i <= j) {
        const t = order[i]!;
        const b = Math.min(BINS - 1, Math.floor((cen[3 * t + bestAxis]! - cl[bestAxis]!) * k));
        if (b < bestSplit) i++;
        else { order[i] = order[j]!; order[j] = t; j--; }
      }
      mid = i;
      if (mid === first || mid === first + count) mid = first + (count >> 1);
    }
    const left = used;
    used += 2;
    u[8 * node + 3] = left;
    u[8 * node + 7] = 0;
    stack.push([left + 1, mid, first + count - mid], [left, first, mid - first]);
  }
  return { nodes: f.buffer.slice(0, used * 32), nodeCount: used, order };
}

/** Closest hit of a ray against the mesh through its BVH (CPU; for baking and tests).
 * Returns the distance and triangle index, or t = Infinity. */
export function intersect(m: Mesh, bvh: Bvh, o: number[], d: number[], tMax = Infinity): { t: number; tri: number } {
  const f = new Float32Array(bvh.nodes);
  const u = new Uint32Array(bvh.nodes);
  const P = m.positions, I = m.indices;
  const inv = [1 / d[0]!, 1 / d[1]!, 1 / d[2]!];
  let best = tMax, tri = -1;
  const stack = [0];
  while (stack.length) {
    const n = stack.pop()!;
    let tn = 0, tf = best;
    for (let k = 0; k < 3; k++) {
      const a = (f[8 * n + k]! - o[k]!) * inv[k]!, b = (f[8 * n + 4 + k]! - o[k]!) * inv[k]!;
      tn = Math.max(tn, Math.min(a, b));
      tf = Math.min(tf, Math.max(a, b));
    }
    if (tn > tf) continue;
    const cnt = u[8 * n + 7]!, a = u[8 * n + 3]!;
    if (cnt === 0) { stack.push(a, a + 1); continue; }
    for (let s = a; s < a + cnt; s++) {
      const t = bvh.order[s]!;
      const i0 = 3 * I[3 * t]!, i1 = 3 * I[3 * t + 1]!, i2 = 3 * I[3 * t + 2]!;
      const e1x = P[i1]! - P[i0]!, e1y = P[i1 + 1]! - P[i0 + 1]!, e1z = P[i1 + 2]! - P[i0 + 2]!;
      const e2x = P[i2]! - P[i0]!, e2y = P[i2 + 1]! - P[i0 + 1]!, e2z = P[i2 + 2]! - P[i0 + 2]!;
      const px = d[1]! * e2z - d[2]! * e2y, py = d[2]! * e2x - d[0]! * e2z, pz = d[0]! * e2y - d[1]! * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (Math.abs(det) < 1e-12) continue;
      const id = 1 / det;
      const sx = o[0]! - P[i0]!, sy = o[1]! - P[i0 + 1]!, sz = o[2]! - P[i0 + 2]!;
      const bu = (sx * px + sy * py + sz * pz) * id;
      if (bu < 0 || bu > 1) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const bv = (d[0]! * qx + d[1]! * qy + d[2]! * qz) * id;
      if (bv < 0 || bu + bv > 1) continue;
      const tt = (e2x * qx + e2y * qy + e2z * qz) * id;
      if (tt > 1e-5 && tt < best) { best = tt; tri = t; }
    }
  }
  return { t: tri < 0 ? Infinity : best, tri };
}

/** Bake the per-vertex `cavity` mask in place: the fraction of `rays` cosine-weighted hemisphere rays
 * from each vertex that hit the mesh within `radius` (m). 1 deep in a crease, 0 in the open. */
export function bakeCavity(m: Mesh, bvh: Bvh, radius = 0.15, rays = 24, seed = 1): void {
  let s = seed >>> 0 || 1;
  const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  const nv = m.positions.length / 3;
  for (let v = 0; v < nv; v++) {
    const n = [m.normals[3 * v]!, m.normals[3 * v + 1]!, m.normals[3 * v + 2]!];
    const o = [m.positions[3 * v]! + n[0]! * 2e-3, m.positions[3 * v + 1]! + n[1]! * 2e-3, m.positions[3 * v + 2]! + n[2]! * 2e-3];
    const a = Math.abs(n[0]!) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    let tx = [n[1]! * a[2]! - n[2]! * a[1]!, n[2]! * a[0]! - n[0]! * a[2]!, n[0]! * a[1]! - n[1]! * a[0]!];
    const tl = Math.hypot(tx[0]!, tx[1]!, tx[2]!);
    tx = tx.map((x) => x / tl);
    const tz = [n[1]! * tx[2]! - n[2]! * tx[1]!, n[2]! * tx[0]! - n[0]! * tx[2]!, n[0]! * tx[1]! - n[1]! * tx[0]!];
    let hit = 0;
    for (let r = 0; r < rays; r++) {
      const u1 = (r + rnd()) / rays, u2 = rnd();
      const rr = Math.sqrt(u1), ph = 2 * Math.PI * u2;
      const x = rr * Math.cos(ph), z = rr * Math.sin(ph), y = Math.sqrt(Math.max(0, 1 - u1));
      const d = [tx[0]! * x + n[0]! * y + tz[0]! * z, tx[1]! * x + n[1]! * y + tz[1]! * z, tx[2]! * x + n[2]! * y + tz[2]! * z];
      if (intersect(m, bvh, o, d, radius).tri >= 0) hit++;
    }
    m.cavity[v] = hit / rays;
  }
}
