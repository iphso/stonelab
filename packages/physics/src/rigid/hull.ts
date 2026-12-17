// Convex-hull bodies: a point cloud (mesh vertices, a field's zero set) hulled by the collision
// module (wasm-compute-kit/collide's quickhull), measured exactly (volume, centre of mass and the
// inertia tensor by tetrahedra), put on its principal axes. Against other analytic shapes and the
// analytic static world it takes collide's manifolds; against fields (terrain, placed rocks) it has
// an exact signed distance (closest point outside, the largest plane distance inside) and surface
// samples on its vertices, edges and faces, so the sample-sphere path works both ways.
//
// Like fieldProps / shapeFromProps: hullProps* measure (plain numbers: a worker can, posting the
// result back) and shapeFromHull assembles at any scale.
import { CollisionWorld, loadCollideSync } from "wasm-compute-kit/collide";
import { eigenSym3, type FieldFrame, type Shape } from "./shapes";

/** What hullProps measures: plain numbers and typed arrays (structured-clone friendly). */
export interface HullProps {
  volume: number;
  /** Principal inertia per unit density (kg m^2 per kg/m^3). */
  inertia: [number, number, number];
  /** Body frame: source point = R b + com (R row-major, columns the principal axes). */
  com: [number, number, number];
  R: Float64Array;
  /** Hull vertices (body frame, xyz). */
  points: Float64Array;
  /** Outward face planes in the body frame (nx ny nz d: n . x = d on the face). */
  planes: Float64Array;
  /** Face f's vertex loop: indices[offsets[f] .. offsets[f + 1]], counter-clockwise from outside. */
  offsets: Uint32Array;
  indices: Uint32Array;
  /** Surface samples (x, y, z, 0), body frame: every vertex first, then edges and faces. */
  samples: Float64Array;
  radius: number;
  feature: number;
}

export interface HullOptions {
  /** Surface samples kept for contacts with fields (default 64; never fewer than the vertices, up to 256). */
  samples?: number;
  /** Most hull vertices kept (farthest-point subset, re-hulled; default 64): bounds the narrow phase's and the sdf's cost. */
  maxVertices?: number;
}

let measurer: CollisionWorld | null = null;
function world(): CollisionWorld { return (measurer ??= new CollisionWorld(loadCollideSync())); }

/** Farthest-point order over points (xyz), from `start`; returns the first `keep` indices. */
function farthest(p: ArrayLike<number>, keep: number, start: number, seeded: number[] = []): number[] {
  const m = p.length / 3, best = new Float64Array(m).fill(Infinity), out: number[] = [];
  const take = (i: number) => {
    out.push(i);
    const x = p[i * 3]!, y = p[i * 3 + 1]!, z = p[i * 3 + 2]!;
    for (let j = 0; j < m; j++) {
      const d = (p[j * 3]! - x) ** 2 + (p[j * 3 + 1]! - y) ** 2 + (p[j * 3 + 2]! - z) ** 2;
      if (d < best[j]!) best[j] = d;
    }
  };
  for (const i of seeded) take(i);
  if (!seeded.length && m) take(start);
  while (out.length < Math.min(keep, m)) {
    let far = -1, fi = 0;
    for (let j = 0; j < m; j++) if (best[j]! > far) { far = best[j]!; fi = j; }
    if (far <= 0) break;
    take(fi);
  }
  return out;
}

/** Hull a point cloud (xyz, any frame: mesh vertices, scan points) and measure it. Throws if the points span no volume. */
export function hullProps(points: ArrayLike<number>, o: HullOptions = {}): HullProps {
  const w = world();
  let sid = w.convex(points), d = w.convexData(sid)!;
  w.freeShape(sid);
  const maxV = o.maxVertices ?? 64;
  if (d.points.length / 3 > maxV) {
    // keep the extremes: the support vertices along evenly spread directions (a Fibonacci sphere,
    // more directions until maxV distinct vertices), then re-hull
    const P = d.points, c = d.centroid, nvAll = P.length / 3;
    let keep: number[] = [];
    for (let K = maxV; keep.length < maxV && K <= 64 * maxV; K = Math.ceil(K * 1.25)) {
      const set = new Set<number>(), order: number[] = [];
      for (let k = 0; k < K; k++) {
        const y = 1 - (2 * (k + 0.5)) / K, r = Math.sqrt(1 - y * y), ph = k * 2.399963229728653;
        const dx = r * Math.cos(ph), dz = r * Math.sin(ph);
        let bi = 0, bd = -Infinity;
        for (let i = 0; i < nvAll; i++) {
          const v = (P[i * 3]! - c[0]) * dx + (P[i * 3 + 1]! - c[1]) * y + (P[i * 3 + 2]! - c[2]) * dz;
          if (v > bd) { bd = v; bi = i; }
        }
        if (!set.has(bi)) { set.add(bi); order.push(bi); }
      }
      keep = order;
    }
    if (keep.length > maxV) {
      // more distinct supports than wanted: the farthest-point subset of them
      const sp = new Float64Array(keep.length * 3);
      keep.forEach((k, i) => { sp[i * 3] = P[k * 3]!; sp[i * 3 + 1] = P[k * 3 + 1]!; sp[i * 3 + 2] = P[k * 3 + 2]!; });
      keep = farthest(sp, maxV, 0).map((i) => keep[i]!);
    }
    const sub = new Float64Array(keep.length * 3);
    keep.forEach((k, i) => { sub[i * 3] = P[k * 3]!; sub[i * 3 + 1] = P[k * 3 + 1]!; sub[i * 3 + 2] = P[k * 3 + 2]!; });
    sid = w.convex(sub); d = w.convexData(sid)!; w.freeShape(sid);
  }
  if (!(d.volume > 0)) throw new Error("hullProps: the points span no volume");
  const { values, vectors: R } = eigenSym3(d.inertia);
  const [cx, cy, cz] = d.centroid;
  // source <-> body: s = R b + com, b = R^T (s - com)
  const nv = d.points.length / 3, pts = new Float64Array(nv * 3);
  for (let i = 0; i < nv; i++) {
    const x = d.points[i * 3]! - cx, y = d.points[i * 3 + 1]! - cy, z = d.points[i * 3 + 2]! - cz;
    pts[i * 3] = R[0]! * x + R[3]! * y + R[6]! * z; pts[i * 3 + 1] = R[1]! * x + R[4]! * y + R[7]! * z; pts[i * 3 + 2] = R[2]! * x + R[5]! * y + R[8]! * z;
  }
  const nf = d.offsets.length - 1, planes = new Float64Array(nf * 4);
  for (let f = 0; f < nf; f++) {
    const nx = d.planes[f * 4]!, ny = d.planes[f * 4 + 1]!, nz = d.planes[f * 4 + 2]!;
    planes[f * 4] = R[0]! * nx + R[3]! * ny + R[6]! * nz; planes[f * 4 + 1] = R[1]! * nx + R[4]! * ny + R[7]! * nz; planes[f * 4 + 2] = R[2]! * nx + R[5]! * ny + R[8]! * nz;
    planes[f * 4 + 3] = d.planes[f * 4 + 3]! - (nx * cx + ny * cy + nz * cz);
  }
  // samples: the vertices, then points along the edges and face centres, farthest-point thinned
  let radius = 0;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < nv; i++) {
    radius = Math.max(radius, Math.hypot(pts[i * 3]!, pts[i * 3 + 1]!, pts[i * 3 + 2]!));
    for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c]!, pts[i * 3 + c]!); hi[c] = Math.max(hi[c]!, pts[i * 3 + c]!); }
  }
  const cand: number[] = Array.from(pts), step = radius / 6, seen = new Set<number>();
  for (let f = 0; f < nf; f++) {
    const a0 = d.offsets[f]!, a1 = d.offsets[f + 1]!;
    let fx = 0, fy = 0, fz = 0;
    for (let k = a0; k < a1; k++) {
      const i = d.indices[k]!, j = d.indices[k + 1 < a1 ? k + 1 : a0]!;
      fx += pts[i * 3]!; fy += pts[i * 3 + 1]!; fz += pts[i * 3 + 2]!;
      const key = Math.min(i, j) * 65536 + Math.max(i, j);
      if (seen.has(key)) continue;
      seen.add(key);
      const ex = pts[j * 3]! - pts[i * 3]!, ey = pts[j * 3 + 1]! - pts[i * 3 + 1]!, ez = pts[j * 3 + 2]! - pts[i * 3 + 2]!;
      const n = Math.floor(Math.hypot(ex, ey, ez) / step);
      for (let s = 1; s <= n; s++) { const t = s / (n + 1); cand.push(pts[i * 3]! + ex * t, pts[i * 3 + 1]! + ey * t, pts[i * 3 + 2]! + ez * t); }
    }
    const m = a1 - a0;
    if (m > 3) cand.push(fx / m, fy / m, fz / m);
  }
  const want = Math.max(nv, Math.min(256, o.samples ?? 64));
  let low = 0;
  for (let i = 1; i < nv; i++) if (pts[i * 3 + 1]! < pts[low * 3 + 1]!) low = i;
  const pick = nv >= want ? farthest(pts, want, low) : farthest(cand, want, 0, Array.from({ length: nv }, (_, i) => i));
  const samples = new Float64Array(pick.length * 4);
  pick.forEach((k, i) => { samples[i * 4] = cand[k * 3]!; samples[i * 4 + 1] = cand[k * 3 + 1]!; samples[i * 4 + 2] = cand[k * 3 + 2]!; });
  return {
    volume: d.volume, inertia: [values[0]!, values[1]!, values[2]!], com: [cx, cy, cz], R,
    points: pts, planes, offsets: d.offsets, indices: d.indices, samples, radius,
    feature: Math.min(hi[0]! - lo[0]!, hi[1]! - lo[1]!, hi[2]! - lo[2]!),
  };
}

/** A hull body's shape from measured properties, scaled by s (lengths x s, volume s^3, inertia per density s^5). */
export function shapeFromHull(P: HullProps, s = 1): Shape & { frame: FieldFrame; hull: Float64Array } {
  const nv = P.points.length / 3, nf = P.offsets.length - 1;
  const pts = new Float64Array(nv * 3), planes = new Float64Array(nf * 4), samples = new Float64Array(P.samples.length);
  for (let i = 0; i < pts.length; i++) pts[i] = P.points[i]! * s;
  for (let i = 0; i < samples.length; i++) samples[i] = P.samples[i]! * s;
  for (let f = 0; f < nf; f++) {
    planes[f * 4] = P.planes[f * 4]!; planes[f * 4 + 1] = P.planes[f * 4 + 1]!; planes[f * 4 + 2] = P.planes[f * 4 + 2]!;
    planes[f * 4 + 3] = P.planes[f * 4 + 3]! * s;
  }
  const off = P.offsets, idx = P.indices;
  return {
    kind: "hull", radius: P.radius * s, samples, volume: P.volume * s ** 3,
    inertia: [P.inertia[0] * s ** 5, P.inertia[1] * s ** 5, P.inertia[2] * s ** 5], feature: P.feature * s,
    frame: { com: [P.com[0] * s, P.com[1] * s, P.com[2] * s], R: P.R }, hull: pts,
    sdf(x, y, z, g) {
      // inside (every plane behind): the nearest face's plane distance
      let md = -Infinity, mf = 0;
      for (let f = 0; f < nf; f++) {
        const dd = planes[f * 4]! * x + planes[f * 4 + 1]! * y + planes[f * 4 + 2]! * z - planes[f * 4 + 3]!;
        if (dd > md) { md = dd; mf = f; }
      }
      if (md <= 0) { g[0] = planes[mf * 4]!; g[1] = planes[mf * 4 + 1]!; g[2] = planes[mf * 4 + 2]!; return md; }
      // outside: the closest point lies on a face the point is in front of -- its interior, else one of its edges
      let best = Infinity, qx = 0, qy = 0, qz = 0;
      for (let f = 0; f < nf; f++) {
        const nx = planes[f * 4]!, ny = planes[f * 4 + 1]!, nz = planes[f * 4 + 2]!;
        const dd = nx * x + ny * y + nz * z - planes[f * 4 + 3]!;
        if (dd <= 0) continue;
        const px = x - nx * dd, py = y - ny * dd, pz = z - nz * dd;
        let inside = true;
        const a0 = off[f]!, a1 = off[f + 1]!;
        for (let k = a0; k < a1; k++) {
          const i = idx[k]! * 3, j = idx[k + 1 < a1 ? k + 1 : a0]! * 3;
          const ex = pts[j]! - pts[i]!, ey = pts[j + 1]! - pts[i + 1]!, ez = pts[j + 2]! - pts[i + 2]!;
          const wx = px - pts[i]!, wy = py - pts[i + 1]!, wz = pz - pts[i + 2]!;
          // (e x w) . n < 0: outside this edge; the edge's closest point is a candidate
          if ((ey * wz - ez * wy) * nx + (ez * wx - ex * wz) * ny + (ex * wy - ey * wx) * nz < 0) {
            inside = false;
            const l2 = ex * ex + ey * ey + ez * ez;
            const t = l2 > 0 ? Math.min(1, Math.max(0, ((x - pts[i]!) * ex + (y - pts[i + 1]!) * ey + (z - pts[i + 2]!) * ez) / l2)) : 0;
            const cx = pts[i]! + ex * t, cy = pts[i + 1]! + ey * t, cz = pts[i + 2]! + ez * t;
            const d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2;
            if (d2 < best) { best = d2; qx = cx; qy = cy; qz = cz; }
          }
        }
        if (inside) { g[0] = nx; g[1] = ny; g[2] = nz; return dd; }
      }
      const l = Math.sqrt(best);
      if (l > 0) { g[0] = (x - qx) / l; g[1] = (y - qy) / l; g[2] = (z - qz) / l; } else { g[0] = planes[mf * 4]!; g[1] = planes[mf * 4 + 1]!; g[2] = planes[mf * 4 + 2]!; }
      return l;
    },
  };
}

/** A hull body from a point cloud (shapeFromHull(hullProps(points))). */
export function hullShape(points: ArrayLike<number>, o: HullOptions = {}): Shape & { frame: FieldFrame; hull: Float64Array } {
  return shapeFromHull(hullProps(points, o));
}

/**
 * Points on a field's zero set: voxels (res along the longest side of [min, max]) within a voxel of
 * the surface, projected onto it by two Newton steps (the 4-tap tetrahedron gradient). Source frame.
 */
export function fieldSurfacePoints(dist: (x: number, y: number, z: number) => number, min: ArrayLike<number>, max: ArrayLike<number>, res = 24): Float64Array {
  const ext = [max[0]! - min[0]!, max[1]! - min[1]!, max[2]! - min[2]!];
  const vox = Math.max(ext[0]!, ext[1]!, ext[2]!) / res, e = vox / 4;
  const n = ext.map((x) => Math.max(1, Math.ceil(x / vox)));
  const out: number[] = [];
  for (let k = 0; k <= n[2]!; k++) for (let j = 0; j <= n[1]!; j++) for (let i = 0; i <= n[0]!; i++) {
    let x = min[0]! + i * vox, y = min[1]! + j * vox, z = min[2]! + k * vox;
    if (Math.abs(dist(x, y, z)) > vox) continue;
    for (let s = 0; s < 2; s++) {
      const a = dist(x + e, y - e, z - e), b = dist(x - e, y - e, z + e), c = dist(x - e, y + e, z - e), f = dist(x + e, y + e, z + e);
      let gx = a - b - c + f, gy = -a - b + c + f, gz = -a + b - c + f;
      const l = Math.hypot(gx, gy, gz);
      if (!(l > 0)) break;
      gx /= l; gy /= l; gz /= l;
      const dd = (a + b + c + f) / 4;
      x -= gx * dd; y -= gy * dd; z -= gz * dd;
    }
    out.push(x, y, z);
  }
  return Float64Array.from(out);
}

/**
 * A field (any signed distance over [min, max], source frame) as a hull body's properties: its zero
 * set sampled at `res` and hulled. Same frame convention as fieldProps (source = R b + com), so a
 * host places it the same way. The hull is convex where the field may not be: hullFieldGap measures by how much.
 */
export function hullPropsFromField(dist: (x: number, y: number, z: number) => number, min: ArrayLike<number>, max: ArrayLike<number>, o: HullOptions & { res?: number } = {}): HullProps {
  return hullProps(fieldSurfacePoints(dist, min, max, o.res ?? 24), o);
}

/** shapeFromHull(hullPropsFromField(...)). */
export function hullFromField(dist: (x: number, y: number, z: number) => number, min: ArrayLike<number>, max: ArrayLike<number>, o: HullOptions & { res?: number } = {}): Shape & { frame: FieldFrame; hull: Float64Array } {
  return shapeFromHull(hullPropsFromField(dist, min, max, o));
}

/**
 * How far a hull stands from the field it came from (metres, source frame): `excess` -- the field's
 * distance at points on the hull (the hull covering concavities: air the hull calls solid), and
 * `missed` -- the hull's distance at points on the field's surface (rock the hull leaves out, from
 * dropped vertices). Max and mean of each, and the field's size (the bounding radius) to scale them.
 */
export function hullFieldGap(dist: (x: number, y: number, z: number) => number, P: HullProps, min: ArrayLike<number>, max: ArrayLike<number>, res = 32): { excessMax: number; excessMean: number; missedMax: number; missedMean: number; size: number } {
  const sh = shapeFromHull(P), R = P.R, [cx, cy, cz] = P.com, g = new Float64Array(3);
  // dense points on the hull: its faces, triangle-fanned, a grid of barycentric points each
  let eMax = 0, eSum = 0, eN = 0;
  const pts = P.points, off = P.offsets, idx = P.indices, k = 6;
  for (let f = 0; f < off.length - 1; f++) {
    const a0 = off[f]!, a1 = off[f + 1]!, i0 = idx[a0]! * 3;
    for (let t = a0 + 1; t + 1 < a1; t++) {
      const i1 = idx[t]! * 3, i2 = idx[t + 1]! * 3;
      for (let u = 0; u <= k; u++) for (let v = 0; u + v <= k; v++) {
        const a = u / k, b = v / k, c = 1 - a - b;
        const bx = pts[i0]! * c + pts[i1]! * a + pts[i2]! * b, by = pts[i0 + 1]! * c + pts[i1 + 1]! * a + pts[i2 + 1]! * b, bz = pts[i0 + 2]! * c + pts[i1 + 2]! * a + pts[i2 + 2]! * b;
        const d = Math.max(0, dist(R[0]! * bx + R[1]! * by + R[2]! * bz + cx, R[3]! * bx + R[4]! * by + R[5]! * bz + cy, R[6]! * bx + R[7]! * by + R[8]! * bz + cz));
        eMax = Math.max(eMax, d); eSum += d; eN++;
      }
    }
  }
  let mMax = 0, mSum = 0;
  const S = fieldSurfacePoints(dist, min, max, res);
  for (let i = 0; i < S.length; i += 3) {
    const x = S[i]! - cx, y = S[i + 1]! - cy, z = S[i + 2]! - cz;
    const d = Math.max(0, sh.sdf(R[0]! * x + R[3]! * y + R[6]! * z, R[1]! * x + R[4]! * y + R[7]! * z, R[2]! * x + R[5]! * y + R[8]! * z, g));
    mMax = Math.max(mMax, d); mSum += d;
  }
  return { excessMax: eMax, excessMean: eSum / Math.max(1, eN), missedMax: mMax, missedMean: mSum / Math.max(1, S.length / 3), size: P.radius };
}
