// Rigid shapes as two things: a signed distance field in the body's frame (origin at the centre of
// mass, axes the principal axes) and a set of sample spheres (x, y, z, r) on its surface. One
// narrow phase serves every pair: B's samples against A's field and A's against B's. A sphere is
// one sample of radius r, a capsule two, a box its corners and points along its edges; a fractured
// fragment (later: a parent's field cut by a Voronoi cell) is its own field and samples of its mesh.
// This is how an SDF world (Loom: rocks and wood are distance programs) gets general contact
// without convex hulls. Analytic shapes also carry `dims`: pairs of them take the collision module's
// manifolds instead (world.ts), and the samples serve their pairs with fields.

export interface Shape {
  readonly kind: "sphere" | "box" | "capsule" | "hull" | "field";
  /** Distance from the centre of mass to the farthest point (the broad phase's sphere). */
  readonly radius: number;
  /** Sample spheres (x, y, z, r) in the body frame. */
  readonly samples: Float64Array;
  /** Volume (m^3) and principal inertia per unit density (kg m^2 per kg/m^3). */
  readonly volume: number;
  readonly inertia: readonly [number, number, number];
  /** The thinnest dimension (m): Loom's SOLID_RATIO gate decides by it who this body is solid to. */
  readonly feature: number;
  /** Signed distance at body-frame p; the outward unit gradient into g[0..2]. */
  sdf(x: number, y: number, z: number, g: Float64Array): number;
  /**
   * An analytic shape's dimensions (sphere [r], box [hx, hy, hz], capsule [hh, r]): with them the
   * world's collision module (wasm-compute-kit/collide) makes its contacts -- face manifolds of at
   * most four points with stable feature ids. Without (fields) contacts are sample spheres.
   */
  readonly dims?: readonly number[];
  /** A convex hull's vertices (body frame, xyz; hull.ts): collide hulls them for its manifolds. */
  readonly hull?: Float64Array;
}

export function sphere(r: number): Shape {
  return {
    kind: "sphere", dims: [r], radius: r, samples: new Float64Array([0, 0, 0, r]),
    volume: (4 / 3) * Math.PI * r ** 3, inertia: inertiaOf((2 / 5) * (4 / 3) * Math.PI * r ** 5), feature: 2 * r,
    sdf(x, y, z, g) {
      const l = Math.hypot(x, y, z);
      if (l < 1e-12) { g[0] = 0; g[1] = 1; g[2] = 0; } else { g[0] = x / l; g[1] = y / l; g[2] = z / l; }
      return l - r;
    },
  };
}

function inertiaOf(i: number): [number, number, number] { return [i, i, i]; }

/** A box of half-extents (hx, hy, hz); `perEdge` interior samples along each edge besides the corners. */
export function box(hx: number, hy: number, hz: number, perEdge = 3): Shape {
  const s: number[] = [];
  for (let i = 0; i < 8; i++) s.push(i & 1 ? hx : -hx, i & 2 ? hy : -hy, i & 4 ? hz : -hz, 0);
  const h = [hx, hy, hz];
  for (let ax = 0; ax < 3; ax++) for (let e = 0; e < 4; e++) for (let k = 1; k <= perEdge; k++) {
    const p = [0, 0, 0];
    const u = (ax + 1) % 3, w = (ax + 2) % 3;
    p[ax] = -h[ax]! + (2 * h[ax]! * k) / (perEdge + 1);
    p[u] = e & 1 ? h[u]! : -h[u]!; p[w] = e & 2 ? h[w]! : -h[w]!;
    s.push(p[0]!, p[1]!, p[2]!, 0);
  }
  const v = 8 * hx * hy * hz;
  return {
    kind: "box", dims: [hx, hy, hz], radius: Math.hypot(hx, hy, hz), samples: new Float64Array(s), volume: v,
    inertia: [(v / 3) * (hy * hy + hz * hz), (v / 3) * (hx * hx + hz * hz), (v / 3) * (hx * hx + hy * hy)],
    feature: 2 * Math.min(hx, hy, hz),
    sdf(x, y, z, g) {
      const qx = Math.abs(x) - hx, qy = Math.abs(y) - hy, qz = Math.abs(z) - hz;
      const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
      const out = Math.hypot(ox, oy, oz);
      if (out > 0) {
        g[0] = (Math.sign(x) * ox) / out; g[1] = (Math.sign(y) * oy) / out; g[2] = (Math.sign(z) * oz) / out;
        return out;
      }
      // inside: the nearest face
      g[0] = g[1] = g[2] = 0;
      if (qx >= qy && qx >= qz) { g[0] = x < 0 ? -1 : 1; return qx; }
      if (qy >= qz) { g[1] = y < 0 ? -1 : 1; return qy; }
      g[2] = z < 0 ? -1 : 1; return qz;
    },
  };
}

/** A capsule along y: segment half-length hh, radius r. */
export function capsule(hh: number, r: number): Shape {
  const cyl = Math.PI * r * r * 2 * hh, sph = (4 / 3) * Math.PI * r ** 3;
  // cylinder + two hemispheres (parallel axis for the caps: centroid 3r/8 beyond the segment end)
  const iy = cyl * r * r / 2 + sph * (2 / 5) * r * r;
  const capX = sph * ((83 / 320) * r * r + (hh + (3 * r) / 8) ** 2);
  const ix = cyl * (3 * r * r + 4 * hh * hh) / 12 + capX;
  return {
    kind: "capsule", dims: [hh, r], radius: hh + r, samples: new Float64Array([0, -hh, 0, r, 0, hh, 0, r]),
    volume: cyl + sph, inertia: [ix, iy, ix], feature: 2 * r,
    sdf(x, y, z, g) {
      const cy = Math.max(-hh, Math.min(hh, y));
      const dx = x, dy = y - cy, dz = z, l = Math.hypot(dx, dy, dz);
      if (l < 1e-12) { g[0] = 1; g[1] = 0; g[2] = 0; } else { g[0] = dx / l; g[1] = dy / l; g[2] = dz / l; }
      return l - r;
    },
  };
}

export interface FieldShapeOptions {
  /** Voxels along the longest side for the mass properties and the surface search. */
  res?: number;
  /** Surface samples kept (farthest-point order: the first few already span the shape). */
  samples?: number;
}

/** A field shape's frame: body point b is source point R b + com (R's columns are the principal axes). */
export interface FieldFrame { com: [number, number, number]; R: Float64Array }

/** What fieldShape measures of a field: plain numbers, so a worker can compute them and post them back. */
export interface FieldProps {
  volume: number;
  inertia: [number, number, number];
  /** Body frame: source point = R b + com (R row-major, columns the principal axes). */
  com: [number, number, number];
  R: Float64Array;
  samples: Float64Array;
  radius: number;
  feature: number;
}

/**
 * Any signed distance (in its own source frame, metres, < 0 inside, defined over [min, max]) as a
 * rigid shape: volume, centre of mass and principal inertia from voxels weighted by the share inside,
 * the body frame at the centre of mass on the principal axes, and surface samples found on the voxels
 * near the surface and thinned by farthest-point sampling. Gradients are a 4-tap tetrahedron (Quilez),
 * one step a voxel/4. Rocks, wood, fragments cut from them: whatever a host can evaluate.
 * (fieldProps does the measuring -- the costly part, worker-friendly -- and shapeFromProps assembles.)
 */
export function fieldShape(dist: (x: number, y: number, z: number) => number, min: ArrayLike<number>, max: ArrayLike<number>, o: FieldShapeOptions = {}): Shape & { frame: FieldFrame } {
  return shapeFromProps(dist, fieldProps(dist, min, max, o), gradStep(min, max, o));
}

function gradStep(min: ArrayLike<number>, max: ArrayLike<number>, o: FieldShapeOptions): number {
  return Math.max(max[0]! - min[0]!, max[1]! - min[1]!, max[2]! - min[2]!) / (o.res ?? 24) / 4;
}

/** The 4-tap tetrahedron gradient (outward unit, into g) and the mean of the taps as the distance. */
function tetraGrad(dist: (x: number, y: number, z: number) => number, e: number, x: number, y: number, z: number, g: Float64Array): number {
  // taps (1,-1,-1), (-1,-1,1), (-1,1,-1), (1,1,1)
  const a = dist(x + e, y - e, z - e), b = dist(x - e, y - e, z + e), c = dist(x - e, y + e, z - e), f = dist(x + e, y + e, z + e);
  let gx = a - b - c + f, gy = -a - b + c + f, gz = -a + b - c + f;
  const l = Math.hypot(gx, gy, gz);
  if (l > 0) { gx /= l; gy /= l; gz /= l; } else { gx = 0; gy = 1; gz = 0; }
  g[0] = gx; g[1] = gy; g[2] = gz;
  return (a + b + c + f) / 4;
}

/**
 * A shape from measured properties (fieldProps, maybe from a worker) and the field itself, scaled by s:
 * the body frame keeps its axes, lengths go x s (volume s^3, inertia per density s^5). `e` is the
 * gradient step in the unscaled field.
 */
export function shapeFromProps(dist: (x: number, y: number, z: number) => number, P: FieldProps, e: number, s = 1): Shape & { frame: FieldFrame } {
  const R = P.R, [cx, cy, cz] = P.com, inv = 1 / s, g = new Float64Array(3);
  const samples = new Float64Array(P.samples.length);
  for (let i = 0; i < samples.length; i++) samples[i] = P.samples[i]! * s;
  return {
    kind: "field", radius: P.radius * s, samples, volume: P.volume * s ** 3,
    inertia: [P.inertia[0] * s ** 5, P.inertia[1] * s ** 5, P.inertia[2] * s ** 5], feature: P.feature * s,
    frame: { com: [cx * s, cy * s, cz * s], R },
    sdf(bx, by, bz, gOut) {
      // body -> source (unscaled), evaluate, gradient back to the body frame
      bx *= inv; by *= inv; bz *= inv;
      const sx = R[0]! * bx + R[1]! * by + R[2]! * bz + cx, sy = R[3]! * bx + R[4]! * by + R[5]! * bz + cy, sz = R[6]! * bx + R[7]! * by + R[8]! * bz + cz;
      const v = tetraGrad(dist, e, sx, sy, sz, g);
      gOut[0] = R[0]! * g[0]! + R[3]! * g[1]! + R[6]! * g[2]!;
      gOut[1] = R[1]! * g[0]! + R[4]! * g[1]! + R[7]! * g[2]!;
      gOut[2] = R[2]! * g[0]! + R[5]! * g[1]! + R[8]! * g[2]!;
      return v * s;
    },
  };
}

/** Measure a field: mass properties, principal frame, surface samples (see fieldShape). */
export function fieldProps(dist: (x: number, y: number, z: number) => number, min: ArrayLike<number>, max: ArrayLike<number>, o: FieldShapeOptions = {}): FieldProps {
  const res = o.res ?? 24, want = o.samples ?? 96;
  const ext = [max[0]! - min[0]!, max[1]! - min[1]!, max[2]! - min[2]!];
  const vox = Math.max(ext[0]!, ext[1]!, ext[2]!) / res;
  const n = ext.map((e) => Math.max(1, Math.ceil(e / vox)));
  const nx = n[0]!, ny = n[1]!, nz = n[2]!;
  const d = new Float64Array(nx * ny * nz);
  let V = 0, cx = 0, cy = 0, cz = 0;
  const cv = vox ** 3;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = min[0]! + (i + 0.5) * vox, y = min[1]! + (j + 0.5) * vox, z = min[2]! + (k + 0.5) * vox;
    const v = dist(x, y, z);
    d[(k * ny + j) * nx + i] = v;
    const w = occupancy(v, vox) * cv;
    V += w; cx += x * w; cy += y * w; cz += z * w;
  }
  if (V <= 0) throw new Error("fieldShape: no voxel inside the field");
  cx /= V; cy /= V; cz /= V;
  // inertia tensor about the centre of mass (voxels as cubes: their own inertia vox^2/6 each axis)
  let ixx = 0, iyy = 0, izz = 0, ixy = 0, ixz = 0, iyz = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const w = occupancy(d[(k * ny + j) * nx + i]!, vox) * cv;
    if (w <= 0) continue;
    const x = min[0]! + (i + 0.5) * vox - cx, y = min[1]! + (j + 0.5) * vox - cy, z = min[2]! + (k + 0.5) * vox - cz;
    ixx += (y * y + z * z + vox * vox / 6) * w; iyy += (x * x + z * z + vox * vox / 6) * w; izz += (x * x + y * y + vox * vox / 6) * w;
    ixy -= x * y * w; ixz -= x * z * w; iyz -= y * z * w;
  }
  const { values, vectors: R } = eigenSym3([ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz]);
  // source <-> body: s = R b + com, b = R^T (s - com)
  const toBody = (sx: number, sy: number, sz: number, out: Float64Array) => {
    const x = sx - cx, y = sy - cy, z = sz - cz;
    out[0] = R[0]! * x + R[3]! * y + R[6]! * z; out[1] = R[1]! * x + R[4]! * y + R[7]! * z; out[2] = R[2]! * x + R[5]! * y + R[8]! * z;
  };
  const e = vox / 4;
  const grad = (x: number, y: number, z: number, g: Float64Array): number => tetraGrad(dist, e, x, y, z, g);
  // surface points: voxels within a voxel of the surface, projected onto it (two Newton steps)
  const cand: number[] = [];
  const g = new Float64Array(3), t = new Float64Array(3);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = d[(k * ny + j) * nx + i]!;
    if (Math.abs(v) > vox) continue;
    let x = min[0]! + (i + 0.5) * vox, y = min[1]! + (j + 0.5) * vox, z = min[2]! + (k + 0.5) * vox;
    for (let s = 0; s < 2; s++) { const dd = grad(x, y, z, g); x -= g[0]! * dd; y -= g[1]! * dd; z -= g[2]! * dd; }
    toBody(x, y, z, t);
    cand.push(t[0]!, t[1]!, t[2]!);
  }
  const m = cand.length / 3, keep = Math.min(want, m);
  // farthest-point sampling from the lowest point (body y), deterministic
  const best = new Float64Array(m).fill(Infinity), picked: number[] = [];
  let next = 0;
  for (let i = 1; i < m; i++) if (cand[i * 3 + 1]! < cand[next * 3 + 1]!) next = i;
  for (let s = 0; s < keep; s++) {
    picked.push(next);
    const px = cand[next * 3]!, py = cand[next * 3 + 1]!, pz = cand[next * 3 + 2]!;
    let far = -1, fi = 0;
    for (let i = 0; i < m; i++) {
      const dd = (cand[i * 3]! - px) ** 2 + (cand[i * 3 + 1]! - py) ** 2 + (cand[i * 3 + 2]! - pz) ** 2;
      if (dd < best[i]!) best[i] = dd;
      if (best[i]! > far) { far = best[i]!; fi = i; }
    }
    next = fi;
  }
  const samples = new Float64Array(keep * 4);
  let radius = 0;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  picked.forEach((pi, s) => {
    for (let c = 0; c < 3; c++) {
      const v = cand[pi * 3 + c]!;
      samples[s * 4 + c] = v; lo[c] = Math.min(lo[c]!, v); hi[c] = Math.max(hi[c]!, v);
    }
    radius = Math.max(radius, Math.hypot(samples[s * 4]!, samples[s * 4 + 1]!, samples[s * 4 + 2]!));
  });
  for (let i = 0; i < m; i++) radius = Math.max(radius, Math.hypot(cand[i * 3]!, cand[i * 3 + 1]!, cand[i * 3 + 2]!));
  return {
    volume: V, inertia: [values[0]!, values[1]!, values[2]!], com: [cx, cy, cz], R, samples, radius,
    feature: Math.min(hi[0]! - lo[0]!, hi[1]! - lo[1]!, hi[2]! - lo[2]!),
  };
}

/** The share of a voxel inside, from the distance at its centre (a plane through it: exact for faces along an axis). */
function occupancy(d: number, vox: number): number { return Math.min(1, Math.max(0, 0.5 - d / vox)); }

/** Eigen-decomposition of a symmetric 3x3 (row-major) by cyclic Jacobi: values, and vectors as R's columns (det +1). */
export function eigenSym3(m: ArrayLike<number>): { values: [number, number, number]; vectors: Float64Array } {
  const a = Float64Array.from(m as ArrayLike<number>);
  const v = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  for (let sweep = 0; sweep < 24; sweep++) {
    const off = Math.abs(a[1]!) + Math.abs(a[2]!) + Math.abs(a[5]!);
    if (off < 1e-14 * (Math.abs(a[0]!) + Math.abs(a[4]!) + Math.abs(a[8]!) + 1e-300)) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]] as const) {
      const apq = a[p * 3 + q]!;
      if (Math.abs(apq) < 1e-300) continue;
      const theta = (a[q * 3 + q]! - a[p * 3 + p]!) / (2 * apq);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) { // A <- J^T A J
        const akp = a[k * 3 + p]!, akq = a[k * 3 + q]!;
        a[k * 3 + p] = c * akp - s * akq; a[k * 3 + q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p * 3 + k]!, aqk = a[q * 3 + k]!;
        a[p * 3 + k] = c * apk - s * aqk; a[q * 3 + k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = v[k * 3 + p]!, vkq = v[k * 3 + q]!;
        v[k * 3 + p] = c * vkp - s * vkq; v[k * 3 + q] = s * vkp + c * vkq;
      }
    }
  }
  // right-handed: flip the third column if needed
  const det = v[0]! * (v[4]! * v[8]! - v[5]! * v[7]!) - v[1]! * (v[3]! * v[8]! - v[5]! * v[6]!) + v[2]! * (v[3]! * v[7]! - v[4]! * v[6]!);
  if (det < 0) { v[2] = -v[2]!; v[5] = -v[5]!; v[8] = -v[8]!; }
  return { values: [a[0]!, a[4]!, a[8]!], vectors: v };
}
