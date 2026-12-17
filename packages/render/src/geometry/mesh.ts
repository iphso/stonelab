// Mesh: an indexed triangle mesh as plain typed arrays (no three.js), built up by a MeshBuilder.
//
// Every vertex carries a position, a shading normal and two scalar masks that procedural materials
// read: `wear` (1 on exposed edges and corners that get chipped and polished, 0 on flat panel) and
// `cavity` (1 deep in creases and corners where grime collects, 0 in the open; see bakeCavity()).
// Every triangle carries a material id. Positions are in metres.
//
// The builder keeps a transform stack (push / pop / translate / rotate / scale), so parts are written
// in their own frame and placed: a hinge is modelled once at the origin and stamped at each hinge.

export interface Mesh {
  positions: Float32Array; // xyz per vertex
  normals: Float32Array; // xyz per vertex
  wear: Float32Array; // per vertex
  cavity: Float32Array; // per vertex
  indices: Uint32Array; // three per triangle
  materials: Uint16Array; // per triangle
  /** Moving meshes only: 6 per triangle, its rigid velocity field v(p) = a + w x p (a in m/s, w in
   * rad/s, p in the mesh's frame), so a renderer knows how each surface point moves. */
  motion?: Float32Array;
}

export type Vec3 = [number, number, number];

/** A 3x4 affine transform, row major: [r00 r01 r02 tx, r10 r11 r12 ty, r20 r21 r22 tz]. */
export type Affine = number[];

export const IDENTITY: Affine = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

export function compose(a: Affine, b: Affine): Affine {
  // a then b applied as a(b(x)): the result maps x -> a * (b * x)
  const r: number[] = new Array(12).fill(0);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 4; j++) {
      let s = j === 3 ? a[i * 4 + 3]! : 0;
      for (let k = 0; k < 3; k++) s += a[i * 4 + k]! * b[k * 4 + j]!;
      r[i * 4 + j] = s;
    }
  }
  return r;
}

export function translation(x: number, y: number, z: number): Affine {
  return [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z];
}

/** Rotation by `deg` degrees about the axis "x", "y" or "z" (right handed). */
export function rotation(axis: "x" | "y" | "z", deg: number): Affine {
  const a = (deg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  if (axis === "x") return [1, 0, 0, 0, 0, c, -s, 0, 0, s, c, 0];
  if (axis === "y") return [c, 0, s, 0, 0, 1, 0, 0, -s, 0, c, 0];
  return [c, -s, 0, 0, s, c, 0, 0, 0, 0, 1, 0];
}

export function scaling(x: number, y: number, z: number): Affine {
  return [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0];
}

export function applyPoint(m: Affine, p: Vec3): Vec3 {
  return [
    m[0]! * p[0] + m[1]! * p[1] + m[2]! * p[2] + m[3]!,
    m[4]! * p[0] + m[5]! * p[1] + m[6]! * p[2] + m[7]!,
    m[8]! * p[0] + m[9]! * p[1] + m[10]! * p[2] + m[11]!,
  ];
}

/** Normals go through the inverse transpose; for the rotations and (non-uniform) scales used here the
 * cofactor matrix is enough, then renormalise. */
export function applyNormal(m: Affine, n: Vec3): Vec3 {
  const a = m[0]!, b = m[1]!, c = m[2]!, d = m[4]!, e = m[5]!, f = m[6]!, g = m[8]!, h = m[9]!, i = m[10]!;
  const x = (e * i - f * h) * n[0] + (f * g - d * i) * n[1] + (d * h - e * g) * n[2];
  const y = (c * h - b * i) * n[0] + (a * i - c * g) * n[1] + (b * g - a * h) * n[2];
  const z = (b * f - c * e) * n[0] + (c * d - a * f) * n[1] + (a * e - b * d) * n[2];
  // the cofactor matrix is det x the inverse transpose: a mirroring transform (det < 0) would turn
  // the normal inward, so divide its sign back out
  const l = (Math.hypot(x, y, z) || 1) * (det3(m) < 0 ? -1 : 1);
  return [x / l, y / l, z / l];
}

function det3(m: Affine): number {
  return m[0]! * (m[5]! * m[10]! - m[6]! * m[9]!) - m[1]! * (m[4]! * m[10]! - m[6]! * m[8]!) + m[2]! * (m[4]! * m[9]! - m[5]! * m[8]!);
}

export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const normalize = (a: Vec3): Vec3 => scale(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));
export const lerp3 = (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

export class MeshBuilder {
  private pos: number[] = [];
  private nrm: number[] = [];
  private wr: number[] = [];
  private cv: number[] = [];
  private idx: number[] = [];
  private mat: number[] = [];
  private mot: number[] = [];
  private moving = false;
  private stack: Affine[] = [];
  /** The current transform: parts are written in local coordinates and land through it. */
  xf: Affine = IDENTITY.slice();
  /** The material id new triangles get. */
  material = 0;
  /** The rigid motion new triangles get, [a, w] with v(p) = a + w x p, in the output frame (after `xf`);
   * null for still. */
  motion: number[] | null = null;
  /** An optional non-affine deformation applied after the transform (dents, bowing). Normals follow it
   * through its Jacobian (central differences). */
  warp: ((p: Vec3) => Vec3) | null = null;

  /** Set vertex v's two masks (wear, cavity) after the fact. */
  setMasks(v: number, wear: number, cavity: number): void { this.wr[v] = wear; this.cv[v] = cavity; }

  get vertexCount(): number {
    return this.pos.length / 3;
  }
  get triangleCount(): number {
    return this.idx.length / 3;
  }

  /** A local point through the current transform (not the warp). */
  at(p: Vec3): Vec3 {
    return applyPoint(this.xf, p);
  }
  push(): this {
    this.stack.push(this.xf.slice());
    return this;
  }
  pop(): this {
    this.xf = this.stack.pop() ?? IDENTITY.slice();
    return this;
  }
  /** Post-multiply: the new transform applies first, in the current frame. */
  transform(m: Affine): this {
    this.xf = compose(this.xf, m);
    return this;
  }
  translate(x: number, y: number, z: number): this {
    return this.transform(translation(x, y, z));
  }
  rotate(axis: "x" | "y" | "z", deg: number): this {
    return this.transform(rotation(axis, deg));
  }
  scale(x: number, y = x, z = x): this {
    return this.transform(scaling(x, y, z));
  }
  /** Run `f` in a pushed frame with `material`, then restore both. */
  part(material: number | undefined, f: (b: this) => void): this {
    const m = this.material;
    this.push();
    if (material !== undefined) this.material = material;
    f(this);
    this.material = m;
    return this.pop();
  }

  /** Add a vertex in local coordinates; returns its index. */
  vertex(p: Vec3, n: Vec3, wear = 0, cavity = 0): number {
    let q = applyPoint(this.xf, p);
    let m = applyNormal(this.xf, n);
    if (this.warp) {
      const w = this.warp;
      const e = 1e-3;
      const J: Affine = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      for (let k = 0; k < 3; k++) {
        const a: Vec3 = [q[0], q[1], q[2]];
        const c: Vec3 = [q[0], q[1], q[2]];
        a[k] = a[k]! + e;
        c[k] = c[k]! - e;
        const wa = w(a), wc = w(c);
        for (let r = 0; r < 3; r++) J[r * 4 + k] = (wa[r]! - wc[r]!) / (2 * e);
      }
      m = applyNormal(J, m);
      q = w(q);
    }
    this.pos.push(q[0], q[1], q[2]);
    this.nrm.push(m[0], m[1], m[2]);
    this.wr.push(wear);
    this.cv.push(cavity);
    return this.pos.length / 3 - 1;
  }

  /** A triangle of existing vertices, wound counter-clockwise seen from outside. Mirroring transforms
   * (negative determinant) flip the winding so faces still point out. */
  tri(a: number, b: number, c: number): this {
    if (det3(this.xf) < 0) this.idx.push(a, c, b);
    else this.idx.push(a, b, c);
    this.mat.push(this.material);
    if (this.motion) { this.mot.push(...this.motion); this.moving = true; }
    else this.mot.push(0, 0, 0, 0, 0, 0);
    return this;
  }

  /** A flat quad a b c d (counter-clockwise from outside), its own vertices so its normal is sharp. */
  quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, wear: [number, number, number, number] | number = 0): this {
    const n = normalize(cross(sub(b, a), sub(d, a)));
    const w = typeof wear === "number" ? [wear, wear, wear, wear] : wear;
    const i = this.vertex(a, n, w[0]);
    const j = this.vertex(b, n, w[1]);
    const k = this.vertex(c, n, w[2]);
    const l = this.vertex(d, n, w[3]);
    return this.tri(i, j, k).tri(i, k, l);
  }

  /** A flat polygon (convex, counter-clockwise from outside), fanned from its first point. */
  polygon(pts: Vec3[], wear = 0): this {
    if (pts.length < 3) return this;
    const n = normalize(cross(sub(pts[1]!, pts[0]!), sub(pts[2]!, pts[0]!)));
    const ids = pts.map((p) => this.vertex(p, n, wear));
    for (let i = 1; i + 1 < ids.length; i++) this.tri(ids[0]!, ids[i]!, ids[i + 1]!);
    return this;
  }

  /** Append another mesh through the current transform (materials kept, or all set to `material`). */
  merge(m: Mesh, material?: number): this {
    const base = this.vertexCount;
    for (let v = 0; v < m.positions.length / 3; v++) {
      this.vertex([m.positions[3 * v]!, m.positions[3 * v + 1]!, m.positions[3 * v + 2]!], [m.normals[3 * v]!, m.normals[3 * v + 1]!, m.normals[3 * v + 2]!], m.wear[v]!, m.cavity[v]!);
    }
    const keep = this.material, keepMot = this.motion;
    const x = this.xf;
    for (let t = 0; t < m.indices.length / 3; t++) {
      this.material = material ?? m.materials[t]!;
      if (m.motion) {
        // through the (rigid) transform: w' = R w, a' = R a - w' x t
        const o = 6 * t, M = m.motion;
        const R = (v: Vec3): Vec3 => [x[0]! * v[0] + x[1]! * v[1] + x[2]! * v[2], x[4]! * v[0] + x[5]! * v[1] + x[6]! * v[2], x[8]! * v[0] + x[9]! * v[1] + x[10]! * v[2]];
        const w = R([M[o + 3]!, M[o + 4]!, M[o + 5]!]);
        const a = sub(R([M[o]!, M[o + 1]!, M[o + 2]!]), cross(w, [x[3]!, x[7]!, x[11]!]));
        this.motion = [...a, ...w];
      } else this.motion = keepMot;
      this.tri(base + m.indices[3 * t]!, base + m.indices[3 * t + 1]!, base + m.indices[3 * t + 2]!);
    }
    this.material = keep;
    this.motion = keepMot;
    return this;
  }

  build(): Mesh {
    return {
      positions: new Float32Array(this.pos),
      normals: new Float32Array(this.nrm),
      wear: new Float32Array(this.wr),
      cavity: new Float32Array(this.cv),
      indices: new Uint32Array(this.idx),
      materials: new Uint16Array(this.mat),
      ...(this.moving ? { motion: new Float32Array(this.mot) } : {}),
    };
  }
}

export function bounds(m: Mesh): { lo: Vec3; hi: Vec3 } {
  const lo: Vec3 = [Infinity, Infinity, Infinity];
  const hi: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < m.positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = m.positions[i + k]!;
      if (v < lo[k]!) lo[k] = v;
      if (v > hi[k]!) hi[k] = v;
    }
  }
  return { lo, hi };
}

/** Write a mesh as Wavefront OBJ (positions, normals, one group per material) for checking in a DCC. */
export function toObj(m: Mesh, names: string[] = []): string {
  const out: string[] = [];
  for (let i = 0; i < m.positions.length; i += 3) out.push(`v ${m.positions[i]!.toFixed(5)} ${m.positions[i + 1]!.toFixed(5)} ${m.positions[i + 2]!.toFixed(5)}`);
  for (let i = 0; i < m.normals.length; i += 3) out.push(`vn ${m.normals[i]!.toFixed(4)} ${m.normals[i + 1]!.toFixed(4)} ${m.normals[i + 2]!.toFixed(4)}`);
  let cur = -1;
  for (let t = 0; t < m.materials.length; t++) {
    if (m.materials[t] !== cur) {
      cur = m.materials[t]!;
      out.push(`g ${names[cur] ?? `m${cur}`}`);
    }
    const a = m.indices[3 * t]! + 1, b = m.indices[3 * t + 1]! + 1, c = m.indices[3 * t + 2]! + 1;
    out.push(`f ${a}//${a} ${b}//${b} ${c}//${c}`);
  }
  return out.join("\n") + "\n";
}
