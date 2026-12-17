// Scene objects: meshes in the fire. Each object is a mesh with a transform and a mode --
//   solid    a collider: the gas flows around it, its walls move with it (linear and angular
//            velocity from how it is dragged), spray stops on it
//   burning  a collider whose surface burns: fuel and heat emitted from a thin shell around it
//            (EmberGen's / Pyro's mesh emitters)
//   wood     solid fuel: its interior becomes wood in the volume, which heats, chars and burns
//            away like the logs (no collider: the wood itself is the obstacle, porous as it burns)
//
// Any mesh becomes a signed distance field in its own local space, once, on the GPU: per voxel,
// the distance to the nearest triangle and the generalized winding number (Jacobson et al.
// 2013) for inside/outside, which stays right for meshes with holes or overlaps. Kernels sample
// it through the object's inverse transform, so moving or turning an object costs nothing.
import { WOOD_DENSITY } from "./fuel.js";
import { computePipeline } from "../stack/pipelines.js";
import type { Mesh } from "../mesh/io.js";
export type { Mesh } from "../mesh/io.js";
export { parseGlb, parseMeshFile, parseObj, parseStl } from "../mesh/io.js";

export type ObjectMode = "solid" | "burning" | "wood";
export const OBJECT_MODES: ObjectMode[] = ["solid", "burning", "wood"];

export interface SceneObject {
  name: string;
  mesh: Mesh;
  /** Centre of the object's bounding box (m). */
  position: [number, number, number];
  /** Euler angles (rad), applied x, then y, then z. */
  rotation: [number, number, number];
  /** Largest extent (m). */
  size: number;
  mode: ObjectMode;
  /** Burning: fuel rate (units/s), flame temperature (K), shell thickness (m), smoke (units/s). */
  burn?: { fuel: number; temperature: number; thickness: number; smoke: number };
  /** Wood: moisture content (kg water per kg). */
  moisture?: number;
}

export const DEFAULT_BURN = { fuel: 6, temperature: 1300, thickness: 0.05, smoke: 0.3 };
export const MAX_OBJECTS = 8;
/** Floats per object in the objects uniform (10 vec4). */
export const OBJECT_FLOATS = 40;

// ---------------------------------------------------------------------------------------------
// Meshes: normalised so the bounding box is centred on the origin with largest extent 1

export function normalizeMesh(m: Mesh): Mesh & { extent: [number, number, number] } {
  const p = m.positions, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.length; i += 3) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a]!, p[i + a]!); hi[a] = Math.max(hi[a]!, p[i + a]!); }
  const ext = [0, 1, 2].map((a) => hi[a]! - lo[a]!), s = 1 / Math.max(...ext, 1e-9);
  const out = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) for (let a = 0; a < 3; a++) out[i + a] = (p[i + a]! - 0.5 * (lo[a]! + hi[a]!)) * s;
  return { positions: out, indices: m.indices, extent: ext.map((e) => e * s) as [number, number, number] };
}

/** Per-vertex normals (area-weighted), for drawing. */
export function vertexNormals(m: Mesh): Float32Array {
  const p = m.positions, n = new Float32Array(p.length), ix = m.indices;
  for (let t = 0; t < ix.length; t += 3) {
    const a = ix[t]! * 3, b = ix[t + 1]! * 3, c = ix[t + 2]! * 3;
    const u = [p[b]! - p[a]!, p[b + 1]! - p[a + 1]!, p[b + 2]! - p[a + 2]!], v = [p[c]! - p[a]!, p[c + 1]! - p[a + 1]!, p[c + 2]! - p[a + 2]!];
    const f = [u[1]! * v[2]! - u[2]! * v[1]!, u[2]! * v[0]! - u[0]! * v[2]!, u[0]! * v[1]! - u[1]! * v[0]!];
    for (const k of [a, b, c]) for (let d = 0; d < 3; d++) n[k + d] = n[k + d]! + f[d]!;
  }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i]!, n[i + 1]!, n[i + 2]!) || 1; n[i] = n[i]! / l; n[i + 1] = n[i + 1]! / l; n[i + 2] = n[i + 2]! / l; }
  return n;
}


// ---------------------------------------------------------------------------------------------
// Built-in shapes

function grid(nu: number, nv: number, f: (u: number, v: number) => [number, number, number], wrapU = true, wrapV = true): Mesh {
  const pos: number[] = [], idx: number[] = [];
  const cu = wrapU ? nu : nu + 1, cv = wrapV ? nv : nv + 1;
  for (let j = 0; j < cv; j++) for (let i = 0; i < cu; i++) pos.push(...f(i / nu, j / nv));
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
    const i1 = wrapU ? (i + 1) % nu : i + 1, j1 = wrapV ? (j + 1) % nv : j + 1;
    const a = i + cu * j, b = i1 + cu * j, c = i + cu * j1, d = i1 + cu * j1;
    idx.push(a, c, b, b, c, d);
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}

/** A (p, q) torus knot tube. */
export function torusKnot(p = 2, q = 3, tube = 0.28): Mesh {
  const curve = (t: number) => { const a = t * Math.PI * 2, r = 2 + Math.cos(q * a); return [r * Math.cos(p * a), Math.sin(q * a), r * Math.sin(p * a)]; };
  return grid(256, 16, (u, v) => {
    const c = curve(u), c2 = curve(u + 1e-3);
    const t = [c2[0]! - c[0]!, c2[1]! - c[1]!, c2[2]! - c[2]!], tl = Math.hypot(...t);
    const T = t.map((x) => x / tl);
    let N = [c[0]!, c[1]!, c[2]!]; // towards the centre-ish, then orthogonalised
    const dn = N[0]! * T[0]! + N[1]! * T[1]! + N[2]! * T[2]!;
    N = N.map((x, i) => x - dn * T[i]!); const nl = Math.hypot(...N); N = N.map((x) => x / nl);
    const B = [T[1]! * N[2]! - T[2]! * N[1]!, T[2]! * N[0]! - T[0]! * N[2]!, T[0]! * N[1]! - T[1]! * N[0]!];
    const a = v * Math.PI * 2, r = tube * 1.6;
    return [0, 1, 2].map((i) => c[i]! + r * (Math.cos(a) * N[i]! + Math.sin(a) * B[i]!)) as [number, number, number];
  });
}

export function sphere(): Mesh {
  return grid(48, 24, (u, v) => { const t = u * Math.PI * 2, f = v * Math.PI; return [Math.cos(t) * Math.sin(f), Math.cos(f), Math.sin(t) * Math.sin(f)]; }, true, false);
}

export function box(sx = 1, sy = 1, sz = 1): Mesh {
  const pos: number[] = [], idx: number[] = [];
  const faces: [number[], number[], number[]][] = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
  ];
  for (const [n, u, v] of faces) {
    const b = pos.length / 3;
    for (const [a, c] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) pos.push(...[0, 1, 2].map((i) => (n[i]! + a! * u[i]! + c! * v[i]!) * 0.5 * [sx, sy, sz][i]!));
    idx.push(b, b + 1, b + 2, b + 2, b + 1, b + 3);
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}

export function cylinder(radius = 0.35, height = 1, segments = 40): Mesh {
  const pos: number[] = [], idx: number[] = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pos.push(radius * Math.cos(a), -height / 2, radius * Math.sin(a), radius * Math.cos(a), height / 2, radius * Math.sin(a));
  }
  const top = pos.length / 3; pos.push(0, height / 2, 0, 0, -height / 2, 0);
  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments, a = 2 * i, b = 2 * j;
    idx.push(a, b, a + 1, a + 1, b, b + 1, a + 1, b + 1, top, b, a, top + 1);
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}

const builtCache = new Map<string, Mesh>();
/** A built-in mesh by name, the same object every time (its distance field is cached by it). */
export function builtInMesh(name: string): Mesh {
  let m = builtCache.get(name);
  if (!m) builtCache.set(name, (m = BUILT_IN_MESHES[name]!()));
  return m;
}

export const BUILT_IN_MESHES: Record<string, () => Mesh> = {
  "Torus knot": () => torusKnot(),
  Sphere: () => sphere(),
  Crate: () => box(1, 0.8, 0.8),
  Pillar: () => cylinder(0.3, 1),
};

// ---------------------------------------------------------------------------------------------
// GPU: the distance field of a mesh, and sampling objects in kernels

/** A mesh's distance field on the GPU: `dims` voxels over the local box lo .. lo + size (the
 * normalised mesh's box, padded), values in local units (negative inside). */
export interface MeshSdf {
  buffer: GPUBuffer;
  dims: [number, number, number];
  lo: [number, number, number];
  size: [number, number, number];
  extent: [number, number, number];
  mesh: Mesh;
}

const SDF_WGSL = /* wgsl */ `
struct SdfParams { dims: vec4u, lo: vec4f, cell: vec4f } // dims.w = triangle count
@group(0) @binding(0) var<uniform> S: SdfParams;
@group(0) @binding(1) var<storage, read> tris: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sdf: array<f32>;
// Ericson, Real-Time Collision Detection 5.1.5: closest point on triangle abc to p
fn closest(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  let ab = b - a; let ac = c - a; let ap = p - a;
  let d1 = dot(ab, ap); let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return a; }
  let bp = p - b; let d3 = dot(ab, bp); let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return b; }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return a + ab * (d1 / (d1 - d3)); }
  let cp = p - c; let d5 = dot(ab, cp); let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return c; }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return a + ac * (d2 / (d2 - d6)); }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) { return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))); }
  let den = 1.0 / (va + vb + vc);
  return a + ab * (vb * den) + ac * (vc * den);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let id = gid.x + gid.y * nwg.x * 64u;
  let n = S.dims.x * S.dims.y * S.dims.z;
  if (id >= n) { return; }
  let v = vec3u(id % S.dims.x, (id / S.dims.x) % S.dims.y, id / (S.dims.x * S.dims.y));
  let p = S.lo.xyz + (vec3f(v) + 0.5) * S.cell.xyz;
  var best = 1e30;
  var wind = 0.0;
  for (var t = 0u; t < S.dims.w; t = t + 1u) {
    let a = tris[3u * t].xyz; let b = tris[3u * t + 1u].xyz; let c = tris[3u * t + 2u].xyz;
    let q = closest(p, a, b, c);
    best = min(best, dot(p - q, p - q));
    // solid angle of the triangle seen from p (Van Oosterom & Strackee)
    let ra = a - p; let rb = b - p; let rc = c - p;
    let la = length(ra); let lb = length(rb); let lc = length(rc);
    let num = dot(ra, cross(rb, rc));
    let den = la * lb * lc + dot(ra, rb) * lc + dot(rb, rc) * la + dot(rc, ra) * lb;
    wind = wind + 2.0 * atan2(num, den);
  }
  // generalized winding number: ~1 inside, ~0 outside, robust to holes
  let inside = abs(wind) / 12.566370614 > 0.5;
  sdf[id] = select(1.0, -1.0, inside) * sqrt(best);
}`;

/** Builds a mesh's distance field (encoded now, ready when the queue gets there). `res` is the
 * voxel count along the longest axis; big meshes get fewer voxels (the build is voxels x
 * triangles). */
export function buildMeshSdf(device: GPUDevice, mesh: Mesh, res = 64): MeshSdf {
  const m = normalizeMesh(mesh);
  const triCount = m.indices.length / 3;
  const r = triCount > 40000 ? Math.min(res, 40) : triCount > 15000 ? Math.min(res, 52) : res;
  const pad = 0.08;
  const size = m.extent.map((e) => e + 2 * pad) as [number, number, number];
  const cell = Math.max(...size) / r;
  const dims = size.map((s) => Math.max(4, Math.ceil(s / cell))) as [number, number, number];
  const lo = size.map((s, a) => -0.5 * m.extent[a]! - pad - (dims[a]! * cell - s) / 2) as [number, number, number];
  const fullSize = dims.map((d) => d * cell) as [number, number, number];
  const tris = new Float32Array(triCount * 12);
  for (let t = 0; t < triCount; t++) for (let k = 0; k < 3; k++) {
    const vi = m.indices[t * 3 + k]! * 3;
    tris.set([m.positions[vi]!, m.positions[vi + 1]!, m.positions[vi + 2]!, 0], (t * 3 + k) * 4);
  }
  const triBuf = device.createBuffer({ size: Math.max(16, tris.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "mesh triangles" });
  device.queue.writeBuffer(triBuf, 0, tris);
  const n = dims[0] * dims[1] * dims[2];
  const buffer = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, label: "mesh sdf" });
  const params = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "mesh sdf params" });
  const pd = new ArrayBuffer(48);
  new Uint32Array(pd, 0, 4).set([...dims, triCount]);
  new Float32Array(pd, 16, 8).set([...lo, 0, cell, cell, cell, 0]);
  device.queue.writeBuffer(params, 0, pd);
  const pipeline = computePipeline(device, SDF_WGSL, "mesh sdf");
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [params, triBuf, buffer].map((b, binding) => ({ binding, resource: { buffer: b } })) });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass({ label: "mesh sdf" });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  const groups = Math.ceil(n / 64);
  pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
  pass.end();
  device.queue.submit([enc.finish()]);
  // the queue keeps them alive until the work is done
  triBuf.destroy();
  params.destroy();
  return { buffer, dims, lo, size: fullSize, extent: m.extent, mesh: m };
}

/** Rotation matrix (column-major 3x3 as rows of R) from Euler angles x, then y, then z. */
export function rotationMatrix([rx, ry, rz]: readonly [number, number, number]): number[][] {
  const cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry), cz = Math.cos(rz), sz = Math.sin(rz);
  const X = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]], Y = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], Z = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]];
  const mul = (a: number[][], b: number[][]) => a.map((r) => [0, 1, 2].map((c) => r[0]! * b[0]![c]! + r[1]! * b[1]![c]! + r[2]! * b[2]![c]!));
  return mul(Z, mul(Y, X));
}

/**
 * WGSL for kernels that see objects: the uniform `O` (struct Objects) and the distance fields
 * `objSdf` (array<f32>), declared at the given bindings. Positions are world metres.
 *   objDist(i, pw) -> f32   signed distance to object i (m)
 *   objVel(i, pw) -> vec3f  its surface velocity there (m/s)
 * Object fields: a = centre xyz, size | r0..r2 = world->local rotation rows; .w = mode, sdf
 * offset, bounding radius (m) | lo = sdf box min (local), nx | sz = sdf box size, ny |
 * vel = m/s, nz | ang = rad/s, - | emit = fuel, temperature, shell (m), smoke.
 */
export function objectsWgsl(uniformBinding: number, sdfBinding: number | null): string {
  const head = /* wgsl */ `
struct Obj { a: vec4f, r0: vec4f, r1: vec4f, r2: vec4f, lo: vec4f, sz: vec4f, vel: vec4f, ang: vec4f, emit: vec4f, _p: vec4f }
struct Objects { count: vec4f, list: array<Obj, ${MAX_OBJECTS}> }
@group(0) @binding(${uniformBinding}) var<uniform> O: Objects;
fn objCount() -> u32 { return u32(O.count.x); }
fn objMode(i: u32) -> u32 { return u32(O.list[i].r0.w + 0.5); }
fn objNear(i: u32, pw: vec3f, margin: f32) -> bool { return distance(pw, O.list[i].a.xyz) < O.list[i].r2.w + margin; }
fn objVel(i: u32, pw: vec3f) -> vec3f { let o = O.list[i]; return o.vel.xyz + cross(o.ang.xyz, pw - o.a.xyz); }
`;
  if (sdfBinding === null) return head;
  return head + /* wgsl */ `
@group(0) @binding(${sdfBinding}) var<storage, read> objSdf: array<f32>;
fn objSdfAt(o: Obj, v: vec3i) -> f32 {
  let d = vec3i(i32(o.lo.w), i32(o.sz.w), i32(o.vel.w));
  let c = clamp(v, vec3i(0), d - 1);
  return objSdf[u32(o.r1.w) + u32(c.x + d.x * (c.y + d.y * c.z))];
}
fn objDist(i: u32, pw: vec3f) -> f32 {
  let o = O.list[i];
  let rel = pw - o.a.xyz;
  let pl = vec3f(dot(o.r0.xyz, rel), dot(o.r1.xyz, rel), dot(o.r2.xyz, rel)) / o.a.w;
  let dims = vec3f(o.lo.w, o.sz.w, o.vel.w);
  let g = (pl - o.lo.xyz) / o.sz.xyz * dims - 0.5;
  let gc = clamp(g, vec3f(0.0), dims - 1.0);
  // beyond the field's box: at least the distance to the box
  let outside = length((g - gc) * o.sz.xyz / dims);
  let b = vec3i(floor(gc));
  let t = gc - vec3f(b);
  let v = mix(mix(mix(objSdfAt(o, b), objSdfAt(o, b + vec3i(1, 0, 0)), t.x), mix(objSdfAt(o, b + vec3i(0, 1, 0)), objSdfAt(o, b + vec3i(1, 1, 0)), t.x), t.y),
              mix(mix(objSdfAt(o, b + vec3i(0, 0, 1)), objSdfAt(o, b + vec3i(1, 0, 1)), t.x), mix(objSdfAt(o, b + vec3i(0, 1, 1)), objSdfAt(o, b + vec3i(1, 1, 1)), t.x), t.y), t.z);
  return (v + outside) * o.a.w;
}
`;
}

/** The wood fuel an object's interior lays down (dry kg/m^3 per cell at full cover). */
export const OBJECT_WOOD_DENSITY = WOOD_DENSITY;
