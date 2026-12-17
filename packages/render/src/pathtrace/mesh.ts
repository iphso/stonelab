// Triangle meshes in the path tracer: instanced BVHs (geometry/bvh.ts) on the GPU, a weathered
// painted-steel material, and a GGX + Lambert BRDF.
//
// Buffers (bound by FirePathTracer at 11, 12, 13):
//   mNodes  2 vec4f per BVH node, every mesh's nodes back to back (child and leaf indices are local
//           to the mesh; an instance carries its mesh's node and triangle bases)
//   mTris   7 vec4f per triangle, in BVH leaf order: v0 + material, e1 + w.y, e2 + w.z, the three
//           vertex normals each with pack2x16unorm(wear, cavity) in w, then a + w.x: its rigid
//           velocity field v(p) = a + w x p in object space (zero for still meshes)
//   mInst   a header of 3 vec4f (count, moving-instance mask, their top speed; all instances' world bounds),
//           then 8 vec4f per instance:
//           world -> object rows (3), object bounds lo + node base, hi + triangle base,
//           paint rgb + seed, rust, dirt, fade, height
//
// Instances are tested one by one against their world bounds (a few dozen containers), then their
// BVH is walked in object space (the ray carried through the inverse transform; t is unchanged).
//
// Motion blur: a moving instance's triangles (flying debris) are met where they are at the path's moment
// in the shutter (blurT, as the gas is), each vertex carried along its triangle's rigid motion (first
// order); its boxes grow by its top speed x |blurT| so nothing slips out of them.
import { buildBvh, bakeCavity, type Bvh } from "../geometry/bvh.js";
import type { Mesh } from "../geometry/mesh.js";
import { shippingContainer } from "../geometry/container.js";
import { brickBuilding, blastPlan, blastPieces, blastStatics, buildingHeight, intactBlastWindows, MILL, type Blast, type BlastPlan, type BuildingMesh, type BuildingSpec } from "../geometry/building.js";
import type { Piece } from "../geometry/shatter.js";
import { DebrisSim, type Gas } from "../geometry/debris.js";
import { MeshBuilder } from "../geometry/mesh.js";
import { NOISE_WGSL } from "../geometry/noise.wgsl.js";

/** A shipping container in the set (see geometry/container.ts). */
export interface ContainerProp {
  /** Footprint centre (x, z, m, world) and turn about y (degrees). */
  at: [number, number];
  yaw?: number;
  /** Raised off the ground (m): a stacked container sits at 2.591 (or 2.896 on a high cube). */
  lift?: number;
  length?: 20 | 40;
  highCube?: boolean;
  /** Paint colour (linear). */
  color?: [number, number, number];
  /** Variant: dents, bowing and the weathering pattern. */
  seed?: number;
  /** Weathering, 0..1 each: rust (edges, seams, streaks), dirt (low down and in creases), sun fade. */
  rust?: number;
  dirt?: number;
  fade?: number;
}

const INST_VEC4 = 8;
const HEADER_VEC4 = 3;
export const MAX_MESH_INSTANCES = 128;

/** The brick mill (geometry/building.ts), optionally with a blast: a storey's windows blown out at the
 * blast plan's times, glass and sashes thrown as debris, soot climbing the brick above them. */
export interface BuildingProp {
  /** Where the building frame's origin (front-left corner at the pavement) sits (x, z, m, world) and its turn
   * about y (degrees). */
  at: [number, number];
  yaw?: number;
  /** Sash paint (linear). */
  paint?: [number, number, number];
  seed?: number;
  blast?: Blast;
  /** The glass's launch speed at a blasted window's middle (m/s): the pressure pulse's impulse over its mass
   * per area. */
  speed?: number;
  /** Weathering 0..1: grime and runs on the brick. */
  dirt?: number;
}

/** A mesh with its BVH, ready to instance. */
export interface Built { mesh: Mesh; bvh: Bvh; nodeBase: number; triBase: number; lo: number[]; hi: number[]; /** top vertex speed (m/s; 0 still) */ speed: number }

export function prepareMesh(mesh: Mesh, cavity = true): Built {
  const bvh = buildBvh(mesh);
  if (cavity) bakeCavity(mesh, bvh, 0.12, 16);
  const f = new Float32Array(bvh.nodes);
  return { mesh, bvh, nodeBase: 0, triBase: 0, lo: [f[0]!, f[1]!, f[2]!], hi: [f[4]!, f[5]!, f[6]!], speed: topSpeed(mesh) };
}

/** The fastest any vertex moves under its triangle's rigid motion v(p) = a + w x p (m/s). */
export function topSpeed(mesh: Mesh): number {
  const M = mesh.motion, P = mesh.positions, I = mesh.indices;
  if (!M) return 0;
  let top = 0;
  for (let t = 0; t < I.length / 3; t++) {
    const a0 = M[6 * t]!, a1 = M[6 * t + 1]!, a2 = M[6 * t + 2]!, w0 = M[6 * t + 3]!, w1 = M[6 * t + 4]!, w2 = M[6 * t + 5]!;
    if (!(a0 || a1 || a2 || w0 || w1 || w2)) continue;
    for (let k = 0; k < 3; k++) {
      const i = I[3 * t + k]!, x = P[3 * i]!, y = P[3 * i + 1]!, z = P[3 * i + 2]!;
      top = Math.max(top, Math.hypot(a0 + w1 * z - w2 * y, a1 + w2 * x - w0 * z, a2 + w0 * y - w1 * x));
    }
  }
  return top;
}

/** One placed instance: a turn about y and a translation, and its 12 material parameters (paint rgb, seed;
 * weathering x4; an extra vec4 per material family). */
export interface Placed { built: Built; at: [number, number, number]; yaw: number; params: number[] }

/** World (x, y, z) -> the gas there (velocity m/s, density kg/m^3 into out[0..3]); see debris.ts's Gas. */
export type WorldGas = (t: number, x: number, y: number, z: number, out: Float64Array) => void;

/** The building's meshes: static (cached by the caller) and, with a blast, the plan and the debris, flown as
 * rigid bodies (geometry/debris.ts) in the building frame. */
export class BuildingSet {
  readonly bm: BuildingMesh;
  readonly built: Built;
  readonly plan: BlastPlan | null;
  readonly pieces: Piece[];
  readonly debris: DebrisSim | null;
  constructor(readonly prop: BuildingProp, readonly spec: BuildingSpec = MILL) {
    this.bm = brickBuilding(spec, prop.blast);
    this.built = prepareMesh(this.bm.mesh);
    this.plan = prop.blast ? blastPlan(spec, prop.blast) : null;
    this.pieces = this.plan ? blastPieces(this.bm, this.plan, prop.speed ?? 14, prop.seed ?? 5) : [];
    this.debris = prop.blast && this.pieces.length ? new DebrisSim(this.pieces, blastStatics(spec, this.bm, prop.blast)) : null;
  }
  /** Fly the debris to sim time t through `gas` (world frame; default still air). Forward only. */
  advance(t: number, gas?: WorldGas): void {
    if (!this.debris) return;
    if (!gas) { this.debris.advance(t); return; }
    // building frame -> world: turn by yaw about y, then move to `at`; the gas's velocity back the other way
    const a = ((this.prop.yaw ?? 0) * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a), [ax, az] = this.prop.at;
    const local: Gas = (tt, x, y, z, o) => {
      gas(tt, c * x + s * z + ax, y, -s * x + c * z + az, o);
      const vx = o[0]!, vz = o[2]!;
      o[0] = c * vx - s * vz; o[2] = s * vx + c * vz;
    };
    this.debris.advance(t, local);
  }
  /** The debris's hard knocks since the last call, in the world frame (masonry raises dust where it lands). */
  takeImpacts(): { t: number; at: [number, number, number]; dv: number; mass: number }[] {
    if (!this.debris) return [];
    const a = ((this.prop.yaw ?? 0) * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a), [ax, az] = this.prop.at;
    return this.debris.takeImpacts().map((h) => ({ t: h.t, at: [c * h.at[0] + s * h.at[2] + ax, h.at[1], -s * h.at[0] + c * h.at[2] + az], dv: h.dv, mass: h.mass }));
  }
  /** Instance parameters at sim time t: sash paint + seed, (soot, dirt, -, height), the scorched span. */
  params(t: number): number[] {
    const p = this.prop, plan = this.plan;
    let soot = 0, x0 = 0, x1 = 0, y0 = 0;
    if (plan) {
      const first = Math.min(...plan.windows.map((w) => w.breaks));
      soot = Math.min(1, Math.max(0, (t - first) / 2.5));
      x0 = plan.room.x0; x1 = plan.room.x1; y0 = plan.room.sill;
    }
    return [...(p.paint ?? [0.05, 0.12, 0.08]), p.seed ?? 3, soot, p.dirt ?? 0.6, 0, buildingHeight(this.spec), x0, x1, y0, plan ? plan.room.head : 0];
  }
  placed(t: number): Placed {
    return { built: this.built, at: [this.prop.at[0], 0, this.prop.at[1]], yaw: this.prop.yaw ?? 0, params: this.params(t) };
  }
  /** The moving part at t (intact blast windows, then debris), or null. */
  dynamic(t: number): Placed | null {
    if (!this.plan) return null;
    const b = new MeshBuilder();
    b.merge(intactBlastWindows(this.bm, this.plan, t));
    if (this.debris) {
      if (this.debris.t < t) this.advance(t);
      b.merge(this.debris.mesh(t));
    }
    const mesh = b.build();
    if (!mesh.indices.length) return null;
    return { built: prepareMesh(mesh, false), at: [this.prop.at[0], 0, this.prop.at[1]], yaw: this.prop.yaw ?? 0, params: this.params(t) };
  }
}

/** The instances of a set of containers (their meshes built once per variant). */
export function containerPlacements(props: ContainerProp[], cache: Map<string, Built>, log?: (s: string) => void): Placed[] {
  const VARIANTS = 3;
  const out: Placed[] = [];
  for (const p of props) {
    const k = `${p.length ?? 20}${p.highCube ? "hc" : ""}:${(p.seed ?? 0) % VARIANTS}`;
    let b = cache.get(k);
    if (!b) {
      const t0 = performance.now();
      b = prepareMesh(shippingContainer({ length: p.length ?? 20, highCube: p.highCube, seed: 1 + ((p.seed ?? 0) % VARIANTS) }));
      cache.set(k, b);
      log?.(`container mesh ${k}: ${b.mesh.indices.length / 3} triangles, ${b.bvh.nodeCount} nodes, ${(performance.now() - t0).toFixed(0)} ms`);
    }
    out.push({ built: b, at: [p.at[0], p.lift ?? 0, p.at[1]], yaw: p.yaw ?? 0, params: [...(p.color ?? [0.3, 0.06, 0.035]), p.seed ?? 0, p.rust ?? 0.5, p.dirt ?? 0.5, p.fade ?? 0.3, p.highCube ? 2.896 : 2.591, 0, 0, 0, 0] });
  }
  return out;
}

/** The meshes and their instances, packed for the GPU. */
export class MeshScene {
  nodes = new Float32Array(8);
  tris = new Float32Array(24);
  inst = new Float32Array(HEADER_VEC4 * 4);
  count = 0;
  triangles = 0;

  static containers(props: ContainerProp[], log?: (s: string) => void): MeshScene {
    return MeshScene.assemble(containerPlacements(props, new Map(), log));
  }

  /** Pack placed instances (meshes shared between instances are packed once). */
  static assemble(placed: Placed[]): MeshScene {
    const scene = new MeshScene();
    const meshes = [...new Set(placed.map((p) => p.built))];
    scene.pack(meshes);
    const inst: number[] = [];
    const wlo = [Infinity, Infinity, Infinity], whi = [-Infinity, -Infinity, -Infinity];
    const list = placed.slice(0, MAX_MESH_INSTANCES);
    // (the moving ones, by bit, among the first 24: the mask travels as an exact float)
    let mask = 0, speed = 0;
    for (const [k, p] of list.entries()) if (p.built.speed > 0 && k < 24) { mask |= 1 << k; speed = Math.max(speed, p.built.speed); }
    for (const p of list) {
      const b = p.built;
      const a = (p.yaw * Math.PI) / 180;
      const c = Math.cos(a), s = Math.sin(a);
      const t = p.at;
      // object -> world: R_y(a) then translate; world -> object: R_y(-a) (x - t)
      const rows = [
        [c, 0, -s, -(c * t[0] - s * t[2])],
        [0, 1, 0, -t[1]],
        [s, 0, c, -(s * t[0] + c * t[2])],
      ];
      for (const x of [b.lo[0]!, b.hi[0]!]) for (const y of [b.lo[1]!, b.hi[1]!]) for (const z of [b.lo[2]!, b.hi[2]!]) {
        const w = [c * x + s * z + t[0], y + t[1], -s * x + c * z + t[2]];
        for (let k = 0; k < 3; k++) { wlo[k] = Math.min(wlo[k]!, w[k]!); whi[k] = Math.max(whi[k]!, w[k]!); }
      }
      const u32 = new Uint32Array(2);
      const f32 = new Float32Array(u32.buffer);
      u32[0] = b.nodeBase; u32[1] = b.triBase;
      inst.push(...rows[0]!, ...rows[1]!, ...rows[2]!);
      inst.push(b.lo[0]!, b.lo[1]!, b.lo[2]!, f32[0]!, b.hi[0]!, b.hi[1]!, b.hi[2]!, f32[1]!);
      for (let k = 0; k < 12; k++) inst.push(p.params[k] ?? 0);
    }
    scene.count = list.length;
    scene.inst = new Float32Array([scene.count, mask, speed, 0, ...wlo, 0, ...whi, 0, ...inst]);
    if (!scene.count) scene.inst.fill(0);
    return scene;
  }

  private pack(meshes: Built[]): void {
    let nn = 0, nt = 0;
    for (const b of meshes) { b.nodeBase = nn; b.triBase = nt; nn += b.bvh.nodeCount; nt += b.mesh.indices.length / 3; }
    this.triangles = nt;
    this.nodes = new Float32Array(Math.max(nn, 1) * 8);
    this.tris = new Float32Array(Math.max(nt, 1) * 28);
    const tu = new Uint32Array(this.tris.buffer);
    for (const b of meshes) {
      this.nodes.set(new Float32Array(b.bvh.nodes), b.nodeBase * 8);
      const m = b.mesh, P = m.positions, N = m.normals;
      const pack = (w: number, c: number) => (Math.round(Math.min(Math.max(w, 0), 1) * 65535) | (Math.round(Math.min(Math.max(c, 0), 1) * 65535) << 16)) >>> 0;
      for (let s = 0; s < b.bvh.order.length; s++) {
        const t = b.bvh.order[s]!;
        const i = [m.indices[3 * t]!, m.indices[3 * t + 1]!, m.indices[3 * t + 2]!];
        const o = (b.triBase + s) * 28;
        const v = (k: number, q: number) => P[3 * i[k]! + q]!;
        this.tris.set([v(0, 0), v(0, 1), v(0, 2), m.materials[t]!], o);
        const mo = m.motion, q = 6 * t;
        const mv = (k: number) => (mo ? mo[q + k]! : 0);
        this.tris.set([v(1, 0) - v(0, 0), v(1, 1) - v(0, 1), v(1, 2) - v(0, 2), mv(4)], o + 4);
        this.tris.set([v(2, 0) - v(0, 0), v(2, 1) - v(0, 1), v(2, 2) - v(0, 2), mv(5)], o + 8);
        this.tris.set([mv(0), mv(1), mv(2), mv(3)], o + 24);
        for (let k = 0; k < 3; k++) {
          this.tris.set([N[3 * i[k]!]!, N[3 * i[k]! + 1]!, N[3 * i[k]! + 2]!], o + 12 + 4 * k);
          tu[o + 12 + 4 * k + 3] = pack(m.wear[i[k]!]!, m.cavity[i[k]!]!);
        }
      }
    }
  }
}

/** GPU side: the three storage buffers, rebuilt when the scene changes. */
export class MeshBuffers {
  nodes: GPUBuffer;
  tris: GPUBuffer;
  inst: GPUBuffer;
  constructor(private readonly device: GPUDevice) {
    this.nodes = this.make(32, "mesh nodes");
    this.tris = this.make(112, "mesh triangles");
    this.inst = this.make(HEADER_VEC4 * 16, "mesh instances");
    device.queue.writeBuffer(this.inst, 0, new Float32Array(HEADER_VEC4 * 4));
  }
  private make(size: number, label: string): GPUBuffer {
    return this.device.createBuffer({ size: Math.max(size, 32), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label });
  }
  /** Upload; returns true when buffers were replaced (bind groups must be rebuilt). */
  upload(s: MeshScene): boolean {
    let fresh = false;
    const fit = (buf: GPUBuffer, data: Float32Array, label: string): GPUBuffer => {
      if (buf.size >= data.byteLength) return buf;
      buf.destroy();
      fresh = true;
      return this.make(data.byteLength, label);
    };
    this.nodes = fit(this.nodes, s.nodes, "mesh nodes");
    this.tris = fit(this.tris, s.tris, "mesh triangles");
    this.inst = fit(this.inst, s.inst, "mesh instances");
    this.device.queue.writeBuffer(this.nodes, 0, s.nodes);
    this.device.queue.writeBuffer(this.tris, 0, s.tris);
    this.device.queue.writeBuffer(this.inst, 0, s.inst);
    return fresh;
  }
}

/** WGSL: bindings, ray queries, the container material and the surface BRDF. Needs `rand()` and `blurT`.
 * The three buffers sit at bindings `base`, +1, +2 (MESH_WGSL: 11, as FirePathTracer binds them). */
export function meshWgsl(base = 11): string {
  return /* wgsl */ `
@group(0) @binding(${base}) var<storage, read> mNodes: array<vec4f>;
@group(0) @binding(${base + 1}) var<storage, read> mTris: array<vec4f>;
@group(0) @binding(${base + 2}) var<storage, read> mInst: array<vec4f>;
${MESH_LIB_WGSL}`;
}

const MESH_LIB_WGSL = /* wgsl */ `
${NOISE_WGSL}
const MI = ${INST_VEC4}u;
const MH = ${HEADER_VEC4}u;
var<private> mHitInst: u32;
var<private> mHitTri: u32;
var<private> mHitUV: vec2f;

fn mBoxT(ro: vec3f, inv: vec3f, lo: vec3f, hi: vec3f, tMax: f32) -> f32 {
  let a = (lo - ro) * inv;
  let b = (hi - ro) * inv;
  let tn = max(max(min(a.x, b.x), min(a.y, b.y)), max(min(a.z, b.z), 0.0));
  let tf = min(min(max(a.x, b.x), max(a.y, b.y)), min(max(a.z, b.z), tMax));
  return select(1e30, tn, tn <= tf);
}

// the nearest hit within tMax in instance i (object-space ray ro, rd); any = stop at the first hit
// (pad > 0: the instance moves; its triangles are taken at blurT and its boxes grown by pad)
fn mTrace(i: u32, ro: vec3f, rd: vec3f, tMax: f32, any: bool, pad: f32) -> f32 {
  let base = MH + MI * i;
  let nb = bitcast<u32>(mInst[base + 3u].w);
  let tb = bitcast<u32>(mInst[base + 4u].w);
  let inv = 1.0 / rd;
  var best = tMax;
  var stack: array<u32, 40>;
  var sp = 0u;
  var n = 0u;
  loop {
    let a = mNodes[2u * (nb + n)];
    let b = mNodes[2u * (nb + n) + 1u];
    let cnt = bitcast<u32>(b.w);
    let first = bitcast<u32>(a.w);
    if (cnt > 0u) {
      for (var s = first; s < first + cnt; s = s + 1u) {
        let o = 7u * (tb + s);
        let v0 = mTris[o];
        let E1 = mTris[o + 1u];
        let E2 = mTris[o + 2u];
        var p0 = v0.xyz;
        var e1 = E1.xyz;
        var e2 = E2.xyz;
        if (pad > 0.0) {
          let m6 = mTris[o + 6u];
          let w = vec3f(m6.w, E1.w, E2.w);
          p0 = p0 + (m6.xyz + cross(w, p0)) * blurT;
          e1 = e1 + cross(w, e1) * blurT;
          e2 = e2 + cross(w, e2) * blurT;
        }
        let pv = cross(rd, e2);
        let det = dot(e1, pv);
        if (abs(det) < 1e-12) { continue; }
        let id = 1.0 / det;
        let tv = ro - p0;
        let u = dot(tv, pv) * id;
        if (u < 0.0 || u > 1.0) { continue; }
        let qv = cross(tv, e1);
        let v = dot(rd, qv) * id;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(e2, qv) * id;
        // (shadow rays go through glass: a thin pane passes most of the light)
        if (any && (u32(v0.w + 0.5) == 11u || u32(v0.w + 0.5) == 19u)) { continue; }
        if (t > 1e-4 && t < best) {
          best = t;
          mHitInst = i;
          mHitTri = tb + s;
          mHitUV = vec2f(u, v);
          if (any) { return best; }
        }
      }
    } else {
      // children: visit the nearer first
      let c0 = nb + first;
      let l0 = mNodes[2u * c0]; let h0 = mNodes[2u * c0 + 1u];
      let l1 = mNodes[2u * c0 + 2u]; let h1 = mNodes[2u * c0 + 3u];
      let t0 = mBoxT(ro, inv, l0.xyz - pad, h0.xyz + pad, best);
      let t1 = mBoxT(ro, inv, l1.xyz - pad, h1.xyz + pad, best);
      if (t0 < 1e29 && t1 < 1e29) {
        let near = select(first + 1u, first, t0 <= t1);
        let far = select(first, first + 1u, t0 <= t1);
        if (sp < 40u) { stack[sp] = far; sp = sp + 1u; }
        n = near;
        continue;
      }
      if (t0 < 1e29) { n = first; continue; }
      if (t1 < 1e29) { n = first + 1u; continue; }
    }
    if (sp == 0u) { break; }
    sp = sp - 1u;
    n = stack[sp];
  }
  return best;
}

// how far instance i's triangles may have moved by this path's moment in the shutter (0: still)
fn mPad(i: u32) -> f32 {
  if (i >= 24u || ((u32(mInst[0].y) >> i) & 1u) == 0u) { return 0.0; }
  return mInst[0].z * abs(blurT);
}

fn mToObj(i: u32, p: vec3f, w: f32) -> vec3f {
  let base = MH + MI * i;
  let h = vec4f(p, w);
  return vec3f(dot(mInst[base], h), dot(mInst[base + 1u], h), dot(mInst[base + 2u], h));
}

// nearest mesh hit along ro + t rd within tMax (1e30 for none); sets mHitInst, mHitTri, mHitUV
fn meshHit(ro: vec3f, rd: vec3f, tMax: f32) -> f32 {
  let n = u32(mInst[0].x);
  if (n == 0u) { return 1e30; }
  let inv = 1.0 / rd;
  let wp = mInst[0].z * abs(blurT);
  if (mBoxT(ro, inv, mInst[1].xyz - wp, mInst[2].xyz + wp, tMax) > 1e29) { return 1e30; }
  var best = tMax;
  for (var i = 0u; i < n; i = i + 1u) {
    let base = MH + MI * i;
    let oro = mToObj(i, ro, 1.0);
    let ord = mToObj(i, rd, 0.0);
    let pad = mPad(i);
    if (mBoxT(oro, 1.0 / ord, mInst[base + 3u].xyz - pad, mInst[base + 4u].xyz + pad, best) > 1e29) { continue; }
    best = mTrace(i, oro, ord, best, false, pad);
  }
  return select(1e30, best, best < tMax);
}

fn meshOccluded(ro: vec3f, rd: vec3f, tMax: f32) -> bool {
  let n = u32(mInst[0].x);
  if (n == 0u) { return false; }
  let inv = 1.0 / rd;
  let wp = mInst[0].z * abs(blurT);
  if (mBoxT(ro, inv, mInst[1].xyz - wp, mInst[2].xyz + wp, tMax) > 1e29) { return false; }
  for (var i = 0u; i < n; i = i + 1u) {
    let base = MH + MI * i;
    let oro = mToObj(i, ro, 1.0);
    let ord = mToObj(i, rd, 0.0);
    let pad = mPad(i);
    if (mBoxT(oro, 1.0 / ord, mInst[base + 3u].xyz - pad, mInst[base + 4u].xyz + pad, tMax) > 1e29) { continue; }
    if (mTrace(i, oro, ord, tMax, true, pad) < tMax) { return true; }
  }
  return false;
}

// is the last hit a pane of glass?
fn meshHitGlass() -> bool { let m = u32(mTris[7u * mHitTri].w + 0.5); return m == 11u || m == 19u; }

// the world velocity (m/s) of the point p on the last hit (its triangle's rigid motion, turned to the world)
fn meshVelocity(p: vec3f) -> vec3f {
  let i = mHitInst;
  let base = MH + MI * i;
  let o = 7u * mHitTri;
  let m = mTris[o + 6u];
  let w = vec3f(m.w, mTris[o + 1u].w, mTris[o + 2u].w);
  let po = mToObj(i, p, 1.0);
  let v = m.xyz + cross(w, po);
  return mInst[base].xyz * v.x + mInst[base + 1u].xyz * v.y + mInst[base + 2u].xyz * v.z;
}

struct Surf {
  alb: vec3f,   // diffuse albedo
  f0: vec3f,    // specular reflectance at normal incidence
  rough: f32,   // GGX alpha = rough^2
  n: vec3f,     // shading normal, facing the incoming ray
  ng: vec3f,    // geometric normal, same side
  glass: f32,   // 1: a thin pane (Fresnel mirror or straight through, alb = its transmission)
}

// fBm stretched to fill 0..1 (raw gradient-noise fBm has a standard deviation near 0.15)
fn mFbm(p: vec3f, seed: i32, oct: i32) -> f32 { return clamp(0.5 + 1.7 * rFbm3(seed, p, oct), 0.0, 1.0); }

// the container material at the last hit: painted steel weathered by edge wear, rust (edges, seams
// and streaks run down from them), dirt low down and in creases, sun fade; hardware, rubber, the
// underside and the data plate
fn meshSurface(p: vec3f, rd: vec3f) -> Surf {
  let i = mHitInst;
  let base = MH + MI * i;
  let o = 7u * mHitTri;
  let v0 = mTris[o];
  let e1 = mTris[o + 1u].xyz;
  let e2 = mTris[o + 2u].xyz;
  let a = mTris[o + 3u]; let b = mTris[o + 4u]; let c = mTris[o + 5u];
  let w = vec3f(1.0 - mHitUV.x - mHitUV.y, mHitUV.x, mHitUV.y);
  let nObj = normalize(a.xyz * w.x + b.xyz * w.y + c.xyz * w.z);
  let wc = unpack2x16unorm(bitcast<u32>(a.w)) * w.x + unpack2x16unorm(bitcast<u32>(b.w)) * w.y + unpack2x16unorm(bitcast<u32>(c.w)) * w.z;
  let wear = wc.x;
  let cav = wc.y;
  let mat = u32(v0.w + 0.5);
  // normals to the world: the transpose of world -> object's rotation part
  let r0 = mInst[base].xyz; let r1 = mInst[base + 1u].xyz; let r2 = mInst[base + 2u].xyz;
  var n = normalize(r0 * nObj.x + r1 * nObj.y + r2 * nObj.z);
  let gObj = cross(e1, e2);
  var ng = normalize(r0 * gObj.x + r1 * gObj.y + r2 * gObj.z);
  if (dot(ng, rd) > 0.0) { ng = -ng; }
  if (dot(n, ng) < 0.0) { n = -n; }
  let po = mToObj(i, p, 1.0);
  let paint = mInst[base + 5u];
  let seed = i32(paint.w) * 17 + 3;
  let wx = mInst[base + 6u];
  let rustAmt = wx.x; let dirtAmt = wx.y; let fadeAmt = wx.z;

  var s: Surf;
  s.n = n; s.ng = ng;
  s.glass = 0.0;
  if (mat >= 20u && mat <= 24u) {
    // masonry debris: each vertex's masks are its rest position on the face (masonry.ts restMask); the face's
    // rest axes in object space follow from how that changes across the triangle
    let q0 = unpack2x16unorm(bitcast<u32>(a.w)) * 40.0;
    let d1 = unpack2x16unorm(bitcast<u32>(b.w)) * 40.0 - q0;
    let d2 = unpack2x16unorm(bitcast<u32>(c.w)) * 40.0 - q0;
    let det = d1.x * d2.y - d2.x * d1.y;
    mRubOK = abs(det) > 1e-6;
    if (mRubOK) {
      mRubT = normalize((e1 * d2.y - e2 * d1.y) / det);
      mRubB = normalize((e2 * d1.x - e1 * d2.x) / det);
    }
  }
  if (mat >= 8u) { return buildingSurface(s, mat, i, po, nObj, wear, cav); }
  s.f0 = vec3f(0.04);
  s.rough = 0.55;
  let H = max(wx.w, 2.0); // the container's height
  let vert = 1.0 - abs(nObj.y);
  // shared weathering fields (object space: they travel with the container)
  let blotch = mFbm(po * vec3f(0.9, 1.4, 0.9), seed, 4);
  let fine = mFbm(po * 9.0, seed + 5, 3);
  let grain = rNoise3(seed + 9, po * 60.0) * 0.5 + 0.5;
  // runs: stretched noise hanging down from the top rail, from the door header and from hardware
  // (cavity marks where water sits); they fade out lower down
  let runN = mFbm(vec3f(po.x * 9.0, po.y * 0.45, po.z * 9.0), seed + 11, 4);
  let fromTop = clamp((H - 0.05 - po.y) / 1.4, 0.0, 1.0);
  let runs = smoothstep(0.5, 0.75, runN + 0.25 * (1.0 - fromTop)) * vert * (1.0 - fromTop * 0.75);
  // rust: worn edges and arrises, seams and creases, runs, the bottom rail; broken up by noise
  let rustN = mFbm(po * 3.0, seed + 21, 4);
  let rustF = mFbm(po * 14.0, seed + 23, 3);
  let bottom = (1.0 - smoothstep(0.08, 0.45, po.y)) * smoothstep(0.35, 0.65, rustN);
  var rust = smoothstep(0.3, 0.8, wear * (0.5 + rustN)) + smoothstep(0.45, 0.9, cav) * smoothstep(0.35, 0.65, rustN) + runs * 0.8 + bottom * 0.9;
  rust = clamp(rust * rustAmt * smoothstep(0.25, 0.6, rustF + 0.3 * rustAmt), 0.0, 1.0);
  // fresh rust is orange, old rust dark brown; runs are thin orange stain rather than scale
  let rustCol = mix(vec3f(0.11, 0.045, 0.02), vec3f(0.42, 0.17, 0.06), fine * fine) * (0.75 + 0.5 * grain);
  // dirt: low down (splash), in creases, on top faces
  let low = 1.0 - smoothstep(0.0, 0.7, po.y);
  var dirt = clamp((low * (0.6 + 0.8 * blotch) + cav * 0.5 + max(nObj.y, 0.0) * 0.5 * blotch) * dirtAmt, 0.0, 1.0);
  let dirtCol = mix(vec3f(0.07, 0.06, 0.05), vec3f(0.16, 0.14, 0.11), fine);

  // touch-up patches: rectangles of newer paint, slightly off colour and glossier, on the walls
  let cellSz = vec2f(0.9, 0.7);
  let along = select(po.x, po.z, abs(nObj.x) > 0.7);
  let cc = floor(vec2f(along, po.y) / cellSz);
  let ph = rHash(i32(cc.x), i32(cc.y), seed, 77);
  let pr = vec4f(f32(ph & 255u), f32((ph >> 8u) & 255u), f32((ph >> 16u) & 255u), f32(ph >> 24u)) / 255.0;
  let lc = fract(vec2f(along, po.y) / cellSz);
  let inPatch = pr.x < 0.22 * fadeAmt * 2.0 && all(abs(lc - vec2f(0.5)) < vec2f(0.15 + 0.3 * pr.y, 0.15 + 0.3 * pr.z)) && vert > 0.5;

  if (mat <= 2u) {
    // paint: blotchy, sun-faded (chalky, rougher), chips at edges through to primer
    var col = paint.rgb * (0.82 + 0.36 * blotch) * (0.9 + 0.2 * fine);
    let faded = col * 0.82 + vec3f(0.022, 0.021, 0.02);
    col = mix(col, faded, clamp(fadeAmt * (0.3 + blotch) * (0.6 + 0.5 * max(nObj.y, 0.0)), 0.0, 1.0));
    s.rough = mix(0.38, 0.72, clamp(fadeAmt * blotch * 1.2, 0.0, 1.0));
    if (inPatch) {
      col = paint.rgb * vec3f(0.85 + 0.3 * pr.w, 0.9 + 0.2 * pr.y, 0.85 + 0.3 * pr.z) * 0.9;
      s.rough = 0.35;
      rust = rust * 0.25;
    }
    let chip = smoothstep(0.5, 0.8, wear * (0.4 + fine)) * select(0.7, 1.0, mat == 2u);
    col = mix(col, vec3f(0.2, 0.19, 0.18), chip * 0.6);
    s.alb = col;
    // dark grime in the runs as well as rust
    s.alb = mix(s.alb, s.alb * 0.55, runs * dirtAmt * 0.6);
  } else if (mat == 3u) {
    // hardware: painted like the body but worn through to galvanised steel more often
    let bare = smoothstep(0.3, 0.7, wear * 0.6 + fine * 0.6);
    s.alb = mix(paint.rgb * (0.85 + 0.3 * blotch), vec3f(0.0), bare);
    s.f0 = mix(vec3f(0.04), vec3f(0.45, 0.45, 0.43) * (0.8 + 0.3 * grain), bare);
    s.rough = mix(0.5, 0.38, bare);
    rust = clamp(rust * 1.4 + cav * 0.4 * rustAmt, 0.0, 1.0);
  } else if (mat == 4u) {
    s.alb = vec3f(0.02); s.rough = 0.7; rust = 0.0;
  } else if (mat == 5u) {
    s.alb = vec3f(0.03, 0.028, 0.025); s.rough = 0.8; rust = rust * 0.5;
  } else if (mat == 6u) {
    // data plate: aluminium, dulled
    s.alb = vec3f(0.0); s.f0 = vec3f(0.6, 0.6, 0.58) * (0.85 + 0.2 * fine); s.rough = 0.35; rust = 0.0;
  } else {
    // markings: white paint, faded and flaking where the base paint chips
    s.alb = vec3f(0.62, 0.62, 0.6) * (0.8 + 0.25 * blotch);
    s.alb = mix(s.alb, s.alb * 0.75 + vec3f(0.04), fadeAmt * blotch);
    let flake = smoothstep(0.75, 0.92, mFbm(po * 30.0, seed + 31, 3) + 0.15 * fadeAmt);
    s.alb = mix(s.alb, paint.rgb, flake);
    s.rough = 0.6;
    s.alb = mix(s.alb, s.alb * 0.55, runs * dirtAmt * 0.6);
  }
  // rust replaces the surface (rough, no gloss), dirt goes over the top
  s.alb = mix(s.alb, rustCol, rust);
  s.f0 = mix(s.f0, vec3f(0.03), rust);
  s.rough = mix(s.rough, 0.9, rust);
  s.alb = mix(s.alb, dirtCol, dirt * 0.75);
  s.rough = mix(s.rough, 0.95, dirt);
  s.f0 = mix(s.f0, vec3f(0.03), dirt);
  // bump: orange peel in the paint, pitting and scale in the rust (a noise gradient, object space)
  let amp = 0.012 + 0.05 * rust;
  let fq = 40.0 + 60.0 * rust;
  let e = 0.5 / fq;
  let n0 = rNoise3(seed + 41, po * fq);
  let gx = rNoise3(seed + 41, (po + vec3f(e, 0.0, 0.0)) * fq) - n0;
  let gy = rNoise3(seed + 41, (po + vec3f(0.0, e, 0.0)) * fq) - n0;
  let gz = rNoise3(seed + 41, (po + vec3f(0.0, 0.0, e)) * fq) - n0;
  var gObjB = vec3f(gx, gy, gz) / 0.5 * amp;
  gObjB = gObjB - nObj * dot(gObjB, nObj);
  let gW = r0 * gObjB.x + r1 * gObjB.y + r2 * gObjB.z;
  s.n = normalize(s.n - gW * sign(dot(s.n, n)));
  if (dot(s.n, s.ng) < 0.05) { s.n = s.ng; }
  return s;
}


// --- the brick mill (geometry/building.ts): materials 8..17. Instance: paint = sash paint + seed;
// wx = (soot 0..1 over time, dirt, -, height); ex = the scorched span (x0, x1 along the front, sill, head).
fn mHash4(a: i32, b: i32, seed: i32, salt: i32) -> vec4f {
  let h = rHash(a, b, seed, salt);
  return vec4f(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u), f32(h >> 24u)) / 255.0;
}
struct WallBrick { col: vec3f, mortar: f32, edge: vec2f, rough: f32 }
// common bond: stretchers, a header course every sixth; 213 x 67 mm on centres, 10 mm joints. (u, v) on the
// wall, returns the colour, the mortar mask and a tilt toward the nearest joint (the brick's rounded arris)
fn wallBrick(u: f32, v: f32, seed: i32, infill: bool) -> WallBrick {
  var b: WallBrick;
  let ch = 0.0667; let bl = 0.213; let jw = 0.010;
  let ci = floor(v / ch);
  let row = i32(ci);
  let header = ((row % 6) + 6) % 6 == 0;
  let len = select(bl, bl * 0.5, header);
  let off = select(f32(((row % 2) + 2) % 2) * 0.5 * bl, 0.25 * bl, header);
  let uu = u + off;
  let bi = floor(uu / len);
  let lu = uu - bi * len;
  let lv = v - ci * ch;
  let r = mHash4(i32(bi), row, seed, 5);
  b.mortar = select(0.0, 1.0, lu < jw || lv < jw);
  // distance into the brick from each joint, for the arris
  let eu0 = lu - jw; let eu1 = len - lu; let ev0 = lv - jw; let ev1 = ch - lv;
  let k = 0.005;
  b.edge = vec2f((1.0 - smoothstep(0.0, k, eu0)) - (1.0 - smoothstep(0.0, k, eu1)), (1.0 - smoothstep(0.0, k, ev0)) - (1.0 - smoothstep(0.0, k, ev1)));
  var col = mix(vec3f(0.27, 0.075, 0.042), vec3f(0.40, 0.15, 0.078), r.x) * (0.78 + 0.4 * r.y);
  if (r.z < 0.08) { col = vec3f(0.09, 0.045, 0.032) * (0.8 + 0.5 * r.w); }       // clinkers
  else if (r.z > 0.95) { col = vec3f(0.46, 0.24, 0.15) * (0.85 + 0.3 * r.w); }  // a soft salmon brick
  if (header) { col = col * 0.82; }                                              // fired harder at the ends
  if (infill) { col = mix(vec3f(0.36, 0.14, 0.07), vec3f(0.44, 0.19, 0.1), r.x) * (0.9 + 0.2 * r.y); }
  // firing flash: one end darker
  col = col * (0.85 + 0.3 * mix(lu / len, 1.0 - lu / len, step(0.5, r.w)) * r.z);
  b.col = col;
  b.rough = 0.82 + 0.1 * r.y;
  return b;
}

// masonry debris at the last hit: its face's rest axes (object space), if the triangle gave them
var<private> mRubT: vec3f;
var<private> mRubB: vec3f;
var<private> mRubOK: bool;

fn buildingSurface(s0: Surf, mat0: u32, i: u32, po0: vec3f, nObj0: vec3f, wear: f32, cav0: f32) -> Surf {
  var s = s0;
  var mat = mat0; var po = po0; var nObj = nObj0; var cav = cav0;
  // the material's own frame -> object space: the identity, but for debris (20..24), drawn in its rest frame --
  // the wall it came out of -- from the rest position its vertices carry (masonry.ts)
  var Mt = vec3f(1.0, 0.0, 0.0); var Mb = vec3f(0.0, 1.0, 0.0); var Mn = vec3f(0.0, 0.0, 1.0);
  var rs = vec2f(0.0);
  var fresh = mat == 21u || mat == 23u || mat == 25u;
  if (mat >= 20u && mat <= 24u) {
    rs = vec2f(wear, cav0) * 40.0 - 4.0;
    cav = 0.0;
    po = vec3f(rs, 0.0);
    if (mRubOK) { Mt = mRubT; Mb = mRubB; Mn = nObj0; nObj = vec3f(0.0, 0.0, 1.0); }
    if (mat == 20u) { mat = 8u; }
    else if (mat == 24u) { mat = 12u; po = vec3f(rs, -0.5); }
    else if (mat == 22u) { mat = 9u; }
  }
  let base = MH + MI * i;
  let paint = mInst[base + 5u];
  let wx = mInst[base + 6u];
  let ex = mInst[base + 7u];
  let seed = i32(paint.w) * 31 + 7;
  let soot = select(wx.x, 0.0, fresh); let dirtAmt = select(wx.y, 0.35 * wx.y, fresh); let H = max(wx.w, 4.0);
  let r0 = mInst[base].xyz; let r1 = mInst[base + 1u].xyz; let r2 = mInst[base + 2u].xyz;
  // the wall's (u, v): along the face, up
  let side = abs(nObj.x) > abs(nObj.z);
  var u = select(po.x, -po.z, side);
  var v = po.y;
  var tu = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0), side);
  var tv = vec3f(0.0, 1.0, 0.0);
  if (abs(nObj.y) > 0.7) { u = po.x; v = po.z; tv = vec3f(0.0, 0.0, 1.0); }
  let blotch = mFbm(po * vec3f(0.35, 0.5, 0.35), seed, 4);
  let fine = mFbm(po * 7.0, seed + 5, 3);
  // runs: stretched noise down the walls, from sills and the cornice
  let runN = mFbm(vec3f(u * 5.0, v * 0.25, 0.0), seed + 11, 4);
  let runs = smoothstep(0.55, 0.8, runN) * (1.0 - abs(nObj.y));
  let low = 1.0 - smoothstep(0.0, 2.2, po.y);
  // soot over the blown-out windows: plumes climbing from each opening, spreading and fading upward
  var sootM = 0.0;
  if (soot > 0.0 && (nObj.z > 0.5 || (po.z > -0.6 && po.y > ex.z - 0.3))) {
    let inX = smoothstep(ex.x - 1.2, ex.x + 0.4, po.x) * (1.0 - smoothstep(ex.y - 0.4, ex.y + 1.2, po.x));
    let above = po.y - ex.w;
    let climb = select(0.6 * (1.0 - smoothstep(0.0, 0.8, -above)), exp(-above / (2.5 + 3.0 * soot)), above > 0.0);
    let sn = mFbm(vec3f(po.x * 0.9, po.y * 0.35, po.z), seed + 61, 4);
    sootM = clamp(soot * inX * climb * (0.5 + 1.1 * sn), 0.0, 1.0);
  }
  var bump = vec3f(0.0);
  s.f0 = vec3f(0.035);
  if (mat == 8u || mat == 15u || mat == 16u) {
    let b = wallBrick(u, v, seed, mat == 15u);
    var col = b.col * (0.85 + 0.3 * fine);
    let mortarCol = vec3f(0.36, 0.34, 0.30) * (0.75 + 0.4 * fine);
    col = mix(col, mortarCol, b.mortar);
    s.rough = mix(b.rough, 0.95, b.mortar);
    // efflorescence: salts low down and under the cornice
    let eff = smoothstep(0.62, 0.85, mFbm(po * 1.6, seed + 17, 4)) * (low + smoothstep(H - 0.8, H, po.y) * (1.0 - smoothstep(H, H + 0.4, po.y)));
    col = mix(col, vec3f(0.5, 0.48, 0.44), eff * 0.5);
    if (mat == 16u) {
      // a painted sign, mostly weathered off: the paint holds on the brick faces, not the joints
      let keep = smoothstep(0.35, 0.65, mFbm(po * 4.0, seed + 23, 4)) * (1.0 - b.mortar * 0.7);
      col = mix(col, vec3f(0.55, 0.53, 0.48), keep * 0.75);
    }
    // the mortar is raked back: the brick's arris rolls toward it
    bump = (tu * b.edge.x + tv * b.edge.y) * 0.5 * (1.0 - b.mortar);
    s.alb = col;
  } else if (fresh) {
    // broken brickwork: the brick's body (brighter than its weathered face; now and then a clinker's dark core)
    // and lime mortar. A section across the courses (or a hole's end in the wall) shows them in bands; a joint
    // it came away along is mostly mortar with brick showing through.
    var st = rs;
    var section = mat == 21u;
    if (mat == 25u) {
      // still in the wall: the face's own coordinates, from its normal
      if (abs(nObj.x) > 0.5) { st = vec2f(po.z, po.y); section = true; }
      else if (abs(nObj.y) > 0.5) { st = vec2f(po.x, po.z); }
      else { st = po.xy; }
    }
    let ch = 0.0667;
    let course = floor(st.y / ch);
    let cell = select(vec2f(floor(st.x / 0.213), floor(st.y / 0.11)), vec2f(floor(st.x / 0.11), course), section);
    let r = mHash4(i32(cell.x), i32(cell.y), seed, 13);
    var brick = mix(vec3f(0.25, 0.075, 0.042), vec3f(0.38, 0.14, 0.072), r.x) * (0.8 + 0.3 * r.y);
    if (r.z < 0.06) { brick = vec3f(0.12, 0.06, 0.04) * (0.8 + 0.4 * r.w); }
    let crust = mFbm(vec3f(st * 14.0, 0.5), seed + 71, 3);
    var m = 0.0;
    if (section) {
      let lv = st.y - course * ch;
      m = max(select(0.0, 1.0, lv < 0.011), smoothstep(0.64, 0.78, crust) * 0.8);
      // the bed joint's mortar crumbled back: the brick's arris rolls toward it
      let e = (1.0 - smoothstep(0.011, 0.016, lv)) - (1.0 - smoothstep(0.0, 0.005, ch - lv));
      bump = vec3f(0.0, e * 0.4, 0.0);
    } else {
      m = smoothstep(0.42, 0.66, crust) * 0.85;
    }
    let mortarCol = vec3f(0.36, 0.33, 0.29) * (0.8 + 0.3 * fine);
    s.alb = mix(brick * (0.85 + 0.3 * fine), mortarCol, m);
    s.rough = 0.93;
  } else if (mat == 9u) {
    // brownstone sills, lintels, coping
    s.alb = vec3f(0.36, 0.29, 0.23) * (0.75 + 0.4 * blotch) * (0.85 + 0.3 * fine);
    s.alb = mix(s.alb, vec3f(0.08, 0.07, 0.06), max(nObj.y, 0.0) * 0.5 * blotch + cav * 0.4);
    s.rough = 0.85;
  } else if (mat == 10u) {
    // sash paint, flaking to grey wood
    let peel = smoothstep(0.55, 0.7, mFbm(po * 18.0, seed + 29, 3) + 0.25 * wear);
    let wood = vec3f(0.22, 0.19, 0.15) * (0.8 + 0.4 * rNoise3(seed + 3, vec3f(po.x * 200.0, po.y * 4.0, po.z * 200.0)));
    s.alb = mix(paint.rgb * (0.8 + 0.4 * blotch), wood, peel);
    s.rough = mix(0.55, 0.85, peel);
  } else if (mat == 11u || mat == 19u) {
    // old glass: a thin pane, grimy; alb is what passes. Broken (19), its chipped faces and edges are a
    // spread of tilts: rough > 0 gives it a narrow highlight that looks for the sun and the fire (glints)
    s.glass = 1.0;
    let grime = mFbm(po * 3.0, seed + 41, 3);
    s.alb = vec3f(0.78, 0.82, 0.8) * (1.0 - 0.45 * grime * dirtAmt);
    s.rough = select(0.0, 0.2, mat == 19u);
    s.f0 = vec3f(0.04);
    return s;
  } else if (mat == 12u) {
    // whitewashed brick inside, grimy; burnt black in the blast room once it has gone
    s.alb = vec3f(0.42, 0.40, 0.36) * (0.6 + 0.5 * blotch);
    let inRoom = step(ex.x, po.x) * step(po.x, ex.y) * step(ex.z - 1.0, po.y) * step(po.y, ex.w + 1.0);
    s.alb = mix(s.alb, vec3f(0.02, 0.018, 0.016), inRoom * smoothstep(0.0, 0.3, soot) * (0.7 + 0.3 * fine));
    s.rough = 0.9;
  } else if (mat == 13u) {
    // granite: grey with black and white grains
    let g = rNoise3(seed + 51, po * 260.0);
    s.alb = vec3f(0.3, 0.29, 0.28) * (0.8 + 0.3 * blotch);
    s.alb = mix(s.alb, vec3f(0.05), smoothstep(0.35, 0.6, g));
    s.alb = mix(s.alb, vec3f(0.55), smoothstep(0.35, 0.6, -g));
    s.rough = 0.6;
    s.f0 = vec3f(0.045);
  } else if (mat == 14u) {
    // cast iron, painted black, rusting through
    let rust = smoothstep(0.55, 0.8, mFbm(po * 6.0, seed + 33, 4) + 0.3 * wear);
    s.alb = mix(vec3f(0.03, 0.032, 0.03), vec3f(0.2, 0.08, 0.03) * (0.7 + 0.5 * fine), rust);
    s.rough = mix(0.5, 0.9, rust);
  } else if (mat == 18u) {
    // concrete slabs, 1.5 m, with dark joints and stains
    let q = vec2f(po.x, po.z) / 1.5;
    let f = abs(fract(q) - 0.5);
    let joint = 1.0 - smoothstep(0.485, 0.495, max(f.x, f.y));
    let r = mHash4(i32(floor(q.x)), i32(floor(q.y)), seed, 9);
    s.alb = vec3f(0.3, 0.29, 0.27) * (0.75 + 0.3 * r.x) * (0.7 + 0.5 * blotch) * (0.85 + 0.3 * fine);
    s.alb = mix(s.alb * 0.4, s.alb, joint);
    s.rough = 0.85;
  } else {
    // plywood, weathered grey
    s.alb = vec3f(0.28, 0.25, 0.2) * (0.7 + 0.5 * blotch) * (0.85 + 0.3 * rNoise3(seed + 7, vec3f(po.x * 3.0, po.y * 90.0, po.z * 3.0)));
    s.rough = 0.9;
  }
  // grime: low down, in runs, in hollows; then the soot over it all
  let dirt = clamp((low * (0.4 + 0.6 * blotch) + runs * 0.6 + cav * 0.5) * dirtAmt, 0.0, 1.0);
  s.alb = mix(s.alb, s.alb * vec3f(0.45, 0.43, 0.4), dirt);
  s.alb = mix(s.alb, vec3f(0.015, 0.013, 0.012), sootM);
  s.rough = mix(s.rough, 0.95, sootM);
  // bump: the arris tilt plus a fine grain (object space -> world)
  let fq = 90.0; let e = 0.5 / fq;
  let n0 = rNoise3(seed + 41, po * fq);
  let gx = rNoise3(seed + 41, (po + vec3f(e, 0.0, 0.0)) * fq) - n0;
  let gy = rNoise3(seed + 41, (po + vec3f(0.0, e, 0.0)) * fq) - n0;
  let gz = rNoise3(seed + 41, (po + vec3f(0.0, 0.0, e)) * fq) - n0;
  var g = vec3f(gx, gy, gz) / 0.5 * 0.03 + bump;
  g = g - nObj * dot(g, nObj);
  g = Mt * g.x + Mb * g.y + Mn * g.z;
  let gW = r0 * g.x + r1 * g.y + r2 * g.z;
  let nW = r0 * nObj0.x + r1 * nObj0.y + r2 * nObj0.z;
  s.n = normalize(s.n - gW * sign(dot(s.n, nW)));
  if (dot(s.n, s.ng) < 0.05) { s.n = s.ng; }
  return s;
}

// --- BRDF: Lambert (scaled by 1 - F at normal incidence) + GGX with Smith G, Schlick Fresnel
fn ggxD(nh: f32, a2: f32) -> f32 { let d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (3.14159265 * d * d); }
fn smithG1(nv: f32, a2: f32) -> f32 { return 2.0 * nv / (nv + sqrt(a2 + (1.0 - a2) * nv * nv)); }
fn fresnelF0(f0: vec3f, c: f32) -> vec3f { return f0 + (1.0 - f0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }

/** f(wo, wi) cos(wi): reflected radiance per unit irradiance from wi (wo towards the viewer). */
fn brdfCos(s: Surf, wo: vec3f, wi: vec3f) -> vec3f {
  let nl = dot(s.n, wi);
  let nv = max(dot(s.n, wo), 1e-4);
  if (nl <= 0.0 || dot(s.ng, wi) <= 0.0) { return vec3f(0.0); }
  let h = normalize(wo + wi);
  let a2 = max(s.rough * s.rough * s.rough * s.rough, 1e-4);
  let F = fresnelF0(s.f0, dot(wi, h));
  let spec = F * ggxD(max(dot(s.n, h), 0.0), a2) * smithG1(nl, a2) * smithG1(nv, a2) / (4.0 * nv * nl);
  let kd = 1.0 - max(s.f0.r, max(s.f0.g, s.f0.b));
  return (s.alb * kd * 0.31830989 + spec) * nl;
}

fn specProb(s: Surf) -> f32 { return clamp(0.15 + 0.85 * max(s.f0.r, max(s.f0.g, s.f0.b)) + 0.15 * (1.0 - s.rough), 0.1, 0.9); }

fn brdfPdf(s: Surf, wo: vec3f, wi: vec3f) -> f32 {
  let nl = dot(s.n, wi);
  if (nl <= 0.0) { return 0.0; }
  let h = normalize(wo + wi);
  let a2 = max(s.rough * s.rough * s.rough * s.rough, 1e-4);
  let ps = specProb(s);
  let pSpec = ggxD(max(dot(s.n, h), 0.0), a2) * max(dot(s.n, h), 0.0) / (4.0 * max(dot(wo, h), 1e-4));
  return ps * pSpec + (1.0 - ps) * nl * 0.31830989;
}

/** A direction from the BRDF (mixture of the cosine and GGX half-vector lobes); weight via brdfCos / brdfPdf. */
fn brdfSample(s: Surf, wo: vec3f) -> vec3f {
  let ta = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(s.n.x) > 0.9);
  let tx = normalize(cross(s.n, ta));
  let tz = cross(tx, s.n);
  let u1 = rand(); let u2 = rand();
  if (rand() < specProb(s)) {
    let a2 = max(s.rough * s.rough * s.rough * s.rough, 1e-4);
    let ct = sqrt((1.0 - u1) / (1.0 + (a2 - 1.0) * u1));
    let st = sqrt(max(1.0 - ct * ct, 0.0));
    let ph = 6.2831853 * u2;
    let h = tx * st * cos(ph) + s.n * ct + tz * st * sin(ph);
    return reflect(-wo, h);
  }
  let r = sqrt(u1);
  let ph = 6.2831853 * u2;
  return normalize(tx * r * cos(ph) + s.n * sqrt(max(1.0 - u1, 0.0)) + tz * r * sin(ph));
}
`;

/** MESH_WGSL at FirePathTracer's bindings (11, 12, 13). */
export const MESH_WGSL = meshWgsl(11);
