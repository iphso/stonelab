/** Collision detection in WebAssembly (the collide crate): shapes, colliders, a 4-wide SIMD BVH
 * broad phase, contact manifolds and batched scene queries -- Rapier/parry's feature set for the
 * part a game server and its clients share, with f64 poses (no floating-origin round trips) and
 * the same bits natively and in wasm.
 *
 * Handles are plain numbers: gen * 2^32 + index (no objects per collider for GC to chase).
 * Batched calls (setPoses, castRays, castRaysAll, projectPoints) cross the JS/wasm boundary once
 * per batch. Shapes are shared by id; each collider carries its own scale of its shape. */

import { COLLIDE_WASM_BASE64, COLLIDE_WASM_SHA } from "./collide.wasm";

export const COLLIDE_ABI = 2;

export interface CollideExports {
  memory: WebAssembly.Memory;
  col_abi(): number;
  col_alloc(size: number, align: number): number;
  col_free(ptr: number, size: number, align: number): void;
  col_world_new(ox: number, oy: number, oz: number): number;
  col_world_free(w: number): void;
  col_world_params(w: number, margin: number, prediction: number): void;
  col_world_origin(w: number, ox: number, oy: number, oz: number): void;
  col_world_speculative(w: number, on: number): void;
  col_rebuild(w: number): void;
  col_world_bytes(w: number, out: number): void;
  col_pairs(w: number): number;
  col_pairs_ptr(w: number): number;
  col_update(w: number): number;
  col_contacts_ptr(w: number): number;
  col_contacts_len(w: number): number;
  col_events_ptr(w: number): number;
  col_events_len(w: number): number;
  col_stats(w: number, out: number): void;
  col_shape_ball(w: number, r: number): number;
  col_shape_cuboid(w: number, hx: number, hy: number, hz: number): number;
  col_shape_capsule(w: number, hh: number, r: number): number;
  col_shape_convex(w: number, pts: number, n: number, radius: number): number;
  col_shape_heightfield(w: number, nx: number, nz: number, dx: number, dz: number, h: number): number;
  col_shape_trimesh(w: number, vs: number, nv: number, is: number, nt: number): number;
  col_shape_free(w: number, sid: number): number;
  col_shape_convex_export(w: number, sid: number): number;
  col_export_ptr(w: number): number;
  col_shape_mass(w: number, sid: number, sx: number, sy: number, sz: number, out: number): number;
  col_shape_rays(w: number, sid: number, n: number, rays: number, method: number, solid: number, sx: number, sy: number, sz: number, out: number): number;
  col_add(w: number, sid: number, pose: number, sx: number, sy: number, sz: number, mem: number, filter: number, flags: number, user: number): number;
  col_set_scale(w: number, idx: number, gen: number, sx: number, sy: number, sz: number): number;
  col_scale(w: number, idx: number, gen: number, out: number): number;
  col_gen(w: number, idx: number): number;
  col_user(w: number, idx: number): number;
  col_remove(w: number, idx: number, gen: number): number;
  col_set_pose(w: number, idx: number, gen: number, pose: number): number;
  col_set_poses(w: number, n: number, handles: number, poses: number, disps: number): number;
  col_set_groups(w: number, idx: number, gen: number, mem: number, filter: number): number;
  col_set_flags(w: number, idx: number, gen: number, flags: number): number;
  col_pose(w: number, idx: number, gen: number, out: number): number;
  col_cast_rays(w: number, n: number, rays: number, mode: number, mem: number, filter: number, exclude: number, qflags: number,
                groups: number, skip: number, nskip: number, skipOffs: number, out: number): number;
  col_cast_rays_all(w: number, n: number, rays: number, solid: number, maxHits: number, mem: number, filter: number, exclude: number, qflags: number,
                    groups: number, skip: number, nskip: number, skipOffs: number): number;
  col_batch_hits(w: number): number;
  col_intersect_aabb(w: number, b: number, mem: number, filter: number, exclude: number, qflags: number, out: number, cap: number): number;
  col_intersect_aabbs(w: number, n: number, b: number, mem: number, filter: number, qflags: number): number;
  col_batch_offsets(w: number): number;
  col_batch_items(w: number): number;
  col_intersect_shape(w: number, sid: number, pose: number, scale: number, mem: number, filter: number, exclude: number, qflags: number, out: number, cap: number): number;
  col_cast_shape(w: number, sid: number, pose: number, scale: number, disp: number, tmax: number, target: number, mem: number, filter: number, exclude: number, qflags: number, out: number): number;
  col_move_characters(w: number, n: number, handles: number, desired: number, opts: number, apply: number, mem: number, filter: number, qflags: number, out: number): number;
  col_selftest(seed: number, out: number): void;
  col_project_points(w: number, n: number, pts: number, maxd: number, solid: number, mem: number, filter: number, exclude: number, qflags: number, out: number): number;
}

export interface CollideModule { readonly exports: CollideExports; readonly sha: string }

let cached: CollideModule | null = null;
let module_: WebAssembly.Module | null = null;

function bytes(): Uint8Array {
  if (typeof atob === "function") {
    const s = atob(COLLIDE_WASM_BASE64), b = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
    return b;
  }
  return new Uint8Array((globalThis as any).Buffer.from(COLLIDE_WASM_BASE64, "base64"));
}

function wrap(inst: WebAssembly.Instance): CollideModule {
  const ex = inst.exports as unknown as CollideExports;
  const abi = ex.col_abi();
  if (abi !== COLLIDE_ABI) throw new Error(`collide: ABI ${abi}, loader expects ${COLLIDE_ABI} (rebuild: scripts/build-collide.sh)`);
  return { exports: ex, sha: COLLIDE_WASM_SHA };
}

/** Does this engine run the module (WebAssembly with simd128)? */
export function collideSupported(): boolean {
  try { return typeof WebAssembly === "object" && WebAssembly.validate(bytes() as BufferSource); } catch { return false; }
}
/** Compiled and instantiated synchronously (workers, Node; ~100 kB, fine on a main thread too). */
export function loadCollideSync(): CollideModule {
  if (cached) return cached;
  module_ ??= new WebAssembly.Module(bytes() as BufferSource);
  return (cached = wrap(new WebAssembly.Instance(module_, {})));
}
export async function loadCollide(): Promise<CollideModule> {
  if (cached) return cached;
  module_ ??= await WebAssembly.compile(bytes() as BufferSource);
  return (cached ??= wrap(await WebAssembly.instantiate(module_, {})));
}

/** The determinism self-test's hash for seed 1, as the native build computes it (collide/src/ffi.rs
 * SELFTEST_1). A wasm build giving anything else is not bitwise the server's. */
export const SELFTEST_1 = "ae74397b887c70ce";
export function selftest(mod: CollideModule = loadCollideSync(), seed = 1): string {
  const ex = mod.exports, p = ex.col_alloc(8, 8);
  ex.col_selftest(seed, p);
  const u = new Uint32Array(ex.memory.buffer, p, 2);
  const s = u[1]!.toString(16).padStart(8, "0") + u[0]!.toString(16).padStart(8, "0");
  ex.col_free(p, 8, 8);
  return s;
}

// ---------------------------------------------------------------------------------------------

export type Handle = number;
export type ShapeId = number;
const G = 2 ** 32;
export const handleIndex = (h: Handle) => h % G;
export const handleGen = (h: Handle) => Math.floor(h / G);
const pack = (idx: number, gen: number): Handle => gen * G + idx;

/** Collider flags. QUERY_ONLY: found by queries, pairs only with sensors (no contacts) --
 * for kinematic characters driven by moveCharacters. */
export const STATIC = 1, SENSOR = 2, DISABLED = 4, QUERY_ONLY = 8;
/** Event kinds. */
export const CONTACT_START = 1, CONTACT_STOP = 2, SENSOR_ENTER = 3, SENSOR_EXIT = 4;
/** Values per contact point in `contacts()`: a, b (indices), feature, dist, n, pa, pb. */
export const CONTACT_STRIDE = 13;

/** px py pz qx qy qz qw; a bare position is fine (identity rotation). */
export type Pose = ArrayLike<number>;

/** A scale along the shape's local axes: one number (uniform) or three. Every component > 0;
 * balls and rounded hulls take uniform scales only, capsules x = z (the radius follows x, the
 * segment y); boxes, sharp hulls, height fields and meshes take any. */
export type Scale = number | ArrayLike<number>;

export interface ColliderOptions {
  /** Interaction groups (Rapier's): a and b interact iff (a.mem & b.filter) && (b.mem & a.filter). */
  mem?: number;
  filter?: number;
  flags?: number;
  user?: number;
  /** This collider's scale of its shape (default 1): one library mesh or hull serves every
   * placed copy at its own size, for the memory of one. Every query, contact and character
   * move sees the scaled shape. */
  scale?: Scale;
}

export interface QueryFilter {
  mem?: number;
  filter?: number;
  /** A collider to skip (the caller's own). */
  exclude?: Handle;
  sensors?: boolean;
}

/** A ray batch's filter: the call's groups / exclude / sensors, plus per-ray groups and skip lists. */
export interface RayFilter extends QueryFilter {
  /** Per-ray interaction groups: ray k uses mem = groups[2k], filter = groups[2k + 1] (in place
   * of mem / filter), so rays of every size class go in one call. */
  groups?: ArrayLike<number>;
  /** Colliders to skip (handles), on top of `exclude`: every ray's, or with skipOffsets each ray's own. */
  skip?: ArrayLike<Handle>;
  /** Per-ray skips as CSR: ray k skips skip[skipOffsets[k] .. skipOffsets[k + 1]] (n + 1 offsets). */
  skipOffsets?: ArrayLike<number>;
}

/** Ray methods for `shapeRays` (a sharp hull's; other shapes have one). */
export type HullRayMethod = "auto" | "planes" | "gjk" | "faces";

export interface CharacterOptions {
  up?: ArrayLike<number>;
  /** Skin (m): sweeps stop this far from contact. Default 0.01. */
  offset?: number;
  /** Steepest walkable slope, radians. Default 45 degrees. */
  maxClimb?: number;
  /** Autostep: tallest step (m, 0 = off) and the least run it must land beyond. Defaults 0.3, 0.2. */
  stepHeight?: number;
  stepWidth?: number;
  /** Pull grounded characters down onto ground within this (m). Default 0.3. */
  snap?: number;
  iterations?: number;
}

export interface ConvexData {
  points: Float64Array;
  planes: Float64Array;
  offsets: Uint32Array;
  indices: Uint32Array;
  volume: number;
  centroid: [number, number, number];
  inertia: Float64Array;
}

export interface RayHit { t: number; normal: [number, number, number]; collider: number; feature: number }
export interface ShapeHit { t: number; collider: number; normal: [number, number, number]; pa: [number, number, number]; pb: [number, number, number] }

/** A growable block of linear memory, carved per call. */
class Scratch {
  private ptr = 0;
  private cap = 0;
  private used = 0;
  constructor(private readonly ex: CollideExports) {}
  begin(bytes: number): void {
    bytes = (bytes + 15) & ~15;
    if (bytes > this.cap) {
      if (this.cap) this.ex.col_free(this.ptr, this.cap, 16);
      this.cap = Math.max(bytes, Math.ceil(this.cap * 1.5), 1 << 16);
      this.ptr = this.ex.col_alloc(this.cap, 16);
      if (!this.ptr) throw new Error(`collide: out of memory (${this.cap} bytes)`);
    }
    this.used = 0;
  }
  take(bytes: number): number { const p = this.ptr + this.used; this.used += (bytes + 15) & ~15; return p; }
  static size(...b: number[]): number { return b.reduce((s, x) => s + ((x + 15) & ~15), 0); }
  dispose(): void { if (this.cap) this.ex.col_free(this.ptr, this.cap, 16); this.cap = 0; }
}

const U = 0xffffffff;
const scale3 = (k: Scale | undefined): [number, number, number] =>
  k === undefined ? [1, 1, 1] : typeof k === "number" ? [k, k, k] : [k[0]!, k[1]!, k[2]!];

export class CollisionWorld {
  readonly ex: CollideExports;
  private w: number;
  private readonly s: Scratch;

  /** `origin`: the trees' f32 frame (put it at the region's centre; move it with setOrigin). */
  constructor(mod: CollideModule = loadCollideSync(), origin: ArrayLike<number> = [0, 0, 0]) {
    this.ex = mod.exports;
    this.w = this.ex.col_world_new(origin[0]!, origin[1]!, origin[2]!);
    this.s = new Scratch(this.ex);
  }
  dispose(): void { if (this.w) { this.s.dispose(); this.ex.col_world_free(this.w); this.w = 0; } }

  private buf: ArrayBuffer | null = null;
  private f64_ = new Float64Array(0);
  private f32_ = new Float32Array(0);
  private u32_ = new Uint32Array(0);
  /** Views of all of memory, re-taken after a grow (which detaches the old ones). */
  private refresh(): void {
    const b = this.ex.memory.buffer;
    if (b !== this.buf) { this.buf = b; this.f64_ = new Float64Array(b); this.f32_ = new Float32Array(b); this.u32_ = new Uint32Array(b); }
  }
  private get f64() { this.refresh(); return this.f64_; }
  private get f32() { this.refresh(); return this.f32_; }
  private get u32() { this.refresh(); return this.u32_; }

  /** Fat-box margin (default 0.1 m) and contact prediction distance (0.02 m). Fat boxes hold
   * the tight box grown by prediction, so every pair within it is found; set before adding. */
  params(margin: number, prediction: number): void { this.ex.col_world_params(this.w, margin, prediction); }
  /** Speculative contacts (default off): a collider's disp (setPoses) widens its pairs' contact
   * distance by |disp|, so a solver gets contacts before bodies closing that fast touch. */
  speculative(on: boolean): void { this.ex.col_world_speculative(this.w, on ? 1 : 0); }
  setOrigin(o: ArrayLike<number>): void { this.ex.col_world_origin(this.w, o[0]!, o[1]!, o[2]!); }
  /** Build both trees now (pending inserts in, binned SAH). `update` already inserts pending
   * colliders once more than 32 wait (and rebuilds for a batch past 1/8 of the tree), so this
   * is for after a large burst of adds, before queries, without waiting for an update. */
  rebuild(): void { this.ex.col_rebuild(this.w); }
  /** Heap bytes the world holds: shapes (meshes, hulls, fields), colliders and pairs, trees. */
  memory(): { shapes: number; colliders: number; trees: number; total: number } {
    this.s.begin(24);
    const o = this.s.take(24);
    this.ex.col_world_bytes(this.w, o);
    const f = this.f64, i = o >> 3;
    return { shapes: f[i]!, colliders: f[i + 1]!, trees: f[i + 2]!, total: f[i]! + f[i + 1]! + f[i + 2]! };
  }

  private pose(p: Pose): number {
    const ptr = this.s.take(56), f = this.f64, i = ptr >> 3;
    f[i] = p[0]!; f[i + 1] = p[1]!; f[i + 2] = p[2]!;
    if (p.length >= 7) { f[i + 3] = p[3]!; f[i + 4] = p[4]!; f[i + 5] = p[5]!; f[i + 6] = p[6]!; }
    else { f[i + 3] = 0; f[i + 4] = 0; f[i + 5] = 0; f[i + 6] = 1; }
    return ptr;
  }
  private check(code: number, what: string): number {
    if (code < 0) throw new Error(`collide: ${what} failed (${code})`);
    return code;
  }

  // shapes ---------------------------------------------------------------------------------------
  ball(r: number): ShapeId { return this.check(this.ex.col_shape_ball(this.w, r), "ball"); }
  cuboid(hx: number, hy: number, hz: number): ShapeId { return this.check(this.ex.col_shape_cuboid(this.w, hx, hy, hz), "cuboid"); }
  /** Along local y: half-height hh of the segment, radius r. */
  capsule(hh: number, r: number): ShapeId { return this.check(this.ex.col_shape_capsule(this.w, hh, r), "capsule"); }
  convex(points: ArrayLike<number>, radius = 0): ShapeId {
    const n = points.length / 3;
    this.s.begin(points.length * 8);
    const p = this.s.take(points.length * 8);
    this.f64.set(points, p >> 3);
    return this.check(this.ex.col_shape_convex(this.w, p, n, radius), "convex hull");
  }
  /** nx x nz heights, row-major by z, spacing dx, dz from local (0, 0); NaN = hole. */
  heightfield(nx: number, nz: number, dx: number, dz: number, heights: ArrayLike<number>): ShapeId {
    this.s.begin(nx * nz * 4);
    const p = this.s.take(nx * nz * 4);
    this.f32.set(heights, p >> 2);
    return this.check(this.ex.col_shape_heightfield(this.w, nx, nz, dx, dz, p), "height field");
  }
  trimesh(vertices: ArrayLike<number>, indices: ArrayLike<number>): ShapeId {
    this.s.begin(Scratch.size(vertices.length * 8, indices.length * 4));
    const v = this.s.take(vertices.length * 8), i = this.s.take(indices.length * 4);
    this.f64.set(vertices, v >> 3);
    this.u32.set(indices, i >> 2);
    return this.check(this.ex.col_shape_trimesh(this.w, v, vertices.length / 3, i, indices.length / 3), "trimesh");
  }
  /** A convex shape's hull: its vertices (xyz), outward face planes (nx ny nz d), each face's
   * vertex loop (CSR: indices[offsets[f] .. offsets[f + 1]], counter-clockwise from outside),
   * volume, centroid and inertia per unit density about the centroid (row-major 3x3). Null if
   * `s` is not a convex shape. */
  convexData(s: ShapeId): ConvexData | null {
    const n = this.ex.col_shape_convex_export(this.w, s);
    if (n < 0) return null;
    const p = this.ex.col_export_ptr(this.w) >> 3, v = this.f64.slice(p, p + n);
    const nv = v[0]!, nf = v[1]!, ni = v[2]!;
    let o = 16;
    const points = v.slice(o, (o += 3 * nv)), planes = v.slice(o, (o += 4 * nf));
    const offsets = Uint32Array.from(v.subarray(o, (o += nf + 1))), indices = Uint32Array.from(v.subarray(o, o + ni));
    return { points, planes, offsets, indices, volume: v[3]!, centroid: [v[4]!, v[5]!, v[6]!], inertia: v.slice(7, 16) };
  }
  freeShape(s: ShapeId): boolean { return this.ex.col_shape_free(this.w, s) === 0; }
  /** Volume and principal inertia per unit density (at `scale`, default 1). */
  massProps(s: ShapeId, scale?: Scale): { volume: number; inertia: [number, number, number] } {
    this.s.begin(32);
    const o = this.s.take(32), [sx, sy, sz] = scale3(scale);
    this.check(this.ex.col_shape_mass(this.w, s, sx, sy, sz, o), "massProps");
    const f = this.f64, i = o >> 3;
    return { volume: f[i]!, inertia: [f[i + 1]!, f[i + 2]!, f[i + 3]!] };
  }

  // colliders ------------------------------------------------------------------------------------
  /** A collider: shape at pose (and options.scale). Throws on a bad shape (-1) or a scale the
   * shape cannot take (-2). */
  add(shape: ShapeId, pose: Pose, o: ColliderOptions = {}): Handle {
    this.s.begin(64);
    const [sx, sy, sz] = scale3(o.scale);
    const idx = this.check(this.ex.col_add(this.w, shape, this.pose(pose), sx, sy, sz, o.mem ?? U, o.filter ?? U, o.flags ?? 0, o.user ?? 0), "add");
    return pack(idx, this.ex.col_gen(this.w, idx));
  }
  /** Re-scale a collider (its pairs get fresh manifolds). False for a stale handle or a scale its shape cannot take. */
  setScale(h: Handle, scale: Scale): boolean {
    const [sx, sy, sz] = scale3(scale);
    return this.ex.col_set_scale(this.w, handleIndex(h), handleGen(h), sx, sy, sz) === 0;
  }
  getScale(h: Handle): [number, number, number] | null {
    this.s.begin(24);
    const o = this.s.take(24);
    if (this.ex.col_scale(this.w, handleIndex(h), handleGen(h), o) !== 0) return null;
    const f = this.f64, i = o >> 3;
    return [f[i]!, f[i + 1]!, f[i + 2]!];
  }
  remove(h: Handle): boolean { return this.ex.col_remove(this.w, handleIndex(h), handleGen(h)) === 0; }
  setPose(h: Handle, pose: Pose): boolean {
    this.s.begin(64);
    return this.ex.col_set_pose(this.w, handleIndex(h), handleGen(h), this.pose(pose)) === 0;
  }
  /** Batched: handles[k], poses 7 per collider, disps (optional, 3 per collider: the motion
   * expected over the next step -- the fat box stretches along it). Returns how many applied. */
  setPoses(handles: ArrayLike<Handle>, poses: ArrayLike<number>, disps?: ArrayLike<number>): number {
    const n = handles.length;
    this.s.begin(Scratch.size(8 * n, 56 * n, disps ? 24 * n : 0));
    const hp = this.s.take(8 * n), pp = this.s.take(56 * n), dp = disps ? this.s.take(24 * n) : 0;
    const u = this.u32, f = this.f64;
    for (let k = 0, j = hp >> 2; k < n; k++) { const h = handles[k]!; u[j + 2 * k] = h % G; u[j + 2 * k + 1] = Math.floor(h / G); }
    f.set(poses, pp >> 3);
    if (disps) f.set(disps, dp >> 3);
    return this.ex.col_set_poses(this.w, n, hp, pp, dp);
  }
  setGroups(h: Handle, mem: number, filter: number): boolean { return this.ex.col_set_groups(this.w, handleIndex(h), handleGen(h), mem, filter) === 0; }
  setFlags(h: Handle, flags: number): boolean { return this.ex.col_set_flags(this.w, handleIndex(h), handleGen(h), flags) === 0; }
  /** The live handle of an index (from contacts / events / query results). */
  handle(index: number): Handle { return pack(index, this.ex.col_gen(this.w, index)); }
  user(index: number): number { return this.ex.col_user(this.w, index); }
  getPose(h: Handle): Float64Array | null {
    this.s.begin(56);
    const o = this.s.take(56);
    if (this.ex.col_pose(this.w, handleIndex(h), handleGen(h), o) !== 0) return null;
    return this.f64.slice(o >> 3, (o >> 3) + 7);
  }

  // the step -------------------------------------------------------------------------------------
  /** Broad + narrow phase. Returns the number of contact points. */
  update(): number { return this.ex.col_update(this.w); }
  /** The last update's contact points (CONTACT_STRIDE values each), copied out. */
  contacts(): Float64Array {
    const n = this.ex.col_contacts_len(this.w), p = this.ex.col_contacts_ptr(this.w);
    return this.f64.slice(p >> 3, (p >> 3) + n * CONTACT_STRIDE);
  }
  /** The current pairs (fat boxes overlapping, groups and flags admitting): (a, b, touching)
   * index triples, a < b, in the world's order -- sensor pairs included, so a host with its own
   * narrow phase (an SDF solver) can take its candidates from the broad phase. */
  pairs(): Uint32Array {
    const n = this.ex.col_pairs(this.w), p = this.ex.col_pairs_ptr(this.w);
    return this.u32.slice(p >> 2, (p >> 2) + n * 3);
  }
  /** The last update's events: (a, b, kind) index triples. */
  events(): Uint32Array {
    const n = this.ex.col_events_len(this.w), p = this.ex.col_events_ptr(this.w);
    return this.u32.slice(p >> 2, (p >> 2) + n * 3);
  }
  stats() {
    this.s.begin(48);
    const o = this.s.take(48);
    this.ex.col_stats(this.w, o);
    const u = this.u32.subarray(o >> 2, (o >> 2) + 12);
    return { pairs: u[0]!, moved: u[1]!, narrowRun: u[2]!, narrowReused: u[3]!, contacts: u[4]!, colliders: u[5]!,
             staticRebuilds: u[6]!, movingRebuilds: u[7]!, staticPending: u[8]!, movingPending: u[9]!,
             staticInserts: u[10]!, movingInserts: u[11]! };
  }

  // queries --------------------------------------------------------------------------------------
  private q(f?: QueryFilter): [number, number, number, number] {
    return [f?.mem ?? U, f?.filter ?? U, f?.exclude === undefined ? U : handleIndex(f.exclude), f?.sensors ? 1 : 0];
  }

  /** Per-ray filter arrays into scratch (call after begin with rayFilterBytes reserved). */
  private rayFilters(n: number, f?: RayFilter): [number, number, number, number] {
    let gp = 0, sp = 0, ns = 0, op = 0;
    if (f?.groups) {
      if (f.groups.length !== 2 * n) throw new Error(`collide: groups needs 2 per ray (${2 * n}), got ${f.groups.length}`);
      gp = this.s.take(8 * n); this.u32.set(f.groups, gp >> 2);
    }
    if (f?.skip && f.skip.length) {
      ns = f.skip.length; sp = this.s.take(4 * ns);
      const u = this.u32, j = sp >> 2;
      for (let k = 0; k < ns; k++) u[j + k] = f.skip[k]! % G;
    }
    if (f?.skipOffsets) {
      if (f.skipOffsets.length !== n + 1) throw new Error(`collide: skipOffsets needs n + 1 (${n + 1}), got ${f.skipOffsets.length}`);
      op = this.s.take(4 * (n + 1)); this.u32.set(f.skipOffsets, op >> 2);
      if (!sp) sp = this.s.take(4); // an empty skip array with offsets (all zero)
    }
    return [gp, sp, ns, op];
  }
  private static rayFilterBytes(n: number, f?: RayFilter): number {
    return Scratch.size(f?.groups ? 8 * n : 0, f?.skip ? 4 * f.skip.length : 0, f?.skipOffsets ? 4 * (n + 1) : 0, 16);
  }

  /** Batched rays: 7 values each (ox oy oz dx dy dz tmax). Returns 6 per ray (t, nx, ny, nz,
   * collider index, feature); index -1 = miss. mode "solid" (inside hits at t = 0), "hollow"
   * (exits from inside), "blocked" (line of sight only: t 0 = blocked, -1 = clear). The filter
   * may carry per-ray groups (one call for rays of every size class) and skip lists. */
  castRays(rays: ArrayLike<number>, f?: RayFilter, mode: "solid" | "hollow" | "blocked" = "solid", out?: Float64Array): Float64Array {
    const n = rays.length / 7;
    this.s.begin(Scratch.size(56 * n, 48 * n) + CollisionWorld.rayFilterBytes(n, f));
    const rp = this.s.take(56 * n), op = this.s.take(48 * n);
    this.f64.set(rays, rp >> 3);
    const [gp, sp, ns, sop] = this.rayFilters(n, f);
    const m = mode === "solid" ? 0 : mode === "hollow" ? 1 : 2;
    this.check(this.ex.col_cast_rays(this.w, n, rp, m, ...this.q(f), gp, sp, ns, sop, op), "castRays");
    const v = this.f64.subarray(op >> 3, (op >> 3) + 6 * n);
    if (out) { out.set(v); return out; }
    return v.slice();
  }
  /** Every collider along each ray (one hit per collider: its first; solid as castRays' "solid",
   * else "hollow"), the maxHits nearest, sorted by t (then index). CSR: ray k's hits are
   * hits[6 j .. 6 j + 6] for j in offsets[k] .. offsets[k + 1], each (t, nx, ny, nz, collider
   * index, feature). For penetration (what a round passes through) and for walking past thin
   * features in one call. */
  castRaysAll(rays: ArrayLike<number>, maxHits: number, f?: RayFilter, solid = true): { offsets: Uint32Array; hits: Float64Array } {
    const n = rays.length / 7;
    this.s.begin(Scratch.size(56 * n) + CollisionWorld.rayFilterBytes(n, f));
    const rp = this.s.take(56 * n);
    this.f64.set(rays, rp >> 3);
    const [gp, sp, ns, sop] = this.rayFilters(n, f);
    const total = this.check(this.ex.col_cast_rays_all(this.w, n, rp, solid ? 1 : 0, maxHits, ...this.q(f), gp, sp, ns, sop), "castRaysAll");
    const o = this.ex.col_batch_offsets(this.w) >> 2, hp = this.ex.col_batch_hits(this.w) >> 3;
    return { offsets: this.u32.slice(o, o + n + 1), hits: this.f64.slice(hp, hp + 6 * total) };
  }
  /** Rays against one shape alone, in its own frame (at `scale`): 6 per ray (t, nx, ny, nz, 0, 0;
   * t -1 = miss). `method` picks a sharp hull's ray: "planes" (every face plane), "faces" (its
   * face BVH), "gjk" (GJK on the support function), "auto" (faces past 40 faces). Benchmarks. */
  shapeRays(s: ShapeId, rays: ArrayLike<number>, method: HullRayMethod = "auto", solid = true, scale?: Scale): Float64Array {
    const n = rays.length / 7;
    this.s.begin(Scratch.size(56 * n, 48 * n));
    const rp = this.s.take(56 * n), op = this.s.take(48 * n), [sx, sy, sz] = scale3(scale);
    this.f64.set(rays, rp >> 3);
    const m = { auto: 0, planes: 1, gjk: 2, faces: 3 }[method];
    this.check(this.ex.col_shape_rays(this.w, s, n, rp, m, solid ? 1 : 0, sx, sy, sz, op), "shapeRays");
    return this.f64.slice(op >> 3, (op >> 3) + 6 * n);
  }
  castRay(o: ArrayLike<number>, d: ArrayLike<number>, tmax: number, f?: QueryFilter, solid = true): RayHit | null {
    const r = this.castRays([o[0]!, o[1]!, o[2]!, d[0]!, d[1]!, d[2]!, tmax], f, solid ? "solid" : "hollow");
    if (r[4]! < 0) return null;
    return { t: r[0]!, normal: [r[1]!, r[2]!, r[3]!], collider: r[4]!, feature: r[5]! };
  }
  /** Line of sight: is anything between o and o + d * tmax? */
  blocked(o: ArrayLike<number>, d: ArrayLike<number>, tmax: number, f?: QueryFilter): boolean {
    return this.castRays([o[0]!, o[1]!, o[2]!, d[0]!, d[1]!, d[2]!, tmax], f, "blocked")[0] === 0;
  }
  /** Collider indices whose box overlaps [min, max]. */
  intersectAabb(min: ArrayLike<number>, max: ArrayLike<number>, f?: QueryFilter, cap = 1024): Uint32Array {
    for (;;) {
      this.s.begin(Scratch.size(48, 4 * cap));
      const b = this.s.take(48), o = this.s.take(4 * cap);
      this.f64.set([min[0]!, min[1]!, min[2]!, max[0]!, max[1]!, max[2]!], b >> 3);
      const n = this.ex.col_intersect_aabb(this.w, b, ...this.q(f), o, cap);
      if (n <= cap) return this.u32.slice(o >> 2, (o >> 2) + n);
      cap = n;
    }
  }
  /** Batched box queries (area of interest, AoE): 6 values per box (min, max). Results as CSR:
   * box k's colliders are items[offsets[k] .. offsets[k + 1]], ascending. */
  intersectAabbs(boxes: ArrayLike<number>, f?: QueryFilter): { offsets: Uint32Array; items: Uint32Array } {
    const n = boxes.length / 6;
    this.s.begin(48 * n);
    const bp = this.s.take(48 * n);
    this.f64.set(boxes, bp >> 3);
    const [mem, filter, , qf] = this.q(f);
    const total = this.ex.col_intersect_aabbs(this.w, n, bp, mem, filter, qf);
    const o = this.ex.col_batch_offsets(this.w) >> 2, it = this.ex.col_batch_items(this.w) >> 2, u = this.u32;
    return { offsets: u.slice(o, o + n + 1), items: u.slice(it, it + total) };
  }

  /** Collider indices that shape `s` at `pose` (and `scale`) overlaps (exact). */
  intersectShape(s: ShapeId, pose: Pose, f?: QueryFilter, cap = 1024, scale?: Scale): Uint32Array {
    for (;;) {
      this.s.begin(Scratch.size(56, 24, 4 * cap));
      const pp = this.pose(pose), kp = this.s.take(24), o = this.s.take(4 * cap);
      this.f64.set(scale3(scale), kp >> 3);
      const n = this.check(this.ex.col_intersect_shape(this.w, s, pp, kp, ...this.q(f), o, cap), "intersectShape");
      if (n <= cap) return this.u32.slice(o >> 2, (o >> 2) + n);
      cap = n;
    }
  }
  /** Sweep shape `s` from `pose` by `disp` (t in [0, tmax] as a fraction of disp): the first
   * collider within `target` m. pa on the swept shape, pb on the collider, normal toward the
   * shape. `scale`: the swept shape's (default 1). */
  castShape(s: ShapeId, pose: Pose, disp: ArrayLike<number>, tmax = 1, target = 0, f?: QueryFilter, scale?: Scale): ShapeHit | null {
    this.s.begin(Scratch.size(56, 24, 24, 88));
    const pp = this.pose(pose), kp = this.s.take(24), dp = this.s.take(24), o = this.s.take(88);
    this.f64.set(scale3(scale), kp >> 3);
    this.f64.set([disp[0]!, disp[1]!, disp[2]!], dp >> 3);
    if (this.check(this.ex.col_cast_shape(this.w, s, pp, kp, dp, tmax, target, ...this.q(f), o), "castShape") === 0) return null;
    const v = this.f64, i = o >> 3;
    return { t: v[i]!, collider: v[i + 1]!, normal: [v[i + 2]!, v[i + 3]!, v[i + 4]!], pa: [v[i + 5]!, v[i + 6]!, v[i + 7]!], pb: [v[i + 8]!, v[i + 9]!, v[i + 10]!] };
  }
  /** Batched character moves: desired motions (3 per character, world m). Slides, climbs up to
   * maxClimb, steps, snaps; `apply` moves the colliders too. Returns 8 per character: translation
   * (3), grounded (0/1), ground normal (3), ground collider index (-1 none). */
  moveCharacters(handles: ArrayLike<Handle>, desired: ArrayLike<number>, o: CharacterOptions = {}, apply = true, f?: QueryFilter): Float64Array {
    const n = handles.length;
    this.s.begin(Scratch.size(8 * n, 24 * n, 72, 64 * n));
    const hp = this.s.take(8 * n), dp = this.s.take(24 * n), op = this.s.take(72), out = this.s.take(64 * n);
    const u = this.u32, v = this.f64;
    for (let k = 0, j = hp >> 2; k < n; k++) { const h = handles[k]!; u[j + 2 * k] = h % G; u[j + 2 * k + 1] = Math.floor(h / G); }
    v.set(desired, dp >> 3);
    const up = o.up ?? [0, 1, 0];
    v.set([up[0]!, up[1]!, up[2]!, o.offset ?? 0.01, Math.cos(o.maxClimb ?? Math.PI / 4), o.stepHeight ?? 0.3, o.stepWidth ?? 0.2, o.snap ?? 0.3, o.iterations ?? 4], op >> 3);
    const [mem, filter, , qf] = this.q(f);
    this.ex.col_move_characters(this.w, n, hp, dp, op, apply ? 1 : 0, mem, filter, qf, out);
    return this.f64.slice(out >> 3, (out >> 3) + 8 * n);
  }

  /** Batched: 3 values per point. Returns 6 per point: closest point (3), signed distance,
   * collider index (-1: none within maxd), feature (a mesh's triangle). The distance is negative
   * inside: within a convex collider, below a height field, behind a mesh by its angle-weighted
   * pseudo-normals (exact inside / outside for a closed mesh, at any scale). `solid`: inside
   * points are their own projection, at distance 0. */
  projectPoints(points: ArrayLike<number>, maxd = Infinity, f?: QueryFilter, solid = false): Float64Array {
    const n = points.length / 3;
    this.s.begin(Scratch.size(24 * n, 48 * n));
    const pp = this.s.take(24 * n), op = this.s.take(48 * n);
    this.f64.set(points, pp >> 3);
    this.ex.col_project_points(this.w, n, pp, maxd, solid ? 1 : 0, ...this.q(f), op);
    return this.f64.slice(op >> 3, (op >> 3) + 6 * n);
  }
}
